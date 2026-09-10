from __future__ import annotations

from dataclasses import replace

import geopandas as gpd
import pytest
from shapely.geometry import Point

from krigagem.config import load_config
from krigagem.domain import Transformation, VariogramModel
from krigagem.workflow.lab_engine import (
    _ensure_pipeline_importable,
    _prepare_values,
    _resolve_cutoff_setting,
    _select_modeling_points,
    preview_semivariogram,
    suggest_semivariogram_controls,
)


def test_prepare_values_accepts_active_geometry_with_non_default_name() -> None:
    samples = gpd.GeoDataFrame(
        {"valor": ["10", "20"], "geom": [Point(0, 0), Point(1, 1)]},
        geometry="geom",
        crs="EPSG:31982",
    )

    prepared, model_field = _prepare_values(samples, "valor", Transformation.ORIGINAL)

    assert model_field == "valor"
    assert prepared.geometry.name == "geom"
    assert prepared["valor"].tolist() == [10, 20]


def test_prepare_values_keeps_logged_column_when_original_is_selected() -> None:
    samples = gpd.GeoDataFrame(
        {"ln_renda_med_pct": ["1.5", "2.5"], "geom": [Point(0, 0), Point(1, 1)]},
        geometry="geom",
        crs="EPSG:31982",
    )

    prepared, model_field = _prepare_values(
        samples,
        "ln_renda_med_pct",
        Transformation.ORIGINAL,
    )

    assert model_field == "ln_renda_med_pct"
    assert "ln_ln_renda_med_pct" not in prepared.columns
    assert prepared["ln_renda_med_pct"].tolist() == [1.5, 2.5]


def test_modeling_points_respect_outlier_removal_policy() -> None:
    diagnostics = gpd.GeoDataFrame(
        {
            "id": [1, 2, 3],
            "outlier_local_forte": [False, True, False],
        },
        geometry=[Point(0, 0), Point(1, 1), Point(2, 2)],
        crs="EPSG:31982",
    )

    flagged_only = _select_modeling_points(diagnostics, remove_outliers=False)
    removed = _select_modeling_points(diagnostics, remove_outliers=True)

    assert flagged_only["id"].tolist() == [1, 2, 3]
    assert removed["id"].tolist() == [1, 3]
    assert flagged_only is not diagnostics


def test_cutoff_setting_supports_extended_fraction_options() -> None:
    assert _resolve_cutoff_setting("auto") == "auto"
    assert _resolve_cutoff_setting("terco") == pytest.approx(1 / 3)
    assert _resolve_cutoff_setting("metade") == pytest.approx(1 / 2)
    assert _resolve_cutoff_setting("1/4") == pytest.approx(0.25)
    assert _resolve_cutoff_setting("1/10") == pytest.approx(0.1)
    with pytest.raises(ValueError, match="nao suportado"):
        _resolve_cutoff_setting("1/11")


def test_preview_semivariogram_uses_selected_cutoff(monkeypatch: pytest.MonkeyPatch) -> None:
    _ensure_pipeline_importable()
    import kriging_pipeline.variogram as variogram_module

    captured: dict[str, object] = {}

    def fake_fit_variogram(**kwargs):
        captured.update(kwargs)
        return {
            "best_model": "exponential",
            "experimental": {
                "maxlag": 123.0,
                "bin_centers": [10.0, 20.0, 30.0],
                "pairs_per_bin": [8, 9, 10],
            },
            "fit_metrics": {"nugget_sill_ratio": 0.15, "sse": 1.0},
        }

    monkeypatch.setattr(variogram_module, "fit_variogram", fake_fit_variogram)
    config = load_config()
    automatic = replace(
        config.automatic_flow,
        default_cutoff="1/5",
        models=(VariogramModel.EXPONENTIAL,),
    )
    config = replace(config, automatic_flow=automatic, variogram_classes=7)
    samples = gpd.GeoDataFrame(
        {"valor": list(range(30))},
        geometry=[Point(index * 10, (index % 5) * 10) for index in range(30)],
        crs="EPSG:31982",
    )

    result = preview_semivariogram(
        samples,
        "valor",
        config,
        transformation=Transformation.ORIGINAL,
    )

    assert captured["maxlag"] == pytest.approx(0.2)
    assert captured["n_lags"] == 7
    assert captured["candidate_models"] == ["exponential"]
    assert "nugget_sill_ratio_min" not in captured
    assert "nugget_sill_ratio_max" not in captured
    assert "nugget_sill_bounds_penalty_weight" not in captured
    assert result.modeling_records == 30
    assert result.variogram["best_model"] == "exponential"


def test_preview_semivariogram_forwards_manual_lag_step(monkeypatch: pytest.MonkeyPatch) -> None:
    _ensure_pipeline_importable()
    import kriging_pipeline.variogram as variogram_module

    captured: dict[str, object] = {}

    def fake_fit_variogram(**kwargs):
        captured.update(kwargs)
        return {
            "best_model": "exponential",
            "experimental": {
                "maxlag": 1000.0,
                "lag_step_m": kwargs["lag_step_m"],
                "lag_step_manual": True,
                "bin_centers": [100.0, 300.0, 500.0],
                "pairs_per_bin": [8, 9, 10],
            },
            "fit_metrics": {"nugget_sill_ratio": 0.15, "sse": 1.0},
        }

    monkeypatch.setattr(variogram_module, "fit_variogram", fake_fit_variogram)
    config = load_config()
    automatic = replace(
        config.automatic_flow,
        default_cutoff="1/4",
        models=(VariogramModel.EXPONENTIAL,),
    )
    config = replace(
        config,
        automatic_flow=automatic,
        variogram_classes=12,
        variogram_step_m=250.0,
        variogram_max_distance_m=1000.0,
    )
    samples = gpd.GeoDataFrame(
        {"valor": list(range(30))},
        geometry=[Point(index * 10, (index % 5) * 10) for index in range(30)],
        crs="EPSG:31982",
    )

    result = preview_semivariogram(
        samples,
        "valor",
        config,
        transformation=Transformation.ORIGINAL,
    )

    assert captured["lag_step_m"] == pytest.approx(250.0)
    assert captured["maxlag"] == pytest.approx(1000.0)
    assert result.variogram["experimental"]["lag_step_manual"] is True


def test_semivariogram_control_defaults_use_one_third_of_bounding_box_diagonal() -> None:
    samples = gpd.GeoDataFrame(
        {"valor": [1, 2]},
        geometry=[Point(0, 0), Point(300, 400)],
        crs="EPSG:31982",
    )

    lag_size, max_distance = suggest_semivariogram_controls(samples)

    assert max_distance == pytest.approx(500 / 3)
    assert lag_size == pytest.approx((500 / 3) / 15)
