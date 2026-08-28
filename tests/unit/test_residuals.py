import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

from krigagem.diagnostics import (
    MoranResult,
    assess_residual_anisotropy,
    calculate_bias_correction,
    calculate_residual_metrics,
    calculate_residual_normality,
    return_to_original_scale,
)


def _moran(observed: float, p_value: float) -> MoranResult:
    return MoranResult(
        variable_used="residuo_modelagem",
        sample_count=20,
        k=8,
        observed=observed,
        expected=-1 / 19,
        variance=0.01,
        p_value=p_value,
        z_score=2.0,
        interpretation="",
        reference_status="",
        k_alert=None,
        source_positions=tuple(range(20)),
        neighbors=(),
        warnings=(),
    )


def test_log_return_uses_smearing_and_lognormal_variance() -> None:
    result = return_to_original_scale(
        np.log([10, 20]), [0.1, 0.2], "log", smearing_factor=1.1
    )

    np.testing.assert_allclose(result.predictions, [11, 22], rtol=1e-15)
    np.testing.assert_allclose(result.simple_inverse_predictions, [10, 20], rtol=1e-15)
    np.testing.assert_allclose(
        result.variances,
        [14.0640526502272, 130.884218708853],
        rtol=2e-14,
    )
    assert result.method == "fator de smearing de Duan fora do fold"


def test_log1p_return_never_creates_negative_prediction() -> None:
    result = return_to_original_scale(np.log1p([0, 9]), [0.1, 0.2], "log1p", 1.0)

    np.testing.assert_allclose(result.predictions, [0, 9], atol=1e-15)


def test_smearing_uses_only_finite_out_of_fold_residuals() -> None:
    residuals = [-0.2, -0.1, 0, 0.1, 0.2, 0.05, -0.05, 0.3, -0.3, 0.15, -0.15, np.nan]

    correction = calculate_bias_correction(residuals, "log").iloc[0]

    assert correction["residuos_usados"] == 11
    assert correction["fator_smearing"] == pytest.approx(1.01507832869432, rel=2e-15)
    with pytest.raises(ValueError, match="residuos validos suficientes"):
        calculate_bias_correction(residuals[:9], "log")


def test_residual_metrics_cover_modeling_and_original_scales() -> None:
    residuals = pd.DataFrame({
        "observado": [1.0, 2.0, 3.0],
        "predito": [1.2, 1.8, 3.1],
        "observado_original": [10.0, 20.0, 30.0],
        "predito_original": [12.0, 18.0, 31.0],
        "residuo_modelagem": [-0.2, 0.2, -0.1],
        "residuo_original": [-2.0, 2.0, -1.0],
    })

    metrics = calculate_residual_metrics(residuals)

    assert metrics["escala"].tolist() == ["modelagem", "original"]
    np.testing.assert_allclose(metrics["vies"], [1 / 30, 1 / 3])
    np.testing.assert_allclose(metrics["mae"], [1 / 6, 5 / 3])


def test_normality_handles_short_and_constant_residual_series() -> None:
    short = calculate_residual_normality([1, 2]).iloc[0]
    constant = calculate_residual_normality([1, 1, 1, 1]).iloc[0]

    assert short["n"] == 2 and np.isnan(short["shapiro_w"])
    assert constant["n"] == 4 and np.isnan(constant["assimetria"])
    assert np.isnan(constant["shapiro_w"])


def test_anisotropy_is_not_evaluated_without_residual_moran_trigger() -> None:
    coordinates = np.arange(20, dtype=float)
    residuals = gpd.GeoDataFrame(
        {"residuo_modelagem": np.sin(coordinates)},
        geometry=gpd.points_from_xy(coordinates, coordinates**2),
        crs=31982,
    )

    result = assess_residual_anisotropy(residuals, _moran(0.03, 0.4), "Exp")

    assert result.status.iloc[0]["avaliada"] == False  # noqa: E712
    assert result.directional_variograms is None
    assert result.directional_ranges is None
    assert "nao atenderam" in result.status.iloc[0]["conclusao"]


def test_directional_diagnostic_tolerates_duplicate_coordinates() -> None:
    x, y = np.meshgrid(np.arange(4) * 100.0, np.arange(4) * 100.0)
    x_values = np.append(x.ravel(), 0.0)
    y_values = np.append(y.ravel(), 0.0)
    residuals = gpd.GeoDataFrame(
        {"residuo_modelagem": np.sin(np.arange(len(x_values)) / 3)},
        geometry=gpd.points_from_xy(x_values, y_values),
        crs=31982,
    )

    result = assess_residual_anisotropy(residuals, _moran(0.2, 0.01), "Exp")

    assert bool(result.status.iloc[0]["avaliada"]) is True
    assert result.directional_variograms is not None
    assert (result.directional_variograms["distancia_m"] == 0).any()
    assert result.directional_ranges is not None
