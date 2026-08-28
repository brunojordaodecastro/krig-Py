import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Polygon

from kriging_pipeline.cross_validation import (
    select_cross_validated_variogram,
    spatial_kfold_cross_validation,
)
from kriging_pipeline.kriging import ordinary_kriging_grid, ordinary_kriging_grid_blocks, ordinary_kriging_predict
from kriging_pipeline.spatial import (
    build_regular_grid,
    intersect_masks,
    iter_packed_regular_grid_blocks,
    iter_regular_grid_blocks,
)


def test_active_kriging_variance_matches_gstat_spherical_reference() -> None:
    samples = np.asarray(
        [[0, 0], [100, 0], [0, 100], [100, 100], [50, 150], [150, 50], [180, 160]],
        dtype=float,
    )
    values = np.asarray([1, 2, 3, 4, 5, 2.5, 4.2], dtype=float)
    model = {
        "best_model": "spherical",
        "best_params": {"nugget": 0.2, "sill": 1.7, "range": 100.0},
    }

    prediction, variance, neighbors = ordinary_kriging_predict(
        samples,
        values,
        np.asarray([50, 50], dtype=float),
        model,
        min_points=1,
        max_points=len(samples),
    )

    assert neighbors == len(samples)
    assert prediction == pytest.approx(2.7991992759267794, rel=1e-12, abs=1e-12)
    assert variance == pytest.approx(1.732268770561161, rel=1e-12, abs=1e-12)


def test_mask_intersection_rejects_disjoint_areas() -> None:
    primary = gpd.GeoDataFrame(
        geometry=[Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])],
        crs=31983,
    )
    secondary = gpd.GeoDataFrame(
        geometry=[Polygon([(20, 20), (30, 20), (30, 30), (20, 30)])],
        crs=31983,
    )

    with pytest.raises(ValueError, match="nao intercepta"):
        intersect_masks(primary, secondary)


def test_spatial_cross_validation_compares_every_candidate() -> None:
    xs, ys = np.meshgrid(np.arange(6) * 100.0, np.arange(5) * 100.0)
    coordinates = np.column_stack((xs.ravel(), ys.ravel()))
    values = 2.0 + coordinates[:, 0] / 500.0 + coordinates[:, 1] / 700.0
    folds = np.tile([1, 2, 3], 10)
    candidates = [
        {"model": "exponential", "nugget": 0.1, "sill": 1.5, "range": 300.0},
        {"model": "spherical", "nugget": 0.1, "sill": 1.5, "range": 300.0},
        {"model": "gaussian", "nugget": 0.1, "sill": 1.5, "range": 300.0},
    ]

    result = spatial_kfold_cross_validation(
        coordinates,
        values,
        folds,
        candidates,
        min_points=3,
        max_points=8,
        minimum_coverage_pct=90.0,
        seed=123,
    )

    assert result["method"] == "spatial_kfold"
    assert result["folds"] == 3
    assert result["seed"] == 123
    assert {item["model"] for item in result["models"]} == {
        "exponential",
        "spherical",
        "gaussian",
    }
    assert all(item["predictions_count"] == len(values) for item in result["models"])
    eligible = [item for item in result["models"] if item["eligible"]]
    assert result["best_model"] == min(eligible, key=lambda item: item["ranking"])["model"]


def test_cross_validated_model_replaces_fit_winner() -> None:
    variogram = {
        "best_model": "spherical",
        "best_params": {"nugget": 0.1, "sill": 1.5, "range": 200.0},
        "fit_metrics": {"sse": 1.0},
        "ranking": [
            {"model": "spherical", "nugget": 0.1, "sill": 1.5, "range": 200.0, "sse": 1.0},
            {"model": "gaussian", "nugget": 0.2, "sill": 1.7, "range": 350.0, "sse": 1.2},
        ],
        "experimental": {"bin_centers": [50.0, 100.0, 150.0]},
        "fitted_curve": [0.0, 0.0, 0.0],
    }
    validation = {
        "best_model": "gaussian",
        "models": [
            {"model": "spherical", "ranking": 2, "rmse": 2.0, "mae": 1.5, "coverage_pct": 100.0},
            {"model": "gaussian", "ranking": 1, "rmse": 1.0, "mae": 0.8, "coverage_pct": 100.0},
        ],
    }

    selected = select_cross_validated_variogram(variogram, validation)

    assert selected["fit_best_model"] == "spherical"
    assert selected["best_model"] == "gaussian"
    assert selected["best_params"] == {"nugget": 0.2, "sill": 1.7, "range": 350.0}
    assert selected["ranking"][0]["model"] == "gaussian"
    assert selected["ranking"][0]["recomendado"] is True
    assert selected["fitted_curve"] != [0.0, 0.0, 0.0]


def test_fit_winner_is_preserved_when_cross_validation_is_diagnostic() -> None:
    variogram = {
        "best_model": "exponential",
        "best_params": {"nugget": 0.1, "sill": 1.5, "range": 200.0},
        "fit_metrics": {"sse": 1.0},
        "ranking": [
            {"model": "exponential", "nugget": 0.1, "sill": 1.5, "range": 200.0, "sse": 1.0},
            {"model": "gaussian", "nugget": 0.2, "sill": 1.7, "range": 350.0, "sse": 1.2},
        ],
        "experimental": {"bin_centers": [50.0, 100.0, 150.0]},
        "fitted_curve": [0.0, 0.0, 0.0],
    }
    validation = {
        "best_model": "gaussian",
        "models": [
            {"model": "exponential", "ranking": 2, "rmse": 2.0, "mae": 1.5, "coverage_pct": 100.0},
            {"model": "gaussian", "ranking": 1, "rmse": 1.0, "mae": 0.8, "coverage_pct": 100.0},
        ],
    }

    selected = select_cross_validated_variogram(
        variogram,
        validation,
        prefer_cross_validation=False,
    )

    assert selected["best_model"] == "exponential"
    assert selected["best_params"] == {"nugget": 0.1, "sill": 1.5, "range": 200.0}
    assert selected["cross_validation_best_model"] == "gaussian"
    assert selected["selection_method"] == "weighted_variogram_fit"
    assert selected["ranking"][0]["model"] == "exponential"
    assert selected["ranking"][0]["recomendado"] is True


def test_active_kriging_respects_maximum_distance() -> None:
    coordinates = np.asarray([[0, 0], [0, 10], [10, 0], [10, 10]], dtype=float)
    values = np.asarray([1, 2, 3, 4], dtype=float)
    model = {
        "best_model": "spherical",
        "best_params": {"nugget": 0.1, "sill": 1.0, "range": 100.0},
    }

    with pytest.raises(ValueError, match="vizinhos"):
        ordinary_kriging_predict(
            coordinates,
            values,
            np.asarray([1000, 1000], dtype=float),
            model,
            min_points=3,
            max_points=4,
            max_distance=50.0,
        )


def test_regular_grid_blocks_match_complete_grid() -> None:
    mask = gpd.GeoDataFrame(
        geometry=[Polygon([(0, 0), (31, 0), (31, 21), (0, 21)])],
        crs=31983,
    )

    complete = build_regular_grid(mask, resolution_m=10.0)
    blocks = list(iter_regular_grid_blocks(mask, resolution_m=10.0, block_size=4))
    blocked = gpd.GeoDataFrame(
        pd.concat(blocks, ignore_index=True),
        geometry="geometry",
        crs=mask.crs,
    )

    assert len(blocks) > 1
    assert blocked["grid_id"].tolist() == complete["grid_id"].tolist()
    assert blocked.geometry.x.tolist() == complete.geometry.x.tolist()
    assert blocked.geometry.y.tolist() == complete.geometry.y.tolist()


def test_packed_regular_grid_blocks_preserve_cells_and_fill_blocks() -> None:
    mask = gpd.GeoDataFrame(
        geometry=[Polygon([(0, 0), (91, 0), (91, 51), (0, 51)])],
        crs=31983,
    )
    complete = build_regular_grid(mask, resolution_m=10.0)
    blocks = list(iter_packed_regular_grid_blocks(mask, resolution_m=10.0, block_size=7))
    packed = gpd.GeoDataFrame(
        pd.concat(blocks, ignore_index=True),
        geometry="geometry",
        crs=mask.crs,
    )

    assert all(len(block) == 7 for block in blocks[:-1])
    assert packed["grid_id"].tolist() == complete["grid_id"].tolist()
    assert packed.geometry.x.tolist() == complete.geometry.x.tolist()
    assert packed.geometry.y.tolist() == complete.geometry.y.tolist()


def test_block_kriging_matches_complete_grid_and_reports_cells() -> None:
    samples = gpd.GeoDataFrame(
        {"value": [1.0, 2.0, 3.0, 4.0, 2.5, 3.5]},
        geometry=gpd.points_from_xy([0, 100, 0, 100, 50, 150], [0, 0, 100, 100, 50, 50]),
        crs=31983,
    )
    grid = gpd.GeoDataFrame(
        {"grid_id": range(7)},
        geometry=gpd.points_from_xy([10, 30, 50, 70, 90, 110, 130], [40] * 7),
        crs=31983,
    )
    model = {
        "best_model": "spherical",
        "best_params": {"nugget": 0.1, "sill": 1.5, "range": 150.0},
    }
    progress: list[tuple[int, int]] = []

    complete, complete_summary = ordinary_kriging_grid(
        samples,
        "value",
        grid,
        model,
        min_points=3,
        max_points=6,
    )
    blocked, blocked_summary = ordinary_kriging_grid_blocks(
        samples,
        "value",
        (grid.iloc[start : start + 3].copy() for start in range(0, len(grid), 3)),
        total_points=len(grid),
        variogram_model=model,
        min_points=3,
        max_points=6,
        block_size=3,
        workers=2,
        progress_callback=lambda completed, total: progress.append((completed, total)),
    )

    np.testing.assert_allclose(blocked["prediction"], complete["prediction"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(blocked["variance"], complete["variance"], rtol=1e-11, atol=1e-11)
    assert blocked["neighbors_used"].tolist() == complete["neighbors_used"].tolist()
    assert blocked_summary["status"] == complete_summary["status"]
    for key in ("prediction_min", "prediction_max", "variance_min", "variance_max"):
        assert blocked_summary[key] == pytest.approx(complete_summary[key])
    assert blocked_summary["estimated_points"] == complete_summary["estimated_points"]
    assert blocked_summary["unestimated_points"] == complete_summary["unestimated_points"]
    assert blocked_summary["block_size"] == 3
    assert blocked_summary["workers"] == 2
    assert blocked_summary["processed_blocks"] == 3
    assert len(progress) == 3
    assert progress[-1] == (len(grid), len(grid))


def test_block_kriging_can_stream_results_without_collecting_grid() -> None:
    samples = gpd.GeoDataFrame(
        {"value": [1.0, 2.0, 3.0, 4.0, 2.5, 3.5]},
        geometry=gpd.points_from_xy([0, 100, 0, 100, 50, 150], [0, 0, 100, 100, 50, 50]),
        crs=31983,
    )
    grid = gpd.GeoDataFrame(
        {"grid_id": range(7)},
        geometry=gpd.points_from_xy([10, 30, 50, 70, 90, 110, 130], [40] * 7),
        crs=31983,
    )
    model = {
        "best_model": "spherical",
        "best_params": {"nugget": 0.1, "sill": 1.5, "range": 150.0},
    }
    streamed: list[gpd.GeoDataFrame] = []

    result, summary = ordinary_kriging_grid_blocks(
        samples,
        "value",
        (grid.iloc[start : start + 2].copy() for start in range(0, len(grid), 2)),
        total_points=len(grid),
        variogram_model=model,
        min_points=3,
        max_points=6,
        block_size=2,
        workers=2,
        result_callback=lambda block: streamed.append(block.copy()),
        collect_results=False,
    )

    assert result.empty
    assert sum(len(block) for block in streamed) == len(grid)
    assert pd.concat(streamed)["grid_id"].tolist() == grid["grid_id"].tolist()
    assert summary["estimated_points"] == len(grid)
    assert summary["unestimated_points"] == 0
