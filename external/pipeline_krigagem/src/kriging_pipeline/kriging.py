from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from .variogram import evaluate_variogram_model

try:
    from scipy.spatial import cKDTree
except ImportError:  # pragma: no cover
    cKDTree = None


def _covariance(distances: np.ndarray, model: dict[str, Any]) -> np.ndarray:
    params = model["best_params"]
    sill = float(params["sill"])
    gamma = evaluate_variogram_model(
        distances,
        model["best_model"],
        float(params["nugget"]),
        sill,
        float(params["range"]),
    )
    covariance = sill - gamma
    covariance = np.where(distances == 0.0, sill, covariance)
    return covariance


def ordinary_kriging_predict(
    coordinates: np.ndarray,
    values: np.ndarray,
    target: np.ndarray,
    variogram_model: dict[str, Any],
    min_points: int,
    max_points: int,
    tree: Any = None,
    exclude_index: int | None = None,
    max_distance: float | None = None,
) -> tuple[float, float, int]:
    if tree is not None:
        k = min(max_points + (1 if exclude_index is not None else 0), len(coordinates))
        nearest_distances, nearest = tree.query(target, k=k)
        selected = np.atleast_1d(nearest).astype(int)
        selected_distances = np.atleast_1d(nearest_distances).astype(float)
        valid = np.isfinite(selected_distances) & (selected < len(coordinates))
        if max_distance is not None:
            valid &= selected_distances <= float(max_distance)
        selected = selected[valid]
    else:
        distances_to_target = np.sqrt(np.sum(np.square(coordinates - target), axis=1))
        candidates = np.arange(len(coordinates))
        if max_distance is not None:
            candidates = candidates[distances_to_target <= float(max_distance)]
        order = candidates[np.argsort(distances_to_target[candidates])]
        selected = order[: min(max_points + (1 if exclude_index is not None else 0), len(order))]

    if exclude_index is not None:
        selected = selected[selected != exclude_index]
    selected = selected[: min(max_points, len(selected))]

    if len(selected) < max(3, min_points):
        raise ValueError("Quantidade insuficiente de vizinhos para a krigagem.")

    coords = coordinates[selected]
    vals = values[selected]
    n = len(vals)

    pairwise = np.sqrt(np.sum(np.square(coords[:, None, :] - coords[None, :, :]), axis=2))
    covariance_matrix = _covariance(pairwise, variogram_model)

    system = np.zeros((n + 1, n + 1), dtype=float)
    system[:n, :n] = covariance_matrix
    system[:n, n] = 1.0
    system[n, :n] = 1.0

    target_dist = np.sqrt(np.sum(np.square(coords - target), axis=1))
    rhs = np.zeros(n + 1, dtype=float)
    rhs[:n] = _covariance(target_dist, variogram_model)
    rhs[n] = 1.0

    try:
        solution = np.linalg.solve(system, rhs)
    except np.linalg.LinAlgError:
        solution = np.linalg.pinv(system) @ rhs

    weights = solution[:n]
    lagrange = solution[n]
    prediction = float(np.dot(weights, vals))
    variance = float(max(variogram_model["best_params"]["sill"] - np.dot(weights, rhs[:n]) - lagrange, 0.0))
    return prediction, variance, n


def ordinary_kriging_grid(
    points: gpd.GeoDataFrame,
    value_field: str,
    grid: gpd.GeoDataFrame,
    variogram_model: dict[str, Any],
    min_points: int,
    max_points: int,
    max_distance: float | None = None,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    return ordinary_kriging_grid_blocks(
        points=points,
        value_field=value_field,
        grid_blocks=(grid,),
        total_points=len(grid),
        variogram_model=variogram_model,
        min_points=min_points,
        max_points=max_points,
        max_distance=max_distance,
        block_size=len(grid),
    )


def _predict_block(
    coordinates: np.ndarray,
    values: np.ndarray,
    targets: np.ndarray,
    variogram_model: dict[str, Any],
    min_points: int,
    max_points: int,
    tree: Any,
    max_distance: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if tree is None or max_distance is not None:
        rows = []
        for target in targets:
            try:
                rows.append(
                    ordinary_kriging_predict(
                        coordinates,
                        values,
                        target,
                        variogram_model,
                        min_points=min_points,
                        max_points=max_points,
                        tree=tree,
                        max_distance=max_distance,
                    )
                )
            except ValueError:
                rows.append((np.nan, np.nan, 0))
        if not rows:
            return np.asarray([]), np.asarray([]), np.asarray([], dtype=int)
        predictions, variances, neighbors = zip(*rows)
        return np.asarray(predictions), np.asarray(variances), np.asarray(neighbors, dtype=int)

    neighbor_count = min(max_points, len(coordinates))
    if neighbor_count < max(3, min_points):
        size = len(targets)
        return np.full(size, np.nan), np.full(size, np.nan), np.zeros(size, dtype=int)

    _, nearest = tree.query(targets, k=neighbor_count)
    nearest = np.asarray(nearest, dtype=int)
    if nearest.ndim == 1:
        nearest = nearest.reshape(len(targets), neighbor_count)
    neighbor_coordinates = coordinates[nearest]
    neighbor_values = values[nearest]

    pairwise = np.sqrt(
        np.sum(
            np.square(neighbor_coordinates[:, :, None, :] - neighbor_coordinates[:, None, :, :]),
            axis=3,
        )
    )
    covariance_matrix = _covariance(pairwise, variogram_model)
    systems = np.zeros((len(targets), neighbor_count + 1, neighbor_count + 1), dtype=float)
    systems[:, :neighbor_count, :neighbor_count] = covariance_matrix
    systems[:, :neighbor_count, neighbor_count] = 1.0
    systems[:, neighbor_count, :neighbor_count] = 1.0

    target_distances = np.sqrt(np.sum(np.square(neighbor_coordinates - targets[:, None, :]), axis=2))
    rhs = np.zeros((len(targets), neighbor_count + 1), dtype=float)
    rhs[:, :neighbor_count] = _covariance(target_distances, variogram_model)
    rhs[:, neighbor_count] = 1.0

    try:
        solutions = np.linalg.solve(systems, rhs[..., None])[..., 0]
    except np.linalg.LinAlgError:
        return _predict_block(
            coordinates,
            values,
            targets,
            variogram_model,
            min_points,
            max_points,
            tree=None,
            max_distance=max_distance,
        )

    weights = solutions[:, :neighbor_count]
    lagrange = solutions[:, neighbor_count]
    predictions = np.einsum("ij,ij->i", weights, neighbor_values)
    covariance_weighted = np.einsum("ij,ij->i", weights, rhs[:, :neighbor_count])
    sill = float(variogram_model["best_params"]["sill"])
    variances = np.maximum(sill - covariance_weighted - lagrange, 0.0)
    return predictions, variances, np.full(len(targets), neighbor_count, dtype=int)


def ordinary_kriging_grid_blocks(
    points: gpd.GeoDataFrame,
    value_field: str,
    grid_blocks: Iterable[gpd.GeoDataFrame],
    total_points: int,
    variogram_model: dict[str, Any],
    min_points: int,
    max_points: int,
    max_distance: float | None = None,
    block_size: int | None = None,
    workers: int = 1,
    progress_callback: Callable[[int, int], None] | None = None,
    result_callback: Callable[[gpd.GeoDataFrame], None] | None = None,
    collect_results: bool = True,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    if isinstance(workers, bool) or workers < 1:
        raise ValueError("workers deve ser um inteiro positivo.")

    coordinates = np.column_stack([points.geometry.x.to_numpy(), points.geometry.y.to_numpy()]).astype(float)
    values = points[value_field].to_numpy(dtype=float)
    tree = cKDTree(coordinates) if cKDTree is not None else None

    completed = 0
    processed_blocks = 0
    results: list[gpd.GeoDataFrame] = []
    result_crs = points.crs
    estimated_points = 0
    unestimated_points = 0
    prediction_min: float | None = None
    prediction_max: float | None = None
    variance_min: float | None = None
    variance_max: float | None = None

    def consume(
        grid: gpd.GeoDataFrame,
        calculated: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        nonlocal completed, processed_blocks, result_crs
        nonlocal estimated_points, unestimated_points
        nonlocal prediction_min, prediction_max, variance_min, variance_max

        predictions, variances, neighbors_used = calculated
        result_crs = grid.crs
        result_block = grid.copy()
        result_block["prediction"] = predictions
        result_block["variance"] = variances
        result_block["neighbors_used"] = neighbors_used
        if collect_results:
            results.append(result_block)
        if result_callback is not None:
            result_callback(result_block)

        valid_predictions = np.isfinite(predictions)
        valid_variances = np.isfinite(variances)
        estimated_points += int(np.sum(valid_predictions))
        unestimated_points += int(len(predictions) - np.sum(valid_predictions))
        if np.any(valid_predictions):
            block_min = float(np.nanmin(predictions))
            block_max = float(np.nanmax(predictions))
            prediction_min = block_min if prediction_min is None else min(prediction_min, block_min)
            prediction_max = block_max if prediction_max is None else max(prediction_max, block_max)
        if np.any(valid_variances):
            block_min = float(np.nanmin(variances))
            block_max = float(np.nanmax(variances))
            variance_min = block_min if variance_min is None else min(variance_min, block_min)
            variance_max = block_max if variance_max is None else max(variance_max, block_max)

        completed += len(result_block)
        processed_blocks += 1
        if progress_callback is not None:
            progress_callback(completed, total_points)

    def calculate(grid: gpd.GeoDataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        targets = np.column_stack([grid.geometry.x.to_numpy(), grid.geometry.y.to_numpy()]).astype(float)
        return _predict_block(
            coordinates,
            values,
            targets,
            variogram_model,
            min_points,
            max_points,
            tree,
            max_distance,
        )

    if workers == 1:
        for grid in grid_blocks:
            if not grid.empty:
                consume(grid, calculate(grid))
    else:
        iterator = iter(grid_blocks)
        pending: deque[tuple[gpd.GeoDataFrame, Future[tuple[np.ndarray, np.ndarray, np.ndarray]]]] = deque()
        exhausted = False
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="kriging") as executor:
            while pending or not exhausted:
                while len(pending) < workers and not exhausted:
                    try:
                        grid = next(iterator)
                    except StopIteration:
                        exhausted = True
                        break
                    if grid.empty:
                        continue
                    pending.append((grid, executor.submit(calculate, grid)))
                if pending:
                    grid, future = pending.popleft()
                    consume(grid, future.result())

    if results:
        result = gpd.GeoDataFrame(
            pd.concat(results, ignore_index=True),
            geometry="geometry",
            crs=result_crs,
        )
    else:
        result = gpd.GeoDataFrame(
            {
                "grid_id": pd.Series(dtype="int64"),
                "prediction": pd.Series(dtype="float64"),
                "variance": pd.Series(dtype="float64"),
                "neighbors_used": pd.Series(dtype="int64"),
            },
            geometry=[],
            crs=result_crs,
        )

    summary = {
        "status": "ok",
        "estimated_points": estimated_points,
        "unestimated_points": unestimated_points,
        "prediction_min": prediction_min,
        "prediction_max": prediction_max,
        "variance_min": variance_min,
        "variance_max": variance_max,
        "block_size": int(block_size) if block_size is not None else None,
        "workers": int(workers),
        "processed_blocks": processed_blocks,
    }
    return result, summary
