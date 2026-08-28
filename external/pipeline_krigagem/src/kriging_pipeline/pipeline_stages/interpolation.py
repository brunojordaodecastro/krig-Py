from __future__ import annotations

from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from ..kriging import ordinary_kriging_grid_blocks
from ..spatial import build_grid_axes, iter_packed_regular_grid_blocks
from .preparation import StagePublisher
from .results import DiagnosticResult, InterpolationResult, ModelingResult


def run_interpolation_stage(
    diagnostic: DiagnosticResult,
    modeling: ModelingResult,
    value_field: str,
    config: dict[str, Any],
    publish: StagePublisher,
) -> InterpolationResult:
    block_size = int(config["kriging"].get("block_size", 10_000))
    workers = int(config["kriging"].get("workers", 1))
    xs, ys = build_grid_axes(diagnostic.mask_used, diagnostic.grid_resolution)
    candidate_points = int(len(ys) * len(xs))
    publish(
        "Krigagem",
        f"Iniciando a grade de {candidate_points:,} celulas candidatas em blocos.",
        0.0,
    )
    export_limit = int(config["output"].get("max_grid_export_points", 50_000))
    export_grid_points = bool(config["output"].get("export_grid_points", True))
    array_dtype = np.float64 if candidate_points <= export_limit else np.float32
    prediction = np.full((len(ys), len(xs)), np.nan, dtype=array_dtype)
    variance = np.full((len(ys), len(xs)), np.nan, dtype=array_dtype)
    prediction_flat = prediction.ravel()
    variance_flat = variance.ravel()
    processed_grid_points = 0
    captured_grid_points = 0
    capture_grid = export_grid_points
    captured_blocks: list[gpd.GeoDataFrame] = []

    def collect_predictions(result_block: Any) -> None:
        nonlocal processed_grid_points, captured_grid_points, capture_grid
        indices = result_block["grid_id"].to_numpy(dtype=np.intp)
        prediction_flat[indices] = result_block["prediction"].to_numpy(dtype=array_dtype)
        variance_flat[indices] = result_block["variance"].to_numpy(dtype=array_dtype)
        processed_grid_points += len(indices)
        if capture_grid:
            if captured_grid_points + len(result_block) <= export_limit:
                captured_blocks.append(result_block)
                captured_grid_points += len(result_block)
            else:
                captured_blocks.clear()
                capture_grid = False
        traversed_candidates = min(int(indices[-1]) + 1, candidate_points)
        publish(
            "Krigagem",
            f"Processadas {processed_grid_points:,} celulas validas; "
            f"{traversed_candidates:,} de {candidate_points:,} posicoes percorridas.",
            traversed_candidates / candidate_points,
        )

    grid, summary = ordinary_kriging_grid_blocks(
        points=diagnostic.modeling_points,
        value_field=value_field,
        grid_blocks=iter_packed_regular_grid_blocks(
            diagnostic.mask_used,
            diagnostic.grid_resolution,
            block_size,
        ),
        total_points=candidate_points,
        variogram_model=modeling.variogram,
        min_points=int(config["kriging"]["min_points"]),
        max_points=int(config["kriging"]["max_points"]),
        max_distance=config["kriging"].get("max_distance"),
        block_size=block_size,
        workers=workers,
        result_callback=collect_predictions,
        collect_results=False,
    )
    if summary["estimated_points"] + summary["unestimated_points"] == 0:
        raise ValueError("A mascara nao produziu celulas validas para a grade de krigagem.")
    if capture_grid and captured_blocks:
        grid = gpd.GeoDataFrame(
            pd.concat(captured_blocks, ignore_index=True),
            geometry="geometry",
            crs=diagnostic.modeling_points.crs,
        )
    publish(
        "Krigagem",
        f"Krigagem concluida em {processed_grid_points:,} celulas validas.",
        1.0,
    )
    summary.update(
        {
            "configured_block_size": int(config["kriging"].get("configured_block_size", block_size)),
            "hardware": config["kriging"].get("hardware"),
            "grid_candidate_points": candidate_points,
            "grid_points_exported": capture_grid,
            "grid_values_csv_exported": (
                bool(config["output"].get("export_grid_values_csv", True))
                and candidate_points <= export_limit
            ),
            "technical_grid_export_limit": export_limit,
        }
    )
    return InterpolationResult(grid, summary, prediction, variance)
