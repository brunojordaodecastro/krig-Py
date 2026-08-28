from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ..diagnostics import flag_outliers, summarize_numeric
from ..io import read_points
from ..preprocessing import reproject_to_metric_crs
from ..spatial import adjust_resolution_to_grid_cap, build_buffer, build_convex_hull, intersect_masks
from .preparation import StagePublisher
from .results import DiagnosticResult, PreparationResult


def _prepare_points(points: Any, value_field: str, diagnostics_config: dict[str, Any]) -> tuple[Any, dict[str, Any], int]:
    prepared = points.copy()
    prepared[value_field] = pd.to_numeric(prepared[value_field], errors="coerce")
    prepared = prepared.dropna(subset=["geometry", value_field]).copy()
    outlier_flags = flag_outliers(
        prepared[value_field],
        method=diagnostics_config["outlier_method"],
        iqr_multiplier=float(diagnostics_config["iqr_multiplier"]),
        robust_zscore_threshold=float(diagnostics_config["robust_zscore_threshold"]),
    )
    prepared["is_outlier"] = outlier_flags.astype(bool)
    outlier_count = int(prepared["is_outlier"].sum())

    if diagnostics_config["outlier_action"] == "drop":
        modeling_points = prepared.loc[~prepared["is_outlier"]].copy()
    else:
        modeling_points = prepared.copy()

    diagnostics = summarize_numeric(prepared[value_field])
    diagnostics["outlier_count"] = outlier_count
    diagnostics["outlier_action"] = diagnostics_config["outlier_action"]
    diagnostics["modeling_sample_count"] = int(len(modeling_points))
    return modeling_points, diagnostics, outlier_count


def _resolve_mask(points: Any, buffer: Any, target_crs: str, config: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    strategy = str(config.get("mask_strategy", "file" if config.get("mask_path") else "none")).lower()
    combine_mode = str(config.get("mask_combine_mode", "intersection")).lower()
    metadata = {
        "strategy": strategy,
        "combine_mode": combine_mode,
        "source_path": None,
        "source_layer": None,
        "municipality_code": None,
    }

    if strategy == "none":
        return buffer, metadata

    if strategy == "file":
        mask_path = config.get("mask_path")
        if not mask_path:
            raise ValueError("mask_strategy='file' exige preprocessing.mask_path.")
        external_mask = read_points(Path(mask_path), layer=config.get("mask_layer"))
        if external_mask.crs is None:
            raise ValueError("A camada de mascara nao possui CRS definido.")
        external_mask_metric, _ = reproject_to_metric_crs(external_mask, target_crs)
        metadata["source_path"] = str(mask_path)
        metadata["source_layer"] = config.get("mask_layer")
        if combine_mode == "mask_only":
            return external_mask_metric, metadata
        return intersect_masks(buffer, external_mask_metric), metadata

    if strategy == "municipal_boundary":
        boundaries_path = config.get("municipal_boundaries_path")
        if not boundaries_path:
            raise ValueError("mask_strategy='municipal_boundary' exige preprocessing.municipal_boundaries_path.")
        boundaries_layer = config.get("municipal_boundaries_layer")
        boundary_code_field = str(config.get("municipal_boundary_code_field", "CD_MUN"))
        point_code_field = str(config.get("municipality_code_field_in_points", "cd_mun"))
        municipality_code = config.get("municipality_code")
        if not municipality_code:
            if point_code_field not in points.columns:
                raise ValueError(
                    "Nao foi possivel inferir o codigo do municipio na camada de pontos. "
                    f"Campo ausente: {point_code_field}"
                )
            codes = points[point_code_field].dropna().astype(str).str.strip().unique().tolist()
            if not codes:
                raise ValueError("Nao foi possivel inferir o codigo do municipio a partir da camada de pontos.")
            municipality_code = codes[0]
        municipality_code = str(municipality_code).strip()

        boundaries = read_points(Path(boundaries_path), layer=boundaries_layer)
        if boundary_code_field not in boundaries.columns:
            raise ValueError(f"Campo '{boundary_code_field}' nao encontrado na malha municipal.")
        municipal_mask = boundaries.loc[boundaries[boundary_code_field].astype(str).str.strip() == municipality_code].copy()
        if municipal_mask.empty:
            raise ValueError(f"Municipio '{municipality_code}' nao encontrado na malha municipal.")
        municipal_mask = municipal_mask.dissolve().reset_index(drop=True)
        if municipal_mask.crs is None:
            raise ValueError("A malha municipal nao possui CRS definido.")
        municipal_mask_metric, _ = reproject_to_metric_crs(municipal_mask, target_crs)
        metadata["source_path"] = str(boundaries_path)
        metadata["source_layer"] = boundaries_layer
        metadata["municipality_code"] = municipality_code
        if combine_mode == "mask_only":
            return municipal_mask_metric, metadata
        return intersect_masks(buffer, municipal_mask_metric), metadata

    raise ValueError(f"Estrategia de mascara desconhecida: {strategy}")


def run_diagnostic_stage(
    prepared: PreparationResult,
    value_field: str,
    config: dict[str, Any],
    publish: StagePublisher,
) -> DiagnosticResult:
    publish("Diagnostico", "Preparando valores e marcando outliers.", None)
    modeling_points, diagnostics, outlier_count = _prepare_points(
        prepared.points_metric,
        value_field,
        config["diagnostics"],
    )
    if len(modeling_points) < 3:
        raise ValueError("Nao ha amostras suficientes apos limpeza e marcacao de outliers.")

    publish("Diagnostico", "Preparando limite e mascara de interpolacao.", None)
    hull = build_convex_hull(modeling_points)
    buffer = build_buffer(hull, float(config["preprocessing"]["buffer_distance_m"]))
    mask_used, mask_metadata = _resolve_mask(
        prepared.points_metric,
        buffer,
        prepared.target_crs,
        config["preprocessing"],
    )
    grid_resolution = adjust_resolution_to_grid_cap(
        mask_used,
        float(config["preprocessing"]["grid_resolution_m"]),
        int(config["preprocessing"]["max_grid_points"]),
    )
    return DiagnosticResult(
        modeling_points,
        diagnostics,
        outlier_count,
        hull,
        buffer,
        mask_used,
        mask_metadata,
        grid_resolution,
    )
