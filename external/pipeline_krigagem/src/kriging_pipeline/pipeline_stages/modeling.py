from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..cross_validation import select_cross_validated_variogram, spatial_kfold_cross_validation
from ..variogram import fit_variogram
from .preparation import StagePublisher
from .results import DiagnosticResult, ModelingResult


def _sample_points_for_variogram(
    points: Any,
    value_field: str,
    max_points_for_fit: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    total_points = len(points)
    if total_points <= max_points_for_fit:
        sampled = points
    else:
        sampled = points.sample(n=max_points_for_fit, random_state=42).sort_index()

    coordinates = np.column_stack([sampled.geometry.x.to_numpy(), sampled.geometry.y.to_numpy()]).astype(float)
    values = sampled[value_field].to_numpy(dtype=float)
    return coordinates, values, {
        "used_points": int(len(sampled)),
        "total_points": int(total_points),
        "sampled": bool(total_points > len(sampled)),
    }


def run_modeling_stage(
    diagnostic: DiagnosticResult,
    value_field: str,
    config: dict[str, Any],
    publish: StagePublisher,
) -> ModelingResult:
    modeling_points = diagnostic.modeling_points
    coordinates = np.column_stack(
        [modeling_points.geometry.x.to_numpy(), modeling_points.geometry.y.to_numpy()]
    ).astype(float)
    values = modeling_points[value_field].to_numpy(dtype=float)
    variogram_coordinates, variogram_values, variogram_sampling = _sample_points_for_variogram(
        modeling_points,
        value_field=value_field,
        max_points_for_fit=int(config["variogram"]["max_points_for_fit"]),
    )

    publish("Semivariograma", "Calculando o semivariograma experimental.", None)
    variogram = fit_variogram(
        coordinates=variogram_coordinates,
        values=variogram_values,
        n_lags=int(config["variogram"]["n_lags"]),
        maxlag=config["variogram"]["maxlag"],
        candidate_models=list(config["variogram"]["candidate_models"]),
        lag_step_m=config["variogram"].get("lag_step_m"),
        target_nugget_sill_ratio=config["variogram"].get("target_nugget_sill_ratio"),
        target_nugget_sill_penalty_weight=float(
            config["variogram"].get("target_nugget_sill_penalty_weight", 0.0)
        ),
        nugget_sill_ratio_min=config["variogram"].get("nugget_sill_ratio_min"),
        nugget_sill_ratio_max=config["variogram"].get("nugget_sill_ratio_max"),
        nugget_sill_bounds_penalty_weight=float(
            config["variogram"].get("nugget_sill_bounds_penalty_weight", 0.0)
        ),
        estimator=str(config["variogram"].get("estimator", "matheron")),
        use_nugget=bool(config["variogram"].get("use_nugget", True)),
    )
    variogram["sampling"] = variogram_sampling
    publish("Ajustes", "Selecionando o ajuste teorico Exp/Sph/Gau.", None)
    publish("Validacao cruzada", "Comparando modelos por validacao cruzada espacial.", None)

    fold_field = str(config["cross_validation"]["fold_field"])
    if fold_field not in modeling_points.columns:
        raise ValueError(f"A coluna de folds espaciais nao foi encontrada: {fold_field}")
    fold_ids = pd.to_numeric(modeling_points[fold_field], errors="coerce").to_numpy(dtype=float)
    if not np.all(np.isfinite(fold_ids)):
        raise ValueError("A coluna de folds espaciais possui valores invalidos.")
    cross_validation = spatial_kfold_cross_validation(
        coordinates=coordinates,
        values=values,
        fold_ids=fold_ids.astype(int),
        candidates=variogram["ranking"],
        min_points=int(config["cross_validation"]["min_points"]),
        max_points=int(config["cross_validation"]["max_points"]),
        max_distance=config["cross_validation"].get("max_distance"),
        minimum_coverage_pct=float(config["cross_validation"]["minimum_coverage_pct"]),
        seed=int(config["cross_validation"]["seed"]),
    )
    selected_variogram = select_cross_validated_variogram(
        variogram,
        cross_validation,
        prefer_cross_validation=bool(config["cross_validation"].get("select_model", False)),
    )
    return ModelingResult(selected_variogram, cross_validation)
