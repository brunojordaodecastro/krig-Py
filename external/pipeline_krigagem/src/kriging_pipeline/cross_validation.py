from __future__ import annotations

from typing import Any

import numpy as np

from .kriging import ordinary_kriging_predict
from .variogram import evaluate_variogram_model

try:
    from scipy.spatial import cKDTree
except ImportError:  # pragma: no cover
    cKDTree = None


def leave_one_out_cross_validation(
    coordinates: np.ndarray,
    values: np.ndarray,
    variogram_model: dict[str, Any],
    min_points: int,
    max_points: int,
    max_validation_points: int | None = None,
) -> dict[str, Any]:
    warnings: list[str] = []
    indices = np.arange(len(values))
    if max_validation_points is not None and len(indices) > max_validation_points:
        rng = np.random.default_rng(42)
        indices = np.sort(rng.choice(indices, size=max_validation_points, replace=False))
        warnings.append(
            f"Validacao cruzada executada em amostra de {len(indices)} pontos dentre {len(values)} para reduzir custo computacional."
        )

    predictions: list[float] = []
    variances: list[float] = []
    observed: list[float] = []
    tree = cKDTree(coordinates) if cKDTree is not None else None

    for index in indices:
        target = coordinates[index]
        if len(values) - 1 < max(3, min_points):
            warnings.append(f"Ponto {index} sem vizinhos suficientes para LOOCV.")
            continue

        prediction, variance, _ = ordinary_kriging_predict(
            coordinates,
            values,
            target,
            variogram_model,
            min_points=min_points,
            max_points=max_points,
            tree=tree,
            exclude_index=int(index),
        )
        predictions.append(prediction)
        variances.append(variance)
        observed.append(values[index])

    if not predictions:
        return {
            "status": "failed",
            "method": "leave_one_out",
            "message": "Nao foi possivel produzir previsoes na validacao cruzada.",
            "warnings": warnings,
        }

    obs = np.asarray(observed, dtype=float)
    pred = np.asarray(predictions, dtype=float)
    var = np.asarray(variances, dtype=float)
    err = pred - obs
    standardized = err / np.sqrt(np.where(var > 1e-12, var, np.nan))
    ss_res = np.sum(np.square(obs - pred))
    ss_tot = np.sum(np.square(obs - np.mean(obs))) if len(obs) > 1 else np.nan

    return {
        "status": "ok",
        "method": "leave_one_out",
        "predictions_count": int(len(pred)),
        "me": float(np.mean(err)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(np.square(err)))),
        "mse": float(np.mean(np.square(err))),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot and np.isfinite(ss_tot) and ss_tot > 0 else None,
        "msse": float(np.nanmean(standardized)) if np.isfinite(standardized).any() else None,
        "rmsse": float(np.sqrt(np.nanmean(np.square(standardized)))) if np.isfinite(standardized).any() else None,
        "warnings": warnings,
    }


def _candidate_model(candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        "best_model": str(candidate["model"]),
        "best_params": {
            "nugget": float(candidate["nugget"]),
            "sill": float(candidate["sill"]),
            "range": float(candidate["range"]),
        },
    }


def _validation_metrics(
    observed: np.ndarray,
    predicted: np.ndarray,
    variances: np.ndarray,
) -> dict[str, Any]:
    valid = np.isfinite(observed) & np.isfinite(predicted)
    count = int(np.sum(valid))
    total = int(len(observed))
    if count == 0:
        return {
            "predictions_count": 0,
            "total_count": total,
            "coverage_pct": 0.0,
            "me": None,
            "mae": None,
            "rmse": None,
            "mse": None,
            "correlation": None,
            "r2": None,
            "msse": None,
            "rmsse": None,
        }

    obs = observed[valid]
    pred = predicted[valid]
    var = variances[valid]
    errors = pred - obs
    usable_variance = np.isfinite(var) & (var > 1e-12)
    standardized = errors[usable_variance] / np.sqrt(var[usable_variance])
    correlation = None
    if len(obs) > 1 and np.std(obs, ddof=1) > 0 and np.std(pred, ddof=1) > 0:
        correlation = float(np.corrcoef(obs, pred)[0, 1])

    return {
        "predictions_count": count,
        "total_count": total,
        "coverage_pct": float(100.0 * count / total),
        "me": float(np.mean(errors)),
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "mse": float(np.mean(np.square(errors))),
        "correlation": correlation,
        "r2": float(correlation**2) if correlation is not None else None,
        "msse": float(np.mean(standardized)) if len(standardized) else None,
        "rmsse": float(np.sqrt(np.mean(np.square(standardized)))) if len(standardized) else None,
    }


def spatial_kfold_cross_validation(
    coordinates: np.ndarray,
    values: np.ndarray,
    fold_ids: np.ndarray,
    candidates: list[dict[str, Any]],
    *,
    min_points: int,
    max_points: int,
    minimum_coverage_pct: float,
    seed: int,
    max_distance: float | None = None,
) -> dict[str, Any]:
    coordinates = np.asarray(coordinates, dtype=float)
    values = np.asarray(values, dtype=float)
    fold_ids = np.asarray(fold_ids, dtype=int)
    if len(coordinates) != len(values) or len(values) != len(fold_ids):
        raise ValueError("Coordenadas, valores e folds devem possuir o mesmo tamanho.")
    if len(candidates) == 0:
        raise ValueError("A validacao cruzada exige ao menos um modelo candidato.")
    folds = np.unique(fold_ids)
    if len(folds) < 2:
        raise ValueError("A validacao cruzada espacial exige ao menos dois folds.")

    model_results: list[dict[str, Any]] = []
    for model_order, candidate in enumerate(candidates):
        model = _candidate_model(candidate)
        predictions = np.full(len(values), np.nan, dtype=float)
        variances = np.full(len(values), np.nan, dtype=float)
        warnings: list[str] = []

        for fold in folds:
            test_indexes = np.flatnonzero(fold_ids == fold)
            train_indexes = np.flatnonzero(fold_ids != fold)
            train_coordinates = coordinates[train_indexes]
            train_values = values[train_indexes]
            tree = cKDTree(train_coordinates) if cKDTree is not None else None
            missing = 0
            for index in test_indexes:
                try:
                    prediction, variance, _ = ordinary_kriging_predict(
                        train_coordinates,
                        train_values,
                        coordinates[index],
                        model,
                        min_points=min_points,
                        max_points=max_points,
                        tree=tree,
                        max_distance=max_distance,
                    )
                except ValueError:
                    missing += 1
                    continue
                predictions[index] = prediction
                variances[index] = variance
            if missing:
                warnings.append(f"{missing} amostra(s) sem vizinhos suficientes no fold {int(fold)}.")

        metrics = _validation_metrics(values, predictions, variances)
        model_results.append(
            {
                "model": model["best_model"],
                **metrics,
                "eligible": False,
                "ranking": None,
                "recomendado": False,
                "warnings": warnings,
                "model_order": model_order,
            }
        )

    eligible = [
        item
        for item in model_results
        if item["rmse"] is not None and item["coverage_pct"] >= float(minimum_coverage_pct)
    ]
    ordered = sorted(
        eligible,
        key=lambda item: (
            item["rmse"],
            item["mae"],
            abs(item["me"]),
            -item["correlation"] if item["correlation"] is not None else float("inf"),
            item["model_order"],
        ),
    )
    if not ordered:
        raise ValueError("Nenhum modelo atendeu a cobertura minima da validacao cruzada espacial.")
    for ranking, item in enumerate(ordered, start=1):
        item["eligible"] = True
        item["ranking"] = ranking
    ordered[0]["recomendado"] = True
    selected = ordered[0]
    for item in model_results:
        item.pop("model_order")

    return {
        "status": "ok",
        "method": "spatial_kfold",
        "folds": int(len(folds)),
        "seed": int(seed),
        "min_points": int(min_points),
        "max_points": int(max_points),
        "max_distance": float(max_distance) if max_distance is not None else None,
        "minimum_coverage_pct": float(minimum_coverage_pct),
        "best_model": selected["model"],
        "models": model_results,
        **{key: selected[key] for key in (
            "predictions_count", "total_count", "coverage_pct", "me", "mae", "rmse",
            "mse", "correlation", "r2", "msse", "rmsse", "warnings",
        )},
    }


def select_cross_validated_variogram(
    variogram: dict[str, Any],
    cross_validation: dict[str, Any],
    *,
    prefer_cross_validation: bool = True,
) -> dict[str, Any]:
    cross_validation_model = str(cross_validation["best_model"])
    selected_model = (
        cross_validation_model
        if prefer_cross_validation
        else str(variogram["best_model"])
    )
    candidates = [dict(candidate) for candidate in variogram["ranking"]]
    selected = next((item for item in candidates if item["model"] == selected_model), None)
    if selected is None:
        raise ValueError("O modelo recomendado nao possui ajuste de variograma correspondente.")

    validation_by_model = {item["model"]: item for item in cross_validation["models"]}
    ranked: list[dict[str, Any]] = []
    for fit_ranking, candidate in enumerate(candidates, start=1):
        validation = validation_by_model[candidate["model"]]
        candidate["fit_ranking"] = fit_ranking
        candidate["ranking"] = validation["ranking"]
        candidate["cv_rmse"] = validation.get("rmse")
        candidate["cv_mae"] = validation.get("mae")
        candidate["cv_me"] = validation.get("me")
        candidate["cv_r2"] = validation.get("r2")
        candidate["cv_rmsse"] = validation.get("rmsse")
        candidate["cv_coverage_pct"] = validation.get("coverage_pct")
        candidate["recomendado"] = candidate["model"] == selected_model
        ranked.append(candidate)
    if prefer_cross_validation:
        ranked.sort(
            key=lambda item: (
                item["ranking"] is None,
                item["ranking"] if item["ranking"] is not None else float("inf"),
                item["fit_ranking"],
            )
        )
    else:
        ranked.sort(key=lambda item: item["fit_ranking"])

    fit_metric_keys = tuple(variogram.get("fit_metrics", {}))
    result = dict(variogram)
    result["fit_best_model"] = variogram["best_model"]
    result["selection_method"] = (
        "spatial_kfold" if prefer_cross_validation else "weighted_variogram_fit"
    )
    result["cross_validation_best_model"] = cross_validation_model
    result["best_model"] = selected_model
    result["best_params"] = {
        "nugget": float(selected["nugget"]),
        "sill": float(selected["sill"]),
        "range": float(selected["range"]),
    }
    result["fit_metrics"] = {key: selected.get(key) for key in fit_metric_keys}
    result["ranking"] = ranked
    result["fitted_curve"] = evaluate_variogram_model(
        np.asarray(variogram["experimental"]["bin_centers"], dtype=float),
        selected_model,
        result["best_params"]["nugget"],
        result["best_params"]["sill"],
        result["best_params"]["range"],
    ).tolist()
    return result
