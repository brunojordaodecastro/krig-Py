from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.distance import pdist


_LOCAL_GSTOOLS_SRC = Path(r"E:\Users\LabFSG\Downloads\GSTools-main (2)\GSTools-main\src")


def _pairwise_distances(coordinates: np.ndarray) -> np.ndarray:
    return pdist(np.asarray(coordinates, dtype=float), metric="euclidean")


def _pairwise_semivariance(values: np.ndarray) -> np.ndarray:
    differences = pdist(np.asarray(values, dtype=float)[:, None], metric="euclidean")
    return 0.5 * np.square(differences)


def _resolve_maxlag(distances: np.ndarray, maxlag: str | float | int | None) -> float:
    if maxlag is None or maxlag == "auto":
        return float(np.quantile(distances, 0.6))
    if isinstance(maxlag, str):
        if maxlag == "median":
            return float(np.median(distances))
        if maxlag == "mean":
            return float(np.mean(distances))
        raise ValueError(f"maxlag invalido: {maxlag}")
    value = float(maxlag)
    if 0.0 < value < 1.0:
        return value * float(np.max(distances))
    return value


def _bin_experimental_variogram(
    distances: np.ndarray,
    semivariances: np.ndarray,
    n_lags: int,
    maxlag: float,
    estimator: str = "matheron",
    lag_step_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    estimator_name = str(estimator).strip().lower()
    if estimator_name not in {"matheron", "cressie"}:
        raise ValueError(f"Estimador de semivariograma nao suportado: {estimator}")

    valid = (
        np.isfinite(distances)
        & np.isfinite(semivariances)
        & (distances > 0)
        & (distances <= float(maxlag))
    )
    distances = distances[valid]
    semivariances = semivariances[valid]

    if lag_step_m is None:
        edges = np.linspace(0.0, maxlag, n_lags + 1)
    else:
        step = float(lag_step_m)
        if not np.isfinite(step) or step <= 0:
            raise ValueError("lag_step_m deve ser positivo e finito.")
        class_ratio = float(maxlag) / step
        rounded_ratio = round(class_ratio)
        exact_classes = int(
            rounded_ratio
            if np.isclose(class_ratio, rounded_ratio, rtol=1e-12, atol=1e-12)
            else class_ratio
        )
        if exact_classes < 1:
            raise ValueError("lag_step_m deve ser menor ou igual a maxlag.")
        edges = np.arange(exact_classes, dtype=float) * step
        edges = np.append(edges, float(maxlag))
    bin_centers: list[float] = []
    gamma_values: list[float] = []
    pairs_per_bin: list[int] = []

    bin_indices = np.digitize(distances, edges[1:-1], right=False)
    for index in range(len(edges) - 1):
        mask = bin_indices == index
        if not np.any(mask):
            continue
        bin_semivariances = semivariances[mask]
        pair_count = int(np.sum(mask))
        bin_centers.append(float(np.mean(distances[mask])))
        if estimator_name == "cressie":
            correction = 0.457 + 0.494 / pair_count + 0.045 / pair_count**2
            root_absolute_differences = np.power(2.0 * bin_semivariances, 0.25)
            gamma = 0.5 * float(np.mean(root_absolute_differences) ** 4) / correction
        else:
            gamma = float(np.mean(bin_semivariances))
        gamma_values.append(gamma)
        pairs_per_bin.append(pair_count)

    return np.asarray(bin_centers), np.asarray(gamma_values), np.asarray(pairs_per_bin)


def evaluate_variogram_model(distances: np.ndarray, model: str, nugget: float, sill: float, range_value: float) -> np.ndarray:
    h = np.asarray(distances, dtype=float)
    sill = max(float(sill), 1e-12)
    nugget = max(float(nugget), 0.0)
    partial_sill = max(sill - nugget, 1e-12)
    range_value = max(float(range_value), 1e-12)
    ratio = h / range_value

    if model == "spherical":
        values = np.where(
            h <= range_value,
            nugget + partial_sill * (1.5 * ratio - 0.5 * np.power(ratio, 3)),
            sill,
        )
    elif model == "exponential":
        values = nugget + partial_sill * (1.0 - np.exp(-3.0 * ratio))
    elif model == "gaussian":
        values = nugget + partial_sill * (1.0 - np.exp(-3.0 * np.square(ratio)))
    elif model == "linear":
        values = nugget + partial_sill * np.minimum(ratio, 1.0)
    else:
        raise ValueError(f"Modelo teorico nao suportado: {model}")

    values[h <= 0.0] = 0.0
    return np.minimum(values, sill)


def _validate_nugget_bounds(
    nugget_sill_ratio_min: float | None,
    nugget_sill_ratio_max: float | None,
) -> None:
    if nugget_sill_ratio_min is not None and nugget_sill_ratio_max is not None:
        if float(nugget_sill_ratio_min) > float(nugget_sill_ratio_max):
            raise ValueError("nugget_sill_ratio_min nao pode ser maior que nugget_sill_ratio_max.")


def _apply_nugget_ratio_bounds(
    nugget: float,
    sill: float,
    nugget_sill_ratio_min: float | None,
    nugget_sill_ratio_max: float | None,
) -> tuple[float, bool, bool]:
    if sill <= 0.0:
        return float(nugget), False, False
    bounded_nugget = float(nugget)
    floored = False
    capped = False
    if nugget_sill_ratio_min is not None:
        minimum_nugget = float(sill) * float(nugget_sill_ratio_min)
        floored = bounded_nugget < minimum_nugget
        bounded_nugget = max(bounded_nugget, minimum_nugget)
    if nugget_sill_ratio_max is not None:
        maximum_nugget = float(sill) * float(nugget_sill_ratio_max)
        capped = bounded_nugget > maximum_nugget
        bounded_nugget = min(bounded_nugget, maximum_nugget)
    return bounded_nugget, floored, capped


def _fit_record(
    bin_centers: np.ndarray,
    gamma_values: np.ndarray,
    pairs_per_bin: np.ndarray,
    model: str,
    nugget: float,
    sill: float,
    range_value: float,
    target_nugget_sill_ratio: float | None,
    target_nugget_sill_penalty_weight: float,
    nugget_sill_ratio_min: float | None,
    nugget_sill_ratio_max: float | None,
    nugget_sill_bounds_penalty_weight: float,
    fit_backend: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    nugget, nugget_sill_ratio_floored, nugget_sill_ratio_capped = _apply_nugget_ratio_bounds(
        nugget,
        sill,
        nugget_sill_ratio_min,
        nugget_sill_ratio_max,
    )
    fitted = evaluate_variogram_model(bin_centers, model, nugget, sill, range_value)
    residuals = gamma_values - fitted
    weights = np.maximum(pairs_per_bin.astype(float), 1.0)
    sse = float(np.sum(weights * np.square(residuals)))
    if sse <= 0:
        sse = 1e-12
    nugget_sill_ratio = float(nugget / sill) if sill > 0 else 0.0
    ideal_penalty = 0.0
    if target_nugget_sill_ratio is not None and target_nugget_sill_penalty_weight > 0.0:
        ideal_penalty = target_nugget_sill_penalty_weight * (
            nugget_sill_ratio - target_nugget_sill_ratio
        ) ** 2
    lower_excess = (
        max(float(nugget_sill_ratio_min) - nugget_sill_ratio, 0.0)
        if nugget_sill_ratio_min is not None
        else 0.0
    )
    upper_excess = (
        max(nugget_sill_ratio - float(nugget_sill_ratio_max), 0.0)
        if nugget_sill_ratio_max is not None
        else 0.0
    )
    lower_excess = 0.0 if lower_excess <= 1e-12 else lower_excess
    upper_excess = 0.0 if upper_excess <= 1e-12 else upper_excess
    within_bounds = lower_excess == 0.0 and upper_excess == 0.0
    bounds_penalty = nugget_sill_bounds_penalty_weight * (lower_excess + upper_excess) ** 2
    target_penalty = ideal_penalty + bounds_penalty
    fit_scale = float(np.sum(weights * np.square(gamma_values)))
    normalized_sse = sse / max(fit_scale, 1e-12)
    score = normalized_sse + target_penalty
    aic = float(len(bin_centers) * math.log(sse / len(bin_centers)) + 2 * 3)
    record = {
        "model": model,
        "nugget": float(nugget),
        "sill": float(sill),
        "range": float(range_value),
        "sse": sse,
        "normalized_sse": normalized_sse,
        "score": float(score),
        "aic": aic,
        "nugget_sill_ratio": nugget_sill_ratio,
        "target_nugget_sill_ratio": target_nugget_sill_ratio,
        "target_penalty": float(target_penalty),
        "ideal_penalty": float(ideal_penalty),
        "bounds_penalty": float(bounds_penalty),
        "nugget_sill_ratio_min": nugget_sill_ratio_min,
        "nugget_sill_ratio_max": nugget_sill_ratio_max,
        "nugget_sill_ratio_within_bounds": within_bounds,
        "nugget_sill_ratio_floored": nugget_sill_ratio_floored,
        "nugget_sill_ratio_capped": nugget_sill_ratio_capped,
        "nugget_sill_ratio_forced": nugget_sill_ratio_floored or nugget_sill_ratio_capped,
        "fit_backend": fit_backend,
    }
    if extra:
        record.update(extra)
    return record


def _ranking_key(item: dict[str, Any]) -> tuple[float, float, float, bool]:
    return (
        item["score"],
        item["sse"],
        item["aic"],
        not item["nugget_sill_ratio_within_bounds"],
    )


def _load_gstools() -> Any | None:
    try:
        import gstools as gs

        return gs
    except Exception:
        if _LOCAL_GSTOOLS_SRC.exists():
            sys.path.insert(0, str(_LOCAL_GSTOOLS_SRC))
            try:
                import gstools as gs

                return gs
            except Exception:
                return None
        return None


def _engine_range_from_gstools(model: str, len_scale: float) -> float:
    if model == "exponential":
        return 3.0 * float(len_scale)
    if model == "gaussian":
        return math.sqrt(12.0 / math.pi) * float(len_scale)
    return float(len_scale)


def _empirical_nugget_guess(
    bin_centers: np.ndarray,
    gamma_values: np.ndarray,
    pairs_per_bin: np.ndarray,
) -> float:
    valid = (
        np.isfinite(bin_centers)
        & np.isfinite(gamma_values)
        & np.isfinite(pairs_per_bin)
        & (gamma_values >= 0)
        & (pairs_per_bin > 0)
    )
    if not np.any(valid):
        return 1e-12

    order = np.argsort(bin_centers[valid])
    distances = bin_centers[valid][order][:3]
    gamma = gamma_values[valid][order][:3]
    weights = np.sqrt(pairs_per_bin[valid][order][:3].astype(float))
    positive = gamma[gamma > 0]
    scale = float(max(np.nanmax(gamma_values[valid]), np.nanmean(gamma_values[valid]), 1e-6))
    fallback = float(np.min(positive)) if len(positive) else scale * 1e-6
    estimate = fallback
    if len(distances) >= 2 and np.ptp(distances) > 0:
        design = np.column_stack((np.ones(len(distances)), distances))
        weighted_design = design * weights[:, None]
        weighted_gamma = gamma * weights
        intercept = float(np.linalg.lstsq(weighted_design, weighted_gamma, rcond=None)[0][0])
        if np.isfinite(intercept) and intercept > 0:
            estimate = intercept
    return float(np.clip(estimate, scale * 1e-9, scale * 0.8))


def _gstools_fit(
    bin_centers: np.ndarray,
    gamma_values: np.ndarray,
    pairs_per_bin: np.ndarray,
    candidate_models: list[str],
    target_nugget_sill_ratio: float | None = None,
    target_nugget_sill_penalty_weight: float = 0.0,
    nugget_sill_ratio_min: float | None = None,
    nugget_sill_ratio_max: float | None = None,
    nugget_sill_bounds_penalty_weight: float = 0.0,
    use_nugget: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    _validate_nugget_bounds(nugget_sill_ratio_min, nugget_sill_ratio_max)

    gs = _load_gstools()
    if gs is None:
        raise ImportError("GSTools nao esta disponivel para o ajuste do semivariograma.")
    classes = {
        "exponential": gs.Exponential,
        "gaussian": gs.Gaussian,
        "spherical": gs.Spherical,
    }
    candidates: list[dict[str, Any]] = []
    sill_guess = float(max(np.nanmax(gamma_values), np.nanmean(gamma_values), 1e-6))
    nugget_guess = (
        _empirical_nugget_guess(bin_centers, gamma_values, pairs_per_bin)
        if use_nugget
        else 0.0
    )
    var_guess = float(max(sill_guess - nugget_guess, sill_guess * 0.2, 1e-6))
    max_distance = float(max(np.nanmax(bin_centers), 1e-6))
    min_step = float(max(np.nanmin(np.diff(bin_centers)), max_distance / 100.0, 1e-6))
    sill_upper = float(max(np.nanmax(gamma_values) * 3.0, sill_guess * 2.0, 1e-6))
    nugget_floor = (
        max(nugget_guess * 1e-6, sill_guess * 1e-12, 1e-12)
        if use_nugget
        else 0.0
    )
    weights = np.sqrt(np.maximum(pairs_per_bin.astype(float), 1.0))

    for model_name in candidate_models:
        model_class = classes.get(model_name)
        if model_class is None:
            continue
        try:
            range_factor = _engine_range_from_gstools(model_name, 1.0)
            len_lower = min_step / range_factor
            len_upper = (max_distance * 2.0) / range_factor
            len_guess = min(max(float(np.nanmean(bin_centers)) / range_factor, len_lower), len_upper)
            model = model_class(
                dim=2,
                var=var_guess,
                len_scale=len_guess,
                nugget=nugget_guess,
            )
            model.set_arg_bounds(
                var=(1e-12, sill_upper),
                nugget=(nugget_floor, sill_upper * 0.95),
                len_scale=(len_lower, len_upper),
            )
            _, _, r2_score = model.fit_variogram(
                bin_centers,
                gamma_values,
                weights=weights,
                loss="soft_l1",
                max_eval=2000,
                return_r2=True,
                nugget=use_nugget,
            )
            nugget = float(max(model.nugget, nugget_floor))
            sill = float(max(model.sill, nugget + 1e-12))
            range_value = _engine_range_from_gstools(model_name, model.len_scale)
            if not all(np.isfinite(value) for value in (nugget, sill, range_value)):
                continue
            candidates.append(
                _fit_record(
                    bin_centers,
                    gamma_values,
                    pairs_per_bin,
                    model_name,
                    nugget,
                    sill,
                    range_value,
                    target_nugget_sill_ratio,
                    target_nugget_sill_penalty_weight,
                    nugget_sill_ratio_min,
                    nugget_sill_ratio_max,
                    nugget_sill_bounds_penalty_weight,
                    "gstools",
                    {"r2": float(r2_score)},
                )
            )
        except Exception:
            continue

    if not candidates:
        raise ValueError("Nao foi possivel ajustar modelos teoricos ao semivariograma com GSTools.")
    best = min(candidates, key=_ranking_key)
    return best, sorted(candidates, key=_ranking_key)


def _grid_search_fit(
    bin_centers: np.ndarray,
    gamma_values: np.ndarray,
    pairs_per_bin: np.ndarray,
    candidate_models: list[str],
    target_nugget_sill_ratio: float | None = None,
    target_nugget_sill_penalty_weight: float = 0.0,
    nugget_sill_ratio_min: float | None = None,
    nugget_sill_ratio_max: float | None = None,
    nugget_sill_bounds_penalty_weight: float = 0.0,
    use_nugget: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    _validate_nugget_bounds(nugget_sill_ratio_min, nugget_sill_ratio_max)

    sill_guess = float(max(np.nanmax(gamma_values), np.nanmean(gamma_values), 1e-6))
    range_guess = float(max(np.nanmax(bin_centers), 1e-6))
    if use_nugget:
        empirical_nugget = _empirical_nugget_guess(
            bin_centers, gamma_values, pairs_per_bin
        )
        empirical_fraction = float(np.clip(empirical_nugget / sill_guess, 1e-9, 0.95))
        nugget_fracs = sorted(
            {empirical_fraction, 0.01, 0.02, 0.05, 0.1, 0.12, 0.15, 0.18, 0.2, 0.25, 0.3, 0.5, 0.8}
        )
    else:
        nugget_fracs = [0.0]
    sill_scales = [0.6, 0.8, 1.0, 1.2, 1.5]
    range_scales = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]

    candidates: list[dict[str, Any]] = []
    for model in candidate_models:
        best_candidate: dict[str, Any] | None = None
        for nugget_frac in nugget_fracs:
            for sill_scale in sill_scales:
                for range_scale in range_scales:
                    sill = sill_guess * sill_scale
                    nugget = min(sill * nugget_frac, sill * 0.95)
                    range_value = range_guess * range_scale
                    record = _fit_record(
                        bin_centers,
                        gamma_values,
                        pairs_per_bin,
                        model,
                        nugget,
                        sill,
                        range_value,
                        target_nugget_sill_ratio,
                        target_nugget_sill_penalty_weight,
                        nugget_sill_ratio_min,
                        nugget_sill_ratio_max,
                        nugget_sill_bounds_penalty_weight,
                        "grid_search",
                    )
                    record_key = _ranking_key(record)
                    if best_candidate is None:
                        best_candidate = record
                    else:
                        best_key = _ranking_key(best_candidate)
                        if record_key < best_key:
                            best_candidate = record
        if best_candidate is not None:
            candidates.append(best_candidate)

    if not candidates:
        raise ValueError("Nao foi possivel ajustar modelos teoricos ao semivariograma.")
    best = min(candidates, key=_ranking_key)
    return best, sorted(candidates, key=_ranking_key)


def fit_variogram(
    coordinates: np.ndarray,
    values: np.ndarray,
    n_lags: int,
    maxlag: str | float | int | None,
    candidate_models: list[str],
    lag_step_m: float | None = None,
    target_nugget_sill_ratio: float | None = None,
    target_nugget_sill_penalty_weight: float = 0.0,
    nugget_sill_ratio_min: float | None = None,
    nugget_sill_ratio_max: float | None = None,
    nugget_sill_bounds_penalty_weight: float = 0.0,
    estimator: str = "matheron",
    use_nugget: bool = True,
) -> dict[str, Any]:
    if len(coordinates) < 3:
        raise ValueError("Sao necessarios ao menos 3 pontos para ajustar um semivariograma.")

    distances = _pairwise_distances(coordinates)
    semivariances = _pairwise_semivariance(values)
    valid_pairs = np.isfinite(distances) & np.isfinite(semivariances) & (distances > 0)
    distances = distances[valid_pairs]
    semivariances = semivariances[valid_pairs]

    if len(distances) == 0:
        raise ValueError("Nao ha pares validos para o semivariograma experimental.")

    resolved_maxlag = _resolve_maxlag(distances, maxlag)
    resolved_lag_step = None
    if lag_step_m is not None:
        resolved_lag_step = float(lag_step_m)
        if not np.isfinite(resolved_lag_step) or resolved_lag_step <= 0:
            raise ValueError("O tamanho do passo do semivariograma deve ser positivo.")
        if resolved_lag_step >= resolved_maxlag:
            raise ValueError("O tamanho do passo deve ser menor que a distancia maxima do semivariograma.")
        class_ratio = resolved_maxlag / resolved_lag_step
        rounded_ratio = round(class_ratio)
        derived_lags = int(
            rounded_ratio
            if np.isclose(class_ratio, rounded_ratio, rtol=1e-12, atol=1e-12)
            else class_ratio
        )
        if derived_lags > 1000:
            raise ValueError(
                "O tamanho do passo gera mais de 1000 classes; aumente o passo ou reduza o cutoff."
            )
    filtered_mask = distances <= resolved_maxlag
    distances = distances[filtered_mask]
    semivariances = semivariances[filtered_mask]

    bin_centers = np.array([])
    gamma_values = np.array([])
    pairs_per_bin = np.array([])
    effective_lags = int(n_lags)
    if resolved_lag_step is not None:
        effective_lags = derived_lags
        bin_centers, gamma_values, pairs_per_bin = _bin_experimental_variogram(
            distances,
            semivariances,
            n_lags=derived_lags,
            maxlag=resolved_maxlag,
            estimator=estimator,
            lag_step_m=resolved_lag_step,
        )
    else:
        for lag_count in range(n_lags, 1, -1):
            bin_centers, gamma_values, pairs_per_bin = _bin_experimental_variogram(
                distances,
                semivariances,
                n_lags=lag_count,
                maxlag=resolved_maxlag,
                estimator=estimator,
            )
            if len(bin_centers) >= 3:
                effective_lags = lag_count
                break

    if len(bin_centers) < 3:
        raise ValueError("O semivariograma experimental possui bins insuficientes para ajuste.")

    try:
        best, ranking = _gstools_fit(
            bin_centers,
            gamma_values,
            pairs_per_bin,
            candidate_models,
            target_nugget_sill_ratio=target_nugget_sill_ratio,
            target_nugget_sill_penalty_weight=target_nugget_sill_penalty_weight,
            nugget_sill_ratio_min=nugget_sill_ratio_min,
            nugget_sill_ratio_max=nugget_sill_ratio_max,
            nugget_sill_bounds_penalty_weight=nugget_sill_bounds_penalty_weight,
            use_nugget=use_nugget,
        )
    except Exception:
        best, ranking = _grid_search_fit(
            bin_centers,
            gamma_values,
            pairs_per_bin,
            candidate_models,
            target_nugget_sill_ratio=target_nugget_sill_ratio,
            target_nugget_sill_penalty_weight=target_nugget_sill_penalty_weight,
            nugget_sill_ratio_min=nugget_sill_ratio_min,
            nugget_sill_ratio_max=nugget_sill_ratio_max,
            nugget_sill_bounds_penalty_weight=nugget_sill_bounds_penalty_weight,
            use_nugget=use_nugget,
        )
    best_curve = evaluate_variogram_model(
        bin_centers,
        best["model"],
        best["nugget"],
        best["sill"],
        best["range"],
    )

    return {
        "status": "ok",
        "best_model": best["model"],
        "best_params": {
            "nugget": best["nugget"],
            "sill": best["sill"],
            "range": best["range"],
        },
        "candidate_models": candidate_models,
        "ranking": ranking,
        "experimental": {
            "bin_centers": bin_centers.tolist(),
            "gamma": gamma_values.tolist(),
            "pairs_per_bin": pairs_per_bin.tolist(),
            "maxlag": resolved_maxlag,
            "lag_step_m": (
                resolved_lag_step
                if resolved_lag_step is not None
                else float(resolved_maxlag) / float(max(effective_lags, 1))
            ),
            "lag_step_manual": resolved_lag_step is not None,
            "n_lags_effective": effective_lags,
            "estimator": str(estimator).strip().lower(),
        },
        "fitted_curve": best_curve.tolist(),
        "fit_metrics": {
            "sse": best["sse"],
            "score": best["score"],
            "aic": best["aic"],
            "nugget_sill_ratio": best["nugget_sill_ratio"],
            "target_nugget_sill_ratio": best["target_nugget_sill_ratio"],
            "target_penalty": best["target_penalty"],
            "ideal_penalty": best["ideal_penalty"],
            "bounds_penalty": best["bounds_penalty"],
            "nugget_sill_ratio_min": best["nugget_sill_ratio_min"],
            "nugget_sill_ratio_max": best["nugget_sill_ratio_max"],
            "nugget_sill_ratio_within_bounds": best["nugget_sill_ratio_within_bounds"],
            "nugget_sill_ratio_floored": best["nugget_sill_ratio_floored"],
            "nugget_sill_ratio_capped": best["nugget_sill_ratio_capped"],
            "nugget_sill_ratio_forced": best["nugget_sill_ratio_forced"],
            "fit_backend": best["fit_backend"],
            "r2": best.get("r2"),
            "use_nugget": bool(use_nugget),
        },
    }
