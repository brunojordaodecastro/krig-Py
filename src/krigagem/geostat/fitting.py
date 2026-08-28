from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import LinAlgError, cho_factor, cho_solve

from krigagem.geostat.models import (
    VariogramParameters,
    gstat_range_derivative,
    unit_semivariance,
)


FloatArray: TypeAlias = NDArray[np.float64]


def _vector(values: ArrayLike, name: str) -> FloatArray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 1:
        raise ValueError(f"{name} deve ser um vetor unidimensional.")
    return result.copy()


@dataclass(frozen=True, slots=True)
class ExperimentalVariogram:
    distances_m: FloatArray
    semivariances: FloatArray
    pair_counts: FloatArray

    def __init__(self, distances_m: ArrayLike, semivariances: ArrayLike, pair_counts: ArrayLike) -> None:
        distances = _vector(distances_m, "distances_m")
        gamma = _vector(semivariances, "semivariances")
        pairs = _vector(pair_counts, "pair_counts")
        if len(distances) < 3 or len(distances) != len(gamma) or len(distances) != len(pairs):
            raise ValueError("O ajuste exige ao menos tres classes com vetores do mesmo tamanho.")
        if not np.all(np.isfinite(distances)) or np.any(distances <= 0):
            raise ValueError("As distancias do ajuste devem ser positivas e finitas.")
        if not np.all(np.isfinite(gamma)) or np.any(gamma < 0):
            raise ValueError("As semivariancias devem ser nao negativas e finitas.")
        if not np.all(np.isfinite(pairs)) or np.any(pairs <= 0):
            raise ValueError("As contagens de pares devem ser positivas e finitas.")
        object.__setattr__(self, "distances_m", distances)
        object.__setattr__(self, "semivariances", gamma)
        object.__setattr__(self, "pair_counts", pairs)

    @property
    def method7_weights(self) -> FloatArray:
        return self.pair_counts / self.distances_m**2


@dataclass(frozen=True, slots=True)
class VariogramFitResult:
    parameters: VariogramParameters
    weighted_sse: float
    iterations: int
    converged: bool
    singular: bool
    fixed_at_zero: tuple[str, ...]
    warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class InitialVariogramParameters:
    nugget: float
    partial_sill: float
    range_m: float
    extreme_class_count: int
    method: str

    def for_model(self, model) -> VariogramParameters:
        return VariogramParameters(model, self.nugget, self.partial_sill, self.range_m)


@dataclass(frozen=True, slots=True)
class _IterationResult:
    values: FloatArray
    weighted_sse: float
    iterations: int
    converged: bool
    singular: bool


def suggest_initial_variogram_parameters(
    data: ExperimentalVariogram,
    cutoff_m: float,
) -> InitialVariogramParameters:
    """Reproduce the robust automatic starting rule used by the R engine."""
    cutoff = float(cutoff_m)
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("O cutoff deve ser positivo e finito.")

    order = np.argsort(data.distances_m, kind="stable")
    semivariances = data.semivariances[order]
    extreme_count = min(3, max(2, int(np.ceil(len(semivariances) * 0.2))))
    initial_gamma = float(np.median(semivariances[:extreme_count]))
    final_gamma = float(np.median(semivariances[-extreme_count:]))
    nugget = max(0.0, initial_gamma)
    partial_sill = final_gamma - nugget
    contribution_method = (
        "mediana das ultimas classes menos a mediana das primeiras classes"
    )
    if not np.isfinite(partial_sill) or partial_sill <= 0:
        amplitude = float(np.max(semivariances) - np.min(semivariances))
        if np.isfinite(amplitude) and amplitude > 0:
            partial_sill = amplitude
        else:
            partial_sill = max(
                float(np.max(np.abs(semivariances))) * 0.5,
                float(np.sqrt(np.finfo(np.float64).eps)),
            )
        contribution_method = (
            "amplitude robusta de fallback porque a diferenca entre extremos nao foi positiva"
        )

    method = (
        f"automatico: pepita = mediana das {extreme_count} primeiras classes; "
        f"contribuicao = {contribution_method}; alcance inicial = cutoff / 3"
    )
    return InitialVariogramParameters(
        nugget=nugget,
        partial_sill=partial_sill,
        range_m=cutoff / 3.0,
        extreme_class_count=extreme_count,
        method=method,
    )


def _prediction(data: ExperimentalVariogram, values: FloatArray, model) -> FloatArray:
    shape = np.asarray(unit_semivariance(data.distances_m, model, values[2]))
    return values[0] + values[1] * shape


def weighted_sse_method7(
    data: ExperimentalVariogram,
    parameters: VariogramParameters,
) -> float:
    residuals = data.semivariances - np.asarray(
        parameters.nugget
        + parameters.partial_sill
        * unit_semivariance(data.distances_m, parameters.model, parameters.range_m)
    )
    return float(np.sum(data.method7_weights * residuals**2))


def _jacobian(data: ExperimentalVariogram, values: FloatArray, model) -> FloatArray:
    shape = np.asarray(unit_semivariance(data.distances_m, model, values[2]))
    range_derivative = values[1] * np.asarray(
        gstat_range_derivative(data.distances_m, model, values[2])
    )
    return np.column_stack((np.ones(len(data.distances_m)), shape, range_derivative))


def _fit_once(
    data: ExperimentalVariogram,
    model,
    start_values: FloatArray,
    active: NDArray[np.bool_],
    max_iterations: int,
    relative_tolerance: float,
    max_relative_step: float,
) -> _IterationResult:
    values = start_values.copy()
    old_sse = np.finfo(np.float64).max
    weights_sqrt = np.sqrt(data.method7_weights)

    for iteration in range(1, max_iterations + 1):
        current = _prediction(data, values, model)
        residuals = data.semivariances - current
        design = _jacobian(data, values, model)[:, active]
        weighted_design = design * weights_sqrt[:, np.newaxis]
        weighted_residuals = residuals * weights_sqrt
        normal_matrix = weighted_design.T @ weighted_design
        right_hand_side = weighted_design.T @ weighted_residuals
        try:
            factor = cho_factor(normal_matrix, lower=False, check_finite=False)
            step_active = cho_solve(factor, right_hand_side, check_finite=False)
        except LinAlgError:
            return _IterationResult(values, float("nan"), iteration, False, True)

        active_start = values[active]
        denominator = np.linalg.norm(active_start)
        ratio = np.inf if denominator == 0 else np.linalg.norm(step_active) / denominator
        bounded = ratio > max_relative_step
        if bounded:
            step_active = step_active * (max_relative_step / ratio)
        values[active] = active_start + step_active

        if not np.all(np.isfinite(values)) or values[2] <= 0:
            return _IterationResult(values, float("nan"), iteration, False, True)

        residuals_after = data.semivariances - _prediction(data, values, model)
        sse = float(np.sum(data.method7_weights * residuals_after**2))
        improvement = old_sse - sse
        if sse > np.finfo(np.float64).eps * 10.0:
            with np.errstate(over="ignore"):
                improvement = improvement / sse
        old_sse = sse
        if 0.0 <= improvement < relative_tolerance and not bounded:
            return _IterationResult(values, sse, iteration, True, False)

    return _IterationResult(values, old_sse, max_iterations, False, False)


def fit_variogram_method7(
    data: ExperimentalVariogram,
    initial: VariogramParameters,
    *,
    max_iterations: int = 200,
    relative_tolerance: float = 1.0e-5,
    max_relative_step: float = 0.2,
) -> VariogramFitResult:
    """Fit one gstat-compatible model using fixed N(h)/h^2 weights."""
    if max_iterations < 1:
        raise ValueError("max_iterations deve ser positivo.")
    if not 0 < relative_tolerance < 1:
        raise ValueError("relative_tolerance deve estar entre zero e um.")
    if not 0 < max_relative_step <= 1:
        raise ValueError("max_relative_step deve estar entre zero e um.")
    if initial.partial_sill <= 0:
        raise ValueError("A contribuicao estrutural inicial deve ser positiva.")

    values = np.asarray((initial.nugget, initial.partial_sill, initial.range_m), dtype=np.float64)
    active = np.asarray((True, True, True), dtype=np.bool_)
    fixed: list[str] = []
    total_iterations = 0
    result: _IterationResult | None = None

    for _ in range(3):
        result = _fit_once(
            data,
            initial.model,
            values,
            active,
            max_iterations,
            relative_tolerance,
            max_relative_step,
        )
        total_iterations += result.iterations
        values = result.values.copy()
        negative_sills = np.flatnonzero((values[:2] < 0) & active[:2])
        if len(negative_sills) == 0:
            break
        for index in negative_sills:
            active[index] = False
            values[index] = 0.0
            fixed.append("nugget" if index == 0 else "partial_sill")
        values[2] = initial.range_m

    assert result is not None
    warnings: list[str] = []
    if fixed:
        warnings.append("Parametro negativo fixado em zero, seguindo fit.variogram().")
    if result.singular:
        warnings.append("Modelo singular durante o ajuste.")
    elif not result.converged:
        warnings.append(f"Sem convergencia apos {max_iterations} iteracoes.")

    parameters = VariogramParameters(
        model=initial.model,
        nugget=max(0.0, float(values[0])),
        partial_sill=max(0.0, float(values[1])),
        range_m=float(values[2]),
    )
    final_sse = weighted_sse_method7(data, parameters) if np.isfinite(result.weighted_sse) else float("nan")
    return VariogramFitResult(
        parameters=parameters,
        weighted_sse=final_sse,
        iterations=total_iterations,
        converged=result.converged,
        singular=result.singular,
        fixed_at_zero=tuple(fixed),
        warnings=tuple(warnings),
    )
