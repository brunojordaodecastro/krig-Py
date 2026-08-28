from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias
import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import LinAlgError, LinAlgWarning, solve
from scipy.spatial.distance import cdist

from krigagem.geostat.models import VariogramParameters, semivariance


FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class Neighborhood:
    nmin: int = 1
    nmax: int | None = None
    max_distance: float | None = None

    def __post_init__(self) -> None:
        if isinstance(self.nmin, bool) or not isinstance(self.nmin, int) or self.nmin < 1:
            raise ValueError("nmin deve ser um inteiro positivo.")
        if self.nmax is not None:
            if isinstance(self.nmax, bool) or not isinstance(self.nmax, int) or self.nmax < 1:
                raise ValueError("nmax deve ser um inteiro positivo ou None.")
            if self.nmin > self.nmax:
                raise ValueError("nmin nao pode exceder nmax.")
        if self.max_distance is not None and (
            not np.isfinite(self.max_distance) or self.max_distance <= 0
        ):
            raise ValueError("max_distance deve ser positivo, finito ou None.")


@dataclass(frozen=True, slots=True)
class KrigingResult:
    predictions: FloatArray
    variances: FloatArray
    available_neighbor_counts: IntArray
    used_neighbor_counts: IntArray
    neighbor_indices: tuple[IntArray, ...]
    weights: tuple[FloatArray, ...]
    lagrange_multipliers: FloatArray
    statuses: tuple[str, ...]


def _coordinates(values: ArrayLike, name: str) -> FloatArray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 2 or result.shape[0] == 0 or result.shape[1] == 0:
        raise ValueError(f"{name} deve ter formato (n, dimensoes) e nao pode ser vazio.")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} deve conter apenas coordenadas finitas.")
    return result


def _values(values: ArrayLike, expected_length: int) -> FloatArray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 1 or len(result) != expected_length:
        raise ValueError("Os valores devem formar um vetor com uma entrada por amostra.")
    if not np.all(np.isfinite(result)):
        raise ValueError("Os valores das amostras devem ser finitos.")
    return result


def _select_neighbors(
    distances: FloatArray,
    neighborhood: Neighborhood,
) -> tuple[IntArray, int]:
    if neighborhood.max_distance is None:
        candidates = np.arange(len(distances), dtype=np.int64)
    else:
        candidates = np.flatnonzero(distances <= neighborhood.max_distance).astype(np.int64)
    available = len(candidates)
    order = np.lexsort((candidates, distances[candidates]))
    selected = candidates[order]
    if neighborhood.nmax is not None:
        selected = selected[: neighborhood.nmax]
    return selected, available


def ordinary_kriging(
    sample_coordinates: ArrayLike,
    sample_values: ArrayLike,
    prediction_coordinates: ArrayLike,
    parameters: VariogramParameters,
    neighborhood: Neighborhood | None = None,
) -> KrigingResult:
    """Perform point ordinary kriging with deterministic local neighborhoods."""
    samples = _coordinates(sample_coordinates, "sample_coordinates")
    predictions_xy = _coordinates(prediction_coordinates, "prediction_coordinates")
    if samples.shape[1] != predictions_xy.shape[1]:
        raise ValueError("Amostras e predicoes devem ter o mesmo numero de dimensoes.")
    values = _values(sample_values, len(samples))
    neighborhood = neighborhood or Neighborhood()
    all_distances = cdist(predictions_xy, samples, metric="euclidean")

    count = len(predictions_xy)
    predictions = np.full(count, np.nan, dtype=np.float64)
    variances = np.full(count, np.nan, dtype=np.float64)
    available_counts = np.zeros(count, dtype=np.int64)
    used_counts = np.zeros(count, dtype=np.int64)
    multipliers = np.full(count, np.nan, dtype=np.float64)
    indices_by_prediction: list[IntArray] = []
    weights_by_prediction: list[FloatArray] = []
    statuses: list[str] = []

    for prediction_index, distances in enumerate(all_distances):
        selected, available = _select_neighbors(distances, neighborhood)
        available_counts[prediction_index] = available
        used_counts[prediction_index] = len(selected)
        indices_by_prediction.append(selected.copy())
        if available < neighborhood.nmin:
            weights_by_prediction.append(np.asarray([], dtype=np.float64))
            statuses.append("insufficient_neighbors")
            continue

        selected_coordinates = samples[selected]
        sample_lags = cdist(selected_coordinates, selected_coordinates, metric="euclidean")
        target_lags = distances[selected]
        size = len(selected)
        system = np.zeros((size + 1, size + 1), dtype=np.float64)
        system[:size, :size] = np.asarray(semivariance(sample_lags, parameters))
        system[:size, size] = 1.0
        system[size, :size] = 1.0
        right_hand_side = np.append(np.asarray(semivariance(target_lags, parameters)), 1.0)

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", LinAlgWarning)
                solution = solve(
                    system,
                    right_hand_side,
                    assume_a="sym",
                    check_finite=False,
                )
        except (LinAlgError, LinAlgWarning):
            weights_by_prediction.append(np.asarray([], dtype=np.float64))
            statuses.append("singular_system")
            continue

        kriging_weights = np.asarray(solution[:size], dtype=np.float64)
        multiplier = float(solution[size])
        prediction = float(kriging_weights @ values[selected])
        variance = float(kriging_weights @ right_hand_side[:size] + multiplier)
        if -np.sqrt(np.finfo(np.float64).eps) < variance < 0:
            variance = 0.0
        if not np.isfinite(prediction) or not np.isfinite(variance) or variance < 0:
            weights_by_prediction.append(kriging_weights)
            multipliers[prediction_index] = multiplier
            statuses.append("invalid_result")
            continue

        predictions[prediction_index] = prediction
        variances[prediction_index] = variance
        multipliers[prediction_index] = multiplier
        weights_by_prediction.append(kriging_weights)
        statuses.append("estimated")

    return KrigingResult(
        predictions=predictions,
        variances=variances,
        available_neighbor_counts=available_counts,
        used_neighbor_counts=used_counts,
        neighbor_indices=tuple(indices_by_prediction),
        weights=tuple(weights_by_prediction),
        lagrange_multipliers=multipliers,
        statuses=tuple(statuses),
    )
