from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from numbers import Real
from time import perf_counter
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from krigagem.domain import VariogramModel
from krigagem.geostat.fitting import VariogramFitResult
from krigagem.geostat.kriging import Neighborhood, ordinary_kriging
from krigagem.geostat.models import VariogramParameters
from krigagem.preprocessing import validate_metric_crs


MODEL_NAMES = {
    VariogramModel.EXPONENTIAL: "Exponencial",
    VariogramModel.SPHERICAL: "Esferico",
    VariogramModel.GAUSSIAN: "Gaussiano",
}


class _RRandom:
    """Local RNG compatible with R's Mersenne-Twister and rejection sampling."""

    _MASK = 0xFFFFFFFF
    _STATE_SIZE = 624
    _OFFSET = 397

    def __init__(self, seed: int) -> None:
        value = seed & self._MASK
        for _ in range(50):
            value = (69069 * value + 1) & self._MASK
        seeded: list[int] = []
        for _ in range(self._STATE_SIZE + 1):
            value = (69069 * value + 1) & self._MASK
            seeded.append(value)
        self._state = seeded[1:]
        self._position = self._STATE_SIZE

    def _uint32(self) -> int:
        if self._position >= self._STATE_SIZE:
            for index in range(self._STATE_SIZE):
                value = (
                    (self._state[index] & 0x80000000)
                    | (self._state[(index + 1) % self._STATE_SIZE] & 0x7FFFFFFF)
                )
                twisted = self._state[(index + self._OFFSET) % self._STATE_SIZE] ^ (value >> 1)
                if value & 1:
                    twisted ^= 0x9908B0DF
                self._state[index] = twisted & self._MASK
            self._position = 0

        value = self._state[self._position]
        self._position += 1
        value ^= value >> 11
        value ^= (value << 7) & 0x9D2C5680
        value ^= (value << 15) & 0xEFC60000
        value ^= value >> 18
        return value & self._MASK

    def _uniform(self) -> float:
        return self._uint32() / 2**32

    def _uniform_index(self, upper_bound: int) -> int:
        bits = (upper_bound - 1).bit_length()
        mask = (1 << bits) - 1
        while True:
            value = 0
            for _ in range(0, bits + 1, 16):
                value = 65536 * value + int(np.floor(self._uniform() * 65536))
            value &= mask
            if value < upper_bound:
                return value

    def sample_without_replacement(self, population_size: int, sample_size: int) -> np.ndarray:
        pool = np.arange(population_size, dtype=np.int64)
        selected = np.empty(sample_size, dtype=np.int64)
        remaining = population_size
        for position in range(sample_size):
            index = self._uniform_index(remaining)
            selected[position] = pool[index]
            remaining -= 1
            pool[index] = pool[remaining]
        return selected


@dataclass(frozen=True, slots=True)
class ModelCandidate:
    parameters: VariogramParameters | None
    selectable: bool = True
    status: str = "ajuste valido"

    def __post_init__(self) -> None:
        if self.selectable and self.parameters is None:
            raise ValueError("Um modelo selecionavel deve possuir parametros ajustados.")

    @classmethod
    def from_fit(cls, fit: VariogramFitResult) -> ModelCandidate:
        status = "ajuste singular" if fit.singular else (
            "ajuste valido" if fit.converged else "ajuste com atencao"
        )
        return cls(fit.parameters, not fit.singular, status)


@dataclass(frozen=True, slots=True)
class CrossValidationModelResult:
    success: bool
    details: pd.DataFrame | None
    metrics: pd.DataFrame | None
    warnings: tuple[str, ...]
    error: str | None
    elapsed_seconds: float
    memory_mb: float | None = None


@dataclass(frozen=True, slots=True)
class CrossValidationResult:
    comparison: pd.DataFrame
    details: pd.DataFrame
    fold_summary: pd.DataFrame
    model_results: Mapping[VariogramModel, CrossValidationModelResult]
    recommended: pd.DataFrame
    parameters: pd.DataFrame
    crs: Any
    folds: np.ndarray
    source_positions: tuple[int, ...]


def _integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"{name} deve ser um numero inteiro.")
    result = int(value)
    if result != value:
        raise ValueError(f"{name} deve ser um numero inteiro.")
    return result


def _point_coordinates(samples: gpd.GeoDataFrame) -> np.ndarray:
    coordinates = np.full((len(samples), 2), np.nan, dtype=np.float64)
    for position, geometry in enumerate(samples.geometry.array):
        if geometry is not None and not geometry.is_empty and geometry.geom_type == "Point":
            coordinates[position] = (geometry.x, geometry.y)
    return coordinates


def _normalize_max_distance(value: float | None) -> float | None:
    if value is None or (isinstance(value, Real) and np.isinf(value) and value > 0):
        return None
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value <= 0:
        raise ValueError("A distancia maxima deve ser positiva ou sem limite.")
    return float(value)


def _lloyd_run(
    values: np.ndarray,
    initial_centers: np.ndarray,
    max_iterations: int,
) -> tuple[np.ndarray, float] | None:
    centers = initial_centers.copy()
    labels = np.full(len(values), -1, dtype=np.int64)
    for _ in range(max_iterations):
        squared_distances = np.sum((values[:, np.newaxis, :] - centers) ** 2, axis=2)
        updated_labels = np.argmin(squared_distances, axis=1)
        if np.array_equal(updated_labels, labels):
            break
        labels = updated_labels
        counts = np.bincount(labels, minlength=len(centers))
        if np.any(counts == 0):
            return None
        centers = np.vstack([np.mean(values[labels == index], axis=0) for index in range(len(centers))])

    squared_distances = np.sum((values - centers[labels]) ** 2, axis=1)
    return labels, float(np.sum(squared_distances))


def create_spatial_folds(
    samples: gpd.GeoDataFrame,
    number_of_folds: int = 5,
    seed: int = 20260723,
    *,
    starts: int = 20,
    max_iterations: int = 100,
) -> np.ndarray:
    if not isinstance(samples, gpd.GeoDataFrame) or len(samples) == 0:
        raise TypeError("As amostras dos folds devem ser um GeoDataFrame nao vazio.")
    folds_count = _integer(number_of_folds, "O numero de folds")
    seed_value = _integer(seed, "A semente")
    starts_count = _integer(starts, "O numero de inicializacoes")
    iterations_count = _integer(max_iterations, "O limite de iteracoes")
    if not 3 <= folds_count <= 10:
        raise ValueError("O numero de folds deve ficar entre 3 e 10.")
    if seed_value < 0 or starts_count < 1 or iterations_count < 1:
        raise ValueError("Semente, inicializacoes e iteracoes devem ser validas.")

    coordinates = _point_coordinates(samples)
    if not np.all(np.isfinite(coordinates)):
        raise ValueError("Os folds espaciais exigem coordenadas de pontos validas e finitas.")
    _, unique_indices = np.unique(coordinates, axis=0, return_index=True)
    unique_coordinates = coordinates[np.sort(unique_indices)]
    if len(unique_coordinates) < folds_count:
        raise ValueError("Nao ha localizacoes distintas suficientes para formar os folds espaciais.")
    deviations = np.std(coordinates, axis=0, ddof=1)
    if np.any(~np.isfinite(deviations)) or np.any(deviations <= 0):
        raise ValueError("As coordenadas precisam variar nos eixos X e Y para formar folds espaciais.")

    scaled = (coordinates - np.mean(coordinates, axis=0)) / deviations
    unique_scaled = (unique_coordinates - np.mean(coordinates, axis=0)) / deviations
    random = _RRandom(seed_value)
    best_labels: np.ndarray | None = None
    best_inertia = float("inf")
    for _ in range(starts_count):
        initial_indices = random.sample_without_replacement(len(unique_scaled), folds_count)
        result = _lloyd_run(scaled, unique_scaled[initial_indices], iterations_count)
        if result is None:
            continue
        labels, inertia = result
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
    if best_labels is None or len(np.unique(best_labels)) != folds_count:
        raise ValueError("Nao foi possivel formar todos os folds espaciais solicitados.")
    return best_labels + 1


def calculate_cross_validation_metrics(details: pd.DataFrame) -> pd.DataFrame:
    required = {"observado", "predito", "variancia"}
    if not isinstance(details, pd.DataFrame) or not required.issubset(details.columns):
        raise ValueError("Os detalhes da validacao cruzada estao incompletos.")
    observed = details["observado"].to_numpy(dtype=np.float64)
    predicted = details["predito"].to_numpy(dtype=np.float64)
    variance = details["variancia"].to_numpy(dtype=np.float64)
    valid = np.isfinite(observed) & np.isfinite(predicted)
    total = len(details)
    estimated = int(np.sum(valid))
    if estimated == 0:
        return pd.DataFrame(
            [{
                "n_total": total, "n_estimadas": 0, "n_sem_estimativa": total,
                "cobertura_pct": 0.0, "vies": np.nan, "mae": np.nan, "rmse": np.nan,
                "correlacao": np.nan, "r2": np.nan, "erro_padronizado_medio": np.nan,
                "erro_padronizado_rmse": np.nan,
            }]
        )

    error = predicted[valid] - observed[valid]
    usable_variance = np.isfinite(variance[valid]) & (variance[valid] > 0)
    standardized = error[usable_variance] / np.sqrt(variance[valid][usable_variance])
    correlation = np.nan
    if estimated >= 2 and np.std(observed[valid], ddof=1) > 0 and np.std(predicted[valid], ddof=1) > 0:
        correlation = float(np.corrcoef(observed[valid], predicted[valid])[0, 1])
    return pd.DataFrame(
        [{
            "n_total": total,
            "n_estimadas": estimated,
            "n_sem_estimativa": total - estimated,
            "cobertura_pct": 100 * estimated / total,
            "vies": float(np.mean(error)),
            "mae": float(np.mean(np.abs(error))),
            "rmse": float(np.sqrt(np.mean(error**2))),
            "correlacao": correlation,
            "r2": correlation**2 if np.isfinite(correlation) else np.nan,
            "erro_padronizado_medio": float(np.mean(standardized)) if len(standardized) else np.nan,
            "erro_padronizado_rmse": float(np.sqrt(np.mean(standardized**2))) if len(standardized) else np.nan,
        }]
    )


def cross_validate_model(
    coordinates: np.ndarray,
    values: np.ndarray,
    folds: np.ndarray,
    model: VariogramModel,
    parameters: VariogramParameters,
    *,
    nmin: int,
    nmax: int,
    max_distance: float | None,
) -> CrossValidationModelResult:
    start = perf_counter()
    count = len(values)
    predictions = np.full(count, np.nan, dtype=np.float64)
    variances = np.full(count, np.nan, dtype=np.float64)
    warnings: list[str] = []
    try:
        neighborhood = Neighborhood(nmin=nmin, nmax=nmax, max_distance=max_distance)
        for fold in np.unique(folds):
            test_positions = np.flatnonzero(folds == fold)
            train_positions = np.flatnonzero(folds != fold)
            result = ordinary_kriging(
                coordinates[train_positions], values[train_positions],
                coordinates[test_positions], parameters, neighborhood,
            )
            predictions[test_positions] = result.predictions
            variances[test_positions] = result.variances
            missing = sum(status != "estimated" for status in result.statuses)
            if missing:
                warnings.append(f"{missing} amostra(s) ficaram sem estimativa no fold {fold}.")
    except (TypeError, ValueError, np.linalg.LinAlgError) as error:
        return CrossValidationModelResult(
            False, None, None, tuple(dict.fromkeys(warnings)), str(error), perf_counter() - start
        )

    error = predictions - values
    standardized_error = np.full(count, np.nan, dtype=np.float64)
    usable = np.isfinite(error) & np.isfinite(variances) & (variances > 0)
    standardized_error[usable] = error[usable] / np.sqrt(variances[usable])
    details = pd.DataFrame({
        "id_amostra": np.arange(1, count + 1, dtype=np.int64),
        "fold": folds,
        "x": coordinates[:, 0],
        "y": coordinates[:, 1],
        "observado": values,
        "predito": predictions,
        "variancia": variances,
        "erro": error,
        "erro_padronizado": standardized_error,
        "codigo_modelo": model.value,
        "modelo": MODEL_NAMES[model],
    })
    memory_mb = sum(array.nbytes for array in (predictions, variances, error, standardized_error)) / 1024**2
    return CrossValidationModelResult(
        True, details, calculate_cross_validation_metrics(details), tuple(dict.fromkeys(warnings)),
        None, perf_counter() - start, memory_mb,
    )


def _candidate(value: ModelCandidate | VariogramFitResult | VariogramParameters) -> ModelCandidate:
    if isinstance(value, ModelCandidate):
        return value
    if isinstance(value, VariogramFitResult):
        return ModelCandidate.from_fit(value)
    if isinstance(value, VariogramParameters):
        return ModelCandidate(value)
    raise TypeError("Cada modelo deve possuir parametros ou um resultado de ajuste.")


def _normalize_candidates(
    candidates: Mapping[VariogramModel | str, ModelCandidate | VariogramFitResult | VariogramParameters],
) -> dict[VariogramModel, ModelCandidate]:
    if not isinstance(candidates, Mapping):
        raise TypeError("Os modelos ajustados devem ser fornecidos em um mapa.")
    normalized: dict[VariogramModel, ModelCandidate] = {}
    for key, value in candidates.items():
        try:
            model = VariogramModel(key)
        except ValueError as error:
            raise ValueError("A validacao cruzada aceita somente Exp, Sph e Gau.") from error
        candidate = _candidate(value)
        if candidate.parameters is not None and candidate.parameters.model is not model:
            raise ValueError(f"Os parametros de {model.value} usam outro modelo teorico.")
        normalized[model] = candidate
    if set(normalized) != set(VariogramModel):
        raise ValueError("A validacao cruzada exige exatamente os ajustes Exp, Sph e Gau.")
    return normalized


def _executed_at(value: datetime | str | None) -> str:
    if value is None:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    return str(value)


def cross_validate_models(
    samples: gpd.GeoDataFrame,
    value_column: str,
    candidates: Mapping[VariogramModel | str, ModelCandidate | VariogramFitResult | VariogramParameters],
    *,
    number_of_folds: int = 5,
    seed: int = 20260723,
    nmin: int = 5,
    nmax: int = 16,
    max_distance: float | None = None,
    executed_at: datetime | str | None = None,
) -> CrossValidationResult:
    if not isinstance(samples, gpd.GeoDataFrame) or len(samples) == 0:
        raise TypeError("As amostras da validacao cruzada devem ser um GeoDataFrame nao vazio.")
    if value_column not in samples.columns:
        raise KeyError("A coluna de modelagem nao existe nas amostras.")
    if not is_numeric_dtype(samples[value_column].dtype) or is_bool_dtype(samples[value_column].dtype):
        raise TypeError("A coluna de modelagem deve ser numerica.")
    geometry_types = {
        str(value).upper() for value in samples.geometry.geom_type.array if not pd.isna(value)
    }
    if geometry_types != {"POINT"}:
        raise ValueError("A validacao cruzada exige geometrias de ponto.")
    if not validate_metric_crs(samples).valid:
        raise ValueError("A validacao cruzada exige CRS projetado em metros.")

    folds_count = _integer(number_of_folds, "O numero de folds")
    seed_value = _integer(seed, "A semente")
    nmin_value = _integer(nmin, "nmin")
    nmax_value = _integer(nmax, "nmax")
    if not 3 <= folds_count <= 10:
        raise ValueError("O numero de folds deve ficar entre 3 e 10.")
    if nmin_value < 1 or nmax_value < nmin_value:
        raise ValueError("Use nmin positivo e nmax maior ou igual a nmin.")
    distance = _normalize_max_distance(max_distance)
    normalized_candidates = _normalize_candidates(candidates)

    values = samples[value_column].to_numpy(dtype=np.float64, na_value=np.nan)
    all_coordinates = _point_coordinates(samples)
    empty = samples.geometry.is_empty.fillna(True).to_numpy(dtype=bool)
    usable = np.isfinite(values) & ~empty & np.all(np.isfinite(all_coordinates), axis=1)
    source_positions = tuple(int(position) for position in np.flatnonzero(usable))
    minimum = max(15, folds_count * 3, nmin_value + 1)
    if len(source_positions) < minimum:
        raise ValueError(f"A validacao cruzada exige pelo menos {minimum} amostras validas para esta configuracao.")
    if nmax_value >= len(source_positions):
        nmax_value = len(source_positions) - 1

    points = samples.iloc[list(source_positions)].copy()
    coordinates = all_coordinates[list(source_positions)]
    model_values = values[list(source_positions)]
    folds = create_spatial_folds(points, folds_count, seed_value)
    largest_fold = int(np.max(np.bincount(folds)[1:]))
    if len(points) - largest_fold < nmin_value:
        raise ValueError("Um dos folds deixa menos amostras de treino que o nmin informado.")

    model_results: dict[VariogramModel, CrossValidationModelResult] = {}
    for model in VariogramModel:
        candidate = normalized_candidates[model]
        if not candidate.selectable:
            model_results[model] = CrossValidationModelResult(
                False, None, None, (), f"Ajuste nao selecionavel: {candidate.status}", 0.0
            )
            continue
        assert candidate.parameters is not None
        model_results[model] = cross_validate_model(
            coordinates, model_values, folds, model, candidate.parameters,
            nmin=nmin_value, nmax=nmax_value, max_distance=distance,
        )

    executed = _executed_at(executed_at)
    rows: list[dict[str, Any]] = []
    metric_names = (
        "n_total", "n_estimadas", "n_sem_estimativa", "cobertura_pct", "vies", "mae",
        "rmse", "correlacao", "r2", "erro_padronizado_medio", "erro_padronizado_rmse",
    )
    for model in VariogramModel:
        candidate = normalized_candidates[model]
        result = model_results[model]
        if not candidate.selectable or not result.success or result.metrics is None:
            status = (
                f"nao avaliado: {candidate.status}" if not candidate.selectable
                else f"falha: {result.error or 'erro desconhecido'}"
            )
            metric_values = {name: np.nan for name in metric_names}
        else:
            status = "validacao concluida"
            metric_values = result.metrics.iloc[0].to_dict()
        rows.append({
            "codigo_modelo": model.value,
            "modelo": MODEL_NAMES[model],
            **metric_values,
            "tempo_segundos": result.elapsed_seconds,
            "memoria_mb": result.memory_mb if result.memory_mb is not None else np.nan,
            "status": status,
            "avisos": " | ".join(result.warnings),
            "ranking": pd.NA,
            "recomendado": False,
            "executado_em": executed,
        })
    comparison = pd.DataFrame(rows)
    eligible = comparison.index[np.isfinite(comparison["rmse"].to_numpy(dtype=float))].tolist()
    model_order = {model.value: index for index, model in enumerate(VariogramModel)}
    ordered = sorted(
        eligible,
        key=lambda index: (
            comparison.at[index, "rmse"], comparison.at[index, "mae"],
            abs(comparison.at[index, "vies"]),
            -comparison.at[index, "correlacao"] if np.isfinite(comparison.at[index, "correlacao"]) else float("inf"),
            model_order[comparison.at[index, "codigo_modelo"]],
        ),
    )
    for rank, index in enumerate(ordered, start=1):
        comparison.at[index, "ranking"] = rank
    if ordered:
        comparison.at[ordered[0], "recomendado"] = True
    else:
        messages = [result.error for result in model_results.values() if result.error]
        raise ValueError("Nenhum modelo concluiu a validacao cruzada. " + " | ".join(messages))
    comparison["ranking"] = comparison["ranking"].astype("Int64")
    comparison["recomendado"] = comparison["recomendado"].astype(bool)
    comparison["_model_order"] = comparison["codigo_modelo"].map(model_order)
    comparison = comparison.sort_values(
        ["ranking", "_model_order"], na_position="last", kind="stable"
    ).drop(columns="_model_order").reset_index(drop=True)

    details_frames = [result.details for result in model_results.values() if result.details is not None]
    details = pd.concat(details_frames, ignore_index=True) if details_frames else pd.DataFrame()
    counts = np.bincount(folds)[1:]
    fold_summary = pd.DataFrame({
        "fold": np.arange(1, len(counts) + 1, dtype=np.int64), "amostras": counts
    })
    parameters_frame = pd.DataFrame([{
        "metodo": "k-fold espacial por k-means das coordenadas",
        "numero_folds": folds_count,
        "semente": seed_value,
        "nmin": nmin_value,
        "nmax": nmax_value,
        "maxdist_m": "sem limite" if distance is None else distance,
        "coluna_modelagem": value_column,
        "amostras_validas": len(source_positions),
        "amostras_excluidas": len(samples) - len(source_positions),
        "executado_em": executed,
    }])
    recommended = comparison.loc[comparison["recomendado"]].copy()
    return CrossValidationResult(
        comparison, details, fold_summary, model_results, recommended, parameters_frame,
        points.crs, folds, source_positions,
    )
