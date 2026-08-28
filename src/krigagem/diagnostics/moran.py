from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from scipy.stats import norm

from krigagem.preprocessing import validate_metric_crs


@dataclass(frozen=True, slots=True)
class MoranResult:
    variable_used: str
    sample_count: int
    k: int
    observed: float
    expected: float
    variance: float
    p_value: float
    z_score: float
    interpretation: str
    reference_status: str
    k_alert: str | None
    source_positions: tuple[int, ...]
    neighbors: tuple[tuple[int, ...], ...]
    warnings: tuple[str, ...]

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "variavel_usada": self.variable_used,
                    "n_amostras_usadas": self.sample_count,
                    "k_usado": self.k,
                    "moran_i_observado": self.observed,
                    "moran_i_esperado": self.expected,
                    "variancia": self.variance,
                    "p_value": self.p_value,
                    "z_score": self.z_score,
                    "interpretacao": self.interpretation,
                    "status_referencia": self.reference_status,
                    "alerta_k": self.k_alert,
                }
            ]
        )


@dataclass(frozen=True, slots=True)
class MoranKSelection:
    selected_k: int
    evaluations: pd.DataFrame
    reason: str
    moran: MoranResult


def _point_coordinates(data: gpd.GeoDataFrame) -> np.ndarray:
    coordinates = np.empty((len(data), 2), dtype=np.float64)
    for position, geometry in enumerate(data.geometry.array):
        if geometry is None or geometry.is_empty or geometry.geom_type != "Point":
            raise ValueError("A geometria deve ser composta por pontos validos e nao vazios.")
        coordinates[position] = (geometry.x, geometry.y)
    if not np.all(np.isfinite(coordinates)):
        raise ValueError("As coordenadas usadas no Moran devem ser finitas.")
    return coordinates


def _validated_k(value: Any) -> tuple[int, Any]:
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError("k deve ser um inteiro positivo.")
    result = int(value)
    if result < 1:
        raise ValueError("k deve ser um inteiro positivo.")
    return result, value


def _display_number(value: Any) -> str:
    if isinstance(value, Real) and float(value).is_integer():
        return str(int(value))
    return str(value)


def knn_neighbors(coordinates: Any, k: int) -> tuple[tuple[int, ...], ...]:
    points = np.asarray(coordinates, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 2:
        raise ValueError("As coordenadas devem formar uma matriz com colunas X e Y.")
    points = points[:, :2]
    if not np.all(np.isfinite(points)):
        raise ValueError("As coordenadas devem ser finitas.")
    k_value, _ = _validated_k(k)
    if k_value >= len(points):
        raise ValueError("k deve ser menor que o numero de pontos.")

    indices = np.arange(len(points))
    result: list[tuple[int, ...]] = []
    for position in indices:
        differences = points - points[position]
        squared_distances = np.einsum("ij,ij->i", differences, differences)
        squared_distances[position] = np.inf
        nearest = np.lexsort((indices, squared_distances))[:k_value]
        result.append(tuple(int(index) for index in np.sort(nearest)))
    return tuple(result)


def _connected_components(neighbors: tuple[tuple[int, ...], ...]) -> int:
    adjacency = [set(row) for row in neighbors]
    for position, row in enumerate(neighbors):
        for neighbor in row:
            adjacency[neighbor].add(position)

    unseen = set(range(len(adjacency)))
    components = 0
    while unseen:
        components += 1
        stack = [unseen.pop()]
        while stack:
            current = stack.pop()
            adjacent = adjacency[current] & unseen
            unseen.difference_update(adjacent)
            stack.extend(adjacent)
    return components


def select_moran_k(
    samples: gpd.GeoDataFrame,
    variable: str,
    candidates: Any,
    require_connected: bool = True,
) -> MoranKSelection:
    if not isinstance(samples, gpd.GeoDataFrame):
        raise TypeError("O objeto de entrada deve ser um GeoDataFrame.")
    if variable not in samples.columns:
        raise KeyError(f"A variavel selecionada nao existe: {variable}")
    if not is_numeric_dtype(samples[variable].dtype) or is_bool_dtype(samples[variable].dtype):
        raise TypeError(f"A variavel selecionada nao e numerica: {variable}")
    crs_validation = validate_metric_crs(samples)
    if not crs_validation.valid:
        raise ValueError(crs_validation.message)

    valid_samples = samples.loc[~samples[variable].isna()]
    coordinates = _point_coordinates(valid_samples)
    valid_candidates: list[int] = []
    try:
        raw_candidates = list(candidates)
    except TypeError as error:
        raise ValueError("Os candidatos de k devem formar uma sequencia.") from error
    for candidate in raw_candidates:
        try:
            value, original = _validated_k(candidate)
        except ValueError:
            continue
        if float(original).is_integer() and value < len(coordinates):
            valid_candidates.append(value)
    valid_candidates = sorted(set(valid_candidates))
    if not valid_candidates:
        raise ValueError("Nenhum candidato de Moran k e valido para a quantidade de amostras.")

    rows: list[dict[str, Any]] = []
    for k_value in valid_candidates:
        components = _connected_components(knn_neighbors(coordinates, k_value))
        rows.append(
            {
                "k": k_value,
                "componentes": components,
                "conectada": components == 1,
                "avisos": "",
            }
        )
    evaluations = pd.DataFrame(rows)
    connected = evaluations.loc[evaluations["conectada"], "k"]
    if not connected.empty:
        selected = int(connected.min())
        reason = "Menor k candidato que produziu vizinhanca conectada."
    else:
        best = evaluations.sort_values(["componentes", "k"], kind="stable").iloc[0]
        selected = int(best["k"])
        reason = "Nenhum k conectou a rede; usado o menor numero de componentes disponivel."
        if require_connected:
            reason += " A exigencia de conectividade nao foi atendida."
    return MoranKSelection(
        selected_k=selected,
        evaluations=evaluations,
        reason=reason,
        moran=calculate_moran(valid_samples, variable, selected),
    )


def interpret_moran(
    observed: float,
    p_value: float | None = None,
    z_score: float | None = None,
) -> str:
    del z_score
    if np.isnan(observed) or p_value is None or np.isnan(p_value):
        return "Resultado de Moran indisponivel para interpretacao."
    if observed > 0 and p_value < 0.05:
        return "Indicio de autocorrelacao espacial positiva significativa."
    if observed > 0 and p_value >= 0.05:
        return "Autocorrelacao positiva observada, mas sem significancia estatistica suficiente."
    if abs(observed) < 0.05:
        return "Pouco indicio de autocorrelacao espacial global."
    if observed < 0 and p_value < 0.05:
        return "Indicio de dispersao espacial significativa."
    return "Resultado negativo observado, mas sem significancia estatistica suficiente."


def classify_moran_status(observed: float, p_value: float) -> str:
    if np.isnan(observed) or np.isnan(p_value):
        return "indisponivel"
    if observed >= 0.300 and p_value < 0.05:
        return "favoravel"
    if observed >= 0.300 and p_value >= 0.05:
        return "atencao: Moran alto, mas sem significancia"
    return "verificar com cautela"


def _moran_statistics(values: np.ndarray, neighbors: tuple[tuple[int, ...], ...]) -> tuple[float, ...]:
    n = len(values)
    centered = values - np.mean(values)
    squared_sum = float(np.sum(centered**2))
    neighbor_sets = tuple(set(neighborhood) for neighborhood in neighbors)
    incoming_weights = np.zeros(n, dtype=np.float64)
    lagged = np.empty(n, dtype=np.float64)
    s0_parts: list[float] = []
    s1 = 0.0
    for position, neighborhood in enumerate(neighbors):
        row_weight = 1.0 / len(neighborhood)
        lagged[position] = np.sum(centered[list(neighborhood)] * row_weight)
        for neighbor in neighborhood:
            s0_parts.append(row_weight)
            incoming_weights[neighbor] += row_weight
            reverse_weight = (
                1.0 / len(neighbors[neighbor])
                if position in neighbor_sets[neighbor]
                else 0.0
            )
            s1 += row_weight * row_weight + row_weight * reverse_weight

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        kurtosis = float(n * np.sum(centered**4) / squared_sum**2)
        s0 = float(np.sum(np.asarray(s0_parts, dtype=np.float64)))
        s2 = float(np.sum((1.0 + incoming_weights) ** 2))
        observed = float((n / s0) * (np.sum(centered * lagged) / squared_sum))
        expected = -1.0 / (n - 1)
        s0_squared = s0 * s0
        variance_numerator = n * (s1 * (n * n - 3 * n + 3) - n * s2 + 3 * s0_squared)
        kurtosis_term = kurtosis * (
            s1 * (n * n - n) - 2 * n * s2 + 6 * s0_squared
        )
        variance = float(
            np.divide(
                variance_numerator - kurtosis_term,
                (n - 1) * (n - 2) * (n - 3) * s0_squared,
            )
            - expected**2
        )
        numerical_tolerance = np.finfo(np.float64).eps * 32
        if abs(observed - expected) <= numerical_tolerance:
            observed = expected
        if abs(variance) <= numerical_tolerance:
            variance = 0.0
        if variance == 0.0 and observed == expected:
            z_score = 0.0
        else:
            z_score = float(np.divide(observed - expected, np.sqrt(variance)))
        p_value = float(norm.sf(z_score))
    return observed, expected, variance, p_value, z_score, variance_numerator, kurtosis_term


def calculate_moran(
    samples: gpd.GeoDataFrame,
    variable: str = "valor_modelo",
    k: int = 8,
) -> MoranResult:
    if not isinstance(samples, gpd.GeoDataFrame):
        raise TypeError("O objeto de entrada deve ser um GeoDataFrame.")
    geometry_types = {
        str(value).upper()
        for value in samples.geometry.geom_type.array
        if not pd.isna(value)
    }
    if not geometry_types.issubset({"POINT"}):
        raise ValueError("A geometria deve ser composta por pontos.")
    if variable not in samples.columns:
        raise KeyError(f"A variavel selecionada nao existe: {variable}")
    if not is_numeric_dtype(samples[variable].dtype) or is_bool_dtype(samples[variable].dtype):
        raise TypeError(f"A variavel selecionada nao e numerica: {variable}")

    crs_validation = validate_metric_crs(samples)
    if not crs_validation.valid:
        raise ValueError(crs_validation.message)

    valid_mask = ~samples[variable].isna().to_numpy()
    source_positions = tuple(int(position) for position in np.flatnonzero(valid_mask))
    valid_samples = samples.iloc[list(source_positions)]
    if len(valid_samples) < 3:
        raise ValueError("Nao ha valores validos suficientes para calcular Moran.")

    k_value, original_k = _validated_k(k)
    k_alert = None
    if k_value >= len(valid_samples):
        adjusted = len(valid_samples) - 1
        k_alert = (
            f"k ajustado automaticamente de {_display_number(original_k)} para {adjusted} "
            "porque ha poucos pontos validos."
        )
        k_value = adjusted

    coordinates = _point_coordinates(valid_samples)
    values = valid_samples[variable].to_numpy(dtype=np.float64, na_value=np.nan)
    neighbors = knn_neighbors(coordinates, k_value)
    observed, expected, variance, p_value, z_score, variance_numerator, kurtosis_term = (
        _moran_statistics(values, neighbors)
    )
    warnings: list[str] = []
    if kurtosis_term > variance_numerator:
        warnings.append("A distribuicao da variavel nao atende plenamente as premissas de curtose.")
    if variance < 0:
        warnings.append("A variancia do teste de Moran foi negativa.")
    if not np.isfinite(p_value) or not 0 <= p_value <= 1:
        warnings.append("O p-value do teste de Moran ficou fora do intervalo valido.")

    return MoranResult(
        variable_used=variable,
        sample_count=len(valid_samples),
        k=k_value,
        observed=observed,
        expected=expected,
        variance=variance,
        p_value=p_value,
        z_score=z_score,
        interpretation=interpret_moran(observed, p_value, z_score),
        reference_status=classify_moran_status(observed, p_value),
        k_alert=k_alert,
        source_positions=source_positions,
        neighbors=neighbors,
        warnings=tuple(warnings),
    )
