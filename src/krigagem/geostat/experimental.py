from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from numbers import Real
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from scipy.spatial.distance import pdist
from shapely.geometry import MultiPoint

from krigagem.geostat.fitting import ExperimentalVariogram
from krigagem.preprocessing import validate_metric_crs


@dataclass(frozen=True, slots=True)
class PreparedVariogramPoints:
    points: gpd.GeoDataFrame
    coordinates: np.ndarray
    total_count: int
    valid_count: int
    excluded_count: int
    duplicate_group_count: int
    zero_distance_pairs: int
    duplicate_groups_with_different_values: int
    alerts: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class VariogramClassSuggestion:
    criterion: str
    maximum_distance_m: float
    one_third_cutoff_m: float
    minimum_positive_distance_m: float
    suggested_step_m: float
    continuous_result: float
    raw_class_count: int
    suggested_class_count: int
    limit_adjustment: str

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "criterio": self.criterion,
                    "distancia_maxima_m": self.maximum_distance_m,
                    "cutoff_terco_m": self.one_third_cutoff_m,
                    "distancia_minima_positiva_m": self.minimum_positive_distance_m,
                    "passo_duas_vezes_distancia_minima_m": self.suggested_step_m,
                    "resultado_continuo": self.continuous_result,
                    "numero_classes_bruto": self.raw_class_count,
                    "numero_classes_sugerido": self.suggested_class_count,
                    "ajuste_limites": self.limit_adjustment,
                }
            ]
        )


@dataclass(frozen=True, slots=True)
class VariogramVariableAssessment:
    suspicious: bool
    suspicious_name: bool
    suspicious_sequence: bool
    message: str


def _validated_integer(value: Any, message: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(message)
    result = int(value)
    if result != value:
        raise ValueError(message)
    return result


def _coordinates(value: Any) -> np.ndarray:
    if isinstance(value, PreparedVariogramPoints):
        result = value.coordinates
    elif isinstance(value, gpd.GeoDataFrame):
        rows = []
        for geometry in value.geometry.array:
            if geometry is None or geometry.is_empty or geometry.geom_type != "Point":
                raise ValueError("As geometrias devem ser pontos validos e nao vazios.")
            rows.append((geometry.x, geometry.y))
        result = np.asarray(rows, dtype=np.float64)
    else:
        result = np.asarray(value, dtype=np.float64)
    if result.ndim != 2 or result.shape[1] < 2:
        raise ValueError("As coordenadas devem formar uma matriz com colunas X e Y.")
    result = np.asarray(result[:, :2], dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError("As coordenadas devem ser finitas.")
    return result


def validate_variogram_input(
    points: gpd.GeoDataFrame,
    variable: str,
    minimum_points: int = 5,
) -> None:
    if not isinstance(points, gpd.GeoDataFrame):
        raise TypeError("A entrada do semivariograma deve ser uma camada GeoDataFrame de pontos.")
    if variable not in points.columns:
        raise KeyError(f"A coluna selecionada nao existe: {variable}")
    if not is_numeric_dtype(points[variable].dtype) or is_bool_dtype(points[variable].dtype):
        raise TypeError("A coluna selecionada para o semivariograma nao e numerica.")
    minimum = _validated_integer(
        minimum_points,
        "O numero minimo de pontos deve ser um inteiro maior ou igual a 3.",
    )
    if minimum < 3:
        raise ValueError("O numero minimo de pontos deve ser um inteiro maior ou igual a 3.")

    nonempty_types = {
        geometry.geom_type
        for geometry in points.geometry.array
        if geometry is not None and not geometry.is_empty
    }
    if not nonempty_types.issubset({"Point"}):
        raise ValueError("O semivariograma exige geometria do tipo ponto.")
    crs_validation = validate_metric_crs(points)
    if not crs_validation.valid:
        raise ValueError(crs_validation.message)


def _coordinate_key(value: float) -> str:
    return np.format_float_positional(
        value,
        precision=15,
        unique=False,
        fractional=False,
        trim="-",
    )


def prepare_variogram_points(
    points: gpd.GeoDataFrame,
    variable: str,
    minimum_points: int = 5,
) -> PreparedVariogramPoints:
    validate_variogram_input(points, variable, minimum_points)
    minimum = int(minimum_points)
    values = points[variable].to_numpy(dtype=np.float64, na_value=np.nan)
    usable = np.zeros(len(points), dtype=bool)
    all_coordinates = np.full((len(points), 2), np.nan, dtype=np.float64)

    for position, geometry in enumerate(points.geometry.array):
        if geometry is None or geometry.is_empty or geometry.geom_type != "Point":
            continue
        if not geometry.is_valid:
            continue
        coordinate = np.asarray((geometry.x, geometry.y), dtype=np.float64)
        if not np.all(np.isfinite(coordinate)):
            continue
        all_coordinates[position] = coordinate
        usable[position] = np.isfinite(values[position])

    positions = np.flatnonzero(usable)
    if len(positions) < minimum:
        raise ValueError(
            f"Sao necessarios pelo menos {minimum} pontos com geometria, coordenadas "
            "e valores validos para calcular o semivariograma."
        )
    valid_values = values[positions]
    if len(np.unique(valid_values)) < 2:
        raise ValueError("A variavel precisa ter pelo menos dois valores distintos.")

    geometry_name = points.geometry.name
    prepared = points.iloc[positions][[variable, geometry_name]].copy()
    prepared = prepared.rename(columns={variable: ".valor_variograma"})
    prepared = prepared.set_geometry(geometry_name)
    coordinates = all_coordinates[positions]

    groups: dict[tuple[str, str], list[int]] = {}
    for position, (x_coordinate, y_coordinate) in enumerate(coordinates):
        key = (_coordinate_key(x_coordinate), _coordinate_key(y_coordinate))
        groups.setdefault(key, []).append(position)
    duplicate_groups = [indices for indices in groups.values() if len(indices) > 1]
    zero_distance_pairs = sum(len(indices) * (len(indices) - 1) // 2 for indices in duplicate_groups)
    differing_groups = sum(
        len(np.unique(valid_values[indices])) > 1
        for indices in duplicate_groups
    )

    excluded_count = len(points) - len(prepared)
    alerts: list[str] = []
    if excluded_count > 0:
        alerts.append(
            f"{excluded_count} registro(s) foram excluidos somente do calculo por "
            "geometria, coordenada ou valor invalido."
        )
    if zero_distance_pairs > 0:
        alerts.append(
            f"Existem {zero_distance_pairs} par(es) de pontos com distancia zero; "
            "as duplicidades nao foram alteradas."
        )
    if differing_groups > 0:
        alerts.append(
            f"{differing_groups} coordenada(s) duplicada(s) possuem valores diferentes."
        )

    return PreparedVariogramPoints(
        points=prepared,
        coordinates=coordinates,
        total_count=len(points),
        valid_count=len(prepared),
        excluded_count=excluded_count,
        duplicate_group_count=len(duplicate_groups),
        zero_distance_pairs=zero_distance_pairs,
        duplicate_groups_with_different_values=int(differing_groups),
        alerts=tuple(alerts),
    )


def _unique_coordinates(value: Any) -> np.ndarray:
    coordinates = _coordinates(value)
    return np.unique(coordinates, axis=0)


def maximum_distance(value: Any) -> float:
    coordinates = _unique_coordinates(value)
    if len(coordinates) < 2:
        raise ValueError("Sao necessarias pelo menos duas coordenadas distintas para calcular distancias.")
    hull = MultiPoint(coordinates).convex_hull
    hull_coordinates = np.unique(np.asarray(hull.coords if hull.geom_type == "LineString" else hull.exterior.coords), axis=0)
    differences = hull_coordinates[:, np.newaxis, :] - hull_coordinates[np.newaxis, :, :]
    result = float(np.sqrt(np.max(np.sum(differences**2, axis=2))))
    if not np.isfinite(result) or result <= 0:
        raise ValueError("Nao foi possivel obter uma distancia maxima valida entre os pontos.")
    return result


def minimum_positive_distance(value: Any, block_size: int = 500) -> float:
    coordinates = _unique_coordinates(value)
    if len(coordinates) < 2:
        raise ValueError("Sao necessarias pelo menos duas coordenadas distintas para calcular distancias.")
    block = _validated_integer(block_size, "O tamanho do bloco deve ser um inteiro positivo.")
    if block < 1:
        raise ValueError("O tamanho do bloco deve ser um inteiro positivo.")

    minimum_squared = np.inf
    for start in range(0, len(coordinates), block):
        current = coordinates[start : start + block]
        difference_x = current[:, 0, np.newaxis] - coordinates[:, 0]
        difference_y = current[:, 1, np.newaxis] - coordinates[:, 1]
        squared = difference_x**2 + difference_y**2
        squared[squared <= 0] = np.inf
        minimum_squared = min(minimum_squared, float(np.min(squared)))
    result = float(np.sqrt(minimum_squared))
    if not np.isfinite(result) or result <= 0:
        raise ValueError("Nao foi possivel obter uma distancia minima positiva entre os pontos.")
    return result


def suggest_variogram_classes(
    maximum_distance_m: float,
    minimum_positive_distance_m: float,
    minimum_classes: int = 5,
    maximum_classes: int = 1000,
) -> VariogramClassSuggestion:
    distances = np.asarray((maximum_distance_m, minimum_positive_distance_m), dtype=np.float64)
    if not np.all(np.isfinite(distances)) or np.any(distances <= 0):
        raise ValueError("As distancias maxima e minima devem ser positivas e finitas.")
    minimum = _validated_integer(minimum_classes, "Os limites de classes sao invalidos.")
    maximum = _validated_integer(maximum_classes, "Os limites de classes sao invalidos.")
    if minimum < 1 or maximum < minimum:
        raise ValueError("Os limites de classes sao invalidos.")

    cutoff = float(maximum_distance_m) / 3
    step = 2 * float(minimum_positive_distance_m)
    continuous = cutoff / step
    raw_count = int(np.floor(continuous))
    suggested = max(minimum, min(maximum, raw_count))
    if raw_count < minimum:
        adjustment = f"Resultado abaixo do minimo; sugestao limitada a {minimum} classes."
    elif raw_count > maximum:
        adjustment = f"Resultado acima do maximo; sugestao limitada a {maximum} classes."
    else:
        adjustment = "Resultado dentro do intervalo permitido pelo app."
    return VariogramClassSuggestion(
        criterion="parte inteira de ((maior distancia / 3) / (2 x menor distancia positiva))",
        maximum_distance_m=float(maximum_distance_m),
        one_third_cutoff_m=cutoff,
        minimum_positive_distance_m=float(minimum_positive_distance_m),
        suggested_step_m=step,
        continuous_result=continuous,
        raw_class_count=raw_count,
        suggested_class_count=suggested,
        limit_adjustment=adjustment,
    )


def define_cutoff(
    maximum_distance_m: float,
    method: str = "terco",
    manual_value: float | None = None,
) -> float:
    if (
        isinstance(maximum_distance_m, bool)
        or not isinstance(maximum_distance_m, Real)
        or not np.isfinite(maximum_distance_m)
        or maximum_distance_m <= 0
    ):
        raise ValueError("A distancia maxima deve ser um numero positivo.")
    denominators = {
        "metade": 2,
        "terco": 3,
        "1/2": 2,
        "1/3": 3,
        "1/4": 4,
        "1/5": 5,
        "1/6": 6,
        "1/7": 7,
        "1/8": 8,
        "1/9": 9,
        "1/10": 10,
    }
    if method not in {*denominators, "manual"}:
        raise ValueError("Metodo de cutoff invalido.")
    if method in denominators:
        return float(maximum_distance_m) / denominators[method]
    if (
        isinstance(manual_value, bool)
        or not isinstance(manual_value, Real)
        or not np.isfinite(manual_value)
    ):
        raise ValueError("Informe um cutoff manual numerico e valido.")
    if manual_value <= 0:
        raise ValueError("O cutoff manual deve ser maior que zero.")
    if manual_value > maximum_distance_m:
        raise ValueError("O cutoff manual nao pode ser maior que a distancia maxima entre os pontos.")
    return float(manual_value)


def calculate_class_width(cutoff: float, number_classes: int = 15) -> float:
    classes = _validated_integer(
        number_classes,
        "O numero de classes deve ser um inteiro entre 5 e 1000.",
    )
    if classes < 5 or classes > 1000:
        raise ValueError("O numero de classes deve ser um inteiro entre 5 e 1000.")
    if isinstance(cutoff, bool) or not isinstance(cutoff, Real) or not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("O cutoff deve ser um numero positivo.")
    return float(cutoff) / classes


def _timestamp(value: datetime | str | None) -> str:
    if value is None:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(value, str):
        return value
    return value.strftime("%Y-%m-%d %H:%M:%S")


def calculate_experimental_variogram(
    prepared: PreparedVariogramPoints,
    lag_size: float,
    max_distance: float,
    original_variable: str,
    used_column: str,
    transformation: str = "original",
    scale: str = "escala original",
    executed_at: datetime | str | None = None,
) -> pd.DataFrame:
    if not isinstance(prepared, PreparedVariogramPoints):
        raise TypeError("Use pontos preparados por prepare_variogram_points().")
    if prepared.valid_count < 5:
        raise ValueError(
            "Sao necessarios pelo menos 5 pontos com geometria, coordenadas e valores "
            "validos para calcular o semivariograma."
        )
    if isinstance(lag_size, bool) or not isinstance(lag_size, Real):
        raise ValueError("O passo deve ser um numero positivo.")
    if isinstance(max_distance, bool) or not isinstance(max_distance, Real):
        raise ValueError("A distancia maxima deve ser um numero positivo.")
    width = float(lag_size)
    cutoff = float(max_distance)
    if not np.isfinite(width) or width <= 0:
        raise ValueError("O passo deve ser um numero positivo.")
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("A distancia maxima deve ser um numero positivo.")
    class_ratio = cutoff / width
    rounded_ratio = round(class_ratio)
    number_classes = int(
        rounded_ratio
        if np.isclose(class_ratio, rounded_ratio, rtol=1e-12, atol=1e-12)
        else class_ratio
    )
    if number_classes < 1:
        raise ValueError("O passo deve ser menor ou igual a distancia maxima.")
    if number_classes > 1000:
        raise ValueError("O passo gera mais de 1000 classes; aumente o passo.")

    edges = np.arange(number_classes, dtype=np.float64) * width
    edges = np.append(edges, cutoff)
    coordinates = prepared.coordinates
    values = prepared.points[".valor_variograma"].to_numpy(dtype=np.float64)
    distances = pdist(coordinates, metric="euclidean")
    value_differences = pdist(values[:, None], metric="euclidean")
    semivariances = 0.5 * np.square(value_differences)
    valid_pairs = (
        np.isfinite(distances)
        & np.isfinite(semivariances)
        & (distances > 0)
        & (distances <= cutoff)
    )
    distances = distances[valid_pairs]
    semivariances = semivariances[valid_pairs]
    if len(distances) == 0:
        raise ValueError("Nenhum par de pontos foi encontrado dentro do cutoff selecionado.")

    bin_indices = np.digitize(distances, edges[1:-1], right=False)
    counts = np.bincount(bin_indices, minlength=int(number_classes))
    distance_sums = np.bincount(bin_indices, weights=distances, minlength=int(number_classes))
    semivariance_sums = np.bincount(
        bin_indices,
        weights=semivariances,
        minlength=int(number_classes),
    )
    occupied = np.flatnonzero(counts > 0)
    mean_distances = distance_sums[occupied] / counts[occupied]
    mean_semivariances = semivariance_sums[occupied] / counts[occupied]
    timestamp = _timestamp(executed_at)
    return pd.DataFrame(
        {
            "classe": occupied + 1,
            "distancia_media_m": mean_distances,
            "semivariancia": mean_semivariances,
            "numero_pares": counts[occupied].astype(np.int64),
            "variavel_original": original_variable,
            "coluna_utilizada": used_column,
            "transformacao": transformation,
            "escala": scale,
            "cutoff_m": cutoff,
            "largura_classe_m": width,
            "numero_classes": int(number_classes),
            "executado_em": timestamp,
        }
    )


def assess_variogram_variable(
    variable_name: str | None,
    values: Any | None = None,
) -> VariogramVariableAssessment:
    normalized_name = "" if variable_name is None else str(variable_name).strip().casefold()
    identifier_pattern = re.compile(
        r"^id$|^id_|_id$|identificador|^cod$|^cod_|_cod$|codigo|matricula|numero_amostra|num_amostra"
    )
    suspicious_name = bool(identifier_pattern.search(normalized_name))
    if values is None:
        valid_values = np.asarray([], dtype=np.float64)
    else:
        array = np.asarray(values, dtype=np.float64)
        valid_values = array[np.isfinite(array)]
    suspicious_sequence = False
    if len(valid_values) >= 5 and len(np.unique(valid_values)) == len(valid_values):
        differences = np.diff(np.sort(valid_values))
        suspicious_sequence = bool(np.all(np.abs(differences - 1) < np.sqrt(np.finfo(np.float64).eps)))
    suspicious = suspicious_name or suspicious_sequence
    message = (
        f"A variavel '{variable_name}' parece ser um identificador ou uma sequencia. "
        "Use no semivariograma uma variavel medida do fenomeno, como teor, concentracao, "
        "cota ou produtividade."
        if suspicious
        else ""
    )
    return VariogramVariableAssessment(
        suspicious=suspicious,
        suspicious_name=suspicious_name,
        suspicious_sequence=suspicious_sequence,
        message=message,
    )


def generate_variogram_alerts(
    variogram: pd.DataFrame,
    prepared: PreparedVariogramPoints,
    number_classes: int,
) -> tuple[str, ...]:
    alerts = list(prepared.alerts)
    assessment = assess_variogram_variable(
        str(variogram["variavel_original"].iloc[0]),
        prepared.points[".valor_variograma"],
    )
    if assessment.suspicious:
        alerts.append(assessment.message)
    empty_classes = max(0, int(number_classes) - variogram["classe"].nunique())
    few_pair_classes = int(np.sum(variogram["numero_pares"].to_numpy() < 5))
    if empty_classes > 0:
        alerts.append(
            f"{empty_classes} classe(s) nao possuem pares; avalie reduzir o numero de classes."
        )
    if few_pair_classes > 0:
        alerts.append(
            f"{few_pair_classes} classe(s) possuem menos de 5 pares "
            "(limite apenas visual, nao estatistico)."
        )
    if variogram["semivariancia"].isna().any():
        alerts.append("Existem classes com semivariancia ausente.")
    if int(variogram["numero_pares"].sum()) < 5 * int(number_classes):
        alerts.append(
            "A quantidade total de pares e baixa em relacao ao numero de classes; "
            "avalie uma configuracao mais simples."
        )

    finite = np.isfinite(variogram["distancia_media_m"]) & np.isfinite(variogram["semivariancia"])
    trend_data = variogram.loc[finite]
    if len(trend_data) >= 3:
        with np.errstate(invalid="ignore", divide="ignore"):
            correlation = float(
                np.corrcoef(
                    trend_data["distancia_media_m"],
                    trend_data["semivariancia"],
                )[0, 1]
            )
        if np.isfinite(correlation) and correlation > 0.5:
            alerts.append("O semivariograma apresentou aumento da semivariancia com a distancia.")
        else:
            alerts.append(
                "O padrao nao apresentou aumento claro dentro do cutoff; a alteracao do "
                "cutoff ou das classes pode ser avaliada."
            )
    return tuple(dict.fromkeys(alerts))


def summarize_experimental_variogram(
    variogram: pd.DataFrame,
    prepared: PreparedVariogramPoints,
    maximum_distance_m: float,
    cutoff_method: str,
    alerts: tuple[str, ...] = (),
    class_suggestion: VariogramClassSuggestion | None = None,
) -> pd.DataFrame:
    record: dict[str, Any] = {
        "variavel_original": variogram["variavel_original"].iloc[0],
        "coluna_utilizada": variogram["coluna_utilizada"].iloc[0],
        "transformacao": variogram["transformacao"].iloc[0],
        "escala": variogram["escala"].iloc[0],
        "pontos_totais": prepared.total_count,
        "pontos_validos": prepared.valid_count,
        "pontos_excluidos": prepared.excluded_count,
        "distancia_maxima_m": float(maximum_distance_m),
        "metodo_cutoff": cutoff_method,
        "cutoff_m": float(variogram["cutoff_m"].iloc[0]),
        "numero_classes": int(variogram["numero_classes"].iloc[0]),
        "largura_classe_m": float(variogram["largura_classe_m"].iloc[0]),
        "classes_com_pares": len(variogram),
        "total_pares": int(variogram["numero_pares"].sum()),
        "pares_distancia_zero": prepared.zero_distance_pairs,
        "alertas": "Sem alertas." if not alerts else " | ".join(alerts),
        "executado_em": variogram["executado_em"].iloc[0],
    }
    if class_suggestion is not None:
        record.update(
            {
                "distancia_minima_positiva_m": class_suggestion.minimum_positive_distance_m,
                "passo_sugerido_m": class_suggestion.suggested_step_m,
                "numero_classes_calculado": class_suggestion.raw_class_count,
                "numero_classes_sugerido": class_suggestion.suggested_class_count,
                "criterio_sugestao_classes": class_suggestion.criterion,
            }
        )
    return pd.DataFrame([record])


def to_fitting_variogram(variogram: pd.DataFrame) -> ExperimentalVariogram:
    valid = (
        np.isfinite(variogram["distancia_media_m"])
        & (variogram["distancia_media_m"] > 0)
        & np.isfinite(variogram["semivariancia"])
        & (variogram["semivariancia"] >= 0)
        & (variogram["numero_pares"] > 0)
    )
    classes = variogram.loc[valid]
    return ExperimentalVariogram(
        distances_m=classes["distancia_media_m"],
        semivariances=classes["semivariancia"],
        pair_counts=classes["numero_pares"],
    )
