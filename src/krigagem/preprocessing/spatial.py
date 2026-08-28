from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from numbers import Real
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import CRS


_METRIC_UNITS = frozenset({"m", "meter", "meters", "metre", "metres"})
_ALERT_COLUMNS = ("id_linha", "tipo_alerta", "descricao", "valor_original")


@dataclass(frozen=True, slots=True)
class CRSValidation:
    status: str
    valid: bool
    message: str
    crs: CRS | None
    unit: str | None = None


@dataclass(frozen=True, slots=True)
class GeometrySummary:
    total: int
    valid: int
    invalid: int
    empty: int
    geometry_types: tuple[str, ...]

    @property
    def types(self) -> str:
        return ", ".join(self.geometry_types)


def _require_geodataframe(data: Any) -> gpd.GeoDataFrame:
    if not isinstance(data, gpd.GeoDataFrame):
        raise TypeError("O objeto deve ser um GeoDataFrame.")
    return data


def _geometry_masks(data: gpd.GeoDataFrame) -> tuple[np.ndarray, np.ndarray]:
    geometries = data.geometry
    empty = geometries.is_empty.fillna(False).to_numpy(dtype=bool)
    valid = geometries.is_valid.fillna(False).to_numpy(dtype=bool)
    return empty, valid


def _linear_unit(crs: CRS) -> str | None:
    if not crs.axis_info:
        return None
    return crs.axis_info[0].unit_name or None


def validate_metric_crs(data: gpd.GeoDataFrame) -> CRSValidation:
    data = _require_geodataframe(data)
    if data.crs is None:
        return CRSValidation(
            status="sem_crs",
            valid=False,
            message="Os dados nao possuem CRS definido.",
            crs=None,
        )

    crs = CRS.from_user_input(data.crs)
    if crs.is_geographic:
        return CRSValidation(
            status="crs_geografico",
            valid=False,
            message=(
                "Os dados estao em coordenadas geograficas. Para krigagem, use um CRS "
                "projetado em metros, como UTM/SIRGAS 2000."
            ),
            crs=crs,
        )

    unit = _linear_unit(crs)
    normalized_unit = unit.strip().casefold() if unit else ""
    if normalized_unit not in _METRIC_UNITS:
        displayed_unit = unit if normalized_unit else "nao informada"
        return CRSValidation(
            status="crs_projetado_nao_metrico",
            valid=False,
            message=(
                f"O CRS e projetado, mas sua unidade nao e metro: {displayed_unit} "
                ". Reprojete os dados para um CRS metrico antes de calcular distancias."
            ),
            crs=crs,
            unit=displayed_unit,
        )
    return CRSValidation(
        status="crs_plano",
        valid=True,
        message="CRS projetado em metros identificado.",
        crs=crs,
        unit=unit,
    )


def summarize_geometries(data: gpd.GeoDataFrame) -> GeometrySummary:
    data = _require_geodataframe(data)
    empty, valid = _geometry_masks(data)
    geometry_types: list[str] = []
    for value in data.geometry.geom_type.array:
        label = "NA" if pd.isna(value) else str(value).upper()
        if label not in geometry_types:
            geometry_types.append(label)
    return GeometrySummary(
        total=len(data),
        valid=int(np.sum(valid & ~empty)),
        invalid=int(np.sum(~valid & ~empty)),
        empty=int(np.sum(empty)),
        geometry_types=tuple(geometry_types),
    )


def _original_value(value: Any) -> Any:
    if pd.isna(value):
        return pd.NA
    if isinstance(value, (bool, np.bool_)):
        return "TRUE" if value else "FALSE"
    if isinstance(value, Real) and not isinstance(value, bool):
        return format(value, ".15g")
    return str(value)


def generate_data_alerts(data: gpd.GeoDataFrame, column: str) -> pd.DataFrame:
    data = _require_geodataframe(data)
    if column not in data.columns:
        raise KeyError(f"Coluna nao encontrada: {column}")

    values = pd.to_numeric(data[column], errors="coerce").to_numpy(
        dtype=float,
        na_value=np.nan,
    )
    original_column = f"{column}_original"
    originals = data[original_column] if original_column in data.columns else data[column]
    alerts: list[dict[str, Any]] = []

    def add(position: int, alert_type: str, description: str) -> None:
        alerts.append(
            {
                "id_linha": position + 1,
                "tipo_alerta": alert_type,
                "descricao": description,
                "valor_original": _original_value(originals.iloc[position]),
            }
        )

    for position in np.flatnonzero(np.isnan(values)):
        add(int(position), "valor_na", "Valor numerico ausente ou impossivel de converter.")
    for position in np.flatnonzero(values < 0):
        add(int(position), "valor_negativo", "Valor numerico negativo.")
    for position in np.flatnonzero(values == 0):
        add(int(position), "valor_zero", "Valor numerico igual a zero.")

    empty, valid = _geometry_masks(data)
    for position in np.flatnonzero(empty):
        add(int(position), "geometria_vazia", "Geometria vazia.")
    for position in np.flatnonzero(~valid & ~empty):
        add(int(position), "geometria_invalida", "Geometria invalida.")

    coordinate_keys: list[tuple[float, float] | None] = []
    for geometry in data.geometry.array:
        if geometry is None or geometry.is_empty or geometry.geom_type != "Point":
            coordinate_keys.append(None)
        else:
            coordinate_keys.append((float(geometry.x), float(geometry.y)))
    counts = Counter(key for key in coordinate_keys if key is not None)
    for position, key in enumerate(coordinate_keys):
        if key is not None and counts[key] > 1:
            add(position, "coordenada_duplicada", "Coordenada duplicada.")

    return pd.DataFrame(alerts, columns=_ALERT_COLUMNS)


def generate_convex_hull(data: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    data = _require_geodataframe(data)
    empty, valid = _geometry_masks(data)
    usable = data.geometry.iloc[np.flatnonzero(valid & ~empty)]
    if len(usable) < 3:
        raise ValueError("Sao necessarios pelo menos 3 pontos validos para gerar o envoltorio convexo.")
    hull = shapely.convex_hull(shapely.union_all(usable.array))
    return gpd.GeoDataFrame(geometry=[hull], crs=data.crs)


def buffer_interpolation(area: gpd.GeoDataFrame, buffer_m: Real) -> gpd.GeoDataFrame:
    area = _require_geodataframe(area)
    crs_validation = validate_metric_crs(area)
    if not crs_validation.valid:
        raise ValueError(crs_validation.message)
    if isinstance(buffer_m, bool) or not isinstance(buffer_m, Real):
        raise ValueError("buffer_metros deve ser um numero positivo em metros.")
    distance = float(buffer_m)
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError("buffer_metros deve ser um numero positivo em metros.")

    result = area.copy()
    geometry_name = result.geometry.name
    result[geometry_name] = gpd.GeoSeries(
        shapely.buffer(result.geometry.array, distance, quad_segs=30),
        index=result.index,
        crs=result.crs,
    )
    return result.set_geometry(geometry_name)
