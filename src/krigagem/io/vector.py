from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import geopandas as gpd
import pyogrio


PathLike: TypeAlias = str | Path
SUPPORTED_EXTENSIONS = frozenset({".gpkg", ".shp", ".geojson"})


class SpatialDataError(ValueError):
    """Raised when a vector source cannot satisfy the app input contract."""


@dataclass(frozen=True, slots=True)
class LayerInfo:
    name: str
    geometry_type: str | None
    feature_count: int


def _existing_source(path: PathLike) -> Path:
    source = Path(path)
    if not source.exists():
        raise SpatialDataError(f"Arquivo nao encontrado: {source}")
    validate_spatial_extension(source)
    return source


def validate_spatial_extension(path: PathLike) -> None:
    extension = Path(path).suffix.casefold()
    if extension not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise SpatialDataError(f"Formato espacial nao suportado. Use {allowed}.")


def list_spatial_layers(path: PathLike) -> tuple[LayerInfo, ...]:
    source = _existing_source(path)
    try:
        raw_layers = pyogrio.list_layers(source)
        layers = []
        for name, geometry_type in raw_layers:
            info = pyogrio.read_info(source, layer=str(name), force_feature_count=True)
            layers.append(
                LayerInfo(
                    name=str(name),
                    geometry_type=None if geometry_type is None else str(geometry_type),
                    feature_count=int(info["features"]),
                )
            )
    except Exception as error:
        raise SpatialDataError(f"Falha ao listar camadas de {source}: {error}") from error
    if not layers:
        raise SpatialDataError("Nenhuma camada foi encontrada no arquivo espacial.")
    return tuple(layers)


def read_spatial_data(path: PathLike, layer: str | None = None) -> gpd.GeoDataFrame:
    source = _existing_source(path)
    layers = list_spatial_layers(source)
    requested = None if layer is None or not layer.strip() else layer.strip()
    if requested is None:
        if len(layers) > 1:
            raise SpatialDataError(
                "O arquivo possui mais de uma camada. Informe explicitamente a camada desejada."
            )
        requested = layers[0].name
    elif requested not in {item.name for item in layers}:
        raise SpatialDataError(f"Camada nao encontrada no arquivo: {requested}")

    try:
        data = pyogrio.read_dataframe(source, layer=requested, on_invalid="raise")
        info = pyogrio.read_info(source, layer=requested)
    except Exception as error:
        raise SpatialDataError(f"Falha ao ler a camada {requested}: {error}") from error
    if not isinstance(data, gpd.GeoDataFrame):
        raise SpatialDataError(f"A camada {requested} nao possui geometria espacial.")

    stored_geometry_name = str(info.get("geometry_name") or "").strip()
    if stored_geometry_name and stored_geometry_name != data.geometry.name:
        if stored_geometry_name in data.columns:
            raise SpatialDataError(
                f"A camada possui conflito entre atributo e geometria: {stored_geometry_name}"
            )
        data = data.rename_geometry(stored_geometry_name)
    return data
