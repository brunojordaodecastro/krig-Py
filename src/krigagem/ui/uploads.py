from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
from typing import Any, Iterable, Mapping
from uuid import uuid4

import geopandas as gpd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from krigagem.io.vector import LayerInfo


VECTOR_PRIMARY_EXTENSIONS = frozenset({".gpkg", ".geojson", ".shp"})
RASTER_PRIMARY_EXTENSIONS = frozenset({".tif", ".tiff", ".img", ".vrt"})
SHAPEFILE_COMPONENTS = frozenset({".shp", ".dbf", ".shx", ".prj", ".cpg"})


@dataclass(frozen=True, slots=True)
class StagedUpload:
    directory: Path
    primary_path: Path
    files: tuple[Path, ...]
    source_names: tuple[str, ...]


def copy_staged_upload(upload: StagedUpload, destination: str | Path) -> StagedUpload:
    target_directory = Path(destination)
    target_directory.mkdir(parents=True, exist_ok=False)
    copied: list[Path] = []
    try:
        for source in upload.files:
            target = target_directory / source.name
            shutil.copy2(source, target)
            copied.append(target)
        primary = target_directory / upload.primary_path.name
        return StagedUpload(
            target_directory,
            primary,
            tuple(copied),
            upload.source_names,
        )
    except Exception:
        shutil.rmtree(target_directory, ignore_errors=True)
        raise


def discard_staged_upload(upload: StagedUpload | None) -> None:
    if upload is not None:
        shutil.rmtree(upload.directory, ignore_errors=True)


def _records(files: Any) -> list[Mapping[str, Any]]:
    if files is None:
        return []
    if isinstance(files, Mapping):
        values = [files]
    else:
        try:
            values = list(files)
        except TypeError as error:
            raise ValueError("A lista de arquivos enviados e invalida.") from error
    if not values or not all(isinstance(item, Mapping) for item in values):
        raise ValueError("Nenhum arquivo valido foi recebido.")
    return values


def _safe_name(value: Any) -> str:
    name = str(value or "").strip()
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("O nome de um arquivo enviado e invalido.")
    return name


def _primary_file(paths: tuple[Path, ...], allow_raster: bool) -> Path:
    allowed = VECTOR_PRIMARY_EXTENSIONS | (RASTER_PRIMARY_EXTENSIONS if allow_raster else set())
    candidates = [path for path in paths if path.suffix.casefold() in allowed]
    if len(candidates) != 1:
        kind = "espacial ou raster" if allow_raster else "vetorial"
        raise ValueError(f"Envie exatamente um conjunto de dados {kind} por vez.")
    primary = candidates[0]
    if primary.suffix.casefold() == ".shp":
        related = {
            path.suffix.casefold()
            for path in paths
            if path.stem.casefold() == primary.stem.casefold()
        }
        missing = {".dbf", ".shx"} - related
        if missing:
            required = ", ".join(sorted(missing))
            raise ValueError(f"O Shapefile esta incompleto. Inclua tambem: {required}.")
    return primary


def stage_upload(
    files: Any,
    destination_root: str | Path,
    *,
    allow_raster: bool = False,
) -> StagedUpload:
    records = _records(files)
    destination = Path(destination_root) / uuid4().hex
    destination.mkdir(parents=True, exist_ok=False)
    staged: list[Path] = []
    names: list[str] = []
    casefolded: set[str] = set()
    try:
        for record in records:
            name = _safe_name(record.get("name"))
            if name.casefold() in casefolded:
                raise ValueError(f"Arquivo repetido no envio: {name}")
            source = Path(str(record.get("datapath") or ""))
            if not source.is_file():
                raise ValueError(f"Arquivo temporario nao encontrado: {name}")
            suffix = Path(name).suffix.casefold()
            allowed_components = VECTOR_PRIMARY_EXTENSIONS | SHAPEFILE_COMPONENTS
            if allow_raster:
                allowed_components = allowed_components | RASTER_PRIMARY_EXTENSIONS
            if suffix not in allowed_components:
                raise ValueError(f"Formato nao suportado no upload: {suffix or name}")
            target = destination / name
            shutil.copy2(source, target)
            staged.append(target)
            names.append(name)
            casefolded.add(name.casefold())
        paths = tuple(staged)
        primary = _primary_file(paths, allow_raster)
        return StagedUpload(destination, primary, paths, tuple(names))
    except Exception:
        shutil.rmtree(destination, ignore_errors=True)
        raise


def numeric_columns(data: gpd.GeoDataFrame) -> tuple[str, ...]:
    if not isinstance(data, gpd.GeoDataFrame):
        raise TypeError("A camada deve ser um GeoDataFrame.")
    geometry_name = data.geometry.name
    return tuple(
        column
        for column in data.columns
        if column != geometry_name
        and is_numeric_dtype(data[column].dtype)
        and not is_bool_dtype(data[column].dtype)
    )


def preferred_layer(
    layers: Iterable[LayerInfo],
    geometry_family: str,
) -> str | None:
    family = geometry_family.strip().casefold()
    if family not in {"point", "polygon"}:
        raise ValueError("A familia geometrica deve ser point ou polygon.")
    candidates = [
        layer
        for layer in layers
        if layer.geometry_type is not None and family in layer.geometry_type.casefold()
    ]
    if not candidates:
        return None
    patterns = (
        ("amostra", "sample", "ponto")
        if family == "point"
        else ("limite_cidade", "mascara", "area_urban", "limite")
    )
    for pattern in patterns:
        preferred = [layer for layer in candidates if pattern in layer.name.casefold()]
        if preferred:
            return preferred[0].name
    return candidates[0].name
