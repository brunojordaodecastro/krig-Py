from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import tempfile
from typing import Any

import numpy as np
import rasterio
from rasterio.errors import RasterioIOError

from krigagem.io.vector import read_spatial_data
from krigagem.raster.core import (
    MaskPreparation,
    RasterGrid,
    prepare_raster_mask,
    prepare_vector_mask,
)
from krigagem.raster.flow import RasterFlowResult


RASTER_EXTENSIONS = {".tif", ".tiff", ".img", ".vrt", ".gpkg"}
VECTOR_MASK_EXTENSIONS = {".gpkg", ".geojson", ".shp"}


@dataclass(frozen=True, slots=True)
class RasterExportPaths:
    raw_geotiff: Path
    cropped_geotiff: Path
    raw_original_scale_geotiff: Path | None = None
    cropped_original_scale_geotiff: Path | None = None


def read_raster(path: str | Path, band: int = 1) -> RasterGrid:
    source = Path(path)
    if not source.is_file():
        raise ValueError("Arquivo raster nao encontrado.")
    if isinstance(band, bool) or not isinstance(band, int) or band < 1:
        raise ValueError("A banda raster deve ser um inteiro positivo.")
    try:
        with rasterio.open(source) as dataset:
            if band > dataset.count:
                raise ValueError("A banda solicitada nao existe no raster.")
            if dataset.crs is None:
                raise ValueError("O raster deve possuir CRS definido.")
            values = dataset.read(band, masked=True).astype(np.float64).filled(np.nan)
            return RasterGrid(values, dataset.transform, dataset.crs, source.stem)
    except RasterioIOError as error:
        raise ValueError(f"Nao foi possivel ler o raster: {source.name}.") from error


def read_kriging_mask(
    path: str | Path,
    destination_crs: Any,
    *,
    layer: str | None = None,
    resolution_m: float = 50,
) -> MaskPreparation:
    source = Path(path)
    if not source.is_file():
        raise ValueError("Arquivo de mascara nao encontrado.")
    extension = source.suffix.casefold()
    if extension not in RASTER_EXTENSIONS | VECTOR_MASK_EXTENSIONS:
        raise ValueError("A mascara deve ser raster ou uma camada vetorial suportada.")

    if extension in RASTER_EXTENSIONS:
        try:
            raster = read_raster(source)
        except ValueError:
            raster = None
        if raster is not None:
            return prepare_raster_mask(raster, destination_crs, resolution_m)

    if extension not in VECTOR_MASK_EXTENSIONS:
        raise ValueError("A mascara deve ser raster ou uma camada vetorial suportada.")
    vector = read_spatial_data(source, layer)
    return prepare_vector_mask(vector, destination_crs, resolution_m)


def _validated_nodata(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("O valor NoData deve ser numerico e finito.")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("O valor NoData deve ser numerico e finito.") from error
    if not np.isfinite(result):
        raise ValueError("O valor NoData deve ser numerico e finito.")
    return result


def write_geotiff_atomic(
    raster: RasterGrid,
    path: str | Path,
    nodata: float = -99_999,
) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    nodata_value = _validated_nodata(nodata)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f"{destination.stem}_",
        suffix=".tif",
        dir=destination.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    sidecar = Path(f"{temporary}.aux.xml")
    try:
        payload = np.where(np.isfinite(raster.data), raster.data, nodata_value)
        with rasterio.open(
            temporary,
            "w",
            driver="GTiff",
            height=raster.height,
            width=raster.width,
            count=1,
            dtype="float64",
            crs=raster.crs,
            transform=raster.transform,
            nodata=nodata_value,
            compress="DEFLATE",
            predictor=3,
        ) as dataset:
            dataset.write(payload, 1)
            dataset.set_band_description(1, raster.name)

        reopened = read_raster(temporary)
        same_geometry = (
            reopened.crs == raster.crs
            and reopened.data.shape == raster.data.shape
            and reopened.transform.almost_equals(raster.transform, precision=1e-12)
        )
        if not same_geometry:
            raise RuntimeError("A validacao da geometria do GeoTIFF temporario falhou.")
        if int(np.sum(~np.isfinite(reopened.data))) != int(np.sum(~np.isfinite(raster.data))):
            raise RuntimeError("A validacao de NoData do GeoTIFF temporario falhou.")
        finite = np.isfinite(raster.data)
        if not np.array_equal(reopened.data[finite], raster.data[finite]):
            raise RuntimeError("A validacao dos valores do GeoTIFF temporario falhou.")
        os.replace(temporary, destination)
        destination_sidecar = Path(f"{destination}.aux.xml")
        destination_sidecar.unlink(missing_ok=True)
        return destination
    finally:
        temporary.unlink(missing_ok=True)
        sidecar.unlink(missing_ok=True)


def _identifier(value: str) -> str:
    result = re.sub(r"[^A-Za-z0-9_]+", "_", str(value).lower()).strip("_")
    return result or "resultado"


def export_raster_flow(
    flow: RasterFlowResult,
    output_directory: str | Path,
    identifier: str = "resultado",
    nodata: float = -99_999,
) -> RasterExportPaths:
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    name = _identifier(identifier)
    raw = write_geotiff_atomic(
        flow.kriging.prediction,
        directory / f"krigagem_{name}.tif",
        nodata,
    )
    cropped = write_geotiff_atomic(
        flow.prediction_cropped,
        directory / f"krigagem_{name}_recorte_mascara.tif",
        nodata,
    )
    if flow.transformation.value == "original":
        return RasterExportPaths(raw, cropped)
    raw_original = write_geotiff_atomic(
        flow.prediction_original_full,
        directory / f"krigagem_{name}_escala_original.tif",
        nodata,
    )
    cropped_original = write_geotiff_atomic(
        flow.prediction_original_cropped,
        directory / f"krigagem_{name}_recorte_mascara_escala_original.tif",
        nodata,
    )
    return RasterExportPaths(raw, cropped, raw_original, cropped_original)
