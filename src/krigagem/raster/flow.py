from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Callable

import geopandas as gpd
import numpy as np

from krigagem.diagnostics import return_to_original_scale
from krigagem.domain import Transformation
from krigagem.geostat import Neighborhood, VariogramParameters, ordinary_kriging
from krigagem.raster.core import RasterGrid, create_prediction_area, crop_to_mask


ProgressCallback = Callable[[float, int, int], None]


@dataclass(frozen=True, slots=True)
class RasterKrigingResult:
    prediction: RasterGrid
    variance: RasterGrid
    processed_cells: int
    estimated_cells: int
    cells_without_estimate: int
    elapsed_seconds: float
    result_memory_mb: float
    block_size: int
    number_of_blocks: int
    warnings: tuple[str, ...]
    valid_samples: int
    excluded_samples: int


@dataclass(frozen=True, slots=True)
class RasterFlowResult:
    prediction_area: RasterGrid
    kriging: RasterKrigingResult
    prediction_cropped: RasterGrid
    variance_cropped: RasterGrid
    prediction_original_full: RasterGrid
    variance_original_full: RasterGrid
    prediction_original_cropped: RasterGrid
    variance_original_cropped: RasterGrid
    transformation: Transformation
    smearing_factor: float
    return_method: str


def _prepared_samples(
    samples: gpd.GeoDataFrame,
    value_column: str,
) -> tuple[np.ndarray, np.ndarray, int]:
    if not isinstance(samples, gpd.GeoDataFrame) or value_column not in samples:
        raise ValueError("As amostras ou a coluna de modelagem sao invalidas.")
    if samples.crs is None:
        raise ValueError("As amostras devem possuir CRS definido.")
    values = np.asarray(samples[value_column], dtype=np.float64)
    geometry = samples.geometry
    valid = (
        np.isfinite(values)
        & geometry.notna().to_numpy()
        & ~geometry.is_empty.to_numpy()
        & geometry.is_valid.to_numpy()
        & geometry.geom_type.isin(["Point"]).to_numpy()
    )
    prepared = samples.loc[valid]
    if len(prepared) < 3:
        raise ValueError("Sao necessarias pelo menos 3 amostras validas para executar a krigagem.")
    coordinates = np.column_stack((prepared.geometry.x, prepared.geometry.y)).astype(np.float64)
    return coordinates, values[valid], int(np.sum(~valid))


def krige_raster_blocks(
    samples: gpd.GeoDataFrame,
    value_column: str,
    variogram: VariogramParameters,
    prediction_area: RasterGrid,
    *,
    nmin: int = 5,
    nmax: int = 16,
    max_distance: float | None = None,
    block_size: int = 10_000,
    progress: ProgressCallback | None = None,
) -> RasterKrigingResult:
    if not prediction_area.crs.is_projected:
        raise ValueError("A area raster deve usar CRS projetado em metros.")
    if samples.crs is None or samples.crs != prediction_area.crs:
        raise ValueError("A area raster deve usar o mesmo CRS das amostras.")
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
        raise ValueError("O tamanho do bloco deve ser um inteiro positivo.")
    coordinates, values, excluded = _prepared_samples(samples, value_column)
    neighborhood = Neighborhood(nmin=nmin, nmax=nmax, max_distance=max_distance)
    valid_cells = np.flatnonzero(np.isfinite(prediction_area.data.ravel(order="C")))
    if len(valid_cells) == 0:
        raise ValueError("A area de predicao nao possui celulas validas.")

    predictions = np.full(prediction_area.data.size, np.nan, dtype=np.float64)
    variances = np.full(prediction_area.data.size, np.nan, dtype=np.float64)
    warnings: list[str] = []
    number_of_blocks = int(np.ceil(len(valid_cells) / block_size))
    started = perf_counter()
    for block_number, start in enumerate(range(0, len(valid_cells), block_size), start=1):
        cells = valid_cells[start : start + block_size]
        result = ordinary_kriging(
            coordinates,
            values,
            prediction_area.cell_centers(cells),
            variogram,
            neighborhood,
        )
        predictions[cells] = result.predictions
        variances[cells] = result.variances
        for status in sorted(set(result.statuses) - {"estimated"}):
            count = result.statuses.count(status)
            warnings.append(f"Bloco {block_number}: {count} celulas com status {status}.")
        if progress is not None:
            progress(block_number / number_of_blocks, block_number, number_of_blocks)
    elapsed = perf_counter() - started

    prediction = prediction_area.with_data(
        predictions.reshape(prediction_area.data.shape),
        "renda_krig",
    )
    variance = prediction_area.with_data(
        variances.reshape(prediction_area.data.shape),
        "variancia_krigagem",
    )
    estimated = int(np.sum(np.isfinite(predictions[valid_cells])))
    return RasterKrigingResult(
        prediction=prediction,
        variance=variance,
        processed_cells=len(valid_cells),
        estimated_cells=estimated,
        cells_without_estimate=len(valid_cells) - estimated,
        elapsed_seconds=elapsed,
        result_memory_mb=(predictions.nbytes + variances.nbytes) / 1024**2,
        block_size=block_size,
        number_of_blocks=number_of_blocks,
        warnings=tuple(dict.fromkeys(warnings)),
        valid_samples=len(coordinates),
        excluded_samples=excluded,
    )


def _original_scale_rasters(
    prediction: RasterGrid,
    variance: RasterGrid,
    transformation: Transformation,
    smearing_factor: float,
) -> tuple[RasterGrid, RasterGrid, float, str]:
    returned = return_to_original_scale(
        prediction.data.ravel(order="C"),
        variance.data.ravel(order="C"),
        transformation,
        smearing_factor,
    )
    return (
        prediction.with_data(
            returned.predictions.reshape(prediction.data.shape),
            "renda_krig_escala_original",
        ),
        variance.with_data(
            returned.variances.reshape(variance.data.shape),
            "variancia_escala_original",
        ),
        returned.smearing_factor,
        returned.method,
    )


def execute_raster_flow(
    samples: gpd.GeoDataFrame,
    value_column: str,
    variogram: VariogramParameters,
    buffer: gpd.GeoDataFrame,
    mask: RasterGrid,
    *,
    transformation: Transformation | str = Transformation.ORIGINAL,
    nmin: int = 5,
    nmax: int = 16,
    max_distance: float | None = None,
    block_size: int = 10_000,
    smearing_factor: float = 1.0,
    progress: ProgressCallback | None = None,
) -> RasterFlowResult:
    try:
        selected_transformation = Transformation(transformation)
    except ValueError as error:
        raise ValueError("Transformacao invalida para o fluxo raster.") from error
    area = create_prediction_area(mask, buffer)
    result = krige_raster_blocks(
        samples,
        value_column,
        variogram,
        area,
        nmin=nmin,
        nmax=nmax,
        max_distance=max_distance,
        block_size=block_size,
        progress=progress,
    )
    cropped_prediction = crop_to_mask(result.prediction, mask)
    cropped_variance = crop_to_mask(
        result.variance,
        mask,
        name="variancia_krigagem",
    )
    original_full, original_variance_full, effective_smearing, return_method = _original_scale_rasters(
        result.prediction,
        result.variance,
        selected_transformation,
        smearing_factor,
    )
    original_cropped, original_variance_cropped, _, _ = _original_scale_rasters(
        cropped_prediction,
        cropped_variance,
        selected_transformation,
        smearing_factor,
    )
    return RasterFlowResult(
        prediction_area=area,
        kriging=result,
        prediction_cropped=cropped_prediction,
        variance_cropped=cropped_variance,
        prediction_original_full=original_full,
        variance_original_full=original_variance_full,
        prediction_original_cropped=original_cropped,
        variance_original_cropped=original_variance_cropped,
        transformation=selected_transformation,
        smearing_factor=effective_smearing,
        return_method=return_method,
    )
