from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor
from numbers import Real
from typing import Any, Iterable

import geopandas as gpd
import numpy as np
from affine import Affine
from pyproj import CRS
from rasterio.features import rasterize
from rasterio.transform import array_bounds, from_origin
from rasterio.warp import Resampling, reproject
from shapely.geometry.base import BaseGeometry


Bounds = tuple[float, float, float, float]


def _resolution(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("A resolucao da grade deve ser positiva.")
    result = float(value)
    if not np.isfinite(result) or result <= 0:
        raise ValueError("A resolucao da grade deve ser positiva.")
    return result


def _origin(value: Iterable[float]) -> tuple[float, float]:
    result = np.asarray(tuple(value), dtype=np.float64)
    if result.shape != (2,) or not np.all(np.isfinite(result)):
        raise ValueError("A origem da grade deve possuir coordenadas X e Y finitas.")
    return float(result[0]), float(result[1])


def _bounds(value: Iterable[float]) -> Bounds:
    result = np.asarray(tuple(value), dtype=np.float64)
    if result.shape != (4,) or not np.all(np.isfinite(result)):
        raise ValueError("A extensao da grade deve possuir quatro limites finitos.")
    left, bottom, right, top = result
    if right <= left or top <= bottom:
        raise ValueError("A extensao da grade deve possuir largura e altura positivas.")
    return float(left), float(bottom), float(right), float(top)


def _defined_crs(value: Any) -> CRS:
    try:
        crs = CRS.from_user_input(value)
    except Exception as error:
        raise ValueError("O CRS da grade nao foi informado ou e invalido.") from error
    return crs


def _metric_crs(value: Any) -> CRS:
    crs = _defined_crs(value)
    units = {
        (axis.unit_name or "").casefold()
        for axis in crs.axis_info[:2]
    }
    if not crs.is_projected or not units or not units.issubset(
        {"metre", "meter", "metres", "meters", "m"}
    ):
        raise ValueError("O CRS da grade deve ser projetado em metros.")
    return crs


@dataclass(frozen=True, slots=True)
class RasterGrid:
    data: np.ndarray
    transform: Affine
    crs: CRS
    name: str = "raster"

    def __post_init__(self) -> None:
        values = np.asarray(self.data, dtype=np.float64)
        if values.ndim != 2 or 0 in values.shape:
            raise ValueError("O raster deve possuir uma matriz bidimensional nao vazia.")
        if not isinstance(self.transform, Affine):
            raise ValueError("A transformacao espacial do raster e invalida.")
        if (
            not np.isfinite(tuple(self.transform)[:6]).all()
            or self.transform.a <= 0
            or self.transform.e >= 0
            or abs(self.transform.b) > 1e-12
            or abs(self.transform.d) > 1e-12
        ):
            raise ValueError("O raster deve possuir grade regular sem rotacao.")
        object.__setattr__(self, "data", values)
        object.__setattr__(self, "crs", _defined_crs(self.crs))

    @property
    def height(self) -> int:
        return int(self.data.shape[0])

    @property
    def width(self) -> int:
        return int(self.data.shape[1])

    @property
    def resolution_m(self) -> float:
        return float(self.transform.a)

    @property
    def resolution(self) -> tuple[float, float]:
        return float(self.transform.a), float(-self.transform.e)

    @property
    def bounds(self) -> Bounds:
        left, bottom, right, top = array_bounds(self.height, self.width, self.transform)
        return float(left), float(bottom), float(right), float(top)

    @property
    def valid_cell_count(self) -> int:
        return int(np.sum(np.isfinite(self.data)))

    def with_data(self, data: Any, name: str | None = None) -> RasterGrid:
        return RasterGrid(
            np.asarray(data, dtype=np.float64),
            self.transform,
            self.crs,
            self.name if name is None else name,
        )

    def cell_centers(self, flat_indices: Any) -> np.ndarray:
        indices = np.asarray(flat_indices, dtype=np.int64).reshape(-1)
        if np.any(indices < 0) or np.any(indices >= self.height * self.width):
            raise ValueError("A grade recebeu indices de celula fora dos limites.")
        rows, columns = np.divmod(indices, self.width)
        x = self.transform.c + (columns + 0.5) * self.transform.a
        y = self.transform.f + (rows + 0.5) * self.transform.e
        return np.column_stack((x, y)).astype(np.float64, copy=False)


@dataclass(frozen=True, slots=True)
class MaskPreparation:
    raster: RasterGrid
    reprojected_in_memory: bool
    resampled_in_memory: bool
    source_kind: str


def align_bounds(
    bounds: Iterable[float],
    resolution_m: float,
    origin: Iterable[float] = (0, 0),
) -> Bounds:
    """Expand bounds to the same lattice used by the R/terra workflow."""
    left, bottom, right, top = _bounds(bounds)
    resolution = _resolution(resolution_m)
    origin_x, origin_y = _origin(origin)
    tolerance = resolution * 1e-9
    aligned_left = origin_x + floor((left - origin_x + tolerance) / resolution) * resolution
    aligned_right = origin_x + ceil((right - origin_x - tolerance) / resolution) * resolution
    aligned_bottom = origin_y + floor((bottom - origin_y + tolerance) / resolution) * resolution
    aligned_top = origin_y + ceil((top - origin_y - tolerance) / resolution) * resolution
    if aligned_right <= aligned_left:
        aligned_right = aligned_left + resolution
    if aligned_top <= aligned_bottom:
        aligned_top = aligned_bottom + resolution
    return aligned_left, aligned_bottom, aligned_right, aligned_top


def create_exact_grid(
    bounds: Iterable[float],
    resolution_m: float,
    crs: Any,
    origin: Iterable[float] = (0, 0),
    *,
    fill_value: float = np.nan,
    name: str = "raster",
) -> RasterGrid:
    resolution = _resolution(resolution_m)
    left, bottom, right, top = align_bounds(bounds, resolution, origin)
    width = int(round((right - left) / resolution))
    height = int(round((top - bottom) / resolution))
    data = np.full((height, width), fill_value, dtype=np.float64)
    return RasterGrid(
        data,
        from_origin(left, top, resolution, resolution),
        _metric_crs(crs),
        name,
    )


def rasterize_polygons(
    geometries: Iterable[BaseGeometry],
    template: RasterGrid,
    *,
    name: str,
) -> RasterGrid:
    usable = [geometry for geometry in geometries if geometry is not None and not geometry.is_empty]
    if not usable:
        raise ValueError("A mascara vetorial nao possui geometrias validas.")
    values = rasterize(
        ((geometry, 1.0) for geometry in usable),
        out_shape=(template.height, template.width),
        transform=template.transform,
        fill=np.nan,
        all_touched=False,
        dtype="float64",
    )
    return template.with_data(values, name)


def prepare_vector_mask(
    polygons: gpd.GeoDataFrame,
    destination_crs: Any,
    resolution_m: float = 50,
) -> MaskPreparation:
    if not isinstance(polygons, gpd.GeoDataFrame) or polygons.empty:
        raise ValueError("A mascara vetorial deve ser uma camada espacial nao vazia.")
    if polygons.crs is None:
        raise ValueError("A mascara vetorial deve possuir CRS definido.")
    geometry_types = set(polygons.geometry.geom_type.dropna())
    if not geometry_types or not geometry_types.issubset({"Polygon", "MultiPolygon"}):
        raise ValueError("A mascara vetorial deve possuir geometria de poligono.")
    destination = _metric_crs(destination_crs)
    source = CRS.from_user_input(polygons.crs)
    reprojected = source != destination
    prepared = polygons.to_crs(destination) if reprojected else polygons.copy()
    valid = prepared.geometry.notna() & ~prepared.geometry.is_empty & prepared.geometry.is_valid
    prepared = prepared.loc[valid]
    if prepared.empty:
        raise ValueError("A mascara vetorial nao possui geometrias validas.")
    template = create_exact_grid(
        prepared.total_bounds,
        resolution_m,
        destination,
        origin=(0, 0),
        name="mascara_area_urbanizada",
    )
    mask = rasterize_polygons(
        prepared.geometry,
        template,
        name="mascara_area_urbanizada",
    )
    return MaskPreparation(mask, reprojected, False, "vector")


def prepare_raster_mask(
    source: RasterGrid,
    destination_crs: Any,
    resolution_m: float = 50,
) -> MaskPreparation:
    destination = _metric_crs(destination_crs)
    resolution = _resolution(resolution_m)
    reprojected = source.crs != destination
    resampled = not all(
        np.isclose(value, resolution, rtol=0, atol=1e-7)
        for value in source.resolution
    )
    if not reprojected and not resampled:
        mask = source.with_data(
            np.where(np.isfinite(source.data), 1.0, np.nan),
            "mascara_area_urbanizada",
        )
        return MaskPreparation(mask, False, False, "raster")

    if reprojected:
        from rasterio.warp import calculate_default_transform

        transform, width, height = calculate_default_transform(
            source.crs,
            destination,
            source.width,
            source.height,
            *source.bounds,
            resolution=resolution,
        )
        destination_grid = RasterGrid(
            np.full((height, width), np.nan),
            transform,
            destination,
            "mascara_area_urbanizada",
        )
    else:
        left, bottom, _, _ = source.bounds
        destination_grid = create_exact_grid(
            source.bounds,
            resolution,
            destination,
            origin=(left, bottom),
            name="mascara_area_urbanizada",
        )

    values = np.full(destination_grid.data.shape, np.nan, dtype=np.float64)
    reproject(
        source=source.data,
        destination=values,
        src_transform=source.transform,
        src_crs=source.crs,
        src_nodata=np.nan,
        dst_transform=destination_grid.transform,
        dst_crs=destination_grid.crs,
        dst_nodata=np.nan,
        resampling=Resampling.nearest,
    )
    mask = destination_grid.with_data(
        np.where(np.isfinite(values), 1.0, np.nan),
        "mascara_area_urbanizada",
    )
    return MaskPreparation(mask, reprojected, resampled, "raster")


def create_prediction_area(mask: RasterGrid, buffer: gpd.GeoDataFrame) -> RasterGrid:
    _metric_crs(mask.crs)
    if not np.isclose(mask.resolution[0], mask.resolution[1], rtol=0, atol=1e-9):
        raise ValueError("A mascara preparada deve possuir resolucao quadrada.")
    if not isinstance(buffer, gpd.GeoDataFrame) or buffer.empty:
        raise ValueError("O buffer de interpolacao nao esta disponivel.")
    if buffer.crs is None:
        raise ValueError("O buffer de interpolacao deve possuir CRS definido.")
    prepared = buffer.to_crs(mask.crs)
    valid = prepared.geometry.notna() & ~prepared.geometry.is_empty & prepared.geometry.is_valid
    prepared = prepared.loc[valid]
    if prepared.empty:
        raise ValueError("O buffer de interpolacao nao possui geometrias validas.")
    mask_left, mask_bottom, mask_right, mask_top = mask.bounds
    buffer_left, buffer_bottom, buffer_right, buffer_top = prepared.total_bounds
    combined = (
        min(mask_left, buffer_left),
        min(mask_bottom, buffer_bottom),
        max(mask_right, buffer_right),
        max(mask_top, buffer_top),
    )
    template = create_exact_grid(
        combined,
        mask.resolution_m,
        mask.crs,
        origin=(mask_left, mask_bottom),
        name="area_interpolacao",
    )
    return rasterize_polygons(
        [prepared.geometry.union_all()],
        template,
        name="area_interpolacao",
    )


def _same_lattice(first: RasterGrid, second: RasterGrid) -> bool:
    resolution_x, resolution_y = first.resolution
    return (
        first.crs == second.crs
        and np.allclose(first.resolution, second.resolution, rtol=0, atol=1e-9)
        and np.isclose(
            (second.bounds[0] - first.bounds[0]) / resolution_x,
            round((second.bounds[0] - first.bounds[0]) / resolution_x),
            rtol=0,
            atol=1e-9,
        )
        and np.isclose(
            (first.bounds[3] - second.bounds[3]) / resolution_y,
            round((first.bounds[3] - second.bounds[3]) / resolution_y),
            rtol=0,
            atol=1e-9,
        )
    )


def crop_to_mask(raster: RasterGrid, mask: RasterGrid, *, name: str = "Height") -> RasterGrid:
    if raster.crs != mask.crs:
        raise ValueError("O raster e a mascara devem usar o mesmo CRS.")
    values = np.full(mask.data.shape, np.nan, dtype=np.float64)
    if _same_lattice(raster, mask):
        resolution_x, resolution_y = raster.resolution
        column = int(round((mask.bounds[0] - raster.bounds[0]) / resolution_x))
        row = int(round((raster.bounds[3] - mask.bounds[3]) / resolution_y))
        if (
            row >= 0
            and column >= 0
            and row + mask.height <= raster.height
            and column + mask.width <= raster.width
        ):
            values[:] = raster.data[row : row + mask.height, column : column + mask.width]
        else:
            reproject(
                source=raster.data,
                destination=values,
                src_transform=raster.transform,
                src_crs=raster.crs,
                src_nodata=np.nan,
                dst_transform=mask.transform,
                dst_crs=mask.crs,
                dst_nodata=np.nan,
                resampling=Resampling.nearest,
            )
    else:
        reproject(
            source=raster.data,
            destination=values,
            src_transform=raster.transform,
            src_crs=raster.crs,
            src_nodata=np.nan,
            dst_transform=mask.transform,
            dst_crs=mask.crs,
            dst_nodata=np.nan,
            resampling=Resampling.nearest,
        )
    values[~np.isfinite(mask.data)] = np.nan
    return mask.with_data(values, name)
