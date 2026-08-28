from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import contains, points, prepare


def build_convex_hull(points: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    hull = points.union_all().convex_hull if hasattr(points, "union_all") else points.unary_union.convex_hull
    return gpd.GeoDataFrame({"feature": ["convex_hull"]}, geometry=[hull], crs=points.crs)


def build_buffer(hull: gpd.GeoDataFrame, distance_m: float) -> gpd.GeoDataFrame:
    geometry = hull.geometry.buffer(distance_m)
    return gpd.GeoDataFrame({"feature": ["buffer_krigagem"]}, geometry=geometry, crs=hull.crs)


def intersect_masks(primary: gpd.GeoDataFrame, secondary: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    secondary_local = secondary.to_crs(primary.crs) if secondary.crs != primary.crs else secondary
    clipped = gpd.overlay(primary, secondary_local[["geometry"]], how="intersection")
    if clipped.empty:
        raise ValueError("A mascara informada nao intercepta a area de predicao.")
    return clipped


def _mask_geometry(mask: gpd.GeoDataFrame):
    return mask.geometry.union_all() if hasattr(mask.geometry, "union_all") else mask.geometry.unary_union


def _iter_valid_grid_arrays(
    mask: gpd.GeoDataFrame,
    resolution_m: float,
    scan_size: int,
):
    xs, ys = build_grid_axes(mask, resolution_m)
    width = len(xs)
    candidate_count = width * len(ys)
    mask_geometry = _mask_geometry(mask)
    prepare(mask_geometry)

    for start in range(0, candidate_count, scan_size):
        indices = np.arange(start, min(start + scan_size, candidate_count), dtype=np.int64)
        x_values = xs[indices % width]
        y_values = ys[indices // width]
        geometries = points(x_values, y_values)
        inside = contains(mask_geometry, geometries)
        if np.any(inside):
            yield indices[inside], geometries[inside]


def _grid_frame(indices: np.ndarray, geometries: np.ndarray, crs: object) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {"grid_id": indices},
        geometry=geometries,
        crs=crs,
    ).reset_index(drop=True)


def iter_regular_grid_blocks(
    mask: gpd.GeoDataFrame,
    resolution_m: float,
    block_size: int,
):
    if block_size <= 0:
        raise ValueError("block_size deve ser maior que zero.")

    for indices, geometries in _iter_valid_grid_arrays(mask, resolution_m, block_size):
        yield _grid_frame(indices, geometries, mask.crs)


def iter_packed_regular_grid_blocks(
    mask: gpd.GeoDataFrame,
    resolution_m: float,
    block_size: int,
):
    """Yield full blocks of valid cells while scanning the mask only once."""
    if block_size <= 0:
        raise ValueError("block_size deve ser maior que zero.")

    buffered_indices = np.asarray([], dtype=np.int64)
    buffered_geometries = np.asarray([], dtype=object)
    scan_size = max(block_size, 100_000)

    for indices, geometries in _iter_valid_grid_arrays(mask, resolution_m, scan_size):
        buffered_indices = np.concatenate((buffered_indices, indices))
        buffered_geometries = np.concatenate((buffered_geometries, geometries))
        while len(buffered_indices) >= block_size:
            yield _grid_frame(
                buffered_indices[:block_size],
                buffered_geometries[:block_size],
                mask.crs,
            )
            buffered_indices = buffered_indices[block_size:]
            buffered_geometries = buffered_geometries[block_size:]

    if len(buffered_indices):
        yield _grid_frame(buffered_indices, buffered_geometries, mask.crs)


def count_regular_grid_points(mask: gpd.GeoDataFrame, resolution_m: float, block_size: int) -> int:
    return sum(len(block) for block in iter_regular_grid_blocks(mask, resolution_m, block_size))


def build_regular_grid(mask: gpd.GeoDataFrame, resolution_m: float) -> gpd.GeoDataFrame:
    blocks = list(iter_regular_grid_blocks(mask, resolution_m, block_size=100_000))
    if not blocks:
        return gpd.GeoDataFrame({"grid_id": pd.Series(dtype="int64")}, geometry=[], crs=mask.crs)
    return gpd.GeoDataFrame(
        pd.concat(blocks, ignore_index=True),
        geometry="geometry",
        crs=mask.crs,
    )


def build_grid_axes(mask: gpd.GeoDataFrame, resolution_m: float) -> tuple[np.ndarray, np.ndarray]:
    minx, miny, maxx, maxy = mask.total_bounds
    xs = np.arange(minx, maxx + resolution_m, resolution_m)
    ys = np.arange(miny, maxy + resolution_m, resolution_m)
    return xs, ys


def adjust_resolution_to_grid_cap(mask: gpd.GeoDataFrame, resolution_m: float, max_grid_points: int) -> float:
    if max_grid_points <= 0:
        return resolution_m
    minx, miny, maxx, maxy = mask.total_bounds
    width = max(maxx - minx, resolution_m)
    height = max(maxy - miny, resolution_m)
    estimated_points = (width / resolution_m + 1.0) * (height / resolution_m + 1.0)
    if estimated_points <= max_grid_points:
        return resolution_m
    scale = float(np.sqrt(estimated_points / max_grid_points))
    return float(np.ceil(resolution_m * scale))
