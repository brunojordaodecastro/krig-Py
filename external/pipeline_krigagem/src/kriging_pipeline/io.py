from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd


def _prepare_vector_for_gpkg(dataframe: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    prepared = dataframe.copy()
    reserved_names = {str(column).lower() for column in prepared.columns}
    rename_targets = {
        "fid": "source_fid",
        "geom": "source_geom",
    }
    rename_map: dict[str, str] = {}
    for column in prepared.columns:
        column_name = str(column).lower()
        if column_name not in rename_targets:
            continue
        candidate = rename_targets[column_name]
        suffix = 1
        while candidate.lower() in reserved_names:
            suffix += 1
            candidate = f"{rename_targets[column_name]}_{suffix}"
        rename_map[column] = candidate
        reserved_names.add(candidate.lower())
    if rename_map:
        prepared = prepared.rename(columns=rename_map)
    return prepared


def read_points(path: Path, layer: str | None = None) -> gpd.GeoDataFrame:
    try:
        return gpd.read_file(path, layer=layer, engine="pyogrio")
    except Exception:
        return gpd.read_file(path, layer=layer)


def write_vector(dataframe: gpd.GeoDataFrame, path: Path, layer: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    prepared = _prepare_vector_for_gpkg(dataframe)
    try:
        prepared.to_file(path, layer=layer, driver="GPKG", engine="pyogrio")
    except Exception:
        prepared.to_file(path, layer=layer, driver="GPKG")


def write_table(dataframe: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(path, index=False)


def write_numpy_grid_csv(
    path: Path,
    xs: np.ndarray,
    ys: np.ndarray,
    prediction: np.ndarray,
    variance: np.ndarray | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for row_index, y in enumerate(ys):
        for col_index, x in enumerate(xs):
            record: dict[str, Any] = {
                "x": float(x),
                "y": float(y),
                "prediction": float(prediction[row_index, col_index]) if np.isfinite(prediction[row_index, col_index]) else np.nan,
            }
            if variance is not None:
                record["variance"] = float(variance[row_index, col_index]) if np.isfinite(variance[row_index, col_index]) else np.nan
            rows.append(record)
    pd.DataFrame(rows).to_csv(path, index=False)


def write_raster(
    path: Path,
    data: np.ndarray,
    x_min: float,
    y_max: float,
    pixel_size: float,
    crs: Any,
    nodata: float = -9999.0,
) -> bool:
    try:
        import rasterio
        from rasterio.transform import from_origin
    except ImportError:
        return False

    path.parent.mkdir(parents=True, exist_ok=True)
    raster = np.where(np.isfinite(data), data, nodata).astype("float32")
    transform = from_origin(x_min, y_max, pixel_size, pixel_size)

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=raster.shape[0],
        width=raster.shape[1],
        count=1,
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dataset:
        dataset.write(raster, 1)
    return True
