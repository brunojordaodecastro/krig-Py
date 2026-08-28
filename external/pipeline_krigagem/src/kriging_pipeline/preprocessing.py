from __future__ import annotations

import math

import geopandas as gpd
from pyproj import CRS


def suggest_utm_epsg(dataframe: gpd.GeoDataFrame) -> int:
    centroid = dataframe.to_crs(4326).union_all().centroid if hasattr(dataframe, "union_all") else dataframe.to_crs(4326).unary_union.centroid
    lon = centroid.x
    lat = centroid.y
    zone = int(math.floor((lon + 180.0) / 6.0) + 1)
    if lat < 0:
        return 32700 + zone
    return 32600 + zone


def reproject_to_metric_crs(dataframe: gpd.GeoDataFrame, target_crs: str) -> tuple[gpd.GeoDataFrame, str]:
    if target_crs == "auto_utm":
        if dataframe.crs is not None:
            source_crs = CRS.from_user_input(dataframe.crs)
            if source_crs.is_projected:
                axis_info = source_crs.axis_info or []
                if axis_info and all(axis.unit_name and axis.unit_name.lower().startswith("metre") for axis in axis_info[:2]):
                    return dataframe.copy(), source_crs.to_string()
        epsg = suggest_utm_epsg(dataframe)
        return dataframe.to_crs(epsg=epsg), f"EPSG:{epsg}"
    return dataframe.to_crs(target_crs), target_crs
