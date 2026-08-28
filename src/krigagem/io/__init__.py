from __future__ import annotations

from typing import Any

__all__ = [
    "LayerInfo",
    "RasterExportPaths",
    "SpatialDataError",
    "export_raster_flow",
    "list_spatial_layers",
    "read_kriging_mask",
    "read_raster",
    "read_spatial_data",
    "validate_spatial_extension",
    "write_geotiff_atomic",
]


def __getattr__(name: str) -> Any:
    raster_names = {
        "RasterExportPaths",
        "export_raster_flow",
        "read_kriging_mask",
        "read_raster",
        "write_geotiff_atomic",
    }
    vector_names = {
        "LayerInfo",
        "SpatialDataError",
        "list_spatial_layers",
        "read_spatial_data",
        "validate_spatial_extension",
    }
    if name in raster_names:
        from krigagem.io import raster

        return getattr(raster, name)
    if name in vector_names:
        from krigagem.io import vector

        return getattr(vector, name)
    raise AttributeError(name)
