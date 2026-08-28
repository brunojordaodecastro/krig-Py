from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from affine import Affine
from shapely.geometry import box

from krigagem.domain import Transformation, VariogramModel
from krigagem.geostat import VariogramParameters
from krigagem.io import (
    export_raster_flow,
    read_kriging_mask,
    read_raster,
    write_geotiff_atomic,
)
from krigagem.preprocessing import buffer_interpolation, generate_convex_hull
from krigagem.raster import RasterGrid, execute_raster_flow


def test_geotiff_round_trip_preserves_geometry_values_and_nodata(tmp_path: Path) -> None:
    values = np.asarray([[1.25, np.nan], [3.5, 4.75]])
    source = RasterGrid(values, Affine(50, 0, 100, 0, -50, 300), 31983, "prediction")
    destination = tmp_path / "result.tif"

    write_geotiff_atomic(source, destination, -99_999)
    reopened = read_raster(destination)

    assert destination.is_file()
    assert reopened.crs == source.crs
    assert reopened.transform == source.transform
    np.testing.assert_allclose(reopened.data, values, equal_nan=True, rtol=0, atol=0)
    with rasterio.open(destination) as dataset:
        assert dataset.nodata == -99_999
        assert dataset.compression.name == "deflate"
        assert dataset.tags(ns="IMAGE_STRUCTURE")["PREDICTOR"] == "3"


def test_atomic_export_replaces_existing_file_only_after_validation(tmp_path: Path) -> None:
    path = tmp_path / "same.tif"
    first = RasterGrid(np.ones((2, 2)), Affine(1, 0, 0, 0, -1, 2), 31983)
    second = first.with_data(np.full((2, 2), 7.0))

    write_geotiff_atomic(first, path)
    write_geotiff_atomic(second, path)

    np.testing.assert_array_equal(read_raster(path).data, second.data)
    assert list(tmp_path.glob("same_*.tif")) == []


def test_mask_reader_supports_vector_and_raster_sources(tmp_path: Path) -> None:
    vector_path = tmp_path / "mask.gpkg"
    gpd.GeoDataFrame(geometry=[box(13, 27, 1017, 983)], crs=31983).to_file(
        vector_path,
        layer="limite",
        driver="GPKG",
    )

    vector = read_kriging_mask(vector_path, 31983, layer="limite", resolution_m=50)
    raster_path = tmp_path / "mask.tif"
    write_geotiff_atomic(vector.raster, raster_path)
    raster = read_kriging_mask(raster_path, 31983, resolution_m=50)

    assert vector.source_kind == "vector"
    assert raster.source_kind == "raster"
    assert raster.raster.bounds == vector.raster.bounds
    np.testing.assert_array_equal(
        np.isfinite(raster.raster.data),
        np.isfinite(vector.raster.data),
    )


def test_flow_export_uses_compatible_names_and_original_scale(tmp_path: Path) -> None:
    coordinates = np.asarray([(0, 0), (100, 0), (0, 100), (100, 100)])
    samples = gpd.GeoDataFrame(
        {"valor": [2.0, 2.2, 2.1, 2.3]},
        geometry=gpd.points_from_xy(coordinates[:, 0], coordinates[:, 1]),
        crs=31983,
    )
    buffer = buffer_interpolation(generate_convex_hull(samples), 50)
    mask = RasterGrid(np.ones((2, 2)), Affine(50, 0, 0, 0, -50, 100), 31983)
    model = VariogramParameters(VariogramModel.EXPONENTIAL, 0.1, 0.5, 100)
    flow = execute_raster_flow(
        samples,
        "valor",
        model,
        buffer,
        mask,
        transformation=Transformation.LOG,
        nmin=3,
        nmax=4,
        smearing_factor=1.05,
    )

    paths = export_raster_flow(flow, tmp_path, "Teste Cidade", -99_999)

    assert paths.raw_geotiff.name == "krigagem_teste_cidade.tif"
    assert paths.cropped_geotiff.name == "krigagem_teste_cidade_recorte_mascara.tif"
    assert paths.raw_original_scale_geotiff is not None
    assert paths.raw_original_scale_geotiff.name == "krigagem_teste_cidade_escala_original.tif"
    assert paths.cropped_original_scale_geotiff is not None
    assert all(path.is_file() for path in (
        paths.raw_geotiff,
        paths.cropped_geotiff,
        paths.raw_original_scale_geotiff,
        paths.cropped_original_scale_geotiff,
    ))
