import geopandas as gpd
import numpy as np
import pytest
from affine import Affine
from shapely.geometry import Polygon, box

from krigagem.raster import (
    RasterGrid,
    align_bounds,
    create_exact_grid,
    create_prediction_area,
    crop_to_mask,
    prepare_raster_mask,
    prepare_vector_mask,
)


def test_exact_grid_aligns_irregular_bounds_to_origin() -> None:
    aligned = align_bounds((13, 27, 1017, 983), 50)
    grid = create_exact_grid((13, 27, 1017, 983), 50, 31983)

    assert aligned == (0, 0, 1050, 1000)
    assert grid.bounds == (0, 0, 1050, 1000)
    assert grid.data.shape == (20, 21)
    assert grid.resolution_m == 50
    np.testing.assert_allclose(
        grid.cell_centers([0, 20, 399, 419]),
        [[25, 975], [1025, 975], [25, 25], [1025, 25]],
    )


def test_grid_validation_rejects_unsafe_geometry() -> None:
    with pytest.raises(ValueError, match="resolucao"):
        align_bounds((0, 0, 1, 1), 0)
    with pytest.raises(ValueError, match="largura e altura"):
        create_exact_grid((0, 0, 0, 10), 1, 31983)
    with pytest.raises(ValueError, match="projetado em metros"):
        create_exact_grid((0, 0, 1, 1), 0.1, 4326)
    with pytest.raises(ValueError, match="sem rotacao"):
        RasterGrid(np.ones((2, 2)), Affine(1, 0.1, 0, 0, -1, 2), 31983)


def test_vector_mask_reprojects_and_uses_cell_centers() -> None:
    polygon = gpd.GeoDataFrame(
        geometry=[box(13, 27, 1017, 983)],
        crs=31983,
    ).to_crs(4326)

    preparation = prepare_vector_mask(polygon, 31983, 50)

    assert preparation.reprojected_in_memory is True
    assert preparation.resampled_in_memory is False
    assert preparation.raster.bounds == (0, 0, 1050, 1000)
    assert preparation.raster.valid_cell_count == 380
    assert np.isnan(preparation.raster.data[:, 20]).all()
    assert np.isnan(preparation.raster.data[19, :]).all()


def test_prediction_area_extends_mask_and_crop_applies_nodata() -> None:
    mask_values = np.ones((6, 6), dtype=float)
    mask_values[0, 0] = np.nan
    mask_values[-1, -1] = np.nan
    mask = RasterGrid(mask_values, Affine(50, 0, 0, 0, -50, 300), 31983, "mask")
    buffer = gpd.GeoDataFrame(geometry=[box(-50, -50, 350, 350)], crs=31983)

    area = create_prediction_area(mask, buffer)
    values = np.arange(area.data.size, dtype=float).reshape(area.data.shape)
    cropped = crop_to_mask(area.with_data(values), mask)

    assert area.bounds == (-50, -50, 350, 350)
    assert area.data.shape == (8, 8)
    assert area.valid_cell_count == 64
    assert cropped.bounds == mask.bounds
    np.testing.assert_array_equal(
        np.flatnonzero(np.isfinite(cropped.data.ravel())),
        np.arange(36)[1:-1],
    )
    np.testing.assert_array_equal(cropped.data[1:-1], values[2:6, 1:7])


def test_raster_mask_resamples_on_source_lattice() -> None:
    source = RasterGrid(
        np.asarray([[1, np.nan], [1, 1]], dtype=float),
        Affine(100, 0, 13, 0, -75, 177),
        31983,
        "source",
    )

    preparation = prepare_raster_mask(source, 31983, 50)

    assert preparation.reprojected_in_memory is False
    assert preparation.resampled_in_memory is True
    assert preparation.raster.bounds == (13, 27, 213, 177)
    assert preparation.raster.data.shape == (3, 4)
    assert set(np.unique(preparation.raster.data[np.isfinite(preparation.raster.data)])) == {1.0}


def test_vector_mask_rejects_non_polygon_geometry() -> None:
    triangle = Polygon([(0, 0), (1, 0), (0, 1)])
    lines = gpd.GeoDataFrame(geometry=[triangle.boundary], crs=31983)

    with pytest.raises(ValueError, match="geometria de poligono"):
        prepare_vector_mask(lines, 31983, 50)
