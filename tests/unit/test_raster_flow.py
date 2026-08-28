import geopandas as gpd
import numpy as np
import pytest
from affine import Affine

from krigagem.domain import VariogramModel
from krigagem.geostat import VariogramParameters
from krigagem.preprocessing import buffer_interpolation, generate_convex_hull
from krigagem.raster import RasterGrid, execute_raster_flow, krige_raster_blocks


def _samples() -> gpd.GeoDataFrame:
    x, y = np.meshgrid(np.arange(0, 301, 100), np.arange(0, 301, 100))
    return gpd.GeoDataFrame(
        {"valor": 2 + x.ravel() / 300 + y.ravel() / 600},
        geometry=gpd.points_from_xy(x.ravel(), y.ravel()),
        crs=31983,
    )


def _mask() -> RasterGrid:
    values = np.ones((6, 6), dtype=float)
    values.ravel()[[0, 5, 30, 35]] = np.nan
    return RasterGrid(values, Affine(50, 0, 0, 0, -50, 300), 31983, "mask")


def _model() -> VariogramParameters:
    return VariogramParameters(VariogramModel.EXPONENTIAL, 0.2, 0.8, 240)


def test_block_size_does_not_change_predictions() -> None:
    samples = _samples()
    area = RasterGrid(np.ones((8, 8)), Affine(50, 0, -50, 0, -50, 350), 31983)
    progress: list[tuple[float, int, int]] = []

    blocked = krige_raster_blocks(
        samples,
        "valor",
        _model(),
        area,
        nmin=3,
        nmax=8,
        block_size=7,
        progress=lambda fraction, block, total: progress.append((fraction, block, total)),
    )
    single = krige_raster_blocks(
        samples,
        "valor",
        _model(),
        area,
        nmin=3,
        nmax=8,
        block_size=10_000,
    )

    np.testing.assert_allclose(blocked.prediction.data, single.prediction.data, rtol=0, atol=0)
    np.testing.assert_allclose(blocked.variance.data, single.variance.data, rtol=0, atol=0)
    assert blocked.processed_cells == blocked.estimated_cells == 64
    assert blocked.cells_without_estimate == 0
    assert blocked.number_of_blocks == 10
    assert progress[-1] == (1, 10, 10)


def test_flow_crops_mask_and_returns_log_scale() -> None:
    samples = _samples()
    buffer = buffer_interpolation(generate_convex_hull(samples), 50)

    flow = execute_raster_flow(
        samples,
        "valor",
        _model(),
        buffer,
        _mask(),
        transformation="log",
        nmin=3,
        nmax=8,
        block_size=7,
        smearing_factor=1.1,
    )

    assert flow.prediction_area.bounds == (-50, -50, 350, 350)
    assert flow.prediction_cropped.bounds == (0, 0, 300, 300)
    assert flow.prediction_cropped.valid_cell_count == 32
    assert flow.smearing_factor == 1.1
    valid = np.isfinite(flow.prediction_cropped.data)
    np.testing.assert_allclose(
        flow.prediction_original_cropped.data[valid],
        1.1 * np.exp(flow.prediction_cropped.data[valid]),
        rtol=1e-14,
    )


def test_original_scale_flow_uses_identity_factor() -> None:
    samples = _samples()
    buffer = buffer_interpolation(generate_convex_hull(samples), 50)

    flow = execute_raster_flow(
        samples,
        "valor",
        _model(),
        buffer,
        _mask(),
        transformation="original",
        nmin=3,
        nmax=8,
        smearing_factor=1.7,
    )

    assert flow.smearing_factor == 1.0
    assert flow.return_method == "identidade"
    np.testing.assert_array_equal(
        flow.prediction_original_cropped.data,
        flow.prediction_cropped.data,
    )


def test_raster_kriging_rejects_bad_inputs_and_tracks_insufficient_neighbors() -> None:
    samples = _samples()
    area = RasterGrid(np.ones((1, 1)), Affine(50, 0, 10_000, 0, -50, 10_050), 31983)

    result = krige_raster_blocks(
        samples,
        "valor",
        _model(),
        area,
        nmin=3,
        nmax=8,
        max_distance=100,
        block_size=1,
    )

    assert result.estimated_cells == 0
    assert result.cells_without_estimate == 1
    assert result.warnings == ("Bloco 1: 1 celulas com status insufficient_neighbors.",)
    with pytest.raises(ValueError, match="tamanho do bloco"):
        krige_raster_blocks(samples, "valor", _model(), area, block_size=0)
    with pytest.raises(ValueError, match="mesmo CRS"):
        krige_raster_blocks(samples.to_crs(31982), "valor", _model(), area)
