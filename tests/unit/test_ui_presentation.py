from base64 import b64decode

import numpy as np
import pytest
from affine import Affine

from krigagem.raster import RasterGrid
from krigagem.ui import raster_preview_data_url


def test_raster_preview_keeps_nodata_transparent_and_limits_dimensions() -> None:
    values = np.arange(400, dtype=float).reshape(20, 20)
    values[:5, :5] = np.nan
    raster = RasterGrid(values, Affine(50, 0, 0, 0, -50, 1000), 31983)

    url = raster_preview_data_url(raster, maximum_side=16)
    svg = b64decode(url.split(",", 1)[1]).decode("utf-8")

    assert url.startswith("data:image/svg+xml;base64,")
    assert 'viewBox="0 0 10 10"' in svg
    assert 'fill="transparent"' in svg
    assert svg.count("<rect") < 101


def test_raster_preview_rejects_empty_result() -> None:
    raster = RasterGrid(np.full((20, 20), np.nan), Affine(1, 0, 0, 0, -1, 20), 31983)

    with pytest.raises(ValueError, match="nao possui valores"):
        raster_preview_data_url(raster)
