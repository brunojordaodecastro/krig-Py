from __future__ import annotations

from base64 import b64encode
from html import escape
from math import ceil

import numpy as np

from krigagem.raster import RasterGrid


_PALETTE = ("#083b66", "#0879a6", "#13a89e", "#83c95b", "#f1c84b", "#e56b2f")


def raster_preview_data_url(raster: RasterGrid, maximum_side: int = 96) -> str:
    if not isinstance(raster, RasterGrid):
        raise TypeError("A previa exige um RasterGrid.")
    if isinstance(maximum_side, bool) or not isinstance(maximum_side, int) or maximum_side < 16:
        raise ValueError("O limite da previa deve ser um inteiro maior ou igual a 16.")
    stride = max(1, ceil(max(raster.data.shape) / maximum_side))
    values = raster.data[::stride, ::stride]
    finite = np.isfinite(values)
    if not np.any(finite):
        raise ValueError("O raster nao possui valores validos para a previa.")
    low, high = np.quantile(values[finite], [0.02, 0.98])
    if not np.isfinite(low) or not np.isfinite(high):
        raise ValueError("Os limites da previa raster sao invalidos.")
    if high <= low:
        high = low + 1.0
    normalized = np.zeros(values.shape, dtype=np.float64)
    normalized[finite] = np.clip((values[finite] - low) / (high - low), 0, 1)
    color_indices = np.zeros(values.shape, dtype=np.int64)
    color_indices[finite] = np.minimum(
        (normalized[finite] * len(_PALETTE)).astype(np.int64),
        len(_PALETTE) - 1,
    )
    height, width = values.shape
    cells: list[str] = []
    for row, column in zip(*np.nonzero(finite), strict=True):
        color = _PALETTE[int(color_indices[row, column])]
        cells.append(
            f'<rect x="{column}" y="{row}" width="1" height="1" fill="{escape(color)}"/>'
        )
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        'preserveAspectRatio="xMidYMid meet" shape-rendering="crispEdges">'
        '<rect width="100%" height="100%" fill="transparent"/>'
        f'{"".join(cells)}</svg>'
    )
    encoded = b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"
