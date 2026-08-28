from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np


@dataclass(frozen=True, slots=True)
class PreparationResult:
    points_metric: gpd.GeoDataFrame
    target_crs: str
    validation: dict[str, Any]


@dataclass(frozen=True, slots=True)
class DiagnosticResult:
    modeling_points: gpd.GeoDataFrame
    diagnostics: dict[str, Any]
    outlier_count: int
    hull: gpd.GeoDataFrame
    buffer: gpd.GeoDataFrame
    mask_used: gpd.GeoDataFrame
    mask_metadata: dict[str, Any]
    grid_resolution: float


@dataclass(frozen=True, slots=True)
class ModelingResult:
    variogram: dict[str, Any]
    cross_validation: dict[str, Any]


@dataclass(frozen=True, slots=True)
class InterpolationResult:
    grid: gpd.GeoDataFrame
    summary: dict[str, Any]
    prediction: np.ndarray
    variance: np.ndarray


@dataclass(frozen=True, slots=True)
class OutputResult:
    exports: dict[str, str]
    prediction_tif: Path
    variance_tif: Path
