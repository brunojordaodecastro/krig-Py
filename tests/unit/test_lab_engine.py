from __future__ import annotations

import geopandas as gpd
from shapely.geometry import Point

from krigagem.domain import Transformation
from krigagem.workflow.lab_engine import _prepare_values, _select_modeling_points


def test_prepare_values_accepts_active_geometry_with_non_default_name() -> None:
    samples = gpd.GeoDataFrame(
        {"valor": ["10", "20"], "geom": [Point(0, 0), Point(1, 1)]},
        geometry="geom",
        crs="EPSG:31982",
    )

    prepared, model_field = _prepare_values(samples, "valor", Transformation.ORIGINAL)

    assert model_field == "valor"
    assert prepared.geometry.name == "geom"
    assert prepared["valor"].tolist() == [10, 20]


def test_modeling_points_respect_outlier_removal_policy() -> None:
    diagnostics = gpd.GeoDataFrame(
        {
            "id": [1, 2, 3],
            "outlier_local_forte": [False, True, False],
        },
        geometry=[Point(0, 0), Point(1, 1), Point(2, 2)],
        crs="EPSG:31982",
    )

    flagged_only = _select_modeling_points(diagnostics, remove_outliers=False)
    removed = _select_modeling_points(diagnostics, remove_outliers=True)

    assert flagged_only["id"].tolist() == [1, 2, 3]
    assert removed["id"].tolist() == [1, 3]
    assert flagged_only is not diagnostics
