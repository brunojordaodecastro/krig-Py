import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Point, Polygon

from krigagem.preprocessing import (
    buffer_interpolation,
    generate_convex_hull,
    generate_data_alerts,
    summarize_geometries,
    validate_metric_crs,
)


def test_crs_validation_blocks_missing_geographic_and_non_metric_units() -> None:
    base = gpd.GeoDataFrame({"valor": [1]}, geometry=[Point(0, 0)])

    missing = validate_metric_crs(base)
    geographic = validate_metric_crs(base.set_crs(4326))
    feet = validate_metric_crs(base.set_crs(2263))
    metric = validate_metric_crs(base.set_crs(31983))

    assert (missing.status, missing.valid, missing.unit) == ("sem_crs", False, None)
    assert (geographic.status, geographic.valid, geographic.unit) == ("crs_geografico", False, None)
    assert (feet.status, feet.valid, feet.unit) == (
        "crs_projetado_nao_metrico",
        False,
        "US survey foot",
    )
    assert (metric.status, metric.valid, metric.unit) == ("crs_plano", True, "metre")


def test_geometry_summary_and_alerts_keep_empty_and_invalid_features() -> None:
    bow_tie = Polygon([(0, 0), (2, 2), (0, 2), (2, 0), (0, 0)])
    data = gpd.GeoDataFrame(
        {
            "valor": [1, 2, 3, 4],
            "valor_original": ["1", "2", "3", "4"],
        },
        geometry=[Point(0, 0), Point(), bow_tie, Point()],
        crs=31983,
    )

    summary = summarize_geometries(data)
    alerts = generate_data_alerts(data, "valor")

    assert summary.total == 4
    assert summary.valid == 1
    assert summary.invalid == 1
    assert summary.empty == 2
    assert summary.types == "POINT, POLYGON"
    assert alerts[["id_linha", "tipo_alerta"]].to_records(index=False).tolist() == [
        (2, "geometria_vazia"),
        (4, "geometria_vazia"),
        (3, "geometria_invalida"),
    ]
    assert data.geometry.iloc[2].is_valid is False


def test_convex_hull_and_buffer_match_sf_geometry_settings() -> None:
    coordinates = [
        (300000, 7500000),
        (302000, 7500200),
        (304000, 7500600),
        (301000, 7501000),
        (303000, 7501800),
        (305000, 7502300),
        (307000, 7502700),
        (308000, 7501500),
        (306000, 7500800),
        (300000, 7500000),
    ]
    data = gpd.GeoDataFrame(geometry=[Point(xy) for xy in coordinates], crs=31983)

    hull = generate_convex_hull(data)
    buffered = buffer_interpolation(hull, 1500)

    assert hull.area.iloc[0] == pytest.approx(10_000_000, rel=0, abs=1e-9)
    np.testing.assert_allclose(hull.total_bounds, [300000, 7500000, 308000, 7502700], rtol=0, atol=0)
    assert buffered.area.iloc[0] > hull.area.iloc[0]
    assert np.all(buffered.total_bounds[:2] < hull.total_bounds[:2])
    assert np.all(buffered.total_bounds[2:] > hull.total_bounds[2:])


def test_hull_and_buffer_reject_unsafe_inputs() -> None:
    too_small = gpd.GeoDataFrame(geometry=[Point(0, 0), Point(1, 1)], crs=31983)
    geographic = gpd.GeoDataFrame(geometry=[Point(0, 0).buffer(1)], crs=4326)

    with pytest.raises(ValueError, match="3 pontos validos"):
        generate_convex_hull(too_small)
    with pytest.raises(ValueError, match="coordenadas geograficas"):
        buffer_interpolation(geographic, 1500)
    with pytest.raises(ValueError, match="numero positivo"):
        buffer_interpolation(too_small, 0)
