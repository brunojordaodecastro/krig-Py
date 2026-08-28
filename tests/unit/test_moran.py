import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Point, Polygon

from krigagem.diagnostics import (
    calculate_moran,
    classify_moran_status,
    interpret_moran,
    knn_neighbors,
    select_moran_k,
)


IRREGULAR_COORDINATES = np.asarray(
    [[0, 0], [13, 4], [4, 17], [21, 19], [33, 2], [40, 25], [17, 31], [52, 12]],
    dtype=float,
)
IRREGULAR_VALUES = [4, 9, 2, 8, 1, 7, 3, 6]


def test_knn_neighbors_matches_spdep_tie_order() -> None:
    neighbors = knn_neighbors(IRREGULAR_COORDINATES, 2)

    assert neighbors == (
        (1, 2),
        (0, 2),
        (1, 3),
        (1, 6),
        (1, 3),
        (3, 7),
        (2, 3),
        (4, 5),
    )


def test_moran_reports_adjusted_complete_neighborhood() -> None:
    samples = gpd.GeoDataFrame(
        {"valor": [1.0, 2.0, 4.0, 8.0, np.nan]},
        geometry=[Point(0, 0), Point(1, 0), Point(0, 1), Point(1, 1), Point(5, 5)],
        crs=31983,
    )

    result = calculate_moran(samples, "valor", k=8)

    assert result.sample_count == 4
    assert result.k == 3
    assert result.source_positions == (0, 1, 2, 3)
    assert result.neighbors == ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2))
    assert result.observed == pytest.approx(-1 / 3, abs=1e-15)
    assert result.expected == pytest.approx(-1 / 3, abs=1e-15)
    assert result.variance == 0
    assert result.z_score == 0
    assert result.p_value == 0.5
    assert result.k_alert == "k ajustado automaticamente de 8 para 3 porque ha poucos pontos validos."


@pytest.mark.parametrize(
    ("observed", "p_value", "expected"),
    [
        (0.4, 0.01, "Indicio de autocorrelacao espacial positiva significativa."),
        (0.4, 0.2, "Autocorrelacao positiva observada, mas sem significancia estatistica suficiente."),
        (-0.01, 0.01, "Pouco indicio de autocorrelacao espacial global."),
        (-0.4, 0.01, "Indicio de dispersao espacial significativa."),
        (-0.4, 0.2, "Resultado negativo observado, mas sem significancia estatistica suficiente."),
    ],
)
def test_moran_interpretation_matches_r_rules(observed: float, p_value: float, expected: str) -> None:
    assert interpret_moran(observed, p_value) == expected


def test_moran_status_classification_matches_r_rules() -> None:
    assert classify_moran_status(0.3, 0.049) == "favoravel"
    assert classify_moran_status(0.3, 0.05) == "atencao: Moran alto, mas sem significancia"
    assert classify_moran_status(0.299, 0.001) == "verificar com cautela"
    assert classify_moran_status(np.nan, 0.01) == "indisponivel"


def test_automatic_moran_k_selects_smallest_connected_candidate() -> None:
    samples = gpd.GeoDataFrame(
        {"valor": np.arange(8, dtype=float)},
        geometry=[Point(x, y) for x, y in IRREGULAR_COORDINATES],
        crs=31983,
    )

    result = select_moran_k(samples, "valor", [6, 1, 2, 2, 99])

    assert result.selected_k == 2
    assert result.reason == "Menor k candidato que produziu vizinhanca conectada."
    assert result.evaluations["k"].tolist() == [1, 2, 6]
    assert result.evaluations["componentes"].tolist() == [3, 1, 1]
    assert result.moran.k == 2


def test_moran_rejects_invalid_spatial_inputs() -> None:
    points = gpd.GeoDataFrame({"valor": [1, 2, 3]}, geometry=[Point(0, 0), Point(1, 0), Point(0, 1)])
    polygon = gpd.GeoDataFrame(
        {"valor": [1, 2, 3]},
        geometry=[
            Polygon([(0, 0), (1, 0), (0, 1), (0, 0)]),
            Polygon([(2, 0), (3, 0), (2, 1), (2, 0)]),
            Polygon([(4, 0), (5, 0), (4, 1), (4, 0)]),
        ],
        crs=31983,
    )

    with pytest.raises(ValueError, match="CRS definido"):
        calculate_moran(points, "valor", 2)
    with pytest.raises(ValueError, match="composta por pontos"):
        calculate_moran(polygon, "valor", 2)
    with pytest.raises(ValueError, match="inteiro positivo"):
        calculate_moran(points.set_crs(31983), "valor", 0)
