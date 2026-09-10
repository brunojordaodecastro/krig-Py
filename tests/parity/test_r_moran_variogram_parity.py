from pathlib import Path

import geopandas as gpd
import numpy as np

from krigagem.diagnostics import calculate_moran
from krigagem.geostat import (
    calculate_experimental_variogram,
    define_cutoff,
    generate_variogram_alerts,
    maximum_distance,
    minimum_positive_distance,
    prepare_variogram_points,
    suggest_variogram_classes,
    summarize_experimental_variogram,
)
from krigagem.io import read_spatial_data
from krigagem.preprocessing import clean_numeric_column


# Generated independently with R 4.5.3, spdep 1.4-2 and gstat 2.1-6.
PYTHON_ROOT = Path(__file__).resolve().parents[2]
REPOSITORY_ROOT = PYTHON_ROOT.parent / "app Krig" / "krigagem-R"
TEST_GPKG = REPOSITORY_ROOT / "input" / "amostras_teste_krigagem.gpkg"


def _reference_grid() -> gpd.GeoDataFrame:
    x_coordinates, y_coordinates = np.meshgrid(
        np.arange(300000, 304001, 1000),
        np.arange(7500000, 7504001, 1000),
    )
    sequence = np.arange(1, 26)
    return gpd.GeoDataFrame(
        {"valor": 10 + sequence + np.sin(sequence)},
        geometry=gpd.points_from_xy(x_coordinates.ravel(), y_coordinates.ravel()),
        crs=31983,
    )


def test_moran_grid_matches_spdep_reference() -> None:
    result = calculate_moran(_reference_grid(), "valor", 4)

    np.testing.assert_allclose(
        [result.observed, result.expected, result.variance, result.p_value, result.z_score],
        [
            0.741178131869561,
            -0.0416666666666667,
            0.0154574308834811,
            1.52109594348905e-10,
            6.29661317424147,
        ],
        rtol=2e-14,
        atol=1e-15,
    )
    assert result.neighbors[:3] == (
        (1, 2, 5, 6),
        (0, 2, 5, 6),
        (1, 3, 6, 7),
    )
    assert result.interpretation == "Indicio de autocorrelacao espacial positiva significativa."
    assert result.reference_status == "favoravel"


def test_moran_test_geopackage_matches_spdep_complete_graph_reference() -> None:
    data = read_spatial_data(TEST_GPKG, "amostras_teste_preparacao")
    data = clean_numeric_column(data, "valor_analise")
    data["valor_modelo"] = data["valor_analise"]

    result = calculate_moran(data, "valor_modelo", 8)

    assert result.sample_count == 8
    assert result.k == 7
    assert result.observed == result.expected == -1 / 7
    assert abs(result.variance - 6.93889390390723e-18) < 1e-16
    assert result.p_value == 0.5
    assert result.z_score == 0
    assert result.k_alert == "k ajustado automaticamente de 8 para 7 porque ha poucos pontos validos."


def test_experimental_variogram_grid_matches_gstat_reference() -> None:
    prepared = prepare_variogram_points(_reference_grid(), "valor")
    distance_maximum = maximum_distance(prepared)
    distance_minimum = minimum_positive_distance(prepared)
    suggestion = suggest_variogram_classes(distance_maximum, distance_minimum)
    cutoff = define_cutoff(distance_maximum, "terco")
    result = calculate_experimental_variogram(
        prepared,
        cutoff / 15,
        cutoff,
        "valor",
        "valor",
        executed_at="2026-08-13 12:00:00",
    )
    alerts = generate_variogram_alerts(result, prepared, 15)
    summary = summarize_experimental_variogram(
        result,
        prepared,
        distance_maximum,
        "terco",
        alerts,
        suggestion,
    ).iloc[0]

    np.testing.assert_allclose(distance_maximum, 5656.85424949238, rtol=1e-15, atol=0)
    assert distance_minimum == 1000
    assert (suggestion.raw_class_count, suggestion.suggested_class_count) == (0, 5)
    assert result["classe"].tolist() == [8, 12]
    assert result["numero_pares"].tolist() == [40, 32]
    np.testing.assert_allclose(
        result["distancia_media_m"],
        [1000, 1414.21356237309],
        rtol=5e-15,
        atol=1e-11,
    )
    np.testing.assert_allclose(
        result["semivariancia"],
        [6.64119659627879, 12.999581050129],
        rtol=5e-15,
        atol=1e-13,
    )
    assert alerts == (
        "13 classe(s) nao possuem pares; avalie reduzir o numero de classes.",
        "A quantidade total de pares e baixa em relacao ao numero de classes; avalie uma configuracao mais simples.",
    )
    assert summary["classes_com_pares"] == 2
    assert summary["total_pares"] == 72
    assert summary["numero_classes_sugerido"] == 5
