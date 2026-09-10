import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Point, Polygon

from krigagem.geostat import (
    assess_variogram_variable,
    calculate_class_width,
    calculate_experimental_variogram,
    define_cutoff,
    generate_variogram_alerts,
    maximum_distance,
    minimum_positive_distance,
    prepare_variogram_points,
    suggest_variogram_classes,
    to_fitting_variogram,
)


def _duplicated_line() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {"valor": [0, 10, 1, 4, 9, 16, 25]},
        geometry=gpd.points_from_xy([0, 0, 2, 4, 6, 8, 10], [0] * 7),
        crs=31983,
    )


def test_prepare_variogram_points_preserves_duplicates_and_excludes_only_invalid_rows() -> None:
    data = gpd.GeoDataFrame(
        {"valor": [1, 2, 3, 4, 5, 6, np.nan, 8]},
        geometry=[Point(0, 0), Point(0, 0), Point(1, 0), Point(2, 0), Point(3, 0), Point(4, 0), Point(5, 0), Point()],
        crs=31983,
    )

    result = prepare_variogram_points(data, "valor")

    assert result.total_count == 8
    assert result.valid_count == 6
    assert result.excluded_count == 2
    assert result.duplicate_group_count == 1
    assert result.zero_distance_pairs == 1
    assert result.duplicate_groups_with_different_values == 1
    assert result.alerts == (
        "2 registro(s) foram excluidos somente do calculo por geometria, coordenada ou valor invalido.",
        "Existem 1 par(es) de pontos com distancia zero; as duplicidades nao foram alteradas.",
        "1 coordenada(s) duplicada(s) possuem valores diferentes.",
    )
    assert len(data) == 8


def test_distance_and_class_helpers_match_current_rules() -> None:
    coordinates = np.asarray([[0, 0], [3, 4], [0, 0], [6, 8]], dtype=float)

    assert maximum_distance(coordinates) == 10
    assert minimum_positive_distance(coordinates, block_size=2) == 5
    suggestion = suggest_variogram_classes(900, 25)
    assert suggestion.raw_class_count == 6
    assert suggestion.suggested_class_count == 6
    assert suggest_variogram_classes(9000, 10).suggested_class_count == 150
    assert suggest_variogram_classes(90000, 10).suggested_class_count == 1000
    assert define_cutoff(900, "terco") == 300
    assert define_cutoff(900, "1/3") == 300
    assert define_cutoff(900, "metade") == 450
    assert define_cutoff(900, "1/4") == 225
    assert define_cutoff(900, "1/10") == 90
    assert define_cutoff(900, "manual", 400) == 400
    assert calculate_class_width(900, 15) == 60


def test_experimental_bins_exclude_zero_and_include_upper_bound() -> None:
    prepared = prepare_variogram_points(_duplicated_line(), "valor")

    result = calculate_experimental_variogram(
        prepared,
        lag_size=2,
        max_distance=10,
        original_variable="valor",
        used_column="valor",
        executed_at="2026-08-13 12:00:00",
    )

    assert result["classe"].tolist() == [2, 3, 4, 5]
    assert result["numero_pares"].tolist() == [6, 5, 4, 5]
    np.testing.assert_allclose(result["distancia_media_m"], [2, 4, 6, 8.8], rtol=0, atol=1e-14)
    np.testing.assert_allclose(
        result["semivariancia"],
        [20.5, 51.6, 93.5, 171.8],
        rtol=0,
        atol=5e-13,
    )
    fitting = to_fitting_variogram(result)
    assert fitting.pair_counts.tolist() == [6, 5, 4, 5]


def test_variogram_alerts_and_identifier_assessment_are_auditable() -> None:
    prepared = prepare_variogram_points(_duplicated_line(), "valor")
    variogram = calculate_experimental_variogram(
        prepared,
        2,
        10,
        "id_amostra",
        "valor",
        executed_at="2026-08-13 12:00:00",
    )

    assessment = assess_variogram_variable("id_amostra", np.arange(1, 8))
    alerts = generate_variogram_alerts(variogram, prepared, 5)

    assert assessment.suspicious is True
    assert assessment.suspicious_name is True
    assert assessment.suspicious_sequence is True
    assert any("variavel medida" in alert for alert in alerts)
    assert any("menos de 5 pares" in alert for alert in alerts)


def test_variogram_rejects_nonpoint_constant_and_invalid_parameters() -> None:
    polygon = gpd.GeoDataFrame(
        {"valor": [1, 2, 3, 4, 5]},
        geometry=[Polygon([(i, 0), (i + 0.5, 0), (i, 0.5), (i, 0)]) for i in range(5)],
        crs=31983,
    )
    constant = gpd.GeoDataFrame(
        {"valor": [1] * 5},
        geometry=gpd.points_from_xy(range(5), [0] * 5),
        crs=31983,
    )

    with pytest.raises(ValueError, match="tipo ponto"):
        prepare_variogram_points(polygon, "valor")
    with pytest.raises(ValueError, match="dois valores distintos"):
        prepare_variogram_points(constant, "valor")
    with pytest.raises(ValueError, match="entre 5 e 1000"):
        calculate_class_width(100, 4)
    with pytest.raises(ValueError, match="maior que a distancia maxima"):
        define_cutoff(100, "manual", 101)


def test_manual_bins_use_floor_class_count_drop_empty_bins_and_zero_distance_pairs() -> None:
    prepared = prepare_variogram_points(_duplicated_line(), "valor")

    result = calculate_experimental_variogram(
        prepared,
        lag_size=3,
        max_distance=10,
        original_variable="valor",
        used_column="valor",
        executed_at="2026-08-13 12:00:00",
    )

    assert result["numero_classes"].unique().tolist() == [3]
    assert result["classe"].tolist() == [1, 2, 3]
    assert result["numero_pares"].sum() == 20
    assert result["distancia_media_m"].max() <= 10
