import numpy as np
import pytest

from krigagem.domain import VariogramModel
from krigagem.geostat import (
    ExperimentalVariogram,
    Neighborhood,
    VariogramParameters,
    covariance,
    ordinary_kriging,
    semivariance,
    suggest_initial_variogram_parameters,
)


def test_nugget_is_discontinuous_only_after_zero_distance() -> None:
    parameters = VariogramParameters(VariogramModel.EXPONENTIAL, 0.2, 1.5, 100)

    assert semivariance(0, parameters) == 0
    assert covariance(0, parameters) == parameters.total_sill
    assert semivariance(np.nextafter(0.0, 1.0), parameters) == pytest.approx(0.2)


def test_invalid_variogram_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="alcance"):
        VariogramParameters(VariogramModel.SPHERICAL, 0.1, 1.0, 0)
    with pytest.raises(ValueError, match="distancias"):
        ExperimentalVariogram([0, 1, 2], [0.1, 0.2, 0.3], [2, 3, 4])


def test_initial_variogram_parameters_match_r_robust_rule() -> None:
    data = ExperimentalVariogram(
        [50, 10, 40, 20, 30],
        [0.9, 0.1, 0.8, 0.2, 0.5],
        [5, 2, 4, 3, 6],
    )

    result = suggest_initial_variogram_parameters(data, 300)

    assert result.extreme_class_count == 2
    assert result.nugget == pytest.approx(0.15)
    assert result.partial_sill == pytest.approx(0.70)
    assert result.range_m == 100
    assert "mediana das 2 primeiras classes" in result.method


def test_initial_variogram_parameters_use_positive_fallback() -> None:
    data = ExperimentalVariogram([10, 20, 30], [1, 1, 1], [2, 3, 4])

    result = suggest_initial_variogram_parameters(data, 90)

    assert result.partial_sill == pytest.approx(0.5)
    assert "fallback" in result.method


def test_insufficient_local_neighborhood_is_reported_without_prediction() -> None:
    parameters = VariogramParameters(VariogramModel.EXPONENTIAL, 0.1, 1.0, 10)
    result = ordinary_kriging(
        [[0, 0], [10, 0], [0, 10]],
        [1, 2, 3],
        [[100, 100]],
        parameters,
        Neighborhood(nmin=2, nmax=3, max_distance=5),
    )

    assert result.statuses == ("insufficient_neighbors",)
    assert result.available_neighbor_counts.tolist() == [0]
    assert result.used_neighbor_counts.tolist() == [0]
    assert np.isnan(result.predictions[0])
    assert np.isnan(result.variances[0])


def test_duplicate_coordinates_return_controlled_singular_status() -> None:
    parameters = VariogramParameters(VariogramModel.EXPONENTIAL, 0.1, 1.0, 10)
    result = ordinary_kriging(
        [[0, 0], [0, 0], [10, 0]],
        [1, 2, 3],
        [[5, 0]],
        parameters,
    )

    assert result.statuses == ("singular_system",)
    assert np.isnan(result.predictions[0])
