import numpy as np
import pytest

from krigagem.domain import VariogramModel
from krigagem.geostat import (
    ExperimentalVariogram,
    Neighborhood,
    VariogramParameters,
    fit_variogram_method7,
    ordinary_kriging,
    semivariance,
)


# Generated independently with R 4.5.3 and gstat 2.1-6.
DISTANCES = np.asarray([0, 10, 25, 50, 75, 100, 150, 200], dtype=float)
CURVE_REFERENCE = {
    VariogramModel.EXPONENTIAL: np.asarray(
        [0, 0.34274387294606073, 0.53179882539289269, 0.79020401043104993,
         0.99145017088847798, 1.1481808382428365, 1.3653047597773553, 1.496997075145081]
    ),
    VariogramModel.SPHERICAL: np.asarray(
        [0, 0.42425000000000002, 0.75078124999999996, 1.23125,
         1.57109375, 1.7, 1.7, 1.7]
    ),
    VariogramModel.GAUSSIAN: np.asarray(
        [0, 0.21492524937624785, 0.2908804057797863, 0.53179882539289269,
         0.8453257629036155, 1.1481808382428365, 1.5419011631572035, 1.6725265416668986]
    ),
}

EMPIRICAL = ExperimentalVariogram(
    distances_m=[15, 30, 50, 75, 105, 140, 180, 225],
    pair_counts=[12, 25, 43, 58, 64, 55, 37, 20],
    semivariances=[
        0.39459481472108621,
        0.54453477239694326,
        0.76094191875847084,
        0.90458979499418257,
        1.1097951841416449,
        1.2846620839805178,
        1.2856114156530667,
        1.4412559706887755,
    ],
)
FIT_REFERENCE = {
    VariogramModel.EXPONENTIAL: (0.20097941809064926, 1.3950793128585428, 101.92743617834429, 2.784466076197737e-05),
    VariogramModel.SPHERICAL: (0.25403879410358182, 1.0495191631279495, 161.52953047224503, 4.2012130893253454e-05),
    VariogramModel.GAUSSIAN: (0.3570929507506887, 0.82806587009494248, 63.112391319703214, 0.00015596813703108768),
}
BOUNDARY_REFERENCE = {
    VariogramModel.EXPONENTIAL: (
        [0.15309824617177864, 0.26214259123687123, 0.4639498036015236, 0.58484658987864546,
         0.71514597057884022, 0.83930542733663904, 0.91471576569189605, 0.92873062006005513],
        (0.0, 1.0513918201892061, 64.014433351252023, 3.8561822101906542e-05),
    ),
    VariogramModel.SPHERICAL: (
        [0.13879180444592235, 0.2871966612377943, 0.51687022963883367, 0.69663610160910194,
         0.92438081528989968, 1.010770525075197, 1.0535411900217615, 0.98983962459038466],
        (0.0, 1.0257958310625002, 103.11664238480847, 2.2166381700695036e-05),
    ),
    VariogramModel.GAUSSIAN: (
        [0.0073952579195072279, 0.058045234496078263, 0.23659870249298251, 0.42785126611961788,
         0.67986768685706345, 0.84907347977087722, 0.96107233071898479, 1.0149210076557618],
        (0.0, 1.0374372661908124, 72.486133196453096, 7.0768007256308426e-05),
    ),
}

SAMPLES = np.asarray([[0, 0], [100, 0], [0, 100], [100, 100], [50, 150], [150, 50], [180, 160]], dtype=float)
VALUES = np.asarray([1, 2, 3, 4, 5, 2.5, 4.2], dtype=float)
TARGETS = np.asarray([[50, 50], [75, 25], [200, 200]], dtype=float)
KRIGING_REFERENCE = {
    VariogramModel.EXPONENTIAL: {
        "global": [[2.5841211939092132, 1.0037576580610479], [2.3114463046632467, 0.89357304139730465], [3.7568718040621758, 1.2471395887048271]],
        "local": [[2.5, 1.0128722821056926], [2.2085323109249906, 0.9087543652786837], [4.1074332089197831, 1.276486366447265]],
    },
    VariogramModel.SPHERICAL: {
        "global": [[2.7991992759267794, 1.732268770561161], [2.5247303320256713, 1.4268158743152124], [3.4328033315419679, 1.6360268073071509]],
        "local": [[2.4999999999999996, 1.7766504294495533], [2.2098643497144117, 1.4664477694163784], [4.0184891082489029, 1.7243446702713698]],
    },
    VariogramModel.GAUSSIAN: {
        "global": [[2.2830544344252548, 0.5836051738486121], [2.0183864754279646, 0.47484930196269692], [3.8192874877944032, 0.84010439767017442]],
        "local": [[2.5, 0.63206833295441112], [2.2219973708604597, 0.49693152390176654], [4.2196318380719777, 0.89432375790435126]],
    },
}


@pytest.mark.parametrize("model", list(VariogramModel))
def test_model_curves_match_gstat(model: VariogramModel) -> None:
    parameters = VariogramParameters(model, nugget=0.2, partial_sill=1.5, range_m=100)

    np.testing.assert_allclose(
        semivariance(DISTANCES, parameters),
        CURVE_REFERENCE[model],
        rtol=1e-14,
        atol=1e-14,
    )


@pytest.mark.parametrize("model", list(VariogramModel))
def test_method7_fitting_matches_gstat_trajectory(model: VariogramModel) -> None:
    initial = VariogramParameters(model, nugget=0.1, partial_sill=1.0, range_m=70)

    result = fit_variogram_method7(EMPIRICAL, initial)
    expected = FIT_REFERENCE[model]

    assert result.converged is True
    assert result.singular is False
    assert result.fixed_at_zero == ()
    np.testing.assert_allclose(
        [result.parameters.nugget, result.parameters.partial_sill, result.parameters.range_m],
        expected[:3],
        rtol=2e-5,
        atol=1e-8,
    )
    np.testing.assert_allclose(result.weighted_sse, expected[3], rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("model", list(VariogramModel))
def test_negative_nugget_is_refitted_at_zero_like_gstat(model: VariogramModel) -> None:
    semivariances, expected = BOUNDARY_REFERENCE[model]
    data = ExperimentalVariogram(
        distances_m=[10, 20, 35, 50, 75, 100, 140, 180],
        pair_counts=[10, 20, 30, 40, 50, 45, 30, 20],
        semivariances=semivariances,
    )

    result = fit_variogram_method7(
        data,
        VariogramParameters(model, nugget=0.2, partial_sill=1.0, range_m=60),
    )

    assert result.converged is True
    assert result.singular is False
    assert result.fixed_at_zero == ("nugget",)
    np.testing.assert_allclose(
        [result.parameters.nugget, result.parameters.partial_sill, result.parameters.range_m],
        expected[:3],
        rtol=2e-5,
        atol=1e-8,
    )
    np.testing.assert_allclose(result.weighted_sse, expected[3], rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("model", list(VariogramModel))
def test_global_and_local_ordinary_kriging_match_gstat(model: VariogramModel) -> None:
    parameters = VariogramParameters(model, nugget=0.2, partial_sill=1.5, range_m=100)
    global_result = ordinary_kriging(SAMPLES, VALUES, TARGETS, parameters)
    local_result = ordinary_kriging(
        SAMPLES,
        VALUES,
        TARGETS,
        parameters,
        Neighborhood(nmin=3, nmax=4, max_distance=160),
    )

    global_values = np.column_stack((global_result.predictions, global_result.variances))
    local_values = np.column_stack((local_result.predictions, local_result.variances))
    np.testing.assert_allclose(global_values, KRIGING_REFERENCE[model]["global"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(local_values, KRIGING_REFERENCE[model]["local"], rtol=1e-12, atol=1e-12)
    assert global_result.statuses == ("estimated",) * 3
    assert local_result.statuses == ("estimated",) * 3
    for weights in (*global_result.weights, *local_result.weights):
        np.testing.assert_allclose(np.sum(weights), 1.0, rtol=0, atol=1e-12)
    assert [indices.tolist() for indices in local_result.neighbor_indices] == [
        [0, 1, 2, 3],
        [1, 0, 3, 5],
        [6, 3, 4, 5],
    ]
