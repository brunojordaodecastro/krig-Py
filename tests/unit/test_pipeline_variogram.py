import numpy as np
import pytest

from kriging_pipeline.variogram import (
    _bin_experimental_variogram,
    _fit_record,
    _grid_search_fit,
    _gstools_fit,
    _empirical_nugget_guess,
)


def test_cressie_estimator_matches_documented_robust_formula() -> None:
    distances = np.asarray([1.0, 1.5, 2.0])
    semivariances = np.asarray([0.5, 2.0, 8.0])

    _, gamma, counts = _bin_experimental_variogram(
        distances,
        semivariances,
        n_lags=1,
        maxlag=3.0,
        estimator="cressie",
    )

    expected = 0.5 * np.mean(np.asarray([1.0, 2.0, 4.0]) ** 0.5) ** 4
    expected /= 0.457 + 0.494 / 3 + 0.045 / 3**2
    assert counts.tolist() == [3]
    assert gamma[0] == pytest.approx(expected)


def test_unknown_experimental_estimator_is_rejected() -> None:
    with pytest.raises(ValueError, match="Estimador de semivariograma"):
        _bin_experimental_variogram(
            np.asarray([1.0]),
            np.asarray([0.5]),
            n_lags=1,
            maxlag=2.0,
            estimator="desconhecido",
        )


def test_experimental_variogram_accepts_manual_lag_step() -> None:
    centers, _, counts = _bin_experimental_variogram(
        np.asarray([0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 7.0, 9.0, 10.0, 11.0]),
        np.asarray([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 3.5, 4.5, 5.0, 5.5]),
        n_lags=10,
        maxlag=10.0,
        lag_step_m=3.0,
    )

    assert centers.tolist() == [1.5, 3.5, 8.0]
    assert counts.tolist() == [2, 2, 4]


def test_fit_record_forces_nugget_sill_ratio_into_configured_bounds() -> None:
    capped = _fit_record(
        bin_centers=np.asarray([1.0, 2.0, 3.0]),
        gamma_values=np.asarray([0.2, 0.5, 0.7]),
        pairs_per_bin=np.asarray([10, 10, 10]),
        model="spherical",
        nugget=0.3,
        sill=1.0,
        range_value=3.0,
        target_nugget_sill_ratio=0.15,
        target_nugget_sill_penalty_weight=1.0,
        nugget_sill_ratio_min=0.10,
        nugget_sill_ratio_max=0.15,
        nugget_sill_bounds_penalty_weight=25.0,
        fit_backend="test",
    )
    floored = _fit_record(
        bin_centers=np.asarray([1.0, 2.0, 3.0]),
        gamma_values=np.asarray([0.2, 0.5, 0.7]),
        pairs_per_bin=np.asarray([10, 10, 10]),
        model="spherical",
        nugget=0.01,
        sill=1.0,
        range_value=3.0,
        target_nugget_sill_ratio=0.15,
        target_nugget_sill_penalty_weight=1.0,
        nugget_sill_ratio_min=0.10,
        nugget_sill_ratio_max=0.15,
        nugget_sill_bounds_penalty_weight=25.0,
        fit_backend="test",
    )

    assert capped["nugget"] == pytest.approx(0.15)
    assert capped["sill"] == pytest.approx(1.0)
    assert capped["nugget_sill_ratio"] == pytest.approx(0.15)
    assert capped["nugget_sill_ratio_within_bounds"] is True
    assert capped["nugget_sill_ratio_floored"] is False
    assert capped["nugget_sill_ratio_capped"] is True
    assert capped["nugget_sill_ratio_forced"] is True
    assert floored["nugget"] == pytest.approx(0.10)
    assert floored["nugget_sill_ratio"] == pytest.approx(0.10)
    assert floored["nugget_sill_ratio_within_bounds"] is True
    assert floored["nugget_sill_ratio_floored"] is True
    assert floored["nugget_sill_ratio_capped"] is False
    assert floored["nugget_sill_ratio_forced"] is True


def test_fit_record_preserves_ratio_when_no_hard_bounds_are_configured() -> None:
    result = _fit_record(
        bin_centers=np.asarray([1.0, 2.0, 3.0]),
        gamma_values=np.asarray([0.2, 0.5, 0.7]),
        pairs_per_bin=np.asarray([10, 10, 10]),
        model="spherical",
        nugget=0.3,
        sill=1.0,
        range_value=3.0,
        target_nugget_sill_ratio=0.15,
        target_nugget_sill_penalty_weight=1.0,
        nugget_sill_ratio_min=None,
        nugget_sill_ratio_max=None,
        nugget_sill_bounds_penalty_weight=0.0,
        fit_backend="test",
    )

    assert result["nugget"] == pytest.approx(0.3)
    assert result["nugget_sill_ratio"] == pytest.approx(0.3)
    assert result["nugget_sill_ratio_forced"] is False


def test_empirical_nugget_is_estimated_from_near_origin_classes() -> None:
    result = _empirical_nugget_guess(
        np.asarray([100.0, 200.0, 300.0, 400.0]),
        np.asarray([25.0, 30.0, 40.0, 500.0]),
        np.asarray([100, 80, 60, 10]),
    )

    assert result > 0
    assert result < 50


def test_grid_search_uses_semivariance_scale_and_positive_nugget() -> None:
    best, ranking = _grid_search_fit(
        bin_centers=np.asarray([100.0, 200.0, 300.0]),
        gamma_values=np.asarray([100.0, 1000.0, 100.0]),
        pairs_per_bin=np.asarray([50, 50, 50]),
        candidate_models=["exponential"],
        target_nugget_sill_ratio=0.15,
        target_nugget_sill_penalty_weight=1.0,
        use_nugget=True,
    )

    assert ranking
    assert best["nugget"] > 0
    assert best["nugget_sill_ratio"] > 0
    assert best["sill"] <= 1500.0


def test_gstools_fit_improves_noisy_variogram_without_unbounded_range() -> None:
    bin_centers = np.asarray(
        [
            1983.4730234028307,
            5950.4190702084925,
            9917.365117014153,
            13884.311163819815,
            17851.257210625474,
            21818.203257431138,
            25785.149304236802,
            29752.09535104246,
            33719.04139784812,
            37685.98744465379,
            41652.933491459444,
            45619.87953826511,
            49586.825585070765,
            53553.77163187643,
            57520.71767868209,
        ],
        dtype=float,
    )
    gamma = np.asarray(
        [
            0.3296122485934947,
            0.371452005834864,
            0.3356659074341888,
            0.38958238593847155,
            0.2791304269920907,
            0.25341887620199854,
            0.7101224749130438,
            0.5749293483874552,
            0.534919853866439,
            0.38028903723267604,
            0.49494393165091505,
            0.22609523755504352,
            0.3071408104653275,
            0.3157906457621686,
            0.48640288976332985,
        ],
        dtype=float,
    )
    pairs = np.asarray(
        [77398, 92592, 78565, 46668, 34300, 6307, 855, 462, 294, 191, 519, 116, 212, 389, 207],
        dtype=float,
    )
    candidates = ["exponential", "spherical", "gaussian"]
    options = {
        "target_nugget_sill_ratio": 0.15,
        "target_nugget_sill_penalty_weight": 0.01,
        "nugget_sill_ratio_min": 0.1,
        "nugget_sill_ratio_max": 0.2,
        "nugget_sill_bounds_penalty_weight": 0.1,
    }

    gstools_best, _ = _gstools_fit(bin_centers, gamma, pairs, candidates, **options)
    grid_best, _ = _grid_search_fit(bin_centers, gamma, pairs, candidates, **options)

    assert gstools_best["fit_backend"] == "gstools"
    assert gstools_best["normalized_sse"] < grid_best["normalized_sse"]
    assert gstools_best["range"] <= float(np.max(bin_centers) * 2.0)
