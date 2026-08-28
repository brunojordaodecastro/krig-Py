import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

from krigagem.domain import VariogramModel
from krigagem.geostat import (
    ModelCandidate,
    VariogramParameters,
    calculate_cross_validation_metrics,
    create_spatial_folds,
    cross_validate_models,
)


def _samples() -> gpd.GeoDataFrame:
    centers = np.asarray([[0, 0], [10000, 0], [0, 10000], [10000, 10000], [5000, 5000]])
    offsets = np.asarray([[-120, -80], [100, -60], [-90, 110], [130, 90]])
    coordinates = np.vstack([offsets + center for center in centers])
    sequence = np.arange(1, len(coordinates) + 1)
    values = 12 + coordinates[:, 0] / 6000 - coordinates[:, 1] / 9000 + np.sin(sequence / 2)
    return gpd.GeoDataFrame(
        {"valor": values},
        geometry=gpd.points_from_xy(coordinates[:, 0], coordinates[:, 1]),
        crs=31982,
    )


def _models():
    return {
        VariogramModel.EXPONENTIAL: VariogramParameters("Exp", 0.08, 0.9, 2400),
        VariogramModel.SPHERICAL: VariogramParameters("Sph", 0.08, 0.9, 3600),
        VariogramModel.GAUSSIAN: VariogramParameters("Gau", 0.08, 0.9, 1800),
    }


def _memberships(folds: np.ndarray) -> set[tuple[int, ...]]:
    return {tuple(np.flatnonzero(folds == fold)) for fold in np.unique(folds)}


def test_spatial_folds_are_deterministic_and_match_r_partition() -> None:
    samples = _samples()

    first = create_spatial_folds(samples, 5, 101)
    second = create_spatial_folds(samples, 5, 101)

    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(
        first,
        [5, 5, 5, 5, 1, 1, 1, 1, 4, 4, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2],
    )
    assert _memberships(first) == {
        (0, 1, 2, 3),
        (4, 5, 6, 7),
        (8, 9, 10, 11),
        (12, 13, 14, 15),
        (16, 17, 18, 19),
    }


def test_cross_validation_returns_one_ranked_result_per_model() -> None:
    result = cross_validate_models(
        _samples(),
        "valor",
        _models(),
        number_of_folds=5,
        seed=101,
        nmin=3,
        nmax=12,
        executed_at="2026-08-13 12:00:00",
    )

    assert result.comparison["codigo_modelo"].tolist() == ["Exp", "Sph", "Gau"]
    assert result.comparison["ranking"].tolist() == [1, 2, 3]
    assert result.comparison["recomendado"].tolist() == [True, False, False]
    assert len(result.details) == 60
    assert result.fold_summary["amostras"].tolist() == [4, 4, 4, 4, 4]
    assert result.parameters.iloc[0]["metodo"] == "k-fold espacial por k-means das coordenadas"


def test_nonselectable_fit_remains_visible_without_predictions() -> None:
    models = _models()
    models[VariogramModel.GAUSSIAN] = ModelCandidate(None, False, "ajuste singular")

    result = cross_validate_models(
        _samples(), "valor", models, number_of_folds=5, seed=101, nmin=3, nmax=12
    )
    gaussian = result.comparison.loc[result.comparison["codigo_modelo"] == "Gau"].iloc[0]

    assert pd.isna(gaussian["rmse"])
    assert gaussian["status"] == "nao avaliado: ajuste singular"
    assert len(result.details) == 40
    assert result.comparison["recomendado"].sum() == 1


def test_metrics_report_missing_estimates_without_fabricating_values() -> None:
    details = pd.DataFrame({
        "observado": [1.0, 2.0],
        "predito": [np.nan, np.nan],
        "variancia": [np.nan, np.nan],
    })

    metrics = calculate_cross_validation_metrics(details).iloc[0]

    assert metrics["n_estimadas"] == 0
    assert metrics["cobertura_pct"] == 0
    assert np.isnan(metrics["rmse"])


def test_cross_validation_rejects_unsafe_fold_configuration() -> None:
    with pytest.raises(ValueError, match="entre 3 e 10"):
        cross_validate_models(_samples(), "valor", _models(), number_of_folds=2)

    with pytest.raises(ValueError, match="localizacoes distintas"):
        create_spatial_folds(
            gpd.GeoDataFrame(
                geometry=gpd.points_from_xy([0, 0, 1], [0, 0, 1]), crs=31982
            ),
            3,
            1,
        )


def test_fold_initialization_uses_distinct_locations_when_coordinates_repeat() -> None:
    samples = gpd.GeoDataFrame(
        geometry=gpd.points_from_xy(
            [0, 0, 1000, 1000, 0, 0, 1000, 1000],
            [0, 0, 0, 0, 1000, 1000, 1000, 1000],
        ),
        crs=31982,
    )

    folds = create_spatial_folds(samples, 3, 101)

    assert len(np.unique(folds)) == 3
    assert len(folds) == len(samples)
