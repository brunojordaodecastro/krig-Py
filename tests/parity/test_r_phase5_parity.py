import geopandas as gpd
import numpy as np

from krigagem.diagnostics import (
    calculate_residual_normality,
    diagnose_validation_residuals,
    diagnose_variable,
    prepare_kriging_variable,
)
from krigagem.domain import VariogramModel
from krigagem.geostat import VariogramParameters, cross_validate_models


# Generated independently with R 4.5.3, gstat 2.1-6, spdep 1.4-2 and stats 4.5.3.
CENTERS = np.asarray([[0, 0], [10000, 0], [0, 10000], [10000, 10000], [5000, 5000]])
OFFSETS = np.asarray([[-120, -80], [100, -60], [-90, 110], [130, 90]])
COORDINATES = np.vstack([OFFSETS + center for center in CENTERS]).astype(float)


def _samples(values: np.ndarray) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {"valor": values},
        geometry=gpd.points_from_xy(COORDINATES[:, 0], COORDINATES[:, 1]),
        crs=31982,
    )


def _models(nugget: float, partial_sill: float, ranges: tuple[float, float, float]):
    return {
        model: VariogramParameters(model, nugget, partial_sill, range_m)
        for model, range_m in zip(VariogramModel, ranges, strict=True)
    }


def _memberships(folds: np.ndarray) -> set[tuple[int, ...]]:
    return {tuple(np.flatnonzero(folds == fold)) for fold in np.unique(folds)}


def test_variable_diagnostic_and_log_preparation_match_r() -> None:
    samples = gpd.GeoDataFrame({"valor": [1.0, 2.0, 4.0, 8.0, 16.0, np.nan]})

    diagnostic = diagnose_variable(samples, "valor")
    preparation = prepare_kriging_variable(samples, "valor", "log")
    summary = diagnostic.summary.iloc[0]

    assert summary[["n_total", "n_validos", "n_na"]].tolist() == [6, 5, 1]
    np.testing.assert_allclose(
        summary[[
            "valor_min", "valor_max", "media", "mediana", "desvio_padrao",
            "coef_variacao", "q1", "q3", "iqr", "limite_outlier_inferior",
            "limite_outlier_superior", "assimetria_simples",
        ]].to_numpy(dtype=float),
        [
            1, 16, 6.2, 4, 6.09918027279076, 0.983738753675929,
            2, 8, 6, -7, 17, 0.636151060710434,
        ],
        rtol=2e-15,
        atol=1e-15,
    )
    assert diagnostic.samples["possivel_outlier"].tolist() == [False] * 6
    assert preparation.available_versions["transformacao"].tolist() == ["original", "log", "log1p"]
    np.testing.assert_allclose(
        preparation.samples["valor_modelo"],
        [0, 0.693147180559945, 1.38629436111989, 2.07944154167984, 2.77258872223978, np.nan],
        rtol=2e-15,
        atol=1e-15,
        equal_nan=True,
    )


def test_spatial_cross_validation_matches_gstat_reference() -> None:
    sequence = np.arange(1, len(COORDINATES) + 1)
    values = (
        12 + COORDINATES[:, 0] / 6000 - COORDINATES[:, 1] / 9000 + np.sin(sequence / 2)
    )
    result = cross_validate_models(
        _samples(values),
        "valor",
        _models(0.08, 0.9, (2400, 3600, 1800)),
        number_of_folds=5,
        seed=101,
        nmin=3,
        nmax=12,
        executed_at="2026-08-13 12:00:00",
    )

    assert _memberships(result.folds) == {
        (0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11),
        (12, 13, 14, 15), (16, 17, 18, 19),
    }
    np.testing.assert_array_equal(
        result.folds,
        [5, 5, 5, 5, 1, 1, 1, 1, 4, 4, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2],
    )
    np.testing.assert_allclose(
        result.comparison[[
            "vies", "mae", "rmse", "correlacao", "r2",
            "erro_padronizado_medio", "erro_padronizado_rmse",
        ]].to_numpy(dtype=float),
        [
            [-0.00530912978631202, 1.1658795313134, 1.43995679535389, -0.416101872413606,
             0.173140768226109, -0.00469932306175687, 1.29646017827348],
            [-0.00394337320970601, 1.17333240291423, 1.44604318784445, -0.420896638212409,
             0.177153980058508, -0.00343250309629506, 1.28641657873519],
            [-0.00363291112373414, 1.17500020045821, 1.44718200750945, -0.421577440058114,
             0.177727537965953, -0.00312821484515864, 1.27876424180327],
        ],
        rtol=2e-13,
        atol=2e-14,
    )
    exponential = result.details.loc[result.details["codigo_modelo"] == "Exp"]
    np.testing.assert_allclose(
        exponential["predito"],
        [
            12.0865437006376, 12.0919078515315, 12.0867265881977, 12.0924317346747,
            12.8199370052898, 12.820456039399, 12.8189592181002, 12.8197736364104,
            12.8106900781083, 12.8089379685146, 12.8115509283534, 12.8096667323758,
            12.0421243325651, 12.0445828756232, 12.0408988608364, 12.0436546383852,
            12.2904637494405, 12.5060855986563, 12.4604972657201, 12.4560008169722,
        ],
        rtol=2e-14,
        atol=2e-13,
    )
    np.testing.assert_allclose(
        exponential["variancia"],
        [
            1.24046163527558, 1.23729476865687, 1.23756666021339, 1.23477026997411,
            1.23731969611077, 1.23996760121782, 1.23507893634487, 1.23839706503746,
            1.23803258217524, 1.23526034261585, 1.24013198982221, 1.23694535615363,
            1.23460265619025, 1.23794950807195, 1.23768136088956, 1.24031268020748,
            1.11353360049752, 1.11131930409735, 1.11095139795268, 1.11371082010786,
        ],
        rtol=2e-14,
        atol=2e-14,
    )
    assert result.recommended["codigo_modelo"].tolist() == ["Exp"]


def test_scale_return_and_residual_diagnostic_match_r() -> None:
    sequence = np.arange(1, len(COORDINATES) + 1)
    values = (
        7 + COORDINATES[:, 0] / 60000 - COORDINATES[:, 1] / 90000
        + 0.1 * np.sin(sequence / 2)
    )
    validation = cross_validate_models(
        _samples(values),
        "valor",
        _models(0.01, 0.08, (2600, 3900, 1900)),
        number_of_folds=5,
        seed=101,
        nmin=3,
        nmax=12,
        executed_at="2026-08-13 12:00:00",
    )
    diagnostic = diagnose_validation_residuals(validation, "Exp", "log", moran_k=8)

    np.testing.assert_allclose(
        diagnostic.bias_correction.iloc[0]["fator_smearing"],
        1.01042314861121,
        rtol=5e-15,
    )
    np.testing.assert_allclose(
        diagnostic.metrics[["vies", "mae", "rmse", "desvio_padrao_residuo"]],
        [
            [-0.000534480756121347, 0.11654978837958, 0.143985955630443, 0.1477254557016],
            [3.11735967586424, 125.978273787807, 157.254886316642, 161.308404646475],
        ],
        rtol=2e-13,
        atol=2e-13,
    )
    np.testing.assert_allclose(
        diagnostic.normality[["assimetria", "shapiro_w", "shapiro_p"]],
        [[-0.98371213784983, 0.811800828237683, 0.00130262618902918]],
        rtol=2e-13,
        atol=2e-15,
    )
    assert diagnostic.moran is not None
    np.testing.assert_allclose(
        [diagnostic.moran.observed, diagnostic.moran.expected, diagnostic.moran.variance,
         diagnostic.moran.p_value, diagnostic.moran.z_score],
        [0.316702314083756, -0.0526315789473684, 0.00381248251896561,
         1.10498113690621e-09, 5.98157060352135],
        rtol=2e-13,
        atol=2e-15,
    )
    anisotropy = diagnostic.anisotropy.status.iloc[0]
    assert bool(anisotropy["avaliada"]) is True
    assert bool(anisotropy["anisotropia_sugerida"]) is False
    assert anisotropy["conclusao"] == "Avaliacao direcional inconclusiva por falta de alcances estaveis."
    assert diagnostic.anisotropy.directional_variograms is not None
    np.testing.assert_allclose(
        diagnostic.anisotropy.directional_variograms[["distancia_m", "semivariancia"]],
        [
            [172.662213012248, 0.0025419291852605],
            [302.324329156619, 0.00534360830661455],
            [220.907220343745, 0.000718536826617415],
            [254.950975679639, 0.000635205565560511],
        ],
        rtol=2e-13,
        atol=2e-15,
    )
    assert diagnostic.anisotropy.directional_variograms["numero_pares"].tolist() == [10, 5, 10, 5]
    assert diagnostic.anisotropy.directional_ranges is not None
    assert diagnostic.anisotropy.directional_ranges["classes_validas"].tolist() == [1, 1, 1, 1]
    np.testing.assert_allclose(
        diagnostic.residuals[[
            "observado_original", "predito_original", "residuo_original",
        ]].head().to_numpy(),
        [
            [1149.21162495708, 1117.81678033108, 31.3948446260035],
            [1195.69206642361, 1118.49203140853, 77.2000350150729],
            [1208.36958123984, 1117.79084941533, 90.578731824515],
            [1202.42593714249, 1118.51669152078, 83.9092456217154],
            [1373.8918665856, 1202.63951752454, 171.252349061057],
        ],
        rtol=2e-13,
        atol=2e-11,
    )


def test_large_residual_normality_uses_same_seeded_sample_as_r() -> None:
    result = calculate_residual_normality(np.arange(1, 6002) / 1000, seed=101).iloc[0]

    assert abs(result["assimetria"]) < 1e-15
    np.testing.assert_allclose(
        result[["shapiro_w", "shapiro_p"]].to_numpy(dtype=float),
        [0.954968520602544, 9.85741126960225e-37],
        rtol=2e-13,
        atol=1e-38,
    )
