from pathlib import Path

import numpy as np

from krigagem.io import read_spatial_data
from krigagem.preprocessing import (
    buffer_interpolation,
    clean_numeric_column,
    generate_convex_hull,
    generate_data_alerts,
    summarize_geometries,
    validate_metric_crs,
)


# Generated independently with R 4.5.3, sf 1.1-1, GDAL 3.12.1 and GEOS 3.14.1.
PYTHON_ROOT = Path(__file__).resolve().parents[2]
REPOSITORY_ROOT = PYTHON_ROOT.parent / "app Krig" / "krigagem-R"
TEST_GPKG = REPOSITORY_ROOT / "input" / "amostras_teste_krigagem.gpkg"


def test_test_geopackage_preparation_matches_r_reference() -> None:
    data = read_spatial_data(TEST_GPKG, "amostras_teste_preparacao")
    cleaned = clean_numeric_column(data, "valor_analise")

    np.testing.assert_allclose(
        cleaned["valor_analise"],
        [1500.25, 1500.25, 1500.25, 1500, 1500.25, 1500.25, np.nan, np.nan, 0, -25.5],
        rtol=0,
        atol=0,
        equal_nan=True,
    )
    crs = validate_metric_crs(cleaned)
    summary = summarize_geometries(cleaned)
    alerts = generate_data_alerts(cleaned, "valor_analise")
    assert (crs.status, crs.valid, crs.unit) == ("crs_plano", True, "metre")
    assert (summary.total, summary.valid, summary.invalid, summary.empty, summary.types) == (
        10,
        10,
        0,
        0,
        "POINT",
    )
    assert alerts.to_dict("records") == [
        {"id_linha": 7, "tipo_alerta": "valor_na", "descricao": "Valor numerico ausente ou impossivel de converter.", "valor_original": "NA"},
        {"id_linha": 8, "tipo_alerta": "valor_na", "descricao": "Valor numerico ausente ou impossivel de converter.", "valor_original": ""},
        {"id_linha": 10, "tipo_alerta": "valor_negativo", "descricao": "Valor numerico negativo.", "valor_original": "-25,50"},
        {"id_linha": 9, "tipo_alerta": "valor_zero", "descricao": "Valor numerico igual a zero.", "valor_original": "0"},
        {"id_linha": 1, "tipo_alerta": "coordenada_duplicada", "descricao": "Coordenada duplicada.", "valor_original": "1.500,25"},
        {"id_linha": 10, "tipo_alerta": "coordenada_duplicada", "descricao": "Coordenada duplicada.", "valor_original": "-25,50"},
    ]

    hull = generate_convex_hull(cleaned)
    buffered = buffer_interpolation(hull, 1500)
    assert hull.area.iloc[0] == 9_300_000
    assert abs(buffered.area.iloc[0] - 42_437_044.28863328) < 1e-6
    np.testing.assert_allclose(
        buffered.total_bounds,
        [298500.00194903824, 7498500.01754131354, 309499.86670418555, 7504199.96249244828],
        rtol=0,
        atol=1e-9,
    )


def test_geographic_layer_is_blocked_like_r_reference() -> None:
    data = read_spatial_data(TEST_GPKG, "amostras_crs_geografico")

    result = validate_metric_crs(data)

    assert result.status == "crs_geografico"
    assert result.valid is False
    assert result.crs.to_epsg() == 4326
