from pathlib import Path

import pytest

from krigagem.io import (
    SpatialDataError,
    list_spatial_layers,
    read_spatial_data,
    validate_spatial_extension,
)


PYTHON_ROOT = Path(__file__).resolve().parents[2]
REPOSITORY_ROOT = PYTHON_ROOT.parent / "app Krig" / "krigagem-R"
TEST_GPKG = REPOSITORY_ROOT / "input" / "amostras_teste_krigagem.gpkg"


def test_list_and_read_geopackage_layers() -> None:
    layers = list_spatial_layers(TEST_GPKG)

    assert [(item.name, item.geometry_type, item.feature_count) for item in layers] == [
        ("amostras_teste_preparacao", "Point", 10),
        ("amostras_crs_geografico", "Point", 4),
    ]
    data = read_spatial_data(TEST_GPKG, "amostras_teste_preparacao")
    assert len(data) == 10
    assert data.crs.to_epsg() == 31983
    assert data.geometry.name == "geom"
    assert data.columns.tolist() == [
        "id_amostra",
        "nome_ponto",
        "valor_analise",
        "classe_teste",
        "observacao",
        "geom",
    ]


def test_multilayer_source_requires_an_explicit_layer() -> None:
    with pytest.raises(SpatialDataError, match="mais de uma camada"):
        read_spatial_data(TEST_GPKG)
    with pytest.raises(SpatialDataError, match="Camada nao encontrada"):
        read_spatial_data(TEST_GPKG, "inexistente")


def test_extension_and_missing_source_are_reported_before_gdal_read() -> None:
    validate_spatial_extension("dados.GPKG")
    validate_spatial_extension("dados.SHP")
    validate_spatial_extension("dados.GeoJSON")

    with pytest.raises(SpatialDataError, match="Formato espacial nao suportado"):
        validate_spatial_extension("dados.csv")
    with pytest.raises(SpatialDataError, match="Arquivo nao encontrado"):
        list_spatial_layers(REPOSITORY_ROOT / "input" / "ausente.gpkg")
