import asyncio
from pathlib import Path

import geopandas as gpd
import httpx
import pandas as pd
import pytest
from shapely.geometry import box, mapping

from krigagem.ui.ibge import (
    IBGE_MASK_LAYER,
    IbgeServiceError,
    build_ibge_municipal_mask,
    extract_ibge_codes,
    preferred_ibge_column,
)


def _client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_preferred_ibge_column_recognizes_common_names() -> None:
    assert preferred_ibge_column(["valor", "CD_MUN", "bairro"]) == "CD_MUN"
    assert preferred_ibge_column(["codigo_ibge_municipio", "valor"]) == (
        "codigo_ibge_municipio"
    )
    assert preferred_ibge_column(["valor", "bairro"]) is None


def test_extract_ibge_codes_removes_nulls_duplicates_and_table_noise() -> None:
    data = pd.DataFrame(
        {
            "cd_mun": [5208707, 5208707.0, " 5201405 ", None, "invalido", 52087]
        }
    )

    assert extract_ibge_codes(data, "cd_mun") == ("5208707", "5201405")


def test_extract_ibge_codes_rejects_missing_or_invalid_column() -> None:
    data = pd.DataFrame({"cd_mun": [None, "invalido"]})

    with pytest.raises(ValueError, match="nao possui codigos IBGE validos"):
        extract_ibge_codes(data, "cd_mun")
    with pytest.raises(ValueError, match="coluna de codigo IBGE"):
        extract_ibge_codes(data, "outra")


def test_build_ibge_mask_dissolves_municipalities_into_one_feature(tmp_path: Path) -> None:
    geometries = {
        "5208707": box(-49.4, -16.9, -49.2, -16.7),
        "5201405": box(-49.2, -16.9, -49.0, -16.7),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        code = request.url.path.rsplit("/", 1)[-1]
        return httpx.Response(
            200,
            json={
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {},
                        "geometry": mapping(geometries[code]),
                    }
                ],
            },
        )

    async def exercise():
        async with _client(handler) as client:
            return await build_ibge_municipal_mask(
                geometries, tmp_path / "masks", client=client
            )

    staged = asyncio.run(exercise())
    result = gpd.read_file(staged.primary_path, layer=IBGE_MASK_LAYER)

    assert len(result) == 1
    assert result.crs.to_epsg() == 4326
    assert result.geometry.iloc[0].area == pytest.approx(0.08)
    assert result["codigos_ibge"].iloc[0] == "5208707,5201405"


def test_build_ibge_mask_removes_partial_files_after_api_error(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"erro": "indisponivel"})

    async def exercise() -> None:
        async with _client(handler) as client:
            await build_ibge_municipal_mask(
                ["5208707"], tmp_path / "masks", client=client
            )

    with pytest.raises(IbgeServiceError, match="Nao foi possivel"):
        asyncio.run(exercise())

    assert not list((tmp_path / "masks").glob("*"))


def test_build_ibge_mask_rejects_invalid_municipality_code(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="codigo municipal"):
        asyncio.run(build_ibge_municipal_mask(["52087"], tmp_path))
