from __future__ import annotations

import asyncio
import math
from numbers import Integral, Real
from pathlib import Path
import re
import shutil
from typing import Any, Iterable
from uuid import uuid4

import httpx

from krigagem.ui.uploads import StagedUpload


IBGE_MESH_URL = (
    "https://servicodados.ibge.gov.br/api/v3/malhas/municipios/"
    "{code}?formato=application/vnd.geo+json&qualidade=maxima"
)
IBGE_MASK_LAYER = "mascara_ibge"


class IbgeServiceError(RuntimeError):
    """Raised when official IBGE data cannot be prepared safely."""


async def _get_json(client: httpx.AsyncClient, url: str) -> Any:
    try:
        response = await client.get(url)
        response.raise_for_status()
        return response.json()
    except (httpx.HTTPError, ValueError) as error:
        raise IbgeServiceError(
            "Nao foi possivel obter os dados do IBGE. Tente novamente em alguns instantes."
        ) from error


def preferred_ibge_column(columns: Iterable[str]) -> str | None:
    available = tuple(str(column) for column in columns)
    normalized = {
        re.sub(r"[^a-z0-9]", "", column.casefold()): column for column in available
    }
    priorities = (
        "cdmun",
        "cdmunicipio",
        "codmun",
        "codmunicipio",
        "codigomunicipio",
        "codigoibge",
        "codibge",
        "ibge",
        "geocodigo",
    )
    for name in priorities:
        if name in normalized:
            return normalized[name]
    for name, original in normalized.items():
        if "ibge" in name and ("cod" in name or name.startswith("ibge")):
            return original
    return None


def _code_text(value: Any) -> str:
    if isinstance(value, Integral):
        return str(int(value))
    if isinstance(value, Real) and math.isfinite(float(value)) and float(value).is_integer():
        return str(int(value))
    return str(value).strip()


def extract_ibge_codes(data: Any, column: str) -> tuple[str, ...]:
    if data is None or not hasattr(data, "columns") or column not in data.columns:
        raise ValueError("Selecione uma coluna de codigo IBGE existente na entrada.")
    values = data[column].dropna().unique()
    codes = tuple(
        dict.fromkeys(
            text
            for text in (_code_text(value) for value in values)
            if len(text) == 7 and text.isdigit()
        )
    )
    if not codes:
        raise ValueError(
            "A coluna selecionada nao possui codigos IBGE validos com 7 digitos."
        )
    return codes


def _normalized_codes(codes: Iterable[str]) -> tuple[str, ...]:
    normalized = tuple(dict.fromkeys(str(code).strip() for code in codes))
    if not normalized:
        raise ValueError("Nenhum codigo municipal do IBGE foi informado.")
    if any(len(code) != 7 or not code.isdigit() for code in normalized):
        raise ValueError("Foi informado um codigo municipal do IBGE invalido.")
    return normalized


def _write_mask(
    payloads: tuple[tuple[str, Any], ...], destination: Path
) -> StagedUpload:
    import geopandas as gpd
    import pandas as pd

    frames: list[gpd.GeoDataFrame] = []
    for code, payload in payloads:
        if not isinstance(payload, dict) or payload.get("type") != "FeatureCollection":
            raise IbgeServiceError(f"A malha do municipio {code} e invalida.")
        features = payload.get("features")
        if not isinstance(features, list) or not features:
            raise IbgeServiceError(f"O IBGE nao retornou geometria para o municipio {code}.")
        frame = gpd.GeoDataFrame.from_features(features, crs="EPSG:4326")
        frame["codigo_ibge"] = code
        frames.append(frame[["codigo_ibge", "geometry"]])

    combined = gpd.GeoDataFrame(
        pd.concat(frames, ignore_index=True), geometry="geometry", crs="EPSG:4326"
    )
    combined = combined.loc[
        combined.geometry.notna() & ~combined.geometry.is_empty
    ].copy()
    combined.geometry = combined.geometry.make_valid()
    combined = combined.loc[
        combined.geometry.geom_type.isin({"Polygon", "MultiPolygon"})
    ]
    if combined.empty:
        raise IbgeServiceError("As malhas municipais do IBGE nao possuem poligonos validos.")

    dissolved = combined.dissolve().reset_index(drop=True)
    dissolved["codigos_ibge"] = ",".join(code for code, _ in payloads)
    mask_path = destination / "mascara_municipal_ibge.gpkg"
    dissolved.to_file(mask_path, layer=IBGE_MASK_LAYER, driver="GPKG", index=False)
    return StagedUpload(
        directory=destination,
        primary_path=mask_path,
        files=(mask_path,),
        source_names=(mask_path.name,),
    )


async def build_ibge_municipal_mask(
    codes: Iterable[str],
    destination_root: str | Path,
    *,
    client: httpx.AsyncClient | None = None,
) -> StagedUpload:
    selected = _normalized_codes(codes)
    destination = Path(destination_root) / uuid4().hex
    destination.mkdir(parents=True, exist_ok=False)
    owns_client = client is None
    active_client = client or httpx.AsyncClient(
        timeout=30.0,
        follow_redirects=True,
        headers={"Accept": "application/vnd.geo+json"},
        limits=httpx.Limits(max_connections=4),
    )
    semaphore = asyncio.Semaphore(4)

    async def download(code: str) -> tuple[str, Any]:
        async with semaphore:
            return code, await _get_json(active_client, IBGE_MESH_URL.format(code=code))

    try:
        payloads = tuple(await asyncio.gather(*(download(code) for code in selected)))
        return await asyncio.to_thread(_write_mask, payloads, destination)
    except Exception:
        shutil.rmtree(destination, ignore_errors=True)
        raise
    finally:
        if owns_client:
            await active_client.aclose()
