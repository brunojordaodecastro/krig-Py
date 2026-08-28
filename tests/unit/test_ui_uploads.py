from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Point

from krigagem.io import LayerInfo
from krigagem.ui import numeric_columns, preferred_layer, stage_upload


def _upload(path: Path, name: str | None = None) -> dict[str, object]:
    return {"name": name or path.name, "datapath": str(path), "size": path.stat().st_size}


def test_stage_upload_preserves_geopackage_name(tmp_path: Path) -> None:
    source = tmp_path / "entrada.gpkg"
    source.write_bytes(b"gpkg")

    staged = stage_upload([_upload(source)], tmp_path / "session")

    assert staged.primary_path.name == "entrada.gpkg"
    assert staged.primary_path.read_bytes() == b"gpkg"
    assert staged.source_names == ("entrada.gpkg",)


def test_stage_upload_reconstructs_complete_shapefile(tmp_path: Path) -> None:
    uploads = []
    for suffix in (".shp", ".dbf", ".shx", ".prj"):
        path = tmp_path / f"amostras{suffix}"
        path.write_bytes(suffix.encode())
        uploads.append(_upload(path))

    staged = stage_upload(uploads, tmp_path / "session")

    assert staged.primary_path.name == "amostras.shp"
    assert {path.suffix for path in staged.files} == {".shp", ".dbf", ".shx", ".prj"}


def test_stage_upload_rejects_incomplete_or_mixed_sources(tmp_path: Path) -> None:
    shape = tmp_path / "amostras.shp"
    package = tmp_path / "dados.gpkg"
    shape.write_bytes(b"shape")
    package.write_bytes(b"package")

    with pytest.raises(ValueError, match="incompleto"):
        stage_upload([_upload(shape)], tmp_path / "session")
    with pytest.raises(ValueError, match="exatamente um"):
        stage_upload([_upload(shape), _upload(package)], tmp_path / "session")


def test_numeric_columns_and_layer_preferences_are_deterministic() -> None:
    data = gpd.GeoDataFrame(
        {
            "id": [1, 2],
            "renda": np.asarray([2.5, 3.5]),
            "ativo": [True, False],
            "nome": ["a", "b"],
        },
        geometry=[Point(0, 0), Point(1, 1)],
        crs=31983,
    )
    layers = (
        LayerInfo("limite_cidade", "Polygon", 1),
        LayerInfo("pontos_auxiliares", "Point", 2),
        LayerInfo("amostras_renda", "Point", 2),
    )

    assert numeric_columns(data) == ("id", "renda")
    assert preferred_layer(layers, "point") == "amostras_renda"
    assert preferred_layer(layers, "polygon") == "limite_cidade"
