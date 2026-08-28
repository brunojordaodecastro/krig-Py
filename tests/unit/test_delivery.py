from hashlib import md5
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from krigagem.delivery import build_technical_report, create_final_package


def test_report_limits_long_tables_with_vertical_scroll(tmp_path: Path) -> None:
    status = pd.DataFrame({"etapa": ["Preparacao"], "status": ["concluido"]})
    decisions = pd.DataFrame({"decisao": ["modelo"], "valor": ["Exp"]})

    path = build_technical_report(
        "Projeto teste",
        status,
        decisions,
        {"Semivariograma experimental": pd.DataFrame({"classe": range(100)})},
        tmp_path / "relatorio.html",
        generated_at="2026-08-14 12:00:00",
    )

    content = path.read_text(encoding="utf-8")
    assert "max-height:420px" in content
    assert 'class="table-scroll"' in content
    assert "Semivariograma experimental" in content


def test_package_contains_only_current_explicit_files_and_valid_manifest(tmp_path: Path) -> None:
    delivery = tmp_path / "entrega"
    technical = tmp_path / "arquivos_tecnicos"
    delivery.mkdir()
    technical.mkdir()
    raster = delivery / "krigagem_teste.tif"
    table = technical / "status.csv"
    stale = technical / "resultado_antigo.csv"
    raster.write_bytes(b"raster-atual")
    table.write_text("status\nconcluido\n", encoding="utf-8")
    stale.write_text("antigo", encoding="utf-8")

    package = create_final_package(
        "teste",
        tmp_path,
        [raster],
        [table],
        readme_text="Pacote de teste.\n",
        environment_text="Python de teste.\n",
    )

    with ZipFile(package.zip_path) as archive:
        names = set(archive.namelist())
    assert names == {
        "MANIFESTO.csv",
        "LEIA_ME.txt",
        "AMBIENTE_PYTHON.txt",
        "entrega/krigagem_teste.tif",
        "arquivos_tecnicos/status.csv",
    }
    assert package.manifest["md5"].tolist() == [
        md5(raster.read_bytes()).hexdigest(),
        md5(table.read_bytes()).hexdigest(),
    ]
    assert "resultado_antigo.csv" not in names
