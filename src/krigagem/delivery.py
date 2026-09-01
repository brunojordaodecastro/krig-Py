from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from hashlib import md5
from html import escape
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import platform
import sys
import tempfile
from typing import Iterable, Mapping
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd


@dataclass(frozen=True, slots=True)
class FinalPackage:
    zip_path: Path
    manifest_path: Path
    readme_path: Path
    environment_path: Path
    manifest: pd.DataFrame


def _temporary_path(destination: Path, suffix: str) -> Path:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f"{destination.stem}_",
        suffix=suffix,
        dir=destination.parent,
    )
    os.close(descriptor)
    return Path(temporary_name)


def write_text_atomic(text: str, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_path(destination, destination.suffix or ".txt")
    try:
        temporary.write_text(str(text), encoding="utf-8")
        os.replace(temporary, destination)
        return destination
    finally:
        temporary.unlink(missing_ok=True)


def write_csv_atomic(
    frame: pd.DataFrame,
    path: str | Path,
    *,
    encoding: str = "utf-8",
    **to_csv_options: object,
) -> Path:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("O conteudo CSV deve ser um DataFrame.")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_path(destination, ".csv")
    try:
        frame.to_csv(temporary, index=False, encoding=encoding, **to_csv_options)
        os.replace(temporary, destination)
        return destination
    finally:
        temporary.unlink(missing_ok=True)


def python_environment_text() -> str:
    packages = (
        "affine", "geopandas", "numpy", "pandas", "pyogrio", "pyproj",
        "rasterio", "scipy", "shapely",
    )
    lines = [
        f"Python: {sys.version.split()[0]}",
        f"Implementacao: {platform.python_implementation()}",
        f"Sistema: {platform.platform()}",
        "Dependencias:",
    ]
    for package in packages:
        try:
            package_version = version(package)
        except PackageNotFoundError:
            package_version = "nao instalada"
        lines.append(f"- {package}=={package_version}")
    return "\n".join(lines) + "\n"


def build_technical_report(
    project: str,
    status: pd.DataFrame,
    decisions: pd.DataFrame,
    sections: Mapping[str, pd.DataFrame],
    output_path: str | Path,
    *,
    generated_at: str,
) -> Path:
    cards: list[str] = []
    for title, frame in sections.items():
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            continue
        table = frame.to_html(index=False, border=0, classes="data-table", escape=True)
        cards.append(
            f'<section><h2>{escape(title)}</h2><div class="table-scroll">{table}</div></section>'
        )
    status_html = status.to_html(index=False, border=0, classes="data-table", escape=True)
    decisions_html = decisions.to_html(index=False, border=0, classes="data-table", escape=True)
    document = f"""<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Relatorio tecnico - {escape(project)}</title>
<style>
:root {{ --navy:#083b66; --blue:#0d72b8; --line:#cbdce7; --paper:#fff; --bg:#edf5f8; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:linear-gradient(135deg,#f8fcfd,#e7f1f5); color:#183247;
  font:15px/1.5 Georgia,"Times New Roman",serif; }}
main {{ width:min(1180px,calc(100% - 32px)); margin:32px auto 64px; }}
header,section {{ background:var(--paper); border:1px solid var(--line); border-top:4px solid var(--blue);
  border-radius:8px; margin:0 0 18px; padding:20px; box-shadow:0 8px 24px rgba(8,59,102,.07); }}
h1,h2 {{ color:var(--navy); margin:0 0 12px; }} h1 {{ font-size:2rem; }} h2 {{ font-size:1.35rem; }}
.meta {{ color:#557086; }} .table-scroll {{ max-height:420px; overflow:auto; border:1px solid var(--line); }}
.data-table {{ width:100%; border-collapse:collapse; font:13px/1.35 Consolas,"Courier New",monospace; }}
.data-table th {{ position:sticky; top:0; background:#dcecf4; color:#0a385d; text-align:left; z-index:1; }}
.data-table th,.data-table td {{ border-bottom:1px solid #dce7ed; padding:8px 10px; white-space:nowrap; }}
.data-table tr:nth-child(even) td {{ background:#f7fafc; }}
</style>
</head>
<body><main>
<header><h1>Relatorio tecnico de krigagem</h1><p><strong>Projeto:</strong> {escape(project)}</p>
<p class="meta">Gerado em {escape(generated_at)} pelo motor Python auditavel.</p></header>
<section><h2>Andamento das etapas</h2><div class="table-scroll">{status_html}</div></section>
<section><h2>Decisoes automaticas</h2><div class="table-scroll">{decisions_html}</div></section>
{''.join(cards)}
</main></body></html>
"""
    return write_text_atomic(document, output_path)


def _file_md5(path: Path) -> str:
    digest = md5()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _unique_existing(paths: Iterable[str | Path]) -> tuple[Path, ...]:
    result: list[Path] = []
    seen: set[Path] = set()
    for value in paths:
        path = Path(value).resolve()
        if path in seen:
            continue
        if not path.is_file():
            raise ValueError(f"Arquivo do pacote nao encontrado: {path.name}")
        seen.add(path)
        result.append(path)
    return tuple(result)


def create_final_package(
    project_id: str,
    output_directory: str | Path,
    delivery_files: Iterable[str | Path],
    technical_files: Iterable[str | Path],
    *,
    readme_text: str,
    environment_text: str | None = None,
) -> FinalPackage:
    root = Path(output_directory)
    root.mkdir(parents=True, exist_ok=True)
    deliveries = _unique_existing(delivery_files)
    technical = _unique_existing(technical_files)
    if not deliveries:
        raise ValueError("O pacote final exige ao menos um arquivo de entrega.")
    if not technical:
        raise ValueError("O pacote final exige ao menos um arquivo tecnico.")

    entries: list[tuple[str, Path]] = []
    for group, paths in (("entrega", deliveries), ("arquivos_tecnicos", technical)):
        names: set[str] = set()
        for path in paths:
            if path.name.casefold() in names:
                raise ValueError(f"Ha nomes de arquivo duplicados no grupo {group}: {path.name}")
            names.add(path.name.casefold())
            entries.append((f"{group}/{path.name}", path))

    rows = []
    for archive_name, path in entries:
        stat = path.stat()
        rows.append(
            {
                "grupo": archive_name.split("/", 1)[0],
                "arquivo": archive_name,
                "tamanho_bytes": stat.st_size,
                "modificado_em": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
                "md5": _file_md5(path),
            }
        )
    manifest = pd.DataFrame(rows)
    manifest_path = write_csv_atomic(manifest, root / "MANIFESTO.csv")
    readme_path = write_text_atomic(readme_text, root / "LEIA_ME.txt")
    environment_path = write_text_atomic(
        environment_text or python_environment_text(),
        root / "AMBIENTE_PYTHON.txt",
    )
    zip_path = root / f"pacote_krigagem_{project_id}.zip"
    temporary = _temporary_path(zip_path, ".zip")
    required = {"MANIFESTO.csv", "LEIA_ME.txt", "AMBIENTE_PYTHON.txt"}
    required.update(name for name, _ in entries)
    try:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            archive.write(manifest_path, "MANIFESTO.csv")
            archive.write(readme_path, "LEIA_ME.txt")
            archive.write(environment_path, "AMBIENTE_PYTHON.txt")
            for archive_name, path in entries:
                archive.write(path, archive_name)
        with ZipFile(temporary) as archive:
            names = set(archive.namelist())
            invalid = archive.testzip()
        if names != required or invalid is not None:
            raise RuntimeError("A validacao do ZIP temporario falhou.")
        os.replace(temporary, zip_path)
    finally:
        temporary.unlink(missing_ok=True)
    return FinalPackage(zip_path, manifest_path, readme_path, environment_path, manifest)
