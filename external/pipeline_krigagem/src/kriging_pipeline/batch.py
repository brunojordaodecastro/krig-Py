from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from .settings import merge_dicts


def load_batch_inventory(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        rows = [{key: (value or "").strip() for key, value in row.items()} for row in reader]
    if not rows:
        raise ValueError(f"Inventario vazio: {path}")
    if "input_file" not in rows[0]:
        raise ValueError("O inventario deve conter a coluna obrigatoria 'input_file'.")
    return rows


def resolve_batch_input_path(input_file: str, input_base_dir: Path) -> Path:
    candidate = Path(input_file)
    if candidate.is_absolute():
        return candidate
    return input_base_dir / candidate


def build_row_config(base_config: dict[str, Any], row: dict[str, str]) -> dict[str, Any]:
    override: dict[str, Any] = {}
    municipality_code = row.get("municipality_code")
    if municipality_code:
        override = {
            "preprocessing": {
                "municipality_code": municipality_code,
            }
        }
    return merge_dicts(base_config, override)

