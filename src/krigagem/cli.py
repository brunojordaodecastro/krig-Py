from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from krigagem.config import load_config
from krigagem.domain import ConfigError


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="krigagem", description="Ferramentas do motor Python de krigagem.")
    subcommands = parser.add_subparsers(dest="command", required=True)
    check = subcommands.add_parser("check-config", help="Valida a configuracao operacional.")
    check.add_argument("--config", type=Path, help="YAML alternativo; por padrao usa o recurso empacotado.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command != "check-config":
        return 2

    try:
        config = load_config(args.config)
    except ConfigError as error:
        print(f"ERRO: {error}", file=sys.stderr)
        return 2

    summary = {
        "status": "ok",
        "fase": 8,
        "crs_metrico_obrigatorio": config.require_metric_crs,
        "modelos_variograma": [model.value for model in config.variogram_models],
        "resolucao_m": config.kriging.resolution_m,
        "tamanho_bloco": config.kriging.block_size,
        "adaptar_hardware": config.kriging.adaptive_hardware,
        "max_workers": config.kriging.max_workers,
        "nodata": config.kriging.nodata,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0
