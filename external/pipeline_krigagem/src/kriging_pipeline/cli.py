from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from pprint import pformat

from .batch import build_row_config, load_batch_inventory, resolve_batch_input_path
from .pipeline import run_pipeline
from .settings import load_settings


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def cmd_inspect_config(args: argparse.Namespace) -> int:
    defaults_path = _project_root() / "config" / "defaults.yaml"
    settings = load_settings(defaults_path, args.config)
    print(pformat(settings, sort_dicts=False))
    return 0


def cmd_validate_input(args: argparse.Namespace) -> int:
    from .io import read_points
    from .validation import validate_points_schema

    defaults_path = _project_root() / "config" / "defaults.yaml"
    settings = load_settings(defaults_path, args.config)
    dataframe = read_points(args.input, layer=args.layer)
    result = validate_points_schema(
        dataframe,
        value_field=args.value_field,
        min_samples=int(settings["diagnostics"]["min_samples"]),
    )
    print(pformat(result, sort_dicts=False))
    return 1 if result["errors"] else 0


def cmd_run(args: argparse.Namespace) -> int:
    defaults_path = _project_root() / "config" / "defaults.yaml"
    settings = load_settings(defaults_path, args.config)
    context = run_pipeline(
        input_path=args.input,
        value_field=args.value_field,
        output_dir=args.output_dir,
        layer=args.layer,
        id_field=args.id_field,
        crs_override=args.crs_override,
        config=settings,
    )
    print(f"Execucao criada em: {context.directories.root}")
    return 0


def cmd_run_batch(args: argparse.Namespace) -> int:
    defaults_path = _project_root() / "config" / "defaults.yaml"
    settings = load_settings(defaults_path, args.config)
    inventory = load_batch_inventory(args.inventory)
    input_base_dir = Path(settings["batch"]["input_base_dir"])
    output_base_dir = args.output_dir or Path(settings["batch"]["output_base_dir"])
    output_base_dir.mkdir(parents=True, exist_ok=True)

    summary: list[dict[str, str | int]] = []
    failures = 0
    for index, row in enumerate(inventory, start=1):
        row_config = build_row_config(settings, row)
        input_path = resolve_batch_input_path(row["input_file"], input_base_dir)
        layer = row.get("layer") or settings["batch"].get("default_layer")
        value_field = row.get("value_field") or settings["batch"].get("default_value_field")
        id_field = row.get("id_field") or settings["batch"].get("default_id_field")
        crs_override = row.get("crs_override") or settings["batch"].get("default_crs_override")
        if not value_field:
            raise ValueError("Cada linha do inventario precisa informar 'value_field' ou definir batch.default_value_field.")
        if not input_path.exists():
            failures += 1
            summary.append(
                {
                    "row_number": index,
                    "input_file": row["input_file"],
                    "status": "error",
                    "message": f"Arquivo nao encontrado: {input_path}",
                }
            )
            continue

        try:
            context = run_pipeline(
                input_path=input_path,
                value_field=value_field,
                output_dir=output_base_dir,
                layer=layer,
                id_field=id_field,
                crs_override=crs_override,
                config=row_config,
            )
            summary.append(
                {
                    "row_number": index,
                    "input_file": row["input_file"],
                    "status": "ok",
                    "run_id": context.run_id,
                    "run_dir": str(context.directories.root),
                }
            )
            print(f"[{index}/{len(inventory)}] ok -> {context.directories.root}")
        except Exception as exc:
            failures += 1
            summary.append(
                {
                    "row_number": index,
                    "input_file": row["input_file"],
                    "status": "error",
                    "message": str(exc),
                }
            )
            print(f"[{index}/{len(inventory)}] erro -> {row['input_file']}: {exc}")

    summary_path = output_base_dir / "batch_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Resumo do lote: {summary_path}")
    return 1 if failures else 0


def cmd_doctor(args: argparse.Namespace) -> int:
    modules = [
        "numpy",
        "pandas",
        "geopandas",
        "pyproj",
        "yaml",
        "shapely",
        "rasterio",
        "jinja2",
    ]
    report = {module: bool(importlib.util.find_spec(module)) for module in modules}
    print("Diagnostico do ambiente:")
    for module, available in report.items():
        status = "ok" if available else "ausente"
        print(f"- {module}: {status}")
    if not all(report[module] for module in ["numpy", "pandas", "geopandas", "pyproj", "yaml", "shapely"]):
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kriging-pipeline", description="Pipeline auditavel para automatizacao de krigagem.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect-config")
    inspect_parser.add_argument("--config", type=Path, default=None)
    inspect_parser.set_defaults(func=cmd_inspect_config)

    validate_parser = subparsers.add_parser("validate-input")
    validate_parser.add_argument("--input", type=Path, required=True)
    validate_parser.add_argument("--value-field", required=True)
    validate_parser.add_argument("--layer", default=None)
    validate_parser.add_argument("--config", type=Path, default=None)
    validate_parser.set_defaults(func=cmd_validate_input)

    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--input", type=Path, required=True)
    run_parser.add_argument("--value-field", required=True)
    run_parser.add_argument("--output-dir", type=Path, required=True)
    run_parser.add_argument("--layer", default=None)
    run_parser.add_argument("--id-field", default=None)
    run_parser.add_argument("--crs-override", default=None)
    run_parser.add_argument("--config", type=Path, default=None)
    run_parser.set_defaults(func=cmd_run)

    batch_parser = subparsers.add_parser("run-batch")
    batch_parser.add_argument("--inventory", type=Path, required=True)
    batch_parser.add_argument("--config", type=Path, default=None)
    batch_parser.add_argument("--output-dir", type=Path, default=None)
    batch_parser.set_defaults(func=cmd_run_batch)

    doctor_parser = subparsers.add_parser("doctor")
    doctor_parser.set_defaults(func=cmd_doctor)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
