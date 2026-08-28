from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .audit import environment_snapshot, sha256_file, write_json
from .models import InputConfig, RunContext, RunDirectories
from .pipeline_stages import (
    render_report_stage,
    run_diagnostic_stage,
    run_interpolation_stage,
    run_modeling_stage,
    run_preparation_stage,
    write_output_stage,
)


ProgressCallback = Callable[[str, str, float | None], None]


def _publish_progress(
    callback: ProgressCallback | None,
    stage: str,
    message: str,
    stage_progress: float | None = None,
) -> None:
    if callback is not None:
        callback(stage, message, stage_progress)


def create_run_directories(base_dir: Path, run_id: str) -> RunDirectories:
    root = base_dir / run_id
    directories = RunDirectories(
        root=root,
        inputs=root / "inputs",
        interim=root / "interim",
        outputs=root / "outputs",
        figures=root / "figures",
        reports=root / "reports",
        manifests=root / "manifests",
        logs=root / "logs",
    )
    for path in directories.values():
        path.mkdir(parents=True, exist_ok=True)
    return directories


def build_run_id(value_field: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    safe_field = "".join(char if char.isalnum() or char in {"_", "-"} else "_" for char in value_field)
    return f"{timestamp}_{safe_field}"


def run_pipeline(
    input_path: Path,
    value_field: str,
    config: dict[str, Any],
    output_dir: Path,
    layer: str | None = None,
    id_field: str | None = None,
    crs_override: str | None = None,
    progress_callback: ProgressCallback | None = None,
) -> RunContext:
    run_id = build_run_id(value_field)
    directories = create_run_directories(output_dir, run_id)
    run_context = RunContext(
        run_id=run_id,
        input=InputConfig(
            path=input_path,
            layer=layer,
            value_field=value_field,
            id_field=id_field,
            crs_override=crs_override,
        ),
        directories=directories,
        config=config,
    )

    def publish(stage: str, message: str, stage_progress: float | None = None) -> None:
        _publish_progress(progress_callback, stage, message, stage_progress)

    prepared = run_preparation_stage(
        input_path,
        value_field,
        layer,
        crs_override,
        config,
        publish,
    )
    diagnostic = run_diagnostic_stage(prepared, value_field, config, publish)
    modeling = run_modeling_stage(diagnostic, value_field, config, publish)
    interpolation = run_interpolation_stage(diagnostic, modeling, value_field, config, publish)
    output = write_output_stage(
        prepared,
        diagnostic,
        modeling,
        interpolation,
        value_field,
        config,
        directories,
        publish,
    )

    manifest = {
        "run_id": run_id,
        "input": {
            "path": str(input_path),
            "sha256": sha256_file(input_path) if input_path.is_file() else None,
            "layer": layer,
            "value_field": value_field,
        },
        "target_crs": prepared.target_crs,
        "grid_resolution_m_effective": diagnostic.grid_resolution,
        "mask": diagnostic.mask_metadata,
        "validation": prepared.validation,
        "diagnostics": diagnostic.diagnostics,
        "variogram": modeling.variogram,
        "cross_validation": modeling.cross_validation,
        "kriging": interpolation.summary,
        "exports": output.exports,
        "environment": environment_snapshot(),
    }
    write_json(directories.manifests / "run_manifest.json", manifest)
    render_report_stage(
        run_id,
        input_path,
        layer,
        value_field,
        prepared,
        diagnostic,
        modeling,
        interpolation,
        output,
        config,
        directories,
        publish,
    )
    return run_context
