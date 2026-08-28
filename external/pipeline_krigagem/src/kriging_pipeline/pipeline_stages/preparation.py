from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..io import read_points
from ..preprocessing import reproject_to_metric_crs
from ..validation import validate_points_schema
from .results import PreparationResult


StagePublisher = Callable[[str, str, float | None], None]


def run_preparation_stage(
    input_path: Path,
    value_field: str,
    layer: str | None,
    crs_override: str | None,
    config: dict[str, Any],
    publish: StagePublisher,
) -> PreparationResult:
    publish("Preparacao", "Lendo e validando a camada de amostras.", None)
    points = read_points(input_path, layer=layer)
    validation = validate_points_schema(
        points,
        value_field=value_field,
        min_samples=int(config["diagnostics"]["min_samples"]),
    )
    if validation["errors"]:
        raise ValueError("; ".join(validation["errors"]))

    if crs_override:
        points = points.set_crs(crs_override, allow_override=True)
    elif points.crs is None:
        raise ValueError("A camada de entrada nao possui CRS definido. Use --crs-override.")

    points_metric, target_crs = reproject_to_metric_crs(points, config["preprocessing"]["target_crs"])
    return PreparationResult(points_metric, target_crs, validation)
