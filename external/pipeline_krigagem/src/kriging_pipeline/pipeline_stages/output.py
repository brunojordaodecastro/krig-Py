from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..figures import write_histogram_svg, write_semivariogram_svg
from ..io import write_numpy_grid_csv, write_raster, write_table, write_vector
from ..models import RunDirectories
from ..reporting import render_markdown_report
from ..spatial import build_grid_axes
from ..variogram import evaluate_variogram_model
from .preparation import StagePublisher
from .results import DiagnosticResult, InterpolationResult, ModelingResult, OutputResult, PreparationResult


def write_output_stage(
    prepared: PreparationResult,
    diagnostic: DiagnosticResult,
    modeling: ModelingResult,
    interpolation: InterpolationResult,
    value_field: str,
    config: dict[str, Any],
    directories: RunDirectories,
    publish: StagePublisher,
) -> OutputResult:
    publish("Raster e mascara", "Gravando rasters e arquivos tecnicos.", None)
    write_vector(prepared.points_metric, directories.inputs / "points_metric.gpkg", layer="points_metric")
    write_vector(
        diagnostic.modeling_points,
        directories.interim / "points_modeling.gpkg",
        layer="points_modeling",
    )
    write_vector(diagnostic.hull, directories.interim / "convex_hull.gpkg", layer="convex_hull")
    write_vector(diagnostic.buffer, directories.interim / "buffer_krigagem.gpkg", layer="buffer_krigagem")
    write_vector(diagnostic.mask_used, directories.interim / "mask_area.gpkg", layer="mask_area")
    grid_points_path = directories.outputs / "kriging_grid_points.gpkg"
    if interpolation.summary["grid_points_exported"]:
        write_vector(interpolation.grid, grid_points_path, layer="kriging_grid_points")

    variogram = modeling.variogram
    variogram_table = pd.DataFrame(
        {
            "bin_center": variogram["experimental"]["bin_centers"],
            "gamma_experimental": variogram["experimental"]["gamma"],
            "pairs_per_bin": variogram["experimental"]["pairs_per_bin"],
            "gamma_fitted": variogram["fitted_curve"],
        }
    )
    write_table(variogram_table, directories.outputs / "variogram_experimental.csv")
    write_table(pd.DataFrame(variogram["ranking"]), directories.outputs / "variogram_model_ranking.csv")
    write_histogram_svg(
        directories.figures / "histograma_variavel.svg",
        diagnostic.modeling_points[value_field].to_numpy(dtype=float),
        value_field,
    )
    fit_distances = np.linspace(
        0.0,
        float(max(variogram["experimental"]["bin_centers"])),
        200,
    )
    fit_values = evaluate_variogram_model(
        fit_distances,
        variogram["best_model"],
        variogram["best_params"]["nugget"],
        variogram["best_params"]["sill"],
        variogram["best_params"]["range"],
    )
    write_semivariogram_svg(
        directories.figures / "semivariograma.svg",
        variogram["experimental"]["bin_centers"],
        variogram["experimental"]["gamma"],
        fit_values,
        variogram["best_model"],
        fit_distances=fit_distances,
        pairs_per_bin=variogram["experimental"]["pairs_per_bin"],
    )

    xs, ys = build_grid_axes(diagnostic.mask_used, diagnostic.grid_resolution)
    prediction_array = interpolation.prediction
    variance_array = interpolation.variance
    grid_values_path = directories.outputs / "kriging_grid_values.csv"
    if interpolation.summary["grid_values_csv_exported"]:
        write_numpy_grid_csv(
            grid_values_path,
            xs=xs,
            ys=ys,
            prediction=prediction_array,
            variance=variance_array,
        )

    prediction_tif = directories.outputs / "kriging_prediction.tif"
    variance_tif = directories.outputs / "kriging_variance.tif"
    prediction_written = write_raster(
        prediction_tif,
        data=np.flipud(prediction_array),
        x_min=float(xs.min()),
        y_max=float(ys.max() + float(config["preprocessing"]["grid_resolution_m"])),
        pixel_size=diagnostic.grid_resolution,
        crs=diagnostic.modeling_points.crs,
    )
    variance_written = write_raster(
        variance_tif,
        data=np.flipud(variance_array),
        x_min=float(xs.min()),
        y_max=float(ys.max() + float(config["preprocessing"]["grid_resolution_m"])),
        pixel_size=diagnostic.grid_resolution,
        crs=diagnostic.modeling_points.crs,
    )

    exports = {
        "points_metric_gpkg": str(directories.inputs / "points_metric.gpkg"),
        "points_modeling_gpkg": str(directories.interim / "points_modeling.gpkg"),
        "buffer_gpkg": str(directories.interim / "buffer_krigagem.gpkg"),
        "mask_area_gpkg": str(directories.interim / "mask_area.gpkg"),
        "grid_points_gpkg": (
            str(grid_points_path)
            if interpolation.summary["grid_points_exported"]
            else "nao exportado: grade acima do limite tecnico"
        ),
        "variogram_csv": str(directories.outputs / "variogram_experimental.csv"),
        "ranking_csv": str(directories.outputs / "variogram_model_ranking.csv"),
        "grid_values_csv": (
            str(grid_values_path)
            if interpolation.summary["grid_values_csv_exported"]
            else "nao exportado: grade acima do limite tecnico"
        ),
        "histogram_svg": str(directories.figures / "histograma_variavel.svg"),
        "semivariogram_svg": str(directories.figures / "semivariograma.svg"),
        "prediction_tif": str(prediction_tif) if prediction_written else "nao exportado: rasterio ausente",
        "variance_tif": str(variance_tif) if variance_written else "nao exportado: rasterio ausente",
    }
    return OutputResult(exports, prediction_tif, variance_tif)


def render_report_stage(
    run_id: str,
    input_path: Path,
    layer: str | None,
    value_field: str,
    prepared: PreparationResult,
    diagnostic: DiagnosticResult,
    modeling: ModelingResult,
    interpolation: InterpolationResult,
    output: OutputResult,
    config: dict[str, Any],
    directories: RunDirectories,
    publish: StagePublisher,
) -> None:
    publish("Relatorio", "Gerando o relatorio metodologico do motor.", None)
    report_context = {
        "run_id": run_id,
        "input_path": str(input_path),
        "layer": layer,
        "value_field": value_field,
        "target_crs": prepared.target_crs,
        "validation": prepared.validation,
        "diagnostics": diagnostic.diagnostics,
        "variogram": modeling.variogram,
        "cross_validation": modeling.cross_validation,
        "kriging": interpolation.summary,
        "exports": output.exports,
        "outlier_count": diagnostic.outlier_count,
    }
    template_dir = Path(__file__).resolve().parents[1] / "templates"
    render_markdown_report(
        template_dir=template_dir,
        template_name=config["report"]["markdown_template"],
        context=report_context,
        output_path=directories.reports / "relatorio_metodologico.md",
    )
