from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any, Callable

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS
from scipy.spatial import cKDTree
from shapely.geometry import shape

from krigagem.domain import AppConfig, Transformation, VariogramModel
from krigagem.geostat import create_spatial_folds
from krigagem.hardware import select_hardware_profile
from krigagem.io import read_raster, write_geotiff_atomic
from krigagem.raster import RasterGrid


EngineProgress = Callable[[str, str, float | None], None]


@dataclass(frozen=True, slots=True)
class LabEngineResult:
    summary: dict[str, Any]
    manifest: dict[str, Any]
    run_directory: Path
    prediction_model_scale: Path
    prediction_original_scale: Path
    variance: Path
    report: Path
    semivariogram: Path
    parameters: Path
    manifest_path: Path


@dataclass(frozen=True, slots=True)
class SemivariogramPreviewResult:
    target_crs: str
    model_field: str
    transformation: Transformation
    modeling_records: int
    strong_outliers: int
    removed_outliers: int
    cutoff_method: str
    cutoff_value: str | float
    variogram: dict[str, Any]


def _pipeline_root() -> Path:
    return Path(__file__).resolve().parents[3] / "external" / "pipeline_krigagem"


def _ensure_pipeline_importable() -> Path:
    root = _pipeline_root()
    source = root / "src"
    if not source.is_dir():
        raise FileNotFoundError(f"Motor kriging_pipeline nao encontrado em {source}.")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    return root


def _metric_crs(dataframe: gpd.GeoDataFrame) -> str:
    source = CRS.from_user_input(dataframe.crs)
    units = {(axis.unit_name or "").casefold() for axis in source.axis_info[:2]}
    if source.is_projected and units and units.issubset({"metre", "meter", "metres", "meters", "m"}):
        return source.to_string()
    estimated = dataframe.estimate_utm_crs()
    if estimated is None:
        raise ValueError("Nao foi possivel estimar o CRS UTM das amostras.")
    return estimated.to_string()


def _centroid_points(dataframe: gpd.GeoDataFrame, target_crs: str) -> gpd.GeoDataFrame:
    metric = dataframe.to_crs(target_crs).copy()
    geometry_types = set(metric.geometry.geom_type.dropna().unique())
    metric["geometry_original_type"] = metric.geometry.geom_type
    if geometry_types.issubset({"Point"}):
        metric["centroid_generated"] = False
        return metric
    original_geometry = metric.geometry.copy()
    metric.geometry = original_geometry.centroid
    metric["centroid_generated"] = True
    metric["centroid_inside_original_geometry"] = [
        bool(point.within(geometry) or point.touches(geometry))
        if geometry is not None and point is not None
        else False
        for point, geometry in zip(metric.geometry, original_geometry, strict=False)
    ]
    return metric


def _prepare_values(
    dataframe: gpd.GeoDataFrame,
    value_field: str,
    transformation: Transformation,
) -> tuple[gpd.GeoDataFrame, str]:
    if value_field not in dataframe.columns:
        raise ValueError(f"Coluna numerica ausente: {value_field}")
    prepared = dataframe.copy()
    geometry_name = prepared.geometry.name
    prepared[value_field] = pd.to_numeric(prepared[value_field], errors="coerce")
    prepared = prepared.dropna(subset=[value_field, geometry_name]).copy()
    if transformation is Transformation.LOG:
        prepared = prepared.loc[prepared[value_field] > 0].copy()
        model_field = f"ln_{value_field}"
        prepared[model_field] = np.log(prepared[value_field].astype(float))
    elif transformation is Transformation.LOG1P:
        prepared = prepared.loc[prepared[value_field] > -1].copy()
        model_field = f"log1p_{value_field}"
        prepared[model_field] = np.log1p(prepared[value_field].astype(float))
    else:
        model_field = value_field
    if prepared.empty:
        raise ValueError(f"Nenhum valor valido para a transformacao {transformation.value}.")
    return prepared, model_field


def _detect_local_outliers(
    dataframe: gpd.GeoDataFrame,
    value_field: str,
    model_field: str,
    neighbor_count: int = 12,
) -> gpd.GeoDataFrame:
    diagnostics = dataframe.copy()
    if len(diagnostics) <= neighbor_count:
        diagnostics["outlier_local_forte"] = False
        diagnostics["outlier_local_revisao"] = False
        return diagnostics
    coordinates = np.column_stack((diagnostics.geometry.x, diagnostics.geometry.y))
    original = diagnostics[value_field].to_numpy(dtype=float)
    modeled = diagnostics[model_field].to_numpy(dtype=float)
    distances, indexes = cKDTree(coordinates).query(
        coordinates,
        k=min(neighbor_count + 1, len(diagnostics)),
    )
    neighbors = indexes[:, 1:]
    local_values = modeled[neighbors]
    local_median = np.median(local_values, axis=1)
    local_mad = np.median(np.abs(local_values - local_median[:, None]), axis=1)
    robust_z = (modeled - local_median) / (1.4826 * np.maximum(local_mad, 1e-9))
    local_original_median = np.median(original[neighbors], axis=1)
    ratio = original / np.maximum(np.abs(local_original_median), 1e-9)
    diagnostics["local_median_k"] = local_median
    diagnostics["local_mad_k"] = local_mad
    diagnostics["local_robust_z_k"] = robust_z
    diagnostics["ratio_to_local_median_k"] = ratio
    diagnostics["median_neighbor_dist_m"] = np.median(distances[:, 1:], axis=1)
    diagnostics["outlier_local_forte"] = (
        (original >= float(np.quantile(original, 0.99)))
        & (ratio >= 2.5)
        & (robust_z >= 8.0)
    )
    diagnostics["outlier_local_revisao"] = (
        (original >= float(np.quantile(original, 0.975)))
        & (ratio >= 2.0)
        & (robust_z >= 5.0)
    )
    return diagnostics


def _select_modeling_points(
    diagnostics: gpd.GeoDataFrame,
    remove_outliers: bool,
) -> gpd.GeoDataFrame:
    if not remove_outliers:
        return diagnostics.copy()
    return diagnostics.loc[~diagnostics["outlier_local_forte"]].copy()


def _raster_mask_to_vector(path: Path) -> gpd.GeoDataFrame:
    import rasterio
    from rasterio.features import shapes

    with rasterio.open(path) as dataset:
        if dataset.crs is None:
            raise ValueError("A mascara raster nao possui CRS definido.")
        valid = dataset.dataset_mask() > 0
        geometries = [
            shape(geometry)
            for geometry, value in shapes(valid.astype("uint8"), mask=valid, transform=dataset.transform)
            if value == 1
        ]
        crs = dataset.crs
    if not geometries:
        raise ValueError("A mascara raster nao possui celulas validas.")
    return gpd.GeoDataFrame({"mask": [1] * len(geometries)}, geometry=geometries, crs=crs)


def _grid_mask_to_vector(mask: RasterGrid) -> gpd.GeoDataFrame:
    from rasterio.features import shapes

    valid = np.isfinite(mask.data)
    geometries = [
        shape(geometry)
        for geometry, value in shapes(valid.astype("uint8"), mask=valid, transform=mask.transform)
        if value == 1
    ]
    if not geometries:
        raise ValueError("A mascara informada nao possui celulas validas.")
    return gpd.GeoDataFrame({"mask": [1] * len(geometries)}, geometry=geometries, crs=mask.crs)


def _prepare_mask(
    mask_path: Path | None,
    mask_layer: str | None,
    mask_grid: RasterGrid | None,
    target_crs: str,
    destination: Path,
) -> Path | None:
    if mask_path is None and mask_grid is None:
        return None
    if mask_path is not None:
        try:
            mask = gpd.read_file(mask_path, layer=mask_layer)
        except Exception:
            mask = _raster_mask_to_vector(mask_path)
    else:
        mask = _grid_mask_to_vector(mask_grid)
    if mask.empty or mask.crs is None:
        raise ValueError("A mascara deve possuir geometria e CRS definidos.")
    mask = mask.to_crs(target_crs)
    mask = mask.loc[mask.geometry.notna() & ~mask.geometry.is_empty & mask.geometry.is_valid]
    if mask.empty:
        raise ValueError("A mascara nao possui geometrias validas apos o preparo.")
    mask = mask.dissolve().reset_index(drop=True)
    from kriging_pipeline.io import write_vector

    write_vector(mask, destination, layer="mask_krigagem")
    return destination


def _model_names(models: tuple[VariogramModel, ...]) -> list[str]:
    mapping = {
        VariogramModel.EXPONENTIAL: "exponential",
        VariogramModel.SPHERICAL: "spherical",
        VariogramModel.GAUSSIAN: "gaussian",
    }
    return [mapping[model] for model in models]


def _cutoff_options() -> dict[str, str | float]:
    return {
        "auto": "auto",
        "metade": 1 / 2,
        "terco": 1 / 3,
        "1/2": 1 / 2,
        "1/3": 1 / 3,
        "1/4": 1 / 4,
        "1/5": 1 / 5,
        "1/6": 1 / 6,
        "1/7": 1 / 7,
        "1/8": 1 / 8,
        "1/9": 1 / 9,
        "1/10": 1 / 10,
    }


def _resolve_cutoff_setting(cutoff_method: str) -> str | float:
    options = _cutoff_options()
    if cutoff_method not in options:
        raise ValueError(f"Cutoff de semivariograma nao suportado: {cutoff_method}")
    return options[cutoff_method]


def _resolve_lag_step(app_config: AppConfig) -> float | None:
    step = app_config.variogram_step_m
    if step is None:
        return None
    value = float(step)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("O tamanho do passo do semivariograma deve ser positivo.")
    return value


def _resolve_variogram_maxlag(app_config: AppConfig) -> str | float:
    manual = app_config.variogram_max_distance_m
    if manual is not None:
        value = float(manual)
        if not np.isfinite(value) or value <= 0:
            raise ValueError("A distancia maxima do semivariograma deve ser positiva.")
        return value
    return _resolve_cutoff_setting(app_config.automatic_flow.default_cutoff)


def suggest_semivariogram_controls(samples: gpd.GeoDataFrame) -> tuple[float, float]:
    if samples.empty or samples.crs is None:
        raise ValueError("A camada de amostras deve possuir registros e CRS definido.")
    metric_points = _centroid_points(samples, _metric_crs(samples))
    min_x, min_y, max_x, max_y = metric_points.total_bounds
    diagonal = float(np.hypot(max_x - min_x, max_y - min_y))
    if not np.isfinite(diagonal) or diagonal <= 0:
        raise ValueError("Nao foi possivel calcular a diagonal da area das amostras.")
    max_distance = diagonal / 3.0
    return max_distance / 15.0, max_distance


def _inverse_prediction(source: Path, destination: Path, transformation: Transformation) -> Path:
    raster = read_raster(source)
    if transformation is Transformation.LOG:
        with np.errstate(over="ignore", invalid="ignore"):
            values = np.exp(raster.data)
    elif transformation is Transformation.LOG1P:
        with np.errstate(over="ignore", invalid="ignore"):
            values = np.expm1(raster.data)
    else:
        values = raster.data.copy()
    if np.any(np.isfinite(raster.data) & ~np.isfinite(values)):
        raise ValueError("O retorno a escala original produziu valores fora do limite numerico.")
    return write_geotiff_atomic(raster.with_data(values, "krigagem_escala_original"), destination)


def preview_semivariogram(
    samples: gpd.GeoDataFrame,
    variable: str,
    app_config: AppConfig,
    *,
    transformation: Transformation,
) -> SemivariogramPreviewResult:
    _ensure_pipeline_importable()
    from kriging_pipeline.variogram import fit_variogram

    if samples.empty or samples.crs is None:
        raise ValueError("A camada de amostras deve possuir registros e CRS definido.")

    target_crs = _metric_crs(samples)
    points = _centroid_points(samples, target_crs)
    prepared, model_field = _prepare_values(points, variable, transformation)
    diagnostics = _detect_local_outliers(prepared, variable, model_field)
    modeling = _select_modeling_points(
        diagnostics,
        app_config.remove_outliers_automatically,
    )
    if len(modeling) < 30:
        raise ValueError(f"Amostras insuficientes apos o preparo: {len(modeling)}. Minimo: 30.")

    coordinates = np.column_stack((modeling.geometry.x, modeling.geometry.y))
    values = modeling[model_field].to_numpy(dtype=float)
    cutoff_method = app_config.automatic_flow.default_cutoff
    cutoff_value = _resolve_variogram_maxlag(app_config)
    lag_step = _resolve_lag_step(app_config)
    variogram = fit_variogram(
        coordinates=coordinates,
        values=values,
        n_lags=min(max(int(app_config.variogram_classes), 3), 60),
        maxlag=cutoff_value,
        candidate_models=_model_names(app_config.automatic_flow.models),
        lag_step_m=lag_step,
        target_nugget_sill_ratio=0.15,
        target_nugget_sill_penalty_weight=1.0,
    )
    return SemivariogramPreviewResult(
        target_crs=target_crs,
        model_field=model_field,
        transformation=transformation,
        modeling_records=int(len(modeling)),
        strong_outliers=int(diagnostics["outlier_local_forte"].sum()),
        removed_outliers=int(len(diagnostics) - len(modeling)),
        cutoff_method=cutoff_method,
        cutoff_value=cutoff_value,
        variogram=variogram,
    )


def run_lab_engine(
    samples: gpd.GeoDataFrame,
    variable: str,
    output_directory: str | Path,
    app_config: AppConfig,
    *,
    transformation: Transformation,
    source_path: Path | None = None,
    source_layer: str | None = None,
    mask_path: Path | None = None,
    mask_layer: str | None = None,
    mask_grid: RasterGrid | None = None,
    progress: EngineProgress | None = None,
) -> LabEngineResult:
    pipeline_root = _ensure_pipeline_importable()
    from kriging_pipeline.io import write_vector
    from kriging_pipeline.pipeline import run_pipeline
    from kriging_pipeline.settings import load_settings, merge_dicts

    root = Path(output_directory)
    input_directory = root / "entrada_processada"
    mask_directory = root / "mascara"
    run_directory = root / "krigagem"
    documentation = root / "documentacao"
    for directory in (input_directory, mask_directory, run_directory, documentation):
        directory.mkdir(parents=True, exist_ok=True)

    if samples.empty or samples.crs is None:
        raise ValueError("A camada de amostras deve possuir registros e CRS definido.")
    if progress is not None:
        progress(
            "Preparacao",
            "Convertendo geometrias e CRS para o motor do laboratorio.",
            0.35,
        )
    target_crs = _metric_crs(samples)
    points = _centroid_points(samples, target_crs)
    prepared, model_field = _prepare_values(points, variable, transformation)
    diagnostics = _detect_local_outliers(prepared, variable, model_field)
    modeling = _select_modeling_points(
        diagnostics,
        app_config.remove_outliers_automatically,
    )
    if len(modeling) < 30:
        raise ValueError(f"Amostras insuficientes apos o preparo: {len(modeling)}. Minimo: 30.")
    modeling["cv_fold"] = create_spatial_folds(
        modeling,
        number_of_folds=app_config.cross_validation.folds,
        seed=app_config.cross_validation.seed,
    )

    if progress is not None:
        progress("Preparacao", "Gravando as amostras preparadas para o motor.", 0.55)
    processed_path = input_directory / "entrada_processada_motor_lab.gpkg"
    diagnostics_path = input_directory / "diagnostico_outliers_locais.gpkg"
    write_vector(modeling, processed_path, layer="amostras_modelagem")
    write_vector(diagnostics, diagnostics_path, layer="diagnostico_outliers")
    if progress is not None:
        progress("Preparacao", "Preparando a mascara de recorte.", 0.75)
    prepared_mask = _prepare_mask(
        mask_path,
        mask_layer,
        mask_grid,
        target_crs,
        mask_directory / "mascara_recorte.gpkg",
    )

    hardware = select_hardware_profile(
        base_block_size=app_config.kriging.block_size,
        max_points=app_config.kriging.nmax,
        max_workers=app_config.kriging.max_workers,
        adaptive=app_config.kriging.adaptive_hardware,
    )
    if progress is not None:
        progress(
            "Preparacao",
            f"Motor pronto com {hardware.workers} processadores e blocos de {hardware.block_size:,} celulas.",
            0.95,
        )

    cutoff_method = app_config.automatic_flow.default_cutoff
    cutoff_value = _resolve_variogram_maxlag(app_config)
    lag_step = _resolve_lag_step(app_config)
    override = {
        "preprocessing": {
            "target_crs": target_crs,
            "buffer_distance_m": float(app_config.buffer_m),
            "grid_resolution_m": float(app_config.kriging.resolution_m),
            "max_grid_points": 100_000_000,
            "mask_strategy": "file" if prepared_mask is not None else "none",
            "mask_combine_mode": "intersection",
            "mask_path": str(prepared_mask) if prepared_mask is not None else None,
            "mask_layer": "mask_krigagem" if prepared_mask is not None else None,
        },
        "diagnostics": {
            "min_samples": 30,
            "outlier_method": "iqr",
            "outlier_action": "flag",
            "iqr_multiplier": 1.5,
            "robust_zscore_threshold": 3.5,
        },
        "variogram": {
            "n_lags": min(max(int(app_config.variogram_classes), 3), 60),
            "maxlag": cutoff_value,
            "lag_step_m": lag_step,
            "max_points_for_fit": 3000,
            "target_nugget_sill_ratio": 0.15,
            "target_nugget_sill_penalty_weight": 1.0,
            "candidate_models": _model_names(app_config.automatic_flow.models),
        },
        "cross_validation": {
            "method": "spatial_kfold",
            "fold_field": "cv_fold",
            "folds": int(app_config.cross_validation.folds),
            "seed": int(app_config.cross_validation.seed),
            "min_points": int(app_config.cross_validation.nmin),
            "max_points": int(app_config.cross_validation.nmax),
            "max_distance": app_config.cross_validation.max_distance,
            "minimum_coverage_pct": float(app_config.automatic_flow.minimum_model_coverage),
            "select_model": True,
        },
        "kriging": {
            "mode": "ordinary",
            "min_points": int(app_config.kriging.nmin),
            "max_points": int(app_config.kriging.nmax),
            "max_distance": app_config.kriging.max_distance,
            "block_size": hardware.block_size,
            "workers": hardware.workers,
            "configured_block_size": int(app_config.kriging.block_size),
            "hardware": hardware.as_dict(),
        },
        "output": {
            "max_grid_export_points": int(app_config.max_vector_grid_cells),
        },
        "report": {"include_figures": True, "markdown_template": "default_report.md.j2"},
    }
    settings = merge_dicts(load_settings(pipeline_root / "config" / "defaults.yaml"), override)
    context = run_pipeline(
        input_path=processed_path,
        value_field=model_field,
        output_dir=run_directory,
        layer="amostras_modelagem",
        config=settings,
        progress_callback=progress,
    )
    final_run = Path(context.directories.root)
    manifest_path = final_run / "manifests" / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["kriging"].update(
        {
            "configured_block_size": int(app_config.kriging.block_size),
            "hardware": hardware.as_dict(),
        }
    )
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    prediction_model = final_run / "outputs" / "kriging_prediction.tif"
    variance = final_run / "outputs" / "kriging_variance.tif"
    prediction_original = _inverse_prediction(
        prediction_model,
        documentation / "krigagem_escala_original.tif",
        transformation,
    )
    variogram = manifest["variogram"]
    parameters = documentation / "parametros_semivariograma.csv"
    pd.DataFrame(
        [{
            "modelo_teorico": variogram["best_model"],
            "efeito_pepita": variogram["best_params"]["nugget"],
            "patamar": variogram["best_params"]["sill"],
            "alcance_m": variogram["best_params"]["range"],
            "pepita_sobre_patamar": variogram["fit_metrics"]["nugget_sill_ratio"],
            "rmse_cv": manifest["cross_validation"].get("rmse"),
            "r2_cv": manifest["cross_validation"].get("r2"),
        }]
    ).to_csv(parameters, index=False, encoding="utf-8-sig")
    summary = {
        "status": "ok",
        "source_path": str(source_path) if source_path is not None else "entrada_em_memoria",
        "source_layer": source_layer,
        "variable": variable,
        "model_field": model_field,
        "transformation": transformation.value,
        "target_crs": target_crs,
        "raw_records": int(len(samples)),
        "modeling_records": int(len(modeling)),
        "strong_outliers": int(diagnostics["outlier_local_forte"].sum()),
        "removed_outliers": int(len(diagnostics) - len(modeling)),
        "outlier_action": "removed" if app_config.remove_outliers_automatically else "flagged",
        "cross_validation_folds": int(app_config.cross_validation.folds),
        "cross_validation_seed": int(app_config.cross_validation.seed),
        "hardware_profile": hardware.name,
        "hardware_workers": hardware.workers,
        "hardware_block_size": hardware.block_size,
        "hardware_available_memory_gib": hardware.as_dict()["available_memory_gib"],
        "mask": str(prepared_mask) if prepared_mask is not None else "buffer operacional",
        "run_directory": str(final_run),
    }
    app_manifest = documentation / "manifesto_motor_app.json"
    app_manifest.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return LabEngineResult(
        summary=summary,
        manifest=manifest,
        run_directory=final_run,
        prediction_model_scale=prediction_model,
        prediction_original_scale=prediction_original,
        variance=variance,
        report=final_run / "reports" / "relatorio_metodologico.md",
        semivariogram=final_run / "figures" / "semivariograma.svg",
        parameters=parameters,
        manifest_path=manifest_path,
    )
