from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from time import perf_counter
import re
import tracemalloc
from typing import Any, Callable
import unicodedata

import geopandas as gpd
import numpy as np
import pandas as pd

from krigagem.config import load_config
from krigagem.delivery import (
    FinalPackage,
    build_technical_report,
    create_final_package,
    write_csv_atomic,
)
from krigagem.diagnostics import (
    MoranKSelection,
    PreparedVariable,
    ResidualDiagnostic,
    diagnose_validation_residuals,
    diagnose_variable,
    prepare_kriging_variable,
    select_moran_k,
    valid_transformations,
)
from krigagem.domain import AppConfig, Transformation, VariogramModel
from krigagem.geostat import (
    CrossValidationResult,
    ModelCandidate,
    VariogramFitResult,
    VariogramParameters,
    calculate_experimental_variogram,
    cross_validate_models,
    define_cutoff,
    fit_variogram_method7,
    generate_variogram_alerts,
    maximum_distance,
    minimum_positive_distance,
    prepare_variogram_points,
    suggest_initial_variogram_parameters,
    suggest_variogram_classes,
    summarize_experimental_variogram,
    to_fitting_variogram,
)
from krigagem.io import RasterExportPaths, export_raster_flow
from krigagem.preprocessing import (
    buffer_interpolation,
    clean_numeric_column,
    generate_convex_hull,
    generate_data_alerts,
    summarize_geometries,
    validate_metric_crs,
)
from krigagem.raster import (
    RasterFlowResult,
    RasterGrid,
    create_exact_grid,
    execute_raster_flow,
    prepare_raster_mask,
    rasterize_polygons,
)


STAGES = (
    "Preparacao",
    "Diagnostico",
    "Moran",
    "Semivariograma",
    "Ajustes",
    "Validacao cruzada",
    "Krigagem",
    "Escala original",
    "Residuos",
    "Raster e mascara",
    "Consolidacao",
    "Relatorio",
    "Pacote final",
)


@dataclass(frozen=True, slots=True)
class AutomaticFlowInput:
    samples: gpd.GeoDataFrame
    variable: str
    project: str
    mask: RasterGrid | None = None
    source_name: str = "entrada_em_memoria"
    sample_layer: str = "amostras"
    mask_label: str = ""


@dataclass(frozen=True, slots=True)
class WorkflowEvent:
    stage: str
    status: str
    stage_number: int
    total_stages: int
    message: str


ProgressCallback = Callable[[WorkflowEvent], None]


@dataclass(slots=True)
class AutomaticFlowResult:
    success: bool
    status: pd.DataFrame
    decisions: pd.DataFrame
    artifacts: dict[str, Any] = field(default_factory=dict)
    technical_files: tuple[Path, ...] = ()
    delivery_files: tuple[Path, ...] = ()
    package: FinalPackage | None = None
    failure_stage: str | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class _FitCollection:
    fits: dict[VariogramModel, VariogramFitResult | None]
    candidates: dict[VariogramModel, ModelCandidate]
    comparison: pd.DataFrame


_FAILED = object()


def _timestamp(value: datetime | str | None) -> str:
    if value is None:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(value, str):
        return value
    return value.strftime("%Y-%m-%d %H:%M:%S")


def _identifier(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode()
    result = re.sub(r"[^A-Za-z0-9_]+", "_", normalized.casefold()).strip("_")
    return result or "resultado"


def _new_status() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "etapa": STAGES,
            "status": "pendente",
            "tempo_segundos": np.nan,
            "memoria_mb": np.nan,
            "mensagem": "",
        }
    )


def _select_transformation(values: pd.Series, preferred: Transformation) -> Transformation:
    available = valid_transformations(values.to_numpy(dtype=np.float64, na_value=np.nan))
    if preferred in available:
        return preferred
    if Transformation.LOG1P in available:
        return Transformation.LOG1P
    return Transformation.ORIGINAL


def _fit_models(
    variogram: pd.DataFrame,
    configured_models: tuple[VariogramModel, ...],
) -> _FitCollection:
    fitting_data = to_fitting_variogram(variogram)
    cutoff = float(variogram["cutoff_m"].iloc[0])
    initial = suggest_initial_variogram_parameters(fitting_data, cutoff)
    fits: dict[VariogramModel, VariogramFitResult | None] = {}
    candidates: dict[VariogramModel, ModelCandidate] = {}
    rows: list[dict[str, Any]] = []
    for model in VariogramModel:
        fit: VariogramFitResult | None = None
        status = "modelo desativado na configuracao"
        selectable = False
        error_message = ""
        if model in configured_models:
            try:
                fit = fit_variogram_method7(fitting_data, initial.for_model(model))
                parameters = fit.parameters
                selectable = bool(
                    not fit.singular
                    and parameters.partial_sill > 0
                    and parameters.total_sill > 0
                    and parameters.range_m > 0
                )
                status = (
                    "ajuste valido" if selectable and fit.converged
                    else "ajuste com atencao" if selectable
                    else "ajuste nao selecionavel"
                )
                candidates[model] = ModelCandidate(
                    parameters if selectable else None,
                    selectable,
                    status,
                )
            except (ValueError, FloatingPointError, ArithmeticError) as error:
                status = "falha no ajuste"
                error_message = str(error)
                candidates[model] = ModelCandidate(None, False, status)
        else:
            candidates[model] = ModelCandidate(None, False, status)
        fits[model] = fit
        parameters = None if fit is None else fit.parameters
        rows.append(
            {
                "codigo_modelo": model.value,
                "pepita_inicial": initial.nugget,
                "contribuicao_inicial": initial.partial_sill,
                "alcance_inicial_m": initial.range_m,
                "pepita_ajustada": np.nan if parameters is None else parameters.nugget,
                "contribuicao_estrutural": np.nan if parameters is None else parameters.partial_sill,
                "patamar_total": np.nan if parameters is None else parameters.total_sill,
                "alcance_ajustado_m": np.nan if parameters is None else parameters.range_m,
                "ss_err": np.nan if fit is None else fit.weighted_sse,
                "convergiu": False if fit is None else fit.converged,
                "singular": pd.NA if fit is None else fit.singular,
                "selecionavel": selectable,
                "status": status,
                "avisos": error_message if fit is None else " | ".join(fit.warnings),
                "metodo_parametros_iniciais": initial.method,
            }
        )
    if not any(candidate.selectable for candidate in candidates.values()):
        raise ValueError("Nenhum modelo teorico possui ajuste valido.")
    return _FitCollection(fits, candidates, pd.DataFrame(rows))


def _raster_summary(flow: RasterFlowResult) -> pd.DataFrame:
    result = flow.kriging
    prediction = flow.prediction_cropped.data
    variance = flow.variance_cropped.data
    return pd.DataFrame(
        [
            {
                "celulas_processadas": result.processed_cells,
                "celulas_estimadas": result.estimated_cells,
                "celulas_sem_estimativa": result.cells_without_estimate,
                "percentual_estimado": 100 * result.estimated_cells / max(1, result.processed_cells),
                "media_predita": float(np.nanmean(prediction)),
                "variancia_media": float(np.nanmean(variance)),
                "tempo_segundos": result.elapsed_seconds,
                "memoria_resultado_mb": result.result_memory_mb,
                "numero_blocos": result.number_of_blocks,
                "tamanho_bloco": result.block_size,
                "amostras_validas": result.valid_samples,
                "amostras_excluidas": result.excluded_samples,
            }
        ]
    )


def _paths(exported: RasterExportPaths) -> tuple[Path, ...]:
    values = (
        exported.raw_geotiff,
        exported.cropped_geotiff,
        exported.raw_original_scale_geotiff,
        exported.cropped_original_scale_geotiff,
    )
    return tuple(path for path in values if path is not None)


def run_automatic_flow(
    flow_input: AutomaticFlowInput,
    output_root: str | Path,
    config: AppConfig | None = None,
    *,
    callback: ProgressCallback | None = None,
    executed_at: datetime | str | None = None,
) -> AutomaticFlowResult:
    if not isinstance(flow_input, AutomaticFlowInput):
        raise TypeError("Use AutomaticFlowInput para iniciar o fluxo automatico.")
    configuration = config or load_config()
    timestamp = _timestamp(executed_at)
    identifier = _identifier(flow_input.project)
    root = Path(output_root)
    technical_directory = root / "arquivos_tecnicos"
    delivery_directory = root / "entrega"
    technical_directory.mkdir(parents=True, exist_ok=True)
    delivery_directory.mkdir(parents=True, exist_ok=True)
    status = _new_status()
    decision_rows: list[dict[str, Any]] = []
    technical_files: list[Path] = []
    delivery_files: list[Path] = []
    result = AutomaticFlowResult(False, status, pd.DataFrame())
    status_path = technical_directory / "status_fluxo_automatico.csv"
    decisions_path = technical_directory / "decisoes_fluxo_automatico.csv"

    def add_file(collection: list[Path], path: Path) -> Path:
        if path not in collection:
            collection.append(path)
        return path

    def persist_audit() -> None:
        result.decisions = pd.DataFrame(
            decision_rows,
            columns=("ordem", "etapa", "decisao", "valor", "justificativa", "executado_em"),
        )
        add_file(technical_files, write_csv_atomic(status, status_path))
        add_file(technical_files, write_csv_atomic(result.decisions, decisions_path))
        result.technical_files = tuple(technical_files)
        result.delivery_files = tuple(delivery_files)

    def decide(stage: str, decision: str, value: Any, reason: str) -> None:
        decision_rows.append(
            {
                "ordem": len(decision_rows) + 1,
                "etapa": stage,
                "decisao": decision,
                "valor": value,
                "justificativa": reason,
                "executado_em": timestamp,
            }
        )

    def save_frame(name: str, frame: pd.DataFrame) -> Path:
        return add_file(technical_files, write_csv_atomic(frame, technical_directory / name))

    def notify(stage: str, state: str, message: str) -> None:
        if callback is not None:
            callback(WorkflowEvent(stage, state, STAGES.index(stage) + 1, len(STAGES), message))

    def execute(stage: str, action: Callable[[], Any], success_message: str) -> Any:
        index = status.index[status["etapa"] == stage][0]
        status.loc[index, ["status", "mensagem"]] = ["executando", ""]
        persist_audit()
        notify(stage, "executando", "")
        started = perf_counter()
        owns_trace = not tracemalloc.is_tracing()
        if owns_trace:
            tracemalloc.start()
        start_memory = tracemalloc.get_traced_memory()[0]
        try:
            value = action()
        except Exception as error:
            elapsed = perf_counter() - started
            current, peak = tracemalloc.get_traced_memory()
            memory = max(current, peak) - start_memory
            if owns_trace:
                tracemalloc.stop()
            status.loc[index, ["status", "tempo_segundos", "memoria_mb", "mensagem"]] = [
                "erro", elapsed, max(0.0, memory / 1024**2), str(error),
            ]
            result.failure_stage = stage
            result.error = str(error)
            persist_audit()
            notify(stage, "erro", str(error))
            return _FAILED
        elapsed = perf_counter() - started
        current, peak = tracemalloc.get_traced_memory()
        memory = max(current, peak) - start_memory
        if owns_trace:
            tracemalloc.stop()
        status.loc[index, ["status", "tempo_segundos", "memoria_mb", "mensagem"]] = [
            "concluido", elapsed, max(0.0, memory / 1024**2), success_message,
        ]
        persist_audit()
        notify(stage, "concluido", success_message)
        return value

    def stop_if_failed(value: Any) -> bool:
        if value is not _FAILED:
            return False
        result.status = status.copy()
        result.artifacts = dict(result.artifacts)
        return True

    persist_audit()

    def prepare() -> dict[str, Any]:
        samples = flow_input.samples
        if not isinstance(samples, gpd.GeoDataFrame) or samples.empty:
            raise ValueError("A camada de amostras deve ser um GeoDataFrame nao vazio.")
        if not flow_input.variable or flow_input.variable not in samples.columns:
            raise KeyError("A variavel selecionada nao existe na camada de amostras.")
        geometry_types = set(samples.geometry.geom_type.dropna())
        if not geometry_types or not geometry_types.issubset({"Point"}):
            raise ValueError("A camada de amostras deve possuir apenas geometrias de ponto.")
        crs = validate_metric_crs(samples)
        if not crs.valid:
            raise ValueError(crs.message)
        cleaned = clean_numeric_column(samples, flow_input.variable)
        alerts = generate_data_alerts(cleaned, flow_input.variable)
        geometry = summarize_geometries(cleaned)
        hull = generate_convex_hull(cleaned)
        buffer = buffer_interpolation(hull, configuration.buffer_m)
        summary = pd.DataFrame(
            [
                {
                    "arquivo_origem": flow_input.source_name,
                    "camada_amostras": flow_input.sample_layer,
                    "variavel": flow_input.variable,
                    "crs": crs.crs.to_string() if crs.crs is not None else "",
                    "amostras": len(cleaned),
                    "geometrias_validas": geometry.valid,
                    "geometrias_invalidas": geometry.invalid,
                    "geometrias_vazias": geometry.empty,
                    "buffer_m": configuration.buffer_m,
                }
            ]
        )
        save_frame("preparacao_dados.csv", summary)
        save_frame("alertas_dados.csv", alerts)
        decide("Preparacao", "CRS de modelagem", summary.iloc[0]["crs"], crs.message)
        return {"samples": cleaned, "alerts": alerts, "summary": summary, "buffer": buffer}

    preparation = execute("Preparacao", prepare, "Dados espaciais e numericos preparados.")
    if stop_if_failed(preparation):
        return result
    result.artifacts["preparation"] = preparation

    def diagnostic() -> dict[str, Any]:
        diagnosed = diagnose_variable(preparation["samples"], flow_input.variable)
        transformation = _select_transformation(
            preparation["samples"][flow_input.variable],
            configuration.automatic_flow.preferred_transformation,
        )
        prepared = prepare_kriging_variable(
            diagnosed.samples,
            flow_input.variable,
            transformation,
        )
        save_frame("diagnostico_variavel.csv", diagnosed.summary)
        save_frame("preparacao_variavel.csv", prepared.summary)
        decide(
            "Diagnostico",
            "Transformacao para modelagem",
            transformation.value,
            "Preferencia automatica aplicada somente quando compativel com os valores.",
        )
        return {"diagnostic": diagnosed, "prepared": prepared, "transformation": transformation}

    diagnostic_result = execute("Diagnostico", diagnostic, "Variavel diagnosticada e transformacao definida.")
    if stop_if_failed(diagnostic_result):
        return result
    result.artifacts["diagnostic"] = diagnostic_result
    prepared_variable: PreparedVariable = diagnostic_result["prepared"]
    transformation: Transformation = diagnostic_result["transformation"]

    def moran_action() -> MoranKSelection:
        selection = select_moran_k(
            prepared_variable.samples,
            "valor_modelo",
            configuration.automatic_flow.moran_k_candidates,
            configuration.automatic_flow.require_connected_neighborhood,
        )
        save_frame("moran_k_avaliados.csv", selection.evaluations)
        save_frame("moran_global.csv", selection.moran.to_frame())
        decide("Moran", "Numero de vizinhos k", selection.selected_k, selection.reason)
        return selection

    moran = execute("Moran", moran_action, "Autocorrelacao espacial global calculada.")
    if stop_if_failed(moran):
        return result
    result.artifacts["moran"] = moran

    def variogram_action() -> dict[str, Any]:
        points = prepare_variogram_points(
            prepared_variable.samples,
            "valor_modelo",
            configuration.minimum_variogram_points,
        )
        maximum = maximum_distance(points.coordinates)
        minimum = minimum_positive_distance(points.coordinates)
        cutoff = (
            float(configuration.variogram_max_distance_m)
            if configuration.variogram_max_distance_m is not None
            else define_cutoff(maximum, configuration.automatic_flow.default_cutoff)
        )
        suggestion = suggest_variogram_classes(
            maximum,
            minimum,
            minimum_classes=5,
            maximum_classes=configuration.automatic_flow.class_limit,
        )
        if configuration.variogram_step_m is not None:
            lag_size = float(configuration.variogram_step_m)
            class_ratio = cutoff / lag_size
            rounded_ratio = round(class_ratio)
            class_count = int(
                rounded_ratio
                if np.isclose(class_ratio, rounded_ratio, rtol=1e-12, atol=1e-12)
                else class_ratio
            )
        else:
            class_count = (
                suggestion.suggested_class_count
                if configuration.automatic_flow.use_suggested_classes
                else configuration.variogram_classes
            )
            lag_size = cutoff / class_count
        scale = "escala original" if transformation is Transformation.ORIGINAL else (
            "logaritmica" if transformation is Transformation.LOG else "log1p"
        )
        variogram = calculate_experimental_variogram(
            points,
            lag_size,
            cutoff,
            flow_input.variable,
            "valor_modelo",
            transformation.value,
            scale,
            timestamp,
        )
        alerts = generate_variogram_alerts(variogram, points, class_count)
        summary = summarize_experimental_variogram(
            variogram,
            points,
            maximum,
            configuration.automatic_flow.default_cutoff,
            alerts,
            suggestion,
        )
        save_frame("semivariograma_experimental.csv", variogram)
        save_frame("semivariograma_resumo.csv", summary)
        decide(
            "Semivariograma",
            "Cutoff e numero de classes",
            f"{cutoff:.8g} m; {class_count} classes",
            f"Passo sugerido {suggestion.suggested_step_m:.8g} m pela distancia minima.",
        )
        return {
            "points": points,
            "variogram": variogram,
            "summary": summary,
            "alerts": alerts,
            "suggestion": suggestion,
            "cutoff": cutoff,
            "class_count": class_count,
        }

    variogram_result = execute(
        "Semivariograma", variogram_action, "Semivariograma experimental calculado."
    )
    if stop_if_failed(variogram_result):
        return result
    result.artifacts["variogram"] = variogram_result

    def fits_action() -> _FitCollection:
        collection = _fit_models(
            variogram_result["variogram"],
            configuration.automatic_flow.models,
        )
        save_frame("ajustes_variograma.csv", collection.comparison)
        selectable = collection.comparison.loc[collection.comparison["selecionavel"], "codigo_modelo"]
        decide(
            "Ajustes",
            "Modelos teoricos selecionaveis",
            ", ".join(selectable),
            "Exp, Sph e Gau ajustados pelo metodo 7; ajustes invalidos permanecem auditados.",
        )
        return collection

    fits = execute("Ajustes", fits_action, "Modelos teoricos ajustados e avaliados.")
    if stop_if_failed(fits):
        return result
    result.artifacts["fits"] = fits

    def validation_action() -> dict[str, Any]:
        validation = cross_validate_models(
            prepared_variable.samples,
            "valor_modelo",
            fits.candidates,
            number_of_folds=configuration.cross_validation.folds,
            seed=configuration.cross_validation.seed,
            nmin=configuration.cross_validation.nmin,
            nmax=configuration.cross_validation.nmax,
            max_distance=configuration.cross_validation.max_distance,
            executed_at=timestamp,
        )
        recommended = validation.recommended.iloc[0]
        coverage = float(recommended["cobertura_pct"])
        if not np.isfinite(coverage) or coverage < configuration.automatic_flow.minimum_model_coverage:
            raise ValueError("Nenhum modelo recomendado atendeu a cobertura minima configurada.")
        model = VariogramModel(recommended["codigo_modelo"])
        candidate = fits.candidates[model]
        if not candidate.selectable or candidate.parameters is None:
            raise ValueError("O modelo recomendado nao possui ajuste valido.")
        save_frame("validacao_cruzada_comparacao.csv", validation.comparison)
        save_frame("validacao_cruzada_detalhes.csv", validation.details)
        save_frame("validacao_cruzada_folds.csv", validation.fold_summary)
        save_frame("validacao_cruzada_parametros.csv", validation.parameters)
        decide(
            "Validacao cruzada",
            "Modelo selecionado",
            model.value,
            f"Menor ranking espacial; RMSE {float(recommended['rmse']):.8g}; cobertura {coverage:.6g}%.",
        )
        return {"validation": validation, "model": model, "parameters": candidate.parameters}

    validation_result = execute(
        "Validacao cruzada", validation_action, "Modelos comparados por validacao cruzada espacial."
    )
    if stop_if_failed(validation_result):
        return result
    result.artifacts["validation"] = validation_result
    validation: CrossValidationResult = validation_result["validation"]
    selected_model: VariogramModel = validation_result["model"]
    selected_parameters: VariogramParameters = validation_result["parameters"]

    def residual_action() -> ResidualDiagnostic:
        residual = diagnose_validation_residuals(
            validation,
            selected_model,
            transformation,
            moran_k=moran.selected_k,
        )
        save_frame("residuos_metricas.csv", residual.metrics)
        save_frame("residuos_normalidade.csv", residual.normality)
        save_frame("residuos_correcao_vies.csv", residual.bias_correction)
        save_frame("residuos_anisotropia.csv", residual.anisotropy.status)
        if residual.moran is not None:
            save_frame("residuos_moran.csv", residual.moran.to_frame())
        if residual.anisotropy.directional_variograms is not None:
            save_frame("residuos_variogramas_direcionais.csv", residual.anisotropy.directional_variograms)
        if residual.anisotropy.directional_ranges is not None:
            save_frame("residuos_alcances_direcionais.csv", residual.anisotropy.directional_ranges)
        anisotropy_status = residual.anisotropy.status.iloc[0]
        decide(
            "Residuos",
            "Correcao de vies e anisotropia",
            f"smearing={float(residual.bias_correction.iloc[0]['fator_smearing']):.8g}",
            str(anisotropy_status["conclusao"]),
        )
        return residual

    residual = execute("Residuos", residual_action, "Residuos e necessidade de anisotropia avaliados.")
    if stop_if_failed(residual):
        return result
    result.artifacts["residuals"] = residual

    def mask_action() -> dict[str, Any]:
        if flow_input.mask is None:
            template = create_exact_grid(
                preparation["buffer"].total_bounds,
                configuration.kriging.resolution_m,
                prepared_variable.samples.crs,
                origin=(0, 0),
                name="mascara_buffer_operacional",
            )
            mask = rasterize_polygons(
                preparation["buffer"].geometry,
                template,
                name="mascara_buffer_operacional",
            )
            source = "buffer operacional, sem recorte externo"
        else:
            prepared_mask = prepare_raster_mask(
                flow_input.mask,
                prepared_variable.samples.crs,
                configuration.kriging.resolution_m,
            )
            mask = prepared_mask.raster
            source = flow_input.mask_label or "mascara raster externa"
        summary = pd.DataFrame(
            [
                {
                    "origem_mascara": source,
                    "resolucao_x_m": mask.resolution[0],
                    "resolucao_y_m": mask.resolution[1],
                    "linhas": mask.height,
                    "colunas": mask.width,
                    "celulas_validas": mask.valid_cell_count,
                    "origem_x": mask.transform.c,
                    "origem_y": mask.transform.f,
                }
            ]
        )
        save_frame("raster_mascara_parametros.csv", summary)
        decide(
            "Raster e mascara",
            "Mascara e resolucao",
            f"{source}; {configuration.kriging.resolution_m:g} m",
            "Grade alinhada deterministicamente e processada em blocos.",
        )
        return {"mask": mask, "summary": summary, "source": source}

    mask_result = execute("Raster e mascara", mask_action, "Mascara e grade raster preparadas.")
    if stop_if_failed(mask_result):
        return result
    result.artifacts["mask"] = mask_result

    def kriging_action() -> RasterFlowResult:
        smearing = float(residual.bias_correction.iloc[0]["fator_smearing"])
        flow = execute_raster_flow(
            prepared_variable.samples,
            "valor_modelo",
            selected_parameters,
            preparation["buffer"],
            mask_result["mask"],
            transformation=transformation,
            nmin=configuration.kriging.nmin,
            nmax=configuration.kriging.nmax,
            max_distance=configuration.kriging.max_distance,
            block_size=configuration.kriging.block_size,
            smearing_factor=smearing,
        )
        summary = _raster_summary(flow)
        save_frame("krigagem_raster_resumo.csv", summary)
        decide(
            "Krigagem",
            "Vizinhanca e processamento raster",
            f"nmin={configuration.kriging.nmin}; nmax={configuration.kriging.nmax}",
            f"{flow.kriging.estimated_cells} de {flow.kriging.processed_cells} celulas estimadas.",
        )
        return flow

    raster_flow = execute("Krigagem", kriging_action, "Krigagem ordinaria raster concluida.")
    if stop_if_failed(raster_flow):
        return result
    result.artifacts["raster_flow"] = raster_flow

    def scale_action() -> RasterExportPaths:
        exported = export_raster_flow(
            raster_flow,
            delivery_directory,
            identifier,
            configuration.kriging.nodata,
        )
        for path in _paths(exported):
            add_file(delivery_files, path)
        decide(
            "Escala original",
            "Metodo de retorno",
            raster_flow.return_method,
            f"Transformacao {transformation.value}; fator {raster_flow.smearing_factor:.8g}.",
        )
        return exported

    exports = execute("Escala original", scale_action, "GeoTIFFs exportados nas escalas aplicaveis.")
    if stop_if_failed(exports):
        return result
    result.artifacts["exports"] = exports

    consolidation_index = status.index[status["etapa"] == "Consolidacao"][0]
    status.loc[consolidation_index, ["status", "mensagem"]] = [
        "nao aplicavel",
        "Consolidacao de alvos nao solicitada para a entrega de superficie.",
    ]
    persist_audit()
    notify("Consolidacao", "nao aplicavel", status.loc[consolidation_index, "mensagem"])

    def report_action() -> Path:
        report_status = status.copy()
        report_index = report_status.index[report_status["etapa"] == "Relatorio"][0]
        report_status.loc[report_index, ["status", "mensagem"]] = [
            "concluido", "Relatorio tecnico gerado.",
        ]
        sections = {
            "Preparacao dos dados": preparation["summary"],
            "Diagnostico da variavel": diagnostic_result["diagnostic"].summary,
            "Moran global": moran.moran.to_frame(),
            "Semivariograma experimental": variogram_result["variogram"],
            "Ajustes dos modelos": fits.comparison,
            "Validacao cruzada": validation.comparison,
            "Diagnostico dos residuos": residual.metrics,
            "Anisotropia residual": residual.anisotropy.status,
            "Resumo raster": _raster_summary(raster_flow),
        }
        path = build_technical_report(
            flow_input.project,
            report_status,
            result.decisions,
            sections,
            delivery_directory / f"relatorio_tecnico_{identifier}.html",
            generated_at=timestamp,
        )
        add_file(delivery_files, path)
        return path

    report = execute("Relatorio", report_action, "Relatorio tecnico autocontido gerado.")
    if stop_if_failed(report):
        return result
    result.artifacts["report"] = report

    if not configuration.automatic_flow.build_final_package:
        package_index = status.index[status["etapa"] == "Pacote final"][0]
        status.loc[package_index, ["status", "mensagem"]] = [
            "nao aplicavel", "Geracao do pacote final desativada na configuracao.",
        ]
        persist_audit()
    else:
        def package_action() -> FinalPackage:
            packaged_status = status.copy()
            package_index = packaged_status.index[packaged_status["etapa"] == "Pacote final"][0]
            packaged_status.loc[package_index, ["status", "mensagem"]] = [
                "concluido", "Pacote ZIP validado e finalizado.",
            ]
            write_csv_atomic(packaged_status, status_path)
            readme = (
                f"Pacote de krigagem do projeto {flow_input.project}.\n"
                "A pasta entrega contem os produtos de uso direto.\n"
                "A pasta arquivos_tecnicos contem tabelas de auditoria e reproducao.\n"
                "Confira MANIFESTO.csv para integridade e inventario dos arquivos.\n"
            )
            package = create_final_package(
                identifier,
                root,
                delivery_files,
                technical_files,
                readme_text=readme,
            )
            return package

        package = execute("Pacote final", package_action, "Pacote ZIP validado e finalizado.")
        if stop_if_failed(package):
            return result
        result.package = package
        result.artifacts["package"] = package

    result.success = True
    result.status = status.copy()
    result.technical_files = tuple(technical_files)
    result.delivery_files = tuple(delivery_files)
    persist_audit()
    return result
