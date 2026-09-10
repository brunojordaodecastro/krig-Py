from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import re
import shutil
from typing import TYPE_CHECKING, Any
import unicodedata

import pandas as pd

from krigagem.config import load_config
from krigagem.delivery import FinalPackage, build_technical_report, create_final_package, write_csv_atomic
from krigagem.domain import AppConfig
from krigagem.workflow.progress import (
    ProgressCallback,
    STAGES,
    WorkflowEvent,
    WorkflowStageTracker,
    new_status_frame,
)

if TYPE_CHECKING:
    import geopandas as gpd

    from krigagem.raster import RasterGrid


@dataclass(frozen=True, slots=True)
class AutomaticFlowInput:
    samples: gpd.GeoDataFrame
    variable: str
    project: str
    mask: RasterGrid | None = None
    source_name: str = "entrada_em_memoria"
    sample_layer: str = "amostras"
    mask_label: str = ""
    source_path: Path | None = None
    mask_path: Path | None = None
    mask_layer: str | None = None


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


def _identifier(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9_]+", "_", normalized.casefold()).strip("_") or "resultado"


def _timestamp(value: datetime | str | None) -> str:
    if isinstance(value, str):
        return value
    return (value or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")


def _model_label(value: str) -> str:
    return {"exponential": "Exponencial", "spherical": "Esferico", "gaussian": "Gaussiano"}.get(value, value)


def _technical_files(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.is_file())


def _format_decimal(value: Any, digits: int) -> str:
    if value is None or pd.isna(value):
        return ""
    return f"{float(value):.{digits}f}".replace(".", ",")


def _format_integer(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(int(value))


def _column_by_normalized_name(frame: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    normalized = {_identifier(column): column for column in frame.columns}
    for candidate in candidates:
        column = normalized.get(_identifier(candidate))
        if column is not None:
            return column
    return None


def _state_from_municipality_code(code: Any) -> str:
    prefix_to_uf = {
        "11": "RO", "12": "AC", "13": "AM", "14": "RR", "15": "PA", "16": "AP",
        "17": "TO", "21": "MA", "22": "PI", "23": "CE", "24": "RN", "25": "PB",
        "26": "PE", "27": "AL", "28": "SE", "29": "BA",
        "31": "MG", "32": "ES", "33": "RJ", "35": "SP",
        "41": "PR", "42": "SC", "43": "RS",
        "50": "MS", "51": "MT", "52": "GO", "53": "DF",
    }
    digits = re.sub(r"\D", "", str(code))
    return prefix_to_uf.get(digits[:2], "") if len(digits) >= 2 else ""


def _input_summary(samples: pd.DataFrame) -> dict[str, str]:
    municipality_column = _column_by_normalized_name(
        samples,
        (
            "cd_mun",
            "cd_municipio",
            "codigo_municipio",
            "codigo_ibge_municipio",
            "cod_municipio",
            "codmun",
            "geocodigo",
        ),
    )
    uf_column = _column_by_normalized_name(samples, ("uf", "sg_uf", "sigla_uf", "estado"))
    municipalities = ""
    uf = ""
    if municipality_column is not None:
        codes = samples[municipality_column].dropna().astype(str).str.strip()
        codes = codes[codes.ne("")]
        municipalities = _format_integer(codes.nunique()) if not codes.empty else ""
        inferred_states = sorted({_state_from_municipality_code(code) for code in codes})
        inferred_states = [state for state in inferred_states if state]
        if len(inferred_states) == 1:
            uf = inferred_states[0]
    if uf_column is not None:
        states = samples[uf_column].dropna().astype(str).str.strip().str.upper()
        states = states[states.ne("")]
        unique_states = sorted(states.unique())
        if len(unique_states) == 1:
            uf = unique_states[0]
    return {"uf": uf, "municipalities": municipalities}


def _cross_validation_for_model(validation: dict[str, Any], model: str) -> dict[str, Any]:
    for candidate in validation.get("models", []):
        if str(candidate.get("model")) == str(model):
            return candidate
    return validation


def build_delivery_parameter_summary(
    project: str,
    samples: pd.DataFrame,
    manifest: dict[str, Any],
    output_path: str | Path,
) -> Path:
    variogram = manifest["variogram"]
    validation = manifest["cross_validation"]
    diagnostics = manifest.get("diagnostics", {})
    input_summary = _input_summary(samples)
    best_params = variogram["best_params"]
    fit_metrics = variogram["fit_metrics"]
    selected_validation = _cross_validation_for_model(validation, variogram["best_model"])
    row = {
        "Grupo": project,
        "UF": input_summary["uf"],
        "Municípios": input_summary["municipalities"],
        "Modelo": variogram["best_model"],
        "Efeito pepita (C0)": _format_decimal(best_params.get("nugget"), 6),
        "Patamar (C0+C)": _format_decimal(best_params.get("sill"), 6),
        "Alcance (m)": _format_decimal(best_params.get("range"), 3),
        "Significância C0/patamar": _format_decimal(fit_metrics.get("nugget_sill_ratio"), 3),
        "SSE": _format_decimal(fit_metrics.get("sse"), 3),
        "AIC": _format_decimal(fit_metrics.get("aic"), 3),
        "RMSE CV": _format_decimal(selected_validation.get("rmse"), 6),
        "R² CV": _format_decimal(selected_validation.get("r2"), 6),
        "CRS": manifest.get("target_crs", ""),
        "Amostras": _format_integer(
            diagnostics.get("valid_samples", diagnostics.get("count", len(samples)))
        ),
    }
    return write_csv_atomic(
        pd.DataFrame([row]),
        output_path,
        sep=";",
        encoding="utf-8-sig",
    )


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
    root = Path(output_root)
    engine_root = root / "motor_laboratorio"
    technical_root = root / "arquivos_tecnicos"
    delivery_root = root / "entrega"
    package_root = root / "pacote_final"
    for directory in (engine_root, technical_root, delivery_root, package_root):
        directory.mkdir(parents=True, exist_ok=True)

    status = new_status_frame()
    decisions = pd.DataFrame(columns=("ordem", "etapa", "decisao", "valor", "justificativa", "executado_em"))
    result = AutomaticFlowResult(False, status, decisions)
    tracker = WorkflowStageTracker(status, callback)
    timestamp = _timestamp(executed_at)
    status_path = technical_root / "status_fluxo_automatico.csv"
    decisions_path = technical_root / "decisoes_fluxo_automatico.csv"

    def persist() -> None:
        write_csv_atomic(status, status_path)
        write_csv_atomic(result.decisions, decisions_path)

    def engine_progress(stage: str, message: str, stage_progress: float | None = None) -> None:
        supported = {"Preparacao", "Diagnostico", "Semivariograma", "Ajustes", "Validacao cruzada", "Krigagem"}
        if stage in supported:
            if stage == "Semivariograma" and tracker.state("Moran") == "pendente":
                if tracker.state(tracker.current_stage) == "executando":
                    tracker.complete_current(tracker.message(tracker.current_stage))
                tracker.skip("Moran", "Moran nao altera a selecao do modelo neste motor.")
            tracker.begin(stage, message, stage_progress)
        else:
            tracker.update_current(message)

    tracker.begin(
        "Preparacao",
        "Validando a entrada para o motor do laboratorio.",
        0.25,
    )
    try:
        from krigagem.workflow.lab_engine import run_lab_engine

        engine = run_lab_engine(
            flow_input.samples,
            flow_input.variable,
            engine_root,
            configuration,
            transformation=configuration.automatic_flow.preferred_transformation,
            source_path=flow_input.source_path,
            source_layer=flow_input.sample_layer,
            mask_path=flow_input.mask_path,
            mask_layer=flow_input.mask_layer,
            mask_grid=flow_input.mask,
            progress=engine_progress,
        )
        if tracker.state(tracker.current_stage) == "executando":
            tracker.complete_current("Calculo principal concluido pelo motor do laboratorio.")
        if tracker.state("Moran") == "pendente":
            tracker.skip("Moran", "Moran nao altera a selecao do modelo neste motor.")

        tracker.begin("Escala original", "Convertendo a predicao para a unidade original da variavel.")
        tracker.complete("Escala original", f"Retorno {engine.summary['transformation']} concluido.")
        tracker.begin("Residuos", "Consolidando ME, RMSE, R2 e RMSSE da validacao cruzada.")
        tracker.complete("Residuos", "Diagnostico resumido dos residuos registrado no manifesto.")
        tracker.begin("Raster e mascara", "Validando GeoTIFF, NoData, resolucao e recorte.")
        from krigagem.io.raster import read_raster

        prediction = read_raster(engine.prediction_original_scale)
        tracker.complete("Raster e mascara", f"Raster com {prediction.valid_cell_count} celulas validas.")
        tracker.skip("Consolidacao", "Consolidacao de imoveis nao foi solicitada nesta execucao.")

        manifest = engine.manifest
        variogram = manifest["variogram"]
        validation = manifest["cross_validation"]
        kriging = manifest["kriging"]
        model_ranking = pd.DataFrame(variogram.get("ranking", []))
        if not model_ranking.empty:
            if "ranking" not in model_ranking.columns:
                model_ranking.insert(0, "ranking", range(1, len(model_ranking) + 1))
            if "recomendado" not in model_ranking.columns:
                model_ranking["recomendado"] = model_ranking["model"].eq(variogram["best_model"])
        coverage = float(validation.get("coverage_pct", 0))

        experimental = variogram.get("experimental", {})
        classes = int(experimental.get("n_lags_effective", configuration.variogram_classes))
        maxlag = experimental.get("maxlag")
        lag_step = experimental.get("lag_step_m")
        lag_step_manual = bool(experimental.get("lag_step_manual"))
        maxlag_value = (
            f"{float(maxlag):.3f} m"
            if maxlag is not None
            else "nao informado pelo motor"
        )
        lag_step_value = (
            f"{float(lag_step):.3f} m ({'manual' if lag_step_manual else 'calculado'})"
            if lag_step is not None
            else "nao informado pelo motor"
        )
        decision_values = (
            ("Preparacao", "CRS de modelagem", engine.summary["target_crs"], "UTM estimado pelo motor."),
            ("Diagnostico", "Transformacao para modelagem", engine.summary["transformation"], "Mesma transformacao logaritmica do motor original."),
            ("Moran", "Numero de vizinhos k", "nao utilizado", "Moran nao participa da selecao deste motor."),
            (
                "Semivariograma",
                "Cutoff e numero de classes",
                f"{maxlag_value}; {classes} classes",
                "Valores exatos recebidos da configuracao reservada na fila.",
            ),
            (
                "Semivariograma",
                "Distancia maxima do semivariograma",
                maxlag_value,
                "Cutoff efetivo usado no semivariograma experimental pelo motor.",
            ),
            (
                "Semivariograma",
                "Tamanho do passo do semivariograma",
                lag_step_value,
                "Largura dos intervalos de distancia usados no semivariograma experimental.",
            ),
            (
                "Ajustes",
                "Modelo selecionado pela validacao cruzada",
                _model_label(variogram["best_model"]),
                "Modelo usado na krigagem; candidatos comparados por validacao cruzada espacial.",
            ),
            (
                "Validacao cruzada",
                "Modelo final validado",
                _model_label(validation["best_model"]),
                f"Selecionado em {validation['folds']} folds; cobertura {coverage:.6g}%.",
            ),
            ("Residuos", "Correcao de vies e anisotropia", "nao aplicada", "ME e RMSSE permanecem registrados para avaliacao tecnica."),
            ("Raster e mascara", "Mascara e resolucao", f"{engine.summary['mask']}; {manifest['grid_resolution_m_effective']} m", "Grade regular e recorte do motor."),
            (
                "Krigagem",
                "Vizinhanca e processamento raster",
                (
                    f"nmin={configuration.kriging.nmin}; nmax={configuration.kriging.nmax}; "
                    f"perfil={engine.summary['hardware_profile']}; "
                    f"workers={engine.summary['hardware_workers']}; "
                    f"bloco={engine.summary['hardware_block_size']}"
                ),
                "Krigagem ordinaria local com recursos definidos no inicio da execucao.",
            ),
            ("Escala original", "Metodo de retorno", engine.summary["transformation"], "Inversa matematica da transformacao selecionada."),
        )
        result.decisions = pd.DataFrame([
            {"ordem": order, "etapa": stage, "decisao": decision, "valor": value, "justificativa": reason, "executado_em": timestamp}
            for order, (stage, decision, value, reason) in enumerate(decision_values, start=1)
        ])

        identifier = _identifier(flow_input.project)
        delivery_prediction = delivery_root / f"krigagem_{identifier}_escala_original.tif"
        delivery_variance = delivery_root / f"variancia_krigagem_{identifier}.tif"
        shutil.copy2(engine.prediction_original_scale, delivery_prediction)
        shutil.copy2(engine.variance, delivery_variance)
        delivery_summary = build_delivery_parameter_summary(
            flow_input.project,
            flow_input.samples,
            manifest,
            delivery_root / "tabela_resumo_parametros_krigagem.csv",
        )

        tracker.begin("Relatorio", "Montando o relatorio consolidado do aplicativo.")
        report = build_technical_report(
            flow_input.project,
            status,
            result.decisions,
            {
                "Diagnostico da variavel": pd.DataFrame([manifest["diagnostics"]]),
                "Comparacao dos modelos": model_ranking,
                "Validacao cruzada": pd.DataFrame([validation]),
                "Krigagem": pd.DataFrame([kriging]),
            },
            delivery_root / f"relatorio_krigagem_{identifier}.html",
            generated_at=timestamp,
        )
        tracker.complete("Relatorio", "Relatorios HTML e metodologico gerados.")

        tracker.begin("Pacote final", "Conferindo manifesto e compactando a entrega.")
        tracker.update("Pacote final", "concluido", "Pacote validado e pronto para download.", 0.0)
        persist()
        technical = _technical_files(engine_root) + [status_path, decisions_path]
        deliveries = [delivery_prediction, delivery_variance, delivery_summary, report]
        package = create_final_package(
            identifier,
            package_root,
            deliveries,
            technical,
            readme_text=(
                f"Projeto: {flow_input.project}\n"
                "Motor: kriging_pipeline validado pelo laboratorio\n"
                f"Variavel: {flow_input.variable}\n"
                f"Transformacao: {engine.summary['transformation']}\n"
                f"Modelo: {_model_label(variogram['best_model'])}\n"
                f"Resolucao: {manifest['grid_resolution_m_effective']} m\n"
            ),
        )
        tracker.notify("Pacote final", "concluido", "Pacote validado e pronto para download.")
        result.success = True
        result.package = package
        result.technical_files = tuple(technical)
        result.delivery_files = tuple(deliveries)
        result.artifacts = {
            "engine": engine,
            "manifest": manifest,
            "model_comparison": model_ranking,
            "prediction_raster": prediction,
            "transformation": engine.summary["transformation"],
            "model": _model_label(variogram["best_model"]),
            "coverage": coverage,
            "estimated_cells": int(kriging.get("estimated_points", prediction.valid_cell_count)),
        }
        return result
    except Exception as error:
        tracker.fail_current(str(error))
        result.failure_stage = tracker.current_stage
        result.error = str(error)
        partial = _technical_files(engine_root)
        persist()
        result.technical_files = tuple(partial + [status_path, decisions_path])
        return result
