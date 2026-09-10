from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import geopandas as gpd
import numpy as np
import pytest

from krigagem.config import load_config
from krigagem.ui.processing_queue import create_queue_job, execute_queue_job
from krigagem.ui.uploads import StagedUpload
from krigagem.workflow import AutomaticFlowInput, run_automatic_flow


def _samples() -> gpd.GeoDataFrame:
    generator = np.random.default_rng(20260814)
    grid_x, grid_y = np.meshgrid(np.arange(6) * 100.0, np.arange(6) * 100.0)
    coordinates = np.column_stack((grid_x.ravel(), grid_y.ravel()))
    coordinates += generator.uniform(-22, 22, size=coordinates.shape)
    trend = 2.5 + coordinates[:, 0] / 900 + coordinates[:, 1] / 1200
    values = np.exp(trend + generator.normal(0, 0.12, len(coordinates)))
    return gpd.GeoDataFrame(
        {"renda": values},
        geometry=gpd.points_from_xy(coordinates[:, 0], coordinates[:, 1]),
        crs=31982,
    )


def _fast_config():
    base = load_config()
    return replace(
        base,
        buffer_m=100,
        cross_validation=replace(base.cross_validation, folds=3, nmin=3, nmax=12),
        kriging=replace(
            base.kriging,
            resolution_m=100,
            nmin=3,
            nmax=12,
            block_size=50,
            adaptive_hardware=False,
        ),
        automatic_flow=replace(
            base.automatic_flow,
            moran_k_candidates=(2, 3, 4, 6),
            class_limit=30,
            minimum_model_coverage=80,
        ),
    )


def test_automatic_flow_keeps_partial_audit_when_preparation_fails(tmp_path: Path) -> None:
    samples = _samples().to_crs(4674)

    result = run_automatic_flow(
        AutomaticFlowInput(samples, "renda", "Teste falha"),
        tmp_path,
        _fast_config(),
        executed_at="2026-08-14 12:00:00",
    )

    assert not result.success
    assert result.failure_stage == "Preparacao"
    assert result.status.loc[result.status["etapa"] == "Preparacao", "status"].iloc[0] == "erro"
    assert (tmp_path / "arquivos_tecnicos" / "status_fluxo_automatico.csv").is_file()
    assert (tmp_path / "arquivos_tecnicos" / "decisoes_fluxo_automatico.csv").is_file()


def test_automatic_flow_runs_one_engine_and_builds_audited_package(tmp_path: Path) -> None:
    events = []
    configuration = replace(_fast_config(), max_vector_grid_cells=1)
    result = run_automatic_flow(
        AutomaticFlowInput(_samples(), "renda", "Teste oficial"),
        tmp_path,
        configuration,
        callback=events.append,
        executed_at="2026-08-14 12:00:00",
    )

    assert result.success, f"{result.failure_stage}: {result.error}"
    assert result.failure_stage is None
    assert result.status.loc[result.status["etapa"] == "Consolidacao", "status"].iloc[0] == "nao aplicavel"
    assert set(result.status["status"]) <= {"concluido", "nao aplicavel"}
    assert result.decisions["decisao"].tolist() == [
        "CRS de modelagem",
        "Transformacao para modelagem",
        "Numero de vizinhos k",
        "Cutoff e numero de classes",
        "Distancia maxima do semivariograma",
        "Tamanho do passo do semivariograma",
        "Modelo selecionado pela validacao cruzada",
        "Modelo final validado",
        "Correcao de vies e anisotropia",
        "Mascara e resolucao",
        "Vizinhanca e processamento raster",
        "Metodo de retorno",
    ]
    assert result.package is not None
    manifest = result.artifacts["manifest"]
    validation = manifest["cross_validation"]
    assert validation["method"] == "spatial_kfold"
    assert validation["folds"] == 3
    assert validation["seed"] == _fast_config().cross_validation.seed
    assert len(validation["models"]) == 3
    assert all("rmse" in model for model in validation["models"])
    assert manifest["variogram"]["selection_method"] == "spatial_kfold"
    assert manifest["variogram"]["best_model"] == validation["best_model"]
    assert manifest["variogram"]["cross_validation_best_model"] == validation["best_model"]
    maxlag_row = result.decisions.loc[
        result.decisions["decisao"] == "Distancia maxima do semivariograma"
    ].iloc[0]
    assert maxlag_row["valor"].endswith(" m")
    assert float(str(maxlag_row["valor"]).removesuffix(" m")) == pytest.approx(
        manifest["variogram"]["experimental"]["maxlag"],
        abs=0.001,
    )
    lag_step_row = result.decisions.loc[
        result.decisions["decisao"] == "Tamanho do passo do semivariograma"
    ].iloc[0]
    assert lag_step_row["valor"].endswith(" m (calculado)")
    assert float(str(lag_step_row["valor"]).removesuffix(" m (calculado)")) == pytest.approx(
        manifest["variogram"]["experimental"]["lag_step_m"],
        abs=0.001,
    )
    assert max(model["coverage_pct"] for model in validation["models"]) >= 80
    assert manifest["kriging"]["block_size"] == 50
    assert manifest["kriging"]["workers"] == 1
    assert manifest["kriging"]["hardware"]["adaptive"] is False
    assert manifest["kriging"]["grid_points_exported"] is False
    assert manifest["kriging"]["grid_values_csv_exported"] is False
    assert manifest["exports"]["grid_points_gpkg"].startswith("nao exportado")
    assert manifest["exports"]["grid_values_csv"].startswith("nao exportado")
    assert not list(result.artifacts["engine"].run_directory.rglob("kriging_grid_points.gpkg"))
    assert manifest["kriging"]["processed_blocks"] >= 1
    assert result.package.zip_path.is_file()
    assert any(path.name.endswith("_escala_original.tif") for path in result.delivery_files)
    assert any(path.name == "tabela_resumo_parametros_krigagem.csv" for path in result.delivery_files)
    assert any(path.suffix == ".html" for path in result.delivery_files)
    with ZipFile(result.package.zip_path) as archive:
        names = set(archive.namelist())
        packaged_status = archive.read("arquivos_tecnicos/status_fluxo_automatico.csv").decode()
    assert "MANIFESTO.csv" in names
    assert "entrega/tabela_resumo_parametros_krigagem.csv" in names
    assert packaged_status.startswith("etapa,status,tempo_segundos,memoria_mb,mensagem")
    assert "Pacote final,concluido" in packaged_status
    assert events[0].stage == "Preparacao"
    assert events[-1].stage == "Pacote final"
    assert [event.overall_percent for event in events] == sorted(event.overall_percent for event in events)
    kriging_progress = [
        event for event in events
        if event.stage == "Krigagem"
        and event.status == "executando"
        and event.stage_progress is not None
        and "celulas" in event.message
    ]
    assert len(kriging_progress) > 1
    assert [event.stage_progress for event in kriging_progress] == sorted(
        event.stage_progress for event in kriging_progress
    )
    assert kriging_progress[-1].stage_progress == 1.0


def test_processing_queue_runs_two_real_jobs_sequentially_and_isolates_results(tmp_path: Path) -> None:
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    sources = []
    for name in ("municipio_a", "municipio_b"):
        path = uploads / f"{name}.gpkg"
        _samples().to_file(path, layer="amostras", driver="GPKG", engine="pyogrio")
        sources.append(StagedUpload(uploads, path, (path,), (path.name,)))

    jobs = [
        create_queue_job(
            samples=source,
            mask=None,
            project=f"Municipio {index}",
            variable="renda",
            sample_layer="amostras",
            mask_layer=None,
            configuration=_fast_config(),
            session_root=tmp_path / "session",
            job_id=f"job-{index}",
        )
        for index, source in enumerate(sources, start=1)
    ]

    first = execute_queue_job(jobs[0], tmp_path / "results")
    assert first.success and first.package is not None
    assert not jobs[0].workspace.exists()
    assert jobs[1].workspace.is_dir()

    second = execute_queue_job(jobs[1], tmp_path / "results")

    assert second.success and second.package is not None
    assert not jobs[1].workspace.exists()
    assert first.package.zip_path != second.package.zip_path
    assert first.package.zip_path.is_file()
    assert second.package.zip_path.is_file()
    assert first.artifacts["prediction_preview"].startswith("data:image/svg+xml;base64,")
    assert second.artifacts["prediction_preview"].startswith("data:image/svg+xml;base64,")
    assert "prediction_raster" not in first.artifacts
    assert "prediction_raster" not in second.artifacts
