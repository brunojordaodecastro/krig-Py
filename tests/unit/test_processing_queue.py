from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from krigagem.config import load_config
from krigagem.delivery import FinalPackage
from krigagem.ui.processing_queue import (
    QueueStatus,
    cleanup_failed_job,
    compact_result_and_cleanup,
    create_queue_job,
    execute_queue_job,
    package_selected_queue_results,
    remove_queue_jobs,
)
from krigagem.ui.uploads import StagedUpload
from krigagem.workflow import AutomaticFlowResult


def _staged(directory: Path, name: str) -> StagedUpload:
    directory.mkdir(parents=True)
    source = directory / name
    source.write_text("entrada", encoding="utf-8")
    return StagedUpload(directory, source, (source,), (name,))


def test_queue_job_owns_input_snapshot_and_transitions_in_order(tmp_path: Path) -> None:
    source = _staged(tmp_path / "current", "municipio.gpkg")
    job = create_queue_job(
        samples=source,
        mask=None,
        project="Municipio A",
        variable="valor",
        sample_layer="amostras",
        mask_layer=None,
        configuration=load_config(),
        session_root=tmp_path / "session",
        job_id="job-a",
    )

    source.primary_path.write_text("alterado", encoding="utf-8")
    assert job.samples.primary_path.read_text(encoding="utf-8") == "entrada"
    assert job.status is QueueStatus.PENDING

    running = job.start(10.0)
    event = SimpleNamespace(
        overall_percent=42,
        stage="Krigagem",
        stage_progress=0.25,
        message="42%",
        status="executando",
    )
    running = running.update_progress(event, 13.5)
    completed = running.finish(SimpleNamespace(success=True), 17.0)

    assert running.status is QueueStatus.RUNNING
    assert running.elapsed_seconds == 3.5
    assert running.progress_percent == 42
    assert running.eta.stage == "Krigagem"
    assert running.eta.stage_progress == 0.25
    assert completed.status is QueueStatus.COMPLETED
    assert completed.elapsed_seconds == 7.0
    assert completed.progress_percent == 100


def test_compaction_preserves_only_final_package_and_small_result(tmp_path: Path, monkeypatch) -> None:
    source = _staged(tmp_path / "current", "municipio.gpkg")
    job = create_queue_job(
        samples=source,
        mask=None,
        project="Municipio A",
        variable="valor",
        sample_layer="amostras",
        mask_layer=None,
        configuration=load_config(),
        session_root=tmp_path / "session",
        job_id="job-a",
    )
    package_root = job.output_directory / "pacote_final"
    package_root.mkdir(parents=True)
    zip_path = package_root / "pacote.zip"
    manifest_path = package_root / "MANIFESTO.csv"
    readme_path = package_root / "LEIA_ME.txt"
    environment_path = package_root / "AMBIENTE_PYTHON.txt"
    for path in (zip_path, manifest_path, readme_path, environment_path):
        path.write_text(path.name, encoding="utf-8")
    package = FinalPackage(
        zip_path,
        manifest_path,
        readme_path,
        environment_path,
        pd.DataFrame({"arquivo": ["entrega/teste.tif"]}),
    )
    result = AutomaticFlowResult(
        success=True,
        status=pd.DataFrame(),
        decisions=pd.DataFrame(),
        artifacts={"prediction_raster": object(), "engine": object(), "model": "Exp"},
        technical_files=(job.workspace / "tecnico.csv",),
        delivery_files=(job.workspace / "resultado.tif",),
        package=package,
    )
    collections: list[bool] = []
    monkeypatch.setattr("krigagem.ui.processing_queue.gc.collect", lambda: collections.append(True))

    compacted = compact_result_and_cleanup(
        job,
        result,
        "data:image/svg+xml;base64,preview",
        tmp_path / "results",
    )

    assert not job.workspace.exists()
    assert compacted.package is not None
    assert compacted.package.zip_path.read_text(encoding="utf-8") == "pacote.zip"
    assert compacted.artifacts == {
        "model": "Exp",
        "prediction_preview": "data:image/svg+xml;base64,preview",
    }
    assert compacted.technical_files == ()
    assert compacted.delivery_files == ()
    assert collections == [True]


def test_failed_job_cleanup_removes_workspace_and_collects_memory(tmp_path: Path, monkeypatch) -> None:
    source = _staged(tmp_path / "current", "municipio.gpkg")
    job = create_queue_job(
        samples=source,
        mask=None,
        project="Municipio A",
        variable="valor",
        sample_layer="amostras",
        mask_layer=None,
        configuration=load_config(),
        session_root=tmp_path / "session",
        job_id="job-a",
    )
    collections: list[bool] = []
    monkeypatch.setattr("krigagem.ui.processing_queue.gc.collect", lambda: collections.append(True))

    cleanup_failed_job(job)

    assert not job.workspace.exists()
    assert collections == [True]


def test_package_selected_queue_results_builds_one_valid_archive(tmp_path: Path) -> None:
    packages = []
    for project in ("Municipio A", "Municipio B"):
        package_root = tmp_path / project / "pacote_final"
        package_root.mkdir(parents=True)
        zip_path = package_root / f"pacote_{project[-1].casefold()}.zip"
        zip_path.write_text(project, encoding="utf-8")
        package = FinalPackage(
            zip_path,
            package_root / "MANIFESTO.csv",
            package_root / "LEIA_ME.txt",
            package_root / "AMBIENTE_PYTHON.txt",
            pd.DataFrame(),
        )
        result = SimpleNamespace(success=True, package=package)
        packages.append(SimpleNamespace(project=project, result=result))

    archive_path = package_selected_queue_results(tuple(packages), tmp_path / "downloads")

    assert archive_path.is_file()
    from zipfile import ZipFile

    with ZipFile(archive_path) as archive:
        assert archive.testzip() is None
        assert archive.namelist() == [
            "01_municipio_a/pacote_a.zip",
            "02_municipio_b/pacote_b.zip",
        ]


def test_remove_queue_jobs_preserves_running_and_cleans_completed_package(
    tmp_path: Path, monkeypatch
) -> None:
    source = _staged(tmp_path / "current", "municipio.gpkg")
    pending = create_queue_job(
        samples=source,
        mask=None,
        project="Pendente",
        variable="valor",
        sample_layer="amostras",
        mask_layer=None,
        configuration=load_config(),
        session_root=tmp_path / "session",
        job_id="pending",
    )
    running = create_queue_job(
        samples=source,
        mask=None,
        project="Rodando",
        variable="valor",
        sample_layer="amostras",
        mask_layer=None,
        configuration=load_config(),
        session_root=tmp_path / "session",
        job_id="running",
    ).start(1.0)
    package_root = tmp_path / "results" / "completed"
    package_root.mkdir(parents=True)
    zip_path = package_root / "pacote.zip"
    zip_path.write_text("pacote", encoding="utf-8")
    package = FinalPackage(
        zip_path,
        package_root / "MANIFESTO.csv",
        package_root / "LEIA_ME.txt",
        package_root / "AMBIENTE_PYTHON.txt",
        pd.DataFrame(),
    )
    completed = create_queue_job(
        samples=source,
        mask=None,
        project="Concluido",
        variable="valor",
        sample_layer="amostras",
        mask_layer=None,
        configuration=load_config(),
        session_root=tmp_path / "session",
        job_id="completed",
    ).finish(SimpleNamespace(success=True, package=package), 2.0)
    collections: list[bool] = []
    monkeypatch.setattr("krigagem.ui.processing_queue.gc.collect", lambda: collections.append(True))

    remaining, removed, kept_running = remove_queue_jobs(
        (pending, running, completed),
        {"pending", "running", "completed"},
        active_job_id="running",
    )

    assert [job.id for job in remaining] == ["running"]
    assert removed == 2
    assert kept_running == 1
    assert not pending.workspace.exists()
    assert running.workspace.exists()
    assert not package_root.exists()
    assert collections == [True]


def test_execute_queue_job_runs_reserved_input_and_returns_compact_result(tmp_path: Path) -> None:
    source = _staged(tmp_path / "current", "municipio.gpkg")
    mask = _staged(tmp_path / "current-mask", "mascara_ibge.gpkg")
    job = create_queue_job(
        samples=source,
        mask=mask,
        project="Municipio A",
        variable="valor",
        sample_layer="amostras",
        mask_layer="mascara_ibge",
        configuration=load_config(),
        session_root=tmp_path / "session",
        job_id="job-a",
    )
    reserved_data = object()

    def reader(path: Path, layer: str | None):
        assert path == job.samples.primary_path
        assert layer == "amostras"
        return reserved_data

    def runner(flow_input, output_directory, configuration, callback):
        assert flow_input.samples is reserved_data
        assert flow_input.project == "Municipio A"
        assert flow_input.mask_path == job.mask.primary_path
        assert flow_input.mask_layer == "mascara_ibge"
        assert output_directory == job.output_directory
        assert configuration is job.configuration
        assert callback is None
        package_root = Path(output_directory) / "pacote_final"
        package_root.mkdir(parents=True)
        paths = {
            name: package_root / name
            for name in ("pacote.zip", "MANIFESTO.csv", "LEIA_ME.txt", "AMBIENTE_PYTHON.txt")
        }
        for name, path in paths.items():
            path.write_text(name, encoding="utf-8")
        package = FinalPackage(
            paths["pacote.zip"],
            paths["MANIFESTO.csv"],
            paths["LEIA_ME.txt"],
            paths["AMBIENTE_PYTHON.txt"],
            pd.DataFrame(),
        )
        return AutomaticFlowResult(
            True,
            pd.DataFrame(),
            pd.DataFrame(),
            artifacts={"prediction_raster": "raster-grande", "model": "Exp"},
            package=package,
        )

    result = execute_queue_job(
        job,
        tmp_path / "results",
        reader=reader,
        runner=runner,
        preview_builder=lambda raster: f"preview:{raster}",
    )

    assert result.success
    assert result.artifacts == {"model": "Exp", "prediction_preview": "preview:raster-grande"}
    assert result.package is not None and result.package.zip_path.is_file()
    assert not job.workspace.exists()


def test_execute_queue_job_reports_input_loading_before_starting_runner(tmp_path: Path) -> None:
    source = _staged(tmp_path / "current", "municipio.gpkg")
    job = create_queue_job(
        samples=source,
        mask=None,
        project="Municipio A",
        variable="valor",
        sample_layer="amostras",
        mask_layer=None,
        configuration=load_config(),
        session_root=tmp_path / "session",
        job_id="job-progress",
    )
    events = []

    def runner(flow_input, output_directory, configuration, callback):
        assert [event.stage_progress for event in events] == [0.1, 0.2]
        raise RuntimeError("parar depois da verificacao do progresso")

    with pytest.raises(RuntimeError, match="parar depois"):
        execute_queue_job(
            job,
            tmp_path / "results",
            callback=events.append,
            reader=lambda path, layer: object(),
            runner=runner,
        )

    assert [event.message for event in events] == [
        "Lendo o arquivo reservado para este item.",
        "Entrada carregada; iniciando o motor geoestatistico.",
    ]
    assert all(event.overall_percent > 0 for event in events)
