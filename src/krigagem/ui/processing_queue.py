from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import StrEnum
import gc
from pathlib import Path
import shutil
from typing import TYPE_CHECKING, Any, Callable
from uuid import uuid4

from krigagem.domain import AppConfig
from krigagem.ui.eta import EtaState

if TYPE_CHECKING:
    from krigagem.delivery import FinalPackage
    from krigagem.ui.uploads import StagedUpload
    from krigagem.workflow import AutomaticFlowResult


class QueueStatus(StrEnum):
    PENDING = "Pendente"
    RUNNING = "Em execucao"
    COMPLETED = "Concluido"
    ERROR = "Erro"


@dataclass(frozen=True, slots=True)
class QueueJob:
    id: str
    file_name: str
    project: str
    variable: str
    sample_layer: str
    samples: StagedUpload
    mask: StagedUpload | None
    mask_layer: str | None
    configuration: AppConfig
    workspace: Path
    output_directory: Path
    status: QueueStatus = QueueStatus.PENDING
    started_at: float | None = None
    elapsed_seconds: float | None = None
    progress_percent: int = 0
    stage: str = "Aguardando"
    message: str = ""
    eta: EtaState = field(default_factory=EtaState)
    result: AutomaticFlowResult | None = field(default=None, repr=False, compare=False)
    error: str | None = None

    def start(self, now: float) -> QueueJob:
        if self.status is not QueueStatus.PENDING:
            raise ValueError("Somente um item pendente pode iniciar.")
        return replace(
            self,
            status=QueueStatus.RUNNING,
            started_at=now,
            elapsed_seconds=0.0,
            stage="Preparacao",
            message="Carregando a entrada reservada para este item.",
            eta=self.eta.start(now),
        )

    def update_progress(self, event: Any, now: float) -> QueueJob:
        if self.status is not QueueStatus.RUNNING or self.started_at is None:
            return self
        return replace(
            self,
            elapsed_seconds=max(now - self.started_at, 0.0),
            progress_percent=max(0, min(int(event.overall_percent), 100)),
            stage=str(event.stage),
            message=str(event.message or event.status),
            eta=self.eta.update(event, now),
        )

    def finish(self, result: AutomaticFlowResult, now: float) -> QueueJob:
        elapsed = max(now - self.started_at, 0.0) if self.started_at is not None else 0.0
        if result.success:
            return replace(
                self,
                status=QueueStatus.COMPLETED,
                elapsed_seconds=elapsed,
                progress_percent=100,
                stage="Concluido",
                message="Pacote final pronto.",
                result=result,
                error=None,
            )
        return replace(
            self,
            status=QueueStatus.ERROR,
            elapsed_seconds=elapsed,
            stage=result.failure_stage or "Erro",
            message=result.error or "O fluxo nao foi concluido.",
            result=result,
            error=result.error,
        )

    def fail(self, error: BaseException | str, now: float) -> QueueJob:
        elapsed = max(now - self.started_at, 0.0) if self.started_at is not None else 0.0
        message = str(error)
        return replace(
            self,
            status=QueueStatus.ERROR,
            elapsed_seconds=elapsed,
            stage="Erro",
            message=message,
            error=message,
        )


def create_queue_job(
    *,
    samples: StagedUpload,
    mask: StagedUpload | None,
    project: str,
    variable: str,
    sample_layer: str,
    mask_layer: str | None,
    configuration: AppConfig,
    session_root: str | Path,
    job_id: str | None = None,
) -> QueueJob:
    from krigagem.ui.uploads import copy_staged_upload

    identifier = job_id or uuid4().hex
    workspace = Path(session_root) / "queue_work" / identifier
    workspace.mkdir(parents=True, exist_ok=False)
    try:
        sample_snapshot = copy_staged_upload(samples, workspace / "samples")
        mask_snapshot = (
            copy_staged_upload(mask, workspace / "mask") if mask is not None else None
        )
    except Exception:
        shutil.rmtree(workspace, ignore_errors=True)
        raise
    return QueueJob(
        id=identifier,
        file_name=sample_snapshot.primary_path.name,
        project=project,
        variable=variable,
        sample_layer=sample_layer,
        samples=sample_snapshot,
        mask=mask_snapshot,
        mask_layer=mask_layer,
        configuration=configuration,
        workspace=workspace,
        output_directory=workspace / "run",
    )


def _preserve_final_package(package: FinalPackage, destination: Path) -> FinalPackage:
    from krigagem.delivery import FinalPackage

    source = package.zip_path.parent
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.tmp-{uuid4().hex}")
    shutil.copytree(source, temporary)
    temporary.replace(destination)
    return FinalPackage(
        zip_path=destination / package.zip_path.name,
        manifest_path=destination / package.manifest_path.name,
        readme_path=destination / package.readme_path.name,
        environment_path=destination / package.environment_path.name,
        manifest=package.manifest,
    )


def compact_result_and_cleanup(
    job: QueueJob,
    result: AutomaticFlowResult,
    preview_data_url: str | None,
    results_root: str | Path,
) -> AutomaticFlowResult:
    try:
        if result.success and result.package is not None:
            result.package = _preserve_final_package(
                result.package,
                Path(results_root) / job.id,
            )
        result.artifacts.pop("prediction_raster", None)
        result.artifacts.pop("engine", None)
        if preview_data_url is not None:
            result.artifacts["prediction_preview"] = preview_data_url
        result.technical_files = ()
        result.delivery_files = ()
        return result
    finally:
        shutil.rmtree(job.workspace, ignore_errors=True)
        gc.collect()


def cleanup_failed_job(job: QueueJob) -> None:
    shutil.rmtree(job.workspace, ignore_errors=True)
    gc.collect()


def execute_queue_job(
    job: QueueJob,
    results_root: str | Path,
    callback: Callable[[Any], None] | None = None,
    *,
    reader: Callable[[Path, str | None], Any] | None = None,
    runner: Callable[..., AutomaticFlowResult] | None = None,
    preview_builder: Callable[[Any], str] | None = None,
) -> AutomaticFlowResult:
    if reader is None:
        from krigagem.io.vector import read_spatial_data

        reader = read_spatial_data
    if runner is None:
        from krigagem.workflow import run_automatic_flow

        runner = run_automatic_flow
    if preview_builder is None:
        from krigagem.ui.presentation import raster_preview_data_url

        preview_builder = raster_preview_data_url

    from krigagem.workflow import AutomaticFlowInput
    from krigagem.workflow.progress import STAGES, WorkflowEvent

    def publish_preparation(message: str, stage_progress: float) -> None:
        if callback is not None:
            callback(
                WorkflowEvent(
                    stage="Preparacao",
                    status="executando",
                    stage_number=1,
                    total_stages=len(STAGES),
                    message=message,
                    stage_progress=stage_progress,
                )
            )

    data: Any = None
    try:
        publish_preparation("Lendo o arquivo reservado para este item.", 0.1)
        data = reader(job.samples.primary_path, job.sample_layer)
        publish_preparation("Entrada carregada; iniciando o motor geoestatistico.", 0.2)
        mask_label = (
            job.mask_layer or job.mask.primary_path.name
            if job.mask is not None
            else ""
        )
        result = runner(
            AutomaticFlowInput(
                samples=data,
                variable=job.variable,
                project=job.project,
                source_name=job.file_name,
                sample_layer=job.sample_layer,
                mask_label=mask_label,
                source_path=job.samples.primary_path,
                mask_path=job.mask.primary_path if job.mask is not None else None,
                mask_layer=job.mask_layer,
            ),
            job.output_directory,
            job.configuration,
            callback=callback,
        )
        preview = None
        if result.success and "prediction_raster" in result.artifacts:
            preview = preview_builder(result.artifacts["prediction_raster"])
        return compact_result_and_cleanup(job, result, preview, results_root)
    except Exception:
        cleanup_failed_job(job)
        raise
    finally:
        data = None
        gc.collect()
