from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING, Any

from shiny import App, Inputs, Outputs, Session, reactive, render, req, ui

from krigagem.ui.layout import (
    APP_ROOT,
    BASE_CONFIG,
    MASK_ACCEPT,
    STAGE_NAMES,
    VECTOR_ACCEPT,
    _eyebrow,
    _metric,
    _status_panel,
    app_ui,
)

if TYPE_CHECKING:
    import geopandas as gpd
    import pandas as pd

    from krigagem.ui.uploads import StagedUpload
    from krigagem.ui.processing_queue import QueueJob
    from krigagem.workflow import AutomaticFlowResult


def _preferred_variable(columns: tuple[str, ...]) -> str | None:
    for pattern in ("renda", "valor", "preco", "price"):
        matches = [column for column in columns if pattern in column.casefold()]
        if matches:
            return matches[0]
    return columns[0] if columns else None


def _empty_status() -> pd.DataFrame:
    import pandas as pd

    return pd.DataFrame(
        {
            "etapa": STAGE_NAMES,
            "status": "pendente",
            "tempo_segundos": float("nan"),
            "memoria_mb": float("nan"),
            "mensagem": "",
        }
    )


def server(input: Inputs, output: Outputs, session: Session) -> None:
    from krigagem.domain import Transformation, VariogramModel
    from krigagem.ui.processing_queue import (
        QueueJob,
        QueueStatus,
        create_queue_job,
        execute_queue_job,
        package_selected_queue_results,
        remove_queue_jobs,
    )
    from krigagem.ui.eta import format_duration

    session_directory = TemporaryDirectory(prefix="krigagem-ui-")
    session_root = Path(session_directory.name)
    session_state = {"closed": False, "worker_active": False}

    staged_samples = reactive.Value(None)
    sample_layers = reactive.Value(())
    samples = reactive.Value(None)
    staged_mask = reactive.Value(None)
    mask_layers = reactive.Value(())
    upload_error = reactive.Value(None)
    mask_error = reactive.Value(None)
    ibge_error = reactive.Value(None)
    preparing_ibge_mask = reactive.Value(False)
    result_value = reactive.Value(None)
    queue_state = reactive.Value(())
    selected_job_id = reactive.Value(None)
    selected_job_ids = reactive.Value(())
    active_job_id = reactive.Value(None)
    active_job_live = reactive.Value(None)
    running = reactive.Value(False)
    live_status = reactive.Value(None)
    execution_error = reactive.Value(None)
    execution_stage = reactive.Value("Aguardando execucao")
    execution_message = reactive.Value("O progresso sera exibido aqui durante a krigagem.")
    execution_percent = reactive.Value(0)
    status_frame: Any = None

    def _replace_queue_job(updated: QueueJob) -> None:
        jobs = tuple(updated if job.id == updated.id else job for job in queue_state.get())
        queue_state.set(jobs)

    def _find_queue_job(identifier: str | None) -> QueueJob | None:
        if identifier is None:
            return None
        return next((job for job in queue_state.get() if job.id == identifier), None)

    def _visible_queue_job(identifier: str | None) -> QueueJob | None:
        live = active_job_live.get()
        if live is not None and live.id == identifier:
            return live
        return _find_queue_job(identifier)

    def _selected_queue_jobs() -> tuple[QueueJob, ...]:
        jobs_by_id = {
            job.id: _visible_queue_job(job.id) or job
            for job in queue_state.get()
        }
        return tuple(
            job for identifier in selected_job_ids.get()
            if (job := jobs_by_id.get(identifier)) is not None
        )

    def _selected_completed_jobs() -> tuple[QueueJob, ...]:
        return tuple(
            job for job in _selected_queue_jobs()
            if job.result is not None and job.result.success and job.result.package is not None
        )

    def _select_queue_job(job: QueueJob) -> None:
        selected_job_id.set(job.id)
        result_value.set(job.result)

    def _end_session() -> None:
        session_state["closed"] = True
        if not session_state["worker_active"]:
            session_directory.cleanup()

    session.on_ended(_end_session)

    @reactive.effect
    @reactive.event(input.open_auto)
    def _open_auto() -> None:
        ui.update_radio_buttons("flow_mode", selected="automatic", session=session)
        ui.update_accordion("advanced_settings", show=False, session=session)
        ui.update_navset("main_nav", selected="configure", session=session)

    @reactive.effect
    @reactive.event(input.open_guided)
    def _open_guided() -> None:
        ui.update_radio_buttons("flow_mode", selected="guided", session=session)
        ui.update_accordion(
            "advanced_settings", show=["statistics", "processing"], session=session
        )
        ui.update_navset("main_nav", selected="configure", session=session)

    @reactive.effect
    @reactive.event(input.flow_mode)
    def _mode_changed() -> None:
        if input.flow_mode() == "guided":
            ui.update_accordion(
                "advanced_settings", show=["statistics", "processing"], session=session
            )
        else:
            ui.update_accordion("advanced_settings", show=False, session=session)

    @reactive.effect
    @reactive.event(input.sample_files)
    def _stage_samples() -> None:
        from krigagem.io.vector import list_spatial_layers
        from krigagem.ui.uploads import (
            discard_staged_upload,
            preferred_layer,
            stage_upload,
        )

        records = input.sample_files()
        previous = staged_samples.get()
        if not records:
            discard_staged_upload(previous)
            staged_samples.set(None)
            sample_layers.set(())
            samples.set(None)
            upload_error.set(None)
            ui.update_selectize("sample_layer", choices=[], selected=[], session=session)
            ui.update_selectize("variable", choices=[], selected=[], session=session)
            ui.update_selectize("ibge_code_column", choices=[], selected=[], session=session)
            return
        staged = None
        try:
            staged = stage_upload(records, session_root / "uploads" / "samples")
            layers = list_spatial_layers(staged.primary_path)
            point_layers = tuple(
                layer for layer in layers
                if layer.geometry_type is not None and "point" in layer.geometry_type.casefold()
            )
            if not point_layers:
                raise ValueError("O arquivo nao possui camada de pontos para as amostras.")
            selected = preferred_layer(point_layers, "point")
            choices = {
                layer.name: f"{layer.name} - {layer.feature_count:,} feicoes"
                for layer in point_layers
            }
            staged_samples.set(staged)
            discard_staged_upload(previous)
            sample_layers.set(point_layers)
            samples.set(None)
            upload_error.set(None)
            ui.update_selectize(
                "sample_layer", choices=choices, selected=selected, session=session
            )
        except Exception as error:
            discard_staged_upload(staged)
            discard_staged_upload(previous)
            staged_samples.set(None)
            sample_layers.set(())
            samples.set(None)
            upload_error.set(str(error))
            ui.update_selectize("sample_layer", choices=[], selected=[], session=session)
            ui.update_selectize("variable", choices=[], selected=[], session=session)
            ui.update_selectize("ibge_code_column", choices=[], selected=[], session=session)

    @reactive.effect
    def _read_selected_layer() -> None:
        staged = staged_samples.get()
        selected_layer = input.sample_layer()
        if staged is None or not selected_layer:
            return

        from krigagem.io.vector import read_spatial_data
        from krigagem.ui.ibge import preferred_ibge_column
        from krigagem.ui.uploads import numeric_columns

        try:
            data = read_spatial_data(staged.primary_path, selected_layer)
            geometry_types = set(data.geometry.geom_type.dropna())
            if not geometry_types or not geometry_types.issubset({"Point"}):
                raise ValueError("A camada selecionada deve possuir apenas pontos.")
            columns = numeric_columns(data)
            if not columns:
                raise ValueError("A camada nao possui coluna numerica para interpolacao.")
            preferred = _preferred_variable(columns)
            attribute_columns = tuple(
                str(column) for column in data.columns if column != data.geometry.name
            )
            samples.set(data)
            upload_error.set(None)
            ibge_error.set(None)
            ui.update_selectize(
                "variable", choices=list(columns), selected=preferred, server=True, session=session
            )
            ui.update_selectize(
                "ibge_code_column",
                choices=list(attribute_columns),
                selected=preferred_ibge_column(attribute_columns) or [],
                server=True,
                session=session,
            )
        except Exception as error:
            samples.set(None)
            upload_error.set(str(error))
            ui.update_selectize("variable", choices=[], selected=[], session=session)
            ui.update_selectize("ibge_code_column", choices=[], selected=[], session=session)

    @reactive.effect
    @reactive.event(input.mask_files)
    def _stage_mask() -> None:
        from krigagem.io.vector import list_spatial_layers
        from krigagem.ui.uploads import discard_staged_upload, stage_upload

        records = input.mask_files()
        previous = staged_mask.get()
        if not records:
            discard_staged_upload(previous)
            staged_mask.set(None)
            mask_layers.set(())
            mask_error.set(None)
            return
        staged = None
        try:
            staged = stage_upload(
                records, session_root / "uploads" / "masks", allow_raster=True
            )
            layers = ()
            if staged.primary_path.suffix.casefold() in {".gpkg", ".geojson", ".shp"}:
                listed = list_spatial_layers(staged.primary_path)
                layers = tuple(
                    layer for layer in listed
                    if layer.geometry_type is not None and "polygon" in layer.geometry_type.casefold()
                )
                if not layers:
                    raise ValueError("A mascara vetorial nao possui camada de poligonos.")
            staged_mask.set(staged)
            discard_staged_upload(previous)
            mask_layers.set(layers)
            mask_error.set(None)
        except Exception as error:
            discard_staged_upload(staged)
            discard_staged_upload(previous)
            staged_mask.set(None)
            mask_layers.set(())
            mask_error.set(str(error))

    @reactive.effect
    @reactive.event(input.use_ibge_mask)
    def _reset_ibge_error() -> None:
        ibge_error.set(None)

    @render.ui
    def configuration_intro() -> Any:
        guided = input.flow_mode() == "guided"
        return ui.div(
            _eyebrow("FLUXO TECNICO" if guided else "FLUXO ASSISTIDO"),
            ui.h1("Configuracao passo a passo" if guided else "Krigagem automatica"),
            ui.p(
                "Revise os parametros antes de executar o mesmo motor auditavel."
                if guided
                else "O app detecta a configuracao segura e registra cada decisao para auditoria."
            ),
            class_="page-intro",
        )

    @render.ui
    def mask_layer_control() -> Any:
        layers = mask_layers.get()
        if not layers:
            return None
        from krigagem.ui.uploads import preferred_layer

        selected = preferred_layer(layers, "polygon")
        return ui.input_selectize(
            "mask_layer",
            "Camada da mascara",
            {layer.name: f"{layer.name} - {layer.feature_count:,} feicoes" for layer in layers},
            selected=selected,
        )

    def _ready() -> bool:
        data = samples.get()
        variable = input.variable()
        project = str(input.project_name() or "").strip()
        use_ibge_mask = bool(input.use_ibge_mask())
        ibge_column = input.ibge_code_column()
        return bool(
            data is not None
            and hasattr(data, "columns")
            and variable
            and variable in data.columns
            and project
            and not upload_error.get()
            and not mask_error.get()
            and not preparing_ibge_mask.get()
            and (not use_ibge_mask or (ibge_column and ibge_column in data.columns))
            and (not use_ibge_mask or not ibge_error.get())
        )

    @render.ui
    def readiness() -> Any:
        if running.get():
            return _status_panel(
                "PROCESSANDO - Fila em execucao",
                "O motor esta ocupado, mas novos municipios podem ser adicionados a fila.",
                "running",
            )
        if execution_error.get():
            return _status_panel("ERRO - Execucao interrompida", execution_error.get(), "error")
        if upload_error.get():
            return _status_panel("ERRO - Entrada bloqueada", upload_error.get(), "error")
        if mask_error.get():
            return _status_panel("ERRO - Mascara bloqueada", mask_error.get(), "error")
        if input.use_ibge_mask() and ibge_error.get():
            return _status_panel("ERRO - Recorte IBGE bloqueado", ibge_error.get(), "error")
        if preparing_ibge_mask.get():
            return _status_panel(
                "PREPARANDO - Mascara municipal",
                "Baixando e unindo as malhas oficiais antes de reservar o item.",
                "running",
            )
        current: AutomaticFlowResult | None = result_value.get()
        if current is not None and current.success:
            return _status_panel(
                "CONCLUIDO - Entrega pronta",
                "A krigagem terminou e o pacote final esta disponivel em Resultados.",
                "success",
            )
        if current is not None and not current.success:
            return _status_panel(
                f"ERRO - {current.failure_stage or 'Execucao bloqueada'}",
                current.error or "O fluxo nao foi concluido.",
                "error",
            )
        if _ready():
            return _status_panel(
                "PRONTO - Configuracao valida",
                "Confira a pre-analise e execute quando estiver pronto.",
                "ready",
            )
        return _status_panel(
            "PENDENTE - Complete a configuracao",
            "Carregue uma camada de pontos, escolha a variavel e informe o projeto.",
            "pending",
        )

    @render.ui
    def run_control() -> Any:
        preparing = preparing_ibge_mask.get()
        return ui.div(
            ui.input_action_button(
                "run_flow",
                "Preparando mascara..." if preparing else "Adicionar a fila",
                disabled=not _ready(),
                class_="run-button",
            ),
            ui.p(
                "A configuracao atual sera reservada como um novo item.",
                class_="run-help",
            ),
            class_="run-control",
        )

    @render.ui
    def execution_progress() -> Any:
        if not running.get():
            return None
        percent = int(execution_percent.get())
        return ui.div(
            ui.div(
                ui.div(
                    class_="execution-progress-fill",
                    style=f"width: {percent}%",
                ),
                class_="execution-progress-track",
                role="progressbar",
                **{
                    "aria-valuemin": "0",
                    "aria-valuemax": "100",
                    "aria-valuenow": str(percent),
                    "aria-label": "Progresso da krigagem",
                },
            ),
            ui.div(
                ui.strong(f"{percent}% - {execution_stage.get()}"),
                ui.span(execution_message.get()),
                class_="execution-progress-copy",
            ),
            class_="execution-progress",
        )

    @render.data_frame
    def preanalysis() -> render.DataGrid:
        req(input.main_nav() == "configure")
        import pandas as pd

        data = samples.get()
        staged = staged_samples.get()
        variable = input.variable()
        rows: list[dict[str, Any]] = []
        if data is None or staged is None:
            rows.append({"Item": "Situacao", "Valor": "Carregue o arquivo para iniciar."})
        else:
            values = pd.to_numeric(data[variable], errors="coerce") if variable in data else None
            rows.extend(
                [
                    {"Item": "Arquivo", "Valor": staged.primary_path.name},
                    {"Item": "Camada", "Valor": input.sample_layer()},
                    {"Item": "Amostras", "Valor": f"{len(data):,}"},
                    {"Item": "CRS", "Valor": str(data.crs or "Nao definido")},
                    {"Item": "Variavel", "Valor": variable or "Nao selecionada"},
                    {
                        "Item": "Valores validos",
                        "Valor": "-" if values is None else f"{int(values.notna().sum()):,}",
                    },
                    {
                        "Item": "Mascara",
                        "Valor": (
                            f"IBGE (coluna {input.ibge_code_column() or 'nao selecionada'})"
                            if input.use_ibge_mask()
                            else (
                                staged_mask.get().primary_path.name
                                if staged_mask.get() is not None
                                else "Buffer operacional"
                            )
                        ),
                    },
                    {"Item": "Resolucao", "Valor": f"{float(input.resolution_m()):g} m"},
                ]
            )
        return render.DataGrid(pd.DataFrame(rows), width="100%", height="280px", summary=False)

    @render.ui
    def stage_timeline() -> Any:
        frame = live_status.get()
        if frame is None:
            items = [
                ui.div(
                    ui.span(f"{number:02d}", class_="timeline-number"),
                    ui.div(
                        ui.strong(stage),
                        ui.span("Aguardando execucao"),
                        class_="timeline-copy",
                    ),
                    ui.span("", class_="timeline-time"),
                    ui.span("PENDENTE", class_="timeline-status timeline-pendente"),
                    class_="timeline-item timeline-item-pendente",
                )
                for number, stage in enumerate(STAGE_NAMES, start=1)
            ]
            return ui.div(*items, class_="timeline-list")

        import pandas as pd

        items = []
        for number, row in enumerate(frame.itertuples(index=False), start=1):
            state = str(row.status).replace(" ", "-")
            elapsed = "" if pd.isna(row.tempo_segundos) else f"{row.tempo_segundos:.2f}s"
            items.append(
                ui.div(
                    ui.span(f"{number:02d}", class_="timeline-number"),
                    ui.div(
                        ui.strong(row.etapa),
                        ui.span(row.mensagem or "Aguardando execucao"),
                        class_="timeline-copy",
                    ),
                    ui.span(elapsed, class_="timeline-time"),
                    ui.span(str(row.status).upper(), class_=f"timeline-status timeline-{state}"),
                    class_=f"timeline-item timeline-item-{state}",
                )
            )
        return ui.div(*items, class_="timeline-list")

    def _configured_app():
        resolution = float(input.resolution_m())
        kriging = replace(BASE_CONFIG.kriging, resolution_m=resolution)
        if input.flow_mode() != "guided":
            return replace(BASE_CONFIG, kriging=kriging)

        transformation_value = input.transformation()
        preferred_transformation = (
            BASE_CONFIG.automatic_flow.preferred_transformation
            if transformation_value == "auto"
            else Transformation(transformation_value)
        )
        k_value = input.moran_k()
        candidates = (
            BASE_CONFIG.automatic_flow.moran_k_candidates
            if k_value == "auto"
            else (int(k_value),)
        )
        selected_models = tuple(VariogramModel(value) for value in (input.models() or ()))
        if not selected_models:
            raise ValueError("Selecione ao menos um modelo de variograma.")
        automatic = replace(
            BASE_CONFIG.automatic_flow,
            preferred_transformation=preferred_transformation,
            default_cutoff=input.cutoff_method(),
            use_suggested_classes=bool(input.suggested_classes()),
            models=selected_models,
            moran_k_candidates=candidates,
            require_connected_neighborhood=k_value == "auto",
        )
        nmin = int(input.nmin())
        nmax = int(input.nmax())
        cross_validation = replace(
            BASE_CONFIG.cross_validation,
            folds=int(input.folds()),
            nmin=nmin,
            nmax=nmax,
        )
        kriging = replace(
            kriging,
            nmin=nmin,
            nmax=nmax,
            block_size=int(input.block_size()),
        )
        return replace(
            BASE_CONFIG,
            buffer_m=float(input.buffer_m()),
            variogram_classes=int(input.class_count()),
            cross_validation=cross_validation,
            kriging=kriging,
            automatic_flow=automatic,
        )

    async def _publish_progress(job_id: str, event: Any, event_time: float) -> None:
        nonlocal status_frame
        async with reactive.lock():
            current = active_job_live.get()
            if current is None or current.id != job_id:
                current = _find_queue_job(job_id)
            if (
                current is None
                or current.status is not QueueStatus.RUNNING
                or active_job_id.get() != job_id
            ):
                return
            active_job_live.set(current.update_progress(event, event_time))
            index = status_frame.index[status_frame["etapa"] == event.stage][0]
            status_frame.loc[index, ["status", "mensagem"]] = [event.status, event.message]
            live_status.set(status_frame.copy())
            execution_stage.set(event.stage)
            execution_message.set(event.message or event.status)
            execution_percent.set(event.overall_percent)
            await reactive.flush()

    @reactive.extended_task
    async def execution_task(
        job: QueueJob,
    ) -> AutomaticFlowResult:
        loop = asyncio.get_running_loop()

        def update_progress(event: Any) -> None:
            if session_state["closed"]:
                return
            try:
                event_time = perf_counter()
                asyncio.run_coroutine_threadsafe(
                    _publish_progress(job.id, event, event_time), loop
                )
            except RuntimeError:
                # The user may close the session while the worker is being stopped.
                return

        def execute() -> AutomaticFlowResult:
            try:
                return execute_queue_job(
                    job,
                    session_root / "queue_results",
                    callback=update_progress,
                )
            finally:
                if session_state["closed"]:
                    session_directory.cleanup()

        return await asyncio.to_thread(execute)

    @reactive.effect
    @reactive.event(input.run_flow)
    async def _enqueue_execution() -> None:
        if preparing_ibge_mask.get():
            return
        if not _ready():
            ui.notification_show(
                "Complete os dados obrigatorios antes de adicionar a fila.",
                type="warning",
                session=session,
            )
            return
        staged = staged_samples.get()
        current_mask = staged_mask.get()
        selected_mask_layer = input.mask_layer() if current_mask is not None and mask_layers.get() else None
        generated_mask = None
        try:
            if input.use_ibge_mask():
                from krigagem.ui.ibge import (
                    IBGE_MASK_LAYER,
                    build_ibge_municipal_mask,
                    extract_ibge_codes,
                )

                preparing_ibge_mask.set(True)
                ibge_error.set(None)
                municipality_codes = extract_ibge_codes(
                    samples.get(), input.ibge_code_column()
                )
                generated_mask = await build_ibge_municipal_mask(
                    municipality_codes,
                    session_root / "uploads" / "ibge_masks",
                )
                current_mask = generated_mask
                selected_mask_layer = IBGE_MASK_LAYER

            job = create_queue_job(
                samples=staged,
                mask=current_mask,
                project=str(input.project_name()).strip(),
                variable=input.variable(),
                sample_layer=input.sample_layer(),
                mask_layer=selected_mask_layer,
                configuration=_configured_app(),
                session_root=session_root,
            )
        except Exception as error:
            if input.use_ibge_mask():
                ibge_error.set(str(error))
            ui.notification_show(
                str(error), type="error", duration=10, session=session
            )
            return
        finally:
            if generated_mask is not None:
                from krigagem.ui.uploads import discard_staged_upload

                discard_staged_upload(generated_mask)
            preparing_ibge_mask.set(False)
        queue_state.set((*queue_state.get(), job))
        _select_queue_job(job)
        execution_error.set(None)
        ui.update_navset("main_nav", selected="queue", session=session)
        ui.notification_show(
            f"{job.project} foi adicionado a fila.",
            type="message",
            duration=5,
            session=session,
        )

    @reactive.effect
    def _dispatch_next_job() -> None:
        nonlocal status_frame
        jobs: tuple[QueueJob, ...] = queue_state.get()
        task_status = execution_task.status()
        if (
            session_state["closed"]
            or active_job_id.get() is not None
            or task_status == "running"
        ):
            return
        pending = next((job for job in jobs if job.status is QueueStatus.PENDING), None)
        if pending is None:
            return
        started = pending.start(perf_counter())
        _replace_queue_job(started)
        active_job_id.set(started.id)
        active_job_live.set(started)
        session_state["worker_active"] = True
        status_frame = _empty_status()
        running.set(True)
        execution_error.set(None)
        execution_stage.set("Preparacao")
        execution_message.set(started.message)
        execution_percent.set(0)
        live_status.set(status_frame.copy())
        execution_task(started)

    @reactive.effect
    def _finish_execution() -> None:
        task_status = execution_task.status()
        identifier = active_job_id.get()
        if identifier is None or task_status in {"initial", "running"}:
            return
        current = _visible_queue_job(identifier)
        if current is None:
            return
        if task_status == "success":
            result = execution_task.result()
            updated = current.finish(result, perf_counter())
            _replace_queue_job(updated)
            if selected_job_id.get() == identifier:
                result_value.set(result)
            live_status.set(result.status.copy())
            execution_percent.set(updated.progress_percent)
            execution_stage.set(updated.stage)
            execution_message.set(updated.message)
            ui.notification_show(
                f"{updated.project}: pacote final preparado."
                if result.success
                else f"{updated.project}: {result.error}",
                type="message" if result.success else "error",
                duration=8,
                session=session,
            )
        else:
            error = (
                "A execucao foi cancelada."
                if task_status == "cancelled"
                else str(execution_task.error.get())
            )
            updated = current.fail(error, perf_counter())
            _replace_queue_job(updated)
            execution_error.set(error)
            execution_stage.set("Erro")
            execution_message.set(error)
            ui.notification_show(
                f"{updated.project}: {error}", type="error", duration=10, session=session
            )
        active_job_id.set(None)
        active_job_live.set(None)
        session_state["worker_active"] = False
        running.set(False)
        if session_state["closed"]:
            session_directory.cleanup()

    @render.ui
    def queue_metrics() -> Any:
        jobs: tuple[QueueJob, ...] = queue_state.get()
        counts = {
            status: sum(job.status is status for job in jobs)
            for status in QueueStatus
        }
        return ui.div(
            _metric("Pendentes", counts[QueueStatus.PENDING]),
            _metric("Em execucao", counts[QueueStatus.RUNNING]),
            _metric("Concluidos", counts[QueueStatus.COMPLETED]),
            _metric("Erros", counts[QueueStatus.ERROR]),
            class_="metric-grid",
        )

    @render.ui
    def queue_eta_panel() -> Any:
        current = active_job_live.get()
        if current is None or current.status is not QueueStatus.RUNNING:
            return ui.div(
                ui.div(
                    ui.span("MONITORAMENTO", class_="card-kicker"),
                    ui.h2("Temporizadores da execucao"),
                    ui.p("Os tempos aparecerao quando o proximo item iniciar."),
                    class_="eta-heading",
                ),
                class_="eta-panel eta-panel-idle",
            )

        snapshot = current.eta.snapshot(perf_counter())
        estimate_detail = (
            "Estimativa inicial; sera recalibrada pelas etapas."
            if snapshot.initial_estimate
            else "Estimativa recalibrada pelo trabalho atual."
        )
        return ui.div(
            ui.div(
                ui.span("EM EXECUCAO", class_="card-kicker"),
                ui.h2(current.project),
                ui.p(f"Etapa atual: {current.stage}"),
                class_="eta-heading",
            ),
            ui.div(
                _metric(
                    "Tempo gasto",
                    format_duration(snapshot.elapsed_seconds),
                    "Desde o inicio da preparacao.",
                ),
                _metric(
                    "Restante da etapa",
                    format_duration(snapshot.stage_remaining_seconds),
                    current.stage,
                ),
                _metric(
                    "Restante total",
                    format_duration(snapshot.total_remaining_seconds),
                    estimate_detail,
                ),
                class_="metric-grid eta-metric-grid",
            ),
            class_="eta-panel",
        )

    @render.ui
    def queue_table() -> Any:
        req(input.main_nav() == "queue")

        jobs: tuple[QueueJob, ...] = queue_state.get()
        if not jobs:
            return ui.div(
                ui.tags.table(
                    ui.tags.thead(
                        ui.tags.tr(
                            ui.tags.th("Nome do Arquivo"),
                            ui.tags.th("Projeto"),
                            ui.tags.th("Status"),
                            ui.tags.th("Tempo de Execucao"),
                        )
                    ),
                    ui.tags.tbody(
                        ui.tags.tr(
                            ui.tags.td("-"),
                            ui.tags.td("Nenhum item adicionado"),
                            ui.tags.td(QueueStatus.PENDING.value),
                            ui.tags.td("-"),
                        )
                    ),
                    class_="queue-table",
                ),
                class_="queue-table-wrap",
            )

        rows = []
        now = perf_counter()
        for job in jobs:
            elapsed = job.elapsed_seconds
            if job.status is QueueStatus.RUNNING and job.started_at is not None:
                elapsed = max(now - job.started_at, 0.0)
            rows.append(
                ui.tags.tr(
                    ui.tags.td(
                        ui.input_checkbox(
                            f"queue_select_{job.id}",
                            ui.span(f"Selecionar {job.project}", class_="sr-only"),
                            value=job.id in selected_job_ids.get(),
                        ),
                        class_="queue-select-cell",
                    ),
                    ui.tags.td(job.file_name),
                    ui.tags.td(job.project),
                    ui.tags.td(job.status.value),
                    ui.tags.td("-" if elapsed is None else f"{elapsed:.1f} s"),
                    class_="queue-row-selected" if job.id in selected_job_ids.get() else "",
                )
            )
        return ui.div(
            ui.tags.table(
                ui.tags.thead(
                    ui.tags.tr(
                        ui.tags.th(
                            ui.input_checkbox(
                                "queue_select_all",
                                ui.span("Selecionar todos", class_="sr-only"),
                                value=False,
                            ),
                            class_="queue-select-cell",
                        ),
                        ui.tags.th("Nome do Arquivo"),
                        ui.tags.th("Projeto"),
                        ui.tags.th("Status"),
                        ui.tags.th("Tempo de Execucao"),
                    )
                ),
                ui.tags.tbody(*rows),
                class_="queue-table",
            ),
            class_="queue-table-wrap",
        )

    @reactive.effect
    @reactive.event(input.queue_select_all)
    def _queue_select_all_changed() -> None:
        jobs: tuple[QueueJob, ...] = queue_state.get()
        if not jobs:
            return
        checked = bool(input.queue_select_all())
        for job in jobs:
            ui.update_checkbox(f"queue_select_{job.id}", value=checked, session=session)

    @reactive.effect
    def _queue_checkbox_selected() -> None:
        jobs: tuple[QueueJob, ...] = queue_state.get()
        selected = []
        for job in jobs:
            try:
                checked = bool(input[f"queue_select_{job.id}"]())
            except Exception:
                checked = False
            if checked:
                selected.append(job)
        selected_ids = tuple(job.id for job in selected)
        selected_job_ids.set(selected_ids)
        if selected:
            _select_queue_job(selected[0])
        else:
            selected_job_id.set(None)
            result_value.set(None)

    @render.ui
    def queue_selection_summary() -> Any:
        selected_jobs = _selected_queue_jobs()
        if not selected_jobs:
            return ui.div(
                ui.strong("Nenhum item selecionado"),
                ui.span("A fila sera preenchida a partir da pagina Configurar."),
                class_="queue-selection",
            )
        if len(selected_jobs) > 1:
            counts = {
                status: sum(job.status is status for job in selected_jobs)
                for status in QueueStatus
            }
            ready = len(_selected_completed_jobs())
            return ui.div(
                ui.strong(f"{len(selected_jobs)} itens selecionados"),
                ui.span(
                    f"{ready} concluidos para baixar; "
                    f"{counts[QueueStatus.PENDING]} pendentes; "
                    f"{counts[QueueStatus.RUNNING]} em execucao; "
                    f"{counts[QueueStatus.ERROR]} com erro."
                ),
                class_="queue-selection",
            )
        selected = selected_jobs[0]
        detail = selected.message or selected.stage
        percent = max(0, min(int(selected.progress_percent), 100))
        return ui.div(
            ui.strong(f"{selected.project} - {selected.status.value}"),
            ui.div(
                ui.div(
                    class_="queue-progress-fill",
                    style=f"width: {percent}%",
                ),
                class_="queue-progress-track",
                role="progressbar",
                **{
                    "aria-valuemin": "0",
                    "aria-valuemax": "100",
                    "aria-valuenow": str(percent),
                    "aria-label": "Progresso do item selecionado",
                },
            ),
            ui.span(f"{percent}% | {detail}"),
            class_="queue-selection",
        )

    @render.ui
    def queue_selected_actions() -> Any:
        selected_jobs = _selected_queue_jobs()
        if not selected_jobs:
            return None
        ready_count = len(_selected_completed_jobs())
        actions = []
        if ready_count:
            actions.append(
                ui.download_button(
                    "download_selected_packages",
                    f"Baixar selecionados ({ready_count})",
                    class_="btn queue-result-action queue-download-action",
                )
            )
        actions.append(
            ui.input_action_button(
                "remove_selected_jobs",
                f"Remover selecionados ({len(selected_jobs)})",
                class_="btn queue-result-action queue-remove-action",
            )
        )
        if len(selected_jobs) == 1 and selected_jobs[0].result is not None:
            actions.insert(
                0,
                ui.input_action_button(
                    "open_selected_result",
                    "Abrir resultado selecionado",
                    class_="btn queue-result-action",
                ),
            )
        return ui.div(
            *actions,
            class_="queue-actions",
        )

    @reactive.effect
    @reactive.event(input.open_selected_result)
    def _open_selected_result() -> None:
        selected = _visible_queue_job(selected_job_id.get())
        if selected is None or selected.result is None:
            return
        result_value.set(selected.result)
        ui.update_navset("main_nav", selected="results", session=session)

    @reactive.effect
    @reactive.event(input.remove_selected_jobs)
    def _remove_selected_jobs() -> None:
        ids = set(selected_job_ids.get())
        if not ids:
            return
        updated_jobs, removed, kept_running = remove_queue_jobs(
            queue_state.get(),
            ids,
            active_job_id.get(),
        )
        queue_state.set(updated_jobs)
        remaining_selected = tuple(
            identifier for identifier in selected_job_ids.get()
            if any(job.id == identifier for job in updated_jobs)
        )
        selected_job_ids.set(remaining_selected)
        if selected_job_id.get() in ids and selected_job_id.get() not in remaining_selected:
            if remaining_selected:
                _select_queue_job(next(job for job in updated_jobs if job.id == remaining_selected[0]))
            else:
                selected_job_id.set(None)
                result_value.set(None)
        if removed or kept_running:
            message = f"{removed} item(ns) removido(s)."
            if kept_running:
                message += f" {kept_running} em execucao mantido(s)."
            ui.notification_show(message, type="message", duration=6, session=session)

    @render.download(
        filename="pacotes_krigagem_selecionados.zip",
        media_type="application/zip",
    )
    def download_selected_packages() -> str:
        selected = _selected_completed_jobs()
        req(selected)
        return str(package_selected_queue_results(selected, session_root / "queue_downloads"))

    @render.ui
    def results_header() -> Any:
        result: AutomaticFlowResult | None = result_value.get()
        if result is None:
            selected = _visible_queue_job(selected_job_id.get())
            if selected is not None:
                return ui.div(
                    _eyebrow("RESULTADOS"),
                    ui.h1("Resultado ainda nao disponivel"),
                    ui.p(f"{selected.project}: {selected.status.value}."),
                    ui.input_action_button(
                        "return_to_queue", "Voltar para a fila", class_="btn secondary-action"
                    ),
                    class_="empty-results",
                )
            return ui.div(
                _eyebrow("RESULTADOS"),
                ui.h1("Nenhuma execucao nesta sessao"),
                ui.p("Configure os dados e execute a krigagem para visualizar a entrega."),
                ui.input_action_button(
                    "return_to_config", "Ir para configuracao", class_="btn secondary-action"
                ),
                class_="empty-results",
            )
        state = "success" if result.success else "error"
        return ui.div(
            ui.div(
                _eyebrow("ENTREGA CONCLUIDA" if result.success else "EXECUCAO INTERROMPIDA"),
                ui.h1("Krigagem pronta para revisao" if result.success else "Revise a etapa bloqueada"),
                ui.p(
                    "Os produtos finais e a auditoria foram organizados em um unico pacote."
                    if result.success
                    else f"{result.failure_stage}: {result.error}"
                ),
            ),
            ui.span("APROVADO" if result.success else "BLOQUEADO", class_=f"result-stamp result-stamp-{state}"),
            class_="results-hero reveal reveal-1",
        )

    @reactive.effect
    @reactive.event(input.return_to_config)
    def _return_to_config() -> None:
        ui.update_navset("main_nav", selected="configure", session=session)

    @reactive.effect
    @reactive.event(input.return_to_queue)
    def _return_to_queue() -> None:
        ui.update_navset("main_nav", selected="queue", session=session)

    @render.ui
    def result_metrics() -> Any:
        result: AutomaticFlowResult | None = result_value.get()
        if result is None or not result.success:
            return None
        return ui.div(
            _metric("Modelo", result.artifacts["model"], "melhor ajuste ponderado"),
            _metric("Transformacao", result.artifacts["transformation"], "escala de modelagem"),
            _metric("Cobertura", f"{result.artifacts['coverage']:.1f}%", "validacao cruzada"),
            _metric("Celulas", f"{result.artifacts['estimated_cells']:,}", "estimadas no raster"),
            class_="metric-grid reveal reveal-2",
        )

    @render.ui
    def raster_preview() -> Any:
        result: AutomaticFlowResult | None = result_value.get()
        if result is None or not result.success:
            return ui.p("A previa sera exibida apos uma execucao concluida.", class_="empty-copy")
        source = result.artifacts.get("prediction_preview")
        if not source:
            return ui.p("A previa nao esta disponivel para este item.", class_="empty-copy")
        return ui.div(
            ui.img(src=source, alt="Previa da superficie interpolada", class_="raster-image"),
            ui.div(
                ui.span("Menor", class_="legend-label"),
                ui.span(class_="raster-legend"),
                ui.span("Maior", class_="legend-label"),
                class_="preview-legend",
            ),
            class_="raster-preview",
        )

    @render.data_frame
    def model_comparison() -> render.DataGrid:
        req(input.main_nav() == "results")
        import pandas as pd

        result: AutomaticFlowResult | None = result_value.get()
        if result is None or not result.success:
            frame = pd.DataFrame({"Situacao": ["Aguardando execucao concluida."]})
        else:
            frame = result.artifacts["model_comparison"].copy()
            columns = [
                column for column in (
                    "ranking", "model", "cv_rmse", "cv_mae", "cv_me", "cv_r2",
                    "cv_coverage_pct", "nugget", "sill", "range", "fit_ranking",
                    "normalized_sse", "nugget_sill_ratio", "recomendado",
                ) if column in frame
            ]
            frame = frame[columns]
        return render.DataGrid(frame, width="100%", height="310px", summary=False)

    @render.data_frame
    def decision_table() -> render.DataGrid:
        req(input.main_nav() == "results")
        import pandas as pd

        result: AutomaticFlowResult | None = result_value.get()
        frame = (
            pd.DataFrame({"Situacao": ["Aguardando execucao."]})
            if result is None
            else result.decisions[["etapa", "decisao", "valor", "justificativa"]]
        )
        return render.DataGrid(frame, width="100%", height="330px", summary=False)

    @render.ui
    def download_actions() -> Any:
        result: AutomaticFlowResult | None = result_value.get()
        if result is None or not result.success or result.package is None:
            return ui.div(
                ui.p("O download sera liberado quando o pacote for validado."),
                class_="download-placeholder",
            )
        return ui.div(
            ui.download_button(
                "download_package",
                "Baixar pacote completo",
                class_="btn download-button",
            ),
            ui.div(
                ui.strong(result.package.zip_path.name),
                ui.span(f"{result.package.zip_path.stat().st_size / 1024**2:.2f} MB"),
                class_="package-meta",
            ),
            ui.p("Integridade conferida pelo MANIFESTO.csv antes da liberacao."),
            class_="download-ready",
        )

    @render.download(
        filename=lambda: (
            result_value.get().package.zip_path.name
            if result_value.get() is not None and result_value.get().package is not None
            else "pacote_krigagem.zip"
        ),
        media_type="application/zip",
    )
    def download_package() -> str:
        result: AutomaticFlowResult | None = result_value.get()
        req(result is not None and result.package is not None)
        return str(result.package.zip_path)


app = App(app_ui, server, static_assets=APP_ROOT / "www")
