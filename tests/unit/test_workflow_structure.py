from krigagem.workflow import run_automatic_flow
from krigagem.workflow.automatic import run_automatic_flow as active_flow
from krigagem.workflow.pipeline_automatic import run_automatic_flow as compatible_flow
from krigagem.workflow.progress import WorkflowStageTracker, new_status_frame
from krigagem.workflow import runtime


def test_public_and_compatible_workflow_names_use_the_active_flow() -> None:
    assert run_automatic_flow is active_flow
    assert compatible_flow is active_flow


def test_stage_tracker_preserves_stage_order_and_partial_progress() -> None:
    events = []
    tracker = WorkflowStageTracker(new_status_frame(), events.append)

    tracker.begin("Preparacao", "inicio")
    tracker.complete("Preparacao", "fim")
    tracker.begin("Diagnostico", "inicio")
    tracker.begin("Krigagem", "10 de 20", 0.5)
    tracker.update_current("gravando")

    assert [event.overall_percent for event in events] == sorted(event.overall_percent for event in events)
    assert events[-1].stage_progress == 0.5
    assert tracker.state("Diagnostico") == "concluido"
    assert tracker.state("Krigagem") == "executando"


def test_engine_warmup_starts_only_one_daemon_thread(monkeypatch) -> None:
    threads = []

    class FakeThread:
        def __init__(self, **kwargs):
            threads.append(kwargs)

        def start(self) -> None:
            return None

    monkeypatch.setattr(runtime, "_warmup_started", False)
    monkeypatch.setattr(runtime, "Thread", FakeThread)

    runtime.start_engine_warmup()
    runtime.start_engine_warmup()

    assert len(threads) == 1
    assert threads[0]["daemon"] is True
