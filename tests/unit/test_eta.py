from types import SimpleNamespace

import pytest

from krigagem.ui.eta import (
    DEFAULT_TOTAL_SECONDS,
    STAGE_WEIGHTS,
    EtaState,
    format_duration,
)
from krigagem.workflow.progress import STAGES


def _event(stage: str, status: str, progress: float | None = None) -> SimpleNamespace:
    return SimpleNamespace(stage=stage, status=status, stage_progress=progress)


def test_eta_weights_cover_the_workflow_and_sum_to_one() -> None:
    assert tuple(STAGE_WEIGHTS) == STAGES
    assert sum(STAGE_WEIGHTS.values()) == pytest.approx(1.0)
    assert STAGE_WEIGHTS["Krigagem"] == max(STAGE_WEIGHTS.values())


def test_eta_uses_fixed_estimate_until_measured_progress_exists() -> None:
    eta = EtaState().start(100.0)
    snapshot = eta.snapshot(105.0)

    assert snapshot.elapsed_seconds == 5.0
    assert snapshot.stage_remaining_seconds == pytest.approx(13.0)
    assert snapshot.total_remaining_seconds == pytest.approx(DEFAULT_TOTAL_SECONDS - 5.0)
    assert snapshot.initial_estimate


def test_eta_recalibrates_from_completed_weight_and_stage_progress() -> None:
    eta = EtaState().start(0.0)
    eta = eta.update(_event("Preparacao", "concluido"), 18.0)
    eta = eta.update(_event("Krigagem", "executando", 0.0), 20.0)
    eta = eta.update(_event("Krigagem", "executando", 0.25), 120.0)

    at_event = eta.snapshot(120.0)
    one_second_later = eta.snapshot(121.0)

    assert not at_event.initial_estimate
    assert at_event.stage_remaining_seconds == pytest.approx(300.0)
    assert one_second_later.stage_remaining_seconds == pytest.approx(299.0)
    assert one_second_later.total_remaining_seconds < at_event.total_remaining_seconds


def test_eta_does_not_charge_skipped_stage_as_observed_work() -> None:
    eta = EtaState().start(0.0)
    eta = eta.update(_event("Moran", "nao aplicavel"), 2.0)

    assert eta.skipped_stages == ("Moran",)
    assert eta.observed_weight == 0.0
    assert eta.snapshot(2.0).initial_estimate


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0, "00:00:00"), (65, "00:01:05"), (3661, "01:01:01"), (None, "--:--:--")],
)
def test_format_duration(seconds: float | None, expected: str) -> None:
    assert format_duration(seconds) == expected
