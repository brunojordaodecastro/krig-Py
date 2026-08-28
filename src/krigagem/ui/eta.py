from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from typing import Any

from krigagem.workflow.stages import STAGES


DEFAULT_TOTAL_SECONDS = 30 * 60.0
OBSERVATION_WEIGHT = 0.20
MIN_STAGE_PROGRESS = 0.02

# Proporcoes calibradas pelo perfil observado do fluxo. A krigagem em blocos domina
# o custo, enquanto as etapas de entrega preservam uma reserva pequena e explicita.
STAGE_WEIGHTS: dict[str, float] = {
    "Preparacao": 0.010,
    "Diagnostico": 0.030,
    "Moran": 0.005,
    "Semivariograma": 0.020,
    "Ajustes": 0.040,
    "Validacao cruzada": 0.100,
    "Krigagem": 0.750,
    "Escala original": 0.005,
    "Residuos": 0.005,
    "Raster e mascara": 0.010,
    "Consolidacao": 0.005,
    "Relatorio": 0.010,
    "Pacote final": 0.010,
}

if tuple(STAGE_WEIGHTS) != STAGES or not isfinite(sum(STAGE_WEIGHTS.values())):
    raise RuntimeError("Os pesos do ETA devem acompanhar as 13 etapas do fluxo.")
if abs(sum(STAGE_WEIGHTS.values()) - 1.0) > 1e-9:
    raise RuntimeError("Os pesos do ETA devem somar 1.")


def _bounded_progress(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not isfinite(number):
        return None
    return min(max(number, 0.0), 1.0)


def _append_once(values: tuple[str, ...], stage: str) -> tuple[str, ...]:
    return values if stage in values else (*values, stage)


@dataclass(frozen=True, slots=True)
class EtaSnapshot:
    elapsed_seconds: float
    stage_remaining_seconds: float | None
    total_remaining_seconds: float
    initial_estimate: bool


@dataclass(frozen=True, slots=True)
class EtaState:
    started_at: float | None = None
    stage: str | None = None
    stage_status: str = "pendente"
    stage_started_at: float | None = None
    stage_progress: float | None = None
    completed_stages: tuple[str, ...] = ()
    skipped_stages: tuple[str, ...] = ()
    estimated_total_seconds: float = DEFAULT_TOTAL_SECONDS
    estimated_stage_seconds: float | None = None
    observed_weight: float = 0.0

    def start(self, now: float, stage: str = STAGES[0]) -> EtaState:
        return replace(
            self,
            started_at=now,
            stage=stage,
            stage_status="executando",
            stage_started_at=now,
            stage_progress=None,
            estimated_total_seconds=DEFAULT_TOTAL_SECONDS,
            estimated_stage_seconds=DEFAULT_TOTAL_SECONDS * STAGE_WEIGHTS[stage],
            observed_weight=0.0,
        )

    def update(self, event: Any, now: float) -> EtaState:
        state = self if self.started_at is not None else self.start(now)
        stage = str(event.stage)
        if stage not in STAGE_WEIGHTS:
            return state

        status = str(event.status)
        changed_stage = stage != state.stage
        stage_started_at = now if changed_stage or state.stage_started_at is None else state.stage_started_at
        progress = _bounded_progress(getattr(event, "stage_progress", None))
        completed = state.completed_stages
        skipped = state.skipped_stages

        if status == "concluido":
            completed = _append_once(completed, stage)
            progress = 1.0
        elif status == "nao aplicavel":
            skipped = _append_once(skipped, stage)
            progress = None

        elapsed = max(now - state.started_at, 0.0)
        completed_weight = sum(
            STAGE_WEIGHTS[name] for name in completed if name not in skipped
        )
        active_progress = (
            progress
            if status == "executando" and stage not in completed and progress is not None
            else 0.0
        )
        observed_weight = completed_weight + STAGE_WEIGHTS[stage] * active_progress
        available_weight = 1.0 - sum(STAGE_WEIGHTS[name] for name in skipped)
        remaining_weight = max(available_weight - observed_weight, 0.0)

        if observed_weight > 0.0:
            observed_rate = elapsed / observed_weight
            confidence = min(observed_weight / OBSERVATION_WEIGHT, 1.0)
            seconds_per_weight = (
                DEFAULT_TOTAL_SECONDS * (1.0 - confidence)
                + observed_rate * confidence
            )
        else:
            seconds_per_weight = DEFAULT_TOTAL_SECONDS

        estimated_total = elapsed + seconds_per_weight * remaining_weight
        stage_elapsed = max(now - stage_started_at, 0.0)
        estimated_stage = seconds_per_weight * STAGE_WEIGHTS[stage]
        if status == "executando" and progress is not None and progress >= MIN_STAGE_PROGRESS:
            progress_projection = stage_elapsed / progress
            confidence = min(progress / 0.20, 1.0)
            estimated_stage = (
                estimated_stage * (1.0 - confidence)
                + progress_projection * confidence
            )
        elif status in {"concluido", "nao aplicavel"}:
            estimated_stage = stage_elapsed

        return replace(
            state,
            stage=stage,
            stage_status=status,
            stage_started_at=stage_started_at,
            stage_progress=progress,
            completed_stages=completed,
            skipped_stages=skipped,
            estimated_total_seconds=max(estimated_total, elapsed),
            estimated_stage_seconds=max(estimated_stage, stage_elapsed),
            observed_weight=observed_weight,
        )

    def snapshot(self, now: float) -> EtaSnapshot:
        if self.started_at is None:
            return EtaSnapshot(0.0, None, DEFAULT_TOTAL_SECONDS, True)
        elapsed = max(now - self.started_at, 0.0)
        stage_remaining: float | None = None
        if (
            self.stage_status == "executando"
            and self.stage_started_at is not None
            and self.estimated_stage_seconds is not None
        ):
            stage_elapsed = max(now - self.stage_started_at, 0.0)
            stage_remaining = max(self.estimated_stage_seconds - stage_elapsed, 0.0)
        total_remaining = max(self.estimated_total_seconds - elapsed, 0.0)
        if stage_remaining is not None:
            total_remaining = max(total_remaining, stage_remaining)
        return EtaSnapshot(
            elapsed,
            stage_remaining,
            total_remaining,
            self.observed_weight < MIN_STAGE_PROGRESS,
        )


def format_duration(seconds: float | None) -> str:
    if seconds is None or not isfinite(seconds):
        return "--:--:--"
    total = max(int(round(seconds)), 0)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"
