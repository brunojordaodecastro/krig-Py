from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Callable

import pandas as pd

from krigagem.workflow.stages import STAGES


@dataclass(frozen=True, slots=True)
class WorkflowEvent:
    stage: str
    status: str
    stage_number: int
    total_stages: int
    message: str
    stage_progress: float | None = None

    @property
    def overall_percent(self) -> int:
        if self.status in {"concluido", "nao aplicavel"}:
            fraction = 1.0
        elif self.status == "executando" and self.stage_progress is not None:
            fraction = min(max(float(self.stage_progress), 0.0), 1.0)
        else:
            fraction = 0.0
        return round(((self.stage_number - 1 + fraction) / self.total_stages) * 100)


ProgressCallback = Callable[[WorkflowEvent], None]


def new_status_frame(stages: tuple[str, ...] = STAGES) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "etapa": stages,
            "status": "pendente",
            "tempo_segundos": float("nan"),
            "memoria_mb": float("nan"),
            "mensagem": "",
        }
    )


class WorkflowStageTracker:
    def __init__(
        self,
        status: pd.DataFrame,
        callback: ProgressCallback | None = None,
        stages: tuple[str, ...] = STAGES,
    ) -> None:
        self.status = status
        self.callback = callback
        self.stages = stages
        self.current_stage = stages[0]
        self._started: dict[str, float] = {}
        self._progress: dict[str, float] = {}

    def state(self, stage: str) -> str:
        return str(self.status.loc[self.status["etapa"] == stage, "status"].iloc[0])

    def message(self, stage: str) -> str:
        return str(self.status.loc[self.status["etapa"] == stage, "mensagem"].iloc[0])

    def update(self, stage: str, state: str, message: str, elapsed: float | None = None) -> None:
        index = self.status.index[self.status["etapa"] == stage][0]
        self.status.loc[index, ["status", "mensagem"]] = [state, message]
        if elapsed is not None:
            self.status.loc[index, "tempo_segundos"] = elapsed

    def notify(
        self,
        stage: str,
        state: str,
        message: str,
        stage_progress: float | None = None,
    ) -> None:
        if stage_progress is not None:
            self._progress[stage] = stage_progress
        elif state == "executando":
            stage_progress = self._progress.get(stage)
        if self.callback is not None:
            self.callback(
                WorkflowEvent(
                    stage,
                    state,
                    self.stages.index(stage) + 1,
                    len(self.stages),
                    message,
                    stage_progress,
                )
            )

    def begin(self, stage: str, message: str, stage_progress: float | None = None) -> None:
        if self.current_stage != stage and self.state(self.current_stage) == "executando":
            self.complete(self.current_stage, self.message(self.current_stage))
        self.current_stage = stage
        self._started.setdefault(stage, perf_counter())
        self.update(stage, "executando", message)
        self.notify(stage, "executando", message, stage_progress)

    def complete(self, stage: str, message: str) -> None:
        elapsed = perf_counter() - self._started.get(stage, perf_counter())
        self.update(stage, "concluido", message, elapsed)
        self.notify(stage, "concluido", message)

    def skip(self, stage: str, message: str) -> None:
        self.update(stage, "nao aplicavel", message, 0.0)
        self.notify(stage, "nao aplicavel", message)

    def update_current(self, message: str) -> None:
        self.update(self.current_stage, "executando", message)
        self.notify(self.current_stage, "executando", message)

    def complete_current(self, message: str) -> None:
        self.complete(self.current_stage, message)

    def fail_current(self, message: str) -> None:
        elapsed = perf_counter() - self._started.get(self.current_stage, perf_counter())
        self.update(self.current_stage, "erro", message, elapsed)
        self.notify(self.current_stage, "erro", message)
