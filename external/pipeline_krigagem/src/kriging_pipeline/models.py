from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class InputConfig:
    path: Path
    value_field: str
    layer: str | None = None
    id_field: str | None = None
    crs_override: str | None = None


@dataclass(slots=True)
class RunDirectories:
    root: Path
    inputs: Path
    interim: Path
    outputs: Path
    figures: Path
    reports: Path
    manifests: Path
    logs: Path

    def values(self) -> list[Path]:
        return [self.root, self.inputs, self.interim, self.outputs, self.figures, self.reports, self.manifests, self.logs]


@dataclass(slots=True)
class RunContext:
    run_id: str
    input: InputConfig
    directories: RunDirectories
    config: dict[str, Any]
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ArtifactRecord:
    stage: str
    name: str
    path: Path
    kind: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class StageResult:
    stage: str
    status: str = "pending"
    metrics: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    artifacts: list[ArtifactRecord] = field(default_factory=list)
