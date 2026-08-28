from __future__ import annotations

from dataclasses import asdict, dataclass

import psutil


GIB = 1024**3


@dataclass(frozen=True, slots=True)
class HardwareSnapshot:
    physical_cores: int
    logical_cores: int
    available_memory_bytes: int


@dataclass(frozen=True, slots=True)
class HardwareProfile:
    name: str
    physical_cores: int
    logical_cores: int
    available_memory_bytes: int
    workers: int
    block_size: int
    adaptive: bool

    def as_dict(self) -> dict[str, int | str | bool | float]:
        values = asdict(self)
        values["available_memory_gib"] = round(self.available_memory_bytes / GIB, 2)
        return values


def read_hardware_snapshot() -> HardwareSnapshot:
    logical = max(int(psutil.cpu_count(logical=True) or 1), 1)
    physical = max(int(psutil.cpu_count(logical=False) or logical), 1)
    available = max(int(psutil.virtual_memory().available), 1)
    return HardwareSnapshot(physical, logical, available)


def _profile_name(snapshot: HardwareSnapshot) -> str:
    available_gib = snapshot.available_memory_bytes / GIB
    if snapshot.physical_cores <= 2 or available_gib < 4:
        return "basico"
    if snapshot.physical_cores >= 8 and available_gib >= 16:
        return "avancado"
    return "intermediario"


def select_hardware_profile(
    base_block_size: int,
    max_points: int,
    max_workers: int,
    *,
    adaptive: bool = True,
    snapshot: HardwareSnapshot | None = None,
) -> HardwareProfile:
    if base_block_size <= 0 or max_points <= 0 or max_workers <= 0:
        raise ValueError("Bloco, vizinhos e workers devem ser inteiros positivos.")

    current = snapshot or read_hardware_snapshot()
    name = _profile_name(current)
    if not adaptive:
        workers = 1
        block_size = base_block_size
    else:
        worker_limit = {"basico": 1, "intermediario": 4, "avancado": 8}[name]
        workers = max(1, min(current.physical_cores, max_workers, worker_limit))
        block_multiplier = {"basico": 1, "intermediario": 2, "avancado": 4}[name]
        target_block_size = base_block_size * block_multiplier

        # Conservative peak estimate for the batched covariance and solve arrays.
        bytes_per_cell = 8 * (7 * max_points**2 + 12 * max_points + 1)
        memory_budget = int(current.available_memory_bytes * 0.20)
        memory_limited_block = max(memory_budget // (workers * bytes_per_cell), 100)
        block_size = max(100, min(target_block_size, memory_limited_block))

    return HardwareProfile(
        name=name,
        physical_cores=current.physical_cores,
        logical_cores=current.logical_cores,
        available_memory_bytes=current.available_memory_bytes,
        workers=workers,
        block_size=int(block_size),
        adaptive=adaptive,
    )
