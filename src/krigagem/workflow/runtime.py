from __future__ import annotations

from threading import Lock, Thread


_warmup_lock = Lock()
_warmup_started = False


def _load_engine() -> None:
    from krigagem.workflow.lab_engine import run_lab_engine

    # Resolving the symbol is enough to populate Python's module cache.
    _ = run_lab_engine


def start_engine_warmup() -> None:
    global _warmup_started
    with _warmup_lock:
        if _warmup_started:
            return
        _warmup_started = True
    Thread(
        target=_load_engine,
        name="krigagem-engine-warmup",
        daemon=True,
    ).start()
