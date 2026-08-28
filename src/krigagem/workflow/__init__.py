from __future__ import annotations

from typing import Any

__all__ = [
    "AutomaticFlowInput",
    "AutomaticFlowResult",
    "WorkflowEvent",
    "run_automatic_flow",
]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(name)
    from krigagem.workflow.automatic import (
        AutomaticFlowInput,
        AutomaticFlowResult,
        WorkflowEvent,
        run_automatic_flow,
    )

    return {
        "AutomaticFlowInput": AutomaticFlowInput,
        "AutomaticFlowResult": AutomaticFlowResult,
        "WorkflowEvent": WorkflowEvent,
        "run_automatic_flow": run_automatic_flow,
    }[name]
