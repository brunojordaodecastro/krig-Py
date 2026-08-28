"""Compatibilidade para o antigo nome do orquestrador ativo."""

from krigagem.workflow.automatic import (
    AutomaticFlowInput,
    AutomaticFlowResult,
    WorkflowEvent,
    run_automatic_flow,
)

__all__ = [
    "AutomaticFlowInput",
    "AutomaticFlowResult",
    "WorkflowEvent",
    "run_automatic_flow",
]
