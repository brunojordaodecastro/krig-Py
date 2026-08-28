"""Fases executaveis do pipeline, na mesma ordem do fluxo auditado."""

from .diagnostic import run_diagnostic_stage
from .interpolation import run_interpolation_stage
from .modeling import run_modeling_stage
from .output import render_report_stage, write_output_stage
from .preparation import run_preparation_stage
from .results import DiagnosticResult, InterpolationResult, ModelingResult, OutputResult, PreparationResult

__all__ = [
    "DiagnosticResult",
    "InterpolationResult",
    "ModelingResult",
    "OutputResult",
    "PreparationResult",
    "render_report_stage",
    "run_diagnostic_stage",
    "run_interpolation_stage",
    "run_modeling_stage",
    "run_preparation_stage",
    "write_output_stage",
]
