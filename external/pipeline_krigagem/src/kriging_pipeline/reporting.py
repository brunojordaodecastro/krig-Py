from __future__ import annotations

from pathlib import Path
from typing import Any


def _fallback_markdown(context: dict[str, Any]) -> str:
    validation = context["validation"]
    diagnostics = context["diagnostics"]
    variogram = context["variogram"]
    cross_validation = context["cross_validation"]
    kriging = context["kriging"]
    output_exports = context.get("exports", {})

    lines = [
        "# Relatorio Metodologico de Krigagem",
        "",
        "## Identificacao da execucao",
        "",
        f"- `run_id`: `{context['run_id']}`",
        f"- camada de entrada: `{context['input_path']}`",
        f"- layer: `{context['layer'] or 'default'}`",
        f"- variavel: `{context['value_field']}`",
        f"- CRS metrico adotado: `{context['target_crs']}`",
        "",
        "## Validacao dos dados",
        "",
        f"- amostras: `{validation['sample_count']}`",
        f"- erros: `{len(validation['errors'])}`",
        f"- avisos: `{len(validation['warnings'])}`",
        f"- outliers marcados: `{context.get('outlier_count', 0)}`",
        "",
        "## Diagnostico estatistico inicial",
        "",
        f"- media: `{diagnostics['mean']}`",
        f"- mediana: `{diagnostics['median']}`",
        f"- desvio padrao: `{diagnostics['std']}`",
        f"- minimo: `{diagnostics['min']}`",
        f"- maximo: `{diagnostics['max']}`",
        f"- assimetria: `{diagnostics['skewness']}`",
        "",
        "## Semivariograma e modelo teorico",
        "",
        f"- status: `{variogram['status']}`",
        f"- melhor modelo: `{variogram.get('best_model', 'n/a')}`",
        f"- nugget: `{variogram.get('best_params', {}).get('nugget')}`",
        f"- patamar total: `{variogram.get('best_params', {}).get('sill')}`",
        f"- patamar parcial: `{None if variogram.get('best_params', {}).get('sill') is None or variogram.get('best_params', {}).get('nugget') is None else variogram.get('best_params', {}).get('sill') - variogram.get('best_params', {}).get('nugget')}`",
        f"- alcance: `{variogram.get('best_params', {}).get('range')}`",
        f"- razao nugget/patamar: `{variogram.get('fit_metrics', {}).get('nugget_sill_ratio')}`",
        f"- alvo nugget/patamar: `{variogram.get('fit_metrics', {}).get('target_nugget_sill_ratio')}`",
        f"- faixa aceitavel nugget/patamar: `{variogram.get('fit_metrics', {}).get('nugget_sill_ratio_min')}` a `{variogram.get('fit_metrics', {}).get('nugget_sill_ratio_max')}`",
        f"- dentro da faixa aceitavel: `{variogram.get('fit_metrics', {}).get('nugget_sill_ratio_within_bounds')}`",
        f"- penalizacao ao ideal: `{variogram.get('fit_metrics', {}).get('ideal_penalty')}`",
        f"- penalizacao fora da faixa: `{variogram.get('fit_metrics', {}).get('bounds_penalty')}`",
        "",
        "## Validacao cruzada",
        "",
        f"- metodo: `{cross_validation.get('method')}`",
        f"- folds espaciais: `{cross_validation.get('folds')}`",
        f"- semente: `{cross_validation.get('seed')}`",
        f"- modelo recomendado: `{cross_validation.get('best_model')}`",
        f"- cobertura: `{cross_validation.get('coverage_pct')}`",
        f"- MAE: `{cross_validation.get('mae')}`",
        f"- RMSE: `{cross_validation.get('rmse')}`",
        f"- ME: `{cross_validation.get('me')}`",
        f"- RMSSE: `{cross_validation.get('rmsse')}`",
        "",
        "## Krigagem ordinaria",
        "",
        f"- pontos da grade estimados: `{kriging.get('estimated_points')}`",
        f"- previsao minima: `{kriging.get('prediction_min')}`",
        f"- previsao maxima: `{kriging.get('prediction_max')}`",
        f"- variancia minima: `{kriging.get('variance_min')}`",
        f"- variancia maxima: `{kriging.get('variance_max')}`",
        "",
        "## Exportacoes",
        "",
    ]

    for key, value in output_exports.items():
        lines.append(f"- {key}: `{value}`")

    return "\n".join(lines) + "\n"


def render_markdown_report(template_dir: Path, template_name: str, context: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from jinja2 import Environment, FileSystemLoader, select_autoescape
    except ImportError:
        output_path.write_text(_fallback_markdown(context), encoding="utf-8")
        return

    environment = Environment(
        loader=FileSystemLoader(str(template_dir)),
        autoescape=select_autoescape(enabled_extensions=(), default=False),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    template = environment.get_template(template_name)
    rendered = template.render(**context)
    output_path.write_text(rendered, encoding="utf-8")
