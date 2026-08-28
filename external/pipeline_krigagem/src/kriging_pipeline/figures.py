from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np


def _scale_points(
    xs: np.ndarray,
    ys: np.ndarray,
    width: int,
    height: int,
    padding: int,
    x_bounds: tuple[float, float] | None = None,
    y_bounds: tuple[float, float] | None = None,
) -> list[tuple[float, float]]:
    min_x, max_x = x_bounds or (float(np.nanmin(xs)), float(np.nanmax(xs)))
    min_y, max_y = y_bounds or (float(np.nanmin(ys)), float(np.nanmax(ys)))

    span_x = max(max_x - min_x, 1e-9)
    span_y = max(max_y - min_y, 1e-9)

    scaled: list[tuple[float, float]] = []
    for x, y in zip(xs, ys):
        sx = padding + ((float(x) - min_x) / span_x) * (width - 2 * padding)
        sy = height - padding - ((float(y) - min_y) / span_y) * (height - 2 * padding)
        scaled.append((sx, sy))
    return scaled


def _svg_wrapper(width: int, height: int, title: str, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        f'<rect width="100%" height="100%" fill="#fcfcf8" />'
        f'<text x="24" y="28" font-size="18" font-family="Segoe UI, Arial, sans-serif" fill="#1f2937">{title}</text>'
        f"{body}</svg>"
    )


def write_semivariogram_svg(
    path: Path,
    bin_centers: Iterable[float],
    gamma_exp: Iterable[float],
    gamma_fit: Iterable[float],
    model_name: str,
    *,
    fit_distances: Iterable[float] | None = None,
    pairs_per_bin: Iterable[int] | None = None,
) -> None:
    xs = np.asarray(list(bin_centers), dtype=float)
    exp = np.asarray(list(gamma_exp), dtype=float)
    fit = np.asarray(list(gamma_fit), dtype=float)
    fit_xs = xs if fit_distances is None else np.asarray(list(fit_distances), dtype=float)
    pairs = None if pairs_per_bin is None else np.asarray(list(pairs_per_bin), dtype=float)
    width, height, padding = 820, 480, 56

    if len(xs) == 0 or len(exp) != len(xs) or len(fit) != len(fit_xs):
        raise ValueError("Dados invalidos para gerar o grafico do semivariograma.")

    all_x = np.concatenate([xs, fit_xs])
    all_y = np.concatenate([exp, fit])
    x_min = min(0.0, float(np.nanmin(all_x)))
    x_max = max(float(np.nanmax(all_x)), x_min + 1e-9)
    y_min = min(0.0, float(np.nanmin(all_y)))
    raw_y_max = max(float(np.nanmax(all_y)), y_min + 1e-9)
    y_max = raw_y_max + 0.08 * (raw_y_max - y_min)
    x_bounds = (x_min, x_max)
    y_bounds = (y_min, y_max)
    exp_points = _scale_points(xs, exp, width, height, padding, x_bounds, y_bounds)
    fit_points = _scale_points(fit_xs, fit, width, height, padding, x_bounds, y_bounds)

    axes = (
        f'<line x1="{padding}" y1="{height-padding}" x2="{width-padding}" y2="{height-padding}" stroke="#334155" stroke-width="2" />'
        f'<line x1="{padding}" y1="{padding}" x2="{padding}" y2="{height-padding}" stroke="#334155" stroke-width="2" />'
        f'<text x="{width-160}" y="{height-18}" font-size="12" font-family="Segoe UI, Arial" fill="#475569">Distancia</text>'
        f'<text x="20" y="{padding-12}" font-size="12" font-family="Segoe UI, Arial" fill="#475569">Semivarianza</text>'
        f'<text x="{width-250}" y="28" font-size="12" font-family="Segoe UI, Arial" fill="#475569">Modelo: {model_name}</text>'
    )

    fit_polyline = " ".join(f"{x:.2f},{y:.2f}" for x, y in fit_points)
    if pairs is not None and len(pairs) == len(exp_points):
        pair_scale = np.sqrt(np.maximum(pairs, 1.0))
        pair_span = max(float(np.max(pair_scale) - np.min(pair_scale)), 1e-9)
        radii = 3.5 + 3.0 * (pair_scale - np.min(pair_scale)) / pair_span
    else:
        radii = np.full(len(exp_points), 4.5)
    scatter = "".join(
        f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius:.2f}" fill="#d97706" stroke="#92400e" stroke-width="1" opacity="0.88" />'
        for (x, y), radius in zip(exp_points, radii)
    )
    line = f'<polyline fill="none" stroke="#1e6292" stroke-width="3" points="{fit_polyline}" />'
    legend = (
        '<circle cx="76" cy="52" r="4.5" fill="#d97706" stroke="#92400e" stroke-width="1" />'
        '<text x="88" y="56" font-size="11" font-family="Segoe UI, Arial" fill="#475569">Experimental</text>'
        '<line x1="176" y1="52" x2="202" y2="52" stroke="#1e6292" stroke-width="3" />'
        '<text x="210" y="56" font-size="11" font-family="Segoe UI, Arial" fill="#475569">Ajuste teorico</text>'
    )

    ticks = []
    for frac in np.linspace(0.0, 1.0, 5):
        x = padding + frac * (width - 2 * padding)
        y = height - padding - frac * (height - 2 * padding)
        x_value = float(x_min + frac * (x_max - x_min))
        y_value = float(y_min + frac * (y_max - y_min))
        ticks.append(f'<line x1="{x:.2f}" y1="{height-padding}" x2="{x:.2f}" y2="{height-padding+6}" stroke="#64748b" />')
        ticks.append(f'<text x="{x-14:.2f}" y="{height-padding+22}" font-size="11" font-family="Segoe UI, Arial" fill="#475569">{x_value:.1f}</text>')
        ticks.append(f'<line x1="{padding-6}" y1="{y:.2f}" x2="{padding}" y2="{y:.2f}" stroke="#64748b" />')
        ticks.append(f'<text x="4" y="{y+4:.2f}" font-size="11" font-family="Segoe UI, Arial" fill="#475569">{y_value:.1f}</text>')

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        _svg_wrapper(
            width,
            height,
            "Semivariograma Experimental",
            axes + "".join(ticks) + line + scatter + legend,
        ),
        encoding="utf-8",
    )


def write_histogram_svg(path: Path, values: Iterable[float], label: str) -> None:
    data = np.asarray(list(values), dtype=float)
    counts, bins = np.histogram(data, bins=min(10, max(5, int(np.sqrt(len(data))))))
    width, height, padding = 820, 480, 56
    max_count = max(int(np.max(counts)), 1)
    bar_width = (width - 2 * padding) / max(len(counts), 1)

    bars = []
    for index, count in enumerate(counts):
        bar_height = (count / max_count) * (height - 2 * padding)
        x = padding + index * bar_width
        y = height - padding - bar_height
        bars.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_width-6:.2f}" height="{bar_height:.2f}" fill="#2563eb" opacity="0.85" />')
        bars.append(f'<text x="{x+2:.2f}" y="{height-padding+20}" font-size="10" font-family="Segoe UI, Arial" fill="#475569">{bins[index]:.1f}</text>')

    axes = (
        f'<line x1="{padding}" y1="{height-padding}" x2="{width-padding}" y2="{height-padding}" stroke="#334155" stroke-width="2" />'
        f'<line x1="{padding}" y1="{padding}" x2="{padding}" y2="{height-padding}" stroke="#334155" stroke-width="2" />'
        f'<text x="24" y="28" font-size="18" font-family="Segoe UI, Arial, sans-serif" fill="#1f2937">Histograma da Variavel</text>'
        f'<text x="{width-180}" y="{height-18}" font-size="12" font-family="Segoe UI, Arial" fill="#475569">{label}</text>'
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_svg_wrapper(width, height, "Histograma", axes + "".join(bars)), encoding="utf-8")
