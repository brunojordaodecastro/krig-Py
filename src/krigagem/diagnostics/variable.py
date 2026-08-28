from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from krigagem.domain import Transformation


@dataclass(frozen=True, slots=True)
class VariableDiagnostic:
    summary: pd.DataFrame
    samples: pd.DataFrame
    alerts: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PreparedVariable:
    samples: pd.DataFrame
    summary: pd.DataFrame
    alerts: tuple[str, ...]
    available_versions: pd.DataFrame


def _numeric_values(samples: pd.DataFrame, variable: str) -> np.ndarray:
    if not isinstance(samples, pd.DataFrame):
        raise TypeError("As amostras devem ser um DataFrame.")
    if variable not in samples.columns:
        raise KeyError(f"A variavel selecionada nao existe: {variable}")
    series = samples[variable]
    if not is_numeric_dtype(series.dtype) or is_bool_dtype(series.dtype):
        raise TypeError(f"A variavel selecionada nao e numerica: {variable}")
    return series.to_numpy(dtype=np.float64, na_value=np.nan)


def calculate_simple_skewness(values: Any) -> float:
    array = np.asarray(values, dtype=np.float64)
    valid = array[~np.isnan(array)]
    if len(valid) < 3:
        return float("nan")
    standard_deviation = float(np.std(valid, ddof=1))
    if np.isnan(standard_deviation) or standard_deviation == 0:
        return float("nan")
    return float(np.mean(((valid - np.mean(valid)) / standard_deviation) ** 3))


def diagnose_variable(samples: pd.DataFrame, variable: str) -> VariableDiagnostic:
    values = _numeric_values(samples, variable)
    valid = values[~np.isnan(values)]
    if len(valid) < 2:
        raise ValueError("Nao ha valores validos suficientes para diagnosticar a variavel.")

    q1, q3 = np.quantile(valid, [0.25, 0.75], method="linear")
    interquartile_range = float(q3 - q1)
    lower_limit = float(q1 - 1.5 * interquartile_range)
    upper_limit = float(q3 + 1.5 * interquartile_range)
    possible_outlier = (~np.isnan(values)) & (
        (values < lower_limit) | (values > upper_limit)
    )
    mean = float(np.mean(valid))
    standard_deviation = float(np.std(valid, ddof=1))
    coefficient_of_variation = (
        standard_deviation / abs(mean) if not np.isnan(mean) and mean != 0 else float("nan")
    )

    summary = pd.DataFrame(
        [
            {
                "variavel": variable,
                "n_total": len(values),
                "n_validos": len(valid),
                "n_na": int(np.sum(np.isnan(values))),
                "n_zero": int(np.sum((~np.isnan(values)) & (values == 0))),
                "n_negativos": int(np.sum((~np.isnan(values)) & (values < 0))),
                "valor_min": float(np.min(valid)),
                "valor_max": float(np.max(valid)),
                "media": mean,
                "mediana": float(np.median(valid)),
                "desvio_padrao": standard_deviation,
                "coef_variacao": coefficient_of_variation,
                "q1": float(q1),
                "q3": float(q3),
                "iqr": interquartile_range,
                "limite_outlier_inferior": lower_limit,
                "limite_outlier_superior": upper_limit,
                "n_possiveis_outliers": int(np.sum(possible_outlier)),
                "perc_possiveis_outliers": 100 * float(np.sum(possible_outlier)) / len(values),
                "assimetria_simples": calculate_simple_skewness(values),
            }
        ]
    )

    alerts: list[str] = []
    row = summary.iloc[0]
    if row["n_na"] > 0:
        alerts.append("A variavel possui valores ausentes.")
    if row["n_zero"] > 0:
        alerts.append("A variavel possui valores zero.")
    if row["n_negativos"] > 0:
        alerts.append("A variavel possui valores negativos.")
    if row["n_possiveis_outliers"] > 0:
        alerts.append("Foram identificados possiveis outliers pelo criterio IQR.")
    if np.isfinite(row["coef_variacao"]) and row["coef_variacao"] > 1:
        alerts.append("A variavel apresenta coeficiente de variacao elevado.")
    if row["n_validos"] < 30:
        alerts.append(
            "A variavel possui menos de 30 amostras validas; o ajuste geoestatistico pode ser instavel."
        )

    diagnosed = samples.copy()
    diagnosed["possivel_outlier"] = possible_outlier
    return VariableDiagnostic(summary, diagnosed, tuple(alerts))


def valid_transformations(values: Any) -> tuple[Transformation, ...]:
    array = np.asarray(values, dtype=np.float64)
    valid = array[~np.isnan(array)]
    transformations = [Transformation.ORIGINAL]
    if len(valid) > 0 and np.all(valid > 0):
        transformations.append(Transformation.LOG)
    if len(valid) > 0 and np.all(valid >= 0):
        transformations.append(Transformation.LOG1P)
    return tuple(transformations)


def prepare_kriging_variable(
    samples: pd.DataFrame,
    variable: str,
    transformation: Transformation | str = Transformation.ORIGINAL,
) -> PreparedVariable:
    values = _numeric_values(samples, variable)
    try:
        selected = Transformation(transformation)
    except ValueError as error:
        raise ValueError("Transformacao invalida. Use uma destas opcoes: original, log, log1p") from error

    available = valid_transformations(values)
    prepared = samples.copy()
    prepared["valor_original_modelo"] = values
    versions = [
        {
            "transformacao": Transformation.ORIGINAL.value,
            "coluna": "valor_original_modelo",
            "rotulo": "Variavel original",
            "escala": "escala original",
        }
    ]
    if Transformation.LOG in available:
        with np.errstate(divide="ignore", invalid="ignore"):
            prepared["valor_log_modelo"] = np.log(values)
        versions.append(
            {
                "transformacao": Transformation.LOG.value,
                "coluna": "valor_log_modelo",
                "rotulo": f"log({variable})",
                "escala": "logaritmica",
            }
        )
    if Transformation.LOG1P in available:
        with np.errstate(divide="ignore", invalid="ignore"):
            prepared["valor_log1p_modelo"] = np.log1p(values)
        versions.append(
            {
                "transformacao": Transformation.LOG1P.value,
                "coluna": "valor_log1p_modelo",
                "rotulo": f"log1p({variable})",
                "escala": "log1p",
            }
        )

    if selected not in available:
        if selected is Transformation.LOG:
            raise ValueError("Nao e possivel aplicar log com valores zero ou negativos.")
        raise ValueError("Nao e possivel aplicar log1p com valores negativos.")

    versions_frame = pd.DataFrame(versions)
    selected_column = versions_frame.loc[
        versions_frame["transformacao"] == selected.value, "coluna"
    ].iloc[0]
    prepared["valor_modelo"] = prepared[selected_column]
    prepared["transformacao_usada"] = selected.value

    zero_count = int(np.sum((~np.isnan(values)) & (values == 0)))
    negative_count = int(np.sum((~np.isnan(values)) & (values < 0)))
    alerts = (
        ("Transformacao log1p aplicada com valores zero presentes.",)
        if selected is Transformation.LOG1P and zero_count > 0
        else ()
    )
    summary = pd.DataFrame(
        [
            {
                "variavel_original": variable,
                "transformacao_usada": selected.value,
                "coluna_modelagem": "valor_modelo",
                "n_validos": int(np.sum(~np.isnan(values))),
                "n_na": int(np.sum(np.isnan(values))),
                "n_zero": zero_count,
                "n_negativos": negative_count,
            }
        ]
    )
    return PreparedVariable(prepared, summary, alerts, versions_frame)
