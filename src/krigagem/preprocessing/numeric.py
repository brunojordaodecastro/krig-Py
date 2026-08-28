from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype


_MISSING_TOKENS = frozenset({"", "NA", "N/A", "NULL", "NAN"})
_NON_NUMERIC = re.compile(r"[^0-9,.-]")


def _clean_one(value: Any) -> float:
    if pd.isna(value):
        return float("nan")
    text = str(value).strip()
    if text.upper() in _MISSING_TOKENS:
        return float("nan")

    text = _NON_NUMERIC.sub("", text)
    if not text:
        return float("nan")

    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        parts = text.split(",")
        text = text.replace(",", "") if len(parts) > 2 or len(parts[-1]) == 3 else text.replace(",", ".")
    elif "." in text:
        parts = text.split(".")
        if len(parts) > 2 or (len(parts) == 2 and len(parts[-1]) == 3 and len(parts[0]) <= 3):
            text = text.replace(".", "")

    try:
        return float(text)
    except ValueError:
        return float("nan")


def clean_numeric_values(values: pd.Series | Iterable[Any]) -> pd.Series:
    series = values.copy() if isinstance(values, pd.Series) else pd.Series(values)
    if is_numeric_dtype(series.dtype) and not is_bool_dtype(series.dtype):
        return series.copy()
    return pd.Series(
        (_clean_one(value) for value in series.array),
        index=series.index,
        name=series.name,
        dtype="float64",
    )


def clean_numeric_column(data: pd.DataFrame, column: str) -> pd.DataFrame:
    if column not in data.columns:
        raise KeyError(f"Coluna nao encontrada: {column}")
    result = data.copy()
    result[f"{column}_original"] = result[column].copy()
    result[column] = clean_numeric_values(result[column])
    return result
