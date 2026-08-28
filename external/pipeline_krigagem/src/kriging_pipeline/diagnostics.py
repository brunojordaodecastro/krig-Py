from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def summarize_numeric(series: pd.Series) -> dict[str, Any]:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "max": None,
            "q1": None,
            "q3": None,
            "iqr": None,
            "skewness": None,
        }

    skewness = float(clean.skew()) if len(clean) > 2 else None
    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    return {
        "count": int(clean.count()),
        "mean": float(clean.mean()),
        "median": float(clean.median()),
        "std": float(clean.std()) if len(clean) > 1 else None,
        "min": float(clean.min()),
        "max": float(clean.max()),
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "skewness": skewness,
    }


def flag_outliers(
    series: pd.Series,
    method: str = "iqr",
    iqr_multiplier: float = 1.5,
    robust_zscore_threshold: float = 3.5,
) -> pd.Series:
    clean = pd.to_numeric(series, errors="coerce")
    flags = pd.Series(False, index=series.index, dtype=bool)
    valid = clean.dropna()
    if valid.empty:
        return flags

    if method == "robust_zscore":
        median = valid.median()
        mad = np.median(np.abs(valid - median))
        if mad == 0:
            return flags
        robust_z = 0.6745 * (clean - median) / mad
        return robust_z.abs().fillna(False) > robust_zscore_threshold

    q1 = valid.quantile(0.25)
    q3 = valid.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - iqr_multiplier * iqr
    upper = q3 + iqr_multiplier * iqr
    return ((clean < lower) | (clean > upper)).fillna(False)
