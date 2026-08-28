from __future__ import annotations

from typing import Any

import geopandas as gpd
import pandas as pd


def validate_points_schema(dataframe: gpd.GeoDataFrame, value_field: str, min_samples: int) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []

    if value_field not in dataframe.columns:
        errors.append(f"Campo numerico ausente: {value_field}")

    if dataframe.empty:
        errors.append("Camada de pontos vazia.")

    if dataframe.geometry.isna().any():
        warnings.append("Existem geometrias nulas.")

    geom_types = set(dataframe.geometry.geom_type.dropna().unique())
    if geom_types and not geom_types.issubset({"Point", "MultiPoint"}):
        errors.append(f"Geometrias invalidas para krigagem: {sorted(geom_types)}")

    if value_field in dataframe.columns:
        numeric = pd.to_numeric(dataframe[value_field], errors="coerce")
        invalid_numeric = int(numeric.isna().sum())
        if invalid_numeric == len(dataframe):
            errors.append(f"Nenhum valor numerico valido encontrado em {value_field}.")
        elif invalid_numeric > 0:
            warnings.append(f"Foram encontrados {invalid_numeric} valores nao numericos ou nulos em {value_field}.")

    duplicates = int(dataframe.geometry.duplicated().sum()) if not dataframe.empty else 0
    if duplicates > 0:
        warnings.append(f"Foram encontradas {duplicates} geometrias duplicadas.")

    if len(dataframe) < min_samples:
        warnings.append(f"Quantidade de amostras abaixo do recomendado: {len(dataframe)} < {min_samples}")

    return {"errors": errors, "warnings": warnings, "sample_count": int(len(dataframe))}
