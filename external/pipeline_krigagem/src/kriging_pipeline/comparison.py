from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import wkb

from .io import write_table, write_vector


@dataclass(slots=True)
class ComparisonSpec:
    city: str
    omi_path: Path
    manual_path: Path
    automated_raster_path: Path
    manual_ln_field: str
    join_field_omi: str
    join_field_manual: str


def _geometry_from_geom_final(dataframe: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if "geom_final" not in dataframe.columns:
        return dataframe
    prepared = dataframe.copy()

    def parse_geom(value: Any):
        if value in (None, "", np.nan):
            return None
        if isinstance(value, bytes):
            return wkb.loads(value)
        text = str(value).strip()
        if not text:
            return None
        return wkb.loads(text, hex=True)

    prepared["geometry"] = prepared["geom_final"].apply(parse_geom)
    return prepared.set_geometry("geometry")


def sample_raster_to_omi_points(omi_points: gpd.GeoDataFrame, automated_raster_path: Path) -> np.ndarray:
    import rasterio

    prepared = _geometry_from_geom_final(omi_points)
    with rasterio.open(automated_raster_path) as src:
        points = prepared.to_crs(src.crs)
        coordinates = [(geom.x, geom.y) if geom is not None else (np.nan, np.nan) for geom in points.geometry]
        values: list[float] = []
        for value in src.sample(coordinates):
            sampled = float(value[0])
            if src.nodata is not None and np.isclose(sampled, src.nodata):
                values.append(np.nan)
            else:
                values.append(sampled)
    return np.asarray(values, dtype=float)


def compare_automated_vs_manual(spec: ComparisonSpec, output_dir: Path) -> dict[str, Any]:
    omi = gpd.read_file(spec.omi_path)
    manual = gpd.read_file(spec.manual_path)

    automated_ln = sample_raster_to_omi_points(omi, spec.automated_raster_path)
    comparison = omi.copy()
    comparison["renda_krigada_ln_automacao"] = automated_ln

    manual_subset = manual[[spec.join_field_manual, spec.manual_ln_field]].copy()
    manual_subset = manual_subset.rename(
        columns={
            spec.join_field_manual: spec.join_field_omi,
            spec.manual_ln_field: "renda_krigada_ln_manual",
        }
    )
    comparison = comparison.merge(manual_subset, on=spec.join_field_omi, how="left", validate="1:1")
    comparison["delta_ln"] = comparison["renda_krigada_ln_automacao"] - comparison["renda_krigada_ln_manual"]
    comparison["abs_delta_ln"] = comparison["delta_ln"].abs()

    output_dir.mkdir(parents=True, exist_ok=True)
    output_gpkg = output_dir / f"{spec.city}_comparacao_automacao_vs_manual.gpkg"
    output_csv = output_dir / f"{spec.city}_comparacao_automacao_vs_manual.csv"
    write_vector(comparison, output_gpkg, layer=f"{spec.city}_comparacao")

    table_columns = [
        col
        for col in [
            spec.join_field_omi,
            "id_ponto_omi",
            "id",
            "cd_mun",
            "cd_setor",
            "geom_final",
            "renda_krigada_ln_automacao",
            "renda_krigada_ln_manual",
            "delta_ln",
            "abs_delta_ln",
        ]
        if col in comparison.columns
    ]
    write_table(pd.DataFrame(comparison[table_columns]), output_csv)

    valid = comparison[["renda_krigada_ln_automacao", "renda_krigada_ln_manual"]].dropna()
    if valid.empty:
        summary = {
            "city": spec.city,
            "records": int(len(comparison)),
            "matched_manual": int(comparison["renda_krigada_ln_manual"].notna().sum()),
            "sampled_automated": int(comparison["renda_krigada_ln_automacao"].notna().sum()),
            "valid_pairs": 0,
            "mean_delta_ln": np.nan,
            "mae_ln": np.nan,
            "rmse_ln": np.nan,
            "max_abs_delta_ln": np.nan,
            "comparison_gpkg": str(output_gpkg),
            "comparison_csv": str(output_csv),
        }
        return summary

    delta = valid["renda_krigada_ln_automacao"] - valid["renda_krigada_ln_manual"]
    summary = {
        "city": spec.city,
        "records": int(len(comparison)),
        "matched_manual": int(comparison["renda_krigada_ln_manual"].notna().sum()),
        "sampled_automated": int(comparison["renda_krigada_ln_automacao"].notna().sum()),
        "valid_pairs": int(len(valid)),
        "mean_delta_ln": float(delta.mean()),
        "mae_ln": float(np.abs(delta).mean()),
        "rmse_ln": float(np.sqrt(np.mean(delta**2))),
        "max_abs_delta_ln": float(np.abs(delta).max()),
        "comparison_gpkg": str(output_gpkg),
        "comparison_csv": str(output_csv),
    }
    return summary
