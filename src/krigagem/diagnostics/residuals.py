from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.stats import shapiro

from krigagem.diagnostics.moran import MoranResult, calculate_moran
from krigagem.domain import Transformation, VariogramModel
from krigagem.geostat.cross_validation import CrossValidationResult, _RRandom
from krigagem.geostat.experimental import maximum_distance
from krigagem.geostat.fitting import ExperimentalVariogram, fit_variogram_method7
from krigagem.geostat.models import VariogramParameters


@dataclass(frozen=True, slots=True)
class OriginalScaleResult:
    predictions: np.ndarray
    simple_inverse_predictions: np.ndarray
    variances: np.ndarray
    smearing_factor: float
    method: str


@dataclass(frozen=True, slots=True)
class AnisotropyAssessment:
    status: pd.DataFrame
    directional_variograms: pd.DataFrame | None
    directional_ranges: pd.DataFrame | None


@dataclass(frozen=True, slots=True)
class ResidualDiagnostic:
    model: VariogramModel
    transformation: Transformation
    residuals: gpd.GeoDataFrame
    metrics: pd.DataFrame
    normality: pd.DataFrame
    bias_correction: pd.DataFrame
    moran: MoranResult | None
    anisotropy: AnisotropyAssessment
    warnings: tuple[str, ...]


def _transformation(value: Transformation | str) -> Transformation:
    try:
        return Transformation(value)
    except ValueError as error:
        raise ValueError("Transformacao invalida para retorno a escala original.") from error


def calculate_bias_correction(
    residuals: Any,
    transformation: Transformation | str = Transformation.ORIGINAL,
) -> pd.DataFrame:
    selected = _transformation(transformation)
    values = np.asarray(residuals, dtype=np.float64).reshape(-1)
    if selected is Transformation.ORIGINAL:
        return pd.DataFrame([{
            "transformacao": selected.value,
            "metodo": "identidade",
            "fator_smearing": 1.0,
            "residuos_usados": int(np.sum(np.isfinite(values))),
        }])

    with np.errstate(over="ignore", invalid="ignore"):
        factors = np.exp(values[np.isfinite(values)])
    factors = factors[np.isfinite(factors) & (factors > 0)]
    if len(factors) < 10:
        raise ValueError("Nao ha residuos validos suficientes para estimar a correcao de vies.")
    return pd.DataFrame([{
        "transformacao": selected.value,
        "metodo": "fator de smearing de Duan fora do fold",
        "fator_smearing": float(np.mean(factors)),
        "residuos_usados": len(factors),
    }])


def return_to_original_scale(
    predictions: Any,
    variances: Any | None = None,
    transformation: Transformation | str = Transformation.ORIGINAL,
    smearing_factor: float = 1.0,
) -> OriginalScaleResult:
    predicted = np.asarray(predictions, dtype=np.float64).reshape(-1)
    variance = (
        np.full(len(predicted), np.nan, dtype=np.float64)
        if variances is None
        else np.asarray(variances, dtype=np.float64).reshape(-1)
    )
    if len(variance) != len(predicted):
        raise ValueError("Predicao e variancia devem possuir o mesmo tamanho.")
    if (
        isinstance(smearing_factor, bool)
        or not isinstance(smearing_factor, Real)
        or not np.isfinite(smearing_factor)
        or smearing_factor <= 0
    ):
        raise ValueError("O fator de correcao de vies deve ser positivo e finito.")
    selected = _transformation(transformation)
    if selected is Transformation.ORIGINAL:
        return OriginalScaleResult(
            predicted.copy(), predicted.copy(), variance.copy(), 1.0, "identidade"
        )

    with np.errstate(over="ignore", invalid="ignore"):
        base = np.exp(predicted)
        simple = base if selected is Transformation.LOG else np.expm1(predicted)
        corrected = float(smearing_factor) * base
        if selected is Transformation.LOG1P:
            corrected = np.maximum(0, corrected - 1)
        original_variance = np.full(len(predicted), np.nan, dtype=np.float64)
        usable = np.isfinite(predicted) & np.isfinite(variance) & (variance >= 0)
        original_variance[usable] = (
            float(smearing_factor) ** 2
            * np.exp(2 * predicted[usable] + variance[usable])
            * np.expm1(variance[usable])
        )
    return OriginalScaleResult(
        corrected,
        simple,
        original_variance,
        float(smearing_factor),
        "fator de smearing de Duan fora do fold",
    )


def extract_model_residuals(
    validation: CrossValidationResult,
    model: VariogramModel | str,
) -> pd.DataFrame:
    if not isinstance(validation, CrossValidationResult) or validation.details.empty:
        raise ValueError("Execute a validacao cruzada antes do diagnostico de residuos.")
    try:
        selected = VariogramModel(model)
    except ValueError as error:
        raise ValueError("Modelo invalido para o diagnostico de residuos.") from error
    details = validation.details.loc[
        validation.details["codigo_modelo"] == selected.value
    ].copy()
    details = details.loc[
        np.isfinite(details["observado"]) & np.isfinite(details["predito"])
    ].copy()
    if len(details) < 15:
        raise ValueError("Sao necessarios pelo menos 15 residuos validos para o diagnostico.")
    details["residuo_modelagem"] = details["observado"] - details["predito"]
    return details.reset_index(drop=True)


def calculate_residual_metrics(residuals: pd.DataFrame) -> pd.DataFrame:
    required = {
        "observado", "predito", "observado_original", "predito_original",
        "residuo_modelagem", "residuo_original",
    }
    if not isinstance(residuals, pd.DataFrame) or not required.issubset(residuals.columns):
        raise ValueError("Os residuos nao possuem todas as escalas necessarias.")
    usable = np.ones(len(residuals), dtype=bool)
    for column in ("observado", "predito", "observado_original", "predito_original"):
        usable &= np.isfinite(residuals[column].to_numpy(dtype=np.float64))
    selected = residuals.loc[usable]
    modeling_error = selected["predito"].to_numpy() - selected["observado"].to_numpy()
    original_error = (
        selected["predito_original"].to_numpy() - selected["observado_original"].to_numpy()
    )
    modeling_residual = selected["residuo_modelagem"].to_numpy(dtype=np.float64)
    original_residual = selected["residuo_original"].to_numpy(dtype=np.float64)
    return pd.DataFrame({
        "escala": ["modelagem", "original"],
        "n": [len(selected), len(selected)],
        "vies": [np.mean(modeling_error), np.mean(original_error)],
        "mae": [np.mean(np.abs(modeling_error)), np.mean(np.abs(original_error))],
        "rmse": [
            np.sqrt(np.mean(modeling_error**2)), np.sqrt(np.mean(original_error**2)),
        ],
        "desvio_padrao_residuo": [
            np.std(modeling_residual, ddof=1), np.std(original_residual, ddof=1),
        ],
    })


def calculate_residual_normality(
    residuals: Any,
    seed: int = 20260723,
) -> pd.DataFrame:
    values = np.asarray(residuals, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    count = len(values)
    if count < 3:
        return pd.DataFrame([{
            "n": count, "assimetria": np.nan, "shapiro_w": np.nan, "shapiro_p": np.nan,
        }])
    deviation = float(np.std(values, ddof=1))
    skewness = (
        float(np.mean((values - np.mean(values)) ** 3) / deviation**3)
        if np.isfinite(deviation) and deviation > 0
        else np.nan
    )
    sample = values
    if count > 5000:
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValueError("A semente da normalidade deve ser inteira.")
        positions = _RRandom(int(seed)).sample_without_replacement(count, 5000)
        sample = values[positions]
    if np.std(sample, ddof=1) > 0:
        statistic, p_value = shapiro(sample)
    else:
        statistic, p_value = np.nan, np.nan
    return pd.DataFrame([{
        "n": count,
        "assimetria": skewness,
        "shapiro_w": float(statistic),
        "shapiro_p": float(p_value),
    }])


def _directional_variograms(
    coordinates: np.ndarray,
    residuals: np.ndarray,
    cutoff: float,
    number_of_classes: int,
) -> pd.DataFrame:
    first, second = np.triu_indices(len(coordinates), k=1)
    deltas = coordinates[second] - coordinates[first]
    distances = np.sqrt(np.einsum("ij,ij->i", deltas, deltas))
    within = distances <= cutoff
    deltas = deltas[within]
    distances = distances[within]
    pair_semivariances = 0.5 * (residuals[second[within]] - residuals[first[within]]) ** 2
    angles = np.mod(np.degrees(np.arctan2(deltas[:, 0], deltas[:, 1])), 180)
    width = cutoff / number_of_classes
    rows: list[dict[str, Any]] = []
    for direction in (0, 45, 90, 135):
        difference = np.abs((angles - direction + 90) % 180 - 90)
        selected = difference <= 22.5
        if not np.any(selected):
            continue
        selected_distances = distances[selected]
        selected_gamma = pair_semivariances[selected]
        bins = np.clip(np.ceil(selected_distances / width).astype(np.int64), 1, number_of_classes)
        for bin_number in np.unique(bins):
            in_bin = bins == bin_number
            rows.append({
                "classe": int(bin_number),
                "distancia_m": float(np.mean(selected_distances[in_bin])),
                "semivariancia": float(np.mean(selected_gamma[in_bin])),
                "numero_pares": int(np.sum(in_bin)),
                "direcao_graus": direction,
                "direcao": f"{direction} graus",
            })
    return pd.DataFrame(
        rows,
        columns=(
            "classe", "distancia_m", "semivariancia", "numero_pares",
            "direcao_graus", "direcao",
        ),
    )


def assess_residual_anisotropy(
    residuals: gpd.GeoDataFrame,
    moran: MoranResult | None,
    model: VariogramModel | str,
    number_of_classes: int = 12,
) -> AnisotropyAssessment:
    try:
        selected_model = VariogramModel(model)
    except ValueError as error:
        raise ValueError("Modelo invalido para avaliar anisotropia.") from error
    moran_value = np.nan if moran is None else moran.observed
    p_value = np.nan if moran is None else moran.p_value
    needed = bool(
        np.isfinite(moran_value) and np.isfinite(p_value)
        and moran_value >= 0.10 and p_value < 0.05
    )
    conclusion = (
        "Residuos indicaram estrutura remanescente; variogramas direcionais foram avaliados."
        if needed
        else "Anisotropia nao avaliada: os residuos nao atenderam ao criterio de ativacao."
    )
    status = pd.DataFrame([{
        "avaliada": needed,
        "criterio_ativacao": "Moran residual >= 0,10 e p-value < 0,05",
        "moran_residual": moran_value,
        "p_value": p_value,
        "razao_alcances": np.nan,
        "direcao_maior_alcance": np.nan,
        "direcao_menor_alcance": np.nan,
        "anisotropia_sugerida": False,
        "conclusao": conclusion,
    }])
    if not needed:
        return AnisotropyAssessment(status, None, None)
    if not isinstance(residuals, gpd.GeoDataFrame) or "residuo_modelagem" not in residuals:
        raise ValueError("Os residuos espaciais estao incompletos para avaliar anisotropia.")
    if isinstance(number_of_classes, bool) or not isinstance(number_of_classes, (int, np.integer)) or number_of_classes < 3:
        raise ValueError("O numero de classes direcionais deve ser um inteiro maior ou igual a 3.")

    coordinates = np.column_stack((residuals.geometry.x, residuals.geometry.y)).astype(np.float64)
    values = residuals["residuo_modelagem"].to_numpy(dtype=np.float64)
    cutoff = maximum_distance(coordinates) / 3
    directional = _directional_variograms(coordinates, values, cutoff, int(number_of_classes))
    range_rows: list[dict[str, Any]] = []
    for direction in (0, 45, 90, 135):
        data = directional.loc[directional["direcao_graus"] == direction].sort_values("distancia_m")
        fitted_range = np.nan
        fitting_data = data.loc[data["distancia_m"] > 0]
        if len(fitting_data) >= 3:
            nugget = max(0.0, float(fitting_data["semivariancia"].iloc[0]))
            sill = float(np.median(fitting_data["semivariancia"].tail(min(3, len(fitting_data)))))
            partial_sill = max(sill - nugget, np.sqrt(np.finfo(np.float64).eps))
            try:
                experimental = ExperimentalVariogram(
                    fitting_data["distancia_m"],
                    fitting_data["semivariancia"],
                    fitting_data["numero_pares"],
                )
                fit = fit_variogram_method7(
                    experimental,
                    VariogramParameters(selected_model, nugget, partial_sill, cutoff / 3),
                )
            except ValueError:
                fit = None
            if (
                fit is not None
                and not fit.singular
                and np.isfinite(fit.parameters.range_m)
                and fit.parameters.range_m > 0
            ):
                fitted_range = fit.parameters.range_m
        range_rows.append({
            "direcao_graus": direction,
            "alcance_ajustado_m": fitted_range,
            "classes_validas": len(data),
        })
    ranges = pd.DataFrame(range_rows)
    valid = np.isfinite(ranges["alcance_ajustado_m"]) & (ranges["alcance_ajustado_m"] > 0)
    if int(np.sum(valid)) >= 3:
        valid_ranges = ranges.loc[valid, "alcance_ajustado_m"]
        largest_index = valid_ranges.idxmax()
        smallest_index = valid_ranges.idxmin()
        ratio = ranges.at[largest_index, "alcance_ajustado_m"] / ranges.at[smallest_index, "alcance_ajustado_m"]
        suggested = bool(np.isfinite(ratio) and ratio >= 1.5)
        status.loc[0, "razao_alcances"] = ratio
        status.loc[0, "direcao_maior_alcance"] = ranges.at[largest_index, "direcao_graus"]
        status.loc[0, "direcao_menor_alcance"] = ranges.at[smallest_index, "direcao_graus"]
        status.loc[0, "anisotropia_sugerida"] = suggested
        status.loc[0, "conclusao"] = (
            "Anisotropia geometrica deve ser testada em ajuste separado; nenhuma alteracao foi aplicada automaticamente."
            if suggested
            else "A estrutura residual foi avaliada, mas a razao direcional nao sustentou anisotropia."
        )
    else:
        status.loc[0, "conclusao"] = "Avaliacao direcional inconclusiva por falta de alcances estaveis."
    return AnisotropyAssessment(status, directional, ranges)


def diagnose_validation_residuals(
    validation: CrossValidationResult,
    model: VariogramModel | str,
    transformation: Transformation | str = Transformation.ORIGINAL,
    *,
    moran_k: int = 8,
) -> ResidualDiagnostic:
    try:
        selected_model = VariogramModel(model)
    except ValueError as error:
        raise ValueError("Modelo invalido para o diagnostico de residuos.") from error
    selected_transformation = _transformation(transformation)
    details = extract_model_residuals(validation, selected_model)
    correction = calculate_bias_correction(details["residuo_modelagem"], selected_transformation)
    observed_return = return_to_original_scale(
        details["observado"], np.zeros(len(details)), selected_transformation, 1.0
    )
    predicted_return = return_to_original_scale(
        details["predito"], details["variancia"], selected_transformation,
        float(correction["fator_smearing"].iloc[0]),
    )
    details["observado_original"] = observed_return.predictions
    details["predito_original"] = predicted_return.predictions
    details["residuo_original"] = details["observado_original"] - details["predito_original"]
    spatial = gpd.GeoDataFrame(
        details,
        geometry=gpd.points_from_xy(details["x"], details["y"]),
        crs=validation.crs,
    )
    k_value = min(int(moran_k), len(spatial) - 1)
    warnings: list[str] = []
    try:
        moran = calculate_moran(spatial, "residuo_modelagem", k_value)
        warnings.extend(moran.warnings)
    except (TypeError, ValueError, KeyError, FloatingPointError) as error:
        moran = None
        warnings.append(f"Moran residual indisponivel: {error}")
    anisotropy = assess_residual_anisotropy(spatial, moran, selected_model)
    return ResidualDiagnostic(
        model=selected_model,
        transformation=selected_transformation,
        residuals=spatial,
        metrics=calculate_residual_metrics(details),
        normality=calculate_residual_normality(details["residuo_modelagem"]),
        bias_correction=correction,
        moran=moran,
        anisotropy=anisotropy,
        warnings=tuple(dict.fromkeys(warnings)),
    )
