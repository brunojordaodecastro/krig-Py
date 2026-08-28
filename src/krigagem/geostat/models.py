from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from krigagem.domain import VariogramModel


FloatArray: TypeAlias = NDArray[np.float64]


def _model(value: VariogramModel | str) -> VariogramModel:
    try:
        return VariogramModel(value)
    except ValueError as error:
        raise ValueError("Modelo invalido. Use Exp, Sph ou Gau.") from error


def _distances(value: ArrayLike) -> tuple[FloatArray, bool]:
    distances = np.asarray(value, dtype=np.float64)
    scalar = distances.ndim == 0
    if not np.all(np.isfinite(distances)):
        raise ValueError("As distancias devem ser finitas.")
    if np.any(distances < 0):
        raise ValueError("As distancias nao podem ser negativas.")
    return distances, scalar


def _return_shape(value: FloatArray, scalar: bool) -> FloatArray | float:
    return float(value) if scalar else value


@dataclass(frozen=True, slots=True)
class VariogramParameters:
    model: VariogramModel
    nugget: float
    partial_sill: float
    range_m: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "model", _model(self.model))
        values = np.asarray((self.nugget, self.partial_sill, self.range_m), dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError("Os parametros do variograma devem ser finitos.")
        if self.nugget < 0:
            raise ValueError("O efeito pepita nao pode ser negativo.")
        if self.partial_sill < 0:
            raise ValueError("A contribuicao estrutural nao pode ser negativa.")
        if self.range_m <= 0:
            raise ValueError("O alcance deve ser positivo.")

    @property
    def total_sill(self) -> float:
        return self.nugget + self.partial_sill


def unit_semivariance(
    distances: ArrayLike,
    model: VariogramModel | str,
    range_m: float,
) -> FloatArray | float:
    """Evaluate the unit gstat Exp, Sph or Gau semivariogram."""
    h, scalar = _distances(distances)
    if not np.isfinite(range_m) or range_m <= 0:
        raise ValueError("O alcance deve ser positivo e finito.")

    model = _model(model)
    ratio = h / float(range_m)
    if model is VariogramModel.EXPONENTIAL:
        result = 1.0 - np.exp(-ratio)
    elif model is VariogramModel.SPHERICAL:
        result = np.where(h >= range_m, 1.0, ratio * (1.5 - 0.5 * ratio**2))
    else:
        result = 1.0 - np.exp(-(ratio**2))
    result = np.where(h == 0.0, 0.0, result)
    return _return_shape(result, scalar)


def semivariance(distances: ArrayLike, parameters: VariogramParameters) -> FloatArray | float:
    """Evaluate nugget plus one structural component using gstat semantics."""
    h, scalar = _distances(distances)
    structural = np.asarray(
        unit_semivariance(h, parameters.model, parameters.range_m),
        dtype=np.float64,
    )
    result = parameters.partial_sill * structural
    result = result + np.where(h == 0.0, 0.0, parameters.nugget)
    return _return_shape(result, scalar)


def covariance(distances: ArrayLike, parameters: VariogramParameters) -> FloatArray | float:
    """Return the covariance implied by the bounded variogram model."""
    result = parameters.total_sill - np.asarray(semivariance(distances, parameters))
    return _return_shape(result, np.asarray(distances).ndim == 0)


def gstat_range_derivative(
    distances: ArrayLike,
    model: VariogramModel | str,
    range_m: float,
) -> FloatArray | float:
    """Derivative used by gstat's historical Gauss-Newton fitter.

    The Gaussian expression intentionally follows gstat 2.1-6. It differs
    from the analytical derivative of the displayed Gaussian curve and is
    required to reproduce the existing fitting trajectory.
    """
    h, scalar = _distances(distances)
    if not np.isfinite(range_m) or range_m <= 0:
        raise ValueError("O alcance deve ser positivo e finito.")

    model = _model(model)
    ratio = h / float(range_m)
    if model is VariogramModel.EXPONENTIAL:
        result = (-h / range_m**2) * np.exp(-ratio)
    elif model is VariogramModel.SPHERICAL:
        result = np.where(
            h > range_m,
            0.0,
            1.5 * (h / range_m**2) * (-1.0 + h**2 / range_m**2),
        )
    else:
        result = (-ratio / range_m) * np.exp(-(ratio**2))
    result = np.where(h == 0.0, 0.0, result)
    return _return_shape(result, scalar)
