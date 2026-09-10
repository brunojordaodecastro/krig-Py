from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Mapping, Sequence


class ConfigError(ValueError):
    """Raised when operational configuration is incomplete or inconsistent."""


class Transformation(StrEnum):
    ORIGINAL = "original"
    LOG = "log"
    LOG1P = "log1p"


class VariogramModel(StrEnum):
    EXPONENTIAL = "Exp"
    SPHERICAL = "Sph"
    GAUSSIAN = "Gau"


def _required(mapping: Mapping[str, Any], key: str) -> Any:
    if key not in mapping:
        raise ConfigError(f"Parametro obrigatorio ausente: {key}")
    return mapping[key]


def _mapping(mapping: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = _required(mapping, key)
    if not isinstance(value, Mapping):
        raise ConfigError(f"O parametro {key} deve ser um bloco de configuracao.")
    return value


def _positive_int(value: Any, key: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"O parametro {key} deve ser um inteiro positivo.")
    return value


def _positive_float(value: Any, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ConfigError(f"O parametro {key} deve ser numerico e positivo.")
    return float(value)


def _boolean(value: Any, key: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"O parametro {key} deve ser verdadeiro ou falso.")
    return value


def _enum(value: Any, enum_type: type[StrEnum], key: str) -> StrEnum:
    try:
        return enum_type(value)
    except (TypeError, ValueError) as error:
        allowed = ", ".join(item.value for item in enum_type)
        raise ConfigError(f"Valor invalido para {key}. Permitidos: {allowed}.") from error


def _models(value: Any, key: str) -> tuple[VariogramModel, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or not value:
        raise ConfigError(f"O parametro {key} deve conter ao menos um modelo.")
    return tuple(_enum(item, VariogramModel, key) for item in value)


def _max_distance(value: Any, key: str) -> float | None:
    if value == "sem_limite":
        return None
    return _positive_float(value, key)


@dataclass(frozen=True, slots=True)
class CrossValidationConfig:
    folds: int
    seed: int
    nmin: int
    nmax: int
    max_distance: float | None

    def __post_init__(self) -> None:
        if not 3 <= self.folds <= 10:
            raise ConfigError("validacao_cruzada.numero_folds deve ficar entre 3 e 10.")
        if self.nmin > self.nmax:
            raise ConfigError("validacao_cruzada.nmin nao pode exceder nmax.")


@dataclass(frozen=True, slots=True)
class KrigingConfig:
    prediction_mode: str
    initial_transformation: Transformation
    initial_model: VariogramModel
    resolution_m: float
    nmin: int
    nmax: int
    max_distance: float | None
    block_size: int
    adaptive_hardware: bool
    max_workers: int
    nodata: float

    def __post_init__(self) -> None:
        if self.nmin > self.nmax:
            raise ConfigError("krigagem_padrao.nmin nao pode exceder nmax.")


@dataclass(frozen=True, slots=True)
class AutomaticFlowConfig:
    enabled: bool
    preferred_transformation: Transformation
    default_cutoff: str
    use_suggested_classes: bool
    class_limit: int
    models: tuple[VariogramModel, ...]
    moran_k_candidates: tuple[int, ...]
    require_connected_neighborhood: bool
    minimum_model_coverage: float
    consolidate_targets: bool
    build_final_package: bool

    def __post_init__(self) -> None:
        if not self.moran_k_candidates:
            raise ConfigError("fluxo_automatico.moran_k_candidatos nao pode ser vazio.")
        if not 0 <= self.minimum_model_coverage <= 100:
            raise ConfigError("fluxo_automatico.cobertura_minima_modelo deve estar entre 0 e 100.")


@dataclass(frozen=True, slots=True)
class AppConfig:
    require_metric_crs: bool
    buffer_m: float
    moran_k: int
    variogram_models: tuple[VariogramModel, ...]
    default_variogram_cutoff: str
    variogram_classes: int
    minimum_variogram_points: int
    minimum_fit_classes: int
    cross_validation: CrossValidationConfig
    kriging: KrigingConfig
    automatic_flow: AutomaticFlowConfig
    max_vector_grid_cells: int
    moderate_relation_cost: int
    high_relation_cost: int
    very_high_relation_cost: int
    use_saga: bool
    remove_outliers_automatically: bool
    use_heavy_interface: bool
    variogram_step_m: float | None = None
    variogram_max_distance_m: float | None = None

    def __post_init__(self) -> None:
        costs = (
            self.moderate_relation_cost,
            self.high_relation_cost,
            self.very_high_relation_cost,
        )
        if costs != tuple(sorted(costs)) or len(set(costs)) != len(costs):
            raise ConfigError("Os limites de custo devem ser estritamente crescentes.")
        if not set(self.automatic_flow.models).issubset(self.variogram_models):
            raise ConfigError("O fluxo automatico contem modelo fora da lista geral.")
        if self.variogram_step_m is not None and self.variogram_step_m <= 0:
            raise ConfigError("variogram_step_m deve ser positivo quando informado.")
        if self.variogram_max_distance_m is not None and self.variogram_max_distance_m <= 0:
            raise ConfigError("variogram_max_distance_m deve ser positivo quando informado.")
        if (
            self.variogram_step_m is not None
            and self.variogram_max_distance_m is not None
            and self.variogram_step_m > self.variogram_max_distance_m
        ):
            raise ConfigError("O passo do semivariograma nao pode superar a distancia maxima.")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> AppConfig:
        validation = _mapping(raw, "validacao_cruzada")
        kriging = _mapping(raw, "krigagem_padrao")
        automatic = _mapping(raw, "fluxo_automatico")

        validation_config = CrossValidationConfig(
            folds=_positive_int(_required(validation, "numero_folds"), "validacao_cruzada.numero_folds"),
            seed=_positive_int(_required(validation, "semente"), "validacao_cruzada.semente"),
            nmin=_positive_int(_required(validation, "nmin"), "validacao_cruzada.nmin"),
            nmax=_positive_int(_required(validation, "nmax"), "validacao_cruzada.nmax"),
            max_distance=_max_distance(_required(validation, "maxdist"), "validacao_cruzada.maxdist"),
        )
        kriging_config = KrigingConfig(
            prediction_mode=str(_required(kriging, "modo_predicao")),
            initial_transformation=_enum(
                _required(kriging, "transformacao_inicial"),
                Transformation,
                "krigagem_padrao.transformacao_inicial",
            ),
            initial_model=_enum(
                _required(kriging, "modelo_inicial"),
                VariogramModel,
                "krigagem_padrao.modelo_inicial",
            ),
            resolution_m=_positive_float(_required(kriging, "resolucao_m"), "krigagem_padrao.resolucao_m"),
            nmin=_positive_int(_required(kriging, "nmin"), "krigagem_padrao.nmin"),
            nmax=_positive_int(_required(kriging, "nmax"), "krigagem_padrao.nmax"),
            max_distance=_max_distance(_required(kriging, "maxdist"), "krigagem_padrao.maxdist"),
            block_size=_positive_int(_required(kriging, "tamanho_bloco"), "krigagem_padrao.tamanho_bloco"),
            adaptive_hardware=_boolean(
                _required(kriging, "adaptar_hardware"), "krigagem_padrao.adaptar_hardware"
            ),
            max_workers=_positive_int(_required(kriging, "max_workers"), "krigagem_padrao.max_workers"),
            nodata=float(_required(kriging, "nodata")),
        )
        k_candidates_raw = _required(automatic, "moran_k_candidatos")
        if isinstance(k_candidates_raw, (str, bytes)) or not isinstance(k_candidates_raw, Sequence):
            raise ConfigError("fluxo_automatico.moran_k_candidatos deve ser uma lista.")
        automatic_config = AutomaticFlowConfig(
            enabled=_boolean(_required(automatic, "ativo"), "fluxo_automatico.ativo"),
            preferred_transformation=_enum(
                _required(automatic, "preferir_transformacao"),
                Transformation,
                "fluxo_automatico.preferir_transformacao",
            ),
            default_cutoff=str(_required(automatic, "cutoff_padrao")),
            use_suggested_classes=_boolean(
                _required(automatic, "usar_classes_sugeridas"),
                "fluxo_automatico.usar_classes_sugeridas",
            ),
            class_limit=_positive_int(_required(automatic, "limite_classes"), "fluxo_automatico.limite_classes"),
            models=_models(_required(automatic, "modelos"), "fluxo_automatico.modelos"),
            moran_k_candidates=tuple(
                _positive_int(value, "fluxo_automatico.moran_k_candidatos") for value in k_candidates_raw
            ),
            require_connected_neighborhood=_boolean(
                _required(automatic, "exigir_vizinhanca_conectada"),
                "fluxo_automatico.exigir_vizinhanca_conectada",
            ),
            minimum_model_coverage=float(_required(automatic, "cobertura_minima_modelo")),
            consolidate_targets=_boolean(
                _required(automatic, "consolidar_alvos"),
                "fluxo_automatico.consolidar_alvos",
            ),
            build_final_package=_boolean(
                _required(automatic, "gerar_pacote_final"),
                "fluxo_automatico.gerar_pacote_final",
            ),
        )

        return cls(
            require_metric_crs=_boolean(_required(raw, "crs_obrigatorio_metros"), "crs_obrigatorio_metros"),
            buffer_m=_positive_float(_required(raw, "buffer_metros"), "buffer_metros"),
            moran_k=_positive_int(_required(raw, "k_moran"), "k_moran"),
            variogram_models=_models(_required(raw, "modelos_variograma"), "modelos_variograma"),
            default_variogram_cutoff=str(_required(raw, "cutoff_padrao")),
            variogram_classes=_positive_int(_required(raw, "classes_variograma"), "classes_variograma"),
            minimum_variogram_points=_positive_int(
                _required(raw, "min_pontos_variograma"), "min_pontos_variograma"
            ),
            minimum_fit_classes=_positive_int(_required(raw, "min_classes_ajuste"), "min_classes_ajuste"),
            cross_validation=validation_config,
            kriging=kriging_config,
            automatic_flow=automatic_config,
            max_vector_grid_cells=_positive_int(
                _required(raw, "max_celulas_grid_vetorial"), "max_celulas_grid_vetorial"
            ),
            moderate_relation_cost=_positive_int(
                _required(raw, "custo_relacoes_moderado"), "custo_relacoes_moderado"
            ),
            high_relation_cost=_positive_int(_required(raw, "custo_relacoes_alto"), "custo_relacoes_alto"),
            very_high_relation_cost=_positive_int(
                _required(raw, "custo_relacoes_muito_alto"), "custo_relacoes_muito_alto"
            ),
            use_saga=_boolean(_required(raw, "usar_saga"), "usar_saga"),
            remove_outliers_automatically=_boolean(
                _required(raw, "remover_outliers_automaticamente"), "remover_outliers_automaticamente"
            ),
            use_heavy_interface=_boolean(
                _required(raw, "usar_interface_pesada"), "usar_interface_pesada"
            ),
            variogram_step_m=(
                _positive_float(raw["passo_variograma_m"], "passo_variograma_m")
                if raw.get("passo_variograma_m") is not None
                else None
            ),
            variogram_max_distance_m=(
                _positive_float(
                    raw["distancia_maxima_variograma_m"],
                    "distancia_maxima_variograma_m",
                )
                if raw.get("distancia_maxima_variograma_m") is not None
                else None
            ),
        )
