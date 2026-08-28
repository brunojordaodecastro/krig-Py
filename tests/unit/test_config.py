from copy import deepcopy
from importlib.resources import files
import pytest
import yaml

from krigagem.config import load_config
from krigagem.domain import AppConfig, ConfigError, Transformation, VariogramModel


def _raw_defaults():
    return yaml.safe_load(
        files("krigagem.resources").joinpath("parametros.yml").read_text(encoding="utf-8")
    )


def test_default_config_preserves_validated_operational_values() -> None:
    config = load_config()

    assert config.require_metric_crs is True
    assert config.buffer_m == 1500
    assert config.variogram_models == (
        VariogramModel.EXPONENTIAL,
        VariogramModel.SPHERICAL,
        VariogramModel.GAUSSIAN,
    )
    assert config.cross_validation.seed == 20260723
    assert config.cross_validation.max_distance is None
    assert config.variogram_classes == 12
    assert config.cross_validation.nmin == 4
    assert config.kriging.nmin == 4
    assert config.kriging.initial_transformation is Transformation.LOG
    assert config.automatic_flow.preferred_transformation is Transformation.LOG
    assert config.automatic_flow.default_cutoff == "auto"
    assert config.kriging.resolution_m == 50
    assert config.kriging.block_size == 10000
    assert config.kriging.adaptive_hardware is True
    assert config.kriging.max_workers == 8
    assert config.kriging.nodata == -99999


def test_packaged_defaults_build_the_typed_configuration() -> None:
    assert AppConfig.from_mapping(_raw_defaults()) == load_config()


def test_inconsistent_neighborhood_is_rejected() -> None:
    raw = _raw_defaults()
    invalid = deepcopy(raw)
    invalid["krigagem_padrao"]["nmin"] = 20
    invalid["krigagem_padrao"]["nmax"] = 10

    with pytest.raises(ConfigError, match="nmin nao pode exceder nmax"):
        AppConfig.from_mapping(invalid)


def test_missing_required_value_is_rejected() -> None:
    raw = _raw_defaults()
    del raw["krigagem_padrao"]["nodata"]

    with pytest.raises(ConfigError, match="nodata"):
        AppConfig.from_mapping(raw)
