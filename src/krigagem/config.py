from __future__ import annotations

from importlib.resources import files
from pathlib import Path

import yaml

from krigagem.domain import AppConfig, ConfigError


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load and validate operational defaults without applying silent fallbacks."""
    if path is None:
        content = files("krigagem.resources").joinpath("parametros.yml").read_text(encoding="utf-8")
        source = "configuracao empacotada"
    else:
        config_path = Path(path)
        try:
            content = config_path.read_text(encoding="utf-8")
        except OSError as error:
            raise ConfigError(f"Nao foi possivel ler {config_path}: {error}") from error
        source = str(config_path)

    try:
        raw = yaml.safe_load(content)
    except yaml.YAMLError as error:
        raise ConfigError(f"YAML invalido em {source}: {error}") from error
    if not isinstance(raw, dict):
        raise ConfigError(f"A raiz de {source} deve ser um mapa YAML.")
    return AppConfig.from_mapping(raw)
