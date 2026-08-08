"""Utilities for loading and validating YAML experiment configurations."""

from pathlib import Path
from typing import Any

import yaml


REQUIRED_TOP_LEVEL_KEYS = {
    "project",
    "runtime",
    "model",
    "dataset",
    "codec",
    "tet",
    "training",
    "paths",
}


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file and validate its top-level keys."""
    path = Path(config_path)

    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("The YAML configuration must contain a dictionary.")

    missing_keys = REQUIRED_TOP_LEVEL_KEYS.difference(config.keys())

    if missing_keys:
        missing_text = ", ".join(sorted(missing_keys))
        raise ValueError(f"Configuration is missing keys: {missing_text}")

    return config
