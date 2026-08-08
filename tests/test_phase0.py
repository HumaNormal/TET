"""Phase 0 tests for configuration and runtime initialization."""

from pathlib import Path

import torch

from tet_vcm.config import load_config
from tet_vcm.runtime import configure_runtime


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "mac_smoke.yaml"


def test_config_loads() -> None:
    config = load_config(CONFIG_PATH)

    assert config["runtime"]["device"] == "cpu"
    assert config["model"]["name"] == "ssdlite320_mobilenet_v3_large"
    assert config["tet"]["height"] == 16
    assert config["tet"]["width"] == 16


def test_runtime_uses_cpu() -> None:
    config = load_config(CONFIG_PATH)
    device = configure_runtime(config)

    assert device == torch.device("cpu")
    assert torch.get_num_threads() == 2
