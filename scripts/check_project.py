"""Check that the Phase 0 project environment is configured correctly."""

from pathlib import Path
import platform
import sys

import numpy as np
import torch
import torchvision

from tet_vcm.config import load_config
from tet_vcm.runtime import configure_runtime


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "mac_smoke.yaml"


def main() -> None:
    config = load_config(CONFIG_PATH)
    device = configure_runtime(config)

    print("========== TET VCM PROJECT CHECK ==========")
    print("Project root:", PROJECT_ROOT)
    print("Config:", CONFIG_PATH)
    print("Experiment:", config["project"]["experiment_name"])

    print()
    print("========== ENVIRONMENT ==========")
    print("Python:", sys.version.split()[0])
    print("Executable:", sys.executable)
    print("Architecture:", platform.machine())
    print("NumPy:", np.__version__)
    print("PyTorch:", torch.__version__)
    print("Torchvision:", torchvision.__version__)

    print()
    print("========== RUNTIME ==========")
    print("Selected device:", device)
    print("CPU threads:", torch.get_num_threads())
    print("Random seed:", config["project"]["seed"])

    print()
    print("========== EXPERIMENT ==========")
    print("Model:", config["model"]["name"])
    print("Codec:", config["codec"]["type"])
    print("JPEG quality:", config["codec"]["jpeg_quality"])
    print(
        "TET shape:",
        (
            config["tet"]["channels"],
            config["tet"]["height"],
            config["tet"]["width"],
        ),
    )
    print("Training iterations:", config["training"]["iterations"])

    expected_python = PROJECT_ROOT / ".venv" / "bin" / "python3"
    actual_python = Path(sys.executable).resolve()

    if actual_python != expected_python.resolve():
        raise RuntimeError(
            "Wrong Python interpreter.\n"
            f"Expected: {expected_python}\n"
            f"Actual:   {actual_python}"
        )

    print()
    print("PROJECT CHECK: PASS")


if __name__ == "__main__":
    main()
