"""Runtime configuration helpers."""

import os
import random
from typing import Any

import numpy as np
import torch


def configure_runtime(config: dict[str, Any]) -> torch.device:
    """Configure random seeds, CPU threads, and execution device."""
    seed = int(config["project"]["seed"])
    cpu_threads = int(config["runtime"]["cpu_threads"])
    requested_device = str(config["runtime"]["device"]).lower()

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.set_num_threads(max(1, cpu_threads))

    if requested_device != "cpu":
        raise ValueError(
            "This Mac Intel configuration currently supports only device='cpu'."
        )

    return torch.device("cpu")
