"""Compatibility command for measured TET BD-rate evaluation.

The hand-written Anchor/VVC bitrate arrays were mock data and are removed.
"""

from __future__ import annotations

import sys

from scripts.evaluate_bd_rate import main as evaluate_bd_rate


if __name__ == "__main__":
    evaluate_bd_rate(["--tet-mode", *sys.argv[1:]])
