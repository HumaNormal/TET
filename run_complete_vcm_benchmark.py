"""Compatibility command for measured TET--VCM BD-rate evaluation.

The previous script synthesized a QP-to-bitrate curve and COCO predictions.
It is replaced by evaluation of measured bitstreams and task metrics.
"""

from __future__ import annotations

import sys

from scripts.evaluate_bd_rate import main as evaluate_bd_rate


if __name__ == "__main__":
    evaluate_bd_rate(["--tet-mode", *sys.argv[1:]])
