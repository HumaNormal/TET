"""Evaluate TET BD-rate from measured VCM points, not mock arrays.

Example:
    python fast_bdrate.py --input outputs/vvc_qp_sweep/measurements.csv \\
        --output outputs/vvc_qp_sweep/bd_rate_summary.json --qp-profile mpeg-vcm6
"""

from __future__ import annotations

import sys

from scripts.evaluate_bd_rate import main as evaluate_bd_rate


if __name__ == "__main__":
    evaluate_bd_rate(["--tet-mode", *sys.argv[1:]])
