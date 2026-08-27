"""Evaluate a completed TET--VCM measurement sheet.

This command deliberately does not fabricate bitstreams, predictions, timing,
or task metrics.  Generate measured operating points with
``scripts/evaluate_vvc_qp_sweep.py`` (or an equivalent real codec pipeline),
then run this command to validate and calculate BD-rate.

Example:
    .venv/bin/python scripts/run_full_vcm_pipeline.py \\
        --input outputs/vvc_qp_sweep/measurements.csv \\
        --output outputs/vvc_qp_sweep/bd_rate_summary.json \\
        --qp-profile mpeg-vcm6
"""

from __future__ import annotations

import sys

from evaluate_bd_rate import main as evaluate_bd_rate


if __name__ == "__main__":
    evaluate_bd_rate(["--tet-mode", *sys.argv[1:]])
