# Local ground-truth VVC pipeline

This repository no longer generates pseudo-labels in `prepare_phase2a_dataset.py`
or accepts pseudo-label manifests in `evaluate_vvc_qp_sweep.py`.

Place the official annotation file at
`data/annotations/basketballpass_official_instances.json` (or update
`phase2a.ground_truth.annotations` in `configs/mac_smoke.yaml`). It must be a
COCO instances JSON containing `images`, `annotations`, and `categories`.
Every selected file from the train and validation selections must occur in
`images`; boxes use COCO `[x, y, width, height]` coordinates in the original
source frame. Category IDs must match the detector's label IDs.

Run the local pipeline after providing the annotation file:

```bash
.venv/bin/python scripts/prepare_phase2a_dataset.py --overwrite
.venv/bin/python scripts/train_phase5_tet.py --config configs/mac_smoke.yaml
.venv/bin/python scripts/evaluate_vvc_qp_sweep.py
.venv/bin/python scripts/prepare_measurements.py validate \
  --input outputs/vvc_qp_sweep/measurements.csv
.venv/bin/python scripts/evaluate_bd_rate.py \
  --input outputs/vvc_qp_sweep/measurements.csv \
  --anchor anchor --test test --qp-profile mpeg-vcm6 \
  --output outputs/vvc_qp_sweep/bd_rate_summary.json
```

The evaluator calculates COCO bbox AP@[0.50:0.95], 101 recall points and
maxDet=100. It emits a BD-rate only if both measured rate--mAP curves are
strictly monotonic and overlap; it never drops or adjusts points to force a
result.
