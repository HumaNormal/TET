# Rate–task evaluation protocol

The current JPEG/SSDLite experiment is a smoke-test PoC. It does not reproduce
the JVET-CTC OpenImages or SFU-HW claims.

## 1. Create the measurement sheet

Generate the complete 32-row experiment grid:

```bash
.venv/bin/python scripts/prepare_measurements.py init \
  --output measurements.csv \
  --qps 22 27 32 37 \
  --codec YOUR_CODEC_BUILD \
  --codec-config YOUR_CTC_CONFIG
```

The generated file contains OpenImages rows for RetinaNet, Faster R-CNN and
Mask R-CNN, plus placeholder SFU-HW rows. Replace the SFU-HW placeholder task
model, metric and sequence with the exact experiment definition.

Do not type a bitrate estimate. For video, collect the actual bitstream size
and duration, then let the tool derive bit/s:

```bash
.venv/bin/python scripts/prepare_measurements.py set \
  --input measurements.csv \
  --dataset SFU-HW \
  --sequence BasketballDrive \
  --task-model YOUR_TASK_MODEL \
  --method anchor \
  --qp 22 \
  --bitstream-bits 12345678 \
  --duration-seconds 10.0 \
  --frame-count 500 \
  --metric 0.381 \
  --decode-time-ms 12.4
```

For image experiments, pass the benchmark's consistently defined measured rate
directly with `--bitrate`. The metric must come from official annotation-based
evaluation, not pseudo-label retention.

Validate before calculating BD-rate:

```bash
.venv/bin/python scripts/prepare_measurements.py validate \
  --input measurements.csv
```

If decoder timing is intentionally unavailable, add
`--allow-missing-decode-time`. Missing bitrate or metric is never allowed.

## 2. Calculate BD-rate

To evaluate measurements produced by a real codec and task model, create one
CSV row per operating point using the schema in
`configs/bd_rate_input_example.csv`. Use the same bitrate unit within every
anchor/test comparison, and define `metric` so that larger values always mean
better task performance.

Run:

```bash
.venv/bin/python scripts/evaluate_bd_rate.py \
  --input measurements.csv \
  --anchor anchor \
  --test test \
  --tet-mode \
  --output outputs/metrics/bd_rate_summary.json
```

Interpretation:

- A negative BD-rate is a bitrate saving for `test` relative to `anchor`.
- At least four distinct QPs are mandatory for each curve.
- QP values, positive bitrate, monotonic metric samples, curve overlap, and
  duplicate QPs are validated before calculation.
- Interpolation uses PCHIP over natural-log bitrate on the common metric range.
- `--tet-mode` enforces the TET rate model: anchor and TET use the same
  measured bitstream at each QP, so `bitstream_bits`, duration, and derived
  bitrate must match; no side-information rate is permitted.
- `decode_time_ms` is optional. If supplied for every point, the output includes
  mean, median, p95, and test-versus-anchor mean-time overhead.

For a report-equivalent experiment, the CSV must be populated from the exact
datasets, annotations, RetinaNet/Faster R-CNN/Mask R-CNN checkpoints, codec
builds, QP sets, and common test conditions named in the source report.
End-to-end Python wall time is not decoder time.
