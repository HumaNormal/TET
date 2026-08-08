# Kaggle OpenImages MPEG-VCM pipeline

This pipeline is fail-closed: it will not replace missing Open Images data,
VTM-12.0, CTC configuration, detector weights, or measurements with dummy data.

```bash
python kaggle/openimages_vcm_pipeline.py audit-data \
  --dataset-root /kaggle/input/datasets/programmerrdai/open-images-v6 \
  --official-image-list /kaggle/input/YOUR_CTC_ASSETS/openimages_mpeg_5k.txt

python kaggle/openimages_vcm_pipeline.py check-tools \
  --vtm-config /kaggle/input/YOUR_CTC_ASSETS/encoder_intra_vtm12.cfg \
  --detector-checkpoint /kaggle/input/YOUR_CTC_ASSETS/openimages_detector.pt

python kaggle/openimages_vcm_pipeline.py init-measurements \
  --task-model YOUR_CTC_MODEL \
  --checkpoint-sha256 SHA256 \
  --output /kaggle/working/tet_vcm/measurements.csv

# Populate only from measured encoder/evaluator outputs, then:
python kaggle/openimages_vcm_pipeline.py evaluate-measurements \
  --input /kaggle/working/tet_vcm/measurements.csv \
  --output /kaggle/working/tet_vcm/bd_rate_summary.json
```

The Kaggle dataset provides Open Images V6 assets, not the official MPEG 5K
selection, VTM-12.0 binary/config, or CTC detector checkpoint. Those assets
must be attached separately for a publication-grade run.
