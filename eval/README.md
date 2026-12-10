# VisDrone evaluation

[Project setup](../README.md)

Evaluate any version of yolo model (YOLO26L, YOLO26n, YOLO26n-P2, YOLO26n-P2-s21222, etc)  with the ten original VisDrone classes. Use original test-dev annotations and run from the repository root.

## Run

```bash
python eval/eval_yolo26_visDrone.py --models /path/to/best.pt --images /path/to/test-dev/images --annotations /path/to/test-dev/annotations --configuration standard sahi --height 512 --width 640 --overlap 0.20 --device 0
```

- `standard`: full-image inference. `sahi`: tiled inference. Use either or both.
- Pass several checkpoints after `--models` to compare models.
- Use `--config fineTuning/finetune_config.yaml` instead of dimensions/overlap to reuse training settings.
- Add `--output /path/to/results` to change the destination, or `--reuse-predictions` to reuse a compatible cache.

## Results

Reports default to `../evaluation_results/<checkpoint>/<mode>/`. CSVs contain AP, mAP, detection and classification diagnostics by class and size, plus occlusion/truncation breakdowns. HTML files show confusion matrices for original and merged classes.

Merged classes are **Person**, **Twowheeler**, and **vehicle**. The `classification_evaluation/` reports measure classification only among detected objects.

For other datasets, see [UAVDT](evaluate_UAV/README.md) and [xView](../XVIEW/README.md). Use `--help` for all options.

## Files

| File | Purpose |
|---|---|
| `eval_yolo26_visDrone.py` | Evaluation command |
| `visdrone_reports.py` | CSV metrics and HTML confusion matrices |
| `full_scores.py`, `inference.py` | Model prediction and full class scores |
| `prediction_merging.py` | Duplicate prediction removal |
| `detection_metrics.py`, `gt_condition_metrics.py` | Metric calculations |
