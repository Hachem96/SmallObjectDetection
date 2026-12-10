# UAVDT evaluation

[Project setup](../../README.md)

Evaluate YOLO26n-P2 and YOLO26n-P2-s21222 on **UAVDT's** **car, truck, and bus** classes. Run from the repository root.

Evaluation covers each original class and the merged **Vehicle** class, with results reported overall and by object size: **small, medium, large, and X-large**.

The dataset root must contain `UAV-benchmark-M/`, `UAV-benchmark-MOTD_v1.0/GT/`, and `M_attr/test/`.

## Run

```bash
python eval/evaluate_UAV/eval_yolo26_uav.py --models /path/to/best.pt --dataset /path/to/UAV_Dataset --configuration standard sahi --height 512 --width 640 --overlap-percent 20 --device 0
```

- Use `standard` for full images or `sahi` for tiles. 
- Class names are read from the checkpoint; use `--class-ids CAR TRUCK BUS` with numeric indices for custom names. 
- Add `--output` to choose another results root or `--reuse-predictions` to reuse a compatible cache.

## Results

Reports go to `uavDataset/evaluation_results/<checkpoint>/<mode>/`. CSVs contain AP, mAP, detection and classification diagnostics by class, size, and dataset attributes. HTML files contain confusion matrices. Files ending in `_merged` combine the three classes into `vehicle`.

Use `--help` for all options.

## Files

| File | Purpose |
|---|---|
| `eval_yolo26_uav.py` | UAVDT evaluation command |
| `reporting.py` | Metrics and confusion matrices |
