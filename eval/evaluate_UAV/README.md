# UAVDT evaluation

[Project guide](../../README.md) · [Evaluation guide](../README.md)

Evaluate vehicle detection on UAVDT:

- Compare full-image and tiled inference for car, truck, and bus.
- Export metrics by size, weather, altitude, camera view, and object attributes.
- Create a high-altitude subset or visualize predictions on an image.

## 1. Set up the environment and dataset

Use the environment and dataset links in the [project guide](../../README.md). Run commands from the **repository root** and replace example paths with your own.

The dataset root must contain images, ground-truth annotations, and test-sequence attributes:

```text
UAV_Dataset/
  UAV-benchmark-M/
  UAV-benchmark-MOTD_v1.0/
    GT/
  M_attr/
    test/
```

Class names are read from the checkpoint. If it uses custom names, supply `--class-ids CAR TRUCK BUS` with the three corresponding numeric output indices.

## 2. Evaluate a checkpoint

```bash
python eval/evaluate_UAV/eval_yolo26_uav.py --models /path/to/best.pt --dataset /path/to/UAV_Dataset --configuration standard sahi --height 512 --width 640 --overlap-percent 20 --device 0
```

- `standard` uses full images; `sahi` uses overlapping tiles. Use either or both.
- Pass several checkpoints after `--models` to evaluate them sequentially.
- Use `--device cpu` for CPU inference.
- `--images`, `--annotations`, and `--attributes` override individual dataset locations. The attributes directory defines test membership.
- Use `--output` to choose another results root.

## 3. Read the results

Each checkpoint and mode receives a separate results directory:

```text
<UAVDT root>/evaluation_results/<checkpoint stem>/<standard or sahi>/
  metrics.csv
  metrics_merged.csv
  confusion_matrices.html
  confusion_matrices_merged.html
```

AP uses IoU 0.50. MAP averages IoU thresholds 0.05, 0.10, ..., 0.95, rather than the common mAP50–95 range. AP/MAP are calculated for size groups; attribute-specific rows leave them blank.

Ground-truth-based diagnostics select the highest-IoU prediction with **IoU > 0.50**, without a classification confidence cutoff. Ties prefer higher confidence, then prediction index. Each ground-truth object matches independently.

The HTML contains an overall confusion matrix and one matrix for each size group. Rows are true classes and columns are predicted classes. Missed ground truth appears in the background column; unmatched predictions are excluded. `--classification-conf` is a compatibility option and does not apply a cutoff to these matrices.

The `_merged` files remap car, truck, and bus into a single `vehicle` class and provide the corresponding metrics and matrices.

Detection percentage measures localization regardless of class. Class recall and weighted accuracy include missed ground truth in their denominator. These diagnostics are percentages from 0 to 100; AP/MAP range from 0 to 1.

The CSV columns are:

```text
class,size,attribute,value,AP,MAP,GT,class recall,weighted accuracy,percentage Detection (ignore class),correct GT,detected GT,occlusion,out_of_view
```

## 4. Reuse predictions

Add `--reuse-predictions` to load a saved cache with the same checkpoint and inference settings. Caches are kept separately under:

```text
<UAVDT root>/evaluation_results/.prediction_cache/
```

If the cache is missing or incompatible, run again without this option.

## 5. Export a high-altitude subset

```bash
python eval/evaluate_UAV/extract_uav_subset.py --root /path/to/UAV_Dataset --output /path/to/new_subset --size 200 --seed 42
```

This copies up to 200 images from high-altitude sequences and their annotations. The output directory must be new or empty. Use `--dry-run` to preview selection. Add `--split train` or `--split test` to limit the source split; the default includes both.

## 6. Visualize one image

Edit the image path, checkpoint, and prediction settings at the top of `eval/evaluate_UAV/testOneImageUAV.py`, then run:

```bash
python eval/evaluate_UAV/testOneImageUAV.py
```

The script saves an annotated image. Relative paths in its settings resolve from the script's folder.

Use `--help` on the evaluation and subset-export entrypoints for their full option lists.

## Reference: size groups

Sizes use ground-truth box area in original image pixels.

| Size | Area in pixels squared |
|---|---|
| `small` | 0 to less than 256 |
| `medium` | 256 to less than 1024 |
| `large` | 1024 to less than 4096 |
| `X_large` | 4096 or more |

## Reference: scripts and modules

| File | Purpose |
|---|---|
| `eval_yolo26_uav.py` | Evaluate checkpoints on the UAVDT test sequences |
| `extract_uav_subset.py` | Copy a reproducible high-altitude image subset |
| `testOneImageUAV.py` | Visualize predictions using editable script settings |
| `reporting.py` | Write metrics and confusion matrices |
