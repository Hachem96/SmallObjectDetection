# UAVDT tools

[Global project guide](../../README.md)

Evaluate YOLO checkpoints on UAVDT: car, truck and bus.

## Evaluate a model

```bash
python eval/evaluate_UAV/eval_yolo26_uav.py \
  --models /path/to/best.pt \
  --dataset /path/to/UAV_Dataset \
  --configuration standard sahi \
  --height 512 --width 640 --overlap-percent 20 \
  --device 0
```

- `standard` uses the full image; `sahi` uses overlapping tiles.
- Evaluation covers car, truck and bus, with results by size and dataset attributes.
- The dataset must contain `UAV-benchmark-M/`, `UAV-benchmark-MOTD_v1.0/GT/`
  and `M_attr/test/`.
- Class names are read from the checkpoint. Use `--class-ids CAR TRUCK BUS`
  if your model uses custom names.
- Use `--output` to change the results folder, or `--reuse-predictions` to reuse
  saved predictions with the same inference settings.

Results are saved under:

```text
UAV_Dataset/evaluation_results/<model name>/<standard or sahi>/
```

Each model/configuration folder contains:

- **`metrics.csv`**: AP, MAP and GT counts by class, size and attribute.
  Columns: `class,size,attribute,value,AP,MAP,GT`.
- **`confusion_matrices.html`**: Five matrices: overall, small, medium, large
  and X_large. Missed or below-cutoff objects appear in the background column.

AP uses IoU 0.50; MAP averages 0.05, 0.10, ..., 0.95. Matching uses IoU >= 0.50.
`--classification-conf` affects only the matrices; AP/MAP use all saved class
predictions. Caches are kept separately in `evaluation_results/.prediction_cache/`.

## Export a high-altitude subset

```bash
python eval/evaluate_UAV/extract_uav_subset.py \
  --root /path/to/UAV_Dataset --output /path/to/subset --size 200 --seed 42
```

Selects up to 200 images from high-altitude sequences and copies their
annotations. The output must be new or empty. Add `--split train`, `--split test`
or `--dry-run` as needed; the default includes both splits.

## Predict one image

Set the image path, checkpoint and prediction settings in `testOneImageUAV.py`,
then run:

```bash
python eval/evaluate_UAV/testOneImageUAV.py
```

The script saves an annotated image. Relative paths in its settings are resolved
from the script's folder.

Use `--help` on the evaluation and subset-export scripts for all options.
