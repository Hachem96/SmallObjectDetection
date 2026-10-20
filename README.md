# YOLO26 — VisDrone Evaluation

Occlusion/truncation statistics and joint class × size × occlusion × truncation
evaluation are documented in [the attribute report](reports/visdrone_attributes/README.md).
Both original and merged VisDrone evaluators export
`metrics_class_size_occlusion_truncation.csv`; existing prediction caches can be
evaluated with `--reuse-predictions`.

The main `eval_yolo26_visDrone.py` now evaluates ten-class predictions in both
taxonomies automatically: the original ten classes and `Person` (pedestrian,
people), `Twowheeler` (bicycle, tricycle, awning-tricycle, motor), and `vehicle`
(car, van, truck, bus). It remaps saved class IDs while keeping boxes and scores;
no additional inference or NMS runs. Duplicate detections remain subject to
one-to-one matching. Original results keep their existing files and JSON keys.
Merged results are under `merged_classes` in `metrics.json`, in
`metrics_merged.csv`, `metrics_merged_classes.csv`, and
`metrics_merged_class_size_occlusion_truncation.csv`. The joint attribute CSV
contains both taxonomies, distinguished by its `taxonomy` column. Merged
ROC/FROC outputs are saved in the result folder's `merged_classes/` directory.

VisDrone evaluation also reports precision, recall, and detection accuracy at
**IoU >= 0.5 and confidence >= 0.5**, alongside TP, FP, FN and GT counts. These
are included for each class, each size, every class/size combination and overall
in `metrics.json` and the three existing CSV reports. Matching uses the same
class-aware assignments, ignored regions and crop eligibility as AP. Undefined
ratios are `null` in JSON and empty cells in CSV. Detection accuracy is explicitly
defined as `TP / (TP + FP + FN)`; it does not use a true-negative count.

Install `matplotlib` for plots (`pip install matplotlib`). Each model/configuration
directory receives `overall_roc_iou50.png`/`.svg`, `overall_froc_iou50.png`/`.svg`,
and threshold data in `overall_roc_froc_iou50.csv`. Both curves sweep confidence
at fixed IoU 0.5. The ROC measures confidence ranking of **returned prediction
boxes**, labeled TP or FP at the lowest available confidence; its TPR is
`TP(threshold)/TP(all returned)`, and its FPR is `FP(threshold)/FP(all returned)`.
This is a candidate ROC, not whole-dataset recall or a background-region ROC.
It excludes objects that produced no returned prediction and is undefined
without both TP and FP candidates. FROC shows actual detection recall
`TP(threshold)/GT` versus false positives per annotated image, including missed GT.

Keep the inference confidence floor low (`--conf 0.001` by default) for curves.
The fixed metrics always use confidence 0.5 independently of `--conf`; inference
floors above 0.5 are rejected. Curves cover only saved post-NMS detections. Reusing
caches preserves their predictions and original confidence floor when recorded;
caches without configuration metadata have unknown confidence coverage.

Validate with `python -m unittest test_visdrone_threshold_metrics`.

Both VisDrone and UAV evaluators accept separate crop height and width:

```bash
python eval_yolo26_visDrone.py --models /path/to/best.pt --images ../visDrone/VisDrone2019-DET-test-dev/images --annotations ../visDrone/VisDrone2019-DET-test-dev/annotations --configuration sahi --crop-height 512 --crop-width 640 --overlap-percent 20
python eval_yolo26_uav.py --models /path/to/best.pt --configuration sahi --crop-height 512 --crop-width 640 --overlap-percent 20
```

Alternatively, pass `--config finetune_config.yaml` to either evaluator to read
`input_height`, `input_width`, and `overlap`. Explicit CLI dimensions override
the config. `--input-height`/`--input-width` are aliases. Legacy `--crop-size 640`
still selects a square; do not combine it with the separate dimension flags.
Without flags or config, the default is 640 by 640.

Crop/model size uses **height, width** order. Standard inference defaults to
these dimensions too; `--imgsz 640` or `--imgsz 512 640` overrides only standard
inference. Rectangular predictions are padded to the configured target; use
multiples of 32 to avoid stride rounding. Reports record crop height, crop width,
and standard input size. Python callers can also pass `crop_height=512` and
`crop_width=640` to VisDrone's `run_model` or either evaluator's `predict_tiled`.

Evaluation keeps its existing edge-aligned final crops and evaluates smaller
images, unlike training preparation's full-crop stopping rule. This preserves
full-image coverage; final-edge overlap can exceed the nominal percentage.

SAHI GT retention is controlled by `--min-visible-fraction` (default `0.5`,
range `[0, 1]`), also available in `eval_yolo26_uav.py`. The visible intersection
area in pixels² divided by the original GT box area must meet this threshold
in at least one crop. Exactly the threshold is retained; zero-area fragments
are excluded. After merging predictions, each eligible object counts once,
using its original box and size. For example, `--min-visible-fraction 0.7`
requires 70% visible and allows at most 30% to be cut off. Standard inference
keeps the original GT. Runs record this setting in `configuration.json`.

VisDrone metric matching uses the same vectorized engine as the UAV evaluator:
overlaps are computed once per image/group for all nine IoU thresholds, with
progress for the 44 size/class groups. Dataset-specific ignore rules remain:
VisDrone category-0 regions use IoU at the evaluation threshold; UAV regions
use intersection/detection-area. Predictions are saved before metrics start.

To recalculate metrics without repeating inference, use the original output
directory and model stem, choosing a configuration with a saved cache:

```powershell
python eval_yolo26_visDrone.py --models weights/best.pt --images ../VisDrone/images --annotations ../VisDrone/annotations --output ./evaluation_results --configuration standard --reuse-predictions
```

For SAHI, also pass the original `--crop-size` and `--overlap`, and your intended
`--min-visible-fraction`. Cached detections are preserved; metric reports are
overwritten. Only reuse trusted `predictions.npy` files. Restart an existing
process to pick up the optimized code.

Evaluation of YOLO26 models on VisDrone with:

- Standard full-image inference
- SAHI-style `640×640` tiled inference
- `mAP@0.50`
- `mAP@0.50:0.90`
- Object-size breakdown:
  - Small: `< 16×16 px`
  - Medium: `16×16` to `32×32 px`
  - Large: `> 32×32 px`

The evaluation is performed independently for each object-size category.

## 1. Environment

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Recommended `requirements.txt`:

```text
ultralytics
opencv-python
numpy
pandas
Pillow
```

---

## 2. Prepare VisDrone

The expected dataset structure is:

```text
VisDrone2019-DET-test-dev/
├── images/
└── annotations/
```

Convert the VisDrone annotations to YOLO format:

```bash
python convert_visdrone.py \
    --dataset /data/VisDrone2019-DET-test-dev
```

This creates:

```text
VisDrone2019-DET-test-dev/
├── images/
├── annotations/
└── labels/
```

The evaluation uses the original annotations for the metric computation.

---

## 3. Download YOLO26 weights

The repository contains a weight-download script:

```text
download_weights.py
```

Modify the output path in the script, then run:

```bash
python download_weights.py
```

The expected checkpoints are:

```text
weights/
├── yolo26n_visdrone.pt
├── yolo26s_visdrone.pt
├── yolo26m_visdrone.pt
├── yolo26l_visdrone.pt
└── yolo26x_visdrone.pt
```

---

## 4. Run evaluation

### Standard inference

Full images are directly passed to YOLO26:

```bash
python evaluate_yolo26_visdrone.py \
    --models \
        weights/yolo26n_visdrone.pt \
        weights/yolo26s_visdrone.pt \
        weights/yolo26m_visdrone.pt \
        weights/yolo26l_visdrone.pt \
        weights/yolo26x_visdrone.pt \
    --images \
        /data/VisDrone2019-DET-test-dev/images \
    --annotations \
        /data/VisDrone2019-DET-test-dev/annotations \
    --configuration standard \
    --device 0
```

### SAHI-style inference

Images are divided into `640×640` crops. Predictions are mapped back to the original image coordinates and merged using class-aware NMS.

Default overlap: **20%**.

```bash
python evaluate_yolo26_visdrone.py \
    --models \
        weights/yolo26n_visdrone.pt \
        weights/yolo26s_visdrone.pt \
        weights/yolo26m_visdrone.pt \
        weights/yolo26l_visdrone.pt \
        weights/yolo26x_visdrone.pt \
    --images \
        /data/VisDrone2019-DET-test-dev/images \
    --annotations \
        /data/VisDrone2019-DET-test-dev/annotations \
    --configuration sahi \
    --overlap 0.20 \
    --device 0
```

### Run both configurations

```bash
python evaluate_yolo26_visdrone.py \
    --models \
        ../weights/yolo26n.pt \
        ../weights/yolo26s.pt \
        ../weights/yolo26m.pt \
        ../weights/yolo26l.pt \
        ../weights/yolo26x.pt \
    --images \
        ../VisDrone2019-DET-test-dev/images \
    --annotations \
        ../VisDrone2019-DET-test-dev/annotations \
    --configuration standard sahi \
    --overlap 0.20 \
    --device 0
```

---

## 5. Main options

| Argument | Default | Description |
|---|---:|---|
| `--models` | — | YOLO26 checkpoint(s) |
| `--images` | — | VisDrone images directory |
| `--annotations` | — | Original VisDrone annotations |
| `--configuration` | `standard sahi` | `standard`, `sahi`, or both |
| `--overlap` | `0.20` | SAHI crop overlap |
| `--crop-size` | `640` | Crop size |
| `--conf` | `0.001` | Detection confidence threshold |
| `--iou` | `0.7` | YOLO inference NMS IoU |
| `--merge-iou` | `0.5` | IoU for merging tiled detections |
| `--device` | — | GPU/CPU, e.g. `0` or `cpu` |

For example, to evaluate SAHI with 30% overlap:

```bash
python evaluate_yolo26_visdrone.py \
    --models weights/yolo26s_visdrone.pt \
    --images /data/VisDrone2019-DET-test-dev/images \
    --annotations /data/VisDrone2019-DET-test-dev/annotations \
    --configuration sahi \
    --overlap 0.30 \
    --device 0
```

## 6. Results

Results are saved under:

```text
evaluation_results/
└── <model>/
    ├── standard/
    │   ├── metrics.csv
    │   ├── metrics.json
    │   └── predictions.npy
    └── sahi/
        ├── metrics.csv
        ├── metrics.json
        └── predictions.npy
```

`metrics.csv` contains:

```text
size,mAP@0.50,mAP@0.50:0.90
small,...
medium,...
large,...
```

The main experiment therefore compares **YOLO26 model size × inference configuration × object size**.
