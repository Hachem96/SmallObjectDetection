# YOLO26 — VisDrone Evaluation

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
