# Small-object detection with YOLO26

This project provides a workflow for training and evaluating YOLO26 on small objects in aerial images. It includes tools to:

- Prepare VisDrone images and annotations as overlapping tiles.
- Fine-tune standard YOLO26 models or a modified nano P2 architecture (`s21222`) for small-object detection.
- Compare full-image and tiled inference, with metrics by class, object size, occlusion, and truncation.
- Inspect predictions and classification errors, and extend experiments to xView and UAVDT.

Start with the VisDrone workflow below. If you already have a trained checkpoint, go straight to [Step 4: Evaluate a checkpoint](#4-evaluate-a-checkpoint). Each source folder has a focused guide linked in the reference section at the end.

## 1. Download the dataset

Download **VisDrone-DET** from the [official VisDrone dataset repository](https://github.com/VisDrone/VisDrone-Dataset). Under **Task 1: Object Detection in Images**, get the training, validation, and test-dev sets. Use **test-dev** for evaluation because it includes ground-truth annotations.

Extract the datasets and keep their original `images/` and `annotations/` folders:

```text
visDrone/
  VisDrone2019-DET-train/
    images/
    annotations/
  VisDrone2019-DET-val/
    images/
    annotations/
  VisDrone2019-DET-test-dev/
    images/
    annotations/
```

You can store this directory anywhere; set its path in the training configuration. The preparation script converts the original annotations to YOLO labels, so no separate conversion step is needed.

For other experiments, see the [xView dataset](https://xviewdataset.org/) and the [UAVDT dataset download](https://zenodo.org/records/14575517). Their required local layouts are described in the guides linked at the end.

## 2. Set up the environment

Run all commands from the **repository root**. Create a Python environment:

```bash
python -m venv .venv
```

Activate it in your shell:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux / WSL / macOS
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install ultralytics opencv-python numpy pandas PyYAML Pillow matplotlib
```

Use an Ultralytics version that includes YOLO26. The modified P2 workflow also requires its `yolo26-p2.yaml` architecture. For GPU training, install a PyTorch build compatible with your CUDA setup and use `device: 0`; use `device: cpu` for CPU execution.

## 3. Prepare the data and fine-tune

### Configure your paths and training settings

Edit [fineTuning/finetune_config.yaml](fineTuning/finetune_config.yaml) before running preparation or training. Replace the existing machine-specific paths. For example:

```yaml
root: ../visDrone
prepared_dataset: ../visDrone_prepared_512x640
test_images: ../visDrone/VisDrone2019-DET-test-dev/images
test_annotations: ../visDrone/VisDrone2019-DET-test-dev/annotations
output_dir: ../weights/customSolutions
evaluation_dir: ../evaluation_results

input_height: 512
input_width: 640
overlap: 0.20
epochs: 100
batch: 2
device: 0
```

These are example values to update in the existing file; keep its other settings. Relative paths resolve from the working directory, which should be the repository root. On Windows, YAML paths can use forward slashes, such as `C:/datasets/visDrone`.

Keep `prepared_dataset` separate from the original dataset. Both input dimensions must be positive multiples of 32. Lower `batch` if you run out of GPU memory.

### Download a starting checkpoint

```bash
python fineTuning/download_list_yoloModels.py --models yolo26n.pt --output-dir ../weights
```

### Prepare the training and validation tiles

```bash
python fineTuning/fineTune_yolo26_visDrone.py --config fineTuning/finetune_config.yaml --prepareData
```

This creates the tiled images, YOLO labels, and `data.yaml` inside `prepared_dataset`, then exits. Only full tiles are saved, and only boxes strictly inside a tile are labeled. Images smaller than the tile are skipped. See the [fine-tuning guide](fineTuning/README.md) for the full cropping rules.

Run preparation again if you change the input dimensions or overlap. It replaces generated crops and caches in the configured output splits.

### Choose a training workflow

**Standard YOLO26 nano:**

```bash
python fineTuning/fineTune_yolo26_visDrone.py --config fineTuning/finetune_config.yaml --models ../weights/yolo26n.pt
```

**Modified nano P2 (`s21222`):**

```bash
python fineTuning/fineTune_yolo26_s21222.py --config fineTuning/finetune_config.yaml --weights ../weights/yolo26n.pt
```

The modified trainer creates its architecture automatically and transfers compatible weights from the standard nano checkpoint. Additional layers start with fresh weights. You can also initialize it from a compatible nano P2 checkpoint; see the [fine-tuning guide](fineTuning/README.md).

Both workflows use the prepared dataset and automatically evaluate the trained checkpoint on the configured test set. Training runs and saved checkpoints go under `output_dir`; automatic evaluation reports go under `evaluation_dir`.

To resume an interrupted **s21222** run:

```bash
python fineTuning/fineTune_yolo26_s21222.py --config fineTuning/finetune_config.yaml --resume-training true --checkpoint /path/to/run/weights/last.pt --epochs 100
```

Replace `/path/to/run/weights/last.pt` with your checkpoint. It must retain optimizer state. `--epochs 100` sets the total target, including completed epochs.

## 4. Evaluate a checkpoint

Use a checkpoint trained with the **ten original VisDrone classes in their original order**. Replace `/path/to/best.pt` with your trained model and adjust the dataset paths:

```bash
python eval/eval_yolo26_visDrone.py --models /path/to/best.pt --images ../visDrone/VisDrone2019-DET-test-dev/images --annotations ../visDrone/VisDrone2019-DET-test-dev/annotations --config fineTuning/finetune_config.yaml --configuration standard sahi --device 0 --output ../evaluation_results
```

- `standard` evaluates full images; `sahi` evaluates overlapping tiles. Use either mode alone or both for comparison.
- `--config` reuses the configured input height, width, and overlap. Image and annotation paths are supplied separately.
- Change `--device 0` to `--device cpu` for CPU inference.
- Add `--reuse-predictions` to reuse an existing compatible prediction cache.

Reports are saved separately for each checkpoint and inference mode:

```text
../evaluation_results/<checkpoint name>/<standard or sahi>/
```

Open `metrics_original.csv` for the ten-class results and `metrics_merged.csv` for the merged Person, Twowheeler, and vehicle results. HTML confusion matrices show classification errors; `classification_evaluation/` contains reports restricted to detected objects.

**Metric convention:** AP uses IoU 0.50. This project's MAP averages IoU thresholds 0.05, 0.10, ..., 0.95, so it differs from the common mAP50–95 convention. Detection percentage measures localization coverage regardless of class. See the [evaluation guide](eval/README.md) for report details.

## 5. Visualize predictions on one image

```bash
python eval/testOneImageVisDrone.py --image /path/to/image.jpg --model /path/to/best.pt --output ./prediction.jpg --device cpu --no-show
```

This saves an annotated image. Omit `--no-show` to open it after saving. Add `--height 512 --width 640 --overlap-percent 20` to set the tile dimensions and overlap explicitly.

Use `python <script-path> --help` to see an entrypoint's available options.

## Other workflows

- [Analyze classification errors](improveClassification/README.md) and compare confidence cutoffs selected on validation data.
- [Train with scheduled classification-loss weighting](fineTuning/improveClassification/README.md) using the existing s21222 pipeline.
- [Evaluate or fine-tune on xView](XVIEW/README.md), including adding one target class to a VisDrone model.
- [Evaluate on UAVDT](eval/evaluate_UAV/README.md) or export a high-altitude subset.

## Reference: folders and guides

| Folder | Purpose | Guide |
|---|---|---|
| `fineTuning/` | Checkpoint downloads, P2 initialization, VisDrone preparation, training, and resume | [Fine-tuning](fineTuning/README.md) |
| `fineTuning/improveClassification/` | Optional scheduled classification-loss weighting during training | [Classification-loss schedule](fineTuning/improveClassification/README.md) |
| `eval/` | VisDrone evaluation, reports, and prediction visualization | [VisDrone evaluation](eval/README.md) |
| `improveClassification/` | Classification-error analysis and confidence-threshold comparisons | [Classification analysis](improveClassification/README.md) |
| `XVIEW/` | xView detection evaluation and joint VisDrone/target-class fine-tuning | [xView workflows](XVIEW/README.md) |
| `eval/evaluate_UAV/` | UAVDT evaluation, subset export, and visualization | [UAVDT workflows](eval/evaluate_UAV/README.md) |
| `common/` | Shared class definitions, annotation loading, geometry, and dimensions | [Shared utilities](common/README.md) |

## Reference: main scripts

Paths below are relative to the repository root. Supporting modules are documented in the folder guides above.

| Script or configuration | Use it to |
|---|---|
| `fineTuning/finetune_config.yaml` | Set dataset paths, output locations, tile dimensions, and training settings |
| `fineTuning/download_list_yoloModels.py` | Download official YOLO26 checkpoints |
| `fineTuning/create_yolo26_p2.py` | Initialize a P2 checkpoint from standard weights and a supplied P2 architecture YAML |
| `fineTuning/fineTune_yolo26_visDrone.py` | Prepare VisDrone tiles or fine-tune standard checkpoints |
| `fineTuning/fineTune_yolo26_s21222.py` | Train or resume the modified nano P2 model |
| `eval/eval_yolo26_visDrone.py` | Evaluate a checkpoint using full-image or tiled inference |
| `eval/testOneImageVisDrone.py` | Save predictions drawn on a single image |
| `count_visdrone_sizes.py` | Count annotated objects by size |
| `count_visdrone_attributes.py` | Count annotated objects by dataset attributes |
