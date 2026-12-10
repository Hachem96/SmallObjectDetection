# Small-object detection with YOLO26

Training and evaluation tools for small objects in aerial images:

- Prepare VisDrone data as overlapping tiles and fine-tune YOLO26 models.
- Build **YOLO26n-P2** and train the modified **YOLO26n-P2-s21222** architecture.
- Evaluate these models on **VisDrone**, **UAVDT**, and **xView**, using full images or tiled inference.
- Fine-tune on the ten VisDrone classes plus one xView target class, then evaluate each dataset separately.
- Export AP, mAP, detection recall, and confusion matrices, with class, size (small, medium, large, Xlarge), and dataset-attribute breakdowns.

## 1. Get the data

Download [VisDrone-DET](https://github.com/VisDrone/VisDrone-Dataset) train, validation, and test-dev. Keep the original `images/` and `annotations/` folders in each split.

Other evaluation datasets: [UAVDT](https://zenodo.org/records/14575517) and [xView](https://xviewdataset.org/). The xView training workflow uses the DatasetNinja export.

## 2. Set up Python

Run commands from the repository root:

```bash
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in PowerShell, or `source .venv/bin/activate` in Linux/WSL. Then install:

```bash
python -m pip install ultralytics opencv-python numpy pandas PyYAML Pillow matplotlib
```

Use an Ultralytics version with YOLO26-P2 support and a CUDA-compatible PyTorch build for GPU training.

## 3. Prepare and fine-tune

Edit [fineTuning/finetune_config.yaml](fineTuning/finetune_config.yaml): set dataset paths, a separate `prepared_dataset` output, checkpoint/report locations, batch size, and device. Relative paths resolve from the repository root.

First step, download yolo26 check points for fine tuning
```bash
python fineTuning/download_list_yoloModels.py --models yolo26n.pt --output-dir ../weights
```
Prepare the dataset for fine-tuning by splitting images into overlapping tiles with a specified width, height, and overlap, and converting their annotations into YOLO labels. See [finetune_config.yaml](fineTuning/finetune_config.yaml) for data preparation parameters and output paths.

```bash
python fineTuning/fineTune_yolo26_visDrone.py --config fineTuning/finetune_config.yaml --prepareData
```

Fine-tune a standard YOLO26 or YOLO26-P2 model on the prepared dataset.

Replace the checkpoint path with your model and adjust the training settings in fineTuning/finetune_config.yaml.

```bash
python fineTuning/fineTune_yolo26_visDrone.py --config fineTuning/finetune_config.yaml --models /path/to/checkpoint.pt
```

Fine tune the modified architecture of YOLO26n-P2 model.

The script always builds the complete modified architecture, including the P2 detection head, and accepts either initialization checkpoint:

- YOLO26n: transfers compatible weights; P2-specific layers start with fresh weights.
- YOLO26n-P2: also transfers compatible P2 weights; these are already learned only if the checkpoint was previously trained.

```bash
python fineTuning/fineTune_yolo26_s21222.py --config fineTuning/finetune_config.yaml --weights ../weights/yolo26n.pt
```
To resume an existing s21222 run, use a checkpoint with optimizer state and set the total target number of epochs:
```bash
python fineTuning/fineTune_yolo26_s21222.py --config fineTuning/finetune_config.yaml --resume-training true --checkpoint /path/to/last.pt --epochs 100
```

## 4. Evaluate

For a ten-class VisDrone checkpoint, including YOLO26n-P2 or YOLO26n-P2-s21222:

```bash
python eval/eval_yolo26_visDrone.py --models /path/to/best.pt --images /path/to/test-dev/images --annotations /path/to/test-dev/annotations --config fineTuning/finetune_config.yaml --configuration standard sahi --device 0 --output /path/to/results
```

`standard` uses full images; `sahi` uses overlapping tiles. Use either or both.

For more information about evaluation options and output files, see the [evaluation guide](eval/README.md).

Use the [UAVDT guide](eval/evaluate_UAV/README.md) or [xView guide](XVIEW/README.md) for evaluation on those datasets and xView target-class training. Replace example paths with your own; use `--device cpu` for CPU inference.

## Results

All scores below are percentages. **AP / mAP** cells show AP at IoU 0.50 and mAP over IoU 0.50–0.95.

### VisDrone

Evaluation uses **VisDrone2019-DET test-dev**: 1,610 images and 75,102 annotated objects, with tiled inference and 20% overlap.

Object size is the ground-truth bounding-box area in original image pixels:

| Size | Area (pixels²) | Objects |
|---|---|---|
| Small | < 16 × 16 | 27,341 |
| Medium | 16 × 16 to < 32 × 32 | 23,475 |
| Large | 32 × 32 to < 64 × 64 | 17,036 |
| X-large | ≥ 64 × 64 | 7,250 |

#### Ten original classes

| Model | Input H × W | Overall AP / mAP | Small | Medium | Large | X-large |
|---|---|---|---|---|---|---|
| YOLO26n | 640 × 640 | 38.99 / 22.24 | 17.25 / 6.25 | 36.36 / 17.57 | 54.01 / 32.07 | 58.81 / 38.34 |
| YOLO26n-P2 | 640 × 640 | 40.48 / 23.09 | 18.71 / 6.93 | 38.16 / 18.69 | 54.78 / 32.80 | 57.34 / 38.37 |
| YOLO26n-P2-s21222 | 512 × 640 | 44.34 / 25.57 | 23.96 / 9.36 | 41.85 / 21.32 | 57.51 / 35.33 | 59.04 / 39.60 |
| YOLO26m-P2 | 512 × 640 | 43.10 / 25.10 | 22.91 / 9.22 | 41.70 / 21.44 | 57.07 / 35.50 | 56.54 / 38.17 |
| YOLO26l-P2 | 512 × 640 | 45.98 / 27.18 | 24.86 / 10.03 | 44.34 / 23.31 | 60.11 / 37.82 | 61.26 / 42.30 |

Per-class results across all object sizes (AP / mAP):

| Class | YOLO26n | YOLO26n-P2 | YOLO26n-P2-s21222 | YOLO26m-P2 | YOLO26l-P2 |
|---|---|---|---|---|---|
| pedestrian | 41.73 / 17.10 | 44.61 / 18.24 | 52.34 / 22.10 | 49.40 / 21.02 | 52.52 / 22.63 |
| people | 24.25 / 8.50 | 29.04 / 10.27 | 34.17 / 12.60 | 31.93 / 11.66 | 34.80 / 13.33 |
| bicycle | 17.60 / 7.38 | 17.98 / 7.88 | 21.99 / 10.33 | 23.45 / 10.81 | 25.30 / 12.22 |
| car | 77.66 / 49.64 | 78.65 / 50.40 | 82.66 / 53.45 | 82.72 / 54.71 | 83.85 / 55.50 |
| van | 36.35 / 25.91 | 37.99 / 26.86 | 39.56 / 28.64 | 40.20 / 28.97 | 42.83 / 31.17 |
| truck | 42.71 / 26.78 | 44.72 / 28.30 | 47.78 / 30.58 | 46.41 / 30.33 | 51.79 / 34.72 |
| tricycle | 28.34 / 15.93 | 28.40 / 15.91 | 30.16 / 17.61 | 29.13 / 17.09 | 33.48 / 19.53 |
| awning-tricycle | 20.97 / 12.93 | 19.51 / 12.34 | 23.52 / 14.69 | 19.73 / 12.83 | 20.43 / 13.49 |
| bus | 55.95 / 39.85 | 58.32 / 41.15 | 60.73 / 43.09 | 58.70 / 41.66 | 61.92 / 45.03 |
| motor | 44.31 / 18.43 | 45.59 / 19.52 | 50.46 / 22.64 | 49.36 / 21.91 | 52.87 / 24.16 |

#### Merged classes

Merging measures broader categories and reduces the effect of confusion between similar labels. Ground truth and predicted labels are mapped to three groups after prediction:

- **Person:** pedestrian and people.
- **Twowheeler:** bicycle, tricycle, awning-tricycle, and motor.
- **Vehicle:** car, van, truck, and bus.

| Model | Overall AP / mAP | Small | Medium | Large | X-large |
|---|---|---|---|---|---|
| YOLO26n | 56.90 / 29.76 | 36.31 / 12.16 | 68.00 / 32.83 | 78.71 / 45.72 | 80.19 / 52.14 |
| YOLO26n-P2 | 58.94 / 30.89 | 39.40 / 13.29 | 69.63 / 34.25 | 78.96 / 46.34 | 80.22 / 52.53 |
| YOLO26n-P2-s21222 | 64.18 / 34.12 | 46.69 / 16.65 | 74.16 / 37.94 | 81.69 / 49.01 | 79.19 / 52.17 |
| YOLO26m-P2 | 62.65 / 33.81 | 46.07 / 17.26 | 72.72 / 37.52 | 81.00 / 49.29 | 77.65 / 51.29 |
| YOLO26l-P2 | 65.14 / 35.44 | 48.99 / 18.22 | 75.18 / 39.48 | 82.96 / 50.87 | 80.75 / 54.15 |

| Merged class | YOLO26n | YOLO26n-P2 | YOLO26n-P2-s21222 | YOLO26m-P2 | YOLO26l-P2 |
|---|---|---|---|---|---|
| Person | 41.09 / 16.27 | 44.66 / 17.67 | 52.08 / 21.38 | 49.30 / 20.29 | 52.29 / 21.89 |
| Twowheeler | 48.81 / 21.23 | 50.42 / 22.44 | 54.37 / 25.15 | 52.51 / 24.19 | 56.01 / 26.49 |
| Vehicle | 80.81 / 51.78 | 81.74 / 52.55 | 86.11 / 55.82 | 86.14 / 56.95 | 87.11 / 57.95 |

### UAVDT

**YOLO26n-P2-s21222** is evaluated on 16,592 UAVDT test frames with 512 × 640 tiles and 20% overlap. Car, truck, and bus are evaluated separately or merged into one **Vehicle** class to measure vehicle detection without distinguishing vehicle types.

#### Overall comparison

| Classes | Objects | AP | mAP |
|---|---|---|---|
| Original: car, truck, bus | 375,884 | 38.53 | 19.84 |
| Merged: Vehicle | 375,884 | 69.18 | 31.60 |

#### Merged Vehicle class by size

| Size | Objects | AP | mAP |
|---|---|---|---|
| Small | 75,318 | 36.27 | 8.50 |
| Medium | 206,120 | 68.02 | 26.67 |
| Large | 74,387 | 88.89 | 54.23 |
| X-large | 20,059 | 80.66 | 57.27 |

### xView localization

The VisDrone-trained **YOLO26n-P2-s21222** is tested on 601,678 xView training-set objects across 60 classes. This measures **localization recall**, ignoring predicted labels, at IoU > 0.50. Images are resized before tiled inference.

| Image scale | Overall recall | Excavator recall | Cargo plane recall |
|---|---|---|---|
| Original | 39.98 | 70.09 | 11.70 |
| 1/2 | 20.99 | 56.97 | 12.95 |
| 1/4 | 3.47 | 17.61 | 25.49 |

### Fine-tuning one xView target class

The model learns **11 classes**: the original ten VisDrone classes plus excavator or cargo plane. Selected objects include training and validation sources, which are excluded from evaluation. Cargo-plane images are downsampled by 4 to obtain medium objects; excavator images retain their original resolution.

| Target | Selected objects | Test objects | New class AP / mAP | New class recall | VisDrone AP / mAP |
|---|---|---|---|---|---|
| Cargo plane | 413 | 305 | 55.98 / 23.79 | 83.61 | 43.70 / 25.12 |
| Cargo plane | 500 | 218 | 62.89 / 28.56 | 89.45 | 43.18 / 24.71 |
| Excavator | 400 | 446 | 8.30 / 3.74 | 70.63 | 43.98 / 25.31 |
| Excavator | 600 | 246 | 12.77 / 6.28 | 78.86 | 41.14 / 23.33 |

Possible reasons for the low excavator AP include:

- **Confusion with similar objects:** Some excavator predictions overlap equipment labeled as bulldozers, graders, or trucks.
- **Possible missing annotations:** Several unmatched predictions appear to cover excavator-like machinery, but their identity requires manual verification.
- **Localization errors and duplicate boxes:** Some predictions overlap real excavators insufficiently or detect the same object more than once.

## Folder guide

| Folder | Purpose |
|---|---|
| [fineTuning/](fineTuning/README.md) | Data preparation, standard/P2 models, s21222 training, and resume |
| [eval/](eval/README.md) | VisDrone evaluation and reports |
| [eval/evaluate_UAV/](eval/evaluate_UAV/README.md) | UAVDT evaluation |
| [XVIEW/](XVIEW/README.md) | xView evaluation and VisDrone + target-class training |
| [common/](common/README.md) | Shared classes, annotations, geometry, and input dimensions |
