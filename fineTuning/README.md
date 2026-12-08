# YOLO26 fine-tuning

[Project guide](../README.md)

Prepare VisDrone data and train a YOLO26 detector. This folder supports:

- Fine-tuning standard YOLO26 checkpoints.
- Training a modified nano P2 model (`s21222`) with detection strides 2, 4, 8, and 16.
- Resuming s21222 training and evaluating the final checkpoint on VisDrone test-dev.

## 1. Set up the environment and data

Follow the [project setup](../README.md) to install dependencies and download VisDrone-DET. Run all commands below from the **repository root**.

Edit [finetune_config.yaml](finetune_config.yaml). Set these paths for your machine:

- `root`: directory containing the original VisDrone train and validation splits.
- `prepared_dataset`: a separate output directory for generated tiles and labels.
- `test_images` and `test_annotations`: original test-dev images and annotations.
- `output_dir`: training runs and checkpoints.
- `evaluation_dir`: reports generated after training.

Relative paths resolve from your working directory. Replace the checked-in machine-specific paths before starting.

Set the tile dimensions and training parameters in the same file:

```yaml
input_height: 512
input_width: 640
overlap: 0.20
epochs: 100
batch: 2
device: 0
```

Both dimensions must be positive multiples of 32. Use a fixed positive batch size; reduce it if GPU memory is insufficient. Set `device: cpu` for CPU execution.

## 2. Download a checkpoint

```bash
python fineTuning/download_list_yoloModels.py --models yolo26n.pt --output-dir ../weights
```

Use `--models` with several names to download several checkpoints. Running without arguments downloads all models listed by the script. Its default destination is `weights/` beside the repository.

## 3. Prepare the tiled dataset

```bash
python fineTuning/fineTune_yolo26_visDrone.py --config fineTuning/finetune_config.yaml --prepareData
```

This prepares training and validation tiles, writes `data.yaml` inside `prepared_dataset`, and exits without training. No separate annotation-conversion command is required.

The preparation rules are:

- Keep full tiles only. Skip images smaller than the tile and omit uncovered trailing strips.
- Start at zero on each axis with stride `round(tile_dimension * (1 - overlap))`.
- Label only positive-area boxes strictly inside all four tile edges. Boxes touching or crossing an edge are omitted from that tile's labels; pixels remain unchanged.
- Keep tiles with no surviving labels as background examples.

Rebuild after changing dimensions, overlap, or cropping rules. Preparation replaces generated `*_crop_*` images, labels, and caches in the configured output splits. Keep original data and generated data in separate trees.

Training validates preparation metadata and image dimensions. Old or mismatched prepared data must be regenerated.

## 4. Train a model

Choose one workflow using the prepared dataset.

### Standard YOLO26

```bash
python fineTuning/fineTune_yolo26_visDrone.py --config fineTuning/finetune_config.yaml --models ../weights/yolo26n.pt
```

Pass several paths after `--models` to train checkpoints sequentially.

### Modified nano P2: s21222

```bash
python fineTuning/fineTune_yolo26_s21222.py --config fineTuning/finetune_config.yaml --weights ../weights/yolo26n.pt
```

The script creates the modified architecture and transfers compatible weights from a standard nano or nano P2 checkpoint. Unmatched layers start with fresh weights. It requires the official YOLO26-P2 architecture in your installed Ultralytics package, or an explicit `--p2-yaml` path.

You may also initialize a P2 checkpoint separately:

```bash
python fineTuning/create_yolo26_p2.py --models ../weights/yolo26n.pt --yaml /path/to/yolo26-p2.yaml --output-dir ../weights_p2
```

Then pass `../weights_p2/yolo26n-p2.pt` to `--weights`. This is an initialized checkpoint with transferred weights, not a fully pretrained P2 model.

If `--weights` is omitted, s21222 searches local `weights_p2/` and `weights/` directories, preferring nano P2 weights. Supplying the path explicitly makes the starting point clear.

**Preparation option:** the standard trainer's `--prepareData` only prepares data. The s21222 trainer's `--prepareData` prepares data **and then trains and evaluates**.

## 5. Find checkpoints and reports

Both workflows save training runs and final checkpoints under `output_dir`. Run names include `HEIGHTxWIDTH`; run checkpoints are under `weights/best.pt` and `weights/last.pt`. The console prints the final checkpoint path.

After training, the best checkpoint is evaluated automatically with tiled inference. Reports go to:

```text
<evaluation_dir>/<checkpoint stem>/sahi/
```

See the [evaluation guide](../eval/README.md) to interpret reports or run evaluation separately.

## Resume s21222 training

```bash
python fineTuning/fineTune_yolo26_s21222.py --config fineTuning/finetune_config.yaml --resume-training true --checkpoint /path/to/run/weights/last.pt --epochs 100
```

`--epochs` is the **total target**, including completed epochs. Resuming after epoch 40 with a target of 100 runs epochs 41 through 100. The target must exceed the completed count.

Use a checkpoint with optimizer state. Finalized or stripped checkpoints cannot restore an interrupted run. Resume restores model, optimizer, scaler, EMA, and epoch state. The learning-rate scheduler uses the new total horizon; other optimizer and learning-rate recipe settings retain their checkpoint values.

## Training behavior and optional settings

The shared trainer keeps batches at the configured height and width. Mosaic, mixup, and multi-scale training are disabled; other configured augmentations remain active.

- `disable_intermediate_validation: true` skips validation between epochs and disables early stopping. Final validation and test evaluation still run for s21222.
- `clear_cuda_each_epoch: true` enables the s21222 CUDA-cache cleanup callback and memory logging.
- For scheduled classification-loss weighting, follow the [classification-weighted training guide](improveClassification/README.md).

Automatic test evaluation covers image edges and small images, and includes all annotated ground truth. Its crop coverage differs from training preparation. `test_min_visible_fraction` remains a compatibility input.

Use `--help` on an entrypoint for all options. Regression checks run in the project's Ultralytics environment:

```bash
python -m unittest fineTuning.test_training_layout -v
```

## Reference: files

| File or folder | Purpose |
|---|---|
| `finetune_config.yaml` | Dataset paths, crop dimensions, training settings, and output locations |
| `download_list_yoloModels.py` | Download official YOLO26 checkpoints |
| `create_yolo26_p2.py` | Create initialized P2 checkpoints from compatible standard weights |
| `fineTune_yolo26_visDrone.py` | Prepare VisDrone tiles or fine-tune standard models |
| `fineTune_yolo26_s21222.py` | Train or resume the modified nano P2 model |
| `convert_visDrone_yolo.py` | Convert original annotations separately with `--dataset` and optional `--output` |
| `common.py` | Configuration, tile preparation, training options, and final evaluation helpers |
| `rectangular_training.py` | Fixed-shape trainer, validator, and prepared-data checks |
| `test_training_layout.py` | Training, preparation, resume, and classification-schedule regression checks |
| `improveClassification/` | Optional scheduled classification-loss weighting |
