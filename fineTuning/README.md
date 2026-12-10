# Fine-tuning YOLO26

[Project setup](../README.md)

Prepare VisDrone tiles and train standard YOLO26, YOLO26n-P2, or the modified YOLO26n-P2-s21222 model. Run commands from the repository root.

## 1. Configure and prepare

Edit [finetune_config.yaml](finetune_config.yaml). Set `root`, `prepared_dataset`, `test_images`, `test_annotations`, `output_dir`, and `evaluation_dir` for your machine. Keep prepared data separate from source data.

Set input height/width to multiples of 32 and choose batch size, epochs, and device. Defaults are 512 × 640 tiles with 20% overlap. Rebuild the prepared data after changing dimensions or overlap.

```bash
python fineTuning/download_list_yoloModels.py --models yolo26n.pt --output-dir ../weights
python fineTuning/fineTune_yolo26_visDrone.py --config fineTuning/finetune_config.yaml --prepareData
```

## 2. Choose a model

**Standard YOLO26:**

```bash
python fineTuning/fineTune_yolo26_visDrone.py --config fineTuning/finetune_config.yaml --models ../weights/yolo26n.pt
```

**YOLO26n-P2:** first download the official [yolo26-p2.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/26/yolo26-p2.yaml) architecture file using GitHub's **Download raw file** button. Replace `/path/to/yolo26-p2.yaml` below with its local path, initialize the P2 checkpoint, then fine-tune it:

```bash
python fineTuning/create_yolo26_p2.py --models ../weights/yolo26n.pt --yaml /path/to/yolo26-p2.yaml --output-dir ../weights_p2
```
```bash
python fineTuning/fineTune_yolo26_visDrone.py --config fineTuning/finetune_config.yaml --models ../weights_p2/yolo26n-p2.pt
```

**YOLO26n-P2-s21222:**

- Builds the modified nano P2 architecture, transfers compatible weights, and fine-tunes the complete model.
- Accepts **YOLO26n** or **YOLO26n-P2** initialization checkpoints.
- Both check points create a model with the P2 detection head. With standard YOLO26n weights, P2-specific layers start with fresh weights.

```bash
python fineTuning/fineTune_yolo26_s21222.py --config fineTuning/finetune_config.yaml --weights ../weights/yolo26n.pt
```

Training saves checkpoints under `output_dir` and automatically evaluates the best checkpoint. Reports go to `<evaluation_dir>/<checkpoint>/sahi/`.

## 3. Resume s21222
Resume training from a saved checkpoint to continue an interrupted run or train for more epochs while preserving the model, optimizer, and training progress.
```bash
python fineTuning/fineTune_yolo26_s21222.py --config fineTuning/finetune_config.yaml --resume-training true --checkpoint /path/to/run/weights/last.pt --epochs 100
```

Use a checkpoint with optimizer state. `--epochs` is the total target, including completed epochs. Use `--help` on a training script for more options.

## Files

| File | Purpose |
|---|---|
| `finetune_config.yaml` | Paths and training settings |
| `download_list_yoloModels.py` | Download official checkpoints |
| `create_yolo26_p2.py` | Initialize P2 models from standard weights |
| `fineTune_yolo26_visDrone.py` | Prepare data or fine-tune standard/P2 models |
| `fineTune_yolo26_s21222.py` | Train or resume the modified nano P2 model |
| `convert_visDrone_yolo.py` | Standalone annotation conversion |
| `common.py`, `rectangular_training.py` | Preparation and training helpers |
