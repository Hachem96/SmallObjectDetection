# xView evaluation and fine-tuning

[Project setup](../README.md)

- Evaluate detection performace with ignoring the classification task of YOLO26n-P2 and YOLO26n-P2-s21222 on xView
- train on the ten VisDrone classes plus one xView class (excavator, cargo plane, etc). 
- Run commands from the repository root.

## Evaluate an existing model

Calculate localization recall by class and size, ignoring predicted labels (classes). Use `--configuration standard sahi` to compare full images and tiles.

```bash
python XVIEW/eval_yolo_xview.py --models /path/to/best.pt --dataset /path/to/xview --split train --configuration sahi --height 512 --width 640 --overlap-percent 20 --device 0
```

Use DatasetNinja data (`meta.json`, `train/img/`, `train/ann/`)

## Train with one target class

- Use the **DatasetNinja xView export** and an already prepared **ten-class VisDrone dataset**. See the [VisDrone fine-tuning guide](../fineTuning/README.md) for data preparation.
- In [finetune_xview_config.yaml](finetune_xview_config.yaml), set `prepared_dataset` to your prepared VisDrone directory and match its image dimensions and overlap.
- Select your target class from the class titles listed in the xView dataset’s `meta.json`, such as `excavator`. The model will learn the ten VisDrone classes plus this target.

```bash
python XVIEW/fineTune_yolo26_s21222_xview.py --weights /path/to/visdrone-nano-p2.pt --class-name excavator --num-objects 600 --xview /path/to/xview
```

- **`--weights`**: checkpoint used to initialize training; accepts compatible nano YOLO26-P2 or s21222 weights.
- **`--class-name`**: target class title from `meta.json`.
- **`--num-objects`**: requested number of original xView target objects to select before splitting into training and validation. Whole images are selected, so the actual count may be higher.
- **`--xview`**: DatasetNinja dataset root containing `meta.json`, `train/img/`, and `train/ann/`.
- **`--prepare-only`**: optional flag to prepare the combined dataset without starting training.

To continue an interrupted run or extend training:

```bash
python XVIEW/fineTune_yolo26_s21222_xview.py --resume-training true --checkpoint /path/to/last.pt --epochs 150
```

- **`--resume-training true`**: restore the saved training state.
- **`--checkpoint`**: resumable checkpoint containing optimizer state.
- **`--epochs`**: total epoch target, including completed epochs; it does not specify additional epochs.

## Evaluate the trained model
Evaluate the fine-tuned model separately on **VisDrone’s ten original classes** and the selected **xView target class**. xView evaluation uses target-positive images excluded from training and validation, and reports AP, mAP, detection recall, and confusion matrices.

- **On xView images:** evaluate only the target-class predictions; predictions belonging to the ten VisDrone classes are ignored.
- **On VisDrone images:** evaluate only the ten original VisDrone classes; predictions belonging to the xView target class are ignored.
```bash
python XVIEW/eval_joint_visdrone_xview.py --models /path/to/best.pt --class-name excavator --xview /path/to/xview --visdrone-root /path/to/visDrone --height 512 --width 640 --overlap 0.20 --device 0
```
## Results

Reports are under `<xview>/evaluation_results/`: `detection/` for localization and `fineTuningModel/` for separate VisDrone/xView metrics and confusion matrices. Training runs default to `../weights/customSolutions/`. Use `--help` for additional options.

## Files

| File | Purpose |
|---|---|
| `eval_yolo_xview.py` | Localization evaluation |
| `fineTune_yolo26_s21222_xview.py` | Train or resume VisDrone + one target |
| `eval_joint_visdrone_xview.py` | Evaluate the eleven-class model |
| `finetune_xview_config.yaml` | Data paths and training settings |
| `data.py`, `finetune_xview_data.py` | Dataset loading and preparation |
| `masked_training.py` | Dataset-specific training loss |
| `inference.py`, `reporting.py` | Prediction and reports |
