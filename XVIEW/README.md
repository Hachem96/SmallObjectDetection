# xView: detection, target-class fine-tuning and evaluation

[Global project guide](../README.md)


| Module | Purpose |
|---|---|
| `eval_yolo_xview.py` | Foreign-model detection recall for every xView class |
| `fineTune_yolo26_s21222_xview.py` | Fine-tune/resume ten original VisDrone classes plus one xView target |
| `eval_joint_visdrone_xview.py` | Separate evaluation of the VisDrone classes and held-out xView target |
| `data.py` | Annotation readers, class mapping and source-exclusion manifests |
| `inference.py` | Standard/tiled prediction, downsampling and localization coverage |
| `reporting.py` | CSVs, original-class confusion matrices and macro-F1 threshold tuning |
| `finetune_xview_data.py` | Target-source selection, crop preparation and dataset provenance |
| `masked_training.py` | Dataset-conditioned classification loss and resumable training state |
| `finetune_xview_config.yaml` | Training dimensions, prepared VisDrone path and optimizer settings |

## Detect xView objects with a model trained on another dataset

```bash
python XVIEW/eval_yolo_xview.py \
  --models /path/to/model.pt --dataset /path/to/xview \
  --split train --configuration sahi --height 512 --width 640 \
  --overlap-percent 20 --downsample-factor 1 --device 0
```

- All checkpoint output labels are ignored for localization.
- Supported splits are `train`, `val`, and pooled `both`; 


The report path **includes the checkpoint/model name**:

```text
<xview root>/evaluation_results/detection/<model name>/<split>/<run timestamp>/<configuration>/
  detection.csv
  evaluation_metadata.json
```

- `<model name>` is the checkpoint filename. 
- `detection.csv` has
exactly four columns: class,size,detection recall,GT

A GT is detected if **any retained predicted box has IoU > 0.5**, regardless of label.

## Fine-tune one xView class with VisDrone

The model learns **11 classes**: the ten original VisDrone classes and one
selected xView class, such as excavator.

### 1. Set up the data

Edit `XVIEW/finetune_xview_config.yaml`:

- Set `prepared_dataset` to your prepared ten-class VisDrone dataset containing
  `data.yaml`.
- Use the same image height, width and overlap as that prepared dataset.
- VisDrone images and labels are reused without changing them.

### 2. Start training

Run from the repository root:

```bash
python XVIEW/fineTune_yolo26_s21222_xview.py \
  --weights /path/to/visdrone-nano-p2.pt \
  --class-name excavator \
  --num-objects 600 \
  --xview /path/to/xview \
  --height 512 --width 640 --overlap 0.2 \
  --downsample-factor 1
```

- **`--weights`**: Starting checkpoint. Supports compatible nano YOLO26-P2 or
  s21222 weights; the trained model uses the s21222 architecture. Omit this
  option to start with random weights.
- **`--class-name`**: Target class name from the xView dataset. An existing
  11-class checkpoint must use the same target.
- **`--num-objects`**: Requested number of original target objects that will be used for training. Whole images
  are selected, so the final count may be higher.
- **`--downsample-factor`**: Resize xView images before cropping; `1` keeps the
  original size and `2` halves each image dimension.
- **`--prepare-only`**: Prepare the data without training.
- **`--prepared-data /path/to/data.yaml`**: Reuse previously generated combined
  data with the same preparation settings.

Selected xView source images are split into 80% training and 20% validation.
The existing VisDrone train/validation split is retained. Training uses full
tiles and labels only boxes strictly inside them; it keeps all positive tiles
and samples up to one negative tile per positive tile.

On VisDrone images, only the ten VisDrone class outputs are trained. On xView
images, only the selected target output is trained, because other classes are
not fully annotated there.

### 3. Resume a training run

```bash
python XVIEW/fineTune_yolo26_s21222_xview.py \
  --resume-training true \
  --checkpoint /path/to/run/weights/last.pt \
  --epochs 150
```

- Use a resumable `last.pt` or `last-resumable.pt` with saved optimizer state.
- `--epochs 150` means 150 epochs in total, including completed epochs.
- Resume reuses the saved model, data and training state. Data-selection and
  crop settings cannot change; `--batch` and `--device` may change.

### Saved files

- **Prepared data:** `<xview root>/prepared_training/<training name>/<timestamp>/`.
- **Model runs:** `../weights/customSolutions/` by default; change this with
  `--output-root`.

## Evaluate a fine-tuned model

```bash
python XVIEW/eval_joint_visdrone_xview.py \
  --models /path/to/run/weights/best.pt \
  --class-name excavator \
  --xview /path/to/xview \
  --visdrone-root /path/to/visDrone \
  --height 512 --width 640 --overlap 0.2 \
  --downsample-factor 1 --device 0
```

The checkpoint must contain the ten original VisDrone classes and the selected
xView target. Each dataset is evaluated separately:

- **VisDrone:** Only its ten original classes.
- **xView:** Only the selected target, using target-positive images not used
  for training or validation.

There are no combined or merged-class reports. If the checkpoint was moved away
from its run files, add `--source-manifest /path/to/source_manifest.json`.

### Results

```text
<xview root>/evaluation_results/fineTuningModel/<model name>/<timestamp>/<configuration>/
  visdrone/
  xview/
```

Each dataset folder contains:

- **`detection.csv`**: Detection recall and GT counts by class and size.
- **`metrics.csv`**: AP, MAP, detection percentage and GT counts. VisDrone also
  includes occlusion and truncation groups.
- **`confusion_matrices.html`**: Overall and four size matrices, including
  missed or below-cutoff objects in the background column.
- **`confusion_matrices_tuned.html`**: An overall matrix after choosing the
  confidence cutoff that maximizes macro-F1 on the evaluation data.
- **`classification_evaluation/confusion_matrices.html`**: Classification
  results for detected GT objects only, without a confidence cutoff.

Matching uses **IoU >= 0.50**. AP uses IoU 0.50; MAP averages 0.05, 0.10, ..., 0.95.
AP, MAP and recall range from 0 to 1; detection percentage ranges from 0 to 100.

### Size groups and options

Size is based on GT box area. xView sizes are measured after downsampling;
VisDrone sizes use the original image scale.

| Size | Box area in pixels squared |
|---|---|
| small | Less than 256 |
| medium | 256 to less than 1024 |
| large | 1024 to less than 4096 |
| X_large | 4096 or more |

- `--configuration standard` uses full images; `sahi` uses overlapping tiles.
- `--output` changes the evaluation-results root; the model folder is still added.
- `--limit N` evaluates only the first N images per dataset.
- Use `--help` for all options.
