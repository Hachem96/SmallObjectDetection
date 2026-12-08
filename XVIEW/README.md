# xView detection and target-class fine-tuning

[Project guide](../README.md)

Use xView to test localization or teach a VisDrone model one additional class:

- Measure detection recall for xView objects with a model trained on another dataset.
- Fine-tune a modified nano P2 model on ten VisDrone classes plus one xView target.
- Evaluate the eleven-class model separately on VisDrone and held-out xView images.

## 1. Set up the environment and datasets

Follow the [project setup](../README.md) for dependencies and dataset links. Run commands from the **repository root** and replace example paths with your own.

The DatasetNinja export is required for target-class training and joint evaluation. Keep its structure:

```text
xview-2018-DatasetNinja/
  meta.json
  train/
    img/
    ann/
  val/
    img/
    ann/
```

Localization-only evaluation also supports original xView training data with `train_images/` and `train_labels/xView_train.geojson`. Original GeoJSON data supports `--split train`; DatasetNinja data supports `train`, `val`, or pooled `both` when annotations are available.

For fine-tuning, first prepare a ten-class VisDrone dataset using the [fine-tuning guide](../fineTuning/README.md). Edit [finetune_xview_config.yaml](finetune_xview_config.yaml):

- Set `prepared_dataset` to the prepared VisDrone directory containing `data.yaml`.
- Match its `input_height`, `input_width`, and `overlap`.
- Set epochs, batch size, and device for your machine.

Prepared VisDrone images and labels are reused without modification.

## 2. Evaluate localization with an existing model

Use this workflow to test where a model finds objects, regardless of its output labels:

```bash
python XVIEW/eval_yolo_xview.py --models /path/to/model.pt --dataset /path/to/xview --split train --configuration sahi --height 512 --width 640 --overlap-percent 20 --downsample-factor 1 --device 0
```

A ground-truth object is detected if any retained box has **IoU >= 0.50**, regardless of predicted class. Each ground-truth object counts independently.

Results are saved under:

```text
<xview root>/evaluation_results/detection/<checkpoint stem>/<split>/<timestamp>/<mode>/
  detection.csv
  evaluation_metadata.json
```

`detection.csv` contains `class,size,detection recall,GT`. Recall is a fraction from 0 to 1; cells are empty when there is no ground truth.

Use `--configuration standard sahi` to compare full-image and tiled inference. `--downsample-factor 1` keeps the original size; `2` halves each image dimension before inference and size grouping.

## 3. Fine-tune one xView target with VisDrone

The model learns **eleven classes**: the ten original VisDrone classes and one selected xView class. Choose a class title from your dataset's `meta.json`:

```bash
python XVIEW/fineTune_yolo26_s21222_xview.py --config XVIEW/finetune_xview_config.yaml --weights /path/to/visdrone-nano-p2.pt --class-name excavator --num-objects 600 --xview /path/to/xview-2018-DatasetNinja --height 512 --width 640 --overlap 0.20 --downsample-factor 1
```

- `--weights` accepts compatible nano YOLO26-P2 or s21222 initialization weights. Omit it for random initialization. An existing eleven-class checkpoint must use the same target class.
- `--num-objects` requests a number of original target objects. Whole source images are selected, so the final count can be higher.
- Add `--prepare-only` to prepare data without training.
- Use `--prepared-data /path/to/data.yaml` to reuse this script's combined dataset with matching settings.

Selected xView source images are split into 80% training and 20% validation. The existing VisDrone split is retained. xView preparation keeps full tiles, labels boxes strictly inside them, and samples up to one negative tile per positive tile.

On VisDrone images, only the ten VisDrone class outputs are trained. On xView images, only the target output is trained because other classes are not fully annotated there.

Prepared data is saved under `<xview root>/prepared_training/<training name>/<timestamp>/`. Training runs default to `../weights/customSolutions/`; change this with `--output-root`.

Keep `source_manifest.json` and `training_recipe.json` with the run. They record preparation and source selection, and support resume and exclusion of training images during evaluation.

## 4. Resume a training run

```bash
python XVIEW/fineTune_yolo26_s21222_xview.py --resume-training true --checkpoint /path/to/run/weights/last.pt --epochs 150
```

Use `last.pt` or `last-resumable.pt` with saved optimizer state. `--epochs 150` is the total target, including completed epochs.

Resume restores the saved model, data, and training recipe. Data-selection and crop settings cannot change; batch size and device may change.

## 5. Evaluate the fine-tuned model

```bash
python XVIEW/eval_joint_visdrone_xview.py --models /path/to/run/weights/best.pt --class-name excavator --xview /path/to/xview-2018-DatasetNinja --visdrone-root /path/to/visDrone --height 512 --width 640 --overlap 0.20 --downsample-factor 1 --device 0
```

Use the eleven-class checkpoint with the same target class as training. Evaluation treats the datasets separately:

- **VisDrone:** evaluate only its ten original classes on test-dev.
- **xView:** evaluate only the target class on remaining target-positive training-source images, excluding sources selected for training or validation.

There are no combined or merged-class reports. If you move a checkpoint away from its run metadata, pass `--source-manifest /path/to/source_manifest.json`.

Results are saved under:

```text
<xview root>/evaluation_results/fineTuningModel/<checkpoint stem>/<timestamp>/<mode>/
  visdrone/
  xview/
```

Each dataset folder contains detection recall, AP/MAP metrics, and confusion matrices. AP uses IoU 0.50; MAP averages 0.05, 0.10, ..., 0.95. AP, MAP, and detection recall range from 0 to 1. Detection percentage and ground-truth-based classification percentages range from 0 to 100.

`detection.csv` uses any-box coverage at IoU >= 0.50. Main classification matrices and ground-truth-based diagnostics use the highest-IoU prediction with IoU > 0.50, without a classification confidence cutoff. Their background column contains missed ground truth. Detected-only matrices exclude missed objects. Tuned matrices use one-to-one matching at IoU >= 0.50 and choose a macro-F1 cutoff on the evaluation data; these are fitted scores.

For VisDrone metrics, attribute-specific rows leave AP/MAP blank; these values are calculated for size groups with overall occlusion and truncation.

## Common options

- `--configuration standard` uses full images; `sahi` uses overlapping tiles.
- `--device cpu` uses CPU inference.
- `--output` changes the evaluation-results root; workflow and model subdirectories are added automatically.
- `--limit N` runs evaluation on the first N available images per selected split or dataset.
- Use `--help` on an entrypoint for all options.

## Reference: size groups

Size uses ground-truth box area. xView areas are measured after downsampling; VisDrone areas use original pixels.

| Size | Area in pixels squared |
|---|---|
| `small` | 0 to less than 256 |
| `medium` | 256 to less than 1024 |
| `large` | 1024 to less than 4096 |
| `X_large` | 4096 or more |

## Reference: joint-evaluation reports

| File in each dataset folder | Contents |
|---|---|
| `detection.csv` | Detection recall and ground-truth counts by class and size |
| `metrics.csv` | AP, MAP, detection and classification diagnostics; VisDrone includes attribute groups |
| `confusion_matrices.html` | Overall and per-size matrices including missed ground truth |
| `confusion_matrices_tuned.html` | Overall matrix using a macro-F1 cutoff fitted on evaluation data |
| `classification_evaluation/confusion_matrices.html` | Classification matrices restricted to detected ground truth |

## Reference: scripts and modules

| File | Purpose |
|---|---|
| `eval_yolo_xview.py` | Localization recall with existing models, ignoring output labels |
| `fineTune_yolo26_s21222_xview.py` | Train or resume VisDrone plus one xView target |
| `eval_joint_visdrone_xview.py` | Evaluate the eleven-class model on each dataset separately |
| `finetune_xview_config.yaml` | Prepared VisDrone path, dimensions, and training settings |
| `finetune_xview_data.py` | Select sources, prepare crops, and record provenance |
| `masked_training.py` | Dataset-specific classification loss and resumable training state |
| `data.py` | Dataset readers, class mapping, and source-exclusion manifests |
| `inference.py` | Standard/tiled prediction, downsampling, and localization matching |
| `reporting.py` | Detection, metric, and classification reports |
