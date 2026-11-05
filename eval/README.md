# VisDrone evaluation

[Global project guide](../README.md)


## Evaluate VisDrone (test) dataset

Run from the repository root:

```bash
python eval/eval_yolo26_visDrone.py \
  --models /path/to/best.pt \
  --images /path/to/VisDrone/images \
  --annotations /path/to/VisDrone/annotations \
  --configuration standard sahi \
  --crop-height 640 \   
  --crop-width 640   \
  --overlap 0.20 \
  --device 0 
```

- Checkpoints must use the ten original VisDrone classes in definition order.
- classification task selects the class with the maximum confidence threshold. 
- Merged classes are formed **after prediction** by remapping the original
winning label: Person (pedestrian, people), Twowheeler (bicycle, tricycle,
awning-tricycle, motor), vehicle (car, van, truck, bus).

## Reports

Default output is `<repository parent>/evaluation_results/`.
The directory is created automatically.

```text
evaluation_results/<checkpoint name>/<standard or sahi>/
  metrics_original.csv
  metrics_merged.csv
  confusion_matrices_original.html
  confusion_matrices_merged.html
  confusion_matrices_tuned.html
  classification_evaluation/
    confusion_matrices_original.html
    confusion_matrices_merged.html
```
- **`metrics_original.csv`** — Reports AP at IoU 0.50, MAP over IoU thresholds 0.05–0.95, class-independent detection percentage, and GT counts for the ten original classes. Includes class, size, occlusion, and truncation combinations, with overall totals.

- **`metrics_merged.csv`** — Contains the same metrics and breakdowns after mapping predictions and GT into the three merged classes: Person, Twowheeler, and vehicle.

- **`confusion_matrices_original.html`** — Shows original-class confusion matrices overall and per size, including missed or below-threshold GT in a background column. Titles report weighted classification accuracy over all GT and geometric detection percentage.

- **`confusion_matrices_merged.html`** — Shows the corresponding overall and per-size confusion matrices for the three merged classes, using the same matching and confidence rules.

- **`confusion_matrices_tuned.html`** — Contains two overall confusion matrices, original and merged, after separately selecting confidence thresholds that maximize foreground macro-F1 on the evaluation data. Background rows represent unmatched predictions, while background columns represent missed or rejected GT.

- **`classification_evaluation/confusion_matrices_original.html`** — Evaluates classification only for GT overlapped by at least one prediction at IoU > 0.50, overall and per size. Uses the highest-confidence overlapping prediction without a classification cutoff, excluding missed GT from classification accuracy.

- **`classification_evaluation/confusion_matrices_merged.html`** — Provides the same detected-GT-only classification analysis for the three merged classes, separating classification performance from missed detections.

TRaw full-score prediction caches and inference metadata
live separately under `evaluation_results/.prediction_cache/<checkpoint>/<mode>/`.

 `--reuse-predictions` validates checkpoint identity and inference settings and
requires this cache format. 

Legacy caches without full scores require fresh
inference. Only load trusted prediction caches (`numpy` pickle format).

## CSV metrics

Both CSVs have exactly these columns:

```text
class,size,occluded,truncated,AP,MAP,percentage Detection (ignore class),number of GT
```

- Category 0 ignored regions and category 11 other objects are
not evaluated as foreground. 
- Rows with class `overall` average class AP equally among classes with GT in the selected group. These are class averages, not pooled precision-recall curves. 
- Predictions matching same-class GT outside an attribute/size group are ignored for that group; other unmatched predictions are false positives. 
- Overlaps with category 0 ignored regions are ignored at the corresponding IoU threshold.
- Detection percentage is **100 × covered GT / number of GT**, ignoring class.
Each GT is covered if **any** retained box has IoU >= 0.50, regardless of its
label. 

GT box area in original image pixels defines size:

| Size | Area interval |
|---|---|
| small | [0, 16×16) |
| medium | [16×16, 32×32) |
| large | [32×32, 64×64) |
| X_large | [64×64, infinity) |


## Duplicate merging and confusion matrices

The evaluator removes duplicate predictions, regardless of their predicted classes:
- Boxes are processed from highest to lowest confidence.
- Each retained box removes lower-confidence boxes that overlap it with IoU > 0.50.
- The retained box keeps its coordinates and class scores. Nothing is averaged.
- For example, if a car box with confidence 0.90 overlaps a van box with confidence 0.70 above this threshold, only the car box remains.

Main confusion matrices
confusion_matrices_original.html and confusion_matrices_merged.html each contain five matrices: one overall matrix and one for each size group.
- Rows show the true classes; columns show the predicted classes.
- Each ground-truth object (GT) selects the highest-confidence prediction that overlaps it with IoU ≥ 0.50.
- One prediction may match several overlapping GT objects in these matrices.
- Missed GT objects and matched predictions below --classification-conf (default 0.50) appear in the background column.
- Predictions that do not match any GT are excluded.

Classification-only matrices
- The HTML files under classification_evaluation/ measure classification performance using only detected GT objects. 
- A GT is included if at least one retained prediction overlaps it with IoU ≥ 0.50.
- The highest-confidence overlapping prediction supplies its class.
- There is no background class: class of each prediction is the maximum confidence score
- Missed GT objects and unmatched predictions are excluded.
These reports show how well the model classifies objects it successfully locates.


Matrices after threshold tuning
- confusion_matrices_tuned.html contains two overall matrices: one for the original classes and one for the merged classes.
- A separate confidence cutoff is selected for each class set to maximize macro-F1.
- Macro-F1 gives every foreground class equal weight. Background is excluded, and undefined class F1 values count as zero.
- If several cutoffs give the same best score, the higher cutoff is selected.

- The background cells mean:  
  - Background row: predictions that do not match a GT object.
  - Background column: missed GT objects or matched predictions rejected by the selected cutoff.
  - Background/background cell: unmatched predictions rejected by the cutoff. 


## Other evaluation workflows

- [UAVDT evaluation and subset export](evaluate_UAV/README.md)
- [DroneVehicle evaluation](evaluate_visDroneVehicule/README.md)
- [xView detection and fine-tuned-model evaluation](../XVIEW/README.md)

## Predict one image

The single-image visualization script is retained in `eval/testOneImageVisDrone.py`:

```bash
python eval/testOneImageVisDrone.py --image /path/to/image.jpg --model /path/to/best.pt --output /path/to/prediction.jpg --device cpu --no-show
```

It tiles the image, draws all surviving predictions using checkpoint class names,
and saves the annotated result. Use `--height`, `--width`, `--overlap-percent`,
`--conf`, `--iou` and `--merge-iou` to override its editable defaults. Relative
paths resolve from the repository root. Omit `--no-show` to open the saved image.