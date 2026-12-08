# VisDrone evaluation

[Project guide](../README.md)

Evaluate a VisDrone checkpoint and inspect its predictions:

- Compare full-image (`standard`) and tiled (`sahi`) inference.
- Export original-class and merged-class metrics by object size and annotation attributes.
- View confusion matrices for all ground-truth objects or only detected objects.

## Before you start

Use the environment described in the [project setup](../README.md). Run commands from the **repository root**. Replace example paths with your own.

You need a checkpoint with the **ten original VisDrone classes in definition order**, plus test-dev images and their **original VisDrone annotations**. Converted YOLO labels are not evaluation inputs.

## 1. Evaluate a checkpoint

```bash
python eval/eval_yolo26_visDrone.py --models /path/to/best.pt --images /path/to/VisDrone2019-DET-test-dev/images --annotations /path/to/VisDrone2019-DET-test-dev/annotations --configuration standard sahi --crop-height 512 --crop-width 640 --overlap 0.20 --device 0 --output ../evaluation_results
```

- Use `standard`, `sahi`, or both after `--configuration`.
- Pass several checkpoints after `--models` to evaluate them sequentially.
- Use `--config fineTuning/finetune_config.yaml` instead of explicit dimensions and overlap to reuse your training settings. Dataset paths still come from `--images` and `--annotations`.
- Use `--device cpu` for CPU inference.
- Keep the inference confidence floor low for AP evaluation; `--conf` defaults to `0.001`.

Reports are saved under:

```text
<output>/<checkpoint stem>/<standard or sahi>/
  metrics_original.csv
  metrics_merged.csv
  confusion_matrices_original.html
  confusion_matrices_merged.html
  confusion_matrices_tuned.html
  classification_evaluation/
    confusion_matrices_original.html
    confusion_matrices_merged.html
```

Without `--output`, the results root is `evaluation_results/` beside the repository. Open the CSVs for numeric results and the HTML files in a browser.

## 2. Understand the metrics

**AP** uses IoU 0.50. **MAP** averages IoU thresholds 0.05, 0.10, ..., 0.95. This differs from the common mAP50–95 convention.

CSV rows cover class, size, occlusion, and truncation groups. AP and MAP are populated for rows where both occlusion and truncation are `overall`; attribute-specific rows leave AP and MAP blank. Overall AP/MAP average the classes with ground truth in that size group equally.

The CSV columns are:

```text
class,size,occluded,truncated,AP,MAP,percentage Detection (ignore class),number of GT,class recall,weighted accuracy,correct GT,detected GT
```

For the ground-truth-based diagnostics, each object selects the highest-IoU prediction with **IoU > 0.50**. Ties prefer higher confidence, then the original prediction index. Objects match independently, so a prediction can cover several overlapping ground-truth objects.

- **Detection percentage:** `100 × detected GT / all GT`, regardless of predicted class.
- **Class recall / weighted accuracy:** `100 × correctly classified GT / all GT`. Missed objects count against the score.
- **Correct GT / detected GT:** counts used to calculate those percentages.

Category 0 ignored regions and category 11 other objects are excluded as foreground. AP matching handles ignored regions and predictions matching same-class ground truth outside the selected size group.

Merged labels are formed after prediction by remapping the original winning class: Person (pedestrian, people), Twowheeler (bicycle, tricycle, awning-tricycle, motor), and vehicle (car, van, truck, bus).

## 3. Read the confusion matrices

Rows are true classes; columns are predicted classes. Main matrices use the highest-IoU match described above and the maximum class score to choose the predicted label. There is **no classification confidence cutoff**. `--classification-conf` is retained for compatibility and does not change these main matrices.

- The main original/merged files include all ground truth. Only objects without a matching box appear in the background column. Unmatched predictions are excluded.
- Files under `classification_evaluation/` include only detected ground truth and have no background class. Their accuracy measures classification among detected objects.
- `confusion_matrices_tuned.html` selects separate original/merged cutoffs to maximize foreground macro-F1 on the evaluation data. It uses confidence-ordered, one-to-one matching at IoU >= 0.50. Treat these tuned scores as fitted results, not held-out estimates.

In tuned matrices, the background row represents unmatched predictions; the background column represents missed or rejected ground truth. The background/background cell counts rejected unmatched candidates. Macro-F1 excludes background; equal optima prefer the higher cutoff.

Duplicate merging retains the highest-confidence box and its full class-score vector, suppressing lower-confidence boxes **within the same predicted class** at IoU > 0.50. Coordinates and scores are not averaged. Official reports perform this deduplication at 0.50 before merged-label remapping.

## 4. Reuse predictions

Add `--reuse-predictions` to the evaluation command to load a compatible cache. Checkpoint identity and inference settings are validated. If they differ, rerun without this flag.

Full-score caches and inference metadata are stored separately:

```text
<output>/.prediction_cache/<checkpoint stem>/<mode>/
```

Legacy caches without full class scores require fresh inference. Load only trusted caches because they use NumPy's pickle format.

## 5. Visualize one image

```bash
python eval/testOneImageVisDrone.py --image /path/to/image.jpg --model /path/to/best.pt --output ./prediction.jpg --height 512 --width 640 --overlap-percent 20 --device cpu --no-show
```

The script saves tiled predictions drawn on the image. Omit `--no-show` to open the result. Relative paths resolve from the repository root.

For saved examples of missed objects or false positives, edit the settings at the top of `eval/save_missed_visdrone_objects.py`, then run:

```bash
python eval/save_missed_visdrone_objects.py
```

## More workflows

- [Classification-error analysis and threshold comparisons](../improveClassification/README.md).
- [UAVDT evaluation and subset export](evaluate_UAV/README.md).
- [xView detection and target-class fine-tuning](../XVIEW/README.md).

Use `--help` on CLI entrypoints for all options. Scripts with editable settings are documented as such above.

## Reference: size groups

Sizes use ground-truth box area in original image pixels.

| Size | Area in pixels squared |
|---|---|
| `small` | 0 to less than 256 |
| `medium` | 256 to less than 1024 |
| `large` | 1024 to less than 4096 |
| `X_large` | 4096 or more |

## Reference: scripts and supporting modules

| File or folder | Purpose |
|---|---|
| `eval_yolo26_visDrone.py` | Main VisDrone evaluation CLI |
| `testOneImageVisDrone.py` | Save predictions drawn on one image |
| `save_missed_visdrone_objects.py` | Export visual examples of missed objects or false positives |
| `confusionMatrixClassification.py` | Compare classification with and without tuned confidence cutoffs |
| `examineClassification.py` | Export per-object classification-error diagnostics |
| `full_scores.py` | Model loading and prediction with complete class-score vectors |
| `inference.py` | Standard/tiled inference and AP helpers |
| `prediction_merging.py` | Merge duplicate boxes within each predicted class |
| `detection_metrics.py` | Matching and AP calculations |
| `gt_condition_metrics.py` | Ground-truth-based detection and classification diagnostics |
| `visdrone_reports.py` | Official VisDrone CSV and HTML reports |
| `classification_thresholds.py` | Confidence-threshold selection and background-aware matrices |
| `evaluation_reports.py`, `visdrone_threshold_metrics.py`, `visdrone_attribute_metrics.py` | Additional report and metric helpers |
| `evaluate_UAV/` | UAVDT evaluation, subset export, and visualization |
