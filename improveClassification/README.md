# VisDrone classification analysis

[Project guide](../README.md)

Inspect classification behavior without retraining a model:

- Browse confusion matrices for detected ground-truth objects.
- Compare all-box results with and without confidence cutoffs.
- Export per-object diagnostics to separate wrong labels from low target scores.

For changing classification-loss weight during training, use the [classification-weighted training guide](../fineTuning/improveClassification/README.md).

## 1. Prepare your inputs

Use the environment in the [project setup](../README.md) and run commands from the **repository root**. You need a checkpoint with the ten original VisDrone classes and the original VisDrone image/annotation folders.

For threshold comparisons, use validation data for tuning and test-dev for reporting. Replace all example paths with your own.

The scripts in this folder are entrypoints for implementations in `eval/`.

## 2. Generate classification reports

```bash
python improveClassification/confusionMatrixClassification.py --model /path/to/best.pt --images /path/to/VisDrone2019-DET-test-dev/images --annotations /path/to/VisDrone2019-DET-test-dev/annotations --tuning-images /path/to/VisDrone2019-DET-val/images --tuning-annotations /path/to/VisDrone2019-DET-val/annotations --height 512 --width 640 --overlap 0.20 --device 0
```

This runs tiled inference, selects confidence cutoffs on the tuning dataset using foreground macro-F1, and applies them to the reporting dataset. There is one cutoff per taxonomy, shared across sizes.

If dataset arguments are omitted, the script expects `../visDrone/VisDrone2019-DET-test-dev/` for reporting and `../visDrone/VisDrone2019-DET-val/` for tuning.

Open the generated index:

```text
../evaluation_results/<checkpoint stem>/sahi/classification_results/confusion_matrices.html
```

The index links to detected-object classification and all-box comparisons. Each report includes original and merged classes, with size breakdowns.

## 3. Understand the comparisons

Rows are true classes; columns are predicted classes. By default, matching uses **IoU >= 0.50**. Duplicate merging first retains the highest-confidence box and its full score vector within each predicted class when box IoU exceeds the matching threshold.

**Detected-object reports** match each ground-truth object independently to its highest-IoU box. Ties prefer higher confidence, then prediction index. Labels use the maximum class score without a confidence cutoff. Missed objects and unmatched predictions are excluded from matrix cells; detection counts still include the full ground-truth population.

**All-box reports** use confidence-ordered, class-independent, one-to-one matching. The background column represents missed or rejected ground truth; the background row represents unmatched predictions. The background/background cell counts rejected unmatched candidates.

The optimized report applies cutoffs fitted on the tuning data. Foreground macro-F1 gives classes equal weight and excludes background. If tuning and reporting use the same dataset, optimized scores are tuning-set estimates.

## 4. Inspect individual errors

```bash
python improveClassification/examineClassification.py --models /path/to/best.pt --images /path/to/VisDrone2019-DET-test-dev/images --annotations /path/to/VisDrone2019-DET-test-dev/annotations --configuration sahi --height 512 --width 640 --overlap 0.20 --classification-conf 0.50 --device 0
```

This exports classification error counts, target-class scores, and target ranks. Unlike the no-cutoff detected-object matrices, this diagnostic uses `--classification-conf` to identify low-score failures. Its default is 0.50.

Results are saved under:

```text
../evaluation_results/<checkpoint stem>/<mode>/examineClassification/
```

Inspect `classification_summary.csv` for grouped counts and `classification_objects.csv` for individual ground-truth objects. A low target score and an incorrect top-ranked class are different failure cases; the diagnostic records both.

## Output and cache options

- `--output` changes the results root.
- `--height`, `--width`, and `--overlap` set tiling. Alternatively, use `--config fineTuning/finetune_config.yaml`.
- `--device cpu` uses CPU inference.
- Matrix generation automatically reuses compatible caches. Add `--refresh-predictions` to infer again.
- Error examination reuses a compatible cache only when `--reuse-predictions` is supplied.
- Use `--help` on either entrypoint for all options.

See the [evaluation guide](../eval/README.md) for standard VisDrone AP/MAP reports.

## Reference: classification reports

Paths in this table are relative to `classification_results/`.

| File or directory | Contents |
|---|---|
| `confusion_matrices.html` | Report index |
| `classification_performance/` | Classification of detected ground truth, without a confidence cutoff |
| `classification_allBoxes_performances/without_threshold/` | All-box matrices accepting all returned scores |
| `classification_allBoxes_performances/optimized_threshold/` | All-box matrices using cutoffs selected on tuning data |
| `classification_allBoxes_performances/best_thresholds.json` | Selected cutoffs and tuning settings |
| `classification_allBoxes_performances/threshold_sweep.csv` | Macro-F1 scores across confidence cutoffs |

## Reference: error-examination reports

| File | Contents |
|---|---|
| `classification_summary.csv` | Error counts and percentages by class, size, occlusion, and truncation |
| `classification_objects.csv` | Per-object detection status, class scores, target rank, and failure indicators |
| `classification_summary.json` | Summary results and metric definitions |

## Reference: scripts

| Script | Purpose |
|---|---|
| `confusionMatrixClassification.py` | Entry point for confusion matrices and threshold comparisons |
| `examineClassification.py` | Entry point for per-object classification-error diagnostics |
