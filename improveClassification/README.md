# VisDrone classification tools

[Global project guide](../README.md)

Inspect classification errors and compare confidence cutoffs. These tools do
not train the model. Use a checkpoint with the ten original VisDrone classes
and run commands from the repository root.

## 1. Generate confusion matrices

```bash
python improveClassification/confusionMatrixClassification.py \
  --model /path/to/best.pt --device 0
```

- Reporting uses VisDrone test-dev by default.
- Confidence cutoffs are selected on VisDrone validation data using macro-F1.
- Use `--images` and `--annotations` to change the reporting dataset.
- Use `--tuning-images` and `--tuning-annotations` to change the tuning dataset.
- Both datasets need their original VisDrone annotations.

Results are saved in:

```text
../evaluation_results/<model name>/sahi/classification_results/
```

Open **`confusion_matrices.html`** to browse the results:

- **`classification_performance/`**: Classification of detected GT objects only.
  Missed objects are excluded from the matrices.
- **`classification_allBoxes_performances/without_threshold/`**: Matrices using
  all retained predictions, including missed GT and unmatched predictions as
  background entries.
- **`classification_allBoxes_performances/optimized_threshold/`**: The same
  analysis after applying the confidence cutoffs selected on the tuning data.
- **`classification_allBoxes_performances/best_thresholds.json`**: Selected
  cutoffs and tuning settings.
- **`classification_allBoxes_performances/threshold_sweep.csv`**: Macro-F1
  scores across confidence cutoffs.

Each report covers original and merged classes, overall and by size.
Rows are true classes; columns are predicted classes. GT matching uses
**IoU >= 0.50** by default. Matching is independent per GT in the detected-only
report and one-to-one in the reports with background entries.

## 2. Inspect individual classification errors

```bash
python improveClassification/examineClassification.py \
  --models /path/to/best.pt \
  --images /path/to/VisDrone/images \
  --annotations /path/to/VisDrone/annotations \
  --configuration sahi --device 0
```

Results are saved in:

```text
../evaluation_results/<model name>/<configuration>/examineClassification/
```

- **`classification_summary.csv`**: Error counts and percentages by class,
  size, occlusion and truncation.
- **`classification_objects.csv`**: Details for each GT object, including
  detection status, predicted class, target score and target rank.
- **`classification_summary.json`**: Summary results and metric definitions.

Use `--classification-conf` to change the classification cutoff; the default
is 0.50. Add `--reuse-predictions` to reuse a compatible saved prediction cache.

## Common options

- `--output`: Choose another results root.
- `--height`, `--width`, `--overlap` or `--config`: Set image tiling options.
- Matrix generation automatically reuses compatible caches; add
  `--refresh-predictions` to run inference again.
- Use `--help` on either script for all options.

The implementations live in `eval/`. For training with a classification-loss
schedule, see the [training guide](../fineTuning/improveClassification/README.md).
