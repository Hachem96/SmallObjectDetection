# Classification-weighted s21222 training

[Project guide](../../README.md) · [Base training guide](../README.md)

Train the modified nano P2 model while gradually increasing classification-loss weight:

- Keep the original gain during the first training epochs.
- Increase it smoothly over a chosen ramp period.
- Hold a fixed multiplier for the rest of training.

This entrypoint reuses the base s21222 training pipeline, including preparation, architecture, optimizer, validation, checkpoints, and final evaluation. It changes the classification-loss gain schedule.

## 1. Prepare the environment and data

Follow the [base training guide](../README.md) to install dependencies, configure paths, download nano initialization weights, and prepare VisDrone tiles.

Run commands from the **repository root**. Use `fineTuning/finetune_config.yaml`, or copy it and choose a separate `output_dir` to group this experiment's runs.

## 2. Start training

```bash
python fineTuning/improveClassification/fineTune_yolo26_s21222.py --config fineTuning/finetune_config.yaml --weights ../weights/yolo26n.pt --cls-unchanged-epochs 30 --cls-ramp-epochs 20 --cls-final-multiplier 2.0
```

With these settings, epochs 1–30 use the original classification gain. Epochs 31–50 increase it using a half-cosine ramp. From epoch 51 onward, it stays at twice the original gain.

The schedule applies to both one-to-many and one-to-one classification losses. Assignment, classification targets, and localization-loss gains retain their base behavior. This changes classification's contribution to training; it does not set inference confidence thresholds or balance individual classes.

All base options are forwarded, including `--prepareData`, `--p2-yaml`, `--epochs`, and validation settings. As in the base s21222 trainer, `--prepareData` prepares data and then trains and evaluates.

## 3. Find the outputs

Training runs and final evaluation reports use the locations configured for the base trainer. Fresh training runs receive incremented directories to avoid overwriting existing runs.

Each run also saves:

- `classification_loss_schedule.json`: schedule settings and recorded resume changes.
- `classification_loss_weights.csv`: classification gain by epoch.
- A schedule JSON beside the checkpoints. Keep it when copying a checkpoint.

Training classification losses include the scheduled gain. EMA validation loss uses the original gain for a consistent scale. Compare validation metrics rather than absolute training-loss values across different gains.

## 4. Resume training

```bash
python fineTuning/improveClassification/fineTune_yolo26_s21222.py --resume-training true --checkpoint /path/to/run/weights/last.pt --epochs 100
```

Use a resumable checkpoint with optimizer state. The epoch target includes completed epochs. Omitted schedule options are recovered from the saved schedule JSON; a base-trainer checkpoint without one uses the schedule defaults.

The schedule follows **absolute training epochs**. Resuming after epoch 40 continues at epoch 41 rather than restarting the unchanged period.

To change future schedule behavior, pass explicit schedule options when resuming:

```bash
python fineTuning/improveClassification/fineTune_yolo26_s21222.py --resume-training true --checkpoint /path/to/run/weights/last.pt --epochs 100 --cls-unchanged-epochs 40 --cls-ramp-epochs 10
```

This uses the original gain through total epoch 40 and ramps during epochs 41–50. Changes are printed and recorded in `resume_schedule_changes`. Completed training is preserved. Increasing the unchanged period can lower the next gain toward baseline; it does not undo earlier training.

## Compare the experiment

Keep validation enabled and compare against a base s21222 run at the same inference settings. Check classification accuracy among detected objects alongside localization recall and per-class precision/recall.

A final multiplier of 2 is a starting experiment, not an established optimum. Low class scores can also reflect annotation, assignment, or localization quality. Use the [classification-analysis tools](../../improveClassification/README.md) to inspect failures.

## Schedule definition

For zero-based epoch `e`, unchanged period `N`, ramp length `R`, and final multiplier `M`:

```text
p = clip((e + 1 - N) / R, 0, 1)
cls = base_cls * (1 + (M - 1) * (1 - cos(pi * p)) / 2)
```

Require `N >= 0`, `R >= 1`, and `M >= 1`. With base gain 0.5 and multiplier 2, the final gain is 1.0. Resume recovers the original base gain rather than multiplying an already increased value.

Use `--help` for the extra schedule options and base-trainer arguments. Regression checks run in the project's Ultralytics environment:

```bash
python -m unittest fineTuning.test_training_layout -v
```

## Reference: schedule options

| Option | Default | Meaning |
|---|---|---|
| `--cls-unchanged-epochs` | `30` | Number of initial epochs using the base gain |
| `--cls-ramp-epochs` | `20` | Number of epochs in the smooth ramp |
| `--cls-final-multiplier` | `2.0` | Maximum multiplier of the base classification gain |

## Reference: files

| File | Purpose |
|---|---|
| `fineTune_yolo26_s21222.py` | Add schedule options and delegate to the base s21222 trainer |
| `classification_loss_schedule.py` | Schedule calculation, training callbacks, logging, and resume recovery |
