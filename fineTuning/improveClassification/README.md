# Classification-weighted s21222 fine-tuning

[Global project guide](../../README.md)

`fineTune_yolo26_s21222.py` in this folder delegates to the trainer in `fineTuning/`.
It uses the same data preparation, P2/s21222 architecture, weight checks,
rectangular inputs, augmentations, optimizer/LR schedule, CUDA cleanup,
validation, resume behavior, checkpoint saving and final VisDrone evaluation.
The only training-objective change is the classification loss gain schedule.
The original script and YAML are not edited.

```bash
python fineTuning/improveClassification/fineTune_yolo26_s21222.py \
  --config fineTuning/finetune_config.yaml \
  --cls-unchanged-epochs 30 \
  --cls-ramp-epochs 20 \
  --cls-final-multiplier 2.0
```

Original options such as `--prepareData`, `--weights`, `--p2-yaml`, `--epochs`,
`--disable-intermediate-validation`, and `--resume-training true --checkpoint ...`
still work. The default config is the `fineTuning/finetune_config.yaml`.
Output directories/names also follow the original script; its fresh-run directory
incrementing prevents overwrites. Use a separate output directory in a copied
config if you want this experiment grouped separately.

The recommended initial experiment is:

| Epochs (one-based) | Classification gain |
|---|---|
| 1–30 | Original gain |
| 31–50 | Half-cosine increase from original to 2× original |
| 51 onward | Hold at 2× original |

For zero-based epoch `e`, set `p = clip((e + 1 - N) / R, 0, 1)` and
`cls = base_cls * [1 + (M - 1) * (1 - cos(pi*p)) / 2]`.
With the Ultralytics default `base_cls=0.5`, the final gain is `1.0`.
`N`, `R`, and `M` are the three CLI options above; `N >= 0`, `R >= 1`, `M >= 1`.
This applies to both the one-to-many and one-to-one classification losses.
Native assignment, BCE targets, box/L1/DFL gains, and YOLO26's progression between
head losses are preserved. It increases classification's influence relative to
localization; it is not per-class balancing or a change in inference confidence.

Increasing the multiplier smoothly is a conservative starting experiment, not an
established optimum. Start with 2×; compare against the original recipe, then
consider 3× only if classification improves without harming localization or
precision. Avoid continually increasing the gain without a cap. Keep validation
enabled, compare conditional classification accuracy on localized objects plus
per-class precision/recall and localization recall, and rerun the examination
script at the same inference settings. Falling below a score cutoff is not proof
that classification weighting is the cause: the score targets are quality-aware,
and annotation, assignment and localization quality can affect scores. The share
of rank-1 low-score cases among failures also does not give an overall error rate.

Each run records `classification_loss_schedule.json` and
`classification_loss_weights.csv` in its actual training directory. A second
schedule JSON is placed beside the checkpoints; keep it when copying a checkpoint.
Baseline trainer/model arguments remain unchanged, so resume does not accidentally
multiply an already increased gain. Logged training classification losses include
the scheduled gain; EMA validation loss uses the original gain for a consistent
scale. Compare validation metrics, not the absolute training loss across gains.

Resume recovers omitted schedule options from the run's saved JSON. Explicit
CLI schedule options override their saved values for subsequent training epochs.
Changes are printed and recorded in `resume_schedule_changes` in both JSON files,
including their effective epoch and old/new settings and next-epoch gains.
Completed epochs and their weight-log rows are preserved; future or incomplete
rows are removed when resuming. Increasing the initial unchanged epoch count may
reduce the next classification gain back toward the baseline; previous training
is not undone. For example, `--cls-unchanged-epochs 40 --cls-ramp-epochs 10`
keeps the baseline through total epoch 40, ramps during epochs 41–50, and caps
at epoch 50. If resuming past epoch 40, the ramp starts at the corresponding
absolute epoch rather than restarting.
For a checkpoint from the original script with no schedule JSON, defaults apply.
The schedule uses **absolute training epochs**: resuming after epoch 40 continues
the ramp at epoch 41; it does not wait another 30 epochs. The original script's
checkpoint restrictions still apply: `--weights` accepts standard/P2 initialization
weights; continuing an existing s21222 run uses a resumable `last.pt` through
`--resume-training true --checkpoint ...` with a larger total `--epochs` target.

```bash
python -m unittest fineTuning.test_training_layout -v
```

Tests cover boundaries/capping, both loss branches, unchanged localization losses,
classification gradients, CLI forwarding, resumed recipe recovery and a three-epoch
CPU training run using the actual s21222 architecture with synthetic data.
