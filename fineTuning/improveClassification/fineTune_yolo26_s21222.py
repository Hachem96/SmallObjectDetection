"""Original s21222 training pipeline with a scheduled classification loss gain.

All original CLI/configuration options are forwarded unchanged. Additional flags:
  --cls-unchanged-epochs 30   Preserve the original loss for the first N epochs.
  --cls-ramp-epochs 20        Smoothly ramp the classification gain over R epochs.
  --cls-final-multiplier 2.0  Hold this multiple of the original cls gain afterward.

On resume, omitted schedule flags are recovered from the run's sidecar JSON.
Explicit schedule flags override saved values for subsequent training epochs.
The schedule follows absolute training epochs, including completed resume epochs.
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fineTuning.improveClassification.classification_loss_schedule import (
    ClassificationLossController, ClassificationSchedule,
)


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--cls-unchanged-epochs", type=int)
    parser.add_argument("--cls-ramp-epochs", type=int)
    parser.add_argument("--cls-final-multiplier", type=float)
    supplied = list(sys.argv[1:] if argv is None else argv)
    args, original_args = parser.parse_known_args(supplied)
    overrides = dict(unchanged_epochs=args.cls_unchanged_epochs, ramp_epochs=args.cls_ramp_epochs,
                     final_multiplier=args.cls_final_multiplier)
    try:
        ClassificationSchedule(**{k: v for k, v in overrides.items() if v is not None})
    except ValueError as exc:
        parser.error(str(exc))

    from fineTuning import fineTune_yolo26_s21222 as original
    if "--help" in original_args or "-h" in original_args:
        print(__doc__, flush=True)
    controller = ClassificationLossController(**overrides)
    original_configure = original.configure_training_callbacks

    def configure(model, train_args, config):
        original_configure(model, train_args, config)
        model.add_callback("on_train_start", controller.on_train_start)
        model.add_callback("on_train_epoch_start", controller.on_train_epoch_start)

    # Reuse the exact preparation, architecture, optimizer, resume, validation,
    # checkpoint saving and final evaluation implementation. No copied pipeline.
    previous_argv = sys.argv
    original.configure_training_callbacks = configure
    sys.argv = [str(Path(__file__)), *original_args]
    try:
        original.main()
    finally:
        sys.argv = previous_argv
        original.configure_training_callbacks = original_configure


if __name__ == "__main__":
    main()
