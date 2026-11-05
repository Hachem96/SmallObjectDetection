"""Epoch-based classification gain for the native YOLO detection criterion."""
from copy import copy
from dataclasses import asdict, dataclass
import csv
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class ClassificationSchedule:
    unchanged_epochs: int = 30
    ramp_epochs: int = 20
    final_multiplier: float = 2.0

    def __post_init__(self):
        for name, minimum in (("unchanged_epochs", 0), ("ramp_epochs", 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not math.isfinite(self.final_multiplier) or self.final_multiplier < 1:
            raise ValueError("final_multiplier must be finite and >= 1")

    def multiplier(self, epoch):
        """Zero-based epoch: epochs 1..N unchanged, reach cap at N + ramp."""
        progress = min(max((epoch + 1 - self.unchanged_epochs) / self.ramp_epochs, 0.), 1.)
        return 1 + (self.final_multiplier - 1) * (1 - math.cos(math.pi * progress)) / 2


def set_classification_gain(criterion, gain):
    """Change only cls gains, including both YOLO26 branches.

    Copy hyperparameters so trainer/model args retain the baseline gain. Resume
    must not multiply an already-increased gain, and validation losses should
    retain a fixed scale. Do not replace BCE, assignment, or E2E branch updates.
    """
    branches = [getattr(criterion, key) for key in ("one2many", "one2one") if hasattr(criterion, key)]
    if branches:
        return sum(set_classification_gain(branch, gain) for branch in branches)
    if not hasattr(criterion, "hyp") or not hasattr(criterion.hyp, "cls"):
        raise RuntimeError(f"Unsupported detection criterion: {type(criterion).__name__}")
    criterion.hyp = copy(criterion.hyp)
    criterion.hyp.cls = gain
    return 1


class ClassificationLossController:
    """Callbacks shared by fresh and resumed runs of the original pipeline."""
    def __init__(self, *, unchanged_epochs=None, ramp_epochs=None, final_multiplier=None):
        self.overrides = dict(unchanged_epochs=unchanged_epochs, ramp_epochs=ramp_epochs,
                              final_multiplier=final_multiplier)
        self.schedule = None
        self.base_cls = None
        self.last_logged_epoch = None

    def on_train_start(self, trainer):
        destination = Path(trainer.save_dir)
        manifest = destination / "classification_loss_schedule.json"
        saved = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() and trainer.resume else None
        # Recover the recipe from a copied checkpoint's adjacent sidecar too.
        resume_path = getattr(trainer.args, "resume", None)
        if saved is None and isinstance(resume_path, (str, Path)):
            candidates = (Path(resume_path).parent / manifest.name,
                          Path(resume_path).parent.parent / manifest.name)
            for candidate in candidates:
                if candidate.is_file():
                    saved = json.loads(candidate.read_text(encoding="utf-8"))
                    break
        values = asdict(ClassificationSchedule())
        if saved:
            values.update(saved["schedule"])
        values.update({k: v for k, v in self.overrides.items() if v is not None})
        self.schedule = ClassificationSchedule(**values)
        self.base_cls = float(trainer.args.cls)
        if not math.isfinite(self.base_cls) or self.base_cls <= 0:
            raise ValueError("Baseline cls loss gain must be finite and positive")
        if saved and not math.isclose(self.base_cls, saved["base_cls"]):
            raise ValueError("Resumed baseline cls gain differs from the saved schedule")
        document = dict(schema=1, schedule=asdict(self.schedule), base_cls=self.base_cls,
                        epoch_reference="absolute zero-based trainer.epoch; unchanged_epochs counts completed initial epochs",
                        strategy="half-cosine ramp, then constant; native loss with cls gain changed in both detection branches",
                        validation_loss="baseline gains; training cls losses have the scheduled gain")
        changes = list(saved.get("resume_schedule_changes", [])) if saved else []
        if saved and values != saved["schedule"]:
            previous = ClassificationSchedule(**saved["schedule"])
            changes.append(dict(effective_from_epoch=trainer.start_epoch + 1,
                                previous_schedule=saved["schedule"], new_schedule=values.copy(),
                                previous_next_cls=self.base_cls * previous.multiplier(trainer.start_epoch),
                                new_next_cls=self.base_cls * self.schedule.multiplier(trainer.start_epoch)))
            print(f"[classification loss] Explicit resume overrides: {saved['schedule']} -> {values}; "
                  f"effective from epoch {trainer.start_epoch + 1}", flush=True)
        document["resume_schedule_changes"] = changes
        manifest.write_text(json.dumps(document, indent=2), encoding="utf-8")
        weights = destination / "weights"
        weights.mkdir(exist_ok=True)
        (weights / manifest.name).write_text(json.dumps(document, indent=2), encoding="utf-8")
        self.log_path = destination / "classification_loss_weights.csv"
        self.fields = ["epoch", "base_cls", "cls_multiplier", "effective_cls"]
        previous = []
        if trainer.resume and self.log_path.exists():
            with self.log_path.open(newline="", encoding="utf-8") as stream:
                previous = [r for r in csv.DictReader(stream) if int(r["epoch"]) <= trainer.start_epoch]
        with self.log_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=self.fields)
            writer.writeheader()
            writer.writerows(previous)
        if trainer.epochs <= self.schedule.unchanged_epochs:
            print("[classification loss] Epoch target ends before the classification ramp begins.", flush=True)
        print(f"[classification loss] baseline cls={self.base_cls}; original loss for "
              f"{self.schedule.unchanged_epochs} epochs, cosine ramp over {self.schedule.ramp_epochs} epochs "
              f"to {self.schedule.final_multiplier}x; next epoch={trainer.start_epoch + 1}", flush=True)

    def on_train_epoch_start(self, trainer):
        from ultralytics.utils.torch_utils import unwrap_model
        model = unwrap_model(trainer.model)
        if getattr(model, "criterion", None) is None:
            model.criterion = model.init_criterion()
        multiplier = self.schedule.multiplier(trainer.epoch)
        gain = self.base_cls * multiplier
        set_classification_gain(model.criterion, gain)
        if self.last_logged_epoch != trainer.epoch:
            with self.log_path.open("a", newline="", encoding="utf-8") as stream:
                csv.DictWriter(stream, fieldnames=self.fields).writerow(dict(
                    epoch=trainer.epoch + 1, base_cls=self.base_cls,
                    cls_multiplier=multiplier, effective_cls=gain))
            self.last_logged_epoch = trainer.epoch
            print(f"[classification loss epoch {trainer.epoch + 1}] cls={gain:.6g} ({multiplier:.4g}x)", flush=True)
