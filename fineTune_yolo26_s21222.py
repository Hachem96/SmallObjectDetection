"""Fine-tune nano YOLO26-P2 with backbone Conv strides [2, 1, 2, 2, 2].

Examples (run in the environment used by finetune_config.yaml):
    python fineTune_yolo26_s21222.py --prepareData
    python fineTune_yolo26_s21222.py --weights /path/to/yolo26n-p2.pt
    python fineTune_yolo26_s21222.py --disable-intermediate-validation
    python fineTune_yolo26_s21222.py --resume-training true --checkpoint /path/to/last.pt
    python fineTune_yolo26_s21222.py --resume-training true --checkpoint /path/to/last.pt --epochs 100

--prepareData optionally accepts true/false. When true, preparation is followed
by training and evaluation. Otherwise the prepared data.yaml must already exist.
disable_intermediate_validation: true in the training config (or the CLI flag)
skips validation between epochs and disables early stopping. Final validation
and the subsequent VisDrone test evaluation still run.
Ultralytics releases the P2 architecture, but no pretrained P2 checkpoints;
without a local P2 checkpoint, compatible official yolo26n.pt weights are used.
"""

import argparse
from copy import deepcopy
import gc
from pathlib import Path
import shutil

import torch
import ultralytics
from ultralytics import YOLO
import yaml

from fineTune_yolo26_visDrone import (
    build_train_arguments,
    load_config,
    prepare_sahi_dataset,
)
from eval_yolo26_visDrone import run_model
from rectangular_training import (
    RectangularDetectionTrainer, input_dimensions, validate_prepared_dataset,
)


SCRIPT_DIR = Path(__file__).resolve().parent
BACKBONE_CONVS = (0, 1, 3, 5, 7)
EXPECTED_HEAD_STRIDES = (2, 4, 8, 16)


def clear_epoch_cuda_cache(trainer):
    """Release unused CUDA cache after each fit epoch without resetting training.

    Do not zero gradients here: Ultralytics can carry gradient accumulation
    across epoch boundaries. Active model/optimizer tensors must remain alive.
    """
    if trainer.device.type != "cuda":
        return
    # Ultralytics also emits on_fit_epoch_end after final model evaluation.
    if getattr(trainer, "_cuda_cache_cleaned_epoch", None) == trainer.epoch:
        return
    device = trainer.device
    torch.cuda.synchronize(device)
    allocated_before = torch.cuda.memory_allocated(device) / 2**30
    reserved_before = torch.cuda.memory_reserved(device) / 2**30
    gc.collect()
    with torch.cuda.device(device):
        torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    allocated_after = torch.cuda.memory_allocated(device) / 2**30
    reserved_after = torch.cuda.memory_reserved(device) / 2**30
    print(
        f"\n[CUDA cleanup epoch {trainer.epoch + 1}] "
        f"allocated: {allocated_before:.3f} -> {allocated_after:.3f} GiB; "
        f"reserved: {reserved_before:.3f} -> {reserved_after:.3f} GiB; "
        f"released cache: {max(0.0, reserved_before - reserved_after):.3f} GiB",
        flush=True,
    )
    trainer._cuda_cache_cleaned_epoch = trainer.epoch


def parse_bool(value):
    if isinstance(value, bool):
        return value
    if value.lower() in {"true", "1", "yes"}:
        return True
    if value.lower() in {"false", "0", "no"}:
        return False
    raise argparse.ArgumentTypeError("Expected true or false.")


def read_dataset_yaml(data_yaml):
    """Validate the prepared dataset before creating the model architecture."""
    if not data_yaml.is_file():
        raise FileNotFoundError(
            f"Prepared dataset YAML not found: {data_yaml}. "
            "Use --prepareData to prepare it before training."
        )
    with data_yaml.open(encoding="utf-8") as stream:
        dataset = yaml.safe_load(stream)
    if not isinstance(dataset, dict):
        raise ValueError(f"Expected a dataset mapping in {data_yaml}.")
    for key in ("train", "val", "names"):
        if not dataset.get(key):
            raise ValueError(f"Dataset YAML is missing {key!r}: {data_yaml}")
    if len(dataset["names"]) != 10:
        raise ValueError("Expected the ten VisDrone classes in the prepared dataset.")
    return dataset


def create_model_yaml(output_dir, num_classes, p2_yaml=None):
    """Copy the installed official P2 graph, changing only backbone Conv #1.

    Cumulative backbone strides are [2, 2, 4, 8, 16], not [2, 1, 4, 8, 16].
    The P2/P3/P4/P5 head consumes strides [2, 4, 8, 16]. All three lateral
    connections still differ by a factor of two, so the official head needs
    no changes. Stride does not change the convolution weight tensor shapes.
    """
    if p2_yaml is None:
        p2_yaml = (
            Path(ultralytics.__file__).resolve().parent
            / "cfg" / "models" / "26" / "yolo26-p2.yaml"
        )
    p2_yaml = Path(p2_yaml)
    if not p2_yaml.is_file():
        raise FileNotFoundError(
            f"YOLO26-P2 architecture not found: {p2_yaml}. "
            "Use an Ultralytics version with YOLO26-P2 or pass --p2-yaml."
        )
    with p2_yaml.open(encoding="utf-8") as stream:
        architecture = deepcopy(yaml.safe_load(stream))

    for index in BACKBONE_CONVS:
        layer = architecture["backbone"][index]
        if layer[2] != "Conv" or len(layer[3]) < 3 or layer[3][2] != 2:
            raise ValueError(f"Expected a stride-2 Conv at backbone layer {index}.")
    detect = architecture["head"][-1]
    if detect[2] != "Detect" or detect[0] != [19, 22, 25, 28]:
        raise ValueError("Expected the official four-output YOLO26-P2 head.")

    architecture["backbone"][1][3][2] = 1
    architecture["scale"] = "n"
    architecture["nc"] = num_classes
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # The nano scale must also be in the filename: Ultralytics infers it there.
    model_yaml = output_dir / "yolo26n-p2-s21222.yaml"
    with model_yaml.open("w", encoding="utf-8") as stream:
        stream.write(
            "# YOLO26 nano P2; backbone Conv strides: 2,1,2,2,2\n"
            "# Cumulative backbone strides: 2,2,4,8,16\n"
            "# Detection output strides: 2,4,8,16\n"
        )
        yaml.safe_dump(architecture, stream, sort_keys=False)
    print(f"Modified nano architecture saved to: {model_yaml}")
    return model_yaml


def resolve_weights(weights=None):
    if weights is not None:
        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(f"Initialization checkpoint not found: {weights}")
        return weights
    # Prefer a P2 checkpoint previously created with create_yolo26_p2.py.
    for directory in (SCRIPT_DIR / "weights", SCRIPT_DIR.parent / "weights"):
        candidate = directory / "yolo26n-p2.pt"
        if candidate.is_file():
            return candidate
    for directory in (SCRIPT_DIR / "weights", SCRIPT_DIR.parent / "weights"):
        candidate = directory / "yolo26n.pt"
        if candidate.is_file():
            print(
                "No local nano P2 checkpoint found. Initializing compatible "
                f"layers from official standard nano weights: {candidate}. "
                "Unmatched P2 layers start with fresh weights."
            )
            return candidate
    raise FileNotFoundError(
        "Provide --weights /path/to/yolo26n-p2.pt or place official "
        "yolo26n.pt in the weights directory."
    )


def fine_tune_model(model_yaml, weights, data_yaml, config):
    validate_prepared_dataset(data_yaml, config)
    source = YOLO(str(weights), task="detect")
    source_yaml = source.model.yaml
    if source_yaml.get("scale") != "n":
        raise ValueError("This experiment requires a nano YOLO26 checkpoint.")
    # Guard against accidentally initializing from a different YOLO family.
    expected_backbone = load_config(model_yaml)["backbone"]
    expected_backbone[1][3][2] = 2
    if (not source_yaml.get("end2end") or source_yaml.get("reg_max") != 1
            or source_yaml["backbone"] != expected_backbone):
        raise ValueError("Expected YOLO26 nano detection initialization weights.")
    source_strides = tuple(int(value) for value in source.model.stride.tolist())
    if source_strides not in {(8, 16, 32), (4, 8, 16, 32)}:
        raise ValueError(f"Expected standard nano or nano P2 weights, got {source_strides}.")
    print(f"Initialization: {weights} (source detection strides: {source_strides})")

    model = YOLO(str(model_yaml), task="detect")
    model.load(str(weights))
    strides = tuple(int(value) for value in model.model.stride.tolist())
    if strides != EXPECTED_HEAD_STRIDES:
        raise RuntimeError(f"Expected detection strides {EXPECTED_HEAD_STRIDES}, got {strides}.")
    print(f"Verified modified detection strides: {strides}")
    crop_height, crop_width = input_dimensions(config)
    model_name = f"yolo26n-p2-s21222_{crop_height}x{crop_width}"
    output_root = Path(config["output_dir"])
    train_args = build_train_arguments(config)
    train_args.update(
        data=str(data_yaml), project=str(output_root), name=model_name,
        exist_ok=False,
    )
    configure_training_callbacks(model, train_args, config)
    print(f"Training configuration: {train_args}")
    model.train(trainer=RectangularDetectionTrainer, **train_args)
    return save_fine_tuned_checkpoint(model)


def configure_training_callbacks(model, train_args, config):
    """Apply the same cleanup and validation settings to fresh and resumed runs."""
    if parse_bool(config.get("clear_cuda_each_epoch", True)):
        model.add_callback("on_fit_epoch_end", clear_epoch_cuda_cache)
        print("Unconditional CUDA cache cleanup enabled at each epoch boundary.")
    if "disable_intermediate_validation" in config:
        train_args["val"] = not parse_bool(config["disable_intermediate_validation"])
    if parse_bool(config.get("disable_intermediate_validation", False)):
        # Ultralytics still validates at the final epoch with val=False.
        # Disable early stopping too: possible_stop would force validation
        # before the final epoch even when val=False.
        train_args.update(val=False, patience=0)
        print("Intermediate validation and early stopping disabled; final validation remains enabled.")


def save_fine_tuned_checkpoint(model):
    # Use the trainer's real directory (Ultralytics may increment a run name).
    best_checkpoint = Path(model.trainer.best)
    if not best_checkpoint.is_file():
        raise FileNotFoundError(f"Training finished without best.pt: {best_checkpoint}")
    final_checkpoint = (
        Path(model.trainer.save_dir)
        / f"{Path(model.trainer.save_dir).name}_fineTuned.pt"
    )
    shutil.copy2(best_checkpoint, final_checkpoint)
    print(f"Fine-tuned model saved to: {final_checkpoint}")
    return final_checkpoint


def resume_epoch_target(config, checkpoint):
    """Select a total target strictly beyond the completed epoch count."""
    target = config.get("epochs", checkpoint.get("train_args", {}).get("epochs"))
    if isinstance(target, bool) or not isinstance(target, int) or target <= 0:
        raise ValueError("epochs must be a positive integer total target.")
    completed = checkpoint.get("epoch", -1) + 1
    if target <= completed:
        raise ValueError(
            f"Checkpoint completed {completed} epochs; epochs={target} leaves no training. "
            f"Set epochs greater than {completed}."
        )
    return target


def resume_fine_tuning(checkpoint, data_yaml, dataset, config):
    """Resume the modified model, optimizer, scaler and epoch from last.pt.

    Ultralytics restores the original run's training recipe and output folder.
    It permits runtime overrides such as batch/imgsz/workers/device/validation;
    epochs is the configurable total target, including already completed epochs.
    Optimizer, LR recipe and augmentation settings remain checkpoint values.
    The configured data.yaml supplies the train/val images and YOLO annotations.
    """
    validate_prepared_dataset(data_yaml, config)
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {checkpoint}")
    model = YOLO(str(checkpoint), task="detect")
    strides = tuple(int(value) for value in model.model.stride.tolist())
    if model.model.yaml.get("scale") != "n" or strides != EXPECTED_HEAD_STRIDES:
        raise ValueError("Resume requires a checkpoint from the nano P2 s21222 experiment.")
    if not model.ckpt or model.ckpt.get("epoch", -1) < 0 or model.ckpt.get("optimizer") is None:
        raise ValueError("Checkpoint has no resumable training state. Use last.pt from an unfinished run.")
    names = dataset["names"]
    expected_names = names if isinstance(names, list) else [names[i] for i in range(len(names))]
    actual_names = [model.names[i] for i in range(len(model.names))]
    if actual_names != expected_names:
        raise ValueError("Prepared dataset class names/order do not match the resume checkpoint.")

    saved_args = model.ckpt.get("train_args", {})
    target_epochs = resume_epoch_target(config, model.ckpt)
    runtime_keys = {"epochs", "batch", "imgsz", "device", "workers", "patience", "close_mosaic", "rect", "multi_scale", "mosaic", "mixup"}
    configured_args = build_train_arguments(config)
    train_args = {key: value for key, value in configured_args.items() if key in runtime_keys}
    for key in ("cache", "plots", "channels_last", "save_period"):
        if key in config:
            train_args[key] = config[key]
    train_args.update(data=str(data_yaml), resume=str(checkpoint.resolve()), epochs=target_epochs)
    configure_training_callbacks(model, train_args, config)
    unchanged = {
        key: saved_args.get(key)
        for key, value in configured_args.items()
        if key not in runtime_keys and key in saved_args and value != saved_args[key]
    }
    if unchanged:
        print(f"Resume retains these checkpoint settings instead of changed config values: {unchanged}")
    print(f"Resuming from: {checkpoint}")
    print(f"Next epoch: {model.ckpt['epoch'] + 2}; configured dataset: {data_yaml}")
    print(f"Total epoch target: {target_epochs}; remaining epochs: {target_epochs - model.ckpt['epoch'] - 1}")
    print(f"Resume runtime configuration: {train_args}")
    model.train(trainer=RectangularDetectionTrainer, **train_args)
    return save_fine_tuned_checkpoint(model)


def test(model_path, config):
    """Use the existing SAHI evaluation and original-image size categories."""
    return run_model(
        model_path=str(model_path),
        image_dir=str(config["test_images"]),
        annotation_dir=str(config["test_annotations"]),
        output_dir=str(config["evaluation_dir"]),
        configuration="sahi",
        crop_size=input_dimensions(config),
        overlap=float(config.get("overlap", 0.20)),
        prediction_conf=float(config.get("test_conf", 0.001)),
        prediction_iou=float(config.get("test_iou", 0.7)),
        merge_iou=float(config.get("test_merge_iou", 0.5)),
        min_visible_fraction=float(config.get("test_min_visible_fraction", 0.50)),
        device=config.get("device"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(SCRIPT_DIR / "finetune_config.yaml"))
    parser.add_argument(
        "--prepareData", type=parse_bool, nargs="?", const=True, default=False,
        help="Prepare SAHI train/val data, then train and test (default: false).",
    )
    parser.add_argument("--weights", help="Local nano P2 or official standard nano checkpoint.")
    parser.add_argument("--p2-yaml", help="Override the installed official YOLO26-P2 YAML.")
    parser.add_argument(
        "--resume-training", "--resumeTraining", "--resume_training",
        type=parse_bool, nargs="?", const=True, default=False,
        help="Restore training from --checkpoint (default: false).",
    )
    parser.add_argument("--checkpoint", "--checkpoint-path", help="Path to an unfinished run's last.pt.")
    parser.add_argument("--epochs", type=int, help="Total epoch target, including completed epochs on resume; overrides config epochs.")
    parser.add_argument(
        "--disable-intermediate-validation", action="store_true",
        help="Skip validation between epochs and disable early stopping; keep final validation.",
    )
    args = parser.parse_args()
    if args.resume_training and not args.checkpoint:
        parser.error("--checkpoint is required when --resume-training is true.")
    if args.checkpoint and not args.resume_training:
        parser.error("Use --resume-training true with --checkpoint.")
    if args.resume_training and (args.weights or args.p2_yaml):
        parser.error("Resume restores its architecture/weights from --checkpoint; omit --weights and --p2-yaml.")
    config = load_config(args.config)
    if args.epochs is not None:
        if args.epochs <= 0:
            parser.error("--epochs must be positive.")
        config["epochs"] = args.epochs
    input_dimensions(config)
    if args.disable_intermediate_validation:
        config["disable_intermediate_validation"] = True

    if args.prepareData:
        data_yaml = Path(prepare_sahi_dataset(config))
    else:
        data_yaml = Path(config["prepared_dataset"]) / "data.yaml"
    dataset = read_dataset_yaml(data_yaml)
    if args.resume_training:
        checkpoint = resume_fine_tuning(args.checkpoint, data_yaml, dataset, config)
    else:
        model_yaml = create_model_yaml(
            Path(config["output_dir"]) / "architectures",
            num_classes=len(dataset["names"]), p2_yaml=args.p2_yaml,
        )
        checkpoint = fine_tune_model(model_yaml, resolve_weights(args.weights), data_yaml, config)
    test(checkpoint, config)


if __name__ == "__main__":
    main()
