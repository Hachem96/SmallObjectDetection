"""Fine-tune standard YOLO26 checkpoints on tiled VisDrone data."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import shutil

from ultralytics import YOLO
from fineTuning.rectangular_training import RectangularDetectionTrainer, input_dimensions, validate_prepared_dataset
from fineTuning.common import (
    build_train_arguments, load_config, prepare_sahi_dataset, get_model_name,
    evaluate_fine_tuned_model as test,
)

def fine_tune_model(model_path, data_yaml,config):
    """
    Fine-tune one YOLO26 checkpoint.
    """

    model_path = Path(model_path)

    validate_prepared_dataset(data_yaml, config)
    crop_height, crop_width = input_dimensions(config)
    model_name = f"{get_model_name(model_path)}_{crop_height}x{crop_width}"

    output_root = Path(config["output_dir"])

    model_output_dir = (output_root / model_name)

    model_output_dir.mkdir(parents=True,exist_ok=True)

    print("\n" + "=" * 70)
    print(f"Fine-tuning: {model_name}")
    print("=" * 70)

    model = YOLO(str(model_path))

    train_args = build_train_arguments(config)

    train_args.update(
        {
            "data": str(data_yaml),
            "project": str(output_root),
            "name": model_name,
            "exist_ok": True,
        }
    )

    print("\nTraining configuration:")

    for key, value in train_args.items():
        print(f"  {key}: {value}")

    model.train(trainer=RectangularDetectionTrainer, **train_args)

    # Ultralytics stores the best checkpoint here:
    best_checkpoint = (output_root/ model_name/ "weights"/ "best.pt")

    if not best_checkpoint.exists():
        raise FileNotFoundError("Training finished but best.pt "f"was not found at {best_checkpoint}")

    final_checkpoint = (output_root/ f"{model_name}_fineTuned.pt")

    shutil.copy2(best_checkpoint,final_checkpoint)

    print(f"\nFine-tuned model saved to:\n" f"{final_checkpoint}")
    return final_checkpoint


# ============================================================
# Evaluation
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune YOLO26 models on "
            "SAHI-style tiled VisDrone data."
        )
    )

    parser.add_argument(
        "--models",
        nargs="+",
        help=("YOLO26 pretrained checkpoint(s).")
    )

    parser.add_argument(
        "--config",
        required=True,
        help="Training configuration YAML.",
    )

    parser.add_argument(
        "--prepareData",
        action="store_true",
        help=("Only prepare the tiled dataset; "
            "do not train."),
    )

    args = parser.parse_args()
    if not args.prepareData and not args.models:
        parser.error("--models is required for training.")

    config = load_config(args.config)
    input_dimensions(config)

    # --------------------------------------------------------
    # Prepare train/val data once.
    # --------------------------------------------------------

    

    if args.prepareData:
        print("Starting dataset preparation...")
        prepare_sahi_dataset(config)
        print("\nDataset preparation completed.")
        return

    # Use the already prepared tiled dataset for training.
    data_yaml = Path(config["prepared_dataset"]) / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Prepared dataset YAML not found at {data_yaml}. "
            "Run once with --prepareData first."
        )

    # --------------------------------------------------------
    # Fine-tune models sequentially.
    # --------------------------------------------------------

    for model_path in args.models:

        fine_tuned_model = fine_tune_model(model_path=model_path,data_yaml=data_yaml,config=config)

        # ----------------------------------------------------
        # Test immediately after training.
        # ----------------------------------------------------

        test(model_path=fine_tuned_model,config=config)

    print("\n" + "=" * 70)
    print("All models processed.")
    print("=" * 70)


if __name__ == "__main__":
    main()
