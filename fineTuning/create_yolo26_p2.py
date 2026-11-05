import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


import argparse

from ultralytics import YOLO
import yaml

def create_p2_model(base_weights, p2_yaml, output_dir):
    base_weights = Path(base_weights)
    p2_yaml = Path(p2_yaml)
    output_dir = Path(output_dir)

    # Expected names: yolo26n.pt, yolo26s.pt, etc.
    stem = base_weights.stem
    if stem not in {"yolo26n", "yolo26s", "yolo26m", "yolo26l", "yolo26x"}:
        raise ValueError(f"Expected a standard YOLO26 checkpoint, got: {stem}")

    size = stem[-1]
    output_path = output_dir / f"{stem}-p2.pt"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nCreating {stem}-p2")
    print(f"Architecture: {p2_yaml}")
    print(f"Initialization weights: {base_weights}")

    # Ultralytics selects scale n/s/m/l/x from the filename.
    # Copy the shared YAML to a scale-specific temporary filename
    # so the scale is explicit and does not depend on YAML defaults.
    with open(p2_yaml, "r") as f:
        model_config = yaml.safe_load(f)

    # Explicitly select the scale for this model.
    model_config["scale"] = size

    # Write a scale-specific YAML.
    scaled_yaml = output_dir / f"{stem}-p2.yaml"

    with open(scaled_yaml, "w") as f:
        yaml.safe_dump(
            model_config,
            f,
            sort_keys=False,
        )

    # Construct the selected architecture.
    model = YOLO(str(scaled_yaml))

    # Transfer compatible weights from the standard model.
    model.load(str(base_weights))

    model.info()

    # Save the initialized architecture and transferred weights.
    model.save(str(output_path))

    print(f"Saved: {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="Standard YOLO26 checkpoints to initialize from",
    )
    parser.add_argument(
        "--yaml",
        required=True,
        help="Path to the official yolo26-p2.yaml",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory for generated P2 checkpoints",
    )
    args = parser.parse_args()

    for model_path in args.models:
        create_p2_model(base_weights=model_path, p2_yaml=args.yaml, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
