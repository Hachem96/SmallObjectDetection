"""Download official YOLO26 checkpoints into the models directory."""
import argparse
from pathlib import Path

MODEL_NAMES = tuple(f'yolo26{scale}.pt' for scale in 'nsmlx')
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / 'weights'

def download_models(output_dir=DEFAULT_OUTPUT, models=MODEL_NAMES):
    """Download selected checkpoints; importing this module has no side effects."""
    from ultralytics import YOLO

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in models:
        if name not in MODEL_NAMES:
            raise ValueError(f'Unknown YOLO26 checkpoint: {name}')
        target = output_dir / name
        print(f'Downloading {name} to {target}...')
        YOLO(str(target))
        paths.append(target)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    download_models(args.output_dir, args.models)


if __name__ == '__main__':
    main()
