import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image
import argparse


VISDRONE_CLASSES = [
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
]


def convert_visdrone_to_yolo(
    dataset_dir,
    output_dir=None,
):
    """
    Convert VisDrone annotations to YOLO format.

    VisDrone annotation format:
        bbox_left,
        bbox_top,
        bbox_width,
        bbox_height,
        score,
        category,
        truncation,
        occlusion

    Original categories:
        0  = ignored regions
        1  = pedestrian
        2  = people
        3  = bicycle
        4  = car
        5  = van
        6  = truck
        7  = tricycle
        8  = awning-tricycle
        9  = bus
        10 = motor
        11 = others

    YOLO classes:
        0..9 = VisDrone categories 1..10
    """

    dataset_dir = Path(dataset_dir)

    image_dir = dataset_dir / "images"
    annotation_dir = dataset_dir / "annotations"

    if output_dir is None:
        output_dir = dataset_dir / "labels"
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    annotation_files = sorted(annotation_dir.glob("*.txt"))

    print(f"Dataset: {dataset_dir}")
    print(f"Annotations: {len(annotation_files)}")

    converted = 0
    skipped = 0

    for ann_file in annotation_files:

        image_file = image_dir / f"{ann_file.stem}.jpg"

        if not image_file.exists():
            # Try other common image extensions
            candidates = list(image_dir.glob(f"{ann_file.stem}.*"))

            if not candidates:
                print(f"WARNING: image not found for {ann_file.name}")
                skipped += 1
                continue

            image_file = candidates[0]

        with Image.open(image_file) as img:
            image_width, image_height = img.size

        yolo_lines = []

        with open(ann_file, "r") as f:
            lines = f.readlines()

        for line in lines:

            line = line.strip()

            if not line:
                continue

            values = line.split(",")

            if len(values) < 8:
                continue

            x, y, w, h = map(int, values[:4])

            # VisDrone category
            category = int(values[5])

            # Ignore:
            #   0 = ignored regions
            #   11 = others
            if category == 0 or category == 11:
                continue

            # Convert VisDrone category 1..10 -> YOLO 0..9
            class_id = category - 1

            # YOLO normalized xywh
            x_center = (x + w / 2) / image_width
            y_center = (y + h / 2) / image_height
            width = w / image_width
            height = h / image_height

            yolo_lines.append(
                f"{class_id} "
                f"{x_center:.6f} "
                f"{y_center:.6f} "
                f"{width:.6f} "
                f"{height:.6f}\n"
            )

        output_file = output_dir / ann_file.name

        with open(output_file, "w") as f:
            f.writelines(yolo_lines)

        converted += 1

    print(f"Converted: {converted}")
    print(f"Skipped:   {skipped}")

    print("\nClasses:")
    for i, name in enumerate(VISDRONE_CLASSES):
        print(f"  {i}: {name}")


def create_dataset_yaml(dataset_root, output_yaml):
    """
    Create a YOLO dataset YAML file.
    """

    dataset_root = Path(dataset_root)

    yaml_content = f"""path: {dataset_root.resolve()}

train: VisDrone2019-DET-train/images
val: VisDrone2019-DET-val/images
test: VisDrone2019-DET-test-dev/images

names:
  0: pedestrian
  1: people
  2: bicycle
  3: car
  4: van
  5: truck
  6: tricycle
  7: awning-tricycle
  8: bus
  9: motor
"""

    with open(output_yaml, "w") as f:
        f.write(yaml_content)

    print(f"Created: {output_yaml}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
        help="VisDrone split directory",
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Output labels directory",
    )

    args = parser.parse_args()

    convert_visdrone_to_yolo(dataset_dir=args.dataset,output_dir=args.output)
