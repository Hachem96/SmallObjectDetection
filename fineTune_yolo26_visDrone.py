import argparse
import shutil
from pathlib import Path

import cv2
import yaml
from ultralytics import YOLO
from rectangular_training import (
    RectangularDetectionTrainer, input_dimensions, validate_prepared_dataset,
)
from eval_yolo26_visDrone import run_model

# ============================================================
# VisDrone classes
# ============================================================

# VisDrone category IDs -> YOLO class IDs
#
# 1 pedestrian
# 2 people
# 3 bicycle
# 4 car
# 5 van
# 6 truck
# 7 tricycle
# 8 awning-tricycle
# 9 bus
# 10 motor
#
# Category 0 = ignored region
# Category 11 = others
#
# Both are excluded.

VISDRONE_TO_YOLO = {
    1: 0,
    2: 1,
    3: 2,
    4: 3,
    5: 4,
    6: 5,
    7: 6,
    8: 7,
    9: 8,
    10: 9,
}

CLASS_NAMES = [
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


# ============================================================
# Utility
# ============================================================

def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def get_model_name(model_path):
    """
    Convert:
        /weights/yolo26n.pt
        /weights/yolo26s.pt
    into:
        yolo26n
        yolo26s
    """
    return Path(model_path).stem


def read_visdrone_annotation(annotation_file):
    """
    Read VisDrone annotation.

    Format:
        bbox_left,bbox_top,bbox_width,bbox_height,
        score,category,truncation,occlusion
    """

    objects = []

    if not annotation_file.exists():
        return objects

    with open(annotation_file, "r") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            values = line.split(",")

            if len(values) < 8:
                continue

            x = float(values[0])
            y = float(values[1])
            w = float(values[2])
            h = float(values[3])

            category = int(values[5])

            if category not in VISDRONE_TO_YOLO:
                continue

            objects.append(
                {
                    "x1": x,
                    "y1": y,
                    "x2": x + w,
                    "y2": y + h,
                    "class_id": VISDRONE_TO_YOLO[category],
                }
            )

    return objects


# ============================================================
# Crop generation
# ============================================================

def generate_crops(image_width, image_height, crop_height, crop_width, overlap=0.20):
    """Return full tiles only; stop each axis independently at its last stride."""
    if crop_height <= 0 or crop_width <= 0:
        raise ValueError("Crop dimensions must be positive.")
    if not 0.0 <= overlap < 1.0:
        raise ValueError("overlap must be in [0, 1).")
    stride_x = int(round(crop_width * (1.0 - overlap)))
    stride_y = int(round(crop_height * (1.0 - overlap)))
    if min(stride_x, stride_y) <= 0:
        raise ValueError("Overlap must leave a stride of at least one pixel.")
    if image_width < crop_width or image_height < crop_height:
        return []
    return [
        (x, y, x + crop_width, y + crop_height)
        for y in range(0, image_height - crop_height + 1, stride_y)
        for x in range(0, image_width - crop_width + 1, stride_x)
    ]


def box_inside_crop(box, crop):
    """Keep valid boxes strictly inside all four edges; never clip a box."""
    x1, y1, x2, y2 = crop
    return (x1 < box["x1"] < box["x2"] < x2
            and y1 < box["y1"] < box["y2"] < y2)


def box_to_yolo(box, crop_width, crop_height):
    """
    Convert crop-relative xyxy box to normalized YOLO format.
    """

    x1 = box["x1"]
    y1 = box["y1"]
    x2 = box["x2"]
    y2 = box["y2"]

    w = x2 - x1
    h = y2 - y1
    xc = (x1 + x2) / 2.0
    yc = (y1 + y2) / 2.0

    return (xc / crop_width,yc / crop_height, w / crop_width, h / crop_height)


# ============================================================
# Dataset preparation
# ============================================================

def find_split(root, split):
    """
    Supports common VisDrone layouts.
    Examples:
        root/
            VisDrone2019-DET-train/
                images/
                annotations/

            VisDrone2019-DET-val/
                images/
                annotations/
    Split: train, val
    """

    root = Path(root)

    candidates = [root / f"VisDrone2019-DET-{split}", root / split]

    for candidate in candidates:
        if (
            (candidate / "images").exists()
            and (candidate / "annotations").exists()
        ):
            return candidate

    raise FileNotFoundError(f"Could not find VisDrone {split} dataset under {root}.")


def prepare_split(source_split, output_root, split, crop_height, crop_width, overlap):
    """
    Crop one VisDrone split and create YOLO labels.
    """

    source_split, output_root = Path(source_split), Path(output_root)
    source_resolved, output_resolved = source_split.resolve(), output_root.resolve()
    if (source_resolved == output_resolved or source_resolved in output_resolved.parents
            or output_resolved in source_resolved.parents):
        raise ValueError("Crop output must be separate from the source split tree.")
    generate_crops(crop_width, crop_height, crop_height, crop_width, overlap)
    source_images = source_split / "images"
    source_annotations = source_split / "annotations"

    output_images = output_root / "images" / split
    output_labels = output_root / "labels" / split

    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)

    # Remove only generated tiles and their caches when rebuilding this split.
    # Source images are never deleted.
    for folder in (output_images, output_labels):
        for previous in folder.glob("*_crop_*"):
            if previous.is_file() and previous.suffix in {".jpg", ".txt", ".npy"}:
                previous.unlink()
    (output_labels.parent / f"{split}.cache").unlink(missing_ok=True)

    image_files = sorted(
        list(source_images.glob("*.jpg"))
        + list(source_images.glob("*.JPG"))
        + list(source_images.glob("*.png"))
    )

    print(f"[{split}] Found {len(image_files)} images.")

    total_crops = 0
    total_boxes = 0
    discarded_boxes = 0
    skipped_small_images = 0

    for image_index, image_path in enumerate(image_files):

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"WARNING: could not read {image_path}")
            continue

        image_height, image_width = image.shape[:2]

        if image_width < crop_width or image_height < crop_height:
            skipped_small_images += 1
            continue

        annotation_path = (source_annotations/ f"{image_path.stem}.txt")

        objects = read_visdrone_annotation(annotation_path)

        crops = generate_crops(image_width=image_width,image_height=image_height,
                               crop_height=crop_height, crop_width=crop_width, overlap=overlap)

        for crop_index, crop in enumerate(crops):

            x1, y1, x2, y2 = crop

            crop_image = image[y1:y2, x1:x2]

            crop_boxes = []

            for obj in objects:

                if not box_inside_crop(obj, crop):
                    if (obj["x2"] > x1 and obj["x1"] < x2
                            and obj["y2"] > y1 and obj["y1"] < y2):
                        discarded_boxes += 1
                    continue
                clipped = obj.copy()

                # Convert coordinates from original-image
                # coordinates to crop-relative coordinates.
                clipped["x1"] -= x1
                clipped["x2"] -= x1
                clipped["y1"] -= y1
                clipped["y2"] -= y1

                crop_boxes.append(clipped)

            # Give every tile a unique name.
            crop_name = (f"{image_path.stem}" f"_crop_{crop_index:04d}")

            output_image_path = (output_images / f"{crop_name}.jpg")

            output_label_path = (output_labels / f"{crop_name}.txt")

            if not cv2.imwrite(str(output_image_path), crop_image):
                raise OSError(f"Could not write crop: {output_image_path}")

            with open(output_label_path, "w") as f:

                for box in crop_boxes:

                    xc, yc, w, h = box_to_yolo(box, crop_width,crop_height)

                    f.write(
                        f"{box['class_id']} "
                        f"{xc:.8f} "
                        f"{yc:.8f} "
                        f"{w:.8f} "
                        f"{h:.8f}\n"
                    )

                    total_boxes += 1

            total_crops += 1

        if (image_index + 1) % 100 == 0:

            print(f"[{split}] " f"{image_index + 1}/{len(image_files)} " f"images processed")

    print(
        f"[{split}] Finished. "
        f"crops={total_crops}, "
        f"boxes={total_boxes}, "
        f"discarded_boundary_boxes={discarded_boxes}, "
        f"skipped_small_images={skipped_small_images}"
    )

    if total_crops == 0:
        raise ValueError(f"[{split}] No full crops fit the configured dimensions.")


def create_data_yaml(output_root, config):
    """
    Create the Ultralytics dataset YAML.
    """

    crop_height, crop_width = input_dimensions(config)
    data_yaml = {
        "input_height": crop_height,
        "input_width": crop_width,
        "crop_overlap": float(config.get("overlap", 0.20)),
        "crop_policy": "full_tiles_strict_boxes_v1",
        "path": str(output_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {
            i: name
            for i, name in enumerate(CLASS_NAMES)
        },
    }

    yaml_path = output_root / "data.yaml"

    with open(yaml_path, "w") as f:
        yaml.safe_dump(data_yaml,f,sort_keys=False)
    return yaml_path


def prepare_sahi_dataset(config):
    """
    Prepare tiled train/val data.
    """

    root = Path(config["root"])
    output_root = Path(config["prepared_dataset"])

    crop_height, crop_width = input_dimensions(config)

    overlap = float(config.get("overlap", 0.20))


    print("=" * 70)
    print("Preparing SAHI-style VisDrone dataset")
    print("=" * 70)

    print(f"Input root:       {root}")
    print(f"Output dataset:   {output_root}")
    print(f"Crop H x W:       {crop_height} x {crop_width}")
    print(f"Overlap:          {overlap}")
    print("Objects:          strictly inside crop boundaries")

    root_resolved, output_resolved = root.resolve(), output_root.resolve()
    if (root_resolved == output_resolved or root_resolved in output_resolved.parents
            or output_resolved in root_resolved.parents):
        raise ValueError("prepared_dataset must be separate from the source dataset tree.")
    # Validate tiling settings before replacing any generated crops.
    generate_crops(crop_width, crop_height, crop_height, crop_width, overlap)
    output_root.mkdir(parents=True,exist_ok=True)
    (output_root / "data.yaml").unlink(missing_ok=True)

    train_split = find_split( root,"train")

    val_split = find_split(root,"val")

    prepare_split(
        source_split=train_split,
        output_root=output_root,
        split="train",
        crop_height=crop_height,
        crop_width=crop_width,
        overlap=overlap,
    )

    prepare_split(
        source_split=val_split,
        output_root=output_root,
        split="val",
        crop_height=crop_height,
        crop_width=crop_width,
        overlap=overlap,
    )

    data_yaml = create_data_yaml(output_root, config)
    print(f"\nDataset YAML created at:\n"f"{data_yaml}")
    return data_yaml


# ============================================================
# Fine-tuning
# ============================================================

def build_train_arguments(config):
    """
    Translate YAML configuration into Ultralytics
    model.train() arguments.
    """

    allowed_arguments = [
        "epochs",
        "batch",
        "device",
        "workers",
        "patience",
        "optimizer",
        "lr0",
        "lrf",
        "weight_decay",
        "warmup_epochs",
        "hsv_h",
        "hsv_s",
        "hsv_v",
        "degrees",
        "translate",
        "scale",
        "shear",
        "perspective",
        "flipud",
        "fliplr",
        "mosaic",
        "mixup",
        "close_mosaic",
        "seed",
        "deterministic",
    ]

    args = {}

    for key in allowed_arguments:

        if key in config:
            args[key] = config[key]

    crop_height, crop_width = input_dimensions(config)
    # Ultralytics only accepts scalar imgsz for training. The custom trainer
    # fixes train/val batch shapes to H,W instead of letting it square-pad.
    args.update(imgsz=max(crop_height, crop_width), rect=True, multi_scale=0.0,
                mosaic=0.0, mixup=0.0, close_mosaic=0)
    return args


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

def test(model_path, config):
    """
    Evaluate one fine-tuned model using the existing
    VisDrone evaluation pipeline.

    Evaluation is performed with the SAHI configuration
    on the original VisDrone test images.
    """

    model_path = Path(model_path)

    evaluation_root = Path(config["evaluation_dir"])
    evaluation_root.mkdir(parents=True,exist_ok=True)

    model_name = get_model_name(model_path)

    test_images = config["test_images"]
    test_annotations = config["test_annotations"]

    crop_height, crop_width = input_dimensions(config)

    overlap = float(config.get("overlap", 0.20))

    prediction_conf = float(config.get("test_conf", 0.001))

    prediction_iou = float(config.get("test_iou", 0.7))

    merge_iou = float(config.get("test_merge_iou", 0.5))

    device = config.get("device",None)

  

    print("\n" + "=" * 70)
    print(f"Testing: {model_name}")
    print("=" * 70)

    run_model(
        model_path=str(model_path),
        image_dir=str(test_images),
        annotation_dir=str(test_annotations),
        output_dir=str(evaluation_root / model_name),
        configuration="sahi",
        overlap=overlap,
        crop_size=(crop_height, crop_width),
        min_visible_fraction=float(config.get("test_min_visible_fraction", 0.50)),
        prediction_conf=prediction_conf,
        prediction_iou=prediction_iou,
        merge_iou=merge_iou,
        device=device,
    )

    print(f"Evaluation completed for {model_name}")

# ============================================================
# Main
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
