import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

"""Edit the settings below, then run: python save_missed_visdrone_objects.py.

Requires numpy, opencv-python, ultralytics (and pandas for tiled inference).
Use original VisDrone test-dev annotations, not converted YOLO labels.
"""
from pathlib import Path
import random

import cv2
import numpy as np

from eval.detection_metrics import overlap_matrices
from common.visdrone_definitions import CLASS_NAMES


# ======================== EDIT THESE PARAMETERS ========================
# Relative paths are relative to this script. Absolute paths also work.
WEIGHTS_DIRECTORY = "../weights/customSolutions/yolo26n-p2-s21222_512x640/weights"
WEIGHTS_PATTERN = "best.pt"         # Use "*.pt" to include last.pt, etc.
RECURSIVE_WEIGHTS = True            # Find weights in nested model folders.
IMAGE_DIRECTORY = "../visDrone/VisDrone2019-DET-test-dev/images"
ANNOTATION_DIRECTORY = "../visDrone/VisDrone2019-DET-test-dev/annotations"
OUTPUT_DIRECTORY = "../missed_visdrone_objects"
MAX_IMAGES_TO_SAVE = 50             # TOTAL across all models, per script run.
SHUFFLE_SEED = None                # None = new random order each run; integer = repeatable order.
TARGET_CLASS = "motor"        # Name from CLASS_NAMES in visdrone_definitions.py.
RECALL = True                     # True: missed GT; False: false-positive predictions.
# Options: pedestrian, people, bicycle, car, van, truck, tricycle,
#          awning-tricycle, bus, motor. Set None to include all classes.

# Object size is ORIGINAL bounding-box AREA in pixels squared (width * height).
# RECALL=True uses GT box area; RECALL=False uses predicted box area.
# Include MIN_OBJECT_AREA; exclude MAX_OBJECT_AREA. No resizing for this test.
# For example, a 8x40 box has area 320 and belongs to the range below.
MIN_OBJECT_AREA = 16 * 16           # Use multiplication *, NOT exponent **.
MAX_OBJECT_AREA = 32 * 32           # float("inf") means no upper bound.
CONFIDENCE_THRESHOLD = 0.4          # Retain predictions with confidence >= this.
DIAGNOSTIC_CONFIDENCE_FLOOR = 0.001 # Infer lower-confidence boxes to explain CT misses.
# Recall: C = wrong class; CT = correct class below threshold; CT+C = both.
# False positives: C = overlaps another GT class; UK = other unmatched prediction
# (background/unknown, duplicate detection, or insufficient localization overlap).
# Diagnostics use surviving post-NMS boxes. Without sufficient overlap, use "missed".
MATCH_IOU_THRESHOLD = 0.5           # Detection requires same class and IoU >= this.

INFERENCE_MODE = "tiled"           # "standard" (whole image) or "tiled".
INPUT_HEIGHT = 512                 # YOLO input H x W; also tile H x W.
INPUT_WIDTH = 640                  # Use multiples of 32.
OVERLAP_PERCENT = 20.0             # Tiled inference only.
PREDICTION_NMS_IOU = 0.5
MERGE_NMS_IOU = 0.5                # Tiled inference only.
DEVICE = 0                     # None = automatic; 0 = GPU; "cpu" = CPU.
# =======================================================================


def resolve_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else Path(__file__).resolve().parents[1] / path


def target_class_id():
    """Resolve the editable class name using the shared VisDrone class list."""
    if TARGET_CLASS is None:
        return None
    if isinstance(TARGET_CLASS, str):
        name = TARGET_CLASS.strip().lower()
        if name in CLASS_NAMES:
            return CLASS_NAMES.index(name)
    raise ValueError(f"TARGET_CLASS must be one of {CLASS_NAMES}, or None; got {TARGET_CLASS!r}")


def validate_settings():
    target_class_id()
    if not isinstance(RECALL, bool):
        raise ValueError("RECALL must be True or False")
    if not isinstance(MAX_IMAGES_TO_SAVE, int) or MAX_IMAGES_TO_SAVE < 0:
        raise ValueError("MAX_IMAGES_TO_SAVE must be a nonnegative integer")
    if not (np.isfinite(MIN_OBJECT_AREA) and 0 <= MIN_OBJECT_AREA < MAX_OBJECT_AREA):
        raise ValueError("Require 0 <= MIN_OBJECT_AREA < MAX_OBJECT_AREA")
    if not 0 <= CONFIDENCE_THRESHOLD <= 1:
        raise ValueError("CONFIDENCE_THRESHOLD must be in [0, 1]")
    if not 0 <= DIAGNOSTIC_CONFIDENCE_FLOOR <= CONFIDENCE_THRESHOLD:
        raise ValueError("Require 0 <= DIAGNOSTIC_CONFIDENCE_FLOOR <= CONFIDENCE_THRESHOLD")
    for name, value in (("MATCH_IOU_THRESHOLD", MATCH_IOU_THRESHOLD),
                        ("PREDICTION_NMS_IOU", PREDICTION_NMS_IOU),
                        ("MERGE_NMS_IOU", MERGE_NMS_IOU)):
        if not 0 < value <= 1:
            raise ValueError(f"{name} must be in (0, 1]")
    if INFERENCE_MODE not in ("standard", "tiled"):
        raise ValueError("INFERENCE_MODE must be 'standard' or 'tiled'")
    if any(not isinstance(v, int) or v <= 0 or v % 32 for v in (INPUT_HEIGHT, INPUT_WIDTH)):
        raise ValueError("INPUT_HEIGHT/INPUT_WIDTH must be positive multiples of 32")
    if not 0 <= OVERLAP_PERCENT < 100:
        raise ValueError("OVERLAP_PERCENT must be in [0, 100)")
    if INFERENCE_MODE == "tiled":
        from eval.eval_yolo26_visDrone import generate_crops
        generate_crops(INPUT_WIDTH, INPUT_HEIGHT, (INPUT_HEIGHT, INPUT_WIDTH),
                       OVERLAP_PERCENT / 100.0)


def load_annotation(path, *, return_ignored=False):
    """Return evaluable GT; score=0, category=0 and category=11 are ignored."""
    boxes, classes, ignored_boxes = [], [], []
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                fields = line.strip().split(",")
                if len(fields) < 8:
                    raise ValueError("expected at least eight comma-separated fields")
                x, y, width, height, score, category = map(float, fields[:6])
                if not np.isfinite([x, y, width, height, score, category]).all():
                    raise ValueError("non-finite annotation value")
                if category != int(category):
                    raise ValueError("category must be an integer")
                if score <= 0 or not 1 <= category <= 10:
                    if width > 0 and height > 0:
                        ignored_boxes.append([x, y, x + width, y + height])
                    continue
                if width <= 0 or height <= 0:
                    raise ValueError("evaluable box must have positive width and height")
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            boxes.append([x, y, x + width, y + height])
            classes.append(int(category) - 1)
    values = (np.asarray(boxes, dtype=float).reshape(-1, 4), np.asarray(classes, dtype=np.int64))
    return (*values, np.asarray(ignored_boxes, dtype=float).reshape(-1, 4)) if return_ignored else values


def validate_model_classes(model):
    """Prevent silently comparing COCO class IDs against VisDrone IDs."""
    def normalize(name):
        name = str(name).strip().lower().replace("_", "-").replace(" ", "-")
        return "motor" if name in ("motorbike", "motorcycle") else name

    names = model.names
    actual = [normalize(names[i]) for i in range(len(names))]
    expected = [normalize(name) for name in CLASS_NAMES]
    if actual != expected:
        raise ValueError(f"Expected a VisDrone checkpoint with classes in order {CLASS_NAMES}; "
                         f"checkpoint has {names}")


def predict_image(model, image):
    if INFERENCE_MODE == "tiled":
        from eval.eval_yolo26_visDrone import predict_tiled
        boxes, scores, classes = predict_tiled(
            model, image, crop_size=(INPUT_HEIGHT, INPUT_WIDTH),
            overlap=OVERLAP_PERCENT / 100.0, conf=DIAGNOSTIC_CONFIDENCE_FLOOR,
            iou=PREDICTION_NMS_IOU, merge_iou=MERGE_NMS_IOU, device=DEVICE)
    else:
        kwargs = dict(source=image, imgsz=(INPUT_HEIGHT, INPUT_WIDTH), rect=False,
                      conf=DIAGNOSTIC_CONFIDENCE_FLOOR, iou=PREDICTION_NMS_IOU,
                      max_det=300, verbose=False)
        if DEVICE is not None:
            kwargs["device"] = DEVICE
        result = model.predict(**kwargs)[0]
        if result.boxes is None:
            return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=np.int64)
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(np.int64)
    valid = (np.isfinite(boxes).all(axis=1) & np.isfinite(scores)
             & (scores >= DIAGNOSTIC_CONFIDENCE_FLOOR)
             & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1]))
    return boxes[valid], scores[valid], classes[valid]


def match_ground_truth(gt_boxes, gt_classes, boxes, scores, classes):
    """Match all classes/sizes once, before filtering errors for visualization."""
    matched = np.zeros(len(gt_boxes), dtype=bool)
    matched_predictions = np.zeros(len(scores), dtype=bool)
    ious, _ = overlap_matrices(boxes, gt_boxes)
    for index in np.argsort(-scores, kind="stable"):
        if not np.isfinite(scores[index]) or scores[index] < CONFIDENCE_THRESHOLD:
            continue
        candidates = np.flatnonzero(~matched & (gt_classes == classes[index]))
        if not len(candidates):
            continue
        best = candidates[np.argmax(ious[index, candidates])]
        if ious[index, best] >= MATCH_IOU_THRESHOLD:
            matched[best] = True
            matched_predictions[index] = True
    return matched, matched_predictions


def find_missed_objects(gt_boxes, gt_classes, boxes, scores, classes):
    """One-to-one, class-aware matching; filter misses by GT size and class."""
    matched, _ = match_ground_truth(gt_boxes, gt_classes, boxes, scores, classes)
    areas = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
    selected = ~matched & (areas >= MIN_OBJECT_AREA) & (areas < MAX_OBJECT_AREA)
    class_id = target_class_id()
    if class_id is not None:
        selected &= gt_classes == class_id
    return np.flatnonzero(selected)


def find_false_positive_objects(gt_boxes, gt_classes, boxes, scores, classes, ignored_boxes=None):
    """Return unmatched above-threshold predictions and C/UK reason codes.

    Match ALL GT sizes first, so a correct match outside the requested size
    range never becomes a false alarm. Filter remaining predictions by their
    own area and predicted class. Ignore predictions overlapping ignored GT
    regions at MATCH_IOU_THRESHOLD, after valid GT matching (VisDrone IoU rule).
    C requires IoU >= MATCH_IOU_THRESHOLD with another annotated class.
    UK also covers duplicates and localization errors; it does not prove that
    nothing is physically present in the image.
    """
    _, matched_predictions = match_ground_truth(gt_boxes, gt_classes, boxes, scores, classes)
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    selected = (~matched_predictions & np.isfinite(scores) & (scores >= CONFIDENCE_THRESHOLD)
                & (areas >= MIN_OBJECT_AREA) & (areas < MAX_OBJECT_AREA))
    class_id = target_class_id()
    if class_id is not None:
        selected &= classes == class_id
    if ignored_boxes is not None and len(ignored_boxes):
        ignore_ious, _ = overlap_matrices(boxes, ignored_boxes)
        selected &= ~np.any(ignore_ious >= MATCH_IOU_THRESHOLD, axis=1)
    indices = np.flatnonzero(selected)
    ious, _ = overlap_matrices(boxes[indices], gt_boxes)
    reasons = {}
    for row, index in enumerate(indices):
        wrong_class = gt_classes != classes[index]
        has_class_error = np.any((ious[row] >= MATCH_IOU_THRESHOLD) & wrong_class)
        reasons[int(index)] = "C" if has_class_error else "UK"
    return indices, reasons


def diagnose_misses(gt_boxes, gt_classes, boxes, scores, classes, missed):
    """Assign explanations with one-to-one matches across ALL ground-truth sizes.

    Reserve actual detections first. Then prefer low-confidence correct-class
    boxes (CT), high-confidence wrong-class boxes (C), and finally boxes with
    both problems (CT+C). Each prediction can explain only one object.
    Labels describe evidence in post-NMS predictions, not proven model causes.
    """
    ious, _ = overlap_matrices(boxes, gt_boxes)
    matched = np.zeros(len(gt_boxes), dtype=bool)
    used = np.zeros(len(scores), dtype=bool)
    reasons = {int(index): "" for index in missed}
    for code, minimum, maximum, same_class in (
            ("", CONFIDENCE_THRESHOLD, float("inf"), True),
            ("CT", DIAGNOSTIC_CONFIDENCE_FLOOR, CONFIDENCE_THRESHOLD, True),
            ("C", CONFIDENCE_THRESHOLD, float("inf"), False),
            ("CT+C", DIAGNOSTIC_CONFIDENCE_FLOOR, CONFIDENCE_THRESHOLD, False)):
        for index in np.argsort(-scores, kind="stable"):
            if (used[index] or not np.isfinite(scores[index])
                    or not minimum <= scores[index] < maximum):
                continue
            class_mask = gt_classes == classes[index]
            candidates = np.flatnonzero(~matched & (class_mask if same_class else ~class_mask))
            if not len(candidates):
                continue
            best = candidates[np.argmax(ious[index, candidates])]
            if ious[index, best] >= MATCH_IOU_THRESHOLD:
                matched[best] = True
                used[index] = True
                if best in reasons:
                    reasons[best] = code
    return reasons


def draw_missed_objects(image, gt_boxes, gt_classes, missed, reasons=None,
                        label_prefix="missed", scores=None):
    """Draw selected GT or predicted boxes, with explicitly identified labels."""
    annotated = image.copy()
    height, width = image.shape[:2]
    for index in missed:
        x1, y1, x2, y2 = np.rint(gt_boxes[index]).astype(int)
        x1, x2 = np.clip([x1, x2], 0, width - 1)
        y1, y2 = np.clip([y1, y2], 0, height - 1)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
        reason = (reasons or {}).get(int(index), "")
        prefix = f"{label_prefix} {reason}" if reason else label_prefix
        label = f"{prefix}: {CLASS_NAMES[gt_classes[index]]}"
        if scores is not None:
            label += f" {scores[index]:.2f}"
        cv2.putText(annotated, label, (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1, cv2.LINE_AA)
    return annotated


def main():
    validate_settings()
    output_dir = resolve_path(OUTPUT_DIRECTORY)
    output_dir.mkdir(parents=True, exist_ok=True)
    if MAX_IMAGES_TO_SAVE == 0:
        print("MAX_IMAGES_TO_SAVE is 0; no inference or images saved.")
        return
    weights_dir = resolve_path(WEIGHTS_DIRECTORY)
    image_dir = resolve_path(IMAGE_DIRECTORY)
    annotation_dir = resolve_path(ANNOTATION_DIRECTORY)
    for directory in (weights_dir, image_dir, annotation_dir):
        if not directory.is_dir():
            raise FileNotFoundError(f"Directory does not exist: {directory}")
    search = weights_dir.rglob if RECURSIVE_WEIGHTS else weights_dir.glob
    checkpoints = sorted(p for p in search(WEIGHTS_PATTERN) if p.is_file())
    if not checkpoints:
        raise FileNotFoundError(f"No weights matching {WEIGHTS_PATTERN!r} in {weights_dir}")
    images = sorted(p for p in image_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not images:
        raise FileNotFoundError(f"No images in {image_dir}")
    # Fail before running inference if the chosen test split has no public GT.
    missing = [annotation_dir / f"{p.stem}.txt" for p in images
               if not (annotation_dir / f"{p.stem}.txt").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} original annotations; first: {missing[0]}. "
                                "Use an annotated split such as VisDrone test-dev.")
    # Shuffle once per run; all checkpoints use the same randomized image order.
    random.Random(SHUFFLE_SEED).shuffle(images)
    from ultralytics import YOLO
    saved = 0
    error_kind = "missed" if RECALL else "false_positive"
    print(f"Models: {len(checkpoints)}; images/model: {len(images)}; "
          f"class: {CLASS_NAMES[target_class_id()] if TARGET_CLASS is not None else 'all'}; "
          f"mode: {'recall (missed GT)' if RECALL else 'false positives (predicted boxes)'}; "
          f"area: [{MIN_OBJECT_AREA}, {MAX_OBJECT_AREA}) px^2; total save limit: {MAX_IMAGES_TO_SAVE}")
    for model_index, checkpoint in enumerate(checkpoints, 1):
        model = YOLO(str(checkpoint))
        validate_model_classes(model)
        # Preserve the relative checkpoint path so nested best.pt files never collide.
        model_dir = output_dir / checkpoint.relative_to(weights_dir).with_suffix("")
        model_saved = 0
        print(f"Model {model_index}/{len(checkpoints)}: {checkpoint}", flush=True)
        for image_index, image_path in enumerate(images, 1):
            image = cv2.imread(str(image_path))
            if image is None:
                raise RuntimeError(f"Cannot read image: {image_path}")
            gt_boxes, gt_classes, ignored_boxes = load_annotation(
                annotation_dir / f"{image_path.stem}.txt", return_ignored=True)
            boxes, scores, classes = predict_image(model, image)
            if RECALL:
                errors = find_missed_objects(gt_boxes, gt_classes, boxes, scores, classes)
                reasons = diagnose_misses(gt_boxes, gt_classes, boxes, scores, classes, errors)
                annotated_boxes, annotated_classes = gt_boxes, gt_classes
            else:
                errors, reasons = find_false_positive_objects(
                    gt_boxes, gt_classes, boxes, scores, classes, ignored_boxes)
                annotated_boxes, annotated_classes = boxes, classes
            if len(errors):
                model_dir.mkdir(parents=True, exist_ok=True)
                destination = model_dir / f"{image_path.stem}_{error_kind}.png"
                annotated = draw_missed_objects(
                    image, annotated_boxes, annotated_classes, errors, reasons,
                    label_prefix="missed GT" if RECALL else "predicted",
                    scores=None if RECALL else scores)
                if not cv2.imwrite(str(destination), annotated):
                    raise RuntimeError(f"Cannot save image: {destination}")
                saved += 1
                model_saved += 1
                print(f"Saved {saved}/{MAX_IMAGES_TO_SAVE}: {destination} "
                      f"({len(errors)} {error_kind} objects)", flush=True)
                if saved >= MAX_IMAGES_TO_SAVE:
                    print("Total save limit reached; stopping all inference.")
                    return
            if image_index % 25 == 0:
                print(f"Processed {image_index}/{len(images)} images; "
                      f"saved for this model: {model_saved}", flush=True)
        print(f"Finished {checkpoint.name}: {model_saved} images saved.", flush=True)
        del model
    print(f"Finished all models: {saved} images saved to {output_dir}")


if __name__ == "__main__":
    main()
