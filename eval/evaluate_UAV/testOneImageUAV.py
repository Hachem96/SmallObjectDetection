"""Edit the settings below, then run: python testOneImageUAV.py"""
from pathlib import Path
import colorsys
import os
import shutil
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import webbrowser

import cv2
import numpy as np
from ultralytics import YOLO

from eval.eval_yolo26_visDrone import generate_crops, class_aware_nms


# ======================== EDIT THESE PARAMETERS ========================
# Relative paths below are resolved relative to this script, not your terminal.
# Any UAV image is accepted, from train or test; no GT or split files are needed.
# Class names come from the checkpoint. COCO models use their own class names.
# Set MODEL_PATH to your UAV-trained checkpoint if you have one.
IMAGE_PATH = "../uav_random_high/UAV-benchmark-M/M0701/img000901.jpg"
MODEL_PATH = "../weights/customSolutions/yolo26n-p2-s21222_640-6/weights/best_1.pt"
# Crop and YOLO input size in HEIGHT x WIDTH order.
CROP_HEIGHT = 512
CROP_WIDTH = 640
OVERLAP_PERCENT = 20.0             # 20 means 20% overlap between crops.
CONFIDENCE_THRESHOLD = 0.4         # Display only confidence strictly > this.
PREDICTION_IOU = 0.5               # YOLO NMS inside each crop.
MERGE_IOU = 0.5                    # Class-aware NMS across crops.
MAX_DETECTIONS_PER_CROP = 300
DEVICE = 0                     # None = automatic; "0" = GPU; "cpu" = CPU.
SHOW_IMAGE = True                  # Open saved image in your system image viewer.
OUTPUT_PATH = "one_image_results/uav_prediction.jpg"
# =======================================================================


def resolve_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else Path(__file__).resolve().parent / path


def class_color(class_id):
    """A stable, distinct BGR color for each semantic class."""
    red, green, blue = colorsys.hsv_to_rgb((int(class_id) * 0.61803398875) % 1, 0.85, 1)
    return int(blue * 255), int(green * 255), int(red * 255)


def predict_image(model, image):
    """Return every above-threshold detection after crop and global NMS.

    Ground-truth boxes and matching are never used to select predictions.
    """
    height, width = image.shape[:2]
    tiles = generate_crops(width, height, (CROP_HEIGHT, CROP_WIDTH), OVERLAP_PERCENT / 100.0)
    collected = []
    for index, (x1, y1, x2, y2) in enumerate(tiles, 1):
        kwargs = dict(source=image[y1:y2, x1:x2], imgsz=(CROP_HEIGHT, CROP_WIDTH), rect=False,
                      conf=CONFIDENCE_THRESHOLD, iou=PREDICTION_IOU,
                      max_det=MAX_DETECTIONS_PER_CROP, verbose=False)
        if DEVICE is not None:
            kwargs["device"] = DEVICE
        result = model.predict(**kwargs)[0]
        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy().copy()
            scores = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(np.int64)
            boxes[:, [0, 2]] += x1
            boxes[:, [1, 3]] += y1
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, width)
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, height)
            valid = (np.isfinite(boxes).all(axis=1) & np.isfinite(scores)
                     & (scores > CONFIDENCE_THRESHOLD)
                     & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1]))
            if valid.any():
                collected.append((boxes[valid], scores[valid], classes[valid]))
        print(f"Crop {index}/{len(tiles)}", flush=True)
    if not collected:
        return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=np.int64)
    boxes, scores, classes = [np.concatenate(items) for items in zip(*collected)]
    keep = class_aware_nms(boxes, scores, classes, MERGE_IOU)
    return boxes[keep], scores[keep], classes[keep]


def annotate_image(image, boxes, scores, classes, names):
    """Draw all surviving predictions, including ones without a GT match."""
    annotated = image.copy()
    height, width = annotated.shape[:2]
    for box, score, class_id in zip(boxes, scores, classes):
        if not np.isfinite(score) or score <= CONFIDENCE_THRESHOLD:
            continue
        x1, y1, x2, y2 = np.rint(box).astype(int)
        x1, x2 = np.clip([x1, x2], 0, width - 1)
        y1, y2 = np.clip([y1, y2], 0, height - 1)
        color = class_color(class_id)
        name = names[int(class_id)]
        label = f"{name} {score:.2f}"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        left = max(0, min(x1, width - text_width - 4))
        top = max(0, y1 - text_height - baseline - 6)
        cv2.rectangle(annotated, (left, top),
                      (min(width - 1, left + text_width + 4), top + text_height + baseline + 6), color, -1)
        cv2.putText(annotated, label, (left + 2, top + text_height + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return annotated


def main():
    if not 0 <= CONFIDENCE_THRESHOLD <= 1:
        raise ValueError("CONFIDENCE_THRESHOLD must be in [0, 1]")
    if not 0 <= OVERLAP_PERCENT < 100 or CROP_HEIGHT <= 0 or CROP_WIDTH <= 0:
        raise ValueError("Require positive CROP_HEIGHT/CROP_WIDTH and OVERLAP_PERCENT in [0, 100)")
    if not 0 < PREDICTION_IOU <= 1 or not 0 < MERGE_IOU <= 1:
        raise ValueError("PREDICTION_IOU and MERGE_IOU must be in (0, 1]")
    # Validate both axis strides before loading a checkpoint.
    generate_crops(CROP_WIDTH, CROP_HEIGHT, (CROP_HEIGHT, CROP_WIDTH), OVERLAP_PERCENT / 100.0)
    image_path, model_path = resolve_path(IMAGE_PATH), resolve_path(MODEL_PATH)
    if not image_path.is_file():
        raise FileNotFoundError(f"Set IMAGE_PATH to an existing image: {image_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Set MODEL_PATH to an existing checkpoint: {model_path}")
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Cannot read image: {image_path}")
    model = YOLO(str(model_path))
    print(f"Image: {image_path}\nModel: {model_path}", flush=True)
    print(f"Crop/model input H x W: {CROP_HEIGHT} x {CROP_WIDTH}", flush=True)
    print(f"Class names come from the checkpoint: {model.names}", flush=True)
    boxes, scores, classes = predict_image(model, image)
    annotated = annotate_image(image, boxes, scores, classes, model.names)
    output = resolve_path(OUTPUT_PATH)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), annotated):
        raise RuntimeError(f"Cannot save annotated image: {output}")
    print(f"All detections after NMS with confidence > {CONFIDENCE_THRESHOLD}: {len(boxes)}")
    for class_id in np.unique(classes):
        print(f"  {model.names[int(class_id)]}: {int((classes == class_id).sum())}")
    print(f"Annotated image saved to: {output}", flush=True)
    if SHOW_IMAGE:
        try:
            open_saved_image(output)
        except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
            print(f"Display unavailable: {exc}\nOpen the saved image manually: {output}")


def open_saved_image(path):
    """Open the result without initializing OpenCV's Qt backend."""
    path = path.resolve()
    if sys.platform == "win32":
        os.startfile(str(path))
    elif sys.platform.startswith("linux") and (
            os.environ.get("WSL_DISTRO_NAME") or os.environ.get("WSL_INTEROP")):
        if shutil.which("wslview"):
            subprocess.run(["wslview", str(path)], check=True)
        elif shutil.which("powershell.exe") and shutil.which("wslpath"):
            windows_path = subprocess.check_output(["wslpath", "-w", str(path)], text=True).strip()
            literal = windows_path.replace("'", "''")
            subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive",
                            "-Command", f"Start-Process -FilePath '{literal}'"], check=True)
        else:
            raise RuntimeError("No WSL-to-Windows image opener found")
    elif sys.platform == "darwin":
        subprocess.run(["open", str(path)], check=True)
    elif not webbrowser.open(path.as_uri()):
        raise RuntimeError("No default viewer/browser found")


if __name__ == "__main__":
    main()
