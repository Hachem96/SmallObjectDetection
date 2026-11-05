"""Predict and annotate one VisDrone image with standard checkpoint class labels.

Run: python eval/testOneImageVisDrone.py --image /path/image.jpg --model /path/best.pt
Editable defaults below remain available for running without CLI arguments.
"""
import argparse
from dataclasses import dataclass
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import colorsys
import os
import shutil
import subprocess
import webbrowser

import cv2
import numpy as np
from ultralytics import YOLO

from common.visdrone_data import generate_crops, class_aware_nms


# ======================== EDIT THESE PARAMETERS ========================
# Relative paths below are resolved relative to the repository root.
# Use your VisDrone-trained checkpoint to get VisDrone class names.
IMAGE_PATH = "../visDroneVideo/VisDrone2019-VID-test-dev/sequences/uav0000119_02301_v/0000100.jpg"
MODEL_PATH = "../weights/customSolutions/yolo26n-p2-s21222_512x640/weights/best.pt"
# Crop and YOLO input size in HEIGHT x WIDTH order.
CROP_HEIGHT = 512
CROP_WIDTH = 640
OVERLAP_PERCENT = 20.0             # 20 means 20% overlap between crops.
CONFIDENCE_THRESHOLD = 0.5         # Display only confidence strictly > this.
PREDICTION_IOU = 0.5               # YOLO NMS inside each crop.
MERGE_IOU = 0.5                    # Class-aware NMS across crops.
MAX_DETECTIONS_PER_CROP = 500
DEVICE = 0                     # None = automatic; "0" = GPU; "cpu" = CPU.
SHOW_IMAGE = True                  # Open saved image in your system image viewer.
OUTPUT_PATH = "one_image_results/visdrone_prediction.jpg"
# =======================================================================


@dataclass(frozen=True)
class PredictionSettings:
    height: int = CROP_HEIGHT
    width: int = CROP_WIDTH
    overlap_percent: float = OVERLAP_PERCENT
    confidence: float = CONFIDENCE_THRESHOLD
    iou: float = PREDICTION_IOU
    merge_iou: float = MERGE_IOU
    max_det: int = MAX_DETECTIONS_PER_CROP
    device: object = DEVICE

    def validate(self):
        if not np.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError('Confidence must be finite and in [0, 1]')
        if not np.isfinite(self.overlap_percent) or not 0 <= self.overlap_percent < 100:
            raise ValueError('Overlap percentage must be finite and in [0, 100)')
        if self.max_det <= 0:
            raise ValueError('Maximum detections must be positive')
        if any(not np.isfinite(v) or not 0 < v <= 1 for v in (self.iou, self.merge_iou)):
            raise ValueError('NMS IoUs must be finite and in (0, 1]')
        generate_crops(self.width, self.height, (self.height, self.width), self.overlap_percent / 100)


def resolve_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def class_color(class_id):
    """A stable, distinct BGR color for each semantic class."""
    red, green, blue = colorsys.hsv_to_rgb((int(class_id) * 0.61803398875) % 1, 0.85, 1)
    return int(blue * 255), int(green * 255), int(red * 255)


def predict_image(model, image, settings=None):
    """Return every above-threshold detection after crop and global NMS.

    Ground-truth boxes and matching are never used to select predictions.
    """
    settings = settings or PredictionSettings()
    settings.validate()
    height, width = image.shape[:2]
    tiles = generate_crops(width, height, (settings.height, settings.width), settings.overlap_percent / 100.0)
    collected = []
    for index, (x1, y1, x2, y2) in enumerate(tiles, 1):
        kwargs = dict(source=image[y1:y2, x1:x2], imgsz=(settings.height, settings.width), rect=False,
                      conf=settings.confidence, iou=settings.iou,
                      max_det=settings.max_det, verbose=False)
        if settings.device is not None:
            kwargs["device"] = settings.device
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
                     & (scores > settings.confidence)
                     & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1]))
            if valid.any():
                collected.append((boxes[valid], scores[valid], classes[valid]))
        print(f"Crop {index}/{len(tiles)}", flush=True)
    if not collected:
        return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=np.int64)
    boxes, scores, classes = [np.concatenate(items) for items in zip(*collected)]
    keep = class_aware_nms(boxes, scores, classes, settings.merge_iou)
    return boxes[keep], scores[keep], classes[keep]


def annotate_image(image, boxes, scores, classes, names, confidence=CONFIDENCE_THRESHOLD):
    """Draw all surviving predictions, including ones without a GT match."""
    annotated = image.copy()
    height, width = annotated.shape[:2]
    for box, score, class_id in zip(boxes, scores, classes):
        if not np.isfinite(score) or score <= confidence:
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', default=IMAGE_PATH)
    parser.add_argument('--model', '--checkpoint', default=MODEL_PATH)
    parser.add_argument('--output', default=OUTPUT_PATH)
    parser.add_argument('--height', type=int, default=CROP_HEIGHT)
    parser.add_argument('--width', type=int, default=CROP_WIDTH)
    parser.add_argument('--overlap-percent', type=float, default=OVERLAP_PERCENT)
    parser.add_argument('--conf', type=float, default=CONFIDENCE_THRESHOLD)
    parser.add_argument('--iou', type=float, default=PREDICTION_IOU)
    parser.add_argument('--merge-iou', type=float, default=MERGE_IOU)
    parser.add_argument('--max-det', type=int, default=MAX_DETECTIONS_PER_CROP)
    parser.add_argument('--device', default=DEVICE)
    parser.add_argument('--no-show', action='store_true', default=not SHOW_IMAGE)
    args = parser.parse_args()
    settings = PredictionSettings(args.height, args.width, args.overlap_percent, args.conf,
                                  args.iou, args.merge_iou, args.max_det, args.device)
    try:
        settings.validate()
    except ValueError as error:
        parser.error(str(error))
    image_path, model_path = resolve_path(args.image), resolve_path(args.model)
    if not image_path.is_file():
        raise FileNotFoundError(f"Set IMAGE_PATH to an existing image: {image_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Set MODEL_PATH to an existing checkpoint: {model_path}")
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Cannot read image: {image_path}")
    model = YOLO(str(model_path))
    print(f"Image: {image_path}\nModel: {model_path}", flush=True)
    print(f"Crop/model input H x W: {settings.height} x {settings.width}", flush=True)
    print(f"Class names come from the checkpoint: {model.names}", flush=True)
    boxes, scores, classes = predict_image(model, image, settings)
    annotated = annotate_image(image, boxes, scores, classes, model.names, settings.confidence)
    output = resolve_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), annotated):
        raise RuntimeError(f"Cannot save annotated image: {output}")
    print(f"All detections after NMS with confidence > {settings.confidence}: {len(boxes)}")
    for class_id in np.unique(classes):
        print(f"  {model.names[int(class_id)]}: {int((classes == class_id).sum())}")
    print(f"Annotated image saved to: {output}", flush=True)
    if not args.no_show:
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
