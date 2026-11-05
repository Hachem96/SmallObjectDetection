"""Legacy top-label inference helpers used by image diagnostics."""
import numpy as np
from common.visdrone_data import *
from common.visdrone_definitions import NUM_CLASSES

def predict_standard(model,image, imgsz=640,conf=0.001, iou=0.7,device=None):
    """
    Standard full-image YOLO inference.

    Returns:
        boxes, scores, classes
    """

    kwargs = {
        "source": image,
        "imgsz": imgsz,
        "conf": conf,
        "iou": iou,
        "verbose": False,
        "max_det": 300,
    }

    if isinstance(imgsz, (tuple, list)):
        kwargs["rect"] = False
    if device is not None:
        kwargs["device"] = device

    results = model.predict(**kwargs)

    result = results[0]

    if result.boxes is None:
        return (
            np.empty((0, 4)),
            np.empty((0,)),
            np.empty((0,), dtype=np.int64),
        )

    boxes = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    classes = (result.boxes.cls.cpu().numpy().astype(np.int64))

    valid = (
        np.isfinite(boxes).all(axis=1)
        & np.isfinite(scores)
        & (boxes[:, 2] > boxes[:, 0])
        & (boxes[:, 3] > boxes[:, 1])
        & (classes >= 0)
        & (classes < NUM_CLASSES)
    )
    return boxes[valid], scores[valid], classes[valid]


# ============================================================
# SAHI-style tiled inference
# ============================================================

def predict_tiled(model, image, crop_size=640, overlap=0.2,conf=0.001, iou=0.7,
                  merge_iou=0.5,device=None, *, crop_height=None, crop_width=None):
    """
    SAHI-style inference.

    Steps:

    1. Crop image into square or rectangular tiles.
    2. Run YOLO on every tile.
    3. Translate tile coordinates back to original image.
    4. Merge detections using class-aware NMS.
    5. Keep the highest-confidence box among overlapping boxes.
    """

    crop_size = crop_dimensions(crop_size, crop_height, crop_width)
    image_height, image_width = image.shape[:2]

    crops = generate_crops(image_width=image_width, image_height=image_height,
                           crop_size=crop_size,overlap=overlap,)

    all_boxes = []
    all_scores = []
    all_classes = []

    for x1, y1, x2, y2 in crops:

        crop = image[y1:y2,x1:x2]

        kwargs = {
            "source": crop,
            "imgsz": crop_size,
            "rect": False,
            "conf": conf,
            "iou": iou,
            "verbose": False,
            "max_det": 300,
        }

        if device is not None:
            kwargs["device"] = device

        results = model.predict(**kwargs)

        result = results[0]

        if result.boxes is None:
            continue

        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        classes = (result.boxes.cls.cpu().numpy().astype(np.int64))
        # ----------------------------------------------------
        # Convert crop coordinates -> original image coords
        # ----------------------------------------------------

        boxes[:, [0, 2]] += x1
        boxes[:, [1, 3]] += y1

        # Clip to original image
        boxes[:, 0] = np.clip(boxes[:, 0],0,image_width)

        boxes[:, 2] = np.clip(boxes[:, 2],0, image_width)

        boxes[:, 1] = np.clip(boxes[:, 1],0,image_height)
        boxes[:, 3] = np.clip(boxes[:, 3],0,image_height)

        # Drop non-finite or degenerate predictions before merging.
        valid = (
            np.isfinite(boxes).all(axis=1)
            & np.isfinite(scores)
            & (boxes[:, 2] > boxes[:, 0])
            & (boxes[:, 3] > boxes[:, 1])
            & (classes >= 0)
            & (classes < NUM_CLASSES)
        )
        boxes = boxes[valid]
        scores = scores[valid]
        classes = classes[valid]

        if len(boxes) == 0:
            continue

        all_boxes.append(boxes)
        all_scores.append(scores)
        all_classes.append(classes)

    if not all_boxes:

        return (np.empty((0, 4)), np.empty((0,)),np.empty((0,), dtype=np.int64))

    all_boxes = np.concatenate(all_boxes,axis=0)

    all_scores = np.concatenate(all_scores,axis=0)

    all_classes = np.concatenate(all_classes,axis=0)

    # --------------------------------------------------------
    # Merge overlapping boxes
    # --------------------------------------------------------

    keep = class_aware_nms(
        boxes=all_boxes,
        scores=all_scores,
        classes=all_classes,
        iou_threshold=merge_iou,
    )

    return (all_boxes[keep], all_scores[keep], all_classes[keep],)

# ============================================================
# Average Precision
# ============================================================

def compute_ap(recall, precision):
    """
    Compute AP using the standard interpolated PR curve.
    """

    mrec = np.concatenate(([0.0], recall, [1.0]))

    mpre = np.concatenate(([0.0], precision, [0.0]))

    # Precision envelope
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    indices = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[indices + 1] - mrec[indices])* mpre[indices + 1])
    return float(ap)


# ============================================================
# Evaluate at one IoU threshold
# ============================================================

