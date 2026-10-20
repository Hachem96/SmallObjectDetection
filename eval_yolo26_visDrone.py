import argparse
import json
from evaluation_dimensions import (
    add_inference_dimension_arguments, crop_dimensions, resolve_inference_dimensions,
)
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ultralytics import YOLO
from detection_metrics import evaluate_group_multi_iou as _evaluate_group_multi_iou
from visdrone_definitions import (
    CLASS_NAMES, NUM_CLASSES, SIZE_RANGES, MERGED_CLASS_NAMES, ORIGINAL_TO_MERGED,
)
from visdrone_attribute_metrics import attribute_rows, ATTRIBUTE_RULE
from visdrone_threshold_metrics import (
    METRIC_IOU, METRIC_CONFIDENCE, fixed_threshold_metrics, detection_curves, save_curve_plots,
)


# ============================================================
# VisDrone classes
# ============================================================

# ============================================================
# IoU
# ============================================================

def box_iou(box1, box2):
    """
    box = [x1, y1, x2, y2]
    """

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection_width = max(0.0, x2 - x1)
    intersection_height = max(0.0, y2 - y1)

    intersection = (intersection_width *intersection_height)

    area1 = max(0.0, box1[2] - box1[0]) * \
            max(0.0, box1[3] - box1[1])

    area2 = max(0.0, box2[2] - box2[0]) * \
            max(0.0, box2[3] - box2[1])

    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


# ============================================================
# NMS
# ============================================================

def class_aware_nms(boxes,scores,classes,iou_threshold=0.5):
    """
    Class-aware NMS.
    boxes: Nx4
    scores: N
    classes: N
    Returns indices to keep.
    Highest-confidence box is retained when boxes overlap.
    """

    boxes = np.asarray(boxes)
    scores = np.asarray(scores)
    classes = np.asarray(classes)

    keep = []

    for cls in np.unique(classes):

        cls_indices = np.where(classes == cls)[0]

        # Highest confidence first
        cls_indices = cls_indices[np.argsort(scores[cls_indices])[::-1]]

        while len(cls_indices) > 0:

            current = cls_indices[0]
            keep.append(current)
            if len(cls_indices) == 1:
                break
            remaining = cls_indices[1:]
            remaining_keep = []

            for idx in remaining:

                iou = box_iou(boxes[current], boxes[idx])

                if iou < iou_threshold:
                    remaining_keep.append(idx)

            cls_indices = np.asarray(remaining_keep,dtype=np.int64,)

    return np.asarray(keep, dtype=np.int64)


# ============================================================
# Load VisDrone ground truth
# ============================================================

def load_visdrone_ground_truth(annotation_dir,image_dir):
    """
    Load original VisDrone annotations.

    Important:
    We use the ORIGINAL annotations rather than the converted
    YOLO labels because the original annotations allow us to
    preserve the VisDrone ignored-region information.

    Returns:
        {
            image_name:
            {
                "width": int,
                "height": int,
                "boxes": Nx4,
                "classes": N,
                "ignored_boxes": Nx4
            }
        }
    """

    annotation_dir = Path(annotation_dir)
    image_dir = Path(image_dir)

    dataset = {}

    for ann_file in sorted(annotation_dir.glob("*.txt")):

        image_file = image_dir / f"{ann_file.stem}.jpg"
        if not image_file.exists():
            candidates = list(image_dir.glob(f"{ann_file.stem}.*"))

            if not candidates:
                continue
            image_file = candidates[0]
        image = cv2.imread(str(image_file))
        if image is None:
            continue
        height, width = image.shape[:2]

        boxes = []
        classes = []
        ignored_boxes = []
        occlusion = []
        truncation = []

        with open(ann_file, "r") as f:
            lines = f.readlines()

        for line in lines:
            line = line.strip()
            if not line:
                continue
            values = line.split(",")
            if len(values) < 8:
                continue

            x, y, w, h = map(int,values[:4],)
            category = int(values[5])

            box = [float(x), float(y), float(x + w), float(y + h),]
            
            # Ignored region
            if category == 0:
                ignored_boxes.append(box)

            # Valid VisDrone classes
            elif 1 <= category <= 10:
                boxes.append(box)
                truncation.append(int(values[6]))
                occlusion.append(int(values[7]))
                # 1..10 -> 0..9
                classes.append(category - 1)

            # category 11 = others
            # not evaluated
            elif category == 11:
                pass

        dataset[ann_file.stem] = {
            "width": width,
            "height": height,
            "boxes": np.asarray(boxes, dtype=np.float32),
            "classes": np.asarray(classes,dtype=np.int64),
            "occlusion": np.asarray(occlusion, dtype=np.int64),
            "truncation": np.asarray(truncation, dtype=np.int64),
            "ignored_boxes": np.asarray(ignored_boxes,dtype=np.float32),
        }

    return dataset


# ============================================================
# Crop generation
# ============================================================

def generate_crops(image_width, image_height, crop_size=640, overlap=0.2, *,
                   crop_height=None, crop_width=None):
    """
    Generate square or rectangular crops (crop_size is an integer or H,W pair).
    overlap=0.2 means: stride = 640 * (1 - 0.2) = 512 pixels
    The last crop in each direction is forced to touch
    the image boundary so that the entire image is covered.
    
    Returns:[(x1, y1, x2, y2), ...]
    """

    if not 0.0 <= overlap < 1.0:
        raise ValueError("overlap must be in [0, 1)")

    crop_height, crop_width = crop_dimensions(crop_size, crop_height, crop_width)
    if min(crop_height, crop_width) <= 0:
        raise ValueError("Crop dimensions must be positive")
    stride_x = int(round(crop_width * (1.0 - overlap)))
    stride_y = int(round(crop_height * (1.0 - overlap)))

    if min(stride_x, stride_y) <= 0:
        raise ValueError("Invalid overlap; stride must be > 0")

    # Image smaller than crop
    if image_width <= crop_width:
        x_starts = [0]
    else:
        x_starts = list( range(0, image_width - crop_width + 1, stride_x,))

        last_x = image_width - crop_width

        if x_starts[-1] != last_x:
            x_starts.append(last_x)

    if image_height <= crop_height:
        y_starts = [0]
    else:
        y_starts = list(range(0,image_height - crop_height + 1,stride_y))
        last_y = image_height - crop_height

        if y_starts[-1] != last_y:
            y_starts.append(last_y)
    crops = []

    for y1 in y_starts:
        for x1 in x_starts:

            x2 = min(x1 + crop_width, image_width)

            y2 = min(y1 + crop_height,image_height)

            crops.append((x1,y1,x2,y2))

    return crops


def crop_ground_truth(gt, crop, min_visible_fraction=0.5):
    """Retain GT meeting the configured visible fraction of original pixel area.

    Return crop-local clipped boxes and original indices. Positive fragments
    below the threshold are ignored rather than counted in this crop.
    Equality is retained; zero-area intersections are always excluded.
    """
    boxes = np.asarray(gt["boxes"]).reshape(-1, 4)
    x1, y1, x2, y2 = crop
    clipped = boxes.copy()
    clipped[:, [0, 2]] = np.clip(clipped[:, [0, 2]], x1, x2)
    clipped[:, [1, 3]] = np.clip(clipped[:, [1, 3]], y1, y2)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    visible = (clipped[:, 2] - clipped[:, 0]) * (clipped[:, 3] - clipped[:, 1])
    fraction = visible / np.maximum(area, 1e-12)
    if not 0.0 <= min_visible_fraction <= 1.0:
        raise ValueError("min_visible_fraction must be in [0, 1]")
    retained = (visible > 0) & (fraction >= min_visible_fraction)
    ignored = (visible > 0) & ~retained
    clipped[:, [0, 2]] -= x1
    clipped[:, [1, 3]] -= y1
    return dict(boxes=clipped[retained], classes=gt["classes"][retained],
                original_indices=np.flatnonzero(retained),
                ignored_boxes=clipped[ignored], ignored_classes=gt["classes"][ignored],
                visible_fraction=fraction)


def prepare_tiled_ground_truth(gt, image_width, image_height, crop_size, overlap,
                               min_visible_fraction=0.5):
    """Union crop eligibility; keep original boxes/sizes for merged evaluation."""
    maximum = np.zeros(len(gt["boxes"]), dtype=np.float64)
    crop_counts = []
    for crop in generate_crops(image_width, image_height, crop_size, overlap):
        local = crop_ground_truth(gt, crop, min_visible_fraction)
        maximum = np.maximum(maximum, local["visible_fraction"])
        crop_counts.append(dict(x1=crop[0], y1=crop[1], x2=crop[2], y2=crop[3],
                                retained_gt=len(local["boxes"]),
                                ignored_fragments=len(local["ignored_boxes"])))
    return dict(gt, crop_eligible=(maximum > 0) & (maximum >= min_visible_fraction),
                max_crop_visible_fraction=maximum), crop_counts


# ============================================================
# Standard inference
# ============================================================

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

def _box_area(box):
    return max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))


def evaluate_group_at_iou(predictions, ground_truth, iou_threshold,
                          size_range=(0.0, float("inf")), class_id=None):
    """AP for one evaluation group.

    class_id=None pools all 10 semantic classes into one group (e.g. SMALL),
    while still requiring semantic-class agreement for a true positive.
    class_id=N evaluates only that VisDrone semantic class.

    GT outside size_range is ignored for size-specific evaluation. VisDrone
    category-0 regions are also ignored. Predictions are not assigned a size
    from their predicted box; size membership is defined by the matched GT.
    """
    min_area, max_area = size_range
    gt_by_image = {}
    ignored_by_image = {}
    crop_ignored_by_image = {}
    total_gt = 0

    for image_id, gt in ground_truth.items():
        selected = []          # (box, semantic_class)
        ignored = [(np.asarray(b, dtype=np.float32), None)
                   for b in gt.get("ignored_boxes", [])]
        crop_ignored = []
        eligible = gt.get("crop_eligible", np.ones(len(gt["boxes"]), dtype=bool))

        for index, (box, cls) in enumerate(zip(gt["boxes"], gt["classes"])):
            cls = int(cls)
            if class_id is not None and cls != class_id:
                continue
            area = _box_area(box)
            item = (np.asarray(box, dtype=np.float32), cls)
            if not eligible[index]:
                crop_ignored.append(item)
                continue
            if min_area <= area < max_area:
                selected.append(item)
            else:
                ignored.append(item)

        gt_by_image[image_id] = selected
        ignored_by_image[image_id] = ignored
        crop_ignored_by_image[image_id] = crop_ignored
        total_gt += len(selected)

    if total_gt == 0:
        return np.nan

    detections = []
    for image_id, pred in predictions.items():
        if image_id not in gt_by_image:
            continue
        for box, score, cls in zip(pred["boxes"], pred["scores"], pred["classes"]):
            cls = int(cls)
            if class_id is not None and cls != class_id:
                continue
            detections.append((float(score), image_id,
                               np.asarray(box, dtype=np.float32), cls))
    detections.sort(key=lambda x: x[0], reverse=True)

    matched = {image_id: np.zeros(len(items), dtype=bool)
               for image_id, items in gt_by_image.items()}
    tp_values, fp_values = [], []

    for score, image_id, pred_box, pred_cls in detections:
        best_iou, best_gt = 0.0, -1
        for gt_index, (gt_box, gt_cls) in enumerate(gt_by_image[image_id]):
            if matched[image_id][gt_index] or pred_cls != gt_cls:
                continue
            current_iou = box_iou(pred_box, gt_box)
            if current_iou > best_iou:
                best_iou, best_gt = current_iou, gt_index

        if best_gt >= 0 and best_iou >= iou_threshold:
            matched[image_id][best_gt] = True
            tp_values.append(1.0); fp_values.append(0.0)
            continue

        # Ignore category-0 regions and same-semantic-class GT outside this size bin.
        ignore_detection = False
        for ignore_box, ignore_cls in ignored_by_image[image_id]:
            if ignore_cls is not None and pred_cls != ignore_cls:
                continue
            if box_iou(pred_box, ignore_box) >= iou_threshold:
                ignore_detection = True
                break
        if ignore_detection:
            continue

        # A GT excluded from all crops must not turn its partial detection
        # into a false positive. Match class and intersection/detection area.
        pred_area = _box_area(pred_box)
        if any(pred_cls == cls and
               max(0.0, min(pred_box[2], b[2]) - max(pred_box[0], b[0])) *
               max(0.0, min(pred_box[3], b[3]) - max(pred_box[1], b[1])) /
               max(pred_area, 1e-12) >= 0.5
               for b, cls in crop_ignored_by_image[image_id]):
            continue

        tp_values.append(0.0); fp_values.append(1.0)

    if not tp_values:
        return 0.0

    tp = np.asarray(tp_values, dtype=np.float32)
    fp = np.asarray(fp_values, dtype=np.float32)
    cumulative_tp = np.cumsum(tp)
    cumulative_fp = np.cumsum(fp)
    recall = cumulative_tp / float(total_gt)
    precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1e-12)
    return compute_ap(recall, precision)


def _ap50_and_map(predictions, ground_truth, size_range, class_id=None, *, return_matches=False):
    thresholds = np.arange(0.50, 0.91, 0.05)
    values = _evaluate_group_multi_iou(
        predictions, ground_truth, size_range, class_id,
        region_overlap="iou", thresholds=thresholds, ap_function=compute_ap,
        legacy_float32=True, return_matches=return_matches)
    if return_matches:
        values, matches = values
    aps = np.asarray([np.nan if value is None else value for value in values], dtype=np.float32)
    ap50 = aps[0]
    mean_ap = np.nan if np.isnan(aps).all() else float(np.nanmean(aps))
    values = (None if np.isnan(ap50) else float(ap50),
              None if np.isnan(mean_ap) else float(mean_ap))
    return (*values, matches) if return_matches else values


def _evaluate_taxonomy(predictions, ground_truth, class_names, taxonomy):
    """Return four complementary views of detector performance.

    size_pooled: each SIZE_RANGES entry is treated as one pooled evaluation
                 group containing objects from all 10 semantic classes.
    class_by_size: AP for each semantic class inside each size category.
    overall: one pooled AP over every GT object while preserving class identity.
    per_class_overall: AP for each semantic class across all object sizes.

    Every group also includes precision, recall, detection accuracy and TP/FP/FN
    at IoU >= 0.5 and confidence >= 0.5. Overall ROC/FROC sweep confidence.
    """
    results = {
        "size_pooled": {},
        "class_by_size": {},
        "overall": {},
        "per_class_overall": {},
        "metric_definitions": {
            "iou_threshold": METRIC_IOU, "confidence_threshold": METRIC_CONFIDENCE,
            "precision": "TP/(TP+FP)", "recall": "TP/(TP+FN)",
            "accuracy": "Detection accuracy: TP/(TP+FP+FN); no true-negative count",
            "undefined_values": "null when a denominator is zero",
            "size_rule": "GT area determines size; same-class GT outside group is ignored; unmatched predictions remain FP",
        },
    }
    completed = 0
    total_metrics = (len(SIZE_RANGES) + 1) * (len(class_names) + 1)
    def measure(label, size_range, class_id=None):
        nonlocal completed
        ap50, map5090, matches = _ap50_and_map(
            predictions, ground_truth, size_range, class_id, return_matches=True)
        values = {"AP50": ap50, "mAP50_90": map5090, **fixed_threshold_metrics(matches)}
        if label == "overall":
            results["overall_curves_iou50"] = detection_curves(matches)
        completed += 1
        print(f"[{taxonomy} metrics {completed}/{total_metrics}] {label}", flush=True)
        return values

    # 1) Primary size metrics: all semantic classes pooled into each size group.
    for size_name, size_range in SIZE_RANGES.items():
        results["size_pooled"][size_name] = measure(f"size/{size_name}", size_range)

    # 2) Semantic class x size breakdown.
    for size_name, size_range in SIZE_RANGES.items():
        results["class_by_size"][size_name] = {}
        for class_id, class_name in enumerate(class_names):
            results["class_by_size"][size_name][class_name] = measure(
                f"class/{class_name}/{size_name}", size_range, class_id)

    # 3) Overall pooled metric over all objects/classes/sizes.
    all_sizes = (0.0, float("inf"))
    results["overall"] = measure("overall", all_sizes)

    # 4) Overall metric for each semantic class, independent of size.
    for class_id, class_name in enumerate(class_names):
        results["per_class_overall"][class_name] = measure(f"class/{class_name}/all", all_sizes, class_id)

    results["attribute_metrics"] = attribute_rows(
        predictions, ground_truth, dict(enumerate(class_names)), SIZE_RANGES,
        compute_ap, taxonomy=taxonomy)
    results["metric_definitions"]["attribute_rule"] = ATTRIBUTE_RULE

    return results


def evaluate_predictions(predictions, ground_truth):
    """Evaluate original ten-class outputs and their three-class remapping.

    Reuse boxes, scores, ignore regions and crop eligibility for both views.
    No second inference or additional NMS is performed; merged duplicates are
    scored by the normal one-to-one matching rules.
    """
    results = _evaluate_taxonomy(predictions, ground_truth, CLASS_NAMES, "original")
    mapping = np.asarray(ORIGINAL_TO_MERGED, dtype=np.int64)
    merged_predictions = {
        image_id: dict(pred, classes=mapping[np.asarray(pred["classes"], dtype=np.int64)])
        for image_id, pred in predictions.items()
    }
    merged_gt = {
        image_id: dict(gt, original_classes=np.asarray(gt["classes"]).copy(),
                       classes=mapping[np.asarray(gt["classes"], dtype=np.int64)])
        for image_id, gt in ground_truth.items()
    }
    results["merged_classes"] = _evaluate_taxonomy(
        merged_predictions, merged_gt, MERGED_CLASS_NAMES, "merged")
    results["merged_classes"]["class_mapping"] = {
        name: MERGED_CLASS_NAMES[ORIGINAL_TO_MERGED[i]]
        for i, name in enumerate(CLASS_NAMES)
    }
    results["merged_classes"]["prediction_rule"] = (
        "Remap original post-NMS class IDs; keep all saved boxes and scores; "
        "no additional inference or NMS. Duplicate merged detections count as FP.")
    return results


# ============================================================
# Run one model
# ============================================================

def run_model(model_path, image_dir, annotation_dir, output_dir, configuration,
              overlap=0.2, crop_size=640, prediction_conf=0.001, prediction_iou=0.7, 
              merge_iou=0.5, device=None, min_visible_fraction=0.5,
              reuse_predictions=False, crop_height=None, crop_width=None, imgsz=None):
    """
    Run one YOLO26 checkpoint under one configuration.
    """

    crop_height, crop_width = crop_dimensions(crop_size, crop_height, crop_width)
    crop_size = (crop_height, crop_width)
    imgsz = crop_size if imgsz is None else imgsz
    # Reject invalid axis strides before loading data or a checkpoint.
    generate_crops(crop_width, crop_height, crop_size, overlap)
    if not 0 <= prediction_conf <= METRIC_CONFIDENCE:
        raise ValueError("prediction_conf must be in [0, 0.5] to measure metrics at confidence 0.5")
    model_name = Path(model_path).stem
    if not 0.0 <= min_visible_fraction <= 1.0:
        raise ValueError("min_visible_fraction must be in [0, 1]")

    print("\n" + "=" * 80)
    print(f"MODEL: {model_name}")
    print(f"CONFIGURATION: {configuration}")
    print("=" * 80)

    ground_truth = load_visdrone_ground_truth(annotation_dir=annotation_dir, image_dir=image_dir,)
    result_dir = Path(output_dir) / model_name / configuration
    inference_confidence_floor = prediction_conf
    if configuration not in ("standard", "sahi"):
        raise ValueError(f"Unknown configuration: {configuration}")
    if reuse_predictions:
        config_path = result_dir / "configuration.json"
        cached_config = json.loads(config_path.read_text()) if config_path.is_file() else {}
        inference_confidence_floor = cached_config.get("prediction_conf")
        if inference_confidence_floor is not None and not 0 <= inference_confidence_floor <= METRIC_CONFIDENCE:
            raise ValueError("Cached predictions used a confidence floor above 0.5; rerun inference with --conf <= 0.5")
        cache_path = result_dir / "predictions.npy"
        predictions = np.load(cache_path, allow_pickle=True).item()
        missing = set(ground_truth) - set(predictions)
        if missing:
            raise ValueError(f"Cached predictions missing {len(missing)} annotated images")
        for image_id, pred in predictions.items():
            n = len(pred["scores"])
            if (pred["boxes"].shape != (n, 4) or pred["classes"].shape != (n,)
                    or not np.isfinite(pred["boxes"]).all() or not np.isfinite(pred["scores"]).all()
                    or not np.isin(pred["classes"], np.arange(NUM_CLASSES)).all()):
                raise ValueError(f"Invalid cached predictions: {image_id}")
        print(f"Reusing saved predictions: {cache_path}", flush=True)
    else:
        model = YOLO(model_path)
        predictions = {}
    evaluation_gt = dict(ground_truth)

    image_dir = Path(image_dir)

    image_files = sorted(
        list(image_dir.glob("*.jpg"))
        + list(image_dir.glob("*.jpeg"))
        + list(image_dir.glob("*.png"))
    )

    print(f"Images: {len(image_files)}")
    print(f"Ground-truth annotation sets: {len(ground_truth)}")
    if len(ground_truth) == 0:
        raise RuntimeError("No VisDrone ground-truth annotations were loaded.")

    missing_gt = [p.stem for p in image_files if p.stem not in ground_truth]
    if missing_gt:
        print(f"WARNING: {len(missing_gt)} images have no loaded ground truth.")

    for index, image_file in enumerate(image_files, start=1):

        image_id = image_file.stem

        if reuse_predictions:
            if configuration == "sahi" and image_id in ground_truth:
                gt = ground_truth[image_id]
                evaluation_gt[image_id], _ = prepare_tiled_ground_truth(
                    gt, gt["width"], gt["height"], crop_size, overlap,
                    min_visible_fraction)
            continue

        image = cv2.imread(str(image_file))

        if image is None:
            print(f"WARNING: unable to read "f"{image_file}")
            continue

        if configuration == "standard":

            boxes, scores, classes = predict_standard(model=model, image=str(image_file), imgsz=imgsz,
                                                      conf=prediction_conf, iou=prediction_iou,
                                                      device=device)

        elif configuration == "sahi":

            if image_id in ground_truth:
                evaluation_gt[image_id], _ = prepare_tiled_ground_truth(
                    ground_truth[image_id], image.shape[1], image.shape[0],
                    crop_size, overlap, min_visible_fraction)

            boxes, scores, classes = predict_tiled(model=model, image=image, crop_size=crop_size,
                                                   overlap=overlap, conf=prediction_conf,
                                                   iou=prediction_iou, merge_iou=merge_iou,
                                                   device=device)

        else:
            raise ValueError(f"Unknown configuration: "f"{configuration}")

        predictions[image_id] = {
            "boxes": boxes,
            "scores": scores,
            "classes": classes,
        }

        if index % 25 == 0:
            print(f"[{index}/{len(image_files)}]")

    total_predictions = sum(len(p["boxes"]) for p in predictions.values())
    images_with_predictions = sum(len(p["boxes"]) > 0 for p in predictions.values())
    class_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for pred in predictions.values():
        for cls in pred["classes"]:
            if 0 <= int(cls) < NUM_CLASSES:
                class_counts[int(cls)] += 1

    print(f"Predictions: {total_predictions} across {images_with_predictions}/{len(predictions)} images")
    print("Predictions per class:")
    for class_id, class_name in enumerate(CLASS_NAMES):
        print(f"  {class_id}: {class_name:<18} {class_counts[class_id]}")

    if total_predictions == 0:
        print("WARNING: the checkpoint produced zero valid predictions at the selected confidence threshold.")

    print("\nEvaluating...")

    result_dir.mkdir(parents=True, exist_ok=True)
    if not reuse_predictions:
        np.save(result_dir / "predictions.npy", predictions, allow_pickle=True)
    with open(result_dir / "configuration.json", "w") as f:
        json.dump({"configuration": configuration, "crop_size": crop_size,
                   "crop_height": crop_height, "crop_width": crop_width, "imgsz": imgsz,
                   "overlap": overlap, "min_visible_fraction": min_visible_fraction,
                   "reuse_predictions": reuse_predictions,
                   "prediction_conf": inference_confidence_floor, "prediction_iou": prediction_iou,
                   "merge_iou": merge_iou}, f, indent=4)

    metrics = evaluate_predictions(predictions=predictions, ground_truth=evaluation_gt)
    metrics["overall_curves_iou50"]["inference_confidence_floor"] = inference_confidence_floor
    metrics["overall_curves_iou50"]["coverage_note"] = (
        "Curves cover only saved post-NMS detections; lowering a threshold cannot recover discarded boxes. "
        "For reused caches, use the original prediction_conf; cache completeness cannot be inferred from boxes.")
    merged_metrics = metrics["merged_classes"]
    merged_metrics["overall_curves_iou50"]["inference_confidence_floor"] = inference_confidence_floor
    merged_metrics["overall_curves_iou50"]["coverage_note"] = metrics["overall_curves_iou50"]["coverage_note"]

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    def metric_columns(values):
        return {"AP@0.50": values["AP50"], "mAP@0.50:0.90": values["mAP50_90"],
                "Precision@IoU0.50/conf0.50": values["precision"],
                "Recall@IoU0.50/conf0.50": values["recall"],
                "Detection_accuracy@IoU0.50/conf0.50": values["accuracy"],
                "TP": values["TP"], "FP": values["FP"], "FN": values["FN"], "GT": values["GT"]}

    rows = []
    for size_name in SIZE_RANGES:
        rows.append({
            "group": size_name,
            **metric_columns(metrics["size_pooled"][size_name]),
        })
    rows.append({
        "group": "overall",
        **metric_columns(metrics["overall"]),
    })
    df = pd.DataFrame(rows)

    print("\n")
    print(df.to_string(index=False))
    merged_rows = [dict(group=size, **metric_columns(values))
                   for size, values in merged_metrics["size_pooled"].items()]
    merged_rows.append(dict(group="overall", **metric_columns(merged_metrics["overall"])))
    merged_df = pd.DataFrame(merged_rows)
    print("\nMerged classes: Person, Twowheeler, vehicle")
    print(merged_df.to_string(index=False))
    merged_class_rows = []
    for size in ("all", *SIZE_RANGES):
        for name in MERGED_CLASS_NAMES:
            values = (merged_metrics["per_class_overall"][name] if size == "all"
                      else merged_metrics["class_by_size"][size][name])
            merged_class_rows.append(dict(size=size, **{"class": name}, **metric_columns(values)))
    print(pd.DataFrame(merged_class_rows).to_string(index=False))

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    output_dir = Path(output_dir)

    result_dir = (output_dir / model_name / configuration)

    result_dir.mkdir(parents=True, exist_ok=True)
    with open(result_dir / "configuration.json", "w") as f:
        json.dump({"configuration": configuration, "crop_size": crop_size,
                   "crop_height": crop_height, "crop_width": crop_width, "imgsz": imgsz,
                   "overlap": overlap,
                   "min_visible_fraction": min_visible_fraction,
                   "reuse_predictions": reuse_predictions,
                   "prediction_conf": inference_confidence_floor, "prediction_iou": prediction_iou,
                   "merge_iou": merge_iou,
                   "metric_iou": METRIC_IOU, "metric_confidence": METRIC_CONFIDENCE,
                   "accuracy_definition": "TP/(TP+FP+FN)",
                   "crop_gt_rule": "GT must have positive visible area and visible/original area >= min_visible_fraction in at least one crop; count once after merging"},
                  f, indent=4)
    if configuration == "sahi":
        np.save(result_dir / "crop_gt_eligibility.npy",
                {key: {"eligible": gt["crop_eligible"],
                       "max_visible_fraction": gt["max_crop_visible_fraction"]}
                 for key, gt in evaluation_gt.items() if "crop_eligible" in gt},
                allow_pickle=True)

    with open(result_dir / "metrics.json", "w") as f:

        json.dump(metrics, f, indent=4)

    df.to_csv(result_dir / "metrics.csv", index=False)
    pd.DataFrame(metrics["attribute_metrics"] + merged_metrics["attribute_metrics"]).to_csv(
        result_dir / "metrics_class_size_occlusion_truncation.csv", index=False)
    merged_df.to_csv(result_dir / "metrics_merged.csv", index=False)
    pd.DataFrame(merged_class_rows).to_csv(result_dir / "metrics_merged_classes.csv", index=False)
    pd.DataFrame(merged_metrics["attribute_metrics"]).to_csv(
        result_dir / "metrics_merged_class_size_occlusion_truncation.csv", index=False)
    merged_curve_dir = result_dir / "merged_classes"
    merged_curve_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(merged_metrics["overall_curves_iou50"]["points"]).to_csv(
        merged_curve_dir / "overall_roc_froc_iou50.csv", index=False)
    save_curve_plots(merged_metrics["overall_curves_iou50"], merged_curve_dir)
    curves = metrics["overall_curves_iou50"]
    pd.DataFrame(curves["points"]).to_csv(result_dir / "overall_roc_froc_iou50.csv", index=False)

    class_size_rows = []
    for size_name in SIZE_RANGES:
        for class_name in CLASS_NAMES:
            values = metrics["class_by_size"][size_name][class_name]
            class_size_rows.append({
                "size": size_name, "class": class_name,
                **metric_columns(values),
            })
    pd.DataFrame(class_size_rows).to_csv(
        result_dir / "metrics_class_by_size.csv", index=False)

    class_rows = []
    for class_name in CLASS_NAMES:
        values = metrics["per_class_overall"][class_name]
        class_rows.append({
            "class": class_name,
            **metric_columns(values),
        })
    pd.DataFrame(class_rows).to_csv(
        result_dir / "metrics_per_class_overall.csv", index=False)
    save_curve_plots(curves, result_dir)

    # Save predictions
    # Predictions were saved before evaluation, and reuse never overwrites them.

    #print(f"\nResults saved to: "f"{result_dir}")

    return metrics


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reuse-predictions", action="store_true",
        help="Skip inference and evaluate existing trusted output/model/configuration/predictions.npy",
    )

    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help=(
            "YOLO26 checkpoint paths. "
            "Example: yolo26n.pt yolo26s.pt"
        ),
    )

    parser.add_argument(
        "--images",
        required=True,
        help="VisDrone images directory",
    )

    parser.add_argument(
        "--annotations",
        required=True,
        help="Original VisDrone annotations directory",
    )

    parser.add_argument(
        "--output",
        default="./evaluation_results",
    )

    parser.add_argument(
        "--configuration",
        nargs="+",
        default=["standard", "sahi"],
        choices=["standard", "sahi"],
    )

    add_inference_dimension_arguments(parser)
    parser.add_argument(
        "--min-visible-fraction", type=float, default=0.5,
        help="Minimum fraction of original GT pixel area visible in a crop, in [0, 1]. Default=0.5",
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.001,
        help=(
            "Inference confidence threshold. "
            "Use a low value for AP evaluation."
        ),
    )

    parser.add_argument(
        "--iou",
        type=float,
        default=0.5,
        help="YOLO NMS IoU threshold",
    )

    parser.add_argument(
        "--merge-iou",
        type=float,
        default=0.5,
        help="IoU used to merge overlapping SAHI detections",
    )

    parser.add_argument(
        "--device",
        default=None,
        help="CUDA device, e.g. 0 or cuda:0",
    )

    args = parser.parse_args()
    try:
        resolve_inference_dimensions(args)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))

    if not 0.0 <= args.min_visible_fraction <= 1.0:
        parser.error("--min-visible-fraction must be in [0, 1]")

    for model_path in args.models:

        for configuration in args.configuration:

            run_model(
                model_path=model_path,
                image_dir=args.images,
                annotation_dir=args.annotations,
                output_dir=args.output,
                configuration=configuration,
                overlap=args.overlap,
                crop_height=args.crop_height,
                crop_width=args.crop_width,
                imgsz=args.imgsz,
                prediction_conf=args.conf,
                prediction_iou=args.iou,
                merge_iou=args.merge_iou,
                device=args.device,
                min_visible_fraction=args.min_visible_fraction,
                reuse_predictions=args.reuse_predictions,
            )


if __name__ == "__main__":
    main()
