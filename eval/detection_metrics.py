"""Shared vectorized detection matching with dataset-specific ignore rules."""
import numpy as np

ALL_SIZES = (0.0, float("inf"))
IOU_THRESHOLDS = np.linspace(0.50, 0.95, 10)


def selected_mask(gt, size_range, class_id=None, object_filter=None):
    boxes = np.asarray(gt["boxes"]).reshape(-1, 4)
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    mask = (areas >= size_range[0]) & (areas < size_range[1])
    if "crop_eligible" in gt:
        mask &= gt["crop_eligible"]
    if class_id is not None:
        mask &= gt["classes"] == class_id
    if object_filter is not None:
        # Keep the existing (key, value) interface and allow joint attributes.
        filters = object_filter.items() if isinstance(object_filter, dict) else [object_filter]
        for key, value in filters:
            mask &= np.isin(gt[key], list(value)) if isinstance(value, (tuple, list, set, np.ndarray)) else gt[key] == value
    return mask


def overlap_matrices(boxes, gt_boxes, dtype=np.float64):
    """Vectorized pairwise IoU and intersection / prediction area."""
    boxes = np.asarray(boxes, dtype=dtype).reshape(-1, 4)
    gt_boxes = np.asarray(gt_boxes, dtype=dtype).reshape(-1, 4)
    intersection = np.maximum(0, np.minimum(boxes[:, None, 2:], gt_boxes[None, :, 2:])
                              - np.maximum(boxes[:, None, :2], gt_boxes[None, :, :2])).prod(axis=2)
    area = np.maximum(0, boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    gt_area = np.maximum(0, gt_boxes[:, 2:] - gt_boxes[:, :2]).prod(axis=1)
    union = area[:, None] + gt_area[None, :] - intersection
    return (intersection / np.maximum(union, 1e-12),
            intersection / np.maximum(area[:, None], 1e-12))


def evaluate_group_multi_iou(predictions, ground_truth, size_range=ALL_SIZES,
                             class_id=None, object_filter=None, *, region_overlap="ioa",
                             thresholds=None, ap_function=None, progress=True,
                             legacy_float32=False, return_matches=False):
    """Compute AP at each IoU threshold; overlap geometry is calculated once.

    Matching remains greedy by confidence and class at each IoU threshold.
    Out-of-size GT are ignored matches; unmatched predictions outside the
    evaluated area range are ignored without removing valid true positives.
    Images are independent, so matching locally then globally ranking TP/FP
    preserves the reference evaluator's results, including stable score ties.
    """
    thresholds = IOU_THRESHOLDS if thresholds is None else np.asarray(thresholds)
    # The VisDrone reference casts every box to float32 before comparison.
    # Preserve rounding at exact IoU boundaries (e.g. 0.60) as well as geometry.
    geometry_dtype = np.float32 if legacy_float32 else np.float64
    if legacy_float32:
        thresholds = thresholds.astype(np.float32)
    threshold_count = len(thresholds)
    if ap_function is None:
        raise ValueError("An AP integration function is required")
    scores_all, tp_all, ignored_all = [], [], []
    total_gt = sum(int(selected_mask(gt, size_range, class_id, object_filter).sum()) for gt in ground_truth.values())
    if total_gt == 0 and not return_matches:
        return [None] * threshold_count
    image_ids = [key for key in predictions if key in ground_truth]
    for frame_index, image_id in enumerate(image_ids, 1):
        gt = ground_truth[image_id]
        if progress and frame_index % 2000 == 0:
            print(f"  matching frames {frame_index}/{len(ground_truth)}", flush=True)
        selected = selected_mask(gt, size_range, class_id, object_filter)
        pred = predictions[image_id]
        take = np.ones(len(pred["scores"]), dtype=bool) if class_id is None else pred["classes"] == class_id
        boxes, scores, classes = pred["boxes"][take], pred["scores"][take], pred["classes"][take]
        n = len(scores)
        if not n:
            continue
        ious, ioas = overlap_matrices(boxes, gt["boxes"], geometry_dtype)
        same_class = classes[:, None] == gt["classes"][None, :]
        ious *= same_class
        crop_excluded = ~gt.get("crop_eligible", np.ones(len(gt["boxes"]), dtype=bool))
        other = ~selected & ~crop_excluded
        if class_id is not None:
            other &= gt["classes"] == class_id
        crop_ignore = ((ioas[:, crop_excluded] * same_class[:, crop_excluded]).max(axis=1) >= 0.5
                       if crop_excluded.any() else np.zeros(n, dtype=bool))
        region_ious, region_ioas = overlap_matrices(boxes, gt.get("ignored_boxes", []), geometry_dtype)
        if region_overlap == "iou":
            region_max = region_ious.max(axis=1) if region_ious.shape[1] else np.zeros(n)
            ignored = (region_max[:, None] >= thresholds) | crop_ignore[:, None]
        elif region_overlap == "ioa":
            region_ignore = region_ioas.max(axis=1) >= 0.5 if region_ioas.shape[1] else np.zeros(n, dtype=bool)
            ignored = np.broadcast_to((crop_ignore | region_ignore)[:, None], (n, threshold_count)).copy()
        else:
            raise ValueError("region_overlap must be iou or ioa")
        tp = np.zeros((n, threshold_count), dtype=bool)
        candidate_ious = ious[:, selected]
        other_ious = ious[:, other]
        matched = np.zeros((threshold_count, candidate_ious.shape[1]), dtype=bool)
        matched_other = np.zeros((threshold_count, other_ious.shape[1]), dtype=bool)
        for index in np.argsort(-scores, kind="stable"):
            found = np.zeros(threshold_count, dtype=bool)
            if candidate_ious.shape[1]:
                available = np.where(matched, -1.0, candidate_ious[index][None, :])
                best = available.argmax(axis=1)
                found = available[np.arange(threshold_count), best] >= thresholds
                if found.any():
                    threshold_ids = np.flatnonzero(found)
                    matched[threshold_ids, best[found]] = True
                    tp[index, found] = True
                    ignored[index, found] = False
            # Out-of-group GT remain available as ignored, one-to-one matches.
            # Eligible GT always have priority, even at a lower qualifying IoU.
            if other_ious.shape[1]:
                available = np.where(matched_other, -1.0, other_ious[index][None, :])
                best = available.argmax(axis=1)
                ignore_match = ~found & (available[np.arange(threshold_count), best] >= thresholds)
                ids = np.flatnonzero(ignore_match)
                matched_other[ids, best[ignore_match]] = True
                ignored[index, ignore_match] = True
        # COCO-style size evaluation: only unmatched detections are filtered by
        # their own area. A TP remains valid even if its predicted size differs.
        areas = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(axis=1)
        outside = (areas < size_range[0]) | (areas >= size_range[1])
        ignored |= ~tp & outside[:, None]
        scores_all.append(scores)
        tp_all.append(tp)
        ignored_all.append(ignored)
    scores = np.concatenate(scores_all) if scores_all else np.empty(0)
    order = np.argsort(-scores, kind="stable")
    tp = np.concatenate(tp_all)[order] if tp_all else np.zeros((0, threshold_count), dtype=bool)
    ignored = (np.concatenate(ignored_all)[order] if ignored_all
               else np.zeros((0, threshold_count), dtype=bool))
    aps = []
    for threshold_index in range(threshold_count):
        if total_gt == 0:
            aps.append(None)
            continue
        valid_tp = tp[~ignored[:, threshold_index], threshold_index]
        if not len(valid_tp):
            aps.append(0.0)
            continue
        cum_tp = np.cumsum(valid_tp)
        aps.append(ap_function(cum_tp / total_gt, cum_tp / np.arange(1, len(valid_tp) + 1)))
    if return_matches:
        return aps, {"scores": scores[order], "tp": tp, "ignored": ignored,
                     "total_gt": total_gt, "image_count": len(ground_truth),
                     "iou_thresholds": thresholds}
    return aps


