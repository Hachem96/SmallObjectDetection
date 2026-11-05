"""Merge overlapping predictions by keeping the highest-confidence box."""
import numpy as np
from eval.detection_metrics import overlap_matrices
from eval.examineClassification import validate_prediction


def merge_overlapping_predictions(prediction, iou_threshold):
    """Class-aware greedy merging with strict IoU > threshold.

    Score = maximum across the full class vector. Retain that candidate's box
    coordinates and full vector; do not average coordinates or fabricate scores.
    Exact score ties prefer the original prediction index. Cached arrays are
    never modified, so the postprocessing threshold can change independently.
    """
    if not np.isfinite(iou_threshold) or not 0 <= iou_threshold <= 1:
        raise ValueError("Merge IoU threshold must be finite and in [0, 1]")
    validate_prediction(prediction, "prediction merging")
    boxes = np.asarray(prediction["boxes"])
    vectors = np.asarray(prediction["class_scores"])
    scores = vectors.max(axis=1)
    classes = vectors.argmax(axis=1)
    order = np.argsort(-scores, kind="stable")
    keep = []
    while len(order):
        current = int(order[0])
        keep.append(current)
        remaining = order[1:]
        if not len(remaining):
            break
        ious, _ = overlap_matrices(boxes[current:current + 1], boxes[remaining])
        suppress = (classes[remaining] == classes[current]) & (ious[0] > iou_threshold)
        order = remaining[~suppress]
    keep = np.asarray(keep, dtype=int)
    selected_vectors = vectors[keep].copy()
    return dict(boxes=boxes[keep].copy(), class_scores=selected_vectors,
                scores=selected_vectors.max(axis=1), classes=selected_vectors.argmax(axis=1)), len(scores) - len(keep)
