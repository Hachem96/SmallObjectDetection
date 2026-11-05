"""GT-conditioned identification recall; unmatched predictions do not contribute."""
import numpy as np
from eval.detection_metrics import ALL_SIZES, overlap_matrices, selected_mask

GT_CSV_COLUMNS = ['class recall', 'weighted accuracy', 'correct GT', 'detected GT']


def gt_events(predictions, ground_truth, iou_threshold=.5):
    """Highest IoU wins; ties prefer confidence then index; no score cutoff.

    The requested classification diagnostic uses strict IoU > threshold.
    Each GT is independent, so one prediction may cover multiple GT objects.
    """
    events = {}
    for key, gt in ground_truth.items():
        p = predictions.get(key, dict(boxes=np.empty((0, 4)), scores=np.empty(0), classes=np.empty(0, int)))
        ious, _ = overlap_matrices(p['boxes'], gt['boxes'])
        labels = np.full(len(gt['classes']), -1, dtype=int)
        detected = np.zeros(len(labels), dtype=bool)
        if len(p['scores']) and len(labels):
            order = np.argsort(-p['scores'], kind='stable')
            best = order[np.argmax(ious[order], axis=0)]
            detected = ious[best, np.arange(len(labels))] > iou_threshold
            labels[detected] = p['classes'][best[detected]]
        events[key] = dict(predicted=labels, detected=detected, correct=detected & (labels == gt['classes']))
    return events


def summarize_gt(events, ground_truth, area_range=ALL_SIZES, class_id=None, filters=None):
    total = detected = correct = 0
    for key, gt in ground_truth.items():
        mask = selected_mask(gt, area_range, class_id, filters)
        total += int(mask.sum())
        detected += int((mask & events[key]['detected']).sum())
        correct += int((mask & events[key]['correct']).sum())
    return {'number of GT': total, 'detected GT': detected, 'correct GT': correct,
            'percentage Detection (ignore class)': 100 * detected / total if total else None,
            'class recall': 100 * correct / total if total else None,
            'weighted accuracy': 100 * correct / total if total else None}


def gt_group_rows(events, ground_truth, names, area_range=ALL_SIZES, filters=None):
    """Overall accuracy is support-weighted, not an equal-weight class mean."""
    yield dict({'class': 'overall'}, **summarize_gt(events, ground_truth, area_range, None, filters))
    for class_id, name in enumerate(names):
        yield dict({'class': name}, **summarize_gt(events, ground_truth, area_range, class_id, filters))
