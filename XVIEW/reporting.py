"""Dataset-scoped reports: original VisDrone classes or one xView target, never merged."""
import csv
from pathlib import Path

import numpy as np

from common.visdrone_definitions import SIZE_RANGES
from eval.detection_metrics import evaluate_group_multi_iou, overlap_matrices, selected_mask
from eval.inference import compute_ap
from eval.visdrone_reports import CSV_COLUMNS, IOU_THRESHOLDS, csv_rows, gt_matrices, save_html
from XVIEW.inference import match_objects, nms
from eval.gt_condition_metrics import gt_events, summarize_gt

GROUPS = {'overall': (0., float('inf')), **SIZE_RANGES}
DETECTION_COLUMNS = ['class', 'size', 'detection recall', 'GT']


def write_csv(path, rows, columns=None):
    rows = list(rows)
    columns = columns or (list(rows[0]) if rows else [])
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def detection_rows(predictions, ground_truth, classes):
    """Any-box coverage at IoU >= 0.5; each GT counts independently."""
    populations = []
    for key, gt in ground_truth.items():
        boxes = np.asarray(gt['boxes']).reshape(-1, 4)
        pred = predictions.get(key, {'boxes': np.empty((0, 4))})
        populations.append((np.asarray(gt['classes']), np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(axis=1),
                            match_objects(boxes, pred['boxes'])))
    for cls, name in [(None, 'overall'), *classes.items()]:
        for size, (lower, upper) in GROUPS.items():
            total = detected = 0
            for labels, areas, covered in populations:
                mask = (areas >= lower) & (areas < upper)
                if cls is not None:
                    mask &= labels == cls
                total += int(mask.sum())
                detected += int((mask & covered).sum())
            yield dict(zip(DETECTION_COLUMNS, [name, size, detected / total if total else None, total]))


def scope_dataset(raw_predictions, ground_truth, classes):
    """Exclude outputs unannotated in this domain; map remaining labels locally."""
    mapping = {cls: index for index, cls in enumerate(classes)}
    predictions, local_gt = {}, {}
    for key, gt in ground_truth.items():
        if any(int(cls) not in mapping for cls in gt['classes']):
            raise ValueError(f'{key}: GT outside the requested dataset class scope')
        pred = raw_predictions[key]
        active = np.flatnonzero(np.isin(pred['classes'], list(mapping)))
        keep = active[nms(pred['boxes'][active], pred['scores'][active], pred['classes'][active], .5)]
        predictions[key] = dict(boxes=pred['boxes'][keep], scores=pred['scores'][keep],
            classes=np.asarray([mapping[int(cls)] for cls in pred['classes'][keep]], dtype=int))
        local_gt[key] = dict(gt, classes=np.asarray([mapping[int(cls)] for cls in gt['classes']], dtype=int))
    return predictions, local_gt


def tune_matrix(predictions, ground_truth, names, dataset):
    """Exact foreground macro-F1 cutoff using fixed one-to-one localization events."""
    k = len(names)
    support = np.zeros(k, dtype=np.int64)
    scores, truths, labels = [], [], []
    total = covered = 0
    for key, gt in ground_truth.items():
        pred = predictions[key]
        truth = np.asarray(gt['classes'], dtype=int)
        support += np.bincount(truth, minlength=k)
        total += len(truth)
        ious, _ = overlap_matrices(pred['boxes'], gt['boxes'])
        covered += int((ious >= .5).any(axis=0).sum())
        regions, _ = overlap_matrices(pred['boxes'], gt.get('ignored_boxes', []))
        matched = np.zeros(len(truth), bool)
        for p in np.argsort(-pred['scores'], kind='stable'):
            available = np.where(matched, -1., ious[p])
            best = int(available.argmax()) if len(available) else -1
            if best >= 0 and available[best] >= .5:
                matched[best] = True
                true = int(truth[best])
            elif regions.shape[1] and regions[p].max() >= .5:
                continue
            else:
                true = k
            scores.append(float(pred['scores'][p]))
            truths.append(true)
            labels.append(int(pred['classes'][p]))
    scores, truths, labels = np.asarray(scores), np.asarray(truths, int), np.asarray(labels, int)
    order = np.argsort(-scores, kind='stable')
    scores, truths, labels = scores[order], truths[order], labels[order]
    thresholds = np.unique(np.r_[scores, 0., 1.])[::-1]
    accepted = np.searchsorted(-scores, -thresholds, side='right')
    objective = np.zeros(len(thresholds))
    for c in range(k):
        predicted = np.r_[0, np.cumsum(labels == c)][accepted]
        tp = np.r_[0, np.cumsum((truths == c) & (labels == c))][accepted]
        objective += np.divide(2 * tp, support[c] + predicted, out=np.zeros(len(thresholds)), where=support[c] + predicted > 0)
    objective /= k
    best = int(np.argmax(objective))
    threshold = float(thresholds[best])
    matrix = np.zeros((k + 1, k + 1), dtype=np.int64)
    matrix[:k, k] = support
    matrix[k, k] = int((truths == k).sum())
    for true, predicted in zip(truths[:accepted[best]], labels[:accepted[best]]):
        matrix[true, k] -= 1
        matrix[true, predicted] += 1
    return dict(taxonomy=dataset, size='overall', counts=matrix, names=[*names, 'background'],
                total=total, detected=covered, threshold=threshold, macro_f1=float(objective[best]))


def save_dataset_reports(output, raw, ground_truth, classes, confidence, dataset):
    """Write metrics, recall and three HTMLs without an unannotated class or merged view."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    predictions, gt = scope_dataset(raw, ground_truth, classes)
    names = list(classes.values())
    local_classes = dict(enumerate(names))
    write_csv(output / 'detection.csv', detection_rows(predictions, gt, local_classes), DETECTION_COLUMNS)
    if dataset == 'visdrone':
        metrics = csv_rows(predictions, gt, names)
    else:
        def target_metrics():
            events = gt_events(predictions, gt)
            for row in detection_rows(predictions, gt, local_classes):
                class_id = None if row['class'] == 'overall' else 0
                aps = evaluate_group_multi_iou(predictions, gt, GROUPS[row['size']], class_id,
                    thresholds=IOU_THRESHOLDS, region_overlap='iou', ap_function=compute_ap, progress=False)
                info = summarize_gt(events, gt, GROUPS[row['size']], class_id)
                yield dict(info, **{'class': row['class'], 'size': row['size'],
                    'occluded': 'overall', 'truncated': 'overall',
                    'AP': aps[0], 'MAP': float(np.mean(aps)) if row['GT'] else None})
        metrics = target_metrics()
    write_csv(output / 'metrics.csv', metrics, CSV_COLUMNS)
    common = ('Only annotated classes for this dataset participate; other checkpoint outputs are excluded. '
              'Original class labels only. Duplicate boxes are merged within each predicted class at IoU > 0.5. '
              'Each GT selects the highest-IoU box with IoU > 0.5; ties prefer higher confidence, then prediction index. ')
    save_html(output / 'confusion_matrices.html',
        gt_matrices(predictions, gt, names, dataset, confidence, False),
        common + 'All GT included; no classification confidence cutoff. Only GT without a box at IoU > 0.5 predict background. Weighted accuracy uses all GT.',
        title=f'{dataset} — original class evaluation')
    classification = output / 'classification_evaluation'
    classification.mkdir(exist_ok=True)
    save_html(classification / 'confusion_matrices.html',
        gt_matrices(predictions, gt, names, dataset, confidence, True),
        common + 'Only geometrically detected GT participate; no confidence cutoff. Weighted accuracy uses detected GT.',
        title=f'{dataset} — classification of detected GT')
    tuned = tune_matrix(predictions, gt, names, dataset)
    save_html(output / 'confusion_matrices_tuned.html', [tuned],
        'The confidence threshold maximizes foreground macro-F1 on this evaluation dataset. '
        'These are fitted results, not a held-out estimate. Confidence-ordered one-to-one matching uses IoU >= 0.5. '
        'Background row = unmatched predictions; column = missed/rejected GT; background/background = rejected unmatched candidates. '
        'Macro-F1 excludes background and includes every foreground class with zero division set to zero. '
        'Weighted accuracy = correctly classified accepted GT / all GT. Ties prefer the higher threshold. '
        'Detection percentage is any-box coverage before thresholding.', title=f'{dataset} — macro-F1 threshold tuning')
