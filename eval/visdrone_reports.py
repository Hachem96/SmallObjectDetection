"""The two CSV and five HTML outputs of the official VisDrone evaluator."""
import csv
from html import escape
from itertools import product
from pathlib import Path

import numpy as np

from common.visdrone_definitions import CLASS_NAMES, MERGED_CLASS_NAMES, ORIGINAL_TO_MERGED, SIZE_RANGES
from eval.detection_metrics import IOU_THRESHOLDS, evaluate_group_multi_iou, overlap_matrices, selected_mask
from eval.inference import compute_ap
from eval.prediction_merging import merge_overlapping_predictions
from eval.classification_thresholds import prepare_events, tune_thresholds, all_box_matrices
from eval.gt_condition_metrics import GT_CSV_COLUMNS, gt_events, gt_group_rows

GROUPS = {"overall": (0., float("inf")), **SIZE_RANGES}
CSV_COLUMNS = ["class", "size", "occluded", "truncated", "AP", "MAP",
               "percentage Detection (ignore class)", "number of GT", *GT_CSV_COLUMNS]


def prepare_predictions(predictions):
    """Deduplicate within each original predicted class before label remapping."""
    return {key: merge_overlapping_predictions(pred, .5)[0] for key, pred in predictions.items()}


def remap(predictions, ground_truth):
    mapping = np.asarray(ORIGINAL_TO_MERGED)
    return ({key: dict(pred, classes=mapping[pred['classes']]) for key, pred in predictions.items()},
            {key: dict(gt, classes=mapping[gt['classes']]) for key, gt in ground_truth.items()})


def coverage(predictions, ground_truth):
    output = {}
    for key, gt in ground_truth.items():
        boxes = predictions.get(key, {}).get('boxes', np.empty((0, 4)))
        ious, _ = overlap_matrices(boxes, gt['boxes'])
        output[key] = (ious >= .5).any(axis=0)
    return output


def csv_rows(predictions, ground_truth, names):
    """Full factorial breakdown with marginal 'overall' values on every axis.

    AP/MAP are size-only macro class averages; visibility rows leave AP blank.
    Classification recall/accuracy use independent GT matching, IoU > .5.
    """
    events = gt_events(predictions, ground_truth)
    for size, occluded, truncated in product(GROUPS, ('overall', 0, 1, 2), ('overall', 0, 1)):
        filters = {}
        if occluded != 'overall':
            filters['occlusion'] = occluded
        if truncated != 'overall':
            filters['truncation'] = truncated
        rows = [dict(row, size=size, occluded=occluded, truncated=truncated, AP=None, MAP=None)
                for row in gt_group_rows(events, ground_truth, names, GROUPS[size], filters)]
        if not filters:
            for class_id, row in enumerate(rows[1:]):
                if row['number of GT']:
                    aps = evaluate_group_multi_iou(
                        predictions, ground_truth, GROUPS[size], class_id,
                        thresholds=IOU_THRESHOLDS, region_overlap='iou', ap_function=compute_ap, progress=False)
                    row.update(AP=aps[0], MAP=float(np.mean(aps)))
            valid = [row for row in rows[1:] if row['number of GT']]
            rows[0].update(AP=float(np.mean([r['AP'] for r in valid])) if valid else None,
                           MAP=float(np.mean([r['MAP'] for r in valid])) if valid else None)
        yield from rows
        print(f"  CSV group: size={size}, occluded={occluded}, truncated={truncated}", flush=True)


def gt_matrices(predictions, ground_truth, names, taxonomy, threshold, detected_only):
    """Use the winning class of each GT's highest-IoU box with IoU > .5.

    No classification confidence cutoff applies. The threshold argument is
    retained for call compatibility; only unmatched GT predict background.
    """
    k = len(names)
    events = gt_events(predictions, ground_truth)
    matrices = {size: np.zeros((k if detected_only else k + 1,) * 2, dtype=np.int64) for size in GROUPS}
    totals = dict.fromkeys(GROUPS, 0)
    covered = dict.fromkeys(GROUPS, 0)
    for key, gt in ground_truth.items():
        eligible = selected_mask(gt, GROUPS['overall'])
        for g, (box, true) in enumerate(zip(gt['boxes'], gt['classes'])):
            if not eligible[g]:
                continue
            detected = bool(events[key]['detected'][g])
            predicted = int(events[key]['predicted'][g]) if detected else k
            area = float(np.maximum(box[2:] - box[:2], 0).prod())
            for size, (lower, upper) in GROUPS.items():
                if lower <= area < upper:
                    totals[size] += 1
                    covered[size] += int(detected)
                    if not detected_only or detected:
                        matrices[size][int(true), predicted] += 1
    return [dict(taxonomy=taxonomy, size=size, counts=counts,
                 names=names if detected_only else [*names, 'background'],
                 total=totals[size], detected=covered[size],
                 threshold=None)
            for size, counts in matrices.items()]


def save_html(path, matrices, note, *, title='VisDrone confusion matrices'):
    sections = []
    for matrix in matrices:
        counts = matrix['counts']
        k = len(matrix['names']) - int(matrix['names'][-1:] == ['background'])
        support = int(counts[:k].sum())
        correct = int(np.diag(counts)[:k].sum())
        accuracy = f'{100 * correct / support:.2f}%' if support else 'undefined'
        detection = f"{100 * matrix['detected'] / matrix['total']:.2f}%" if matrix['total'] else 'undefined'
        matrix_title = f"{matrix['taxonomy'].title()} — {matrix['size']} — Weighted accuracy: {accuracy} — Detected objects: {detection}"
        details = f"Detected / all GT: {matrix['detected']} / {matrix['total']}. "
        if matrix.get('threshold') is not None:
            details += f"Classification threshold: {matrix['threshold']:.8g}. "
        else:
            details += 'Matching IoU > 0.5. Classification uses the maximum class score without a confidence cutoff. '
        if 'macro_f1' in matrix:
            details += f"Foreground macro-F1: {matrix['macro_f1']:.6f}. "
        table = '<table><tr><th>True / Predicted</th>' + ''.join(f'<th>{escape(n)}</th>' for n in matrix['names']) + '</tr>'
        for name, row in zip(matrix['names'], counts):
            total = int(row.sum())
            table += f'<tr><th>{escape(name)}</th>'
            for j, count in enumerate(row):
                fraction = float(count / total) if total else 0.
                color = '50,150,90' if name == matrix['names'][j] else '210,90,65'
                table += f'<td style="background:rgba({color},{fraction * .6:.3f})">{count:,}<small>{fraction:.1%}</small></td>'
            table += '</tr>'
        sections.append(f'<section><h2>{escape(matrix_title)}</h2><p>{escape(details)}</p><div class="scroll">{table}</table></div></section>')
    Path(path).write_text(f'<!doctype html><html lang="en"><meta charset="utf-8"><title>{escape(title)}</title>'
        '<style>body{font:15px system-ui;margin:32px;color:#20252c}table{border-collapse:collapse}th,td{border:1px solid #ccd;padding:9px;text-align:right}th{background:#eef}small{display:block}.scroll{overflow:auto}section{margin:35px 0}</style>'
        f'<h1>{escape(title)}</h1><p>{escape(note)}</p>' + ''.join(sections) + '</html>', encoding='utf-8')


def save_evaluation(output, predictions, ground_truth, classification_conf=.5):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    predictions = prepare_predictions(predictions)
    merged_pred, merged_gt = remap(predictions, ground_truth)
    classification_dir = output / 'classification_evaluation'
    classification_dir.mkdir(exist_ok=True)
    for taxonomy, names, pred, gt in (
        ('original', CLASS_NAMES, predictions, ground_truth),
        ('merged', MERGED_CLASS_NAMES, merged_pred, merged_gt)):
        with (output / f'metrics_{taxonomy}.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(csv_rows(pred, gt, names))
        note = ('All GT included. Each GT selects the highest-IoU box with IoU > 0.5; ties prefer higher confidence, then prediction index. '
                'Labels use the maximum class score; merged labels remap the original winner after prediction. '
                'No classification confidence cutoff. Background contains only GT without a predicted box at IoU > 0.5. '
                'Weighted accuracy = correct classifications / all GT. Unmatched predictions are excluded.')
        save_html(output / f'confusion_matrices_{taxonomy}.html',
                  gt_matrices(pred, gt, names, taxonomy, classification_conf, False), note)
        save_html(classification_dir / f'confusion_matrices_{taxonomy}.html',
                  gt_matrices(pred, gt, names, taxonomy, classification_conf, True),
                  'Only GT with at least one predicted box at IoU > 0.5. Highest-IoU box wins; ties prefer higher confidence, then prediction index; no classification cutoff. '
                  'Weighted accuracy = correct classifications / detected GT. Detection percentage uses all GT as denominator.')
    events = prepare_events(predictions, ground_truth, .5)
    if len(events['gt_original']):
        thresholds = tune_thresholds(events)['best_thresholds']
    else:
        thresholds = dict(original=1., merged=1.)
    tuned = []
    for matrix in all_box_matrices(events, thresholds):
        if matrix['size'] == 'overall':
            tuned.append(dict(taxonomy=matrix['taxonomy'], size='overall', counts=matrix['counts'],
                names=matrix['class_names'], total=matrix['total_GT'], detected=matrix['detected_GT'],
                threshold=matrix['classification_threshold'], macro_f1=matrix['macro_f1']))
    save_html(output / 'confusion_matrices_tuned.html', tuned,
              'Thresholds maximize foreground macro-F1 on this evaluation dataset, separately for each taxonomy; '
              'these are fitted results, not held-out estimates. Background is excluded from macro-F1. '
              'Class-agnostic confidence-ordered one-to-one matching uses IoU >= 0.5. '
              'Background row = unmatched predictions; background column = missed/rejected GT; '
              'background/background = rejected unmatched candidates. Ties prefer the higher threshold. '
              'Detection percentage measures any-box coverage before the classification cutoff.')
    return dict(best_thresholds=thresholds, output=str(output))
