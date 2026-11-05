"""One UAVDT metric CSV and one HTML containing five confusion matrices."""
import csv
from pathlib import Path

import numpy as np

from common.visdrone_definitions import SIZE_RANGES
from eval.detection_metrics import evaluate_group_multi_iou, selected_mask
from eval.inference import compute_ap
from eval.visdrone_reports import IOU_THRESHOLDS, gt_matrices, save_html
from eval.gt_condition_metrics import gt_events, gt_group_rows

CLASS_NAMES = ["car", "truck", "bus"]
SEQUENCE_ATTRIBUTES = {
    "weather": {"daylight": 0, "night": 1, "fog": 2},
    "altitude": {"low": 3, "medium": 4, "high": 5},
    "camera_view": {"front": 6, "side": 7, "bird": 8},
    "long_term": {"yes": 9},
}
OBJECT_ATTRIBUTES = {
    "occlusion": {"no_occ": 1, "large_occ": 2, "medium_occ": 3, "small_occ": 4},
    "out_of_view": {"no_out": 1, "medium_out": 2, "small_out": 3},
}
SIZES = {"overall": (0., float("inf")), **SIZE_RANGES}
CSV_COLUMNS = ["class", "size", "attribute", "value", "AP", "MAP", "GT",
               "class recall", "weighted accuracy", "percentage Detection (ignore class)",
               "correct GT", "detected GT", "occlusion", "out_of_view"]


def original_predictions(predictions):
    """Retain the three UAVDT class outputs without a classification cutoff."""
    return {key: {field: pred[field][np.isin(pred["classes"], np.arange(len(CLASS_NAMES)))]
                  for field in ("boxes", "scores", "classes")}
            for key, pred in predictions.items()}


def attribute_groups(ground_truth):
    yield "overall", "overall", ground_truth, None
    for group, values in SEQUENCE_ATTRIBUTES.items():
        for label, column in values.items():
            subset = {key: gt for key, gt in ground_truth.items() if gt["attributes"][column]}
            yield group, label, subset, None
    for group, values in OBJECT_ATTRIBUTES.items():
        for label, value in values.items():
            yield group, label, ground_truth, (group, value)
    # Binary joint visibility groups, with heavy occlusion reported separately.
    for occ, occ_values in (('none', (1,)), ('partial', (3, 4)), ('heavy', (2,))):
        for out, out_values in (('none', (1,)), ('partial', (2, 3))):
            yield 'occlusion_out_of_view', f'{occ}/{out}', ground_truth, {
                'occlusion': occ_values, 'out_of_view': out_values}


def metric_rows(predictions, ground_truth, names=CLASS_NAMES):
    """Size AP plus GT-only recall/accuracy for attributes and joint visibility."""
    events = gt_events(predictions, ground_truth)
    for attribute, value, subset, object_filter in attribute_groups(ground_truth):
        for size, area_range in SIZES.items():
            rows = []
            for info in gt_group_rows(events, subset, names, area_range, object_filter):
                info['GT'] = info.pop('number of GT')
                rows.append(dict(info, size=size, attribute=attribute, value=value, AP=None, MAP=None,
                    occlusion=value.split('/')[0] if attribute=='occlusion_out_of_view' else 'all',
                    out_of_view=value.split('/')[1] if attribute=='occlusion_out_of_view' else 'all'))
            if attribute == 'overall':
                for class_id, row in enumerate(rows[1:]):
                    if row['GT']:
                        aps = evaluate_group_multi_iou(
                            predictions, subset, area_range, class_id,
                            thresholds=IOU_THRESHOLDS, region_overlap='ioa',
                            ap_function=compute_ap, progress=False)
                        row.update(AP=aps[0], MAP=float(np.mean(aps)))
                supported = [row for row in rows[1:] if row['GT']]
                rows[0].update(AP=float(np.mean([r['AP'] for r in supported])) if supported else None,
                               MAP=float(np.mean([r['MAP'] for r in supported])) if supported else None)
            yield from rows
        print(f"Metrics: {attribute}/{value}", flush=True)


def confusion_matrices(predictions, ground_truth, confidence):
    """Use the same eligible GT population as AP, with missed GT as background."""
    selected_gt = {}
    for key, gt in ground_truth.items():
        eligible = selected_mask(gt, SIZES["overall"])
        selected_gt[key] = dict(gt, boxes=gt["boxes"][eligible], classes=gt["classes"][eligible],
                                crop_eligible=np.ones(int(eligible.sum()), dtype=bool))
    return gt_matrices(predictions, selected_gt, CLASS_NAMES, "UAVDT", confidence, False)


def save_reports(output, predictions, ground_truth, classification_conf=.5):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    predictions = original_predictions(predictions)
    merged_predictions = {key: dict(p, classes=np.zeros(len(p['classes']), dtype=int)) for key, p in predictions.items()}
    merged_gt = {key: dict(g, classes=np.zeros(len(g['classes']), dtype=int)) for key, g in ground_truth.items()}
    original_rows = None
    for suffix, pred, gt, names in (('', predictions, ground_truth, CLASS_NAMES),
                                    ('_merged', merged_predictions, merged_gt, ['vehicle'])):
        rows = list(metric_rows(pred, gt, names))
        if not suffix:
            original_rows = rows
        with (output / f'metrics{suffix}.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        matrices = gt_matrices(pred, gt, names, 'UAVDT' + suffix, None, False)
        save_html(output / f'confusion_matrices{suffix}.html', matrices,
        "Rows are true classes; columns are predicted classes. Each eligible GT selects its highest-IoU "
        "prediction with IoU > 0.50, ignoring class during matching. IoU ties prefer higher confidence, "
        "then prediction index. A prediction can cover several GT. "
        "Classification uses the maximum class score without a confidence cutoff. Only GT without a predicted box "
        "at IoU > 0.50 appear in the background column; unmatched "
        "predictions are excluded. Weighted accuracy = correctly classified GT / all eligible GT. Detection "
        "percentage uses any-box coverage. The five matrices show overall, "
        "small, medium, large and X_large objects. Merged reports remap car, truck and bus to vehicle.",
        title="UAVDT confusion matrices")
    return original_rows
