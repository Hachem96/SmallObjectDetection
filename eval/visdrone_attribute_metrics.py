"""Joint GT-conditioned class/size/occlusion/truncation diagnostics."""
import numpy as np

from eval.gt_condition_metrics import gt_events, summarize_gt

OCCLUSION = {0: 'none', 1: 'partial', 2: 'heavy'}
TRUNCATION = {0: 'none', 1: 'partial'}


def attribute_rows(predictions, ground_truth, classes, size_ranges, ap_function,
                   *, taxonomy='original', original_classes=None):
    """Report joint groups and marginal groups ('all' in either dimension).

    classes maps evaluation class ID to name. original_classes optionally maps
    original GT ID to (name, parent prediction class ID), for merged detectors.
    Highest-IoU boxes supply maximum-score labels at IoU > .5, without a
    confidence cutoff. Only GT contribute; attribute AP/precision are undefined.
    """
    for image_id, gt in ground_truth.items():
        for key, allowed in (('occlusion', (0, 1, 2)), ('truncation', (0, 1))):
            if key not in gt or len(gt[key]) != len(gt['classes']):
                raise ValueError(f'{image_id}: {key} missing or misaligned; reload original annotations')
            if not np.isin(gt[key], allowed).all():
                raise ValueError(f'{image_id}: invalid {key} level')
    groups = [(None, 'all', {})] + [(i, name, {}) for i, name in classes.items()]
    if original_classes is not None:
        groups = [(parent, name, {'original_classes': i})
                  for i, (name, parent) in original_classes.items()]
    rows = []
    events = gt_events(predictions, ground_truth)
    for size, area_range in {'all': (0.0, float('inf')), **size_ranges}.items():
        for class_id, name, base_filter in groups:
            for occ in (None, 0, 1, 2):
                for trunc in (None, 0, 1):
                    if occ is None and trunc is None:
                        continue  # Existing class-by-size reports contain this group.
                    filters = dict(base_filter)
                    if occ is not None:
                        filters['occlusion'] = occ
                    if trunc is not None:
                        filters['truncation'] = trunc
                    info = summarize_gt(events, ground_truth, area_range, class_id, filters)
                    count, correct = info['number of GT'], info['correct GT']
                    rate = correct / count if count else None
                    metrics = dict(AP50=None, mAP50_95=None, precision=None,
                                   recall=rate, accuracy=rate, weighted_accuracy=rate,
                                   TP=correct, FP=None, FN=count-correct, GT=count,
                                   detected_GT=info['detected GT'],
                                   metric_iou=0.5, iou_comparison='>', metric_confidence=None)
                    rows.append(dict(taxonomy=taxonomy, semantic_class=name, size=size,
                                     occlusion='all' if occ is None else occ,
                                     occlusion_name=OCCLUSION.get(occ, 'all'),
                                     truncation='all' if trunc is None else trunc,
                                     truncation_name=TRUNCATION.get(trunc, 'all'), **metrics))
            print(f'[attributes] {taxonomy}/{name}/{size}', flush=True)
    return rows


ATTRIBUTE_RULE = (
    'Original annotation attributes: occlusion 0=none,1=partial,2=heavy; '
    'truncation 0=none,1=partial. Original GT area defines size. '
    'Attributes are not recomputed for crops. Highest-IoU prediction at IoU > .5 '
    'supplies its maximum-score class, without a confidence cutoff. Recall and '
    'weighted accuracy use correctly identified GT / all selected GT. Unmatched '
    'predictions do not contribute; AP, precision and FP are undefined for attributes. '
    'Empty groups have null AP/precision/recall/accuracy/FP. '
    'all/all attribute groups are in the existing class-by-size summaries.'
)
