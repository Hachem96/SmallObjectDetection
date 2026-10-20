"""Joint GT-conditioned class/size/occlusion/truncation diagnostics."""
import numpy as np

from detection_metrics import evaluate_group_multi_iou, selected_mask
from visdrone_threshold_metrics import fixed_threshold_metrics

OCCLUSION = {0: 'none', 1: 'partial', 2: 'heavy'}
TRUNCATION = {0: 'none', 1: 'partial'}


def attribute_rows(predictions, ground_truth, classes, size_ranges, ap_function,
                   *, taxonomy='original', original_classes=None):
    """Report joint groups and marginal groups ('all' in either dimension).

    classes maps evaluation class ID to name. original_classes optionally maps
    original GT ID to (name, parent prediction class ID), for merged detectors.
    Predictions inherit attributes only via matching GT; same-class GT outside
    the subgroup is ignored. Unmatched predictions remain FP in each subgroup.
    Consequently FP and precision across subgroups are not additive.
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
                    count = sum(int(selected_mask(gt, area_range, class_id, filters).sum())
                                for gt in ground_truth.values())
                    if count:
                        aps, matches = evaluate_group_multi_iou(
                            predictions, ground_truth, area_range, class_id, filters,
                            region_overlap='iou', thresholds=np.arange(0.50, 0.91, 0.05),
                            ap_function=ap_function, legacy_float32=True,
                            return_matches=True, progress=False)
                        metrics = dict(AP50=aps[0], mAP50_90=float(np.mean(aps)),
                                       **fixed_threshold_metrics(matches))
                    else:
                        # No target population: precision/FP have no subgroup interpretation.
                        metrics = dict(AP50=None, mAP50_90=None, precision=None,
                                       recall=None, accuracy=None, TP=0, FP=None, FN=0, GT=0,
                                       metric_iou=0.5, metric_confidence=0.5)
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
    'Attributes are not recomputed for crops. Selected GT has matching priority; '
    'same-class GT outside the joint group is ignored. Unmatched predictions '
    'remain FP for each group, so subgroup FP/precision are not additive. '
    'Empty groups have null AP/precision/recall/accuracy/FP. '
    'all/all attribute groups are in the existing class-by-size summaries.'
)
