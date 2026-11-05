"""One-to-one all-prediction evaluation and exact foreground macro-F1 tuning."""
import csv
import json
from pathlib import Path

import numpy as np
from eval.detection_metrics import overlap_matrices
from eval.examineClassification import merged_scores
from eval.prediction_merging import merge_overlapping_predictions
from common.visdrone_definitions import CLASS_NAMES, MERGED_CLASS_NAMES, ORIGINAL_TO_MERGED, SIZE_RANGES

SIZES = {"overall": (0., float("inf")),
         **SIZE_RANGES}
TAXONOMIES = {"original": CLASS_NAMES, "merged": MERGED_CLASS_NAMES}


def prepare_events(predictions, ground_truth, iou_threshold):
    """Assignments are fixed for all score cutoffs: any cutoff selects a prefix.

    Overlapping predictions are first merged within each predicted class, keeping the
    highest-scoring box. Suppressed candidates never become FP or BG/BG entries.
    Every eligible GT starts as a foreground->background entry. Each accepted
    matched prediction replaces that entry. Unmatched candidates start BG->BG
    and move to BG->foreground if accepted. No pixel-level TN are invented.
    """
    if not np.isfinite(iou_threshold) or not 0 <= iou_threshold <= 1:
        raise ValueError("IoU threshold must be finite and in [0, 1]")
    populations, events = [], []
    ignored_count = 0
    suppressed_duplicates = 0
    raw_predictions = 0
    mapping = np.asarray(ORIGINAL_TO_MERGED)
    for image_id, gt in ground_truth.items():
        if image_id not in predictions:
            raise ValueError(f"Missing predictions for {image_id}")
        raw = predictions[image_id]
        pred, suppressed = merge_overlapping_predictions(raw, iou_threshold)
        suppressed_duplicates += suppressed
        raw_predictions += len(raw["scores"])
        boxes = np.asarray(gt["boxes"]).reshape(-1, 4)
        classes = np.asarray(gt["classes"], dtype=int)
        eligible = np.asarray(gt.get("crop_eligible", np.ones(len(boxes), bool)), dtype=bool)
        indices = np.flatnonzero(eligible)
        areas = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(axis=1)
        ious, ioas = overlap_matrices(pred["boxes"], boxes)
        region_ious, _ = overlap_matrices(pred["boxes"], gt.get("ignored_boxes", []))
        vectors = pred["class_scores"]
        scores = vectors.max(axis=1).astype(float)
        winners = vectors.argmax(axis=1)
        merged_winners = mapping[winners]
        matched = np.zeros(len(indices), bool)
        covered = (ious[:, indices] >= iou_threshold).any(axis=0)
        populations.extend((int(classes[g]), float(areas[g]), bool(covered[local])) for local, g in enumerate(indices))
        for p in np.argsort(-scores, kind="stable"):
            available = np.where(matched, -1., ious[p, indices])
            best = int(available.argmax()) if len(available) else -1
            if best >= 0 and available[best] >= iou_threshold:
                matched[best] = True
                g = indices[best]
                true, area = int(classes[g]), float(areas[g])
            elif ((region_ious.shape[1] and region_ious[p].max() >= iou_threshold)
                  or ((~eligible).any() and ioas[p, ~eligible].max() >= .5)):
                ignored_count += 1
                continue
            else:
                true = -1
                area = float(np.maximum(pred["boxes"][p, 2:] - pred["boxes"][p, :2], 0).prod())
            events.append((scores[p], true, int(winners[p]), int(merged_winners[p]), area))
    population = np.asarray(populations, dtype=float).reshape(-1, 3)
    candidates = np.asarray(events, dtype=float).reshape(-1, 5)
    return dict(scores=candidates[:, 0], true_original=candidates[:, 1].astype(int),
        pred_original=candidates[:, 2].astype(int), pred_merged=candidates[:, 3].astype(int),
        event_area=candidates[:, 4], gt_original=population[:, 0].astype(int),
        gt_area=population[:, 1], gt_covered=population[:, 2].astype(bool),
        ignored_predictions=ignored_count,
        suppressed_duplicates=suppressed_duplicates, raw_predictions=raw_predictions,
        predictions_after_merging=raw_predictions - suppressed_duplicates,
        true_merged=np.asarray([mapping[int(v)] if v >= 0 else -1 for v in candidates[:, 1]], dtype=int))


def foreground_metrics(counts):
    """Background is in counts but excluded from the macro average and accuracy."""
    support = counts[:-1].sum(axis=1)
    predicted = counts[:, :-1].sum(axis=0)
    tp = np.diag(counts)[:-1]
    precision = np.divide(tp, predicted, out=np.zeros(len(tp), float), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros(len(tp), float), where=support > 0)
    f1 = np.divide(2 * tp, support + predicted, out=np.zeros(len(tp), float), where=(support + predicted) > 0)
    return dict(macro_f1=float(f1.mean()), macro_precision=float(precision.mean()),
        macro_recall=float(recall.mean()),
        per_class_precision=precision.tolist(), per_class_recall=recall.tolist(), per_class_f1=f1.tolist(),
        foreground_TP=int(tp.sum()), foreground_FP=int(predicted.sum() - tp.sum()),
        foreground_FN=int(support.sum() - tp.sum()),
        weighted_average_accuracy_pct=100 * int(tp.sum()) / int(support.sum()) if support.sum() else None)


def all_box_matrices(data, thresholds):
    matrices = []
    mapping = np.asarray(ORIGINAL_TO_MERGED)
    for taxonomy, names in TAXONOMIES.items():
        threshold = thresholds[taxonomy]
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Classification threshold must be finite and in [0, 1]")
        k = len(names)
        gt_classes = data["gt_original"] if taxonomy == "original" else mapping[data["gt_original"]]
        true, predicted = data[f"true_{taxonomy}"], data[f"pred_{taxonomy}"]
        accepted = data["scores"] >= threshold
        for size, (lower, upper) in SIZES.items():
            gt_mask = (data["gt_area"] >= lower) & (data["gt_area"] < upper)
            event_mask = (data["event_area"] >= lower) & (data["event_area"] < upper)
            matrix = np.zeros((k + 1, k + 1), dtype=np.int64)
            support = np.bincount(gt_classes[gt_mask], minlength=k)
            matrix[:k, k] = support
            unmatched = event_mask & (true < 0)
            matrix[k, k] = int(unmatched.sum())
            take = event_mask & accepted
            matched = take & (true >= 0)
            np.add.at(matrix, (true[matched], np.full(int(matched.sum()), k)), -1)
            np.add.at(matrix, (true[matched], predicted[matched]), 1)
            background = take & (true < 0)
            matrix[k, k] -= int(background.sum())
            np.add.at(matrix, (np.full(int(background.sum()), k), predicted[background]), 1)
            detected = int((data["gt_covered"] & gt_mask).sum())
            total = int(support.sum())
            metrics = foreground_metrics(matrix)
            matrices.append(dict(taxonomy=taxonomy, size=size, class_names=[*names, "background"],
                counts=matrix, gt_per_class=np.r_[support, int(unmatched.sum())],
                total_GT=total, detected_GT=detected, missed_GT=total - detected,
                accepted_matched_GT=int(matched.sum()), matched_GT_before_threshold=int((event_mask & (true >= 0)).sum()),
                classification_threshold=float(threshold), has_background=True,
                top1_accuracy_pct=metrics["weighted_average_accuracy_pct"], **metrics))
    return matrices


def tune_thresholds(data):
    """Exact optimum over all distinct returned scores; ties prefer higher cutoff.

    Prefix sums avoid repeating IoU matching or rescoring every prediction for
    every cutoff. All equal-score candidates enter together (score >= cutoff).
    """
    if not len(data["gt_original"]):
        raise ValueError("Threshold tuning requires foreground GT in the tuning dataset")
    order = np.argsort(-data["scores"], kind="stable")
    scores = data["scores"][order]
    thresholds = np.unique(np.r_[scores, 0., .2, .5, 1.])[::-1]
    accepted = np.searchsorted(-scores, -thresholds, side="right")
    result = dict(thresholds=thresholds, accepted_predictions=accepted, best_thresholds={}, objectives={})
    mapping = np.asarray(ORIGINAL_TO_MERGED)
    for taxonomy, names in TAXONOMIES.items():
        gt_classes = data["gt_original"] if taxonomy == "original" else mapping[data["gt_original"]]
        support = np.bincount(gt_classes, minlength=len(names))
        true = data[f"true_{taxonomy}"][order]
        predicted = data[f"pred_{taxonomy}"][order]
        sums = np.zeros(len(thresholds), float)
        total_tp = np.zeros(len(thresholds), np.int64)
        for c in range(len(names)):
            n_pred = np.r_[0, np.cumsum(predicted == c, dtype=np.int64)][accepted]
            tp = np.r_[0, np.cumsum((predicted == c) & (true == c), dtype=np.int64)][accepted]
            sums += np.divide(2 * tp, support[c] + n_pred, out=np.zeros(len(thresholds)), where=(support[c] + n_pred) > 0)
            total_tp += tp
        objective = sums / len(names)
        best = int(np.argmax(objective))
        result["best_thresholds"][taxonomy] = float(thresholds[best])
        result["objectives"][taxonomy] = dict(macro_f1=objective, foreground_TP=total_tp, best_index=best,
            best_macro_f1=float(objective[best]), classes_in_macro=len(names))
    return result


def save_tuning(destination, tuning, metadata):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    thresholds = tuning["thresholds"]
    # Evaluate all distinct scores exactly, but keep the displayed CSV manageable.
    selected = set(np.linspace(0, len(thresholds) - 1, min(2001, len(thresholds)), dtype=int))
    selected.update(value["best_index"] for value in tuning["objectives"].values())
    selected.update(int(np.flatnonzero(thresholds == value)[0]) for value in (0., .2, .5, 1.))
    with (destination / "threshold_sweep.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["threshold", "accepted_predictions", "original_macro_f1", "merged_macro_f1"])
        for i in sorted(selected):
            writer.writerow([thresholds[i], tuning["accepted_predictions"][i],
                             tuning["objectives"]["original"]["macro_f1"][i], tuning["objectives"]["merged"]["macro_f1"][i]])
    document = dict(metadata, objective="Mean of per-class foreground F1; background excluded; zero division = 0",
        macro_labels="All 10 original or all 3 merged classes, including absent labels with F1=0",
        best_thresholds=tuning["best_thresholds"],
        tuning_macro_f1={key: value["best_macro_f1"] for key, value in tuning["objectives"].items()},
        exact_thresholds_evaluated=len(thresholds), curve_export="At most 2001 sampled thresholds plus optima and 0, 0.2, 0.5, 1",
        selection="Maximum foreground macro-F1; exact ties prefer the highest threshold")
    (destination / "best_thresholds.json").write_text(json.dumps(document, indent=2), encoding="utf-8")
    return document
