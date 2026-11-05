"""Fixed-threshold detection metrics and explicitly defined ROC/FROC curves."""
import numpy as np

METRIC_IOU = 0.5
METRIC_CONFIDENCE = 0.5


def valid_matches(matches):
    """Use IoU 0.5 assignments, excluding ignored regions and excluded GT."""
    columns = np.flatnonzero(np.isclose(matches["iou_thresholds"], METRIC_IOU))
    if len(columns) != 1:
        raise ValueError("Expected exactly one IoU 0.5 matching column")
    column = int(columns[0])
    valid = ~matches["ignored"][:, column]
    return matches["scores"][valid], matches["tp"][valid, column]


def fixed_threshold_metrics(matches):
    scores, positive = valid_matches(matches)
    selected = scores >= METRIC_CONFIDENCE
    tp = int(positive[selected].sum())
    fp = int(selected.sum()) - tp
    fn = int(matches["total_gt"]) - tp
    return {
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "accuracy": tp / (tp + fp + fn) if tp + fp + fn else None,
        "TP": tp, "FP": fp, "FN": fn, "GT": int(matches["total_gt"]),
        "metric_iou": METRIC_IOU, "metric_confidence": METRIC_CONFIDENCE,
    }


def detection_curves(matches):
    """Sweep confidence at IoU 0.5 using stable, confidence-ranked assignments.

    Candidate ROC labels each nonignored returned prediction TP or FP at the
    lowest available confidence. It measures ranking of returned boxes only:
    its TPR is TP(threshold)/TP(all), not dataset recall. Unreturned objects
    are absent from that ROC. FROC uses TP(threshold)/GT and FP/image instead.
    Tied scores enter together. No artificial endpoint is added for missing GT.
    """
    scores, positive = valid_matches(matches)
    order = np.argsort(-scores, kind="stable")
    scores, positive = scores[order], positive[order]
    ends = np.r_[np.flatnonzero(np.diff(scores) != 0), len(scores) - 1] if len(scores) else np.empty(0, int)
    tp = np.r_[0, np.cumsum(positive, dtype=np.int64)[ends]]
    fp = np.r_[0, np.cumsum(~positive, dtype=np.int64)[ends]]
    # None represents +infinity in JSON and an empty threshold cell in CSV.
    thresholds = [None] + scores[ends].tolist()
    positives, negatives = int(positive.sum()), int((~positive).sum())
    tpr = tp / positives if positives else None
    fpr = fp / negatives if negatives else None
    recall = tp / matches["total_gt"] if matches["total_gt"] else None
    fppi = fp / matches["image_count"] if matches["image_count"] else None
    if tpr is not None and fpr is not None:
        integrate = getattr(np, "trapezoid", None) or np.trapz
        auc = float(integrate(tpr, fpr))
    else:
        auc = None
    rows = [{"confidence_threshold": threshold, "TP": int(tp[i]), "FP": int(fp[i]),
             "candidate_TPR": float(tpr[i]) if tpr is not None else None,
             "candidate_FPR": float(fpr[i]) if fpr is not None else None,
             "detection_recall": float(recall[i]) if recall is not None else None,
             "false_positives_per_image": float(fppi[i]) if fppi is not None else None}
            for i, threshold in enumerate(thresholds)]
    return {
        "iou_threshold": METRIC_IOU,
        "candidate_roc_auc": auc,
        "candidate_roc_status": "defined" if auc is not None else "undefined: requires both TP and FP candidates",
        "candidate_roc_definition": "TPR=TP(threshold)/TP(all returned); FPR=FP(threshold)/FP(all returned); excludes undetected GT",
        "froc_definition": "recall=TP(threshold)/GT; horizontal axis=FP(threshold)/annotated images",
        "candidate_positives": positives, "candidate_negatives": negatives,
        "GT": int(matches["total_gt"]), "image_count": int(matches["image_count"]),
        "points": rows,
    }


def save_curve_plots(curves, output_dir):
    """Save overall candidate ROC and FROC without opening GUI windows."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    points = curves["points"]
    for kind in ("roc", "froc"):
        figure = Figure(figsize=(7, 5), constrained_layout=True)
        FigureCanvasAgg(figure)
        axis = figure.subplots()
        if kind == "roc":
            axis.set(title="Overall candidate ROC at IoU 0.5 (returned boxes only)",
                     xlabel="False positive rate among FP candidates",
                     ylabel="True positive rate among TP candidates", xlim=(0, 1), ylim=(0, 1.02))
            if curves["candidate_roc_auc"] is not None:
                axis.plot([p["candidate_FPR"] for p in points], [p["candidate_TPR"] for p in points],
                          label=f"Candidate AUC = {curves['candidate_roc_auc']:.4f}")
                axis.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
                axis.legend(loc="lower right")
            else:
                axis.text(0.5, 0.5, "ROC undefined: requires both\nTP and FP candidates",
                          ha="center", va="center", transform=axis.transAxes)
        else:
            axis.set(title="Overall FROC at IoU 0.5", xlabel="False positives per annotated image",
                     ylabel="Detection recall (TP / all eligible GT)", ylim=(0, 1.02))
            if curves["GT"] and curves["image_count"]:
                axis.plot([p["false_positives_per_image"] for p in points],
                          [p["detection_recall"] for p in points])
            else:
                axis.text(0.5, 0.5, "FROC undefined: no eligible ground truth",
                          ha="center", va="center", transform=axis.transAxes)
        axis.grid(alpha=0.3)
        figure.savefig(output_dir / f"overall_{kind}_iou50.png", dpi=180)
        figure.savefig(output_dir / f"overall_{kind}_iou50.svg")
