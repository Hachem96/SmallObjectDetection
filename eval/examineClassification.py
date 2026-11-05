"""Localization-conditioned VisDrone classification failure diagnostics.

Run from any directory; CLI options mirror eval_yolo26_visDrone.py.
"""
import argparse
import csv
import itertools
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from eval.detection_metrics import overlap_matrices
from common.evaluation_dimensions import add_inference_dimension_arguments, resolve_inference_dimensions
from common.visdrone_definitions import CLASS_NAMES, MERGED_CLASS_NAMES, ORIGINAL_TO_MERGED, SIZE_RANGES

EVENTS = (
    "classification_failed", "wrong_label", "target_above_threshold_not_top1",
    "target_top1_below_threshold", "target_rank2", "target_rank2_below_threshold",
    "target_rank_gt2", "classification_correct",
)


def validate_prediction(pred, image_id):
    n = len(pred["scores"])
    shapes = {"boxes": (n, 4), "scores": (n,), "classes": (n,), "class_scores": (n, 10)}
    for key, shape in shapes.items():
        if key not in pred or np.shape(pred[key]) != shape or not np.isfinite(pred[key]).all():
            raise ValueError(f"{image_id}: invalid/missing {key}; full-score inference is required")
    vectors = np.asarray(pred["class_scores"])
    labels = np.asarray(pred["classes"])
    if (not np.isin(labels, np.arange(10)).all() or (vectors < 0).any() or (vectors > 1).any()
            or (np.asarray(pred["boxes"])[:, 2:] <= np.asarray(pred["boxes"])[:, :2]).any()):
        raise ValueError(f"{image_id}: invalid classes, scores or boxes")
    if not np.allclose(vectors[np.arange(n), labels.astype(int)], pred["scores"], atol=1e-5):
        raise ValueError(f"{image_id}: selected confidence and score vector are misaligned")


def merged_scores(scores):
    return np.stack([scores[..., np.asarray(ORIGINAL_TO_MERGED) == c].max(axis=-1)
                     for c in range(len(MERGED_CLASS_NAMES))], axis=-1)


def classify(scores, target, threshold):
    # Stable ordinal ranks: tied scores prefer the lower definition class ID.
    order = np.argsort(-np.asarray(scores), kind="stable")
    rank = int(np.flatnonzero(order == target)[0]) + 1
    target_score = float(scores[target])
    wrong = rank != 1
    failed = wrong or target_score < threshold
    return dict(target_score=target_score, target_rank=rank, top_class_id=int(order[0]),
                top_score=float(scores[order[0]]), classification_failed=failed,
                wrong_label=wrong, target_above_threshold_not_top1=wrong and target_score > threshold,
                target_top1_below_threshold=rank == 1 and target_score < threshold,
                target_rank2=rank == 2, target_rank2_below_threshold=rank == 2 and target_score < threshold,
                target_rank_gt2=rank > 2, classification_correct=not failed)


def examine(predictions, ground_truth, threshold=.5):
    """Detect each GT independently by any IoU >= .5, without class labels.

    Among boxes with IoU >= .5, use the highest-IoU box's full vector;
    break IoU ties by higher confidence, then prediction index. A prediction may
    localize several overlapping GT.
    """
    records = []
    for image_id, gt in ground_truth.items():
        if image_id not in predictions:
            raise ValueError(f"Missing predictions for {image_id}")
        pred = predictions[image_id]
        validate_prediction(pred, image_id)
        boxes = np.asarray(gt["boxes"]).reshape(-1, 4)
        eligible = np.asarray(gt.get("crop_eligible", np.ones(len(boxes), bool)))
        indices = np.flatnonzero(eligible)
        matches = {}
        ious, _ = overlap_matrices(pred["boxes"], boxes[indices])
        overlap_counts = (ious >= .5).sum(axis=0)
        confidence_order = np.argsort(-np.asarray(pred["scores"]), kind="stable")
        for local in range(len(indices)):
            candidates = confidence_order[ious[confidence_order, local] > .5]
            if len(candidates):
                matches[local] = int(candidates[np.argmax(ious[candidates, local])])
        for key, levels in (("occlusion", (0, 1, 2)), ("truncation", (0, 1))):
            if len(gt[key]) != len(boxes) or not np.isin(gt[key], levels).all():
                raise ValueError(f"{image_id}: invalid {key} annotations")
        for local, g in enumerate(indices):
            box = boxes[g]
            original = int(gt["classes"][g])
            common = dict(image_id=image_id, gt_index=int(g), original_class=CLASS_NAMES[original],
                          area=float((box[2] - box[0]) * (box[3] - box[1])),
                          occlusion=int(gt["occlusion"][g]), truncation=int(gt["truncation"][g]),
                          out_of_view="unavailable", detected=local in matches,
                          overlapping_prediction_count=int(overlap_counts[local]))
            for taxonomy, names, target in (("original", CLASS_NAMES, original),
                                           ("merged", MERGED_CLASS_NAMES, ORIGINAL_TO_MERGED[original])):
                record = dict(common, taxonomy=taxonomy, semantic_class=names[target])
                if local in matches:
                    p = matches[local]
                    vector = pred["class_scores"][p]
                    vector = merged_scores(vector) if taxonomy == "merged" else vector
                    details = classify(vector, target, threshold)
                    record.update(prediction_index=p, iou=float(ious[p, local]),
                                  selected_original_class=CLASS_NAMES[int(pred["classes"][p])],
                                  top_class=names[details["top_class_id"]], **details)
                records.append(record)
    return records


def summarize(records, threshold=.5):
    rows = []
    for taxonomy, names in (("original", CLASS_NAMES), ("merged", MERGED_CLASS_NAMES)):
        subset = [r for r in records if r["taxonomy"] == taxonomy]
        data = {key: np.asarray([r.get(key, False) for r in subset])
                for key in ("semantic_class", "area", "occlusion", "truncation", "detected", *EVENTS)}
        for name, (size, (lo, hi)), occ, trunc in itertools.product(
                ["all", *names], {"all": (0, float("inf")), **SIZE_RANGES}.items(),
                ("all", 0, 1, 2), ("all", 0, 1)):
            mask = (data["area"] >= lo) & (data["area"] < hi)
            if name != "all":
                mask &= data["semantic_class"] == name
            if occ != "all":
                mask &= data["occlusion"] == occ
            if trunc != "all":
                mask &= data["truncation"] == trunc
            detected = mask & data["detected"].astype(bool)
            count, localized = int(mask.sum()), int(detected.sum())
            failed = int(data["classification_failed"][detected].sum())
            top1_correct = localized - int(data["wrong_label"][detected].sum())
            confidence_rejected = int(data["target_top1_below_threshold"][detected].sum())
            row = dict(taxonomy=taxonomy, semantic_class=name, size=size, occlusion=occ,
                       truncation=trunc, out_of_view="unavailable", GT=count,
                       detected_GT=localized, missed_GT=count - localized,
                       failure_percentage_denominator=failed,
                       classification_rate_denominator=localized,
                       top1_correct_count=top1_correct,
                       top1_accuracy_pct=100 * top1_correct / localized if localized else None,
                       confidence_rejection_pct_of_detected=100 * confidence_rejected / localized if localized else None,
                       detection_pct=100 * localized / count if count else None,
                       metric_iou=.5, iou_comparison=">", classification_threshold=threshold)
            for event in EVENTS:
                event_count = int(data[event][detected].sum())
                row[event + "_count"] = event_count
                denominator = localized if event in ("classification_failed", "classification_correct") else failed
                row[event + "_pct"] = 100 * event_count / denominator if denominator else None
            rows.append(row)
    return rows


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--output", default=str(Path(__file__).resolve().parents[2] / "evaluation_results"))
    parser.add_argument("--configuration", nargs="+", choices=["standard", "sahi"], default=["standard", "sahi"])
    add_inference_dimension_arguments(parser)
    parser.add_argument("--min-visible-fraction", type=float, default=.5)
    parser.add_argument("--conf", type=float, default=.001)
    parser.add_argument("--iou", type=float, default=.5)
    parser.add_argument("--merge-iou", type=float, default=.5)
    parser.add_argument("--device", default=None)
    parser.add_argument("--classification-conf", type=float, default=.5)
    parser.add_argument("--reuse-predictions", action="store_true",
                        help="Reuse this script's full-score predictions.npy; ordinary evaluator caches lack class vectors")
    return parser


def run(args, model_path, configuration):
    import cv2
    from eval import eval_yolo26_visDrone as evaluator
    from eval.full_scores import make_model, predict

    destination = Path(args.output) / Path(model_path).stem / configuration / "examineClassification"
    destination.mkdir(parents=True, exist_ok=True)
    signature = dict(model=str(Path(model_path).resolve()), images=str(Path(args.images).resolve()),
                     annotations=str(Path(args.annotations).resolve()), configuration=configuration,
                     crop_size=list(args.crop_size), imgsz=args.imgsz if isinstance(args.imgsz, int) else list(args.imgsz),
                     overlap=args.overlap, conf=args.conf, iou=args.iou, merge_iou=args.merge_iou,
                     min_visible_fraction=args.min_visible_fraction, class_names=CLASS_NAMES, schema=1)
    checkpoint = Path(model_path)
    if checkpoint.is_file():
        signature["checkpoint_size"] = checkpoint.stat().st_size
        signature["checkpoint_mtime_ns"] = checkpoint.stat().st_mtime_ns
    gt = evaluator.load_visdrone_ground_truth(args.annotations, args.images)
    if not gt:
        raise ValueError("No VisDrone ground truth loaded")
    if configuration == "sahi":
        gt = {key: evaluator.prepare_tiled_ground_truth(value, value["width"], value["height"],
              args.crop_size, args.overlap, args.min_visible_fraction)[0] for key, value in gt.items()}
    cache = destination / "predictions.npy"
    metadata_path = destination / "inference.json"
    if args.reuse_predictions:
        if not metadata_path.exists() or json.loads(metadata_path.read_text()) != signature:
            raise ValueError("Full-score cache metadata missing or inference settings differ; rerun without --reuse-predictions")
        # Pickled NumPy caches must be trusted, just as in the original evaluator.
        predictions = np.load(cache, allow_pickle=True).item()
    else:
        model, predictor = make_model(model_path)
        predictions = {}
        for index, image_id in enumerate(gt, 1):
            candidates = sorted(Path(args.images).glob(image_id + ".*"))
            image_path = Path(args.images) / (image_id + ".jpg")
            image_path = image_path if image_path.exists() else candidates[0]
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Cannot read {image_path}")
            predictions[image_id] = predict(model, predictor, image, args, configuration, evaluator)
            validate_prediction(predictions[image_id], image_id)
            if index % 25 == 0 or index == len(gt):
                print(f"[{Path(model_path).stem}/{configuration}] {index}/{len(gt)} images", flush=True)
        np.save(cache, predictions, allow_pickle=True)
        metadata_path.write_text(json.dumps(signature, indent=2), encoding="utf-8")
    records = examine(predictions, gt, args.classification_conf)
    rows = summarize(records, args.classification_conf)
    write_csv(destination / "classification_summary.csv", rows)
    write_csv(destination / "classification_objects.csv", records)
    rules = dict(inference=signature, classification_threshold=args.classification_conf,
                 matching="Each eligible GT independently detected if any saved box has IoU >= 0.5, regardless of label/confidence; each GT counted once; boxes may be reused across GT",
                 classification_box="Among boxes with IoU >= 0.5, highest IoU; ties prefer higher confidence, then lower prediction index; use its full score vector without averaging; same box for both taxonomies",
                 percentages="0..100; failure-category percentages use classification_failed_count (detected GT with rank != 1 or target score below threshold); null if no failures. classification_failed_pct and classification_correct_pct use detected_GT; detection_pct uses GT. Explicit denominator columns are included.",
                 attributes="Original GT area, occlusion and truncation; crop eligibility as evaluator; out_of_view unavailable in VisDrone",
                 ranks="Descending full class score, ties prefer lower definition class ID; classification uses vector top-1",
                 merged_score="Maximum score among member classes; rerank three scores; reuse original localization assignments",
                 failure="Target rank != 1 or target score < classification threshold; equality passes threshold",
                 semantic_vs_confidence="top1_accuracy_pct measures correct semantic rank independent of cutoff; confidence_rejection_pct_of_detected measures correct top1 rejected by cutoff; both use detected_GT",
                 overlapping_events="target_top1_below_threshold_pct + target_rank2_pct + target_rank_gt2_pct = 100 when failures exist; other diagnostics overlap (rank2_below_threshold is a subset of rank2)",
                 confidence_scope="Returned detections only; --conf, top-300 and suppression limit localization coverage")
    (destination / "classification_summary.json").write_text(
        json.dumps(dict(definitions=rules, rows=rows), indent=2, allow_nan=False), encoding="utf-8")
    for row in rows:
        if row["semantic_class"] != "all" and row["size"] == row["occlusion"] == row["truncation"] == "all":
            print(f"{row['taxonomy']}/{row['semantic_class']}: GT={row['GT']}, detected={row['detected_GT']}, "
                  f"classification failed={row['classification_failed_pct']}%", flush=True)
    print(f"Saved diagnostics to {destination}", flush=True)


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        resolve_inference_dimensions(args)
        for name in ("min_visible_fraction", "classification_conf", "iou", "merge_iou"):
            if not 0 <= getattr(args, name) <= 1:
                raise ValueError(f"--{name.replace('_', '-')} must be in [0, 1]")
        if not 0 <= args.conf <= args.classification_conf:
            raise ValueError("--conf must be between 0 and --classification-conf; use a low inference floor")
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    for model in args.models:
        for configuration in args.configuration:
            run(args, model, configuration)


if __name__ == "__main__":
    main()
