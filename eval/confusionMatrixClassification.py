"""VisDrone detected-GT and all-box/background matrices with macro-F1 tuning.

Example, from the project root in WSL:
  python improveClassification/confusionMatrixClassification.py \
    --model /path/to/best.pt --iou-threshold 0.5 --device 0
"""
import argparse
from copy import copy
import csv
from html import escape
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from eval.detection_metrics import overlap_matrices
from common.evaluation_dimensions import add_inference_dimension_arguments, resolve_inference_dimensions
from eval.examineClassification import merged_scores, validate_prediction
from eval.prediction_merging import merge_overlapping_predictions
from common.visdrone_definitions import CLASS_NAMES, MERGED_CLASS_NAMES, ORIGINAL_TO_MERGED, SIZE_RANGES

GROUPS = {"overall": (0., float("inf")),
          **SIZE_RANGES}
STYLE = """
body{font:15px system-ui,sans-serif;margin:32px;color:#20252c;background:#fafafa}
section{margin:32px 0}.scroll{overflow:auto}table{border-collapse:collapse;background:white}
th,td{border:1px solid #d4d8dd;padding:10px;text-align:right;white-space:nowrap}
th{background:#edf0f4}tbody th{text-align:left}small{display:block;color:#4b5563;font-size:11px}
a{color:#175caf}nav a{display:inline-block;margin:5px 12px 5px 0}.notes{max-width:1050px;line-height:1.6}
"""


def calculate_matrices(predictions, ground_truth, iou_threshold=.5):
    if not np.isfinite(iou_threshold) or not 0 <= iou_threshold <= 1:
        raise ValueError("IoU threshold must be finite and in [0, 1]")
    matrices = {}
    for taxonomy, names in (("original", CLASS_NAMES), ("merged", MERGED_CLASS_NAMES)):
        for size in GROUPS:
            matrices[taxonomy, size] = dict(taxonomy=taxonomy, size=size, class_names=names,
                counts=np.zeros((len(names), len(names)), dtype=np.int64),
                gt_per_class=np.zeros(len(names), dtype=np.int64))
    for image_id, gt in ground_truth.items():
        if image_id not in predictions:
            raise ValueError(f"Missing predictions for {image_id}")
        pred, _ = merge_overlapping_predictions(predictions[image_id], iou_threshold)
        boxes = np.asarray(gt["boxes"]).reshape(-1, 4)
        classes = np.asarray(gt["classes"], dtype=int)
        eligible = np.asarray(gt.get("crop_eligible", np.ones(len(boxes), bool)), dtype=bool)
        indices = np.flatnonzero(eligible)
        ious, _ = overlap_matrices(pred["boxes"], boxes[indices])
        order = np.argsort(-pred["scores"], kind="stable")
        for local, g in enumerate(indices):
            area = float(np.maximum(boxes[g, 2:] - boxes[g, :2], 0).prod())
            candidates = order[ious[order, local] > iou_threshold]
            selected = int(candidates[np.argmax(ious[candidates, local])]) if len(candidates) else None
            original_true = int(classes[g])
            labels = {"original": original_true, "merged": ORIGINAL_TO_MERGED[original_true]}
            winners = {}
            if selected is not None:
                vector = pred["class_scores"][selected]
                winners = {"original": int(np.argmax(vector)),
                           "merged": int(np.argmax(merged_scores(vector)))}
            for taxonomy in labels:
                true = labels[taxonomy]
                for size, (lower, upper) in GROUPS.items():
                    if lower <= area < upper:
                        matrix = matrices[taxonomy, size]
                        matrix["gt_per_class"][true] += 1
                        if selected is not None:
                            matrix["counts"][true, winners[taxonomy]] += 1
    output = []
    for matrix in matrices.values():
        counts = matrix["counts"]
        total = int(matrix["gt_per_class"].sum())
        detected = int(counts.sum())
        accuracy = 100 * int(counts.trace()) / detected if detected else None
        output.append(dict(matrix, total_GT=total, detected_GT=detected, missed_GT=total - detected,
            top1_accuracy_pct=accuracy, weighted_average_accuracy_pct=accuracy))
    return output


def page(title, content):
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{escape(title)}</title><style>{STYLE}</style></head><body>{content}</body></html>')


def detection_title(matrix, iou_threshold):
    total = matrix["total_GT"]
    percentage = f"{100 * matrix['detected_GT'] / total:.2f}%" if total else "undefined"
    return (f"Detected objects (IoU >= {iou_threshold:g}) / total GT: "
            f"{matrix['detected_GT']:,} / {total:,} ({percentage})")


def render_matrix(matrix, iou_threshold):
    names, counts = matrix["class_names"], matrix["counts"]
    taxonomy, size = matrix["taxonomy"], matrix["size"]
    weighted = matrix["weighted_average_accuracy_pct"]
    accuracy = f'{weighted:.2f}%' if weighted is not None else "undefined (no detected GT)"
    background = matrix.get("has_background", False)
    condition = "highest-score class; no classification confidence cutoff"
    extra = f"Top-1 accuracy among detected GT: {accuracy}. "
    if background:
        threshold = matrix["classification_threshold"]
        condition = f"max class score &gt;= {threshold:.8g}; lower scores predict background"
        extra = (f"Foreground macro-F1: {matrix['macro_f1']:.2%}; "
                 f"accepted one-to-one matches / GT: {matrix['accepted_matched_GT']:,}/{matrix['total_GT']:,}. "
                 "Weighted average accuracy uses foreground GT support, including misses. ")
    title = (f"{taxonomy.title()} classes — {size} — "
             f"{detection_title(matrix, iou_threshold)} — "
             f"Weighted average accuracy: {accuracy}")
    filename = f"confusion_matrix_{taxonomy}_{size}.csv"
    table = ['<table><thead><tr><th>True \\ Predicted</th>']
    table += [f'<th scope="col">{escape(name)}</th>' for name in names]
    support_label = "Accepted / support" if background else "Detected / GT"
    table.append(f'<th scope="col">{support_label}</th></tr></thead><tbody>')
    for i, name in enumerate(names):
        row_total = int(counts[i].sum())
        table.append(f'<tr><th scope="row">{escape(name)}</th>')
        for j in range(len(names)):
            count = int(counts[i, j])
            fraction = count / row_total if row_total else 0.
            color = "34,139,84" if i == j else "205,85,55"
            table.append(f'<td style="background:rgba({color},{fraction * .65:.3f})">'
                         f'{count:,}<small>{fraction:.1%}</small></td>')
        accepted = row_total - int(counts[i, -1]) if background else row_total
        table.append(f'<td>{accepted:,} / {int(matrix["gt_per_class"][i]):,}</td></tr>')
    table.append('</tbody></table>')
    return (f'<section id="{taxonomy}-{size}"><h2>{escape(title)}</h2>'
            f'<p>IoU &gt;= {iou_threshold:g}; {condition}. '
            + extra +
            f'<a href="{filename}">Download count matrix CSV</a></p>'
            '<div class="scroll">' + ''.join(table) + '</div></section>')


def save_reports(destination, matrices, metadata):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    title = f"{metadata['model_name']} — SAHI classification confusion matrices"
    notes = ('<div class="notes"><p>Rows = ground-truth class; columns = predicted class. '
        'Cells show counts and percentages among detected GT of that true class. '
        'Green diagonal = correct class. Missed GT and unmatched predictions are excluded from the matrices; '
        'misses remain in the detected / total GT counts. Each GT counts once; one box may cover several GT.</p>'
        '<p>Among boxes at or above the matching IoU threshold, select the highest IoU, '
        'then classify by the maximum full class score. IoU ties prefer higher confidence, then lower prediction index; '
        'class-score ties prefer lower class ID. Merged scores use the maximum member-class score. '
        'GT area is measured in original-image pixels: small &lt; 256, medium [256, 1024), large [1024, 4096), X_large &ge; 4096. '
        'GT totals follow the evaluator’s ignored-region and crop-eligibility rules.</p>'
        '<p>Before evaluation, within-class duplicate merging retains the highest-confidence box '
        'and its full score vector when predicted-box IoU exceeds the matching IoU threshold.</p>'
        '<p>Weighted average accuracy weights each class’s accuracy by its detected-GT count: '
        'sum(class accuracy × detected class count) / all detected GT. This equals the '
        'diagonal count / matrix count and excludes missed GT. Empty classes have zero weight.</p>'
        f'<p>Classification cutoff: none. Inference candidate floor: {metadata["inference"]["conf"]:g}; '
        'the existing detector top-300-per-tile selection and suppression remain in effect.</p></div>')
    if metadata.get("report_kind") == "all_boxes":
        notes = ('<div class="notes"><p>Rows = true class; columns = predicted class. '
            'Predictions are first merged within each predicted class when pairwise IoU exceeds the matching threshold: '
            'keep the highest maximum-class-score box and its full vector. Suppressed duplicates are excluded, not counted as FP. '
            'Every retained nonignored prediction participates. Maximum class score determines label and acceptance. '
            'Matching is class-agnostic, confidence-ordered and one-to-one with IoU at or above the matching threshold. '
            'Background column = rejected or missed GT; background row = retained unmatched predictions. '
            'Background/background counts rejected unmatched candidates, not background pixels.</p>'
            '<p>Cells contain counts and row percentages. Foreground macro-F1 averages all foreground classes equally '
            '(zero division = 0), excluding background. Weighted average accuracy = correctly classified accepted GT '
            '/ all foreground GT. Background/background is excluded from both metrics.</p>'
            '<p>Detected/total GT in titles is geometric any-box coverage before the classification cutoff; '
            'accepted one-to-one matches are reported separately. Size follows GT area for matched/missed objects '
            'and predicted area for unmatched boxes. Assignments are never remade separately by size. '
            'Merged semantic classes use maximum member scores; both taxonomies use the same deduplicated boxes.</p>'
            f'<p>Threshold source: {escape(str(metadata.get("threshold_source", "none")))}. '
            f'Inference candidate floor: {metadata["inference"]["conf"]:g}; top-k and suppression still apply.</p></div>')
    sections, links, documents = [], [], []
    for matrix in matrices:
        matrix["detection_recall_pct"] = (100 * matrix["detected_GT"] / matrix["total_GT"]
                                          if matrix["total_GT"] else None)
        # Also support regenerating HTML directly from an older saved matrix JSON.
        counts = matrix["counts"]
        if matrix.get("has_background", False):
            denominator, correct = int(counts[:-1].sum()), int(np.diag(counts)[:-1].sum())
        else:
            denominator, correct = int(counts.sum()), int(counts.trace())
        matrix["weighted_average_accuracy_pct"] = 100 * correct / denominator if denominator else None
        stem = f"confusion_matrix_{matrix['taxonomy']}_{matrix['size']}"
        section = render_matrix(matrix, metadata["iou_threshold"])
        links.append(f'<a href="#{matrix["taxonomy"]}-{matrix["size"]}">{matrix["taxonomy"]} / {matrix["size"]}</a>')
        with (destination / (stem + ".csv")).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["true_class / predicted_class", *matrix["class_names"]])
            for name, row in zip(matrix["class_names"], matrix["counts"]):
                writer.writerow([name, *map(int, row)])
        accuracy = matrix["weighted_average_accuracy_pct"]
        short_accuracy = f"{accuracy:.2f}%" if accuracy is not None else "undefined"
        individual_title = (f"{metadata['model_name']} — {matrix['taxonomy']} / {matrix['size']} — "
                            f"{detection_title(matrix, metadata['iou_threshold'])} — "
                            f"Weighted average accuracy: {short_accuracy}")
        (destination / (stem + ".html")).write_text(page(individual_title,
            f'<h1>{escape(title)}</h1><a href="confusion_matrices.html">All matrices</a>' + notes + section), encoding="utf-8")
        sections.append(section)
        documents.append({key: value.tolist() if isinstance(value, np.ndarray) else value
                          for key, value in matrix.items()})
    (destination / "confusion_matrices.html").write_text(page(title,
        f'<h1>{escape(title)}</h1>' + notes + '<nav>' + ' '.join(links) + '</nav>' + ''.join(sections)), encoding="utf-8")
    (destination / "confusion_matrices.json").write_text(
        json.dumps(dict(definitions=metadata, matrices=documents), indent=2, allow_nan=False), encoding="utf-8")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", "--checkpoint", required=True, help="Ten-class VisDrone .pt checkpoint")
    parser.add_argument("--iou-threshold", type=float, default=.5, help="Strict prediction/GT matching IoU threshold")
    dataset = ROOT.parent / "visDrone" / "VisDrone2019-DET-test-dev"
    parser.add_argument("--images", default=str(dataset / "images"))
    parser.add_argument("--annotations", default=str(dataset / "annotations"))
    tuning_dataset = ROOT.parent / "visDrone" / "VisDrone2019-DET-val"
    parser.add_argument("--tuning-images", default=str(tuning_dataset / "images"), help="Held-out threshold-tuning images (default VisDrone val)")
    parser.add_argument("--tuning-annotations", default=str(tuning_dataset / "annotations"), help="Original tuning annotations")
    parser.add_argument("--output", default=str(ROOT.parent / "evaluation_results"))
    add_inference_dimension_arguments(parser)
    parser.set_defaults(config=str(ROOT / "fineTuning" / "finetune_config.yaml"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--prediction-conf", dest="conf", type=float, default=.001,
                        help="Inference candidate floor only; all-box classification cutoffs are tuned separately")
    parser.add_argument("--nms-iou", dest="iou", type=float, default=.5)
    parser.add_argument("--merge-iou", type=float, default=.5)
    parser.add_argument("--min-visible-fraction", type=float, default=.5)
    parser.add_argument("--refresh-predictions", action="store_true", help="Run fresh inference instead of reusing a compatible cache")
    return parser


def inference_signature(args):
    checkpoint = Path(args.model)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    stat = checkpoint.stat()
    return dict(model=str(checkpoint.resolve()), images=str(Path(args.images).resolve()),
        annotations=str(Path(args.annotations).resolve()), configuration="sahi",
        crop_size=list(args.crop_size), imgsz=args.imgsz if isinstance(args.imgsz, int) else list(args.imgsz),
        overlap=args.overlap, conf=args.conf, iou=args.iou, merge_iou=args.merge_iou,
        min_visible_fraction=args.min_visible_fraction, class_names=CLASS_NAMES, schema=1,
        checkpoint_size=stat.st_size, checkpoint_mtime_ns=stat.st_mtime_ns)


def load_predictions(args, destination, cache_candidates=()):
    import cv2
    from eval import eval_yolo26_visDrone as evaluator
    from eval.full_scores import make_model, predict

    signature = inference_signature(args)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    predictions, cache_source = None, None
    if not args.refresh_predictions:
        for candidate in dict.fromkeys((destination, *cache_candidates)):
            manifest, cache = candidate / "inference.json", candidate / "predictions.npy"
            if manifest.is_file() and cache.is_file() and json.loads(manifest.read_text()) == signature:
                predictions = np.load(cache, allow_pickle=True).item()
                cache_source = str(cache.resolve())
                print(f"Reusing trusted full-score cache: {cache}", flush=True)
                break
    gt = evaluator.load_visdrone_ground_truth(args.annotations, args.images)
    if not gt:
        raise ValueError("No original VisDrone annotations/images loaded")
    gt = {key: evaluator.prepare_tiled_ground_truth(value, value["width"], value["height"],
            args.crop_size, args.overlap, args.min_visible_fraction)[0] for key, value in gt.items()}
    if predictions is None:
        model, predictor = make_model(args.model)
        predictions = {}
        for index, image_id in enumerate(gt, 1):
            image_path = Path(args.images) / (image_id + ".jpg")
            if not image_path.exists():
                image_path = next(iter(sorted(Path(args.images).glob(image_id + ".*"))))
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Cannot read {image_path}")
            predictions[image_id] = predict(model, predictor, image, args, "sahi", evaluator)
            validate_prediction(predictions[image_id], image_id)
            if index % 25 == 0 or index == len(gt):
                print(f"[SAHI] {index}/{len(gt)}", flush=True)
        np.save(destination / "predictions.npy", predictions, allow_pickle=True)
        (destination / "inference.json").write_text(json.dumps(signature, indent=2), encoding="utf-8")
        cache_source = str((destination / "predictions.npy").resolve())
    return predictions, gt, signature, cache_source


def run(args):
    from eval.classification_thresholds import (
        all_box_matrices, prepare_events, save_tuning, tune_thresholds,
    )
    for path in (args.images, args.annotations, args.tuning_images, args.tuning_annotations):
        if not Path(path).is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {path}")
    model_dir = Path(args.output) / Path(args.model).stem / "sahi"
    destination = model_dir / "classification_results"
    predictions, gt, signature, cache_source = load_predictions(
        args, destination, (model_dir / "examineClassification",))
    evaluation_events = prepare_events(predictions, gt, args.iou_threshold)
    matrices = calculate_matrices(predictions, gt, args.iou_threshold)
    metadata = dict(model_name=Path(args.model).stem, inference=signature, iou_threshold=args.iou_threshold,
        classification_confidence_threshold=None, cache_source=cache_source,
        matching="Independent GT coverage after duplicate merging; select highest-IoU box with IoU >= threshold; ties by higher confidence, then lower prediction index",
        classification="Maximum class score, no acceptance cutoff; stable lower-class-ID ties",
        merged_score="Maximum member score per merged class; same selected box as original taxonomy",
        duplicate_merging="Within-class greedy merging before matching: predicted IoU > matching threshold; retain highest maximum-class-score box and its vector; ties by original index",
        suppressed_duplicates=evaluation_events["suppressed_duplicates"],
        raw_predictions=evaluation_events["raw_predictions"],
        predictions_after_merging=evaluation_events["predictions_after_merging"],
        population="Detected eligible GT only; missed GT included in total_GT titles, not in matrix cells",
        raw_GT=sum(len(value["boxes"]) for value in gt.values()),
        crop_excluded_GT=sum(int((~value["crop_eligible"]).sum()) for value in gt.values()))
    performance = destination / "classification_performance"
    all_boxes = destination / "classification_allBoxes_performances"
    save_reports(performance, matrices, metadata)
    for matrix in matrices:
        print(f"{matrix['taxonomy']}/{matrix['size']}: {matrix['detected_GT']}/{matrix['total_GT']} detected GT", flush=True)
    same_dataset = (Path(args.images).resolve() == Path(args.tuning_images).resolve()
                    and Path(args.annotations).resolve() == Path(args.tuning_annotations).resolve())
    if same_dataset:
        tuning_events, tuning_signature, tuning_cache = evaluation_events, signature, cache_source
        print("Tuning and reporting use the same dataset; optimized scores are tuning-set estimates.", flush=True)
    else:
        tuning_args = copy(args)
        tuning_args.images, tuning_args.annotations = args.tuning_images, args.tuning_annotations
        tuning_predictions, tuning_gt, tuning_signature, tuning_cache = load_predictions(
            tuning_args, all_boxes / "tuning_cache", (destination, model_dir / "examineClassification"))
        tuning_events = prepare_events(tuning_predictions, tuning_gt, args.iou_threshold)
    tuning = tune_thresholds(tuning_events)
    tuning_metadata = dict(tuning_inference=tuning_signature, tuning_cache_source=tuning_cache,
        reporting_inference=signature, same_tuning_and_reporting_dataset=same_dataset,
        iou_threshold=args.iou_threshold, threshold_scope="One overall threshold per taxonomy, applied to all sizes",
        matching="One-to-one greedy descending maximum class score; IoU >= threshold; labels ignored",
        ignored_predictions_tuning=tuning_events["ignored_predictions"],
        ignored_predictions_reporting=evaluation_events["ignored_predictions"],
        duplicate_merging=metadata["duplicate_merging"],
        suppressed_duplicates_tuning=tuning_events["suppressed_duplicates"],
        suppressed_duplicates_reporting=evaluation_events["suppressed_duplicates"])
    chosen = save_tuning(all_boxes, tuning, tuning_metadata)
    variants = (("without_threshold", {"original": 0., "merged": 0.}),
                ("optimized_threshold", tuning["best_thresholds"]))
    for variant, thresholds in variants:
        background_matrices = all_box_matrices(evaluation_events, thresholds)
        report_metadata = dict(metadata, report_kind="all_boxes", classification_confidence_threshold=thresholds,
            threshold_source="none (accept all returned scores)" if variant == "without_threshold" else str(Path(args.tuning_images).resolve()),
            best_thresholds=tuning["best_thresholds"],
            matching=tuning_metadata["matching"],
            population="All eligible GT and retained nonignored predictions after duplicate merging; background candidates included; suppressed duplicates excluded",
            threshold_tuning=chosen)
        save_reports(all_boxes / variant, background_matrices, report_metadata)
    best = tuning["best_thresholds"]
    summary = (f'<p>Threshold objective: foreground macro-F1 on '
        f'{escape(str(Path(args.tuning_images).resolve()))}. '
        f'Original threshold: {best["original"]:.8g}; merged threshold: {best["merged"]:.8g}. '
        'The same selected threshold is used for every size in its taxonomy.</p>')
    all_index = page("All-box classification performances", '<h1>All-box classification performances</h1>' + summary +
        '<p><a href="without_threshold/confusion_matrices.html">All predictions: no classification cutoff</a></p>'
        '<p><a href="optimized_threshold/confusion_matrices.html">All predictions: optimized thresholds with background</a></p>'
        '<p><a href="best_thresholds.json">Threshold settings and tuning scores</a> · '
        '<a href="threshold_sweep.csv">Threshold sweep CSV</a></p>')
    (all_boxes / "confusion_matrices.html").write_text(all_index, encoding="utf-8")
    index = page(f"{metadata['model_name']} classification results", '<h1>Classification results</h1>' + summary +
        '<p><a href="classification_performance/confusion_matrices.html">Detected-GT classification performance (eight matrices)</a></p>'
        '<p><a href="classification_allBoxes_performances/confusion_matrices.html">All-box classification performances</a></p>')
    (destination / "confusion_matrices.html").write_text(index, encoding="utf-8")
    (destination / "confusion_matrices.json").write_text(json.dumps(dict(
        classification_performance="classification_performance/confusion_matrices.json",
        classification_allBoxes_performances="classification_allBoxes_performances",
        best_thresholds=best, tuning=chosen), indent=2), encoding="utf-8")
    print(f"Best foreground macro-F1 thresholds: {best}", flush=True)
    print(f"Open: {destination / 'confusion_matrices.html'}", flush=True)
    return destination


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        resolve_inference_dimensions(args)
        for name in ("iou_threshold", "conf", "iou", "merge_iou", "min_visible_fraction"):
            value = getattr(args, name)
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be finite and in [0, 1]")
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    run(args)


if __name__ == "__main__":
    main()
