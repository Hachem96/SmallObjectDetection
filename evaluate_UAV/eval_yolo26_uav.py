"""UAVDT detection evaluation using the VisDrone evaluator's inference/AP setup.

Sequence attributes select images; object attributes select GT and ignore other
same-class GT. Metrics are detection AP, not tracking metrics or official UAVDT
leaderboard scores. See README_UAV_evaluation.md for usage and conventions.
"""
import argparse
import csv
import json
import re
from evaluation_dimensions import (
    add_inference_dimension_arguments, crop_dimensions, resolve_inference_dimensions,
)
from pathlib import Path

import cv2
import numpy as np

from detection_metrics import overlap_matrices, evaluate_group_multi_iou as _evaluate_group_multi_iou
from visdrone_threshold_metrics import (
    METRIC_IOU, METRIC_CONFIDENCE, fixed_threshold_metrics, detection_curves, save_curve_plots,
)

from eval_yolo26_visDrone import SIZE_RANGES, box_iou, compute_ap, generate_crops, class_aware_nms, crop_ground_truth, prepare_tiled_ground_truth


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
ALL_SIZES = (0.0, float("inf"))


def read_rows(path, columns):
    rows = []
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                values = [float(v.strip()) for v in line.strip().rstrip(",").split(",")]
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: invalid numeric row") from exc
            if len(values) != columns or not np.isfinite(values).all():
                raise ValueError(f"{path}:{number}: expected {columns} finite columns")
            rows.append(values)
    return rows


def load_test_sequences(attribute_dir):
    sequences = {}
    for path in sorted(Path(attribute_dir).glob("*_attr.txt")):
        rows = read_rows(path, 10)
        if len(rows) != 1 or any(v not in (0, 1) for v in rows[0]):
            raise ValueError(f"{path}: expected one row of ten binary attributes")
        flags = rows[0]
        # Attributes are independent flags: a sequence may include several
        # views/conditions as the camera moves. Do not impose one-hot groups.
        sequence = path.stem.removesuffix("_attr").strip()
        if sequence in sequences:
            raise ValueError(f"Duplicate sequence attributes: {path}")
        sequences[sequence] = [int(v) for v in flags]
    if not sequences:
        raise ValueError(f"No test attribute files found in {attribute_dir}")
    return sequences


def load_uav_ground_truth(image_dir, annotation_dir, attribute_dir):
    """Join sequence/frame IDs with img000001 etc., retaining empty frames."""
    sequences = load_test_sequences(attribute_dir)
    dataset = {}
    for sequence, flags in sequences.items():
        folder = Path(image_dir) / sequence
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing test sequence: {folder}")
        frame_ids = {}
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
                continue
            match = re.fullmatch(r"img(\d+)", path.stem, re.IGNORECASE)
            if not match:
                raise ValueError(f"Unexpected frame filename: {path}")
            frame = int(match[1])
            if frame < 1 or frame in frame_ids:
                raise ValueError(f"Invalid or duplicate frame number: {path}")
            image_id = f"{sequence}/{path.stem}"
            frame_ids[frame] = image_id
            dataset[image_id] = dict(image_path=str(path), sequence=sequence,
                                     frame=frame, attributes=flags, boxes=[], classes=[],
                                     occlusion=[], out_of_view=[], ignored_boxes=[])
        if not frame_ids:
            raise ValueError(f"No images in {folder}")
        gt_path = Path(annotation_dir) / f"{sequence}_gt_whole.txt"
        for row in read_rows(gt_path, 9):
            frame, target, x, y, w, h, out, occ, category = row
            if any(v != int(v) for v in (frame, target, out, occ, category)):
                raise ValueError(f"Noninteger annotation IDs in {gt_path}: {row}")
            if int(frame) not in frame_ids:
                raise ValueError(f"GT frame {frame:g} has no image in {folder}")
            if w <= 0 or h <= 0 or category not in (1, 2, 3) or out not in (1, 2, 3) or occ not in (1, 2, 3, 4):
                raise ValueError(f"Invalid DET annotation in {gt_path}: {row}")
            gt = dataset[frame_ids[int(frame)]]
            gt["boxes"].append([x, y, x + w, y + h])
            gt["classes"].append(int(category) - 1)
            gt["out_of_view"].append(int(out))
            gt["occlusion"].append(int(occ))
        ignore_path = Path(annotation_dir) / f"{sequence}_gt_ignore.txt"
        if not ignore_path.is_file():
            raise FileNotFoundError(f"Missing ignore annotations: {ignore_path}")
        for row in read_rows(ignore_path, 9):
            frame, _, x, y, w, h, *_ = row
            if frame != int(frame) or int(frame) not in frame_ids or w <= 0 or h <= 0:
                raise ValueError(f"Invalid ignore annotation in {ignore_path}: {row}")
            dataset[frame_ids[int(frame)]]["ignored_boxes"].append([x, y, x + w, y + h])
    for gt in dataset.values():
        for key in ("boxes", "ignored_boxes"):
            gt[key] = np.asarray(gt[key], dtype=np.float32).reshape(-1, 4)
        for key in ("classes", "occlusion", "out_of_view"):
            gt[key] = np.asarray(gt[key], dtype=np.int64)
    return dataset, sequences


def resolve_class_map(names, explicit=None):
    """Map checkpoint IDs by semantic names (supports COCO and VisDrone)."""
    names = dict(enumerate(names)) if isinstance(names, list) else names
    if explicit is not None:
        if len(set(explicit)) != 3 or any(i not in names for i in explicit):
            raise ValueError("--class-ids must give three distinct existing IDs: car truck bus")
        return {int(source): target for target, source in enumerate(explicit)}
    mapping = {}
    for target, name in enumerate(CLASS_NAMES):
        found = [int(i) for i, label in names.items() if str(label).strip().lower() == name]
        if len(found) != 1:
            raise ValueError(f"Cannot identify {name!r} in model.names; specify --class-ids CAR TRUCK BUS")
        mapping[found[0]] = target
    return mapping


def predict_standard(model, image, class_map, imgsz=640, conf=0.001, iou=0.5, device=None):
    kwargs = dict(source=image, imgsz=imgsz, conf=conf, iou=iou,
                  verbose=False, max_det=300, classes=list(class_map))
    if isinstance(imgsz, (tuple, list)):
        kwargs["rect"] = False  # Use the requested H,W even for small edge tiles.
    if device is not None:
        kwargs["device"] = device
    result = model.predict(**kwargs)[0]
    if result.boxes is None:
        return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=np.int64)
    boxes = result.boxes.xyxy.cpu().numpy().copy()
    scores = result.boxes.conf.cpu().numpy()
    source_classes = result.boxes.cls.cpu().numpy().astype(np.int64)
    valid = (np.isfinite(boxes).all(axis=1) & np.isfinite(scores)
             & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
             & np.isin(source_classes, list(class_map)))
    classes = np.asarray([class_map[int(c)] for c in source_classes[valid]], dtype=np.int64)
    return boxes[valid], scores[valid], classes


def predict_tiled(model, image, class_map, crop_size=640, overlap=0.2,
                  conf=0.001, iou=0.5, merge_iou=0.5, device=None, *,
                  crop_height=None, crop_width=None):
    crop_size = crop_dimensions(crop_size, crop_height, crop_width)
    height, width = image.shape[:2]
    detections = []
    for x1, y1, x2, y2 in generate_crops(width, height, crop_size, overlap):
        boxes, scores, classes = predict_standard(
            model, image[y1:y2, x1:x2], class_map, crop_size, conf, iou, device)
        boxes[:, [0, 2]] += x1
        boxes[:, [1, 3]] += y1
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, width)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, height)
        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        detections.append((boxes[valid], scores[valid], classes[valid]))
    boxes, scores, classes = [np.concatenate(items) for items in zip(*detections)]
    keep = class_aware_nms(boxes, scores, classes, merge_iou)
    return boxes[keep], scores[keep], classes[keep]


def box_area(box):
    return max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))


def selected_mask(gt, size_range, class_id=None, object_filter=None):
    areas = (gt["boxes"][:, 2] - gt["boxes"][:, 0]) * (gt["boxes"][:, 3] - gt["boxes"][:, 1])
    mask = (areas >= size_range[0]) & (areas < size_range[1])
    if "crop_eligible" in gt:
        mask &= gt["crop_eligible"]
    if class_id is not None:
        mask &= gt["classes"] == class_id
    if object_filter is not None:
        key, value = object_filter
        mask &= gt[key] == value
    return mask


def evaluate_group_at_iou(predictions, ground_truth, iou_threshold,
                          size_range=ALL_SIZES, class_id=None, object_filter=None):
    selected, ignored, regions, crop_ignored = {}, {}, {}, {}
    total_gt = 0
    for image_id, gt in ground_truth.items():
        mask = selected_mask(gt, size_range, class_id, object_filter)
        selected[image_id] = [(b, int(c)) for b, c in zip(gt["boxes"][mask], gt["classes"][mask])]
        # Nonselected GT remains ignored only for its own semantic class.
        other = ~mask if class_id is None else (~mask & (gt["classes"] == class_id))
        crop_excluded = ~gt.get("crop_eligible", np.ones(len(gt["boxes"]), dtype=bool))
        other &= ~crop_excluded
        ignored[image_id] = [(b, int(c)) for b, c in zip(gt["boxes"][other], gt["classes"][other])]
        crop_ignored[image_id] = [(b, int(c)) for b, c in zip(gt["boxes"][crop_excluded], gt["classes"][crop_excluded])]
        regions[image_id] = gt["ignored_boxes"]
        total_gt += int(mask.sum())
    if total_gt == 0:
        return None
    detections = [(float(s), image_id, b, int(c))
                  for image_id in ground_truth
                  for b, s, c in zip(predictions[image_id]["boxes"], predictions[image_id]["scores"], predictions[image_id]["classes"])
                  if class_id is None or c == class_id]
    detections.sort(key=lambda item: item[0], reverse=True)
    matched = {key: set() for key in ground_truth}
    tp, fp = [], []
    for _, image_id, box, cls in detections:
        best_iou, best_index = 0.0, -1
        for index, (gt_box, gt_cls) in enumerate(selected[image_id]):
            if index in matched[image_id] or cls != gt_cls:
                continue
            overlap = box_iou(box, gt_box)
            if overlap > best_iou:
                best_iou, best_index = overlap, index
        if best_index >= 0 and best_iou >= iou_threshold:
            matched[image_id].add(best_index)
            tp.append(1); fp.append(0)
            continue
        if any(cls == c and box_iou(box, b) >= iou_threshold for b, c in ignored[image_id]):
            continue
        # UAV ignored regions use intersection / detection area, so a small
        # detection fully inside a large region is correctly ignored.
        area = box_area(box)
        if any(cls == c and max(0.0, min(box[2], b[2]) - max(box[0], b[0]))
               * max(0.0, min(box[3], b[3]) - max(box[1], b[1]))
               / max(area, 1e-12) >= 0.5 for b, c in crop_ignored[image_id]):
            continue
        if any(max(0.0, min(box[2], b[2]) - max(box[0], b[0]))
               * max(0.0, min(box[3], b[3]) - max(box[1], b[1]))
               / max(area, 1e-12) >= 0.5 for b in regions[image_id]):
            continue
        tp.append(0); fp.append(1)
    if not tp:
        return 0.0
    cum_tp, cum_fp = np.cumsum(tp), np.cumsum(fp)
    return compute_ap(cum_tp / total_gt, cum_tp / np.maximum(cum_tp + cum_fp, 1e-12))


def evaluate_predictions(predictions, ground_truth, *, return_curves=False):
    """AP and fixed IoU/confidence 0.5 metrics for every existing report group."""
    rows = []
    overall_curves = None
    sizes = {"all": ALL_SIZES, **SIZE_RANGES}
    total_groups = (1 + len(CLASS_NAMES)
                    + sum(len(attributes) for attributes in SEQUENCE_ATTRIBUTES.values())
                    + sum(len(attributes) for attributes in OBJECT_ATTRIBUTES.values()))
    total_metrics = len(sizes) * total_groups
    def add(group, attribute, subset, size, size_range, class_id=None, object_filter=None):
        nonlocal overall_curves
        aps, matches = evaluate_group_multi_iou(
            predictions, subset, size_range, class_id, object_filter, return_matches=True)
        count = matches["total_gt"]
        rows.append(dict(group=group, attribute=attribute, size=size,
                         semantic_class="pooled" if class_id is None else CLASS_NAMES[class_id],
                         images=len(subset), objects=count, AP50=aps[0],
                         mAP50_90=None if not count else float(np.mean(aps)),
                         **fixed_threshold_metrics(matches)))
        if group == "overall" and size == "all":
            overall_curves = detection_curves(matches)
        print(f"[metrics {len(rows)}/{total_metrics}] {group}/{attribute}/{size}: {count} GT", flush=True)
    for size, size_range in sizes.items():
        add("overall", "all", ground_truth, size, size_range)
        for cls, name in enumerate(CLASS_NAMES):
            add("vehicle_class", name, ground_truth, size, size_range, class_id=cls)
    for group, attributes in SEQUENCE_ATTRIBUTES.items():
        for attribute, column in attributes.items():
            subset = {key: gt for key, gt in ground_truth.items() if gt["attributes"][column]}
            for size, size_range in sizes.items():
                add(group, attribute, subset, size, size_range)
    for group, attributes in OBJECT_ATTRIBUTES.items():
        for attribute, value in attributes.items():
            for size, size_range in sizes.items():
                add(group, attribute, ground_truth, size, size_range, object_filter=(group, value))
    return (rows, overall_curves) if return_curves else rows


def evaluate_group_multi_iou(predictions, ground_truth, size_range=ALL_SIZES,
                             class_id=None, object_filter=None, *, return_matches=False):
    return _evaluate_group_multi_iou(
        predictions, ground_truth, size_range, class_id, object_filter,
        region_overlap="ioa", ap_function=compute_ap, return_matches=return_matches)


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_model(model_path, ground_truth, sequences, args, configuration):
    if not 0 <= args.conf <= METRIC_CONFIDENCE:
        raise ValueError("conf must be in [0, 0.5] to measure metrics at confidence 0.5")
    result_dir = Path(args.output) / Path(model_path).stem / configuration
    inference_confidence_floor = args.conf
    if args.reuse_predictions:
        settings_path = result_dir / "evaluation_settings.json"
        cached_settings = json.loads(settings_path.read_text()) if settings_path.is_file() else {}
        inference_confidence_floor = cached_settings.get("conf")
        if inference_confidence_floor is not None and not 0 <= inference_confidence_floor <= METRIC_CONFIDENCE:
            raise ValueError("Cached predictions used a confidence floor above 0.5; rerun inference with --conf <= 0.5")
        cache_path = result_dir / "predictions.npy"
        predictions = np.load(cache_path, allow_pickle=True).item()
        if set(predictions) != set(ground_truth):
            raise ValueError(f"{cache_path}: cached frame IDs differ from the selected test dataset")
        for image_id, pred in predictions.items():
            n = len(pred["scores"])
            if (pred["boxes"].shape != (n, 4) or pred["classes"].shape != (n,)
                    or not np.isfinite(pred["boxes"]).all() or not np.isfinite(pred["scores"]).all()
                    or not np.isin(pred["classes"], [0, 1, 2]).all()):
                raise ValueError(f"Invalid cached predictions: {image_id}")
        mapping = None
        print(f"Reusing saved predictions: {cache_path}", flush=True)
    else:
        from ultralytics import YOLO
        model = YOLO(str(model_path))
        mapping = resolve_class_map(model.names, args.class_ids)
        predictions = {}
    evaluation_gt = {}
    crop_rows = []
    print(f"MODEL: {model_path}; CONFIGURATION: {configuration}; frames: {len(ground_truth)}", flush=True)
    for index, (image_id, gt) in enumerate(ground_truth.items(), 1):
        if args.reuse_predictions and configuration == "standard":
            evaluation_gt[image_id] = gt
            continue
        image = cv2.imread(gt["image_path"])
        if image is None:
            raise RuntimeError(f"Unable to read {gt['image_path']}; evaluation aborted")
        if not args.reuse_predictions and configuration == "standard":
            boxes, scores, classes = predict_standard(model, image, mapping, args.imgsz, args.conf, args.iou, args.device)
        elif not args.reuse_predictions:
            boxes, scores, classes = predict_tiled(model, image, mapping, args.crop_size, args.overlap, args.conf, args.iou, args.merge_iou, args.device)
        if configuration == "sahi":
            evaluation_gt[image_id], counts = prepare_tiled_ground_truth(
                gt, image.shape[1], image.shape[0], args.crop_size, args.overlap,
                args.min_visible_fraction)
            crop_rows.extend(dict(image_id=image_id, **row) for row in counts)
        else:
            evaluation_gt[image_id] = gt
        if not args.reuse_predictions:
            predictions[image_id] = dict(boxes=boxes, scores=scores, classes=classes)
        if index % 25 == 0 or index == len(ground_truth):
            print(f"[{index}/{len(ground_truth)}]", flush=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    if not args.reuse_predictions:
        np.save(result_dir / "predictions.npy", predictions, allow_pickle=True)
    (result_dir / "evaluation_settings.json").write_text(
        json.dumps(dict(vars(args), conf=inference_confidence_floor, configuration=configuration,
                        metric_iou=METRIC_IOU, metric_confidence=METRIC_CONFIDENCE,
                        accuracy_definition="TP/(TP+FP+FN)"), indent=2), encoding="utf-8")
    print("Evaluating attribute and size groups...", flush=True)
    rows, curves = evaluate_predictions(predictions, evaluation_gt, return_curves=True)
    curves["inference_confidence_floor"] = inference_confidence_floor
    curves["coverage_note"] = (
        "Curves cover only saved post-NMS detections; lowering a threshold cannot recover discarded boxes. "
        "Caches without settings metadata have unknown confidence coverage.")
    metadata = dict(vars(args), conf=inference_confidence_floor, configuration=configuration, model=str(model_path),
                    class_mapping=mapping, test_sequences=sequences, image_count=len(ground_truth),
                    predictions_source="saved predictions.npy" if args.reuse_predictions else "live inference",
                    size_ranges={key: [a, None if np.isinf(b) else b] for key, (a, b) in SIZE_RANGES.items()},
                    crop_gt_min_visible_fraction=args.min_visible_fraction if configuration == "sahi" else None,
                    crop_gt_rule="Require visible/original bbox pixel area >= min_visible_fraction; count once in merged evaluation if eligible in any crop" if configuration == "sahi" else None,
                    metric_convention="Pooled class-aware AP; IoUs 0.50:0.05:0.90; GT-defined size/attribute membership; excluded same-class GT ignored; ignore-region IoA >= 0.5",
                    metric_definitions=dict(iou_threshold=METRIC_IOU, confidence_threshold=METRIC_CONFIDENCE,
                                            precision="TP/(TP+FP)", recall="TP/(TP+FN)",
                                            accuracy="Detection accuracy: TP/(TP+FP+FN); no true-negative count",
                                            undefined_values="null when a denominator is zero"))
    (result_dir / "metrics.json").write_text(
        json.dumps(dict(metadata=metadata, results=rows, overall_curves_iou50=curves),
                   indent=2, allow_nan=False), encoding="utf-8")
    write_csv(result_dir / "metrics.csv", rows)
    write_csv(result_dir / "metrics_attributes.csv", [r for r in rows if r["group"] in {*SEQUENCE_ATTRIBUTES, *OBJECT_ATTRIBUTES} and r["size"] == "all"])
    write_csv(result_dir / "metrics_attributes_by_size.csv", [r for r in rows if r["group"] in {*SEQUENCE_ATTRIBUTES, *OBJECT_ATTRIBUTES} and r["size"] != "all"])
    write_csv(result_dir / "metrics_class_by_size.csv", [r for r in rows if r["group"] == "vehicle_class" and r["size"] != "all"])
    write_csv(result_dir / "metrics_per_class_overall.csv", [r for r in rows if r["group"] == "vehicle_class" and r["size"] == "all"])
    write_csv(result_dir / "overall_roc_froc_iou50.csv", curves["points"])
    write_csv(result_dir / "frames.csv", [dict(image_id=key, sequence=gt["sequence"], frame=gt["frame"], image_path=gt["image_path"], objects=len(gt["boxes"])) for key, gt in ground_truth.items()])
    if configuration == "sahi":
        write_csv(result_dir / "crop_gt_counts.csv", crop_rows)
        np.save(result_dir / "crop_gt_eligibility.npy",
                {key: dict(eligible=gt["crop_eligible"],
                           max_visible_fraction=gt["max_crop_visible_fraction"])
                 for key, gt in evaluation_gt.items()}, allow_pickle=True)
    save_curve_plots(curves, result_dir)
    for row in rows:
        if row["group"] == "overall":
            print(row)
    print(f"Results saved to: {result_dir}", flush=True)
    return rows



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--reuse-predictions", action="store_true",
                        help="Skip inference and evaluate existing trusted predictions.npy in output/model/configuration; use original inference settings")
    parser.add_argument("--dataset", default=str(Path(__file__).resolve().parent.parent / "UAV_Dataset"))
    parser.add_argument("--images", help="Override UAV-benchmark-M directory")
    parser.add_argument("--annotations", help="Override UAV-benchmark-MOTD_v1.0/GT directory")
    parser.add_argument("--attributes", help="Override M_attr/test directory; defines test membership")
    parser.add_argument("--output", help="Default: UAV_Dataset/evaluation_results")
    parser.add_argument("--configuration", nargs="+", choices=["standard", "sahi"], default=["standard", "sahi"])
    add_inference_dimension_arguments(parser)
    parser.add_argument("--min-visible-fraction", type=float, default=0.5,
                        help="Minimum fraction of original GT pixel area visible in a crop, in [0, 1]. Default: 0.5")
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--merge-iou", type=float, default=0.5)
    parser.add_argument("--device", default=None)
    parser.add_argument("--class-ids", type=int, nargs=3, metavar=("CAR", "TRUCK", "BUS"))
    args = parser.parse_args()
    if not 0.0 <= args.min_visible_fraction <= 1.0:
        parser.error("--min-visible-fraction must be in [0, 1]")
    try:
        resolve_inference_dimensions(args)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    if not 0 <= args.conf <= METRIC_CONFIDENCE or not 0 < args.iou <= 1 or not 0 < args.merge_iou <= 1:
        parser.error("Require conf in [0, 0.5] for fixed confidence-0.5 metrics, and IoU thresholds in (0, 1]")
    root = Path(args.dataset).resolve()
    args.dataset = str(root)
    args.images = str(Path(args.images).resolve() if args.images else root / "UAV-benchmark-M")
    args.annotations = str(Path(args.annotations).resolve() if args.annotations else root / "UAV-benchmark-MOTD_v1.0" / "GT")
    args.attributes = str(Path(args.attributes).resolve() if args.attributes else root / "M_attr" / "test")
    args.output = str(Path(args.output).resolve() if args.output else root / "evaluation_results")
    stems = [Path(model).stem for model in args.models]
    if len(stems) != len(set(stems)):
        parser.error("Model filenames must have distinct stems to avoid overwriting results")
    for model in args.models:
        if not args.reuse_predictions and not Path(model).is_file():
            parser.error(f"Checkpoint does not exist: {model}")
    ground_truth, sequences = load_uav_ground_truth(args.images, args.annotations, args.attributes)
    print(f"Loaded {len(sequences)} test sequences, {len(ground_truth)} frames", flush=True)
    for model in args.models:
        for configuration in args.configuration:
            run_model(model, ground_truth, sequences, args, configuration)


if __name__ == "__main__":
    main()
