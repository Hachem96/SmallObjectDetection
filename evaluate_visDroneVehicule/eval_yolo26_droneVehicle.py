"""Evaluate YOLO detection checkpoints on DroneVehicle RGB, using UAV AP rules.

Comment out entries in EVALUATION_FOLDERS to exclude splits, or use --splits.
All selected splits share report files; `split=all` pools their detections/GT.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

# Shared evaluation helpers live in the source-code root. Resolve from this
# file so direct execution also works inside evaluate_visDroneVehicule.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from detection_metrics import evaluate_group_multi_iou
from evaluation_dimensions import add_inference_dimension_arguments, resolve_inference_dimensions
from visdrone_definitions import SIZE_RANGES
from visdrone_threshold_metrics import detection_curves, save_curve_plots


# Paths relative to --dataset. These are RGB; *imgr / *labelr are infrared.
# Comment out any line you do not want to evaluate.
EVALUATION_FOLDERS = {
    "train": ("train/trainimg", "train/trainlabel"),
    "val": ("val/valimg", "val/vallabel"),
    "test": ("test/testimg", "test/testlabel"),
}
CLASS_NAMES = ["car", "truck", "bus", "van", "freight car"]
# Preserve cache IDs 0..4; only the first four classes enter reports.
EVALUATED_CLASS_NAMES = CLASS_NAMES[:4]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
ALL_SIZES = (0.0, float("inf"))
ATTRIBUTE_NAMES = ("truncated", "difficult", "occluded", "occlusion", "pose")


def normalize_name(name):
    name = " ".join(str(name).strip().lower().replace("_", " ").replace("-", " ").split())
    # The released XML includes this misspelling of freight car.
    return {"feright car": "freight car", "freightcar": "freight car",
            "feright": "freight car", "truvk": "truck"}.get(name, name)


def read_annotation(path):
    """Use supplied pixel coordinates on the full bordered image, without shifts.

    Enclosing axis-aligned boxes make this comparable to UAV detection metrics;
    this is not the official rotated-box DroneVehicle benchmark.
    """
    root = ET.parse(path).getroot()
    boxes, classes, excluded_annotations = [], [], []
    attributes = {key: [] for key in ATTRIBUTE_NAMES}
    for object_index, obj in enumerate(root.findall("object")):
        name = normalize_name(obj.findtext("name", ""))
        if name == "*":
            excluded_annotations.append(dict(object_index=object_index, class_name=name,
                                             reason="wildcard class has no semantic category"))
            continue
        if name not in CLASS_NAMES:
            raise ValueError(f"{path}: unknown object class {name!r}")
        polygon = obj.find("polygon")
        if polygon is not None:
            points = np.asarray([[float(polygon.findtext(f"x{i}")),
                                  float(polygon.findtext(f"y{i}"))] for i in range(1, 5)])
            box = [*points.min(axis=0), *points.max(axis=0)]
        else:
            bbox = obj.find("bndbox")
            if bbox is None:
                if obj.find("point") is not None:
                    excluded_annotations.append(dict(object_index=object_index, class_name=name,
                                                     reason="point annotation has no evaluable box"))
                    continue
                raise ValueError(f"{path}: object has neither polygon nor bndbox")
            box = [float(bbox.findtext(key)) for key in ("xmin", "ymin", "xmax", "ymax")]
        if not np.isfinite(box).all():
            raise ValueError(f"{path}: invalid bounding box {box}")
        if box[2] <= box[0] or box[3] <= box[1]:
            excluded_annotations.append(dict(object_index=object_index, class_name=name,
                                             reason="zero-area bounding box"))
            continue
        boxes.append(box)
        classes.append(CLASS_NAMES.index(name))
        for key in attributes:
            value = obj.findtext(key)
            attributes[key].append(value.strip() if value and value.strip() else "unknown")
    return dict(boxes=np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
                classes=np.asarray(classes, dtype=np.int64),
                ignored_boxes=np.empty((0, 4), dtype=np.float32),
                excluded_annotations=excluded_annotations,
                **{key: np.asarray(values, dtype=str) for key, values in attributes.items()})


def load_ground_truth(dataset, folders):
    result = {}
    for split, (images, labels) in folders.items():
        image_dir, label_dir = Path(dataset) / images, Path(dataset) / labels
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError(f"Missing RGB image/annotation directory: {image_dir}, {label_dir}")
        paths = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        if not paths:
            raise ValueError(f"No images in {image_dir}")
        stems = [p.stem for p in paths]
        if len(set(stems)) != len(stems):
            raise ValueError(f"Duplicate image stems in {image_dir}")
        label_stems = {p.stem for p in label_dir.glob("*.xml")}
        if set(stems) != label_stems:
            raise ValueError(f"{split}: image/XML pairs differ; missing labels: "
                             f"{sorted(set(stems) - label_stems)[:5]}, "
                             f"missing images: {sorted(label_stems - set(stems))[:5]}")
        for path in paths:
            annotation = label_dir / f"{path.stem}.xml"
            result[f"{split}/{path.stem}"] = dict(
                read_annotation(annotation), split=split, image_path=str(path),
                annotation_path=str(annotation))
        print(f"Loaded {split}: {len(paths)} RGB images", flush=True)
    return result


def resolve_class_map(names, explicit=None):
    names = dict(enumerate(names)) if isinstance(names, (list, tuple)) else names
    names = {int(k): normalize_name(v) for k, v in names.items()}
    if explicit is None:
        explicit = []
        for name in CLASS_NAMES:
            found = [i for i, value in names.items() if value == name]
            if len(found) > 1:
                raise ValueError(f"Multiple model IDs identify {name!r}. Supply --class-ids "
                                 "CAR TRUCK BUS VAN FREIGHT_CAR to resolve the ambiguity.")
            explicit.append(found[0] if found else -1)
    present = [i for i in explicit if i != -1]
    if len(explicit) != 5 or len(set(present)) != len(present) or any(i not in names for i in present):
        raise ValueError("--class-ids requires five distinct existing IDs, or -1 for missing classes")
    if not present:
        raise ValueError("At least one model class must be selected")
    return {source: target for target, source in enumerate(explicit) if source != -1}


def compute_ap(recall, precision):
    """Same interpolated precision-envelope integral as the UAV evaluator."""
    recall = np.r_[0.0, recall, 1.0]
    precision = np.r_[0.0, precision, 0.0]
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    indices = np.flatnonzero(recall[1:] != recall[:-1])
    return float(np.sum((recall[indices + 1] - recall[indices]) * precision[indices + 1]))


def threshold_metrics(matches, confidence):
    # The shared matcher's first column is IoU 0.5, as in UAV reports.
    keep = (matches["scores"] >= confidence) & ~matches["ignored"][:, 0]
    tp = int(matches["tp"][keep, 0].sum())
    fp = int(keep.sum()) - tp
    fn = int(matches["total_gt"]) - tp
    return dict(precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn) if tp + fn else None,
                accuracy=tp / (tp + fp + fn) if tp + fp + fn else None,
                TP=tp, FP=fp, FN=fn, GT=int(matches["total_gt"]),
                metric_iou=0.5, metric_confidence=confidence)


def evaluate_predictions(predictions, ground_truth, confidence_thresholds, class_names=None):
    class_names = EVALUATED_CLASS_NAMES if class_names is None else class_names
    rows, curves = [], []
    splits = ["all", *dict.fromkeys(gt["split"] for gt in ground_truth.values())]
    attributes = {key: sorted({str(v) for gt in ground_truth.values() for v in gt[key]})
                  for key in ATTRIBUTE_NAMES}
    attributes = {key: values for key, values in attributes.items()
                  if any(value != "unknown" for value in values)}
    for split in splits:
        subset = {k: v for k, v in ground_truth.items() if split == "all" or v["split"] == split}
        groups = [("overall", "all", None, None)]
        groups += [("vehicle_class", name, i, None) for i, name in enumerate(class_names)]
        groups += [(key, value, None, (key, value)) for key, values in attributes.items() for value in values]
        for group, attribute, class_id, object_filter in groups:
            for size, limits in {"all": ALL_SIZES, **SIZE_RANGES}.items():
                aps, matches = evaluate_group_multi_iou(
                    predictions, subset, limits, class_id, object_filter,
                    region_overlap="ioa", ap_function=compute_ap, return_matches=True, progress=False)
                for confidence in confidence_thresholds:
                    rows.append(dict(split=split, group=group, attribute=attribute, size=size,
                                     semantic_class="pooled" if class_id is None else class_names[class_id],
                                     images=len(subset), objects=matches["total_gt"], AP50=aps[0],
                                     mAP50_90=float(np.mean(aps)) if matches["total_gt"] else None,
                                     **threshold_metrics(matches, confidence)))
                if group == "overall" and size == "all":
                    curves.append(dict(split=split, **detection_curves(matches)))
        print(f"Evaluated metrics for {split}", flush=True)
    return rows, curves


def write_csv(path, rows):
    rows = iter(rows)
    first = next(rows, None)
    if first is None:
        return
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def save_reports(output, rows, curves, metadata):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(dict(metadata=metadata, results=rows, overall_curves_iou50=curves),
                  stream, indent=2, allow_nan=False)
    write_csv(output / "metrics.csv", rows)
    selectors = {
        "metrics_original.csv": lambda r: r["evaluation_mode"] == "original",
        "metrics_merged.csv": lambda r: r["evaluation_mode"] == "merged",
        "metrics_per_class_overall.csv": lambda r: r["group"] == "vehicle_class" and r["size"] == "all",
        "metrics_class_by_size.csv": lambda r: r["group"] == "vehicle_class" and r["size"] != "all",
        "metrics_overall.csv": lambda r: r["group"] == "overall" and r["size"] == "all",
        "metrics_overall_by_size.csv": lambda r: r["group"] == "overall" and r["size"] != "all",
        "metrics_attributes.csv": lambda r: r["group"] in ATTRIBUTE_NAMES and r["size"] == "all",
        "metrics_attributes_by_size.csv": lambda r: r["group"] in ATTRIBUTE_NAMES and r["size"] != "all",
    }
    for filename, select in selectors.items():
        write_csv(output / filename, (r for r in rows if select(r)))
    write_csv(output / "overall_roc_froc_iou50.csv",
              (dict(configuration=c["configuration"], evaluation_mode=c["evaluation_mode"],
                    split=c["split"], **point)
               for c in curves for point in c["points"]))


def evaluation_view(predictions, ground_truth, merged=False):
    """Drop freight GT/predictions, then optionally treat all vehicles as class 0.

    Keep cached predictions unchanged. Do not apply another NMS: duplicate
    detections remain false positives under the shared greedy matcher.
    """
    filtered_gt, filtered_predictions = {}, {}
    for image_id, gt in ground_truth.items():
        keep = np.isin(gt["classes"], np.arange(4))
        item = dict(gt, boxes=gt["boxes"][keep], classes=gt["classes"][keep])
        for key in (*ATTRIBUTE_NAMES, "crop_eligible", "max_crop_visible_fraction"):
            if key in gt:
                item[key] = gt[key][keep]
        if merged:
            item["classes"] = np.zeros(int(keep.sum()), dtype=np.int64)
        filtered_gt[image_id] = item
        pred = predictions[image_id]
        take = np.isin(pred["classes"], np.arange(4))
        filtered_predictions[image_id] = dict(
            boxes=pred["boxes"][take], scores=pred["scores"][take],
            classes=np.zeros(int(take.sum()), dtype=np.int64) if merged else pred["classes"][take])
    return filtered_predictions, filtered_gt


def evaluate_both_modes(predictions, ground_truth, args, configuration, output):
    rows, curves = [], []
    for mode in ("original", "merged"):
        print(f"Evaluating {configuration}/{mode} (freight car excluded)", flush=True)
        pred, gt = evaluation_view(predictions, ground_truth, merged=mode == "merged")
        current_rows, current_curves = evaluate_predictions(
            pred, gt, args.metric_confidence,
            class_names=["vehicle"] if mode == "merged" else EVALUATED_CLASS_NAMES)
        rows.extend(dict(configuration=configuration, evaluation_mode=mode, **r) for r in current_rows)
        curves.extend(dict(configuration=configuration, evaluation_mode=mode, **c) for c in current_curves)
        save_curve_plots(current_curves[0], output)
        suffix = configuration if mode == "original" else f"{configuration}_merged"
        for kind in ("roc", "froc"):
            for extension in ("png", "svg"):
                source = output / f"overall_{kind}_iou50.{extension}"
                source.replace(output / f"overall_{kind}_{suffix}_iou50.{extension}")
    return rows, curves


def report_conventions():
    return dict(evaluated_classes=EVALUATED_CLASS_NAMES, excluded_classes=["freight car"],
                merged_classes={"vehicle": EVALUATED_CLASS_NAMES},
                merging_rule="Remap retained GT and prediction classes to vehicle; no additional NMS",
                excluded_class_rule="Remove freight GT and freight predictions; other predictions on freight objects can count as false positives")


def read_saved_metadata(directory, configuration):
    settings = directory / f"evaluation_settings_{configuration}.json"
    if settings.is_file():
        return json.loads(settings.read_text(encoding="utf-8"))
    path = directory / "metrics.json"
    if not path.is_file():
        return {}
    # Existing metrics.json can approach a gigabyte. Decode only its first
    # metadata object, never its results or million-point curve arrays.
    with path.open(encoding="utf-8") as stream:
        prefix = ""
        while len(prefix) < 1024 * 1024:
            chunk = stream.read(16384)
            if not chunk:
                break
            prefix += chunk
            marker = prefix.find('"metadata"')
            if marker < 0:
                continue
            start = prefix.find(":", marker)
            if start < 0:
                continue
            try:
                metadata, _ = json.JSONDecoder().raw_decode(prefix[start + 1:].lstrip())
                if "source_predictions" in metadata:
                    metadata = metadata["source_predictions"][configuration]["inference_settings"]
                return metadata
            except json.JSONDecodeError:
                continue
    raise ValueError(f"Cannot read metadata at the beginning of {path}")


def load_saved_predictions(path, ground_truth, configuration):
    predictions = np.load(path, allow_pickle=True).item()
    if not isinstance(predictions, dict):
        raise ValueError(f"{path}: expected a predictions dictionary")
    selected = {key: predictions[key] for key in ground_truth if key in predictions}
    if not selected:
        raise ValueError(f"{path}: no cached image IDs match selected dataset splits")
    skipped_path = path.parent / "skipped_images.csv"
    known_skipped = set()
    if skipped_path.is_file():
        with skipped_path.open(encoding="utf-8", newline="") as stream:
            known_skipped = {r["image_id"] for r in csv.DictReader(stream)
                             if r["configuration"] == configuration}
    missing = set(ground_truth) - set(selected)
    unexplained = missing - known_skipped
    if unexplained:
        raise ValueError(f"{path}: {len(unexplained)} selected frames lack predictions and are not "
                         f"listed in skipped_images.csv, e.g. {sorted(unexplained)[:3]}")
    for image_id, pred in selected.items():
        boxes, scores, classes = (np.asarray(pred[key]) for key in ("boxes", "scores", "classes"))
        n = len(scores)
        if (scores.shape != (n,) or boxes.shape != (n, 4) or classes.shape != (n,)
                or not np.isfinite(boxes).all() or not np.isfinite(scores).all()
                or not ((scores >= 0) & (scores <= 1)).all()
                or not np.isin(classes, np.arange(5)).all()
                or not ((boxes[:, 2:] - boxes[:, :2]) > 0).all()):
            raise ValueError(f"{path}: invalid cached detections for {image_id}")
        selected[image_id] = dict(boxes=boxes, scores=scores, classes=classes.astype(np.int64))
    return selected, {key: ground_truth[key] for key in selected}, missing


def restore_crop_eligibility(ground_truth, directory, configuration, min_visible_fraction):
    """Reconstruct original GT visibility from saved crop coordinates, no decoding."""
    path = directory / "crop_gt_counts.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Reuse of tiled predictions requires original crop coordinates: {path}")
    maximum = {key: np.zeros(len(gt["boxes"]), dtype=np.float64) for key, gt in ground_truth.items()}
    seen = set()
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["image_id"]
            if row["configuration"] != configuration or key not in ground_truth:
                continue
            seen.add(key)
            box = ground_truth[key]["boxes"]
            crop = [float(row[k]) for k in ("x1", "y1", "x2", "y2")]
            clipped = box.copy()
            clipped[:, [0, 2]] = np.clip(clipped[:, [0, 2]], crop[0], crop[2])
            clipped[:, [1, 3]] = np.clip(clipped[:, [1, 3]], crop[1], crop[3])
            area = (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])
            visible = (clipped[:, 2] - clipped[:, 0]) * (clipped[:, 3] - clipped[:, 1])
            maximum[key] = np.maximum(maximum[key], visible / np.maximum(area, 1e-12))
    if seen != set(ground_truth):
        raise ValueError(f"{path}: crop coordinates missing for {len(set(ground_truth) - seen)} cached frames")
    return {key: dict(gt, crop_eligible=(maximum[key] > 0) & (maximum[key] >= min_visible_fraction),
                      max_crop_visible_fraction=maximum[key]) for key, gt in ground_truth.items()}


def run_saved_predictions(ground_truth, args):
    source = Path(args.predictions_path).resolve()
    directory = source if source.is_dir() else source.parent
    output = Path(args.output) / Path(args.models[0]).stem
    output.mkdir(parents=True, exist_ok=True)
    rows, curves, sources, counts = [], [], {}, {}
    # Read provenance for every configuration before overwriting shared reports.
    settings = {c: read_saved_metadata(directory, c) for c in args.configuration}
    for configuration in args.configuration:
        path = source if source.is_file() else source / f"predictions_{configuration}.npy"
        original = settings[configuration]
        floor = original.get("inference_confidence_floor", original.get("conf"))
        if floor is not None and floor > min(args.metric_confidence):
            raise ValueError(f"Saved confidence floor {floor} exceeds a requested metric threshold")
        if floor is None:
            print("Saved inference confidence floor is unknown; metrics cover returned predictions only.", flush=True)
        pred, gt, missing = load_saved_predictions(path, ground_truth, configuration)
        if configuration == "sahi":
            gt = restore_crop_eligibility(gt, directory, configuration, args.min_visible_fraction)
        print(f"Reusing {path}: {len(gt)} images; {len(missing)} previously skipped", flush=True)
        current_rows, current_curves = evaluate_both_modes(pred, gt, args, configuration, output)
        rows.extend(current_rows)
        curves.extend(current_curves)
        sources[configuration] = dict(path=str(path), inference_settings=original,
                                      inference_confidence_floor=floor)
        counts[configuration] = dict(selected=len(ground_truth), evaluated=len(gt), skipped=len(missing))
    metadata = dict(vars(args), predictions_source="saved predictions; no model inference or image decoding",
                    source_predictions=sources, image_counts_by_configuration=counts,
                    accuracy_definition="TP/(TP+FP+FN); no true negatives",
                    metric_convention="UAV pooled class-aware AP50 and mAP50:0.05:0.90; GT area defines size",
                    size_ranges={k: [a, None if np.isinf(b) else b] for k, (a, b) in SIZE_RANGES.items()},
                    **report_conventions())
    save_reports(output, rows, curves, metadata)
    print(f"Recomputed original and merged metrics saved to {output}", flush=True)


def read_evaluation_image(path):
    """Return a decoded image or a reason to skip a failed image read."""
    import cv2
    try:
        image = cv2.imread(str(path))
    except (OSError, cv2.error) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    if image is None or image.size == 0:
        return None, "Image decoder returned no pixels (unreadable or corrupt file)"
    return image, None


def run_model(model_path, ground_truth, args):
    import cv2
    from ultralytics import YOLO
    from evaluate_UAV.eval_yolo26_uav import predict_standard, predict_tiled
    from eval_yolo26_visDrone import prepare_tiled_ground_truth

    model = YOLO(str(model_path))
    if getattr(model, "task", "detect") != "detect":
        raise ValueError("Use a detection checkpoint; this evaluator measures axis-aligned detection")
    mapping = resolve_class_map(model.names, args.class_ids)
    missing_classes = [name for index, name in enumerate(EVALUATED_CLASS_NAMES) if index not in mapping.values()]
    print(f"Model class mapping (model ID -> dataset class): "
          f"{ {source: CLASS_NAMES[target] for source, target in mapping.items()} }", flush=True)
    if missing_classes:
        print(f"Classes unavailable in checkpoint: {', '.join(missing_classes)}. "
              "Their ground-truth objects remain evaluated and count as false negatives; "
              "use --class-ids to override name-based mapping for custom labels.", flush=True)
    output = Path(args.output) / Path(model_path).stem
    # Each configuration is a column in the shared files, never a split directory.
    output.mkdir(parents=True, exist_ok=True)
    rows, curves, crop_rows, frame_rows = [], [], [], []
    skipped_images = []
    skip_fields = ["configuration", "split", "image_id", "image_path", "objects", "reason"]
    skip_path = output / "skipped_images.csv"
    with skip_path.open("w", encoding="utf-8", newline="") as stream:
        csv.DictWriter(stream, fieldnames=skip_fields).writeheader()
    for configuration in args.configuration:
        predictions, evaluation_gt = {}, {}
        for index, (image_id, gt) in enumerate(ground_truth.items(), 1):
            image, read_error = read_evaluation_image(gt["image_path"])
            if image is None:
                skipped = dict(configuration=configuration, split=gt["split"], image_id=image_id,
                               image_path=gt["image_path"], objects=len(gt["boxes"]), reason=read_error)
                skipped_images.append(skipped)
                # Persist each failure immediately, even if the run is interrupted.
                with skip_path.open("a", encoding="utf-8", newline="") as stream:
                    csv.DictWriter(stream, fieldnames=skip_fields).writerow(skipped)
                print(f"Skipping unreadable image [{index}/{len(ground_truth)}]: "
                      f"{gt['image_path']} ({read_error})", flush=True)
                continue
            if configuration == "standard":
                boxes, scores, classes = predict_standard(
                    model, image, mapping, args.imgsz, args.conf, args.iou, args.device)
                evaluation_gt[image_id] = gt
            else:
                boxes, scores, classes = predict_tiled(
                    model, image, mapping, args.crop_size, args.overlap, args.conf,
                    args.iou, args.merge_iou, args.device)
                evaluation_gt[image_id], counts = prepare_tiled_ground_truth(
                    gt, image.shape[1], image.shape[0], args.crop_size, args.overlap, args.min_visible_fraction)
                crop_rows.extend(dict(configuration=configuration, split=gt["split"], image_id=image_id, **c) for c in counts)
            predictions[image_id] = dict(boxes=boxes, scores=scores, classes=classes)
            frame_rows.append(dict(configuration=configuration, split=gt["split"], image_id=image_id,
                                   image_path=gt["image_path"], objects=len(gt["boxes"]),
                                   eligible_objects=int(evaluation_gt[image_id].get(
                                       "crop_eligible", np.ones(len(gt["boxes"]), bool)).sum())))
            if index % 100 == 0 or index == len(ground_truth):
                print(f"{Path(model_path).stem}/{configuration}: {index}/{len(ground_truth)}", flush=True)
        print(f"{configuration}: evaluated {len(evaluation_gt)}/{len(ground_truth)} images; "
              f"skipped {len(ground_truth) - len(evaluation_gt)} unreadable images", flush=True)
        if not evaluation_gt:
            raise RuntimeError(f"No readable images for {configuration}; see {skip_path}")
        np.save(output / f"predictions_{configuration}.npy", predictions, allow_pickle=True)
        (output / f"evaluation_settings_{configuration}.json").write_text(
            json.dumps(dict(vars(args), model=str(model_path), class_mapping=mapping,
                            inference_confidence_floor=args.conf), indent=2), encoding="utf-8")
        # Save crop coordinates before metrics so interrupted reporting can be retried.
        write_csv(output / "crop_gt_counts.csv", crop_rows)
        current_rows, current_curves = evaluate_both_modes(
            predictions, evaluation_gt, args, configuration, output)
        rows.extend(current_rows)
        curves.extend(current_curves)
    metadata = dict(vars(args), model=str(model_path), class_mapping=mapping,
                    unavailable_model_classes=missing_classes,
                    image_counts_by_configuration={configuration: dict(
                        selected=len(ground_truth),
                        skipped=sum(s["configuration"] == configuration for s in skipped_images),
                        evaluated=sum(r["configuration"] == configuration for r in frame_rows))
                        for configuration in args.configuration},
                    skipped_image_policy="Unreadable images and their GT excluded from all metrics; failures logged in skipped_images.csv",
                    selected_folders={k: list(v) for k, v in args.selected_folders.items()},
                    size_ranges={k: [a, None if np.isinf(b) else b] for k, (a, b) in SIZE_RANGES.items()},
                    box_convention="Enclosing axis-aligned box of XML polygon; full supplied image including border; no coordinate offset",
                    metric_convention="UAV pooled class-aware AP50 and mAP50:0.05:0.90; GT area defines size; excluded same-class GT ignored",
                    accuracy_definition="TP/(TP+FP+FN); no true negatives",
                    split_all_definition="Pool selected splits before matching/ranking; not a mean of split APs",
                    excluded_annotation_count=sum(len(g["excluded_annotations"]) for g in ground_truth.values()),
                    attributes="XML values only; difficult objects are evaluated and also reported by attribute; no inferred weather/altitude/view labels",
                    **report_conventions())
    save_reports(output, rows, curves, metadata)
    write_csv(output / "frames.csv", frame_rows)
    write_csv(output / "crop_gt_counts.csv", crop_rows)
    write_csv(output / "excluded_annotations.csv",
              (dict(image_id=key, split=gt["split"], **entry)
               for key, gt in ground_truth.items() for entry in gt["excluded_annotations"]))
    print(f"Results saved to {output}", flush=True)


def boolean_flag(value):
    if str(value).lower() in ("true", "1", "yes"):
        return True
    if str(value).lower() in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError("Expected true or false")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", "--model", nargs="+", help="One or more .pt checkpoints; optional with saved predictions")
    parser.add_argument("--predictions-exist", "--prediction-exist", "--reuse-predictions",
                        type=boolean_flag, nargs="?", const=True, default=False,
                        help="true: recompute metrics from trusted saved predictions without loading a checkpoint")
    parser.add_argument("--predictions-path", "--prediction-path",
                        help="Saved model result folder or predictions_CONFIGURATION.npy file")
    parser.add_argument("--dataset", default=str(PROJECT_ROOT.parent / "visDroneVehicule" / "VisDrone-DroneVehicle"))
    parser.add_argument("--splits", nargs="+", choices=["train", "val", "eval", "test"], help="Default: uncommented EVALUATION_FOLDERS; eval means val")
    parser.add_argument("--output", help="Default: DATASET/evaluatio_results (requested spelling)")
    parser.add_argument("--configuration", nargs="+", choices=["standard", "sahi"], default=["sahi"])
    add_inference_dimension_arguments(parser)
    parser.add_argument("--conf", type=float, default=0.001, help="Inference confidence floor for AP/curves")
    parser.add_argument("--metric-confidence", "--confidence-thresholds", nargs="+", type=float, default=[0.5], help="Threshold(s) for precision/recall/accuracy and TP/FP/FN")
    parser.add_argument("--iou", type=float, default=0.5, help="Inference NMS IoU")
    parser.add_argument("--merge-iou", type=float, default=0.5)
    parser.add_argument("--min-visible-fraction", type=float, default=0.5)
    parser.add_argument("--device", default=None)
    parser.add_argument("--class-ids", nargs=5, type=int, metavar=("CAR", "TRUCK", "BUS", "VAN", "FREIGHT_CAR"))
    parser.add_argument("--validate-only", action="store_true", help="Validate all selected RGB/XML pairs without loading checkpoints or writing results")
    args = parser.parse_args(argv)
    try:
        resolve_inference_dimensions(args)
        if not 0 <= args.conf <= min(args.metric_confidence) or not all(0 <= c <= 1 for c in args.metric_confidence):
            raise ValueError("Require 0 <= --conf <= every --metric-confidence <= 1")
        if not all(0 < v <= 1 for v in (args.iou, args.merge_iou)) or not 0 <= args.min_visible_fraction <= 1:
            raise ValueError("IoUs must be in (0,1]; visible fraction must be in [0,1]")
        selected = list(dict.fromkeys("val" if s == "eval" else s for s in args.splits)) if args.splits else list(EVALUATION_FOLDERS)
        if not selected or any(s not in EVALUATION_FOLDERS for s in selected):
            raise ValueError("Select at least one uncommented EVALUATION_FOLDERS entry")
        args.selected_folders = {s: EVALUATION_FOLDERS[s] for s in selected}
        if args.predictions_exist:
            if not args.predictions_path:
                raise ValueError("--predictions-exist true requires --predictions-path")
            source = Path(args.predictions_path).resolve()
            if not source.exists():
                raise ValueError(f"Predictions path does not exist: {source}")
            if source.is_file():
                if len(args.configuration) != 1 or source.name != f"predictions_{args.configuration[0]}.npy":
                    raise ValueError("Prediction filename must match the single selected --configuration")
            else:
                for configuration in args.configuration:
                    if not (source / f"predictions_{configuration}.npy").is_file():
                        raise ValueError(f"Missing predictions_{configuration}.npy in {source}")
            if not args.models:
                args.models = [(source.name if source.is_dir() else source.parent.name) + ".pt"]
            if len(args.models) != 1:
                raise ValueError("Saved-prediction mode supports one model result folder per run")
        elif args.predictions_path:
            raise ValueError("Use --predictions-exist true with --predictions-path")
        if not args.models:
            raise ValueError("--models is required when generating new predictions")
        if len({Path(p).stem for p in args.models}) != len(args.models):
            raise ValueError("Model stems must be distinct to prevent overwriting")
        if not args.validate_only and not args.predictions_exist:
            for path in args.models:
                if not Path(path).is_file():
                    raise ValueError(f"Checkpoint does not exist: {path}")
    except (ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))
    args.dataset = str(Path(args.dataset).resolve())
    default_output = Path(args.dataset) / "evaluatio_results"
    if args.predictions_exist:
        source = Path(args.predictions_path).resolve()
        args.predictions_path = str(source)
        default_output = source.parent if source.is_dir() else source.parent.parent
    args.output = str(Path(args.output).resolve() if args.output else default_output)
    args.configuration = list(dict.fromkeys(args.configuration))
    args.metric_confidence = list(dict.fromkeys(args.metric_confidence))
    return args


def main():
    args = parse_args()
    ground_truth = load_ground_truth(args.dataset, args.selected_folders)
    if args.validate_only:
        print(f"Validated {len(ground_truth)} images, {sum(len(g['boxes']) for g in ground_truth.values())} objects")
        print(f"Excluded point/zero-area/wildcard objects: {sum(len(g['excluded_annotations']) for g in ground_truth.values())}")
        return
    if args.predictions_exist:
        run_saved_predictions(ground_truth, args)
        return
    for model in args.models:
        run_model(model, ground_truth, args)


if __name__ == "__main__":
    main()
