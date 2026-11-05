"""Evaluate UAVDT checkpoints: one AP/MAP/GT CSV and five confusion matrices.

See README.md for commands, output files and attribute groups.
"""
import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from common.evaluation_dimensions import add_inference_dimension_arguments, crop_dimensions, resolve_inference_dimensions
from common.visdrone_data import generate_crops, class_aware_nms, prepare_tiled_ground_truth
from eval.evaluate_UAV.reporting import CLASS_NAMES, SEQUENCE_ATTRIBUTES, OBJECT_ATTRIBUTES, save_reports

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


def prediction_label_names(names, class_map):
    """Dataset IDs for known labels; distinct extra IDs for every other label."""
    names = dict(enumerate(names)) if isinstance(names, list) else names
    offset = max(class_map.values(), default=-1) + 1
    return {class_map.get(int(source), offset + int(source)):
            CLASS_NAMES[class_map[int(source)]] if int(source) in class_map else str(name).strip().lower()
            for source, name in names.items()}


def predict_standard(model, image, class_map, imgsz=640, conf=0.001, iou=0.5, device=None,
                     *, keep_all_classes=False, extra_class_offset=None):
    kwargs = dict(source=image, imgsz=imgsz, conf=conf, iou=iou,
                  verbose=False, max_det=300)
    if not keep_all_classes:
        kwargs["classes"] = list(class_map)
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
             & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1]))
    if not keep_all_classes:
        valid &= np.isin(source_classes, list(class_map))
    offset = max(class_map.values(), default=-1) + 1 if extra_class_offset is None else extra_class_offset
    classes = np.asarray([class_map.get(int(c), offset + int(c)) for c in source_classes[valid]], dtype=np.int64)
    return boxes[valid], scores[valid], classes


def predict_tiled(model, image, class_map, crop_size=640, overlap=0.2,
                  conf=0.001, iou=0.5, merge_iou=0.5, device=None, *,
                  crop_height=None, crop_width=None, keep_all_classes=False, extra_class_offset=None):
    crop_size = crop_dimensions(crop_size, crop_height, crop_width)
    height, width = image.shape[:2]
    detections = []
    for x1, y1, x2, y2 in generate_crops(width, height, crop_size, overlap):
        boxes, scores, classes = predict_standard(
            model, image[y1:y2, x1:x2], class_map, crop_size, conf, iou, device,
            keep_all_classes=keep_all_classes, extra_class_offset=extra_class_offset)
        boxes[:, [0, 2]] += x1
        boxes[:, [1, 3]] += y1
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, width)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, height)
        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        detections.append((boxes[valid], scores[valid], classes[valid]))
    boxes, scores, classes = [np.concatenate(items) for items in zip(*detections)]
    keep = class_aware_nms(boxes, scores, classes, merge_iou)
    return boxes[keep], scores[keep], classes[keep]


def run_model(model_path, ground_truth, sequences, args, configuration):
    """Keep inference settings and write only metrics.csv and confusion_matrices.html."""
    if configuration not in ("standard", "sahi"):
        raise ValueError(f"Unknown configuration: {configuration}")
    classification_conf = getattr(args, "classification_conf", .5)
    if not np.isfinite(classification_conf) or not 0 <= classification_conf <= 1:
        raise ValueError("classification-conf must be finite and in [0, 1]")
    if not np.isfinite(args.conf) or not 0 <= args.conf <= 1:
        raise ValueError("Require conf in [0, 1]; GT classification has no confidence cutoff")
    checkpoint = Path(model_path)
    result_dir = Path(args.output) / checkpoint.stem / configuration
    cache_dir = Path(args.output) / ".prediction_cache" / checkpoint.stem / configuration
    signature = dict(model=str(checkpoint.resolve()), images=str(Path(args.images).resolve()),
        annotations=str(Path(args.annotations).resolve()), attributes=str(Path(args.attributes).resolve()),
        configuration=configuration, crop_size=list(crop_dimensions(args.crop_size)),
        imgsz=list(args.imgsz) if isinstance(args.imgsz, (tuple, list)) else args.imgsz,
        overlap=args.overlap, conf=args.conf, iou=args.iou, merge_iou=args.merge_iou,
        min_visible_fraction=args.min_visible_fraction, class_ids=args.class_ids)
    if checkpoint.is_file():
        signature.update(model_bytes=checkpoint.stat().st_size, model_mtime_ns=checkpoint.stat().st_mtime_ns)
    if args.reuse_predictions:
        settings = cache_dir / "settings.json"
        if not settings.is_file():
            raise ValueError(f"No compatible cache at {cache_dir}; rerun without --reuse-predictions")
        document = json.loads(settings.read_text(encoding="utf-8"))
        if document.get("signature") != signature:
            raise ValueError("Cached inference settings differ; rerun without --reuse-predictions")
        prediction_names = {int(key): value for key, value in document["prediction_names"].items()}
        predictions = np.load(cache_dir / "predictions.npy", allow_pickle=True).item()
        if set(predictions) != set(ground_truth):
            raise ValueError("Cached frame IDs differ from the selected dataset")
        for image_id, pred in predictions.items():
            n = len(pred["scores"])
            if (pred["boxes"].shape != (n, 4) or pred["classes"].shape != (n,)
                    or not np.isfinite(pred["boxes"]).all() or not np.isfinite(pred["scores"]).all()
                    or not np.isin(pred["classes"], list(prediction_names)).all()):
                raise ValueError(f"Invalid cached predictions: {image_id}")
        print(f"Reusing predictions: {cache_dir}", flush=True)
    else:
        from ultralytics import YOLO
        model = YOLO(str(checkpoint))
        mapping = resolve_class_map(model.names, args.class_ids)
        prediction_names = prediction_label_names(model.names, mapping)
        predictions = {}
    evaluation_gt = {}
    print(f"MODEL: {checkpoint}; CONFIGURATION: {configuration}; frames: {len(ground_truth)}", flush=True)
    for index, (image_id, gt) in enumerate(ground_truth.items(), 1):
        if args.reuse_predictions and configuration == "standard":
            evaluation_gt[image_id] = gt
            continue
        image = cv2.imread(gt["image_path"])
        if image is None:
            raise RuntimeError(f"Unable to read {gt['image_path']}; evaluation aborted")
        if not args.reuse_predictions:
            if configuration == "standard":
                boxes, scores, classes = predict_standard(model, image, mapping, args.imgsz,
                    args.conf, args.iou, args.device, keep_all_classes=True)
            else:
                boxes, scores, classes = predict_tiled(model, image, mapping, args.crop_size,
                    args.overlap, args.conf, args.iou, args.merge_iou, args.device, keep_all_classes=True)
            predictions[image_id] = dict(boxes=boxes, scores=scores, classes=classes)
        if configuration == "sahi":
            evaluation_gt[image_id], _ = prepare_tiled_ground_truth(gt, image.shape[1], image.shape[0],
                args.crop_size, args.overlap, args.min_visible_fraction)
        else:
            evaluation_gt[image_id] = gt
        if index % 25 == 0 or index == len(ground_truth):
            print(f"[{index}/{len(ground_truth)}]", flush=True)
    if not args.reuse_predictions:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(cache_dir / "predictions.npy", predictions, allow_pickle=True)
        (cache_dir / "settings.json").write_text(json.dumps(dict(signature=signature,
            prediction_names=prediction_names), indent=2), encoding="utf-8")
    rows = save_reports(result_dir, predictions, evaluation_gt, classification_conf)
    print(f"Results saved to: {result_dir}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--reuse-predictions", action="store_true",
                        help="Skip inference and use the trusted cache in output/.prediction_cache/model/configuration")
    parser.add_argument("--dataset", default=str(ROOT.parent / "UAV_Dataset"))
    parser.add_argument("--images", help="Override UAV-benchmark-M directory")
    parser.add_argument("--annotations", help="Override UAV-benchmark-MOTD_v1.0/GT directory")
    parser.add_argument("--attributes", help="Override M_attr/test directory; defines test membership")
    parser.add_argument("--output", help="Default: UAV_Dataset/evaluation_results")
    parser.add_argument("--configuration", nargs="+", choices=["standard", "sahi"], default=["standard", "sahi"])
    add_inference_dimension_arguments(parser)
    parser.add_argument("--min-visible-fraction", type=float, default=0.5,
                        help="Minimum fraction of original GT pixel area visible in a crop, in [0, 1]. Default: 0.5")
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--classification-conf", type=float, default=0.5,
                        help="Legacy compatibility option; classification matrices use the maximum class score without a cutoff")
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
    if not 0 <= args.conf <= 1 or not 0 < args.iou <= 1 or not 0 < args.merge_iou <= 1:
        parser.error("Require conf in [0, 1] and IoU thresholds in (0, 1]")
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
