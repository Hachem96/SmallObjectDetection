"""Evaluate foreign-model localization recall per xView class, ignoring output labels."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.evaluation_dimensions import add_inference_dimension_arguments, resolve_inference_dimensions
from XVIEW.data import CLASS_NAMES, load_annotations, find_images, load_datasetninja
from XVIEW.inference import infer
from XVIEW.reporting import detection_rows, write_csv

def run(model_path, annotations, available, audit, keys, args, configuration, *,
        class_names=None, split='train', dataset_format='geojson'):
    import cv2
    import numpy as np
    from ultralytics import YOLO

    checkpoint = Path(model_path).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint}')
    model = YOLO(str(checkpoint))
    selected = sorted(set(annotations) & set(available))
    if args.limit is not None:
        if dataset_format == 'datasetninja' and split == 'both':
            selected = [key for source in ('train', 'val')
                        for key in [k for k in selected if k.startswith(source + '/')][:args.limit]]
        else:
            selected = selected[:args.limit]
    if not selected:
        raise ValueError('No labeled images found in the selected split(s)')
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = Path(args.output or Path(args.dataset) / 'evaluation_results') / 'detection' / checkpoint.stem / split / timestamp / configuration
    output.mkdir(parents=True, exist_ok=False)
    predictions, ground_truth = {}, {}
    for index, key in enumerate(selected, 1):
        image = cv2.imread(str(available[key]), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f'Cannot read image: {available[key]}')
        height, width = image.shape[:2]
        new_h, new_w = max(1, round(height / args.downsample_factor)), max(1, round(width / args.downsample_factor))
        if (new_h, new_w) != (height, width):
            image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        scale = np.asarray([new_w / width, new_h / height, new_w / width, new_h / height])
        objects = annotations[key]
        ground_truth[key] = dict(boxes=np.asarray([obj['box'] for obj in objects], float).reshape(-1, 4) * scale,
                                 classes=np.asarray([obj['cls'] for obj in objects], int))
        boxes, scores, classes = infer(model, image, args, configuration)
        predictions[key] = dict(boxes=boxes, scores=scores, classes=classes)
        if args.save_predictions:
            destination = output / 'predictions' / (key + '.npz')
            destination.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(destination, **predictions[key])
        print(f'[{configuration} {index}/{len(selected)}] {key}', flush=True)
    write_csv(output / 'detection.csv', detection_rows(predictions, ground_truth, class_names or CLASS_NAMES))
    metadata = dict(arguments=vars(args), checkpoint=str(checkpoint), annotation_audit=audit,
        dataset_format=dataset_format, evaluated_images=selected,
        missing_images=sorted(set(annotations) - set(available)),
        matching='Any predicted box with IoU >= 0.5; labels ignored; each GT counts independently',
        recall_units='fraction, not percentage; empty when GT is zero',
        size_basis='GT area after full-image downsampling using actual rounded axis ratios',
        size_ranges='small [0,256), medium [256,1024), large [1024,4096), X_large >=4096',
        duplicate_rule='Within-class highest-confidence suppression at predicted-box IoU > 0.5')
    (output / 'evaluation_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Results: {output}', flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', '--model', '--checkpoint', nargs='+', required=True)
    parser.add_argument('--dataset', default=str(Path(__file__).resolve().parents[2] / 'xview-2018-DatasetNinja'))
    parser.add_argument('--split', choices=['train', 'val', 'both'], default='train',
                        help='DatasetNinja split; both pools the selected splits')
    parser.add_argument('--images', help='Override image root (single split only)')
    parser.add_argument('--annotations', help='Override DatasetNinja ann directory or original GeoJSON file')
    parser.add_argument('--output', help='Default: DATASET/evaluation_results; detection/ is added automatically')
    parser.add_argument('--configuration', nargs='+', choices=['standard','sahi'], default=['sahi'])
    add_inference_dimension_arguments(parser)
    parser.add_argument('--downsample-factor', '--downsample', type=float, default=1,
                        help='Divide image width and height by this factor BEFORE tiling; >=1')
    parser.add_argument('--conf', type=float, default=.001, help='Inference floor; recall uses all returned boxes')
    parser.add_argument('--iou', type=float, default=.5, help='Within-tile YOLO NMS IoU')
    parser.add_argument('--merge-iou', type=float, default=.5, help='Duplicate merging within each predicted class uses IoU > 0.5')
    parser.add_argument('--max-det', type=int, default=30000, help='Maximum returned detections per tile/image')
    parser.add_argument('--device', default=None)
    parser.add_argument('--limit', type=int, help='Evaluate first N labeled images per selected split for a smoke run')
    parser.add_argument('--save-predictions', action='store_true')
    args = parser.parse_args()
    try:
        resolve_inference_dimensions(args)
        if not math.isfinite(args.downsample_factor) or args.downsample_factor < 1:
            raise ValueError('--downsample-factor must be finite and >=1')
        if any(not 0 <= value <= 1 for value in (args.conf, args.iou, args.merge_iou)):
            raise ValueError('--conf, --iou and --merge-iou must be in [0,1]')
        if args.max_det < 1 or (args.limit is not None and args.limit < 1):
            raise ValueError('--max-det and --limit must be positive')
    except ValueError as error:
        parser.error(str(error))
    if (Path(args.dataset) / 'meta.json').is_file():
        dataset_format = 'datasetninja'
        splits = ('train', 'val') if args.split == 'both' else (args.split,)
        annotations, available, audit, keys, class_names = load_datasetninja(
            args.dataset, splits, images=args.images, annotations=args.annotations)
    else:
        if args.split != 'train':
            parser.error('Original GeoJSON layout supports only --split train; '
                         'use the DatasetNinja dataset for val/both')
        dataset_format, class_names = 'geojson', CLASS_NAMES
        annotations_path = Path(args.annotations or Path(args.dataset) / 'train_labels' / 'xView_train.geojson')
        image_root = Path(args.images or Path(args.dataset) / 'train_images')
        annotations, audit, keys = load_annotations(annotations_path)
        available = find_images(image_root)
    print(f'Annotation audit: {audit}; labeled images available: {len(set(annotations)&set(available))}', flush=True)
    for model in args.models:
        for configuration in args.configuration:
            run(model, annotations, available, audit, keys, args, configuration,
                class_names=class_names, split=args.split, dataset_format=dataset_format)


if __name__ == '__main__':
    main()
