"""Evaluate a ten-class VisDrone checkpoint with original and merged labels."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from common.evaluation_dimensions import add_inference_dimension_arguments, crop_dimensions, resolve_inference_dimensions
from common.visdrone_definitions import CLASS_NAMES, NUM_CLASSES, SIZE_RANGES, MERGED_CLASS_NAMES, ORIGINAL_TO_MERGED
from common.visdrone_data import (
    box_iou, class_aware_nms, load_visdrone_ground_truth, generate_crops,
    crop_ground_truth, prepare_tiled_ground_truth,
)
from eval.inference import predict_standard, predict_tiled, compute_ap
from eval.full_scores import make_model, predict
from eval.examineClassification import validate_prediction
from eval.visdrone_reports import save_evaluation

DEFAULT_OUTPUT = ROOT.parent / 'evaluation_results'


def evaluate_predictions(predictions, ground_truth, *, output_dir, classification_conf=.5):
    return save_evaluation(output_dir, predictions, ground_truth, classification_conf)


def run_model(model_path, image_dir, annotation_dir, output_dir, configuration,
              overlap=.2, crop_size=640, prediction_conf=.001, prediction_iou=.5,
              merge_iou=.5, device=None, min_visible_fraction=.5,
              reuse_predictions=False, crop_height=None, crop_width=None, imgsz=None,
              classification_conf=.5, *, model_factory=make_model, result_name=None,
              quantization=None):
    """Preserve the training/CLI interface; export only the official reports.

    Raw full-score prediction caches are stored separately from report folders.
    All annotated GT are evaluated, including objects split across SAHI tiles.
    """
    crop_size = crop_dimensions(crop_size, crop_height, crop_width)
    imgsz = crop_size if imgsz is None else imgsz
    generate_crops(crop_size[1], crop_size[0], crop_size, overlap)
    if configuration not in ('standard', 'sahi'):
        raise ValueError(f'Unknown configuration: {configuration}')
    for label, value in [('prediction_conf', prediction_conf), ('prediction_iou', prediction_iou),
                         ('merge_iou', merge_iou), ('classification_conf', classification_conf),
                         ('min_visible_fraction', min_visible_fraction)]:
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f'{label} must be finite and in [0, 1]')
    output_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT
    checkpoint = Path(model_path)
    result_name = result_name or checkpoint.stem
    result_dir = output_dir / result_name / configuration
    cache_dir = output_dir / '.prediction_cache' / result_name / configuration
    signature = dict(model=str(checkpoint.resolve()), images=str(Path(image_dir).resolve()),
        annotations=str(Path(annotation_dir).resolve()), configuration=configuration,
        crop_size=list(crop_size), imgsz=list(imgsz) if isinstance(imgsz, (tuple, list)) else imgsz,
        overlap=overlap, prediction_conf=prediction_conf, prediction_iou=prediction_iou,
        merge_iou=merge_iou, full_class_scores=True)
    if quantization is not None:
        signature['quantization'] = quantization
    if checkpoint.is_file():
        signature.update(model_bytes=checkpoint.stat().st_size, model_mtime_ns=checkpoint.stat().st_mtime_ns)
    ground_truth = load_visdrone_ground_truth(annotation_dir, image_dir)
    if not ground_truth:
        raise RuntimeError('No VisDrone ground-truth annotations were loaded')
    if reuse_predictions:
        config_path = cache_dir / 'configuration.json'
        if not config_path.is_file():
            raise ValueError(f'No compatible full-score cache at {cache_dir}; run inference first')
        if json.loads(config_path.read_text(encoding='utf-8')) != signature:
            raise ValueError('Prediction cache configuration differs; rerun without --reuse-predictions')
        predictions = np.load(cache_dir / 'predictions.npy', allow_pickle=True).item()
        if set(ground_truth) - set(predictions):
            raise ValueError('Prediction cache is missing annotated images')
        for key, pred in predictions.items():
            validate_prediction(pred, key)
    else:
        model, predictor = model_factory(str(model_path))
        args = SimpleNamespace(crop_size=crop_size, imgsz=imgsz, overlap=overlap,
                               conf=prediction_conf, iou=prediction_iou, device=device, merge_iou=merge_iou)
        predictions = {}
        files = {p.stem: p for p in Path(image_dir).iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png')}
        for index, key in enumerate(ground_truth, 1):
            image = cv2.imread(str(files[key]))
            if image is None:
                raise RuntimeError(f'Unable to read {files[key]}')
            predictions[key] = predict(model, predictor, image, args, configuration, sys.modules[__name__])
            if index % 25 == 0:
                print(f'[{index}/{len(ground_truth)}] inference', flush=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(cache_dir / 'predictions.npy', predictions, allow_pickle=True)
        (cache_dir / 'configuration.json').write_text(json.dumps(signature, indent=2), encoding='utf-8')
    print(f'Evaluating {len(ground_truth)} images; reports: {result_dir}', flush=True)
    return evaluate_predictions(predictions, ground_truth, output_dir=result_dir,
                                classification_conf=classification_conf)

def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reuse-predictions", action="store_true",
        help="Skip inference and evaluate the trusted full-score cache under output/.prediction_cache/",
    )

    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help=(
            "YOLO26 checkpoint paths. "
            "Example: yolo26n.pt yolo26s.pt"
        ),
    )

    parser.add_argument(
        "--images",
        required=True,
        help="VisDrone images directory",
    )

    parser.add_argument(
        "--annotations",
        required=True,
        help="Original VisDrone annotations directory",
    )

    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
    )

    parser.add_argument(
        "--configuration",
        nargs="+",
        default=["standard", "sahi"],
        choices=["standard", "sahi"],
    )

    add_inference_dimension_arguments(parser)
    parser.add_argument(
        "--min-visible-fraction", type=float, default=0.5,
        help="Legacy input in [0, 1]; official reports evaluate all annotated GT",
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.001,
        help=(
            "Inference confidence threshold. "
            "Use a low value for AP evaluation."
        ),
    )

    parser.add_argument(
        "--iou",
        type=float,
        default=0.5,
        help="YOLO NMS IoU threshold",
    )

    parser.add_argument(
        "--merge-iou",
        type=float,
        default=0.5,
        help="Duplicate merging within each predicted class uses IoU > 0.5",
    )

    parser.add_argument(
        "--device",
        default=None,
        help="CUDA device, e.g. 0 or cuda:0",
    )

    parser.add_argument("--classification-conf", type=float, default=.5,
                        help="Legacy compatibility option; classification matrices use the maximum class score without a confidence cutoff")
    return parser


def run_cli(parser, args, evaluate=run_model):
    if not 0 <= args.classification_conf <= 1:
        parser.error("--classification-conf must be in [0, 1]")
    try:
        resolve_inference_dimensions(args)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))

    if not 0.0 <= args.min_visible_fraction <= 1.0:
        parser.error("--min-visible-fraction must be in [0, 1]")

    for model_path in args.models:

        for configuration in args.configuration:

            evaluate(
                model_path=model_path,
                image_dir=args.images,
                annotation_dir=args.annotations,
                output_dir=args.output,
                configuration=configuration,
                overlap=args.overlap,
                crop_height=args.crop_height,
                crop_width=args.crop_width,
                imgsz=args.imgsz,
                prediction_conf=args.conf,
                prediction_iou=args.iou,
                merge_iou=args.merge_iou,
                device=args.device,
                min_visible_fraction=args.min_visible_fraction,
                reuse_predictions=args.reuse_predictions,
                classification_conf=args.classification_conf,
            )


def main():
    parser = build_parser()
    run_cli(parser, parser.parse_args())


if __name__ == "__main__":
    main()
