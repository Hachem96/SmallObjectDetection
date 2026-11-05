"""Evaluate fine-tuned checkpoints separately on original VisDrone classes and the held-out xView target."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from common.evaluation_dimensions import add_inference_dimension_arguments, resolve_inference_dimensions
from XVIEW.data import portable_path, exclusion_manifests, load_xview, load_visdrone, model_class_mapping
from XVIEW.finetune_xview_data import VISDRONE_NAMES
from XVIEW.inference import predict_dataset
from XVIEW.reporting import save_dataset_reports, write_csv

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models','--checkpoints',nargs='+',required=True)
    parser.add_argument('--class-name','--target-class',required=True)
    parser.add_argument('--xview',default=str(HERE.parents[1]/'xview-2018-DatasetNinja'))
    parser.add_argument('--visdrone-root',default=str(HERE.parents[1]/'visDrone'))
    parser.add_argument('--visdrone-images')
    parser.add_argument('--visdrone-annotations')
    parser.add_argument('--source-manifest',nargs='+',help='Extra exclusion manifests; also used if checkpoint metadata was moved')
    add_inference_dimension_arguments(parser)
    parser.add_argument('--downsample-factor','--xview-downsample-factor',type=float,default=1)
    parser.add_argument('--configuration',nargs='+',choices=['sahi','standard'],default=['sahi'])
    parser.add_argument('--conf',type=float,default=.001,help='Inference floor; recall uses all returned boxes in the dataset class scope')
    parser.add_argument('--classification-conf',type=float,default=.5,help='Legacy compatibility option; classification matrices use the maximum class score without a cutoff')
    parser.add_argument('--iou',type=float,default=.5,help='YOLO inference NMS IoU')
    parser.add_argument('--merge-iou',type=float,default=.5,help='Duplicate merging within each predicted class uses IoU > 0.5')
    parser.add_argument('--max-det',type=int,default=30000)
    parser.add_argument('--device')
    parser.add_argument('--limit',type=int,help='First N held-out images per dataset, for a smoke run')
    parser.add_argument('--output',help='Default: XVIEW_DATASET/evaluation_results; fineTuningModel/ is added automatically')
    parser.add_argument('--save-predictions',action='store_true')
    args = parser.parse_args()
    if args.class_name.strip().casefold() in VISDRONE_NAMES:
        parser.error('The extra xView target must differ from the ten VisDrone class names')
    args.xview = str(portable_path(args.xview))
    args.visdrone_root = str(portable_path(args.visdrone_root))
    for key in ('config','visdrone_images','visdrone_annotations','output'):
        if getattr(args,key) is not None:
            setattr(args,key,str(portable_path(getattr(args,key))))
    try:
        resolve_inference_dimensions(args)
        if not math.isfinite(args.downsample_factor) or args.downsample_factor<1:
            raise ValueError('--downsample-factor must be finite and >=1')
        if any(not 0<=v<=1 for v in (args.conf,args.classification_conf,args.iou,args.merge_iou)):
            raise ValueError('Confidence and NMS thresholds must be in [0,1]')
        if args.max_det<1 or (args.limit is not None and args.limit<1):
            raise ValueError('--max-det and --limit must be positive')
    except ValueError as error:
        parser.error(str(error))
    args.models = [str(portable_path(path)) for path in args.models]
    for path in args.models:
        if not Path(path).is_file():
            raise FileNotFoundError(f'Checkpoint not found: {path}')
    excluded,manifests = exclusion_manifests(args.models,args.source_manifest,args.xview,args.class_name)
    xv_paths,xv_gt,audit,target = load_xview(args.xview,args.class_name,excluded,args.limit)
    vd_root = Path(args.visdrone_root)/'VisDrone2019-DET-test-dev'
    vd_paths,vd_gt = load_visdrone(args.visdrone_images or vd_root/'images',
                                  args.visdrone_annotations or vd_root/'annotations',args.limit)
    print(f'Holdout: {len(vd_paths)} VisDrone test images and {len(xv_paths)} positive xView images; '
          f'{len(excluded)} excluded xView source IDs. Audit: {audit}',flush=True)
    from ultralytics import YOLO
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    for checkpoint in args.models:
        model = YOLO(checkpoint,task='detect')
        mapping = model_class_mapping(model.names,target)
        model_tag = Path(checkpoint).stem
        for configuration in args.configuration:
            output = Path(args.output or Path(args.xview)/'evaluation_results')/'fineTuningModel'/model_tag/timestamp/configuration
            output.mkdir(parents=True,exist_ok=False)
            cache = output/'predictions' if args.save_predictions else None
            vd_pred,vd_scaled,vd_rows = predict_dataset(model,vd_paths,vd_gt,mapping,args,configuration,1,cache)
            xv_pred,xv_scaled,xv_rows = predict_dataset(model,xv_paths,xv_gt,mapping,args,configuration,args.downsample_factor,cache)
            save_dataset_reports(output/'visdrone',vd_pred,vd_scaled,dict(enumerate(VISDRONE_NAMES)),args.classification_conf,'visdrone')
            save_dataset_reports(output/'xview',xv_pred,xv_scaled,{10:target},args.classification_conf,'xview')
            write_csv(output/'images_evaluated.csv',vd_rows+xv_rows)
            metadata = dict(arguments=vars(args),checkpoint=checkpoint,target_class=target,
                checkpoint_to_evaluation_classes=mapping,configuration=configuration,
                exclusion_manifests=manifests,excluded_source_ids=sorted(excluded),xview_audit=audit,
                evaluated_visdrone_ids=list(vd_paths),evaluated_xview_ids=list(xv_paths),
                size_basis='VisDrone original pixels; xView pixels after full-image downsampling before tiling/model resizing',
                size_ranges='small [0,256), medium [256,1024), large [1024,4096), X_large >=4096',
                detection_recall='any-box GT coverage, IoU >=.5; only dataset-annotated output classes; detected GT / GT',
                class_aware_AP='IoU >= .50:.05:.95; size AP ignores unmatched boxes outside the predicted-area range; macro class mean',
                classification='Highest-IoU matching box, IoU > .5, maximum-score class, no cutoff; visibility groups use GT-only recall/accuracy; tuned matrices separate',
                annotation_scope='VisDrone 10 classes; xView selected class only; all metrics exclude outputs outside the dataset class scope',
                GT_scope='all valid objects, including tile-boundary/oversized objects; no crop-eligibility exclusion',
                classification_size_scope='GT area selects size; only GT in that size participate',
                precision_recall_confidence=args.classification_conf,
                common_holdout='union of discovered and explicit source manifests across all requested models',
                xview_population='remaining train images with at least one valid target object; no unlabeled val or sampled negatives')
            (output/'evaluation_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
            print(f'Results: {output}',flush=True)


if __name__=='__main__':
    main()
