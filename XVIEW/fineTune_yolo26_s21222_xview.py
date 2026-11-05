"""Train ten VisDrone classes plus one partially labeled xView class."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from XVIEW.finetune_xview_data import prepare_dataset, VISDRONE_NAMES


def parse_bool(value):
    if isinstance(value, bool):
        return value
    if value.lower() in ('true','yes','1'):
        return True
    if value.lower() in ('false','no','0'):
        return False
    raise argparse.ArgumentTypeError('Expected true or false')


def validate_joint_resume_metadata(data, checkpoint_names):
    """Reject base VisDrone checkpoints before indexing joint-dataset metadata."""
    message = ('--resume-training requires a checkpoint from an existing 11-class VisDrone+xView run. '
               'For a new excavator/class training run initialized from VisDrone weights, '
               'keep --weights and remove --resume-training. To continue an existing joint run, '
               'use that run\'s weights/last.pt or weights/last-resumable.pt.')
    if not isinstance(data,dict):
        raise ValueError(message + ' The saved data YAML is not a dataset mapping.')
    names = data.get('names',[])
    if isinstance(names,dict):
        names = [names.get(i,names.get(str(i))) for i in range(len(names))]
    if (not isinstance(names,list) or len(names)!=11
            or [str(n).casefold() for n in names[:10]]!=VISDRONE_NAMES
            or names!=checkpoint_names):
        raise ValueError(message + ' Checkpoint/dataset class names do not describe the joint model.')
    if not data.get('source_manifest') or not data.get('domain_by_image'):
        raise ValueError(message + ' The saved dataset lacks source_manifest or domain_by_image.')


def resume_joint_training(args):
    """Reuse the checkpoint's data and recipe; never prepare a new source split."""
    import yaml
    from ultralytics import YOLO
    from fineTuning.fineTune_yolo26_s21222 import (
        configure_training_callbacks, resume_epoch_target, save_fine_tuned_checkpoint,
        EXPECTED_HEAD_STRIDES,
    )
    from fineTuning.rectangular_training import validate_prepared_dataset
    from XVIEW.masked_training import DatasetMaskedTrainer

    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Resume checkpoint not found: {checkpoint}')
    model = YOLO(str(checkpoint), task='detect')
    ckpt = model.ckpt
    if not ckpt or ckpt.get('epoch',-1) < 0 or ckpt.get('optimizer') is None:
        raise ValueError('Checkpoint has no resumable epoch/optimizer state. '
                         'Use weights/last.pt or weights/last-resumable.pt from this trainer.')
    saved = ckpt['train_args']
    data_yaml = Path(saved['data']).resolve()
    data = yaml.safe_load(data_yaml.read_text(encoding='utf-8'))
    validate_joint_resume_metadata(data,[model.names[i] for i in range(len(model.names))])
    manifest_path = Path(data['source_manifest'])
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    names = data['names']
    names = names if isinstance(names,list) else [names[i] for i in range(len(names))]
    if (len(names) != 11 or [model.names[i] for i in range(len(model.names))] != names
            or [n.casefold() for n in names[:10]] != VISDRONE_NAMES
            or not data.get('domain_by_image')
            or tuple(int(s) for s in model.model.stride.tolist()) != EXPECTED_HEAD_STRIDES
            or model.model.yaml.get('scale') != 'n'):
        raise ValueError('Resume requires a matching 11-class joint s21222 checkpoint and dataset')
    # Optional selection flags may be repeated, but cannot change the original dataset.
    checks = [(args.class_name,manifest['class_name'],'class-name'),
              (args.num_objects,manifest['requested_objects'],'num-objects'),
              (args.downsample_factor,manifest['downsample_factor'],'downsample-factor'),
              (args.height,data['input_height'],'height'),
              (args.width,data['input_width'],'width'),
              (args.overlap,data['crop_overlap'],'overlap')]
    for requested,original,label in checks:
        if requested is not None and str(requested).casefold() != str(original).casefold():
            raise ValueError(f'--{label} cannot change on resume (saved value: {original})')
    if args.prepared_data and Path(args.prepared_data).resolve() != data_yaml:
        raise ValueError('--prepared-data cannot change on resume')
    if args.xview and Path(args.xview).resolve() != Path(manifest['xview_root']).resolve():
        raise ValueError('--xview cannot change on resume')
    config = dict(input_height=data['input_height'],input_width=data['input_width'],
                  overlap=data['crop_overlap'])
    recipe_path = checkpoint.parent.parent / 'training_recipe.json'
    if recipe_path.is_file():
        config.update(json.loads(recipe_path.read_text(encoding='utf-8'))['config'])
    validate_prepared_dataset(data_yaml,config)
    target = args.epochs if args.epochs is not None else saved['epochs']
    target = resume_epoch_target(dict(epochs=target),ckpt)
    train_args = dict(data=str(data_yaml),resume=str(checkpoint),epochs=target)
    for key in ('batch','device'):
        if getattr(args,key) is not None:
            train_args[key] = getattr(args,key)
    configure_training_callbacks(model,train_args,config)
    print(f'Resuming {checkpoint}\nNext epoch: {ckpt["epoch"]+2}; total target: {target}\n'
          f'Reusing data: {data_yaml}\nSource manifest: {manifest_path}',flush=True)
    # Original optimizer/LR settings, run directory and augmentations come from
    # checkpoint train_args; only the explicit runtime options above can change.
    model.train(trainer=DatasetMaskedTrainer,**train_args)
    return save_fine_tuned_checkpoint(model)


def build_model(data, run_dir, checkpoint=None, p2_yaml=None):
    from ultralytics import YOLO
    from fineTuning.fineTune_yolo26_s21222 import create_model_yaml, EXPECTED_HEAD_STRIDES, BACKBONE_CONVS
    model_yaml = create_model_yaml(run_dir / 'architecture', len(data['names']), p2_yaml)
    model = YOLO(str(model_yaml), task='detect')
    names = data['names']
    model.model.names = names if isinstance(names, dict) else dict(enumerate(names))
    if checkpoint:
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f'Checkpoint not found: {checkpoint}')
        source = YOLO(str(checkpoint), task='detect')
        graph = source.model.yaml
        standard_backbone = deepcopy(model.model.yaml['backbone'])
        standard_backbone[1][3][2] = 2
        strides = tuple(int(s) for s in source.model.stride.tolist())
        standard_p2 = strides == (4,8,16,32) and graph['backbone'] == standard_backbone
        modified_p2 = strides == EXPECTED_HEAD_STRIDES and graph['backbone'] == model.model.yaml['backbone']
        if (graph.get('scale') != 'n' or not graph.get('end2end') or graph.get('reg_max') != 1
                or not (standard_p2 or modified_p2)
                or graph['head'] != model.model.yaml['head']):
            raise ValueError('Initialization requires nano YOLO26-P2 or YOLO26-P2-s21222 weights')
        source_names = source.model.names
        source_names = [source_names[i] for i in range(len(source_names))]
        visdrone_head = [str(n).casefold() for n in source_names[:10]] == VISDRONE_NAMES
        if modified_p2 and not visdrone_head:
            raise ValueError('Checkpoint must contain the ten original VisDrone classes in order')
        if visdrone_head and len(source_names) not in (10,11):
            raise ValueError('Checkpoint must contain 10 or 11 classes')
        if visdrone_head and len(source_names) == 11 and source_names[10].casefold() != model.model.names[10].casefold():
            raise ValueError('Checkpoint xView class differs from the requested class')
        model.load(str(checkpoint))
        # Explicitly preserve old output channels even on releases without name remapping.
        import torch
        with torch.no_grad():
            src_head, dst_head = source.model.model[-1], model.model.model[-1]
            for branch in ('cv3','one2one_cv3'):
                for src, dst in zip(getattr(src_head,branch), getattr(dst_head,branch)):
                    if not visdrone_head:
                        continue  # Generic checkpoint class indices must never be copied as VisDrone indices.
                    if src[-1].weight.shape[1:] != dst[-1].weight.shape[1:]:
                        raise ValueError('Incompatible classification channel widths')
                    nc = len(source_names)
                    dst[-1].weight[:nc].copy_(src[-1].weight)
                    dst[-1].bias[:nc].copy_(src[-1].bias)
        if visdrone_head:
            print(f'Fine-tuning from {checkpoint}; existing classification output channels preserved.')
        else:
            print(f'Initializing new s21222 run from {checkpoint}; compatible weights transferred, '
                  'classification outputs transferred only where names and shapes match.')
    else:
        print('Training from scratch: random initialization, no pretrained checkpoint loaded.')
    if tuple(int(s) for s in model.model.stride.tolist()) != EXPECTED_HEAD_STRIDES:
        raise RuntimeError('Modified detection strides are incorrect')
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(HERE / 'finetune_xview_config.yaml'))
    parser.add_argument('--checkpoint', '--weights', help='Nano P2 or s21222 initialization weights; omit for random initialization')
    parser.add_argument('--resume-training','--resum-training','--resum--training',
                        type=parse_bool,nargs='?',const=True,default=False,
                        help='Restore model, optimizer, scaler, loss schedule and epoch from --checkpoint')
    parser.add_argument('--class-name', help='DatasetNinja class title, e.g. building; required for new runs')
    parser.add_argument('--num-objects', type=int, help='Target number of xView source objects; required for new runs')
    parser.add_argument('--xview', help='Default: sibling xview-2018-DatasetNinja directory')
    parser.add_argument('--height', '--input-height', type=int)
    parser.add_argument('--width', '--input-width', type=int)
    parser.add_argument('--overlap', type=float)
    parser.add_argument('--downsample-factor', type=float, help='Default 1; on resume, reuse original factor')
    parser.add_argument('--epochs', type=int, help='Total epoch target, including already completed epochs on resume')
    parser.add_argument('--batch', type=int)
    parser.add_argument('--device')
    parser.add_argument('--p2-yaml')
    parser.add_argument('--output-root', default=str(HERE.parents[1] / 'weights' / 'customSolutions'))
    parser.add_argument('--prepare-only', action='store_true', help='Prepare data and manifests without training')
    parser.add_argument('--prepared-data', help='Reuse this script\'s combined data.yaml, with matching settings')
    args = parser.parse_args()
    if args.resume_training:
        if not args.checkpoint:
            parser.error('--checkpoint is required with --resume-training true')
        if args.prepare_only or args.p2_yaml:
            parser.error('Resume reuses the saved architecture/data; omit --prepare-only and --p2-yaml')
        resume_joint_training(args)
        return
    if args.class_name is None or args.num_objects is None:
        parser.error('--class-name and --num-objects are required for a new run')
    if args.downsample_factor is None:
        args.downsample_factor = 1
    if args.xview is None:
        args.xview = str(HERE.parents[1] / 'xview-2018-DatasetNinja')
    if args.num_objects < 1 or not math.isfinite(args.downsample_factor) or args.downsample_factor < 1:
        parser.error('--num-objects must be positive and --downsample-factor finite and >=1')
    if args.checkpoint and not Path(args.checkpoint).is_file():
        parser.error(f'Checkpoint not found: {args.checkpoint}')
    import yaml
    from fineTuning.common import load_config, build_train_arguments
    from fineTuning.fineTune_yolo26_s21222 import configure_training_callbacks, save_fine_tuned_checkpoint
    from fineTuning.rectangular_training import input_dimensions, validate_prepared_dataset
    from XVIEW.masked_training import DatasetMaskedTrainer
    config = load_config(args.config)
    for flag, key in [('height','input_height'),('width','input_width'),('overlap','overlap'),
                      ('epochs','epochs'),('batch','batch'),('device','device')]:
        if getattr(args,flag) is not None:
            config[key] = getattr(args,flag)
    config.setdefault('overlap',.2)
    input_dimensions(config)
    if not 0 <= config['overlap'] < 1:
        parser.error('--overlap must be in [0,1)')
    if config.get('epochs',100) < 1:
        parser.error('epochs must be positive')
    if args.prepared_data:
        from XVIEW.finetune_xview_data import slug, TILE_SAMPLING_POLICY, XVIEW_CROP_POLICY
        data_yaml = Path(args.prepared_data).resolve()
        validate_prepared_dataset(data_yaml,config)
        data = yaml.safe_load(data_yaml.read_text(encoding='utf-8'))
        manifest_path = Path(data['source_manifest'])
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest.get('tile_sampling_policy') != TILE_SAMPLING_POLICY:
            raise ValueError('Prepared data does not use the current 1:1 negative tile sampling policy. '
                             'Omit --prepared-data to regenerate it.')
        if (manifest.get('xview_crop_policy') != XVIEW_CROP_POLICY
                or data.get('xview_crop_policy') != XVIEW_CROP_POLICY):
            raise ValueError('Prepared xView data does not cover the right/bottom image strips. '
                             'Omit --prepared-data to regenerate it with edge-aligned full tiles.')
        if (manifest['class_name'].casefold() != args.class_name.casefold()
                or manifest['requested_objects'] != args.num_objects
                or manifest['downsample_factor'] != args.downsample_factor
                or Path(manifest['xview_root']).resolve() != Path(args.xview).resolve()
                or manifest['seed'] != config.get('seed',42)):
            raise ValueError('Reused dataset has different source selection/class/downsampling settings')
        name = 'yolo26n-p2-s21222-xview-' + slug(manifest['class_name'])
    else:
        data_yaml, manifest_path, name = prepare_dataset(args,config)
        data = yaml.safe_load(data_yaml.read_text(encoding='utf-8'))
    print(f'Prepared data: {data_yaml}\nSource exclusion manifest: {manifest_path}',flush=True)
    if args.prepare_only:
        return
    if len(data['names']) != 11 or not data.get('domain_by_image'):
        raise ValueError('Expected an 11-class dataset with explicit image-domain provenance')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run_dir = Path(args.output_root) / name / stamp
    run_dir.mkdir(parents=True,exist_ok=False)
    from ultralytics.utils.torch_utils import init_seeds
    init_seeds(config.get('seed',42), deterministic=config.get('deterministic',True))
    model = build_model(data,run_dir,args.checkpoint,args.p2_yaml)
    shutil.copy2(manifest_path,run_dir / 'source_manifest.json')
    (run_dir / 'training_recipe.json').write_text(json.dumps(dict(
        arguments=vars(args), config=config, data=str(data_yaml.resolve()),
        source_manifest=str(manifest_path.resolve()),
        visdrone_class_weights=[1]*10+[0], xview_class_weights=[0]*10+[1],
        augmentation_policy='no mosaic, mixup, cutmix or copy_paste; per-image domains preserved'),indent=2),encoding='utf-8')
    train_args = build_train_arguments(config)
    train_args.update(data=str(data_yaml),project=str(run_dir.parent),name=run_dir.name,
                      exist_ok=True,pretrained=bool(args.checkpoint),mosaic=0.,mixup=0.,cutmix=0.,copy_paste=0.,
                      single_cls=False,classes=None,freeze=None,compile=False)
    configure_training_callbacks(model,train_args,config)
    model.train(trainer=DatasetMaskedTrainer,**train_args)
    save_fine_tuned_checkpoint(model)


if __name__ == '__main__':
    main()
