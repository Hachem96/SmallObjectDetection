"""Prepare one xView class and combine it with already prepared VisDrone data."""
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import re

from common.visdrone_definitions import CLASS_NAMES as VISDRONE_NAMES
TILE_SAMPLING_POLICY = 'positive_sources_all_positives_negatives_capped_1to1_per_split_v1'
XVIEW_CROP_POLICY = 'full_tiles_edge_aligned_strict_boxes_v2'


def generate_xview_crops(image_width, image_height, crop_height, crop_width, overlap=.2):
    """Full-size tiles with final origins shifted to cover right/bottom strips."""
    if min(crop_height,crop_width)<=0:
        raise ValueError('Crop dimensions must be positive')
    if not 0<=overlap<1:
        raise ValueError('Overlap must be in [0,1)')
    stride_x,stride_y = round(crop_width*(1-overlap)),round(crop_height*(1-overlap))
    if min(stride_x,stride_y)<=0:
        raise ValueError('Overlap must leave a stride of at least one pixel')
    if image_width<crop_width or image_height<crop_height:
        return []
    def starts(length,size,stride):
        return sorted(set([*range(0,length-size+1,stride),length-size]))
    return [(x,y,x+crop_width,y+crop_height)
            for y in starts(image_height,crop_height,stride_y)
            for x in starts(image_width,crop_width,stride_x)]


def slug(value):
    return re.sub(r'[^a-z0-9]+', '-', value.lower()).strip('-')


def selected_boxes(document, class_id):
    boxes = []
    for obj in document['objects']:
        if obj.get('classId') != class_id:
            continue
        if obj.get('geometryType') != 'rectangle':
            raise ValueError('The selected class must use rectangle annotations')
        try:
            (x1, y1), (x2, y2) = obj['points']['exterior']
            x1, y1, x2, y2 = map(float, (x1, y1, x2, y2))
            if not all(math.isfinite(x) for x in (x1,y1,x2,y2)) or x1 == x2 or y1 == y2:
                continue
            boxes.append([min(x1,x2), min(y1,y2), max(x1,x2), max(y1,y2)])
        except (ValueError, TypeError, KeyError):
            continue
    return boxes


def select_sources(root, class_name, object_target, seed):
    """Select positive source images in filename order until the object target is reached."""
    root = Path(root)
    meta = json.loads((root / 'meta.json').read_text(encoding='utf-8'))
    classes = {c['title'].casefold(): c for c in meta['classes']}
    if class_name.casefold() not in classes:
        raise ValueError(f'Unknown xView class {class_name!r}. Available: {sorted(classes)}')
    cls = classes[class_name.casefold()]
    if cls['title'].casefold() in VISDRONE_NAMES:
        raise ValueError('Choose an additional class distinct from the ten VisDrone classes')
    records, count = [], 0
    for annotation in sorted((root / 'train' / 'ann').glob('*.json')):
        image = root / 'train' / 'img' / annotation.name[:-5]
        if not image.is_file():
            raise FileNotFoundError(f'Missing xView source image: {image}')
        document = json.loads(annotation.read_text(encoding='utf-8'))
        boxes = selected_boxes(document, cls['id'])
        if not boxes:
            continue
        records.append(dict(image=str(image.resolve()), annotation=str(annotation.resolve()),
                            source_id='train/' + image.name, object_count=len(boxes), boxes=boxes))
        count += len(boxes)
        if count >= object_target:
            break
    if count < object_target:
        raise ValueError(f'Requested {object_target} {cls["title"]} objects; only {count} available')
    if len(records) < 2:
        raise ValueError('Object target selects fewer than two source images; increase --num-objects for an 80/20 split')
    order = list(range(len(records)))
    random.Random(seed).shuffle(order)
    cut = max(1, min(len(order)-1, int(.8 * len(order))))
    train = set(order[:cut])
    for index, record in enumerate(records):
        record['split'] = 'train' if index in train else 'val'
    return cls, records, count


def sample_tiles(tiles, seed):
    """Keep every positive and sample at most one true negative per positive per split.

    A tile with no retained label but a visible piece of a selected-class object
    is not a negative. Sampling never duplicates tiles or crosses split boundaries.
    """
    summary = {}
    for offset, split in enumerate(('train', 'val')):
        candidates = [tile for tile in tiles if tile['split'] == split]
        positives = [tile for tile in candidates if tile['labels']]
        negatives = [tile for tile in candidates if not tile['labels'] and not tile['intersects_object']]
        selected = set(random.Random(seed + offset).sample(
            [tile['tile'] for tile in negatives], min(len(positives), len(negatives))))
        for tile in candidates:
            if tile['labels']:
                tile['selection_reason'] = 'positive'
            elif tile['intersects_object']:
                tile['selection_reason'] = 'partial_object_excluded'
            elif tile['tile'] in selected:
                tile['selection_reason'] = 'sampled_negative'
            else:
                tile['selection_reason'] = 'negative_not_sampled'
            tile['retained'] = tile['selection_reason'] in ('positive', 'sampled_negative')
        summary[split] = dict(candidate_tiles=len(candidates), positive_tiles=len(positives),
                              available_negative_tiles=len(negatives), kept_positive_tiles=len(positives),
                              kept_negative_tiles=len(selected),
                              discarded_negative_tiles=len(negatives)-len(selected),
                              excluded_partial_object_tiles=sum(
                                  tile['selection_reason'] == 'partial_object_excluded' for tile in candidates))
    return summary


def resolve_prepared_images(data_yaml, data, split):
    root = Path(data.get('path', data_yaml.parent))
    if not root.is_absolute():
        root = data_yaml.parent / root
    entries = data[split] if isinstance(data[split], list) else [data[split]]
    files = []
    for entry in entries:
        path = Path(entry)
        if not path.is_absolute():
            path = root / path
        if path.is_dir():
            files.extend(p for p in sorted(path.rglob('*'))
                         if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp'})
        elif path.suffix == '.txt' and path.is_file():
            for line in path.read_text(encoding='utf-8').splitlines():
                if line.strip():
                    image = Path(line.strip())
                    files.append(image if image.is_absolute() else path.parent / image)
        else:
            raise FileNotFoundError(f'Prepared {split} images not found: {path}')
    if not files:
        raise ValueError(f'No prepared VisDrone images in split {split}')
    return [p.resolve() for p in files]


def prepare_dataset(args, config):
    import cv2
    import yaml
    from fineTuning.common import box_inside_crop
    from fineTuning.rectangular_training import input_dimensions, validate_prepared_dataset
    from ultralytics.data.utils import img2label_paths

    height, width = input_dimensions(config)
    prepared = Path(config.get('prepared_dataset', config.get('prepared_datase', '')))
    vd_yaml = prepared / 'data.yaml'
    validate_prepared_dataset(vd_yaml, config)
    vd = yaml.safe_load(vd_yaml.read_text(encoding='utf-8'))
    names = vd['names']
    if isinstance(names, dict):
        names = [names[i] for i in range(len(names))]
    if [str(n).casefold() for n in names] != VISDRONE_NAMES:
        raise ValueError('prepared_dataset must contain the ten original VisDrone classes in their original order; '
                         'merged-class data cannot be used')
    vd_images = {split: resolve_prepared_images(vd_yaml, vd, split) for split in ('train','val')}
    if set(vd_images['train']) & set(vd_images['val']):
        raise ValueError('Prepared VisDrone train/val image paths overlap')
    for split, images in vd_images.items():
        for label_path in img2label_paths([str(p) for p in images]):
            label = Path(label_path)
            if not label.is_file():
                raise FileNotFoundError(f'Missing prepared VisDrone label: {label}')
            for line in label.read_text().splitlines():
                fields = line.split()
                if len(fields) != 5 or float(fields[0]) not in range(10):
                    raise ValueError(f'Invalid VisDrone YOLO label: {label}')
    cls, records, count = select_sources(args.xview, args.class_name, args.num_objects, config.get('seed',42))
    name = 'yolo26n-p2-s21222-xview-' + slug(cls['title'])
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = Path(args.xview) / 'prepared_training' / name / stamp
    output.mkdir(parents=True, exist_ok=False)
    names = VISDRONE_NAMES + [cls['title']]
    manifest = dict(schema_version=2, xview_root=str(Path(args.xview).resolve()),
                    class_name=cls['title'], datasetninja_class_id=cls['id'], training_class_id=10,
                    requested_objects=args.num_objects, selected_objects=count,
                    input_height=height, input_width=width, overlap=config['overlap'],
                    downsample_factor=args.downsample_factor, seed=config.get('seed',42),
                    selection_order='lexicographic positive annotation filenames; whole-image object count',
                    split_policy='seeded shuffle of source images; floor(0.8*N) train, remainder val',
                    crop_policy=XVIEW_CROP_POLICY, xview_crop_policy=XVIEW_CROP_POLICY,
                    tile_sampling_policy=TILE_SAMPLING_POLICY,
                    sources=records)
    # Persist selected IDs BEFORE decoding/cropping, including skipped/failed sources.
    manifest_path = output / 'source_manifest.json'
    def save_manifest():
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    save_manifest()
    (output / 'exclude_from_evaluation.txt').write_text(
        ''.join(record['source_id']+'\n' for record in records), encoding='utf-8')
    xv_images = {split: [] for split in ('train','val')}
    tile_counts = dict(train=0, val=0)
    tiles = []
    # Plan using actual decoded dimensions, without writing candidate negatives.
    for index, record in enumerate(records):
        image = cv2.imread(record['image'], cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f'Cannot read xView image: {record["image"]}')
        original_h, original_w = image.shape[:2]
        del image
        new_w = max(1, round(original_w / args.downsample_factor))
        new_h = max(1, round(original_h / args.downsample_factor))
        boxes = [dict(x1=b[0]*new_w/original_w, y1=b[1]*new_h/original_h,
                      x2=b[2]*new_w/original_w, y2=b[3]*new_h/original_h) for b in record['boxes']]
        record.update(original_size=[original_h,original_w], resized_size=[new_h,new_w],
                      tiles=0, retained_label_instances=0, candidate_tiles=0,
                      kept_positive_tiles=0, kept_negative_tiles=0,
                      discarded_negative_tiles=0, excluded_partial_object_tiles=0)
        split = record['split']
        for tile_index, crop in enumerate(generate_xview_crops(new_w,new_h,height,width,config['overlap'])):
            x1,y1,x2,y2 = crop
            labels = []
            intersects = False
            for box in boxes:
                intersects |= (box['x2'] > x1 and box['x1'] < x2 and box['y2'] > y1 and box['y1'] < y2)
                if box_inside_crop(box, crop):
                    xc = ((box['x1']+box['x2'])/2-x1)/width
                    yc = ((box['y1']+box['y2'])/2-y1)/height
                    bw, bh = (box['x2']-box['x1'])/width, (box['y2']-box['y1'])/height
                    labels.append(f'10 {xc:.8f} {yc:.8f} {bw:.8f} {bh:.8f}\n')
            tile = f'xv_{index:05d}_{Path(record["image"]).stem}_crop_{tile_index:05d}'
            tiles.append(dict(source_index=index, source_id=record['source_id'],split=split,
                              tile=tile, crop=crop, labels=labels, intersects_object=intersects))
            record['candidate_tiles'] += 1
        print(f'Planned xView [{index+1}/{len(records)}]: {record["source_id"]}, '
              f'{record["candidate_tiles"]} candidate tiles', flush=True)
    summary = sample_tiles(tiles, config.get('seed',42))
    manifest['tile_sampling_summary'] = summary
    for tile in tiles:
        record = records[tile['source_index']]
        if tile['retained']:
            record['tiles'] += 1
            record['retained_label_instances'] += len(tile['labels'])
            record['kept_positive_tiles' if tile['labels'] else 'kept_negative_tiles'] += 1
        else:
            record['discarded_negative_tiles' if tile['selection_reason'] == 'negative_not_sampled'
                   else 'excluded_partial_object_tiles'] += 1
    save_manifest()
    for split, counts in summary.items():
        print(f'[{split}] Keeping {counts["kept_positive_tiles"]} positive and '
              f'{counts["kept_negative_tiles"]} negative xView tiles '
              f'(available negatives: {counts["available_negative_tiles"]})', flush=True)
        if counts['positive_tiles'] == 0:
            raise ValueError(f'No selected-class labels survive strict cropping in {split}; '
                             f'increase --num-objects or change dimensions/downsampling. See {manifest_path}')
    retained_by_source = {}
    for tile in tiles:
        if tile['retained']:
            retained_by_source.setdefault(tile['source_index'], []).append(tile)
    with (output / 'tiles.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            'source_id','split','tile','x1','y1','x2','y2','objects','retained','selection_reason'])
        writer.writeheader()
        for tile in tiles:
            x1,y1,x2,y2 = tile['crop']
            image_path = output / 'images' / tile['split'] / (tile['tile']+'.jpg')
            writer.writerow(dict(source_id=tile['source_id'],split=tile['split'],
                                 tile=str(image_path.resolve()), x1=x1,y1=y1,x2=x2,y2=y2,
                                 objects=len(tile['labels']),retained=tile['retained'],
                                 selection_reason=tile['selection_reason']))
        for index, selected in retained_by_source.items():
            record = records[index]
            image = cv2.imread(record['image'], cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f'Cannot read xView image: {record["image"]}')
            original_h, original_w = image.shape[:2]
            new_h, new_w = record['resized_size']
            if (new_w,new_h) != (original_w,original_h):
                image = cv2.resize(image, (new_w,new_h), interpolation=cv2.INTER_AREA)
            split = record['split']
            for tile in selected:
                x1,y1,x2,y2 = tile['crop']
                image_path = output / 'images' / split / (tile['tile']+'.jpg')
                label_path = output / 'labels' / split / (tile['tile']+'.txt')
                image_path.parent.mkdir(parents=True,exist_ok=True)
                label_path.parent.mkdir(parents=True,exist_ok=True)
                if not cv2.imwrite(str(image_path), image[y1:y2,x1:x2]):
                    raise OSError(f'Cannot write {image_path}')
                label_path.write_text(''.join(tile['labels']), encoding='utf-8')
                xv_images[split].append(image_path.resolve())
                tile_counts[split] += len(tile['labels'])
            print(f'Prepared xView [{index+1}/{len(records)}]: {record["source_id"]}, '
                  f'{record["tiles"]} tiles, {record["retained_label_instances"]} labels', flush=True)
    domains = {}
    for split in ('train','val'):
        images = vd_images[split] + xv_images[split]
        for image in vd_images[split]:
            domains[str(image)] = 'visdrone'
        for image in xv_images[split]:
            domains[str(image)] = 'xview'
        (output / (split+'.txt')).write_text(''.join(str(p)+'\n' for p in images), encoding='utf-8')
    data = dict(path=str(output.resolve()), train='train.txt', val='val.txt', names=names,
                input_height=height, input_width=width, crop_overlap=config['overlap'],
                crop_policy='full_tiles_strict_boxes_v1', domain_by_image=domains,
                xview_crop_policy=XVIEW_CROP_POLICY,
                tile_sampling_policy=TILE_SAMPLING_POLICY,
                source_manifest=str(manifest_path.resolve()))
    data_yaml = output / 'data.yaml'
    data_yaml.write_text(yaml.safe_dump(data,sort_keys=False), encoding='utf-8')
    manifest.update(status='prepared', xview_tile_labels=tile_counts,
                    visdrone_tiles={s:len(v) for s,v in vd_images.items()},
                    xview_tiles={s:len(v) for s,v in xv_images.items()})
    save_manifest()
    return data_yaml, manifest_path, name
