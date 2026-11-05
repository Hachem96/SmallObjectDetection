"""xView class definitions and native/DatasetNinja annotation readers."""
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from XVIEW.finetune_xview_data import VISDRONE_NAMES, selected_boxes

# Native IDs and names from DIUx-xView/xView1_baseline/xview_class_labels.txt.
CLASS_NAMES = dict(zip(
    [11,12,13,15,17,18,19,20,21,23,24,25,26,27,28,29,32,33,34,35,36,37,38,
     40,41,42,44,45,47,49,50,51,52,53,54,55,56,57,59,60,61,62,63,64,65,66,
     71,72,73,74,76,77,79,83,84,86,89,91,93,94],
    ['Fixed-wing Aircraft','Small Aircraft','Passenger/Cargo Plane','Helicopter',
     'Passenger Vehicle','Small Car','Bus','Pickup Truck','Utility Truck','Truck',
     'Cargo Truck','Truck Tractor w/ Box Trailer','Truck Tractor','Trailer',
     'Truck Tractor w/ Flatbed Trailer','Truck Tractor w/ Liquid Tank','Crane Truck',
     'Railway Vehicle','Passenger Car','Cargo/Container Car','Flat Car','Tank car',
     'Locomotive','Maritime Vessel','Motorboat','Sailboat','Tugboat','Barge',
     'Fishing Vessel','Ferry','Yacht','Container Ship','Oil Tanker','Engineering Vehicle',
     'Tower crane','Container Crane','Reach Stacker','Straddle Carrier','Mobile Crane',
     'Dump Truck','Haul Truck','Scraper/Tractor','Front loader/Bulldozer','Excavator',
     'Cement Mixer','Ground Grader','Hut/Tent','Shed','Building','Aircraft Hangar',
     'Damaged Building','Facility','Construction Site','Vehicle Lot','Helipad',
     'Storage Tank','Shipping container lot','Shipping Container','Pylon','Tower']))
ATTRIBUTE_ALIASES = {'occlusion': ('occlusion', 'occluded'),
                     'truncation': ('truncation', 'truncated'),
                     'out_of_view': ('out_of_view', 'outofview', 'out-of-view')}


def load_annotations(path):
    """Keep only pixel boxes and true classes; geospatial polygons are not pixel boxes."""
    with open(path, encoding='utf-8') as stream:
        document = json.load(stream)
    images = defaultdict(list)
    counts, keys = Counter(), Counter()
    for feature in document['features']:
        props = feature.get('properties', {})
        keys.update(props.keys())
        image_id = str(props.get('image_id', ''))
        if not image_id:
            counts['missing_image_id'] += 1
            continue
        images[Path(image_id).name]  # Preserve images with zero valid boxes.
        try:
            cls = int(props['type_id'])
            raw = props['bounds_imcoords']
            box = [float(x) for x in (raw.split(',') if isinstance(raw, str) else raw)]
            if len(box) != 4 or not all(math.isfinite(x) for x in box):
                raise ValueError('invalid box')
            if box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError('degenerate box')
        except (KeyError, TypeError, ValueError):
            counts['invalid_box_or_class'] += 1
            continue
        if cls not in CLASS_NAMES:
            counts['unknown_class'] += 1
            continue
        attrs = {}
        for axis, aliases in ATTRIBUTE_ALIASES.items():
            value = next((props[k] for k in aliases if props.get(k) is not None), None)
            attrs[axis] = str(value) if value is not None else 'unknown'
        images[Path(image_id).name].append(dict(box=box, cls=cls, attrs=attrs))
        counts['valid_objects'] += 1
    return dict(images), dict(counts), dict(keys)


def find_images(root):
    found = {}
    for path in sorted(Path(root).rglob('*')):
        if path.suffix.lower() in {'.tif', '.tiff', '.png', '.jpg', '.jpeg'}:
            if path.name in found:
                raise ValueError(f'Duplicate image name: {path.name}')
            found[path.name] = path
    return found


def load_datasetninja(dataset, splits, *, images=None, annotations=None):
    """Read Supervisely rectangle annotations and dataset-specific IDs from meta.json.

    Keys include the split, so identically named images from different splits
    never collide. An existing empty annotation is a valid negative image.
    """
    dataset = Path(dataset)
    with (dataset / 'meta.json').open(encoding='utf-8') as stream:
        meta = json.load(stream)
    class_names = {int(cls['id']): cls['title'] for cls in meta['classes']}
    title_ids = {title: cls for cls, title in class_names.items()}
    if len(title_ids) != len(class_names):
        raise ValueError('Duplicate class titles in meta.json')
    if len(splits) > 1 and (images or annotations):
        raise ValueError('--images/--annotations overrides require a single --split')
    all_annotations, available, audit, keys = {}, {}, {}, Counter()
    for split in splits:
        ann_root = Path(annotations) if annotations else dataset / split / 'ann'
        image_root = Path(images) if images else dataset / split / 'img'
        if not ann_root.is_dir() or not image_root.is_dir():
            raise FileNotFoundError(f'Missing annotation/image directory for split {split}: '
                                    f'{ann_root}, {image_root}')
        available.update({f'{split}/{name}': path for name, path in find_images(image_root).items()})
        counts = Counter()
        files = sorted(ann_root.glob('*.json'))
        if not files:
            raise ValueError(f'No JSON annotations found in {ann_root}')
        for path in files:
            name = f'{split}/{path.name[:-5]}'  # e.g. 10.tif.tiff.json -> 10.tif.tiff
            with path.open(encoding='utf-8') as stream:
                document = json.load(stream)
            objects = []
            all_annotations[name] = objects
            counts['annotated_images'] += 1
            for obj in document['objects']:
                if obj.get('geometryType') != 'rectangle':
                    counts['unsupported_geometry'] += 1
                    continue
                cls = obj.get('classId', title_ids.get(obj.get('classTitle')))
                if cls not in class_names:
                    counts['unknown_class'] += 1
                    continue
                if obj.get('classTitle', class_names[cls]) != class_names[cls]:
                    raise ValueError(f'Class ID/title mismatch in {path}')
                try:
                    points = obj['points']['exterior']
                    if len(points) != 2 or any(len(point) != 2 for point in points):
                        raise ValueError('Expected two rectangle corners')
                    x1, y1 = map(float, points[0])
                    x2, y2 = map(float, points[1])
                    box = [min(x1,x2), min(y1,y2), max(x1,x2), max(y1,y2)]
                    if not all(math.isfinite(x) for x in (x1,y1,x2,y2)) or x1 == x2 or y1 == y2:
                        raise ValueError('Invalid rectangle')
                except (KeyError, TypeError, ValueError):
                    counts['invalid_box'] += 1
                    continue
                tags = {tag['name']: tag.get('value') for tag in obj.get('tags', [])}
                keys.update(tags.keys())
                attrs = {}
                for axis, aliases in ATTRIBUTE_ALIASES.items():
                    value = next((tags[k] for k in aliases if tags.get(k) is not None), None)
                    attrs[axis] = str(value) if value is not None else 'unknown'
                objects.append(dict(box=box, cls=cls, attrs=attrs))
                counts['valid_objects'] += 1
        audit[split] = dict(counts)
    return all_annotations, available, audit, dict(keys), class_names




def portable_path(value):
    """Read Windows/WSL paths stored by the training script on either platform."""
    value = str(value)
    if os.name == 'nt' and re.match(r'^/mnt/[a-zA-Z]/',value):
        value = value[5].upper() + ':/' + value[7:]
    elif os.name != 'nt' and re.match(r'^[a-zA-Z]:[\\/]',value):
        value = '/mnt/' + value[0].lower() + '/' + value[3:].replace('\\','/')
    return Path(value).expanduser().resolve()


def exclusion_manifests(checkpoints, explicit, xview_root, class_name):
    """Union current and discoverable ancestor manifests; never infer tile -> source IDs."""
    manifests, visited, found_for_model = {}, {}, {}

    def collect_manifest(path):
        path = portable_path(path)
        if path in manifests:
            return
        document = json.loads(path.read_text(encoding='utf-8'))
        if document['class_name'].casefold() != class_name.casefold():
            raise ValueError(f'Manifest target differs from --class-name: {path}')
        if portable_path(document['xview_root']) != portable_path(xview_root):
            raise ValueError(f'Manifest references a different xView dataset: {path}')
        ids = set()
        for record in document['sources']:
            source_id = record['source_id'].replace('\\','/')
            if not source_id.startswith('train/') or len(source_id.split('/')) != 2:
                raise ValueError(f'Unexpected source_id {source_id!r} in {path}')
            ids.add(source_id)
        manifests[path] = ids

    def inspect_checkpoint(checkpoint):
        path = portable_path(checkpoint)
        if path in visited:
            return visited[path]
        visited[path] = False
        found = False
        for directory in list(path.parents)[:3]:
            manifest = directory / 'source_manifest.json'
            recipe = directory / 'training_recipe.json'
            if manifest.is_file():
                collect_manifest(manifest)
                found = True
            if recipe.is_file():
                document = json.loads(recipe.read_text(encoding='utf-8'))
                if not found and document.get('source_manifest'):
                    collect_manifest(document['source_manifest'])
                    found = True
                ancestor = document.get('arguments',{}).get('checkpoint')
                if ancestor:
                    inspect_checkpoint(ancestor)
            if manifest.is_file() or recipe.is_file():
                break
        visited[path] = found
        return found

    for path in explicit or []:
        collect_manifest(path)
    for checkpoint in checkpoints:
        found_for_model[str(portable_path(checkpoint))] = inspect_checkpoint(checkpoint)
        if not found_for_model[str(portable_path(checkpoint))] and not explicit:
            raise ValueError(f'No source manifest found for {checkpoint}. '
                             'Pass --source-manifest /path/to/source_manifest.json to exclude training/validation images.')
    excluded = set().union(*manifests.values()) if manifests else set()
    if not excluded:
        raise ValueError('Exclusion manifests contain no source images')
    return excluded, {str(path):sorted(ids) for path,ids in manifests.items()}


def load_xview(root, class_name, excluded, limit=None):
    import numpy as np
    root = Path(root)
    meta = json.loads((root/'meta.json').read_text(encoding='utf-8'))
    cls = next((c for c in meta['classes'] if c['title'].casefold()==class_name.casefold()),None)
    if cls is None:
        raise ValueError(f'xView class not found: {class_name}')
    paths, ground_truth, audit = {}, {}, Counter()
    for annotation in sorted((root/'train'/'ann').glob('*.json')):
        document = json.loads(annotation.read_text(encoding='utf-8'))
        boxes = selected_boxes(document,cls['id'])
        if not boxes:
            continue
        audit['positive_source_images'] += 1
        source_id = 'train/' + annotation.name[:-5]
        if source_id in excluded:
            audit['excluded_positive_images'] += 1
            audit['excluded_objects'] += len(boxes)
            continue
        audit['remaining_positive_images'] += 1
        audit['remaining_objects'] += len(boxes)
        if limit is not None and len(paths) >= limit:
            continue
        image = root/'train'/'img'/annotation.name[:-5]
        if not image.is_file():
            raise FileNotFoundError(f'Missing held-out xView image: {image}')
        key = 'xview/' + source_id
        paths[key] = image
        ground_truth[key] = dict(boxes=np.asarray(boxes,dtype=float).reshape(-1,4),
                                 classes=np.full(len(boxes),10,dtype=int),
                                 annotated_classes=(10,),
                                 ignored_boxes=np.empty((0,4)))
    if not paths:
        raise ValueError('No positive xView images remain after source exclusions')
    return paths, ground_truth, dict(audit), cls['title']


def load_visdrone(images, annotations, limit=None):
    import numpy as np
    available = find_images(images)
    by_stem = {}
    for path in available.values():
        if path.stem in by_stem:
            raise ValueError(f'Ambiguous VisDrone image stem: {path.stem}')
        by_stem[path.stem] = path
    paths, ground_truth = {}, {}
    files = sorted(Path(annotations).glob('*.txt'))
    if limit is not None:
        files = files[:limit]
    for annotation in files:
        image = by_stem.get(annotation.stem)
        if image is None:
            raise FileNotFoundError(f'Missing VisDrone test image for {annotation}')
        boxes, classes, ignored, occlusion, truncation = [], [], [], [], []
        for line in annotation.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            values = line.split(',')
            if len(values) < 8:
                raise ValueError(f'Invalid VisDrone annotation: {annotation}')
            x,y,w,h = map(float,values[:4])
            category = int(values[5])
            if not all(math.isfinite(v) for v in (x,y,w,h)) or w<=0 or h<=0:
                continue
            box = [x,y,x+w,y+h]
            if category == 0:
                ignored.append(box)
            elif 1 <= category <= 10:
                boxes.append(box)
                classes.append(category-1)
                truncation.append(int(values[6]))
                occlusion.append(int(values[7]))
        key = 'visdrone/' + image.name
        paths[key] = image
        ground_truth[key] = dict(boxes=np.asarray(boxes,dtype=float).reshape(-1,4),
                                 classes=np.asarray(classes,dtype=int),
                                 occlusion=np.asarray(occlusion,dtype=int),
                                 truncation=np.asarray(truncation,dtype=int),
                                 annotated_classes=tuple(range(10)),
                                 ignored_boxes=np.asarray(ignored,dtype=float).reshape(-1,4))
    if not paths:
        raise ValueError('No labeled VisDrone test images found')
    return paths,ground_truth


def model_class_mapping(names, target):
    names = dict(enumerate(names)) if isinstance(names,list) else names
    normalized = [str(name).strip().casefold() for name in names.values()]
    if len(normalized) != len(set(normalized)):
        raise ValueError('Checkpoint contains duplicate class names')
    lookup = {str(name).strip().casefold():int(cls) for cls,name in names.items()}
    expected = VISDRONE_NAMES + [target]
    missing = [name for name in expected if name.casefold() not in lookup]
    if missing:
        raise ValueError(f'Checkpoint lacks required class outputs: {missing}')
    return {lookup[name.casefold()]:cls for cls,name in enumerate(expected)}


