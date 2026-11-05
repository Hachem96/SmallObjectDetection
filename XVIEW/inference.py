"""Shared standard/tiled inference and localization coverage."""
def crops(width, height, crop_width, crop_height, overlap):
    def starts(length, size):
        if length <= size:
            return [0]
        stride = max(1, round(size * (1 - overlap)))
        return sorted(set([*range(0, length - size + 1, stride), length - size]))
    for y in starts(height, crop_height):
        for x in starts(width, crop_width):
            yield x, y, min(width, x + crop_width), min(height, y + crop_height)


def box_ious(box, boxes):
    import numpy as np
    intersection = np.maximum(0, np.minimum(box[2:], boxes[:, 2:]) -
                              np.maximum(box[:2], boxes[:, :2])).prod(axis=1)
    union = (box[2:] - box[:2]).prod() + (boxes[:, 2:] - boxes[:, :2]).prod(axis=1) - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def nms(boxes, scores, classes, threshold):
    """Remove duplicates within each predicted class, keeping highest confidence."""
    import numpy as np
    keep = []
    order = np.argsort(-scores, kind='stable')
    while len(order):
        current = order[0]
        keep.append(current)
        remaining = order[1:]
        suppress = ((classes[remaining] == classes[current]) &
                    (box_ious(boxes[current], boxes[remaining]) > threshold))
        order = remaining[~suppress]
    return np.asarray(keep, dtype=int)


def match_objects(gt_boxes, boxes, scores=None):
    """Independent GT coverage by any predicted box at IoU >= 0.5."""
    from eval.detection_metrics import overlap_matrices
    return (overlap_matrices(boxes, gt_boxes)[0] >= .5).any(axis=0)


def infer(model, image, args, configuration, allowed_classes=None):
    import numpy as np
    height, width = image.shape[:2]
    tiles = (crops(width, height, args.crop_width, args.crop_height, args.overlap)
             if configuration == 'sahi' else [(0, 0, width, height)])
    all_boxes, all_scores, all_classes = [], [], []
    for x1, y1, x2, y2 in tiles:
        kwargs = dict(source=image[y1:y2, x1:x2], imgsz=args.imgsz, rect=False,
                      conf=args.conf, iou=args.iou, max_det=args.max_det, verbose=False)
        if allowed_classes is not None:
            kwargs['classes'] = list(allowed_classes)
        if args.device is not None:
            kwargs['device'] = args.device
        result = model.predict(**kwargs)[0]
        if result.boxes is None:
            continue
        boxes = result.boxes.xyxy.cpu().numpy().astype(float, copy=True)
        scores = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        boxes += [x1, y1, x1, y1]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)
        valid = (np.isfinite(boxes).all(axis=1) & np.isfinite(scores) &
                 (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1]))
        if allowed_classes is not None:
            valid &= np.isin(classes, allowed_classes)
        all_boxes.append(boxes[valid])
        all_scores.append(scores[valid])
        all_classes.append(classes[valid])
    if not all_boxes:
        return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int)
    boxes, scores, classes = map(np.concatenate, (all_boxes, all_scores, all_classes))
    keep = nms(boxes, scores, classes, .5)
    boxes, scores, classes = boxes[keep], scores[keep], classes[keep]
    return boxes, scores, classes




def predict_dataset(model, paths, ground_truth, mapping, args, configuration, factor, cache=None):
    import cv2
    import numpy as np
    predictions, resized_gt, image_rows = {}, {}, []
    active = set(cls for gt in ground_truth.values() for cls in gt["annotated_classes"])
    allowed = [original for original, canonical in mapping.items() if canonical in active]
    for index,(key,path) in enumerate(paths.items(),1):
        image = cv2.imread(str(path),cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f'Cannot read image: {path}')
        height,width = image.shape[:2]
        new_h,new_w = max(1,round(height/factor)),max(1,round(width/factor))
        if (new_h,new_w)!=(height,width):
            image = cv2.resize(image,(new_w,new_h),interpolation=cv2.INTER_AREA)
        scale = np.asarray([new_w/width,new_h/height,new_w/width,new_h/height])
        gt = ground_truth[key]
        resized_gt[key] = dict(gt,boxes=gt['boxes']*scale,ignored_boxes=gt['ignored_boxes']*scale)
        boxes,scores,classes = infer(model,image,args,configuration,allowed_classes=allowed)
        canonical = np.asarray([mapping.get(int(cls),-1) for cls in classes],dtype=int)
        predictions[key] = dict(boxes=boxes,scores=scores,classes=canonical)
        image_rows.append(dict(image_id=key,image=str(path.resolve()),width=width,height=height,
                               inference_width=new_w,inference_height=new_h,GT=len(gt['classes']),
                               predictions=len(boxes)))
        if cache is not None:
            destination = cache/(key+'.npz')
            destination.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(destination,boxes=boxes,scores=scores,classes=canonical,
                                checkpoint_classes=classes)
        print(f'[{configuration} {index}/{len(paths)}] {key}: {len(boxes)} boxes',flush=True)
    return predictions,resized_gt,image_rows


