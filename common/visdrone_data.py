"""VisDrone annotation loading, crop geometry and compatibility NMS."""
from pathlib import Path
import cv2
import numpy as np
from common.evaluation_dimensions import crop_dimensions

def box_iou(box1, box2):
    """
    box = [x1, y1, x2, y2]
    """

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection_width = max(0.0, x2 - x1)
    intersection_height = max(0.0, y2 - y1)

    intersection = (intersection_width *intersection_height)

    area1 = max(0.0, box1[2] - box1[0]) * \
            max(0.0, box1[3] - box1[1])

    area2 = max(0.0, box2[2] - box2[0]) * \
            max(0.0, box2[3] - box2[1])

    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


# ============================================================
# NMS
# ============================================================

def class_aware_nms(boxes,scores,classes,iou_threshold=0.5):
    """
    Class-aware NMS.
    boxes: Nx4
    scores: N
    classes: N
    Returns indices to keep.
    Highest-confidence box is retained when boxes overlap.
    """

    boxes = np.asarray(boxes)
    scores = np.asarray(scores)
    classes = np.asarray(classes)

    keep = []

    for cls in np.unique(classes):

        cls_indices = np.where(classes == cls)[0]

        # Highest confidence first
        cls_indices = cls_indices[np.argsort(scores[cls_indices])[::-1]]

        while len(cls_indices) > 0:

            current = cls_indices[0]
            keep.append(current)
            if len(cls_indices) == 1:
                break
            remaining = cls_indices[1:]
            remaining_keep = []

            for idx in remaining:

                iou = box_iou(boxes[current], boxes[idx])

                if iou < iou_threshold:
                    remaining_keep.append(idx)

            cls_indices = np.asarray(remaining_keep,dtype=np.int64,)

    return np.asarray(keep, dtype=np.int64)


# ============================================================
# Load VisDrone ground truth
# ============================================================

def load_visdrone_ground_truth(annotation_dir,image_dir):
    """
    Load original VisDrone annotations.

    Important:
    We use the ORIGINAL annotations rather than the converted
    YOLO labels because the original annotations allow us to
    preserve the VisDrone ignored-region information.

    Returns:
        {
            image_name:
            {
                "width": int,
                "height": int,
                "boxes": Nx4,
                "classes": N,
                "ignored_boxes": Nx4
            }
        }
    """

    annotation_dir = Path(annotation_dir)
    image_dir = Path(image_dir)

    dataset = {}

    for ann_file in sorted(annotation_dir.glob("*.txt")):

        image_file = image_dir / f"{ann_file.stem}.jpg"
        if not image_file.exists():
            candidates = list(image_dir.glob(f"{ann_file.stem}.*"))

            if not candidates:
                continue
            image_file = candidates[0]
        image = cv2.imread(str(image_file))
        if image is None:
            continue
        height, width = image.shape[:2]

        boxes = []
        classes = []
        ignored_boxes = []
        occlusion = []
        truncation = []

        with open(ann_file, "r") as f:
            lines = f.readlines()

        for line in lines:
            line = line.strip()
            if not line:
                continue
            values = line.split(",")
            if len(values) < 8:
                continue

            x, y, w, h = map(int,values[:4],)
            category = int(values[5])

            box = [float(x), float(y), float(x + w), float(y + h),]
            
            # Ignored region
            if category == 0:
                ignored_boxes.append(box)

            # Valid VisDrone classes
            elif 1 <= category <= 10:
                boxes.append(box)
                truncation.append(int(values[6]))
                occlusion.append(int(values[7]))
                # 1..10 -> 0..9
                classes.append(category - 1)

            # category 11 = others
            # not evaluated
            elif category == 11:
                pass

        dataset[ann_file.stem] = {
            "width": width,
            "height": height,
            "boxes": np.asarray(boxes, dtype=np.float32),
            "classes": np.asarray(classes,dtype=np.int64),
            "occlusion": np.asarray(occlusion, dtype=np.int64),
            "truncation": np.asarray(truncation, dtype=np.int64),
            "ignored_boxes": np.asarray(ignored_boxes,dtype=np.float32),
        }

    return dataset


# ============================================================
# Crop generation
# ============================================================

def generate_crops(image_width, image_height, crop_size=640, overlap=0.2, *,
                   crop_height=None, crop_width=None):
    """
    Generate square or rectangular crops (crop_size is an integer or H,W pair).
    overlap=0.2 means: stride = 640 * (1 - 0.2) = 512 pixels
    The last crop in each direction is forced to touch
    the image boundary so that the entire image is covered.
    
    Returns:[(x1, y1, x2, y2), ...]
    """

    if not 0.0 <= overlap < 1.0:
        raise ValueError("overlap must be in [0, 1)")

    crop_height, crop_width = crop_dimensions(crop_size, crop_height, crop_width)
    if min(crop_height, crop_width) <= 0:
        raise ValueError("Crop dimensions must be positive")
    stride_x = int(round(crop_width * (1.0 - overlap)))
    stride_y = int(round(crop_height * (1.0 - overlap)))

    if min(stride_x, stride_y) <= 0:
        raise ValueError("Invalid overlap; stride must be > 0")

    # Image smaller than crop
    if image_width <= crop_width:
        x_starts = [0]
    else:
        x_starts = list( range(0, image_width - crop_width + 1, stride_x,))

        last_x = image_width - crop_width

        if x_starts[-1] != last_x:
            x_starts.append(last_x)

    if image_height <= crop_height:
        y_starts = [0]
    else:
        y_starts = list(range(0,image_height - crop_height + 1,stride_y))
        last_y = image_height - crop_height

        if y_starts[-1] != last_y:
            y_starts.append(last_y)
    crops = []

    for y1 in y_starts:
        for x1 in x_starts:

            x2 = min(x1 + crop_width, image_width)

            y2 = min(y1 + crop_height,image_height)

            crops.append((x1,y1,x2,y2))

    return crops


def crop_ground_truth(gt, crop, min_visible_fraction=0.5):
    """Retain GT meeting the configured visible fraction of original pixel area.

    Return crop-local clipped boxes and original indices. Positive fragments
    below the threshold are ignored rather than counted in this crop.
    Equality is retained; zero-area intersections are always excluded.
    """
    boxes = np.asarray(gt["boxes"]).reshape(-1, 4)
    x1, y1, x2, y2 = crop
    clipped = boxes.copy()
    clipped[:, [0, 2]] = np.clip(clipped[:, [0, 2]], x1, x2)
    clipped[:, [1, 3]] = np.clip(clipped[:, [1, 3]], y1, y2)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    visible = (clipped[:, 2] - clipped[:, 0]) * (clipped[:, 3] - clipped[:, 1])
    fraction = visible / np.maximum(area, 1e-12)
    if not 0.0 <= min_visible_fraction <= 1.0:
        raise ValueError("min_visible_fraction must be in [0, 1]")
    retained = (visible > 0) & (fraction >= min_visible_fraction)
    ignored = (visible > 0) & ~retained
    clipped[:, [0, 2]] -= x1
    clipped[:, [1, 3]] -= y1
    return dict(boxes=clipped[retained], classes=gt["classes"][retained],
                original_indices=np.flatnonzero(retained),
                ignored_boxes=clipped[ignored], ignored_classes=gt["classes"][ignored],
                visible_fraction=fraction)


def prepare_tiled_ground_truth(gt, image_width, image_height, crop_size, overlap,
                               min_visible_fraction=0.5):
    """Union crop eligibility; keep original boxes/sizes for merged evaluation."""
    maximum = np.zeros(len(gt["boxes"]), dtype=np.float64)
    crop_counts = []
    for crop in generate_crops(image_width, image_height, crop_size, overlap):
        local = crop_ground_truth(gt, crop, min_visible_fraction)
        maximum = np.maximum(maximum, local["visible_fraction"])
        crop_counts.append(dict(x1=crop[0], y1=crop[1], x2=crop[2], y2=crop[3],
                                retained_gt=len(local["boxes"]),
                                ignored_fragments=len(local["ignored_boxes"])))
    return dict(gt, crop_eligible=(maximum > 0) & (maximum >= min_visible_fraction),
                max_crop_visible_fraction=maximum), crop_counts


# ============================================================
# Standard inference
# ============================================================

