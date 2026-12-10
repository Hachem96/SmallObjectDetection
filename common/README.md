# Shared utilities

[Project guide](../README.md)

Shared classes, annotations, geometry, and input-dimension options used by training and evaluation. These modules are imported by other scripts; there is no command to run here.

```python
from common.visdrone_definitions import CLASS_NAMES, SIZE_RANGES
```

## Files

| File | Purpose |
|---|---|
| `visdrone_definitions.py` | VisDrone classes, merged labels, and object-size groups |
| `visdrone_data.py` | Annotations, IoU, NMS, and evaluation crops |
| `evaluation_dimensions.py` | Height, width, overlap, and inference-size arguments |

## Object Size Groups

Objects are grouped by bounding-box area: **width × height**, measured in pixels².

| Size group | Size range (pixels²) |
|---|---|
| Small | Area < 256 (16 × 16) |
| Medium | 256 ≤ area < 1,024 (32 × 32) |
| Large | 1,024 ≤ area < 4,096 (64 × 64) |
| X-large | Area ≥ 4,096 |

## Class Merging Rules

The ten original VisDrone classes are mapped to three broader categories for merged-class evaluation.

| Original VisDrone classes | Resulting class |
|---|---|
| pedestrian, people | Person |
| bicycle, tricycle, awning-tricycle, motor | Twowheeler |
| car, van, truck, bus | Vehicle |