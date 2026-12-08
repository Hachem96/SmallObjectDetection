# Shared dataset utilities

[Project guide](../README.md)

Shared definitions and helpers used by training and evaluation:

- Original VisDrone classes and merged class mappings.
- Annotation loading, bounding-box geometry, IoU, and crop generation.
- Common evaluation options for image dimensions and overlap.

This folder is a Python package. Its modules are imported by other scripts; it has no standalone workflow to run.

## Use the helpers

Run Python from the repository root, or import these modules from a project script:

```python
from common.visdrone_definitions import CLASS_NAMES, SIZE_RANGES
from common.visdrone_data import box_iou
```

For complete workflows, follow the [training guide](../fineTuning/README.md), [VisDrone evaluation guide](../eval/README.md), or [xView guide](../XVIEW/README.md).

## Class and size conventions

The ten original VisDrone classes, in order, are pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, and motor.

Merged reports use three groups:

- **Person:** pedestrian and people.
- **Twowheeler:** bicycle, tricycle, awning-tricycle, and motor.
- **vehicle:** car, van, truck, and bus.

Object size is bounding-box area, measured in the evaluator's pixel space. VisDrone evaluation uses original image pixels; xView uses pixels after configured downsampling.

## Training and evaluation crops

Training preparation is implemented in [fineTuning/common.py](../fineTuning/common.py). It saves full tiles and labels only boxes strictly inside each tile.

Evaluation crop generation also covers image edges and smaller images. These policies serve different purposes; use the helpers associated with the workflow you are extending.

## Reference: size groups

| Size | Bounding-box area in pixels squared |
|---|---|
| `small` | 0 to less than 256 |
| `medium` | 256 to less than 1024 |
| `large` | 1024 to less than 4096 |
| `X_large` | 4096 or more |

## Reference: modules

| Module | Purpose |
|---|---|
| `visdrone_definitions.py` | Class names, merged-label mapping, and size groups |
| `visdrone_data.py` | Original annotations, IoU, NMS, crop generation, and visibility helpers |
| `evaluation_dimensions.py` | Shared height, width, overlap, and inference-size CLI parsing |
