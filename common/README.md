# Shared dataset utilities

[Global project guide](../README.md)

This package holds definitions and geometry used by preparation and evaluation.
It has no command entrypoint. Import the helpers from repository packages.

| Module | Responsibility |
|---|---|
| `visdrone_definitions.py` | Ten original class names, merged-label mapping and non-overlapping GT area groups |
| `visdrone_data.py` | Original annotation loading, IoU, NMS, crop generation and crop visibility helpers |
| `evaluation_dimensions.py` | Shared height/width, overlap and inference-size CLI parsing |

Areas are measured from bounding-box coordinates in the relevant evaluation
pixel space. The shared sizes are small [0,256), medium [256,1024), large
[1024,4096), and X_large [4096,infinity). Dataset-specific downsampling and
matching rules are explained by the corresponding evaluator's README.

Training's full-tile and strict-interior label policy is implemented separately
in [`fineTuning/common.py`](../fineTuning/common.py); evaluation crop generation
also covers image edges. Do not substitute one policy for the other.

See the [evaluation guide](../eval/README.md),
[training guide](../fineTuning/README.md), and [xView guide](../XVIEW/README.md)
for complete workflows.
