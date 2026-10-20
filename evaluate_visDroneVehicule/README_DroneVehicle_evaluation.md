# DroneVehicle RGB evaluation

`eval_yolo26_droneVehicle.py` evaluates YOLO detection `.pt` checkpoints on
`../visDroneVehicule/VisDrone-DroneVehicle`. It uses the shared UAV detection
matcher, tiling, class-aware merging, crop visibility rule and size ranges.
The default dataset location is resolved from the source-code root, regardless
of the current working directory. Shared helpers are loaded from that root and
the UAV inference functions from `evaluate_UAV/eval_yolo26_uav.py`.
Run it in your existing Ultralytics environment with NumPy, OpenCV, pandas and
matplotlib installed (the shared inference modules require these packages).

```powershell
python eval_yolo26_droneVehicle.py --models "C:/path/to/best.pt" --height 512 --width 640 --overlap-percent 20 --conf 0.001 --metric-confidence 0.25 0.5 --device 0
```

Run the example above inside `evaluate_visDroneVehicule`. From the source-code
root, use the folder prefix. For your existing checkpoint:

```powershell
python evaluate_visDroneVehicule/eval_yolo26_droneVehicle.py --models ../weights/customSolutions/yolo26n-p2-s21222_512x640/weights/last.pt --height 512 --width 640 --overlap-percent 20 --configuration sahi
```

From inside `evaluate_visDroneVehicule`, the equivalent command is:

```powershell
python eval_yolo26_droneVehicle.py --models ../../weights/customSolutions/yolo26n-p2-s21222_512x640/weights/last.pt --height 512 --width 640 --overlap-percent 20 --configuration sahi
```

Explicit relative paths (`--models`, `--dataset`, `--output`, `--config`) are
resolved relative to the directory where you launch Python.

The default is tiled inference (`sahi`). Use `--configuration standard`, or
`--configuration standard sahi` for both. `--height`/`--width` define crop and
model input dimensions; `--crop-size 640` selects square crops. `--imgsz H W`
overrides standard inference size only. `--config finetune_config.yaml` is also
supported, with explicit dimension/overlap flags overriding YAML values.
`--overlap 0.2` and `--overlap-percent 20` are equivalent. Use stride-compatible
dimensions (multiples of 32). `--iou` controls prediction NMS and `--merge-iou`
controls cross-crop merging. Both default to 0.5.

To choose subsets by commenting folders, edit this block near the top of the script:

```python
EVALUATION_FOLDERS = {
    # "train": ("train/trainimg", "train/trainlabel"),
    "val": ("val/valimg", "val/vallabel"),
    "test": ("test/testimg", "test/testlabel"),
}
```

All uncommented entries are evaluated by default. Alternatively pass
`--splits train val test` or `--splits eval test` (`eval` means `val`). CLI split
selection must use uncommented entries. RGB folders have no trailing `r`;
`trainimgr`, `valimgr`, `testimgr` and their label folders are infrared.
Pairing uses disk filename stems; embedded XML filenames refer to old originals.

Both evaluation modes exclude **freight car**. Original mode evaluates **car,
truck, bus, van** separately; merged mode treats all four as **vehicle**.
The five cache class IDs remain unchanged for compatibility. `--class-ids` keeps
its original order **car, truck, bus, van, freight car**; its fifth ID is excluded
from scoring. Classes are normally mapped from checkpoint names. For a custom
checkpoint provide its corresponding five IDs:

```powershell
python eval_yolo26_droneVehicle.py --models best.pt --class-ids 0 2 3 4 1 --configuration sahi
```

COCO, UAV and VisDrone checkpoints may lack an evaluated class. Automatic mapping
uses all recognized classes and prints the unavailable classes. These are also
saved in `metrics.json` metadata as `unavailable_model_classes`. For custom names,
override with `--class-ids`, using `-1` for an unavailable category,
for example `--class-ids 2 7 5 -1 -1` for COCO. Missing evaluated categories
(such as van) remain in the GT and can be false negatives. Freight car GT and
freight car predictions are always removed from both modes. A retained vehicle
prediction on a freight object can still be a false positive. Other model classes
are excluded from predictions. Merging remaps predictions and GT before matching;
it does not run another NMS, so duplicate detections remain false positives.

## Recompute from existing predictions

From inside `evaluate_visDroneVehicule`, reuse your existing results with:

```bash
python eval_yolo26_droneVehicle.py --predictions-exist true --predictions-path ../../visDroneVehicule/VisDrone-DroneVehicle/evaluatio_results/last --configuration sahi
```

`--predictions-path` accepts the model results folder or the full
`predictions_sahi.npy` path. `--models` is optional in this mode: the model name
is inferred from the folder (`last`). No checkpoint is loaded, images are not
decoded, and inference is not run. Only load NPY files from trusted local runs.
`--reuse-predictions` is an equivalent flag without the `true` value.

The script reloads GT for the uncommented splits, validates cached detections,
and excludes frames documented in the existing `skipped_images.csv`. Missing
prediction keys without a matching skip record are rejected. For SAHI it
reconstructs per-object eligibility from `crop_gt_counts.csv` saved beside the
predictions. Keep this file in place; no new crop generation is performed.
The original 512×640 crop size and overlap therefore do not need repeating.
`--min-visible-fraction` still controls GT eligibility (default 0.5).

All AP, count, size, attribute and ROC/FROC metrics are recomputed in both modes.
Change `--metric-confidence` to recalculate threshold metrics; thresholds below
the original saved inference confidence floor are rejected. Existing inference
metadata is read from the start of `metrics.json`, or a saved
`evaluation_settings_<configuration>.json`. Original detections and inference
logs are preserved. Shared metric files in the same model folder are overwritten
with the new reports. `--output PATH` writes the reports to `PATH/last` instead.

XML rotated polygons become enclosing axis-aligned boxes, so these are UAV-style
detection scores, not official rotated-box benchmark scores. Both inference and
GT use the full supplied images, including the dataset's 100-pixel border;
coordinates are neither shifted nor rescaled. This border is described in the
[official dataset README](https://github.com/VisDrone/DroneVehicle/blob/master/README.md).
The XML typos `feright car`, `feright_car`, `feright`, and `truvk` are normalized.
Point-only objects, zero-area boxes and wildcard (`*`) classes
cannot be evaluated reliably: they are excluded and listed in
`excluded_annotations.csv` with image ID, object index and reason. Missing pairs,
unknown classes and malformed boxes abort the run. Unreadable inference images
(including failed JPEG decoding) are skipped together with their GT, so they
do not contribute false negatives or image counts. Each failure is immediately
logged to `skipped_images.csv`; evaluated/skipped counts are saved in JSON
metadata per configuration. Decoder warnings alone do not skip an image if it
still decodes successfully. If no images can be decoded, evaluation stops.
Images without objects remain in evaluation.

Metrics include AP50, mAP over IoUs 0.50 through 0.90 in steps of 0.05, precision,
recall, accuracy (`TP/(TP+FP+FN)`), and TP/FP/FN/GT. Count metrics use IoU 0.5
at each `--metric-confidence` threshold; AP uses all returned detections above
the `--conf` inference floor. The inference floor must not exceed any metric
threshold. AP is pooled confidence-ranked AP, not the mean of class AP values.
Undefined metrics use JSON null and blank CSV cells.

Reports cover each class, pooled overall, size, and class by size:

| Size | Original enclosing box area in pixels² |
| --- | --- |
| small | below 256 |
| medium | 256 to below 1024 |
| large | 1024 and above |
| avg_size | 256 to below 4096 (overlaps medium and large) |

Available XML values for `truncated`, `difficult`, `pose`, and any supplied
`occlusion`/`occluded` fields get attribute and attribute-by-size rows. Missing
values are labeled `unknown`. Difficult objects are included in overall metrics,
matching the UAV convention that attribute groups select GT rather than discard
it. UAV weather, altitude, camera view and out-of-view labels are not supplied
by these XMLs and are not inferred. Other same-class GT outside a selected size
or attribute group is ignored when matching that group. Attribute groups are
diagnostics and their scores should not be summed.

For tiled inference, `--min-visible-fraction 0.5` requires at least half the original
GT box area visible in one crop. Eligible objects count once after prediction
merging, with original boxes and sizes. Other same-class crop fragments use
the shared UAV ignore rule. Edge tiles cover the full image and may overlap
more than the requested percentage.

Results use the requested spelling `evaluatio_results`:

```text
VisDrone-DroneVehicle/evaluatio_results/<model-stem>/
  metrics.json
  metrics.csv
  metrics_original.csv          # all groups for four separate classes
  metrics_merged.csv            # all groups for one merged vehicle class
  metrics_per_class_overall.csv
  metrics_class_by_size.csv
  metrics_overall.csv
  metrics_overall_by_size.csv
  metrics_attributes.csv
  metrics_attributes_by_size.csv
  overall_roc_froc_iou50.csv
  overall_roc_<configuration>_iou50.png / .svg
  overall_froc_<configuration>_iou50.png / .svg
  overall_roc_<configuration>_merged_iou50.png / .svg
  overall_froc_<configuration>_merged_iou50.png / .svg
  predictions_<configuration>.npy
  frames.csv
  skipped_images.csv            # unreadable image paths and reasons
  crop_gt_counts.csv             # tiled inference
  excluded_annotations.csv      # when exclusions exist
```

Every metric CSV combines all selected splits. `metrics.csv` and the usual
group-specific CSVs include an `evaluation_mode` column (`original` or `merged`),
plus configuration and confidence threshold columns. `metrics_original.csv`
and `metrics_merged.csv` provide each mode separately, still combining splits.
`split=all` pools all selected images before computing
AP; additional train/val/test rows retain split-specific scores in the **same
files**. There are no per-split metric files or folders. ROC/FROC CSV and JSON
include every split; plots show the pooled result per configuration. ROC ranks
returned TP/FP candidates (it excludes unreturned objects); FROC shows detection
recall versus false positives per image. Both use IoU 0.5. Each mode has its own
pooled plots, and both modes share the curve CSV and JSON.

Use `--output PATH` for another output root. Repeating a model stem overwrites
its report files; use a fresh output path for separate experiments. NPY caches
are reused only when `--predictions-exist true` is supplied.

Validate all selected image/XML pairs without inference or output writes:

```powershell
python eval_yolo26_droneVehicle.py --models placeholder.pt --validate-only
python -m unittest discover -s test -p test_dronevehicle_evaluation.py
```

Validation checks annotation contents and image/XML membership. Actual image
decoding is checked during inference.
