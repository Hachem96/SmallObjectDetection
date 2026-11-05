# YOLO26 fine-tuning

[Global project guide](../README.md)

Run commands from the repository root. Scripts also support module execution,
for example `python -m fineTuning.fineTune_yolo26_s21222 --help`.

| File | Purpose |
|---|---|
| `download_list_yoloModels.py` | Download official YOLO26 weights; no download on import |
| `create_yolo26_p2.py` | Initialize P2 models from compatible standard weights |
| `fineTune_yolo26_visDrone.py` | Prepare tiled VisDrone data or fine-tune standard checkpoints |
| `fineTune_yolo26_s21222.py` | Train/resume the modified nano P2 architecture |
| `common.py` | Shared annotation/crop preparation, config loading, training options and test evaluation |
| `rectangular_training.py` | Shared trainer/validator and prepared-dataset checks |
| `convert_visDrone_yolo.py` | Standalone original-annotation conversion |
| `finetune_config.yaml` | Existing dataset, training and evaluation configuration |
| `improveClassification/` | Optional classification-loss schedule and training entrypoint |

Download and P2 initialization remain separate steps:

```bash
python fineTuning/download_list_yoloModels.py
python fineTuning/download_list_yoloModels.py --models yolo26n.pt --output-dir ../weights
python fineTuning/create_yolo26_p2.py --models ../weights/yolo26n.pt --yaml ../yolo26-p2.yaml --output-dir ../weights_p2
```

The download default is `weights/` beside the repository, independent of the
working directory. No network downloads are triggered merely by importing it.
The s21222 trainer searches sibling `weights_p2/` and `weights/` plus the legacy
repository `weights/`, preferring a P2 checkpoint. Explicit `--weights` takes
precedence. Its default configuration is the YAML beside the script. Dataset
and output paths inside configuration files keep their existing semantics:
absolute paths remain absolute, and relative paths are relative to the working
directory. The checked-in configuration values have been preserved.

Both trainers call the same evaluation helper. Outputs go to
`<evaluation_dir>/<checkpoint stem>/sahi/`, without an extra repeated model
directory. Reports follow [the evaluation contract](../eval/README.md).
Root copies and forwarding scripts have been removed; use the folder paths
above. Dataset-specific XVIEW tools import these shared helpers by package name.

## Crop dimensions and training behavior

Both `fineTune_yolo26_visDrone.py` and `fineTune_yolo26_s21222.py` use
`finetune_config.yaml`. Set the shared crop/model input size there:

```yaml
input_height: 640
input_width: 1024
overlap: 0.20
```

The checked-in defaults are 512 by 640; change either dimension as needed.
Both dimensions must be positive multiples of 32 so YOLO does not implicitly
pad to its feature-map stride. Run names contain `HEIGHTxWIDTH`.

Preparation applies the same rules to train and validation:

- Skip a source image if its width or height is smaller than the crop.
- Start at zero on each axis with stride `round(crop_dimension * (1-overlap))`.
  Generate the Cartesian product of all full horizontal and vertical crops.
  Stop each axis independently. Do not shift the last crop to the image edge,
  pad small images, or save incomplete crops. Uncovered trailing strips are omitted.
- Include only positive-area boxes strictly inside all four crop edges.
  Boxes touching or crossing an edge are omitted from that crop's labels;
  they are never clipped. An object can still be labeled in another overlapping
  crop if it is strictly inside that crop. Image pixels are not erased.
- Images with no surviving labels are still saved as background crops.

For a 640-wide crop and a 900-wide image, only x=0 is generated: the next
start is 512, and 900-512=388 pixels cannot fill another 640-wide crop.
Vertical crops continue independently if they fit.

Rebuild the dataset after changing dimensions, overlap, or cropping rules:

```bash
python fineTuning/fineTune_yolo26_visDrone.py --config fineTuning/finetune_config.yaml --prepareData
python fineTuning/fineTune_yolo26_visDrone.py --config fineTuning/finetune_config.yaml --models /path/to/yolo26n.pt
```

The s21222 script's existing `--prepareData` option prepares data **then trains
and evaluates**:

```bash
python fineTuning/fineTune_yolo26_s21222.py --config fineTuning/finetune_config.yaml --prepareData --weights /path/to/yolo26n.pt
```

Preparation replaces generated `*_crop_*` images/labels and their caches in
the configured output splits. Original source images are kept. Source and
output dataset trees must be separate. `data.yaml` records the size, overlap,
and cropping policy; training rejects old/mismatched preparation metadata and
images with the wrong dimensions.

The shared trainer and validator keep actual batches at the configured H,W.
Ultralytics' scalar `imgsz` is the longer side; fixed rectangular batch shapes
prevent square padding. Mosaic, mixup, and multi-scale training are disabled.
Other configured augmentations remain active. Use a fixed positive batch size.
YOLO convolutional architecture supports both square and rectangular tensors;
the s21222 backbone/head stride modification is preserved.

Automatic test evaluation also uses H,W for tile size and model prediction
input. The existing test evaluator keeps its full-image coverage, including
edge-aligned tiles and smaller images. All annotated GT are included in official evaluation; `test_min_visible_fraction`
is retained as a compatibility input.

Run regression checks in the project's Ultralytics environment:

```bash
python -m unittest fineTuning.test_training_layout -v
```

Change the s21222 epoch target on resume by editing `epochs` in the configuration
or overriding it on the command line:

```bash
python fineTuning/fineTune_yolo26_s21222.py --config fineTuning/finetune_config.yaml --resume-training true --checkpoint /path/to/last.pt --epochs 100
```

`epochs` is the **total** target, including already completed epochs. After
epoch 40, a target of 100 runs epochs 41 through 100. A target at or below the
completed count is rejected. The new target replaces the checkpoint's saved
target while restoring model, optimizer, scaler, EMA and epoch state. The
learning-rate scheduler uses the new total horizon at the resumed epoch; other
optimizer/LR recipe settings retain their checkpoint values. Use `last.pt` with
optimizer state: finalized/stripped checkpoints cannot restore an interrupted
run's optimizer state.


See the [classification-loss schedule guide](improveClassification/README.md) for the optional training extension.
