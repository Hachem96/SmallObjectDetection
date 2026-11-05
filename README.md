# Small-object detection with YOLO26

Tools for preparing VisDrone data, downloading and initializing YOLO26 models,
fine-tuning standard or modified P2 models, and evaluating VisDrone, xView,
UAVDT and DroneVehicle dataset on a given check point.

## Project guides

Each source folder has one `README.md` with its commands and report definitions.

| Folder | Guide and purpose |
|---|---|
| `common/` | [Shared class definitions, dimensions and geometry](common/README.md) |
| `eval/` | [VisDrone evaluation and single-image visualization](eval/README.md) |
| `eval/evaluate_UAV/` | [UAVDT evaluation](eval/evaluate_UAV/README.md) |
| `eval/evaluate_visDroneVehicule/` | [DroneVehicle RGB evaluation](eval/evaluate_visDroneVehicule/README.md) |
| `fineTuning/` | [Model downloads, initialization of new architectures, data preparation and training](fineTuning/README.md) |
| `fineTuning/improveClassification/` | [a fine tuning with a weighted Classification-loss, the weight is scheduled during](fineTuning/improveClassification/README.md) |
| `XVIEW/` | [evaluation on xView data: detection recall of each class, fine tuning of a check point model on a target-class from XVIEW and VisDrone dataset and evaluation](XVIEW/README.md) |

## Environment and data

Use a Python environment with the project's dependencies:

```bash
python -m venv .venv
# Activate the environment for your platform, then install:
python -m pip install ultralytics opencv-python numpy pandas PyYAML Pillow matplotlib
```

Use the appropriate PyTorch/CUDA environment for GPU training. The existing WSL
environment can also run these scripts. Commands in the guides assume the
repository root unless stated otherwise. Configuration files contain example
machine-specific paths; edit them for your datasets and output locations.

Datasets and generated model artifacts normally live beside the repository:

```text
workspace/
  sourceCode/   # this repository
  visDrone/
  xview-2018-DatasetNinja/
  UAV_Dataset/
  visDroneVehicule/
  weights/
  weights_p2/
  evaluation_results/              # default VisDrone reports
```

Training uses the prepared tiled dataset
described in `fineTuning/finetune_config.yaml`. 
xView training reuses the original
ten-class VisDrone data and adds one selected xView class.

## Start a workflow

```bash
# Download official checkpoints; importing the module does not download anything.
python fineTuning/download_list_yoloModels.py --models yolo26n.pt

# Initialize a P2 checkpoint from compatible standard weights.
python fineTuning/create_yolo26_p2.py --models ../weights/yolo26n.pt --yaml ../yolo26-p2.yaml --output-dir ../weights_p2

# Prepare VisDrone training data using your configured paths and dimensions.
python fineTuning/fineTune_yolo26_visDrone.py --config fineTuning/finetune_config.yaml --prepareData

# Train the modified nano P2 architecture.
python fineTuning/fineTune_yolo26_s21222.py --weights ../weights_p2/yolo26n-p2.pt

# Visualize one image.
python eval/testOneImageVisDrone.py --image /path/to/image.jpg --model /path/to/best.pt --output /path/to/prediction.jpg --no-show
```

Run each entrypoint with `--help` for its arguments. Refactored scripts live in
their source folders; there are no duplicate training/evaluation scripts at the
repository root. The root `count_visdrone_sizes.py` and
`count_visdrone_attributes.py` provide annotation statistics.


The project VisDrone AP metric uses IoU 0.50. Its MAP averages thresholds 0.05,
0.10, ..., 0.95. Detection coverage, classification matching, thresholds and
background conventions are defined in each evaluator's README. Different
evaluation modes must be compared using their stated class and dataset scopes.
