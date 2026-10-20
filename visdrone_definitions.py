"""Shared semantic classes and bounding-box area groups for VisDrone/UAV reports."""

CLASS_NAMES = [
    "pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle",
    "awning-tricycle", "bus", "motor",
]
NUM_CLASSES = len(CLASS_NAMES)
# Same class order and grouping as test/mergeClasses/merged_classes.py.
MERGED_CLASS_NAMES = ["Person", "Twowheeler", "vehicle"]
ORIGINAL_TO_MERGED = [0, 0, 1, 2, 2, 2, 1, 1, 2, 1]
SIZE_RANGES = {
    "small": (0.0, 16.0 * 16.0),
    "medium": (16.0 * 16.0, 32.0 * 32.0),
    "large": (32.0 * 32.0, float("inf")),
    # Overlaps medium and the portion of large below 64*64.
    "avg_size": (16.0 * 16.0, 64.0 * 64.0),
}
