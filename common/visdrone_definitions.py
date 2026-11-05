"""Shared semantic classes and bounding-box area groups for VisDrone/UAV reports."""

CLASS_NAMES = [
    "pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle",
    "awning-tricycle", "bus", "motor",
]
NUM_CLASSES = len(CLASS_NAMES)
# Original prediction labels are remapped into these three semantic groups.
MERGED_CLASS_NAMES = ["Person", "Twowheeler", "vehicle"]
ORIGINAL_TO_MERGED = [0, 0, 1, 2, 2, 2, 1, 1, 2, 1]
SEMANTIC_TO_MERGED = dict(zip(CLASS_NAMES, ORIGINAL_TO_MERGED))
SIZE_RANGES = {
    "small": (0.0, 16.0 * 16.0),
    "medium": (16.0 * 16.0, 32.0 * 32.0),
    "large": (32.0 * 32.0, 64.0 * 64.0),
    "X_large": (64.0 * 64.0, float("inf")),
}
