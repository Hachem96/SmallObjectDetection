"""Shared semantic classes and bounding-box area groups for VisDrone/UAV reports."""

CLASS_NAMES = [
    "pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle",
    "awning-tricycle", "bus", "motor",
]
NUM_CLASSES = len(CLASS_NAMES)
SIZE_RANGES = {
    "small": (0.0, 16.0 * 16.0),
    "medium": (16.0 * 16.0, 32.0 * 32.0),
    "large": (32.0 * 32.0, float("inf")),
    # Overlaps medium and the portion of large below 64*64.
    "avg_size": (16.0 * 16.0, 64.0 * 64.0),
}
