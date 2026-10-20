"""Keep VisDrone crop dimensions unchanged in Ultralytics training/validation."""

from copy import copy
from PIL import Image

from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator


def input_dimensions(config):
    """Return H, W; stride-aligned dimensions avoid implicit model padding."""
    values = []
    for key in ("input_height", "input_width"):
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0 or value % 32:
            raise ValueError(f"{key} must be a positive integer multiple of 32.")
        values.append(value)
    return tuple(values)


def validate_prepared_dataset(data_yaml, config):
    import yaml
    with open(data_yaml, encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    shape = input_dimensions(config)
    if (data.get("input_height"), data.get("input_width")) != shape or data.get("crop_policy") != "full_tiles_strict_boxes_v1":
        raise ValueError("Prepared data uses different dimensions or cropping rules. Run --prepareData first.")
    if data.get("crop_overlap") != float(config.get("overlap", 0.2)):
        raise ValueError("Prepared data uses a different overlap. Run --prepareData first.")


def fixed_shape_dataset(dataset, data):
    shape = input_dimensions(data)
    if not dataset.rect:
        raise ValueError("Fixed input dimensions require rect=True (use a single GPU).")
    # Reject stale crops rather than resize a mixture of old and new tiles.
    # Ultralytics consumes label['shape'] while setting rectangular batches.
    # Read headers to check exact pixel dimensions, not just aspect ratios.
    for image_path in dataset.im_files:
        with Image.open(image_path) as image:
            if (image.height, image.width) != shape:
                raise ValueError(f"Prepared image {image_path} must have shape {shape}. Run --prepareData again.")
    dataset.batch_shapes[:] = shape
    return dataset


class RectangularDetectionValidator(DetectionValidator):
    def build_dataset(self, img_path, mode="val", batch=None):
        self.args.rect = True
        return fixed_shape_dataset(super().build_dataset(img_path, mode, batch), self.data)


class RectangularDetectionTrainer(DetectionTrainer):
    def check_resume(self, overrides):
        """Apply the epoch target after restoring the checkpoint's recipe.

        BaseTrainer calls this before initializing self.epochs or the scheduler.
        """
        resume_overrides = dict(overrides or {})
        requested_epochs = None
        if self.args.resume:
            requested_epochs = resume_overrides.pop("epochs", None)
            if requested_epochs is not None and (
                    isinstance(requested_epochs, bool)
                    or not isinstance(requested_epochs, int) or requested_epochs <= 0):
                raise ValueError("epochs must be a positive integer total target.")
        super().check_resume(resume_overrides)
        if self.resume and requested_epochs is not None:
            self.args.epochs = requested_epochs

    def build_dataset(self, img_path, mode="train", batch=None):
        self.args.rect = True
        self.args.multi_scale = 0.0
        return fixed_shape_dataset(super().build_dataset(img_path, mode, batch), self.data)

    def get_validator(self):
        return RectangularDetectionValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks
        )
