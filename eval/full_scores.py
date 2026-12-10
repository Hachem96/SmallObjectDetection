"""Keep full score vectors attached to the evaluator's selected detection boxes."""
import numpy as np


def validate_prediction(pred, image_id):
    n = len(pred["scores"])
    shapes = {"boxes": (n, 4), "scores": (n,), "classes": (n,), "class_scores": (n, 10)}
    for key, shape in shapes.items():
        if key not in pred or np.shape(pred[key]) != shape or not np.isfinite(pred[key]).all():
            raise ValueError(f"{image_id}: invalid/missing {key}; full-score inference is required")
    vectors = np.asarray(pred["class_scores"])
    labels = np.asarray(pred["classes"])
    if (not np.isin(labels, np.arange(10)).all() or (vectors < 0).any() or (vectors > 1).any()
            or (np.asarray(pred["boxes"])[:, 2:] <= np.asarray(pred["boxes"])[:, :2]).any()):
        raise ValueError(f"{image_id}: invalid classes, scores or boxes")
    if not np.allclose(vectors[np.arange(n), labels.astype(int)], pred["scores"], atol=1e-5):
        raise ValueError(f"{image_id}: selected confidence and score vector are misaligned")


def inference_student(network):
    """Unwrap an in-progress KD checkpoint in memory, leaving its file intact.

    Native training checkpoints retain DistillationModel until finalization.
    Its student is the network to inspect/patch for full-score inference.
    """
    visited = set()
    while getattr(network, "student_model", None) is not None:
        if id(network) in visited:
            raise ValueError("Cyclic student_model reference in distillation checkpoint")
        visited.add(id(network))
        wrapper = network
        student = wrapper.student_model
        remove_hooks = getattr(wrapper, "_remove_feature_hooks", None)
        if callable(remove_hooks):
            remove_hooks()
        # load_checkpoint attaches normalized args/path to the outer wrapper.
        # Preserve these when adopting its student, just as native finalization
        # does, so predictor setup does not inherit stale training namespaces.
        for attribute in ("args", "pt_path", "task"):
            if hasattr(wrapper, attribute):
                setattr(student, attribute, getattr(wrapper, attribute))
        network = student
    return network


def make_model(checkpoint):
    import torch
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect.predict import DetectionPredictor
    from ultralytics.utils import nms, ops

    class ScorePredictor(DetectionPredictor):
        def postprocess(self, preds, img, orig_imgs, **kwargs):
            raw = preds[0] if isinstance(preds, (tuple, list)) else preds
            nc = len(self.model.names)
            end2end = getattr(self.model, "end2end", False)
            if end2end:
                if raw.shape[-1] != 6 + nc:
                    raise RuntimeError("Detection head did not preserve full class scores")
            else:
                if raw.shape[1] != 4 + nc:
                    raise RuntimeError("Expected a YOLO detection head with 4 + nc channels")
                # NMS carries extra channels along with the exact selected anchor.
                raw = torch.cat((raw, raw[:, 4:4 + nc]), dim=1)
            selected = nms.non_max_suppression(
                raw, self.args.conf, self.args.iou, nc=nc,
                max_det=self.args.max_det, end2end=end2end)
            if not isinstance(orig_imgs, list):
                orig_imgs = ops.convert_torch2numpy_batch(orig_imgs)
            results = self.construct_results([p[:, :6].clone() for p in selected], img, orig_imgs)
            for result, pred in zip(results, selected):
                result.class_scores = pred[:, 6:6 + nc].detach().float().cpu().numpy()
            return results

    model = YOLO(checkpoint)
    model.model = inference_student(model.model)
    if model.task != "detect" or len(model.names) != 10:
        raise ValueError("Use a detection checkpoint with the 10 original VisDrone classes in definition order")
    head = model.model.model[-1]
    if getattr(head, "end2end", False):
        if not hasattr(head, "get_topk_index"):
            raise RuntimeError("This end-to-end head lacks score-preserving postprocessing; update Ultralytics")
        original = head.postprocess

        def preserve_scores(preds):
            # The original top-k selects boxes/labels unchanged and gathers the
            # duplicated scores as extra channels using the same anchor indices.
            return original(torch.cat((preds, preds[..., 4:14]), dim=-1))

        head.postprocess = preserve_scores
    return model, ScorePredictor


def predict(model, predictor, image, args, configuration, evaluator):
    height, width = image.shape[:2]
    crops = (evaluator.generate_crops(width, height, args.crop_size, args.overlap)
             if configuration == "sahi" else [(0, 0, width, height)])
    batches = []
    for x1, y1, x2, y2 in crops:
        kwargs = dict(source=image[y1:y2, x1:x2], predictor=predictor,
                      imgsz=args.crop_size if configuration == "sahi" else args.imgsz,
                      conf=args.conf, iou=args.iou, max_det=300, verbose=False,
                      save=False)
        if configuration == "sahi" or isinstance(args.imgsz, (tuple, list)):
            kwargs["rect"] = False
        if args.device is not None:
            kwargs["device"] = args.device
        result = model.predict(**kwargs)[0]
        boxes = result.boxes.xyxy.cpu().numpy().copy()
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]] + x1, 0, width)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]] + y1, 0, height)
        batches.append(dict(boxes=boxes, scores=result.boxes.conf.cpu().numpy(),
                            classes=result.boxes.cls.cpu().numpy().astype(np.int64),
                            class_scores=result.class_scores))
    pred = {key: np.concatenate([b[key] for b in batches]) for key in batches[0]}
    valid = (np.isfinite(pred["boxes"]).all(axis=1) & np.isfinite(pred["scores"])
             & np.isfinite(pred["class_scores"]).all(axis=1)
             & (pred["boxes"][:, 2:] > pred["boxes"][:, :2]).all(axis=1))
    pred = {key: value[valid] for key, value in pred.items()}
    # Evaluation performs one within-class duplicate merge at IoU > 0.5.
    # Keep raw tile candidates here so cached predictions can be reprocessed.
    return pred
