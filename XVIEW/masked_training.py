"""Dataset-conditioned classification loss for partially labeled detection datasets.

Models remain standard Ultralytics DetectionModel instances. Only their transient
criterion is replaced, so exported inference checkpoints need no custom model class.
"""
from copy import copy
from pathlib import Path
import shutil

import torch
from torch import nn
from ultralytics.utils.torch_utils import unwrap_model

from fineTuning.rectangular_training import RectangularDetectionTrainer, RectangularDetectionValidator


def image_key(path):
    return str(Path(path).resolve())


class MaskedBCE(nn.Module):
    """Zero both positive and negative classification terms for unannotated classes."""
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.mask = None

    def forward(self, logits, targets):
        if self.mask is None or logits.shape[0] != self.mask.shape[0] or logits.shape[-1] != 11:
            raise RuntimeError('Missing or incompatible per-image classification mask')
        return self.original(logits, targets) * self.mask.to(logits).unsqueeze(1)


class DatasetMaskedLoss:
    """Preserve the installed loss/assignment/schedule; mask BCE in both E2E branches."""
    def __init__(self, criterion, domains):
        self.base = criterion
        self.domains = {image_key(path): domain for path, domain in domains.items()}
        self.bces = []
        branches = [getattr(criterion, key) for key in ('one2many', 'one2one')
                    if hasattr(criterion, key)]
        if len(branches) != 2:
            raise RuntimeError('Expected the two YOLO26 end-to-end loss branches')
        for branch in branches:
            if not isinstance(branch.bce, nn.BCEWithLogitsLoss) or branch.bce.reduction != 'none':
                raise RuntimeError('Unsupported Ultralytics classification loss; expected unreduced BCE')
            branch.bce = MaskedBCE(branch.bce)
            self.bces.append(branch.bce)

    def __call__(self, predictions, batch):
        device = batch['img'].device
        domains = [self.domains[image_key(path)] for path in batch['im_file']]
        mask = torch.zeros((len(domains), 11), device=device)
        for i, domain in enumerate(domains):
            if domain == 'visdrone':
                mask[i, :10] = 1
            elif domain == 'xview':
                mask[i, 10] = 1
            else:
                raise ValueError(f'Unknown image domain: {domain}')
        # Fail closed if labels or image provenance are inconsistent.
        if batch['cls'].numel():
            indices = batch['batch_idx'].long().view(-1)
            labels = batch['cls'].long().view(-1)
            if (labels < 0).any() or (labels >= 11).any() or not mask[indices, labels].bool().all():
                raise ValueError('Ground-truth class is disabled for its source dataset')
        for bce in self.bces:
            bce.mask = mask
        try:
            return self.base(predictions, batch)
        finally:
            for bce in self.bces:
                bce.mask = None

    def update(self):
        if hasattr(self.base, 'update'):
            self.base.update()

    def state_dict(self):
        return {key: getattr(self.base, key) for key in
                ('updates', 'total', 'o2m', 'o2o', 'o2m_copy', 'final_o2m')
                if hasattr(self.base, key)}

    def load_state_dict(self, state):
        for key, value in state.items():
            if key not in self.state_dict():
                raise ValueError(f'Unsupported saved loss-schedule field: {key}')
            setattr(self.base, key, value)


def install_masked_loss(model, data):
    model = unwrap_model(model)
    if not isinstance(getattr(model, 'criterion', None), DatasetMaskedLoss):
        if model.model[-1].nc != 11:
            raise ValueError('Expected ten VisDrone outputs plus one xView output')
        criterion = getattr(model, 'criterion', None)
        model.criterion = DatasetMaskedLoss(
            criterion if criterion is not None else model.init_criterion(), data['domain_by_image'])


class DatasetMaskedValidator(RectangularDetectionValidator):
    def __call__(self, trainer=None, model=None, **kwargs):
        if trainer is not None:
            validation_model = trainer.ema.ema if trainer.ema else trainer.model
            install_masked_loss(validation_model, trainer.data)
            training_loss = getattr(unwrap_model(trainer.model), 'criterion', None)
            if isinstance(training_loss, DatasetMaskedLoss):
                unwrap_model(validation_model).criterion.load_state_dict(training_loss.state_dict())
        return super().__call__(trainer=trainer, model=model, **kwargs)

    def update_metrics(self, preds, batch):
        # Metrics and best-checkpoint selection also ignore unannotated classes.
        filtered = []
        domains = self.data['domain_by_image']
        for pred, path in zip(preds, batch['im_file']):
            domain = domains[image_key(path)]
            labels = pred['cls'] if isinstance(pred, dict) else pred[:, 5]
            keep = labels < 10 if domain == 'visdrone' else labels == 10
            filtered.append({key: value[keep] for key, value in pred.items()}
                            if isinstance(pred, dict) else pred[keep])
        return super().update_metrics(filtered, batch)


class DatasetMaskedTrainer(RectangularDetectionTrainer):
    def resume_training(self, ckpt):
        super().resume_training(ckpt)
        if not self.resume or ckpt is None:
            return
        install_masked_loss(self.model, self.data)
        state = ckpt.get('masked_training_state')
        if state is not None:
            unwrap_model(self.model).load_state_dict(state['model'])
            unwrap_model(self.model).criterion.load_state_dict(state['loss'])
            self.scheduler.load_state_dict(state['scheduler'])
        # Old checkpoints have no explicit loss state. The parent reconstructs
        # its epoch-based E2E schedule; install_masked_loss preserves that state.

    def save_model(self):
        saved = super().save_model()
        if saved is False:
            return saved
        model = unwrap_model(self.model)
        if not isinstance(getattr(model, 'criterion', None), DatasetMaskedLoss):
            raise RuntimeError('Cannot save a training checkpoint without the masked criterion')
        checkpoint = torch.load(self.last, map_location='cpu', weights_only=False)
        def cpu_state(value):
            if isinstance(value, torch.Tensor):
                return value.detach().cpu().clone()
            if isinstance(value, dict):
                return {k: cpu_state(v) for k,v in value.items()}
            if isinstance(value, list):
                return [cpu_state(v) for v in value]
            if isinstance(value, tuple):
                return tuple(cpu_state(v) for v in value)
            return value
        # Native inference snapshots use EMA/fp16. Resume keeps the live model
        # and optimizer in training precision as well as the scalar loss schedule.
        checkpoint['optimizer'] = cpu_state(self.optimizer.state_dict())
        checkpoint['masked_training_state'] = dict(
            version=1, model=cpu_state(model.state_dict()),
            loss=model.criterion.state_dict(), scheduler=self.scheduler.state_dict())
        paths = [self.last]
        if self.best_fitness == self.fitness:
            paths.append(self.best)
        if self.save_period > 0 and self.epoch % self.save_period == 0:
            paths.append(self.wdir / f'epoch{self.epoch}.pt')
        for path in paths:
            temporary = path.with_suffix('.resume.tmp')
            torch.save(checkpoint, temporary)
            temporary.replace(path)
        return saved

    def final_eval(self):
        # Ultralytics strips optimizer/epoch state at normal completion. Preserve
        # last.pt so the same resume option also permits extending a finished run.
        resume_copy = self.wdir / 'last-resumable.pt'
        if self.last.is_file():
            shutil.copy2(self.last, resume_copy)
        try:
            return super().final_eval()
        finally:
            if resume_copy.is_file():
                shutil.copy2(resume_copy, self.last)

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        install_masked_loss(self.model, self.data)
        return batch

    def get_validator(self):
        return DatasetMaskedValidator(self.test_loader, save_dir=self.save_dir,
                                      args=copy(self.args), _callbacks=self.callbacks)
