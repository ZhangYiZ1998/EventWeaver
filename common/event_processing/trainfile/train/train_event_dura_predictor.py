"""Train the legacy independent-event duration predictor.

This entry point fits a residual over a per-verb duration prior for each cached event.
Durations and priors represent raw 30-fps frame counts, with regression performed in
natural-log frame space.

Inputs: A YAML config, train/validation motion-event cache JSON files, and optionally a
    Lightning or model-only checkpoint.
Outputs: Lightning checkpoints in ``TRAIN.LOG_DIR``. Each checkpoint contains a
    ``state_dict`` whose predictor parameters normally use the ``model.`` prefix, plus
    optimizer/trainer state for full resume checkpoints.

Example:
    python common/event_processing/trainfile/train/train_event_dura_predictor.py \
        --cfg common/event_processing/configs/legacy/event_dura.yaml
"""

import argparse
import math
import os
import sys
from typing import Any, Dict, List

import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, TQDMProgressBar
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from common.datautil import clear_folder, get_config
from newproj.data.motion_event_cache import load_motion_event_cache
from newproj.models.event_dura_predictor import (
    EventDuraPredictor,
    build_event_duration_prior_stats,
    build_event_duration_verb_vocab,
    collate_event_dura_records,
    event_dura_residual_loss,
    resolve_verb_prior_log_dura,
)
from newproj.text_event_dura_utils import duration_from_seg


def parse_args():
    parser = argparse.ArgumentParser('Train event->dura predictor')
    parser.add_argument('--cfg', type=str, default='newproj/configs/legacy/event_dura.yaml')
    parser.add_argument('--log_dir', type=str, default=None)
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--onlyweights', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--clear_log_dir', action=argparse.BooleanOptionalAction, default=None)
    return parser.parse_args()


class EventDuraDataset(Dataset):
    """Load valid independent events and attach verb-prior duration features.

    Args:
        cache_path: Motion-event cache JSON path. Each ``items`` value must contain
            ``event`` and ``seg``; ``seg=[start,end]`` uses inclusive raw 30-fps frame
            endpoints.
        prior_stats: Per-verb natural-log frame priors accepted by
            ``resolve_verb_prior_log_dura``. Unseen verbs use its global fallback.
        verb_vocab: Mapping with ``verb_to_idx`` and ``unk_idx``. Unknown verbs map to
            ``unk_idx``.
        max_samples: Positive values keep only the first records; nonpositive values keep
            the complete cache order.

    Notes:
        Records with missing events/segments or nonpositive durations are discarded.
        ``event_dura`` is an inclusive frame count, and ``verb_prior_log_dura`` is its
        natural-log prior rather than a duration in seconds.

    Raises:
        FileNotFoundError: If ``cache_path`` does not exist.
        RuntimeError: If no valid event record remains.
    """

    def __init__(self, cache_path: str, prior_stats: Dict[str, Any], verb_vocab: Dict[str, Any], max_samples: int = -1):
        if not os.path.exists(cache_path):
            raise FileNotFoundError(cache_path)
        verb_to_idx = dict(verb_vocab['verb_to_idx'])
        unk_idx = int(verb_vocab['unk_idx'])
        payload = load_motion_event_cache(cache_path)
        self.records: List[Dict[str, Any]] = []
        for key, item in payload.get('items', {}).items():
            event = item.get('event', {}) or {}
            seg = item.get('seg', None)
            if not event or seg is None:
                continue
            dura = duration_from_seg(seg)
            if dura <= 0:
                continue
            verb = str(event.get('verb', '')).strip().lower()
            self.records.append({
                'key': key,
                'name': str(item.get('name', '')),
                'source_line_idx': int(item.get('source_line_idx', -1)),
                'caption': str(item.get('caption', '')),
                'event': event,
                'verb': verb,
                'verb_id': int(verb_to_idx.get(verb, unk_idx)),
                'event_dura': float(dura),
                'verb_prior_log_dura': float(resolve_verb_prior_log_dura(prior_stats, verb)),
            })
        if max_samples > 0:
            self.records = self.records[: int(max_samples)]
        if not self.records:
            raise RuntimeError(f'No valid event samples in {cache_path}')

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.records[idx]


class PredictorDataModule(pl.LightningDataModule):
    """Build train-derived priors/vocabulary and collated train/validation loaders.

    The validation split deliberately reuses the training split's verb vocabulary and
    duration priors, so unseen validation verbs take the unknown/global fallbacks rather
    than leaking validation statistics.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.train_ds = None
        self.val_ds = None
        self.prior_stats = None
        self.verb_vocab = None
        self._collate = None

    def setup(self, stage=None):
        self.prior_stats = build_event_duration_prior_stats(str(self.cfg.DATA.TRAIN_CACHE))
        self.verb_vocab = build_event_duration_verb_vocab(str(self.cfg.DATA.TRAIN_CACHE))
        self.train_ds = EventDuraDataset(str(self.cfg.DATA.TRAIN_CACHE), self.prior_stats, self.verb_vocab, int(self.cfg.DATA.MAX_TRAIN_SAMPLES))
        self.val_ds = EventDuraDataset(str(self.cfg.DATA.VAL_CACHE), self.prior_stats, self.verb_vocab, int(self.cfg.DATA.MAX_VAL_SAMPLES))
        self._collate = lambda batch: collate_event_dura_records(batch)

    def train_dataloader(self):
        return DataLoader(
            self.train_ds,
            batch_size=int(self.cfg.TRAIN.BATCH_SIZE),
            shuffle=True,
            drop_last=True,
            pin_memory=True,
            num_workers=int(self.cfg.TRAIN.NUM_WORKERS),
            collate_fn=self._collate,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_ds,
            batch_size=int(self.cfg.TRAIN.BATCH_SIZE),
            shuffle=False,
            drop_last=False,
            pin_memory=True,
            num_workers=int(self.cfg.TRAIN.NUM_WORKERS),
            collate_fn=self._collate,
        )


class LitPredictor(pl.LightningModule):
    """Optimize event-duration residuals and report frame-domain MAE diagnostics."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.model = EventDuraPredictor(cfg)
        self.residual_weight_alpha = float(getattr(getattr(cfg, 'LOSS', cfg), 'RESIDUAL_WEIGHT_ALPHA', 1.0))
        self.residual_weight_clip = float(getattr(getattr(cfg, 'LOSS', cfg), 'RESIDUAL_WEIGHT_CLIP', 1.5))

    def _forward_batch(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        device_batch = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        return self.model(device_batch)

    def _shared_step(self, batch: Dict[str, Any], prefix: str) -> torch.Tensor:
        """Run and log the weighted residual objective for one batch.

        Args:
            batch: Collated CPU batch. ``event_dura`` and ``verb_prior_log_dura`` are
                float32 tensors ``[B]`` in raw frames and natural-log frames,
                respectively; categorical tensors are int64 and sequence masks are bool
                with true marking valid entries.
            prefix: Lightning metric namespace, normally ``"train"`` or ``"val"``.

        Returns:
            Scalar loss tensor on this module's device. Logged MAEs are measured in raw
            30-fps frames; residual diagnostics remain in natural-log frame units.
        """

        out = self._forward_batch(batch)
        event_dura = batch['event_dura'].to(self.device)
        prior_log_dura = batch['verb_prior_log_dura'].to(self.device)
        losses = event_dura_residual_loss(
            out['event_log_dura_delta'],
            prior_log_dura,
            event_dura,
            residual_weight_alpha=self.residual_weight_alpha,
            residual_weight_clip=self.residual_weight_clip,
        )
        batch_size = len(batch['verbs'])
        self.log(f'{prefix}/loss', losses['loss'], prog_bar=(prefix == 'val'), on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log(f'{prefix}/mae_event_dura', losses['mae_event_dura'], on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log(f'{prefix}/mae_prior_event_dura', losses['mae_prior_event_dura'], on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log(f'{prefix}/mae_gain_vs_prior', losses['mae_prior_event_dura'] - losses['mae_event_dura'], on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log(f'{prefix}/mean_abs_delta_target', losses['mean_abs_delta_target'], on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log(f'{prefix}/mean_abs_delta_pred', losses['mean_abs_delta_pred'], on_epoch=True, sync_dist=True, batch_size=batch_size)
        return losses['loss']

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, 'train')

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, 'val')

    def configure_optimizers(self):
        lr = float(self.cfg.TRAIN.LR)
        wd = float(self.cfg.TRAIN.WEIGHT_DECAY)
        optimizer = AdamW([p for p in self.model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
        scheduler = CosineAnnealingLR(optimizer, T_max=max(1, int(self.cfg.TRAIN.EPOCHS)), eta_min=lr * 0.1)
        return [optimizer], [scheduler]


def _strip_module_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if not any(k.startswith('module.') for k in state_dict.keys()):
        return state_dict
    return {k[7:] if k.startswith('module.') else k: v for k, v in state_dict.items()}


def _load_only_weights(module: LitPredictor, ckpt_path: str):
    """Load predictor weights without restoring optimizer or trainer state.

    Args:
        module: Destination Lightning wrapper.
        ckpt_path: Lightning checkpoint containing ``state_dict`` or a raw tensor mapping.
            Optional ``module.`` and ``model.`` prefixes are removed before loading on CPU.

    Notes:
        Loading uses ``strict=False`` and only prints missing/unexpected counts. The
        function does not reject a checkpoint with no compatible predictor keys.

    Raises:
        ValueError: If the decoded checkpoint payload is not a mapping.
    """

    ckpt = torch.load(ckpt_path, map_location='cpu')
    raw = ckpt.get('state_dict', ckpt)
    if not isinstance(raw, dict):
        raise ValueError(f'Invalid checkpoint format: {ckpt_path}')
    raw = _strip_module_prefix(raw)
    model_state = {k[len('model.'):]: v for k, v in raw.items() if k.startswith('model.')}
    if not model_state:
        model_state = raw
    missing, unexpected = module.model.load_state_dict(model_state, strict=False)
    print(f'[event-dura] load-onlyweights: loaded={len(model_state)} missing={len(missing)} unexpected={len(unexpected)}')


def _bool_override(curr: bool, new_val):
    if new_val is None:
        return curr
    return bool(new_val)


def main():
    """Configure data, resume policy, callbacks, devices, and Lightning training.

    ``--onlyweights`` starts a new optimizer/scheduler run after the permissive model-only
    load. Otherwise ``--resume`` is passed to Lightning for a full training-state resume.
    Fresh runs may clear ``TRAIN.LOG_DIR`` when configured. The best ``val/loss`` and last
    checkpoints are saved in that directory.
    """

    args = parse_args()
    cfg = get_config(args.cfg)
    if args.log_dir is not None:
        cfg.TRAIN.LOG_DIR = str(args.log_dir)
    if args.resume is not None:
        cfg.TRAIN.RESUME = str(args.resume)
    cfg.TRAIN.ONLYWEIGHTS = _bool_override(bool(cfg.TRAIN.ONLYWEIGHTS), args.onlyweights)
    cfg.TRAIN.CLEAR_LOG_DIR = _bool_override(bool(cfg.TRAIN.CLEAR_LOG_DIR), args.clear_log_dir)

    pl.seed_everything(int(cfg.TRAIN.SEED), workers=True)
    log_dir = str(cfg.TRAIN.LOG_DIR)
    resume = str(cfg.TRAIN.RESUME) if str(cfg.TRAIN.RESUME) else ''
    onlyweights = bool(cfg.TRAIN.ONLYWEIGHTS)
    clear_log_dir = bool(cfg.TRAIN.CLEAR_LOG_DIR)
    if clear_log_dir and (not resume):
        clear_folder(log_dir)
    os.makedirs(log_dir, exist_ok=True)

    dm = PredictorDataModule(cfg)
    dm.setup('fit')
    print(f'[event-dura] train samples: {len(dm.train_ds)}')
    print(f'[event-dura] val samples:   {len(dm.val_ds)}')
    print(f'[event-dura] verb priors:   {len(dm.prior_stats.get("verb_counts", {}))}')
    print(f'[event-dura] verb vocab size: {len(dm.verb_vocab.get("idx_to_verb", []))}')
    print(f'[event-dura] global prior dura: {math.exp(float(dm.prior_stats["global_prior_log_dura"])):.2f}')

    lit = LitPredictor(cfg)
    if resume and onlyweights:
        _load_only_weights(lit, resume)
        resume_for_trainer = None
    else:
        resume_for_trainer = resume if resume else None

    ckpt_cb = ModelCheckpoint(dirpath=log_dir, monitor='val/loss', mode='min', save_top_k=1, save_last=True, filename='best-{epoch:03d}-{val_loss:.6f}', auto_insert_metric_name=False)
    es_cb = EarlyStopping(monitor='val/loss', mode='min', patience=int(getattr(cfg.TRAIN, 'EARLY_STOPPING_PATIENCE', 10)), min_delta=float(getattr(cfg.TRAIN, 'EARLY_STOPPING_MIN_DELTA', 5e-4)))

    gpus = int(cfg.TRAIN.GPUS)
    use_gpu = torch.cuda.is_available() and gpus > 0
    accelerator = 'gpu' if use_gpu else 'cpu'
    devices = gpus if use_gpu else 1
    strategy = str(cfg.TRAIN.DDP_STRATEGY) if (use_gpu and gpus > 1) else 'auto'

    trainer = pl.Trainer(
        max_epochs=int(cfg.TRAIN.EPOCHS),
        default_root_dir=log_dir,
        check_val_every_n_epoch=int(cfg.TRAIN.CHECK_VAL_EVERY_N_EPOCH),
        callbacks=[ckpt_cb, es_cb, TQDMProgressBar(refresh_rate=100)],
        num_sanity_val_steps=int(cfg.TRAIN.NUM_SANITY_VAL_STEPS),
        accelerator=accelerator,
        devices=devices,
        strategy=strategy,
        log_every_n_steps=50,
    )
    trainer.fit(lit, datamodule=dm, ckpt_path=resume_for_trainer)


if __name__ == '__main__':
    main()
