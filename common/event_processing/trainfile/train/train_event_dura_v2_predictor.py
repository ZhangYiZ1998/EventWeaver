"""Train the sequence-conditioned Event Duration V2 predictor.

The model predicts each event's natural-log duration residual over a training-derived verb
prior and an event share within the enclosing caption. All durations are raw 30-fps frame
counts; padded event positions are excluded by a boolean validity mask.

Inputs: A YAML config, train/validation sequence JSONL files, and optionally a Lightning
    or model-only checkpoint. Each JSONL row contains caption metadata, ``total_dura_gt``,
    and an ``events`` list produced by the V2 sequence-dataset builder.
Outputs: Best-``val/loss`` and last Lightning checkpoints under ``TRAIN.LOG_DIR`` with a
    ``state_dict`` (normally ``model.*`` keys) and full trainer state.

Example:
    python common/event_processing/trainfile/train/train_event_dura_v2_predictor.py \
        --cfg common/event_processing/configs/archive_20260506/event_dura_v2_raw30.yaml
"""

import argparse
import json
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
from newproj.models.event_dura_v2_predictor import (
    EventDuraV2Predictor,
    build_event_dura_v2_verb_vocab,
    collate_event_dura_v2_records,
    event_dura_v2_loss,
)


def parse_args():
    parser = argparse.ArgumentParser('Train event_dura V2 sequence-conditioned predictor')
    parser.add_argument('--cfg', type=str, default='newproj/configs/event_dura_v2_raw30.yaml')
    parser.add_argument('--log_dir', type=str, default=None)
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--onlyweights', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--clear_log_dir', action=argparse.BooleanOptionalAction, default=None)
    return parser.parse_args()


class EventDuraV2Dataset(Dataset):
    """Load and filter sequence-level duration records from JSONL.

    Args:
        jsonl_path: UTF-8 JSONL path. Rows require a nonempty ``caption``, positive
            ``total_dura_gt`` in raw 30-fps frames, and at least one event with positive
            ``effective_event_dura``.
        max_samples: Positive values retain the first records; nonpositive values retain
            all valid records.

    Notes:
        Invalid events are removed independently, and ``num_events`` is rewritten to the
        retained event count. Other row fields are preserved.

    Raises:
        FileNotFoundError: If ``jsonl_path`` does not exist.
        RuntimeError: If filtering leaves no records.
    """

    def __init__(self, jsonl_path: str, max_samples: int = -1):
        if not os.path.exists(jsonl_path):
            raise FileNotFoundError(jsonl_path)
        self.records: List[Dict[str, Any]] = []
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if int(rec.get('total_dura_gt', 0)) <= 0:
                    continue
                if not str(rec.get('caption', '')).strip():
                    continue
                events = rec.get('events', []) or []
                if not events:
                    continue
                valid_events = [ev for ev in events if float(ev.get('effective_event_dura', 0)) > 0]
                if not valid_events:
                    continue
                rec['events'] = valid_events
                rec['num_events'] = len(valid_events)
                self.records.append(rec)
        if max_samples > 0:
            self.records = self.records[: int(max_samples)]
        if not self.records:
            raise RuntimeError(f'No valid samples found in {jsonl_path}')

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.records[idx]


class PredictorDataModule(pl.LightningDataModule):
    """Create V2 datasets and pad them with a train-derived verb vocabulary.

    Validation-only verbs map to the training vocabulary's ``unk_idx``. Collated event
    tensors use shape ``[B,L]`` and ``event_mask=True`` for real events; feature tensors
    may add a final category dimension.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.train_ds = None
        self.val_ds = None
        self.verb_vocab = None
        self._collate = None

    def setup(self, stage=None):
        self.verb_vocab = build_event_dura_v2_verb_vocab(str(self.cfg.DATA.TRAIN_JSONL))
        self.train_ds = EventDuraV2Dataset(str(self.cfg.DATA.TRAIN_JSONL), int(self.cfg.DATA.MAX_TRAIN_SAMPLES))
        self.val_ds = EventDuraV2Dataset(str(self.cfg.DATA.VAL_JSONL), int(self.cfg.DATA.MAX_VAL_SAMPLES))
        verb_to_idx = dict(self.verb_vocab['verb_to_idx'])
        unk_idx = int(self.verb_vocab['unk_idx'])
        self._collate = lambda batch: collate_event_dura_v2_records(batch, verb_to_idx=verb_to_idx, unk_verb_idx=unk_idx)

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
    """Optimize duration-residual and within-sequence duration-share objectives."""

    def __init__(self, cfg, verb_vocab: Dict[str, Any]):
        super().__init__()
        self.cfg = cfg
        self.model = EventDuraV2Predictor(cfg, verb_vocab=verb_vocab)
        self.residual_weight_alpha = float(getattr(getattr(cfg, 'LOSS', cfg), 'RESIDUAL_WEIGHT_ALPHA', 1.0))
        self.residual_weight_clip = float(getattr(getattr(cfg, 'LOSS', cfg), 'RESIDUAL_WEIGHT_CLIP', 1.5))
        self.share_loss_weight = float(getattr(getattr(cfg, 'LOSS', cfg), 'SHARE_LOSS_WEIGHT', 0.5))

    def _forward_batch(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        device_batch = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        return self.model(device_batch)

    def _shared_step(self, batch: Dict[str, Any], prefix: str) -> torch.Tensor:
        """Run the masked V2 objective and log sequence/event-weighted diagnostics.

        Args:
            batch: Padded batch whose float32 ``event_dura`` and
                ``verb_prior_log_dura`` tensors are ``[B,L]`` in raw frames and natural-log
                frames. ``event_mask[B,L]`` is bool and true only at valid events.
            prefix: Lightning metric namespace, normally ``"train"`` or ``"val"``.

        Returns:
            Scalar loss tensor on the module device. Frame-domain MAEs exclude padded
            events; share losses are computed per sequence.
        """

        out = self._forward_batch(batch)
        losses = event_dura_v2_loss(
            out['event_log_dura_delta'],
            out['event_share_logits'],
            batch['verb_prior_log_dura'].to(self.device),
            batch['event_dura'].to(self.device),
            batch['event_mask'].to(self.device),
            residual_weight_alpha=self.residual_weight_alpha,
            residual_weight_clip=self.residual_weight_clip,
            share_loss_weight=self.share_loss_weight,
        )
        batch_size = len(batch['captions'])
        self.log(f'{prefix}/loss', losses['loss'], prog_bar=(prefix == 'val'), on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log(f'{prefix}/reg_loss', losses['reg_loss'], on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log(f'{prefix}/share_loss', losses['share_loss'], on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log(f'{prefix}/mae_event_dura', losses['mae_event_dura'], on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log(f'{prefix}/mae_prior_event_dura', losses['mae_prior_event_dura'], on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log(f'{prefix}/mae_gain_vs_prior', losses['mae_gain_vs_prior'], on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log(f'{prefix}/share_l1', losses['share_l1'], on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log(f'{prefix}/share_dura_mae', losses['share_dura_mae'], on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log(f'{prefix}/mean_abs_delta_target', losses['mean_abs_delta_target'], on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log(f'{prefix}/mean_abs_delta_pred', losses['mean_abs_delta_pred'], on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log(f'{prefix}/mean_target_mass_sum', losses['mean_target_mass_sum'], on_epoch=True, sync_dist=True, batch_size=batch_size)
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
    """Load V2 predictor tensors without restoring Lightning training state.

    Args:
        module: Destination Lightning wrapper.
        ckpt_path: Lightning checkpoint with ``state_dict`` or a raw tensor mapping.
            ``module.`` and then ``model.`` prefixes are removed when present.

    Notes:
        Loading is CPU-based and uses ``strict=False``. Missing/unexpected counts are
        printed, but a checkpoint with no compatible predictor tensors is not rejected.

    Raises:
        ValueError: If the checkpoint payload is not a mapping.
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
    print(f'[event-dura-v2] load-onlyweights: loaded={len(model_state)} missing={len(missing)} unexpected={len(unexpected)}')


def _bool_override(curr: bool, new_val):
    if new_val is None:
        return curr
    return bool(new_val)


def main():
    """Build the V2 training pipeline and apply the selected resume policy.

    ``--onlyweights`` performs a permissive model-only load and starts fresh optimizer and
    scheduler state. A normal ``--resume`` delegates full-state restoration to Lightning.
    The run writes best-``val/loss`` and last checkpoints to ``TRAIN.LOG_DIR``.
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
    print(f'[event-dura-v2] train samples: {len(dm.train_ds)}')
    print(f'[event-dura-v2] val samples:   {len(dm.val_ds)}')
    print(f'[event-dura-v2] verb vocab size: {len(dm.verb_vocab.get("idx_to_verb", []))}')

    lit = LitPredictor(cfg, verb_vocab=dm.verb_vocab)
    print(f'[event-dura-v2] use_text_total_context: {bool(getattr(lit.model, "use_text_total_context", False))}')
    if bool(getattr(lit.model, "use_text_total_context", False)):
        print(f'[event-dura-v2] text_total_context_meta: {getattr(lit.model, "text_total_context_meta", {})}')
    if resume and onlyweights:
        _load_only_weights(lit, resume)
        resume_for_trainer = None
    else:
        resume_for_trainer = resume if resume else None

    ckpt_cb = ModelCheckpoint(
        dirpath=log_dir,
        monitor='val/loss',
        mode='min',
        save_top_k=1,
        save_last=True,
        filename='best-{epoch:03d}-{val_loss:.6f}',
        auto_insert_metric_name=False,
    )
    es_cb = EarlyStopping(
        monitor='val/loss',
        mode='min',
        patience=int(getattr(cfg.TRAIN, 'EARLY_STOPPING_PATIENCE', 10)),
        min_delta=float(getattr(cfg.TRAIN, 'EARLY_STOPPING_MIN_DELTA', 5e-4)),
    )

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
