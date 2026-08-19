"""Evaluate Event Duration V2 against its train-derived verb-prior baseline.

The evaluator loads a sequence checkpoint, applies the same padded batch/loss contract as
training, and aggregates residual, share, and raw-frame duration errors for one split.

Inputs: Predictor YAML, checkpoint, and a train/validation/test sequence JSONL. Test JSONL
    is inferred by replacing ``_val.jsonl`` in ``DATA.VAL_JSONL`` with ``_test.jsonl``.
Outputs: Metrics printed as JSON and optionally written to ``--out_json``. The object
    includes source paths, counts, loss components, event-duration/prior MAEs, share
    errors, and natural-log residual magnitudes.

Example:
    python common/event_processing/trainfile/tools/eval_event_dura_v2_predictor.py \
        --ckpt checkpoints/event_dura_v2.ckpt --split val
"""

import argparse
import json
import os
import sys
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader, Dataset

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from common.datautil import get_config
from newproj.models.event_dura_v2_predictor import (
    EventDuraV2Predictor,
    build_event_dura_v2_verb_vocab,
    collate_event_dura_v2_records,
    event_dura_v2_loss,
)


def parse_args():
    parser = argparse.ArgumentParser("Evaluate event_dura V2 predictor against prior baseline")
    parser.add_argument("--cfg", type=str, default="newproj/configs/event_dura_v2_raw30.yaml")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out_json", type=str, default="")
    return parser.parse_args()


class EventDuraV2Dataset(Dataset):
    """Load valid sequence records for V2 evaluation.

    Args:
        jsonl_path: UTF-8 JSONL with a nonblank caption, positive ``total_dura_gt`` in raw
            30-fps frames, and events containing positive ``effective_event_dura``.
        max_samples: Positive values keep the first valid rows; nonpositive values keep
            the full file.

    Notes:
        Invalid events are removed independently. Unlike the training dataset wrapper,
        this evaluator does not rewrite the row's ``num_events`` metadata; collation uses
        the retained ``events`` list directly.

    Raises:
        FileNotFoundError: If ``jsonl_path`` does not exist.
        RuntimeError: If no valid sequence remains.
    """

    def __init__(self, jsonl_path: str, max_samples: int = -1):
        if not os.path.exists(jsonl_path):
            raise FileNotFoundError(jsonl_path)
        self.records: List[Dict[str, Any]] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if int(rec.get("total_dura_gt", 0)) <= 0:
                    continue
                if not str(rec.get("caption", "")).strip():
                    continue
                events = rec.get("events", []) or []
                if not events:
                    continue
                valid_events = [ev for ev in events if float(ev.get("effective_event_dura", 0.0)) > 0.0]
                if not valid_events:
                    continue
                rec["events"] = valid_events
                self.records.append(rec)
        if max_samples > 0:
            self.records = self.records[: int(max_samples)]
        if not self.records:
            raise RuntimeError(f"No valid samples found in {jsonl_path}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.records[idx]


def _strip_module_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if not any(k.startswith("module.") for k in state_dict.keys()):
        return state_dict
    return {k[7:] if k.startswith("module.") else k: v for k, v in state_dict.items()}


def _load_model(cfg, ckpt_path: str, device: torch.device) -> EventDuraV2Predictor:
    """Build the train-vocabulary model and load checkpoint tensors for evaluation.

    Args:
        cfg: Predictor configuration whose ``DATA.TRAIN_JSONL`` defines the verb vocabulary.
        ckpt_path: Lightning checkpoint with ``state_dict`` or a raw tensor mapping.
            Optional ``module.`` and ``model.`` prefixes are stripped.
        device: Destination PyTorch device for model parameters and inference.

    Returns:
        An ``EventDuraV2Predictor`` on ``device`` in evaluation mode.

    Notes:
        Loading uses ``strict=False`` and prints missing/unexpected counts. It does not
        reject a checkpoint with zero compatible model tensors.

    Raises:
        ValueError: If the decoded checkpoint payload is not a mapping.
    """

    verb_vocab = build_event_dura_v2_verb_vocab(str(cfg.DATA.TRAIN_JSONL))
    model = EventDuraV2Predictor(cfg, verb_vocab=verb_vocab).to(device)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    raw = ckpt.get("state_dict", ckpt)
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid checkpoint format: {ckpt_path}")
    raw = _strip_module_prefix(raw)
    model_state = {k[len("model."):]: v for k, v in raw.items() if k.startswith("model.")}
    if not model_state:
        model_state = raw
    missing, unexpected = model.load_state_dict(model_state, strict=False)
    print(
        f"[event-dura-v2-eval] checkpoint load: "
        f"loaded={len(model_state)} missing={len(missing)} unexpected={len(unexpected)}"
    )
    model.eval()
    return model


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Average values where ``mask`` is true, returning zero for an empty mask."""

    mask_f = mask.float()
    denom = mask_f.sum().clamp_min(1.0)
    return (values * mask_f).sum() / denom


@torch.no_grad()
def evaluate(cfg, ckpt_path: str, split: str, batch_size: int, num_workers: int, max_samples: int, device: torch.device):
    """Evaluate masked event-duration and share metrics for one data split.

    Args:
        cfg: V2 configuration with train/validation JSONL paths and loss weights.
        ckpt_path: Predictor checkpoint path.
        split: One of ``"train"``, ``"val"``, or ``"test"``. Test path inference uses a
            literal ``_val.jsonl`` suffix replacement on ``DATA.VAL_JSONL``.
        batch_size: Number of caption sequences per non-shuffled batch.
        num_workers: DataLoader worker count.
        max_samples: Positive values truncate valid dataset records; nonpositive values
            evaluate all records.
        device: Device for model inference and float/int/bool batch tensors.

    Returns:
        JSON-serializable mapping with ``split``, ``jsonl_path``, ``ckpt``,
        ``duration_unit="frames_30fps"``, sequence/event counts, scalar total/regression/
        share losses, event and prior MAEs in raw frames, MAE gain, share L1,
        ``share_dura_mae`` in frames, and mean absolute target/predicted residuals in
        natural-log frame units. Padded events are excluded by ``event_mask=True`` validity
        semantics.

    Notes:
        The current aggregator weights batch-reduced ``loss``, ``reg_loss``, and
        ``share_loss`` by sequence count, while event MAEs and residual diagnostics are
        weighted by valid-event count. Because ``reg_loss`` itself is a valid-event mean,
        its reported corpus value (and the total loss containing it) can depend on batch
        composition when sequence lengths differ; this documents the implemented metric
        protocol rather than normalizing it.
    """

    split_to_path = {
        "train": str(cfg.DATA.TRAIN_JSONL),
        "val": str(cfg.DATA.VAL_JSONL),
        "test": str(cfg.DATA.VAL_JSONL).replace("_val.jsonl", "_test.jsonl"),
    }
    jsonl_path = split_to_path[split]
    ds = EventDuraV2Dataset(jsonl_path, max_samples=max_samples)
    verb_vocab = build_event_dura_v2_verb_vocab(str(cfg.DATA.TRAIN_JSONL))
    collate = lambda batch: collate_event_dura_v2_records(
        batch,
        verb_to_idx=verb_vocab["verb_to_idx"],
        unk_verb_idx=int(verb_vocab["unk_idx"]),
    )
    loader = DataLoader(
        ds,
        batch_size=int(batch_size),
        shuffle=False,
        drop_last=False,
        pin_memory=True,
        num_workers=int(num_workers),
        collate_fn=collate,
    )

    model = _load_model(cfg, ckpt_path, device=device)
    residual_weight_alpha = float(getattr(getattr(cfg, "LOSS", cfg), "RESIDUAL_WEIGHT_ALPHA", 1.0))
    residual_weight_clip = float(getattr(getattr(cfg, "LOSS", cfg), "RESIDUAL_WEIGHT_CLIP", 1.5))
    share_loss_weight = float(getattr(getattr(cfg, "LOSS", cfg), "SHARE_LOSS_WEIGHT", 0.5))

    total_events = 0.0
    total_sequences = 0
    agg = {
        "loss_sum": 0.0,
        "reg_loss_sum": 0.0,
        "share_loss_sum": 0.0,
        "mae_event_dura_sum": 0.0,
        "mae_prior_event_dura_sum": 0.0,
        "share_l1_sum": 0.0,
        "share_dura_mae_sum": 0.0,
        "mean_abs_delta_target_sum": 0.0,
        "mean_abs_delta_pred_sum": 0.0,
    }

    for batch in loader:
        device_batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        out = model(device_batch)
        losses = event_dura_v2_loss(
            out["event_log_dura_delta"],
            out["event_share_logits"],
            device_batch["verb_prior_log_dura"],
            device_batch["event_dura"],
            device_batch["event_mask"],
            residual_weight_alpha=residual_weight_alpha,
            residual_weight_clip=residual_weight_clip,
            share_loss_weight=share_loss_weight,
        )
        event_count = float(device_batch["event_mask"].sum().item())
        seq_count = int(len(batch["captions"]))
        total_events += event_count
        total_sequences += seq_count

        agg["loss_sum"] += float(losses["loss"].item()) * seq_count
        agg["reg_loss_sum"] += float(losses["reg_loss"].item()) * seq_count
        agg["share_loss_sum"] += float(losses["share_loss"].item()) * seq_count
        agg["mae_event_dura_sum"] += float(losses["mae_event_dura"].item()) * event_count
        agg["mae_prior_event_dura_sum"] += float(losses["mae_prior_event_dura"].item()) * event_count
        agg["share_l1_sum"] += float(losses["share_l1"].item()) * seq_count
        agg["share_dura_mae_sum"] += float(losses["share_dura_mae"].item()) * event_count
        agg["mean_abs_delta_target_sum"] += float(losses["mean_abs_delta_target"].item()) * event_count
        agg["mean_abs_delta_pred_sum"] += float(losses["mean_abs_delta_pred"].item()) * event_count

    metrics = {
        "split": split,
        "jsonl_path": jsonl_path,
        "ckpt": ckpt_path,
        "duration_unit": "frames_30fps",
        "num_sequences": total_sequences,
        "num_events": int(total_events),
        "loss": agg["loss_sum"] / max(total_sequences, 1),
        "reg_loss": agg["reg_loss_sum"] / max(total_sequences, 1),
        "share_loss": agg["share_loss_sum"] / max(total_sequences, 1),
        "mae_event_dura": agg["mae_event_dura_sum"] / max(total_events, 1.0),
        "mae_prior_event_dura": agg["mae_prior_event_dura_sum"] / max(total_events, 1.0),
        "mae_gain_vs_prior": (agg["mae_prior_event_dura_sum"] - agg["mae_event_dura_sum"]) / max(total_events, 1.0),
        "share_l1": agg["share_l1_sum"] / max(total_sequences, 1),
        "share_dura_mae": agg["share_dura_mae_sum"] / max(total_events, 1.0),
        "mean_abs_delta_target": agg["mean_abs_delta_target_sum"] / max(total_events, 1.0),
        "mean_abs_delta_pred": agg["mean_abs_delta_pred_sum"] / max(total_events, 1.0),
    }
    return metrics


def main():
    """Run evaluation, print the metrics JSON, and optionally persist the same object."""

    args = parse_args()
    cfg = get_config(args.cfg)
    device = torch.device(args.device)
    metrics = evaluate(
        cfg=cfg,
        ckpt_path=str(args.ckpt),
        split=str(args.split),
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        max_samples=int(args.max_samples),
        device=device,
    )
    print(json.dumps(metrics, ensure_ascii=True, indent=2))
    if args.out_json:
        parent = os.path.dirname(str(args.out_json))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=True, indent=2)


if __name__ == "__main__":
    main()
