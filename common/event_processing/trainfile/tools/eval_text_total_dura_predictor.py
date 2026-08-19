"""Evaluate caption-to-total-duration predictions against simple train priors.

The script compares checkpoint predictions with constant mean and median durations derived
only from the training JSONL. Model loss is evaluated in natural-log frame space; MAE and
RMSE are reported as raw 30-fps frame counts.

Inputs: Predictor YAML, checkpoint, train JSONL for priors, and a selected split JSONL.
    Test JSONL is inferred by replacing ``_val.jsonl`` in ``DATA.VAL_JSONL``.
Outputs: Metrics printed as JSON and optionally written to ``--out_json``. The object
    contains paths/counts, model loss/MAE/RMSE, prior values and errors, gains, and counts
    of samples on which the model strictly beats each prior.

Example:
    python common/event_processing/trainfile/tools/eval_text_total_dura_predictor.py \
        --ckpt checkpoints/text_total_dura.ckpt --split val
"""

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader, Dataset

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from common.datautil import get_config
from newproj.models.text_total_dura_predictor import TextTotalDuraPredictor, total_dura_distribution_loss
from newproj.models.text_total_dura_predictor import collate_fn


def parse_args():
    parser = argparse.ArgumentParser("Evaluate text->total_dura predictor against simple priors")
    parser.add_argument("--cfg", type=str, default="newproj/configs/text_total_dura_raw30.yaml")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out_json", type=str, default="")
    return parser.parse_args()


class TextTotalDuraEvalDataset(Dataset):
    """Load valid caption/total-frame rows for evaluation.

    Args:
        jsonl_path: UTF-8 JSONL whose valid rows have a nonblank ``caption`` and positive
            ``total_dura`` in raw 30-fps frames.
        max_samples: Positive values keep the first valid records; nonpositive values keep
            the full file.

    Raises:
        FileNotFoundError: If ``jsonl_path`` does not exist.
        RuntimeError: If filtering leaves no records.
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
                if int(rec.get("total_dura", 0)) <= 0:
                    continue
                if not str(rec.get("caption", "")).strip():
                    continue
                self.records.append(rec)
        if max_samples > 0:
            self.records = self.records[: int(max_samples)]
        if not self.records:
            raise RuntimeError(f"No valid samples found in {jsonl_path}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.records[idx]


def _strip_module_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if not any(k.startswith("module.") for k in state_dict.keys()):
        return state_dict
    return {k[7:] if k.startswith("module.") else k: v for k, v in state_dict.items()}


def _load_model(cfg, ckpt_path: str, device: torch.device) -> TextTotalDuraPredictor:
    """Construct and permissively load the total-duration predictor.

    Args:
        cfg: Predictor model configuration.
        ckpt_path: Lightning checkpoint containing ``state_dict`` or a raw tensor mapping;
            optional ``module.`` and ``model.`` prefixes are removed.
        device: Destination PyTorch device.

    Returns:
        A ``TextTotalDuraPredictor`` on ``device`` in evaluation mode.

    Notes:
        ``strict=False`` loading only prints missing/unexpected counts and does not reject
        zero compatible predictor tensors.

    Raises:
        ValueError: If the decoded checkpoint payload is not a mapping.
    """

    model = TextTotalDuraPredictor(cfg).to(device)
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
        f"[text-total-dura-eval] checkpoint load: "
        f"loaded={len(model_state)} missing={len(missing)} unexpected={len(unexpected)}"
    )
    model.eval()
    return model


def _load_train_priors(train_jsonl: str) -> Dict[str, float]:
    """Compute constant raw-frame baselines from positive training durations.

    Args:
        train_jsonl: UTF-8 JSONL containing ``total_dura`` in raw 30-fps frames.

    Returns:
        ``mean_prior`` and ``median_prior`` as frame counts plus
        ``num_train_samples`` used to estimate them.

    Raises:
        RuntimeError: If the file contains no positive ``total_dura`` value.
    """

    vals: List[float] = []
    with open(train_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            dura = float(rec.get("total_dura", 0.0))
            if dura > 0.0:
                vals.append(dura)
    if not vals:
        raise RuntimeError(f"No valid total_dura values in {train_jsonl}")
    vals_t = torch.tensor(vals, dtype=torch.float32)
    return {
        "mean_prior": float(vals_t.mean().item()),
        "median_prior": float(vals_t.median().item()),
        "num_train_samples": int(vals_t.numel()),
    }


@torch.no_grad()
def evaluate(
    cfg,
    ckpt_path: str,
    split: str,
    batch_size: int,
    num_workers: int,
    max_samples: int,
    device: torch.device,
):
    """Evaluate model predictions and constant training priors on one split.

    Args:
        cfg: Configuration with train and validation JSONL paths.
        ckpt_path: Predictor checkpoint path.
        split: ``"train"``, ``"val"``, or ``"test"``. Test path inference performs a
            literal ``_val.jsonl`` suffix replacement on ``DATA.VAL_JSONL``.
        batch_size: Number of captions per non-shuffled batch.
        num_workers: DataLoader worker count.
        max_samples: Positive values truncate valid records; nonpositive values keep all.
        device: Device for model inference and float batch tensors.

    Returns:
        JSON-serializable mapping with source paths, sample count, Gaussian NLL ``loss`` in
        natural-log frame space, model/prior MAE and RMSE in raw 30-fps frames, frame-valued
        mean/median priors, MAE gains, strict-win counts, and the training-prior sample
        count.
    """

    split_to_path = {
        "train": str(cfg.DATA.TRAIN_JSONL),
        "val": str(cfg.DATA.VAL_JSONL),
        "test": str(cfg.DATA.VAL_JSONL).replace("_val.jsonl", "_test.jsonl"),
    }
    jsonl_path = split_to_path[split]
    ds = TextTotalDuraEvalDataset(jsonl_path, max_samples=max_samples)
    loader = DataLoader(
        ds,
        batch_size=int(batch_size),
        shuffle=False,
        drop_last=False,
        pin_memory=True,
        num_workers=int(num_workers),
        collate_fn=collate_fn,
    )
    priors = _load_train_priors(str(cfg.DATA.TRAIN_JSONL))
    model = _load_model(cfg, ckpt_path, device=device)

    total_samples = 0
    total_loss = 0.0
    total_mae = 0.0
    total_sqerr = 0.0
    total_mae_mean = 0.0
    total_sqerr_mean = 0.0
    total_mae_median = 0.0
    total_sqerr_median = 0.0
    num_better_than_mean = 0
    num_better_than_median = 0

    mean_prior = float(priors["mean_prior"])
    median_prior = float(priors["median_prior"])

    for batch in loader:
        device_batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        out = model(device_batch)
        losses = total_dura_distribution_loss(
            out["total_log_dura_mu"],
            out["total_log_dura_sigma"],
            device_batch["total_dura"],
        )
        pred = losses["pred_total_dura"]
        gt = device_batch["total_dura"]
        count = int(gt.numel())
        total_samples += count
        total_loss += float(losses["loss"].item()) * count
        total_mae += float((pred - gt).abs().sum().item())
        total_sqerr += float(((pred - gt) ** 2).sum().item())

        mean_pred = torch.full_like(gt, mean_prior)
        median_pred = torch.full_like(gt, median_prior)
        mean_abs = (mean_pred - gt).abs()
        median_abs = (median_pred - gt).abs()
        model_abs = (pred - gt).abs()
        total_mae_mean += float(mean_abs.sum().item())
        total_sqerr_mean += float(((mean_pred - gt) ** 2).sum().item())
        total_mae_median += float(median_abs.sum().item())
        total_sqerr_median += float(((median_pred - gt) ** 2).sum().item())
        num_better_than_mean += int((model_abs < mean_abs).sum().item())
        num_better_than_median += int((model_abs < median_abs).sum().item())

    metrics = {
        "split": split,
        "jsonl_path": jsonl_path,
        "ckpt": ckpt_path,
        "duration_unit": "frames_30fps",
        "num_samples": total_samples,
        "loss": total_loss / max(total_samples, 1),
        "mae_total_dura": total_mae / max(total_samples, 1),
        "rmse_total_dura": math.sqrt(total_sqerr / max(total_samples, 1)),
        "mean_prior": mean_prior,
        "median_prior": median_prior,
        "mae_mean_prior": total_mae_mean / max(total_samples, 1),
        "rmse_mean_prior": math.sqrt(total_sqerr_mean / max(total_samples, 1)),
        "mae_median_prior": total_mae_median / max(total_samples, 1),
        "rmse_median_prior": math.sqrt(total_sqerr_median / max(total_samples, 1)),
        "mae_gain_vs_mean_prior": (total_mae_mean - total_mae) / max(total_samples, 1),
        "mae_gain_vs_median_prior": (total_mae_median - total_mae) / max(total_samples, 1),
        "num_better_than_mean_prior": num_better_than_mean,
        "num_better_than_median_prior": num_better_than_median,
        "train_num_samples_for_prior": int(priors["num_train_samples"]),
    }
    return metrics


def main():
    """Evaluate the requested split and print/write the resulting metrics JSON."""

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
