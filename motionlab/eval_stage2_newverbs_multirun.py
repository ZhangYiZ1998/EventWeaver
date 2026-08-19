"""Export repeated EXP5 generations from a stage-2 per-verb LoRA bank.

The model and CUSTOM138 split are loaded once. Target samples are grouped by
verb so every batch routes exactly one LoRA adapter, then each run generates and
temporally smooths normalized CUSTOM138 sequences before conversion to the
common ``rotroot135`` evaluation contract.

Inputs:
    A MotionLab experiment directory, optional explicit YAML/checkpoint paths,
    CUSTOM138 assets/stats, a val/test split, and comma-separated target verbs.
    Model batches contain normalized float tensors ``[B,T,138]`` on ``device``;
    CUSTOM138 is ``rot6d[0:132] + root_pos[132:135] + root_vel[135:138]``.

Outputs:
    ``{output_dir}/run_NN/results_rotroot135.npz`` maps each event key to float32
    ``[T,135]`` (rot6d plus frame-zero-relative root position). Adjacent
    ``summary.json`` stores ``event_split``, integer ``seed``, and ``num_samples``.
    These NPZ files are direct inputs to the event-level judge/part-match script.

Example:
    python motionlab/eval_stage2_newverbs_multirun.py \
        --experiment-dir EXP_DIR --output-dir OUT --verbs kick,hop,jump \
        --num-runs 10 --device cuda
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

MOTIONLAB_ROOT = Path(__file__).resolve().parent
DATASETS_ROOT  = MOTIONLAB_ROOT.parent / "datasets"
sys.path.insert(0, str(MOTIONLAB_ROOT))
sys.path.insert(0, str(DATASETS_ROOT))

from infer_custom138_examples import (
    load_model_and_dataset,
    _set_active_verb_from_batch,
    generate_text_features_batch,
    smooth_temporal_features,
    move_batch_to_device,
    load_runtime_config,
    resolve_latest_config,
    resolve_best_checkpoint,
)


# ── helpers ────────────────────────────────────────────────────────────────────

def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _features_to_rotroot135(
    features_norm: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Convert normalized CUSTOM138 ``[T,138]`` to float32 rotroot135.

    Args:
        features_norm: Normalized float array ``[T,138]``.
        mean: CUSTOM138 mean ``[138]``.
        std: CUSTOM138 standard deviation ``[138]``.

    Returns:
        Float32 ``[T,135]`` with rotations in ``0:132`` and root position in
        ``132:135`` rebased to frame zero. Root velocity is discarded.
    """
    denorm = features_norm * std[None] + mean[None]   # (T, 138)
    rot6d = denorm[:, :132]                            # (T, 132)
    root_pos = denorm[:, 132:135]                      # (T, 3)
    root_pos_rel = root_pos - root_pos[0:1]            # relative to frame 0
    return np.concatenate([rot6d, root_pos_rel], axis=1).astype(np.float32)


def _find_target_indices(dataset, target_verbs: set[str]) -> list[int]:
    """Return dataset indices whose item-level verb is in ``target_verbs``."""
    indices = []
    for i in range(len(dataset)):
        verb = dataset.items[i].get("verb", "")
        if verb in target_verbs:
            indices.append(i)
    return indices


# ── core inference loop ────────────────────────────────────────────────────────

def run_one_epoch(
    model,
    dataset,
    target_indices: list[int],
    checkpoint_meta: dict,
    collate_fn,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    device: torch.device,
    batch_size: int = 8,
    smooth_window: int = 9,
    smooth_passes: int = 1,
) -> dict[str, np.ndarray]:
    """Generate one complete run over the selected event samples.

    Args:
        model: Loaded MotionLab model on ``device`` with a verb LoRA bank.
        dataset: CUSTOM138 dataset exposing ``items`` and sample dictionaries.
        target_indices: Dataset indices to generate, grouped internally by verb.
        checkpoint_meta: Routing metadata passed to the active-verb selector.
        collate_fn: CUSTOM138 collator producing normalized ``[B,T,138]`` motion.
        feature_mean: CUSTOM138 mean ``[138]``.
        feature_std: CUSTOM138 standard deviation ``[138]``.
        device: Torch inference device.
        batch_size: Maximum same-verb samples per batch.
        smooth_window: Temporal smoothing window in frames; ``9`` is the EXP5
            default inherited from the export pipeline.
        smooth_passes: Number of smoothing passes.

    Returns:
        Mapping ``event_key -> float32 rotroot135[T,135]``. Each output length is
        the item's requested frame count; there is no resampling or FPS change.
    """
    from collections import defaultdict
    verb_to_indices: dict[str, list[int]] = defaultdict(list)
    for i in target_indices:
        verb = dataset.items[i].get("verb", "")
        verb_to_indices[verb].append(i)

    results: dict[str, np.ndarray] = {}

    for verb, v_indices in sorted(verb_to_indices.items()):
        print(f"  [lora] verb={verb}  samples={len(v_indices)}", flush=True)
        for batch_start in range(0, len(v_indices), batch_size):
            chunk = v_indices[batch_start : batch_start + batch_size]
            samples = [dataset[i] for i in chunk]
            cpu_batch = collate_fn(samples)
            batch = move_batch_to_device(cpu_batch, device)

            with torch.no_grad():
                _set_active_verb_from_batch(model, batch, checkpoint_meta)
                batch_result = generate_text_features_batch(model, batch)

            raw_tlen = batch["length"]
            if hasattr(raw_tlen, "cpu"):
                target_lengths = raw_tlen.cpu().tolist()
            else:
                target_lengths = list(raw_tlen)
            keys = [str(k) for k in batch["key"]]

            for row, (key, tlen) in enumerate(zip(keys, target_lengths)):
                tlen = int(tlen)
                edited = batch_result["inpaint_features"][row, :tlen]
                smoothed, _ = smooth_temporal_features(edited, smooth_window, smooth_passes)
                feats_np = smoothed.detach().cpu().numpy().astype(np.float32)
                results[key] = _features_to_rotroot135(feats_np, feature_mean, feature_std)

    return results


# ── main ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    """Parse EXP5 generation, repeat, smoothing, and device options."""
    p = argparse.ArgumentParser(description="Multi-run eval for stage2 new-verb LoRA.")
    p.add_argument("--experiment-dir", required=True)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--config", default=None)
    p.add_argument("--config-assets",
                   default=str(MOTIONLAB_ROOT / "configs" / "assets.yaml"))
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--verbs", default="punch,kick,crawl",
                   help="Comma-separated target verbs to evaluate.")
    p.add_argument("--num-runs", type=int, default=10)
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--smooth-window", type=int, default=9)
    p.add_argument("--smooth-passes", type=int, default=1)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--device", default="auto")
    return p.parse_args()


def main() -> int:
    """Load one LoRA model, export every requested run, and return exit code zero."""
    args = parse_args()

    experiment_dir = Path(args.experiment_dir).resolve()
    config_path = Path(args.config).resolve() if args.config else resolve_latest_config(experiment_dir)
    checkpoint_path = Path(args.checkpoint).resolve() if args.checkpoint else resolve_best_checkpoint(experiment_dir)

    print(f"[eval] experiment_dir  : {experiment_dir}", flush=True)
    print(f"[eval] config          : {config_path}", flush=True)
    print(f"[eval] checkpoint      : {checkpoint_path}", flush=True)

    cfg = load_runtime_config(config_path, args.config_assets)
    cfg.FOLDER_EXP = str(experiment_dir)
    cfg.TRAIN.PRETRAINED = str(checkpoint_path)
    cfg.TEST.CHECKPOINTS  = str(checkpoint_path)
    cfg.DEMO.CHECKPOINTS  = str(checkpoint_path)

    device_str = args.device
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    print(f"[eval] device          : {device}", flush=True)

    model, datamodule, dataset, checkpoint_meta = load_model_and_dataset(
        cfg, checkpoint_path, args.split, device
    )
    model.eval()

    # collate_fn and mean/std from datamodule
    collate_fn   = datamodule.test_dataloader_options["collate_fn"]
    feature_mean = np.asarray(datamodule.mean.cpu().numpy(), dtype=np.float32)
    feature_std  = np.asarray(datamodule.std.cpu().numpy(),  dtype=np.float32)

    target_verbs = set(v.strip() for v in args.verbs.split(",") if v.strip())
    target_indices = _find_target_indices(dataset, target_verbs)
    print(f"[eval] target verbs    : {sorted(target_verbs)}", flush=True)
    print(f"[eval] target samples  : {len(target_indices)}", flush=True)

    # verb breakdown
    verb_counts: dict[str, int] = {}
    for i in target_indices:
        v = dataset.items[i].get("verb", "")
        verb_counts[v] = verb_counts.get(v, 0) + 1
    for v, c in sorted(verb_counts.items()):
        print(f"  {v}: {c}", flush=True)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for run_offset in range(args.num_runs):
        run_id = args.seed_start + run_offset
        seed = run_id
        _set_seed(seed)

        run_dir = output_dir / f"run_{run_id:02d}"
        run_dir.mkdir(parents=True, exist_ok=True)
        out_npz = run_dir / "results_rotroot135.npz"

        t0 = time.time()
        results = run_one_epoch(
            model=model,
            dataset=dataset,
            target_indices=target_indices,
            checkpoint_meta=checkpoint_meta,
            collate_fn=collate_fn,
            feature_mean=feature_mean,
            feature_std=feature_std,
            device=device,
            batch_size=args.batch_size,
            smooth_window=args.smooth_window,
            smooth_passes=args.smooth_passes,
        )
        elapsed = time.time() - t0

        np.savez_compressed(str(out_npz), **results)

        import json as _json
        (run_dir / "summary.json").write_text(
            _json.dumps({"event_split": args.split, "seed": seed, "num_samples": len(results)},
                        ensure_ascii=False), encoding="utf-8")

        print(f"[eval] run {run_id:02d}: {len(results)} samples  ({elapsed:.1f}s) → {out_npz}", flush=True)

    print(f"[eval] all {args.num_runs} runs done → {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
