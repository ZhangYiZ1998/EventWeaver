#!/usr/bin/env python3
"""Export a MARDM split with the first-party MotionLab evaluation contract.

This is the MARDM analogue of
``motionlab/export_custom138_testset_eval_npz.py``. The NPZ maps each sample
key to ``float32[T, 135]``: columns ``0:132`` are rot6d for 22 joints and
``132:135`` are root positions relative to frame 0. A same-stem JSON sidecar
records run metadata and the caption and frame length used for each key.

MARDM-specific deviations are model loading and generation.
``load_mardm_from_checkpoint`` runs the checkpoint hook that restores omitted
frozen ``text_encoder.*`` parameters, and ``generate_mardm_features_batch``
adapts MARDM's masked-autoregressive API instead of calling MotionLab's
diffusion decoder. Root predictor v3, SMPL forward kinematics, smoothing,
rotroot135 conversion, and output keys follow the first-party exporter.

Example:
    python mardm/motionlab_adapters/export_mardm_testset_eval_npz.py \
        --experiment-dir motionlab/experiments/mardm/debug--mardm_custom138_text_baseline_2gpu \
        --checkpoint epoch=234.ckpt
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent  # Repository root.
MOTIONLAB_ROOT = WORKSPACE_ROOT / "motionlab"
DATASETS_ROOT = WORKSPACE_ROOT / "datasets"
if str(DATASETS_ROOT) in sys.path:
    sys.path.remove(str(DATASETS_ROOT))
sys.path.insert(0, str(DATASETS_ROOT))

from rfmotion.data.get_data import get_datasets  # noqa: E402
from models.smpl_joint import SMPLJoint  # type: ignore  # noqa: E402

from infer_custom138_examples import (  # noqa: E402
    add_config_arguments,
    resolve_runtime_config,
    ROOT_PREDICTOR_V3_CKPT,
    ROOT_PREDICTOR_HUMAN3D_MEAN,
    ROOT_PREDICTOR_HUMAN3D_STD,
    ROOT_PREDICTOR_V1_CFG,
    load_root_predictor_v3,
    reconstruct_root_predictor_trajectory_joints,
    resolve_smpl_model_path,
    smooth_temporal_features,
)
from infer_mardm_examples import generate_mardm_features_batch  # noqa: E402
from mardm_decode_pipeline import load_mardm_from_checkpoint  # noqa: E402

# ─────────────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    """Parse MARDM test-split export options."""
    p = argparse.ArgumentParser(description="Export MARDM test-split generations to eval-format .npz")
    p.add_argument("--experiment-dir", required=True)
    add_config_arguments(p, snapshot_pattern="config_*.yaml")
    p.add_argument("--checkpoint", default="")
    p.add_argument("--output-npz", default="")
    p.add_argument("--split", default="test")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--smooth-window", type=int, default=9)
    p.add_argument("--smooth-passes", type=int, default=1)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-id", type=int, default=-1,
                   help="When >= 0, appended to output filename: test_epoch=XXX_rootv3_runNN.npz")
    p.add_argument("--prepend-subject", default="",
                   help="When set (e.g. 'a person'), prepend this subject to any text that "
                        "lacks one. Used for fullseq-on-events / event-baseline sanity checks.")
    return p.parse_args()


_SUBJECT_CONTAINS = (
    "a person", "the person", "a man", "the man", "a woman", "the woman",
    "a human", "the human", "a figure", "the figure", "someone", "somebody",
)
_SUBJECT_STARTS = ("he ", "she ", "they ", "it ", "this person", "person ")


def _maybe_prepend_subject(text: str, subject: str) -> str:
    """Prepend a subject unless the caption already contains one.

    Args:
        text: Candidate caption or event phrase.
        subject: Subject phrase to prepend when needed.

    Returns:
        str: Stripped original text or ``"{subject} {text}"``.
    """
    t = str(text).strip()
    if not t:
        return t
    low = t.lower()
    if any(s in low for s in _SUBJECT_CONTAINS):
        return t
    if any(low.startswith(s) for s in _SUBJECT_STARTS):
        return t
    return f"{subject} {t}"


def _find_best_checkpoint(exp_dir: Path) -> Path:
    """Return the lexicographically last ``epoch=*.ckpt`` path.

    Args:
        exp_dir: Experiment directory containing ``checkpoints/``.

    Returns:
        Path: Last matching path in filename order.

    Raises:
        FileNotFoundError: If no epoch checkpoint exists.

    Notes:
        Epoch numbers are not parsed. With unpadded names, lexicographic order
        can differ from numeric epoch order; pass ``--checkpoint`` explicitly
        when an experiment contains mixed-width epoch numbers.
    """
    ckpts = sorted((exp_dir / "checkpoints").glob("epoch=*.ckpt"))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found in {exp_dir / 'checkpoints'}")
    return ckpts[-1]


def _feats_to_rotroot135(
    feat_smoothed: torch.Tensor,
    feature_mean: torch.Tensor,
    feature_std: torch.Tensor,
    root_traj: torch.Tensor,
) -> np.ndarray:
    """Convert normalized CUSTOM138 features to rotroot135.

    Args:
        feat_smoothed: Normalized ``float[T, 138]`` feature tensor.
        feature_mean: CUSTOM138 mean broadcastable to 138 channels.
        feature_std: CUSTOM138 standard deviation broadcastable to 138 channels.
        root_traj: Denormalized ``float[T, 3]`` root positions in dataset
            spatial coordinates.

    Returns:
        np.ndarray: ``float32[T, 135]`` with rot6d in ``0:132`` and root
        position relative to frame 0 in ``132:135``.
    """
    mean = feature_mean.view(-1)[:138]
    std = feature_std.view(-1)[:138]
    feat_denorm = feat_smoothed * std + mean  # (T, 138)
    rot6d = feat_denorm[:, :132].detach().cpu().numpy().astype(np.float32)
    root_rel = (root_traj - root_traj[:1]).detach().cpu().numpy().astype(np.float32)
    return np.concatenate([rot6d, root_rel], axis=1)  # (T, 135)


def main() -> None:
    """Generate a configured split and write unified NPZ and JSON metadata.

    Outputs:
        The NPZ maps each dataloader sample key to ``float32[T, 135]``.
        A same-stem JSON sidecar records the chosen caption, length in frames,
        split, seed, and run id for every key.

    Raises:
        FileNotFoundError: If the experiment has no saved config or the default
            checkpoint search finds no epoch checkpoint.
    """
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    exp_dir = Path(args.experiment_dir).expanduser().resolve()
    cfg = resolve_runtime_config(exp_dir, args.config, args.config_assets,
                                 snapshot_pattern="config_*.yaml")
    print(f"[export] model_type={cfg.model.model_type}  condition_type={cfg.model.get('condition_type', 'text')}")

    checkpoint_path = Path(args.checkpoint).expanduser().resolve() if args.checkpoint else _find_best_checkpoint(exp_dir)
    print(f"[export] checkpoint: {checkpoint_path}")

    # ── load dataset ─────────────────────────────────────────────────────────
    datasets = get_datasets(cfg)
    datamodule = datasets[0]
    dataset = datamodule.test_dataset if args.split == "test" else datamodule.val_dataset
    print(f"[export] {args.split} split: {len(dataset)} samples")

    # ── load MARDM model (text_encoder.* reinserted, see docstring) ───────────
    model = load_mardm_from_checkpoint(cfg, str(checkpoint_path), device)
    print(f"[export] MARDM loaded, ae_nfeats={model.ae_nfeats}")

    feature_mean = datamodule.mean.to(device=device, dtype=torch.float32)
    feature_std = datamodule.std.to(device=device, dtype=torch.float32)

    # ── load root predictor v3 ────────────────────────────────────────────────
    smpl_model = SMPLJoint(str(resolve_smpl_model_path(cfg)), ext="npz")
    root_predictor_runtime = load_root_predictor_v3(
        cfg_path=ROOT_PREDICTOR_V1_CFG,
        checkpoint_path=ROOT_PREDICTOR_V3_CKPT,
        human3d_mean_path=ROOT_PREDICTOR_HUMAN3D_MEAN,
        human3d_std_path=ROOT_PREDICTOR_HUMAN3D_STD,
        device=device,
        init_mode="source_first",
        preserve_source_y=True,
    )
    print("[export] root predictor v3 loaded")

    # ── DataLoader ────────────────────────────────────────────────────────────
    collate_fn = datamodule.test_dataloader_options.get("collate_fn")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )

    # ── inference loop ────────────────────────────────────────────────────────
    results: dict[str, np.ndarray] = {}
    metadata: dict[str, dict[str, object]] = {}
    total = len(dataset)
    done = 0

    for batch in loader:
        batch_gpu = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

        if args.prepend_subject and "text" in batch_gpu and isinstance(batch_gpu["text"], (list, tuple)):
            new_texts = [_maybe_prepend_subject(t, args.prepend_subject) for t in batch_gpu["text"]]
            batch_gpu["text"] = new_texts
            batch["text"] = new_texts

        with torch.no_grad():
            batch_result = generate_mardm_features_batch(model, batch_gpu, stage="demo")
        feat_key = "inpaint_features"

        raw_len = batch["length"]
        lengths = [int(x) for x in (raw_len.tolist() if isinstance(raw_len, torch.Tensor) else raw_len)]
        keys = [str(k) for k in batch["key"]]
        texts = [str(t) for t in batch.get("text", [""] * len(keys))]

        for i, (key, length) in enumerate(zip(keys, lengths)):
            feat = batch_result[feat_key][i, :length].to(device=device, dtype=torch.float32)
            feat_smoothed, _ = smooth_temporal_features(feat, args.smooth_window, args.smooth_passes)
            _, root_traj, _ = reconstruct_root_predictor_trajectory_joints(
                feat_smoothed, feature_mean, feature_std, smpl_model, root_predictor_runtime
            )
            rotroot135 = _feats_to_rotroot135(feat_smoothed, feature_mean, feature_std, root_traj)
            results[key] = rotroot135
            metadata[key] = {
                "key": key,
                "text": texts[i] if i < len(texts) else "",
                "length": int(length),
                "run_id": int(args.run_id),
                "seed": int(args.seed),
                "split": str(args.split),
            }

        done += len(keys)
        if done % 200 < args.batch_size:
            print(f"[export] {done}/{total} done")

    print(f"[export] {done}/{total} done")

    if args.output_npz:
        out_path = Path(args.output_npz).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = exp_dir / "eval_exports"
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_tag = checkpoint_path.stem
        if args.run_id >= 0:
            out_path = out_dir / f"{args.split}_{ckpt_tag}_rootv3_run{args.run_id:02d}.npz"
        else:
            out_path = out_dir / f"{args.split}_{ckpt_tag}_rootv3.npz"

    np.savez(str(out_path), **results)
    print(f"[export] saved {len(results)} samples -> {out_path}")

    sidecar_path = out_path.with_suffix(".json")
    sidecar = {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "experiment_dir": str(exp_dir),
            "checkpoint": str(checkpoint_path),
            "output_npz": str(out_path),
            "split": str(args.split),
            "seed": int(args.seed),
            "run_id": int(args.run_id),
            "num_samples": int(len(results)),
            "format": "key -> selected text and generated motion length",
        },
        "samples": metadata,
    }
    sidecar_path.write_text(json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[export] saved text sidecar -> {sidecar_path}")


if __name__ == "__main__":
    raise SystemExit(main())
