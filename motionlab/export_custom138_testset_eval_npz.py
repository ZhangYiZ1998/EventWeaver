#!/usr/bin/env python3
"""
Export full test-split generations to a consolidated .npz for the EXP1 evaluators.

Format: {sample_key: float32[T, 135]}
  - 0:132  rot6d (22 joints × 6)
  - 132:135 root_pos relative to first frame

Text selection:
  When FULL_TEXT_RANDOM_SAMPLE=True (randsample model), each call to __getitem__
  draws a random text via Python random.choice(). Use --seed to control this and
  --run-id to label the output file (e.g. test_epoch=844_rootv3_run03.npz).

Example:
    python motionlab/export_custom138_testset_eval_npz.py \
        --experiment-dir motionlab/experiments/rfmotion_seperate/custom138_text_baseline_2gpu \
        --checkpoint event_epoch=194.ckpt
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

# ── path setup (mirrors infer_custom138_examples.py) ─────────────────────────
MOTIONLAB_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = MOTIONLAB_ROOT.parent
DATASETS_ROOT = WORKSPACE_ROOT / "datasets"
if str(DATASETS_ROOT) in sys.path:
    sys.path.remove(str(DATASETS_ROOT))
sys.path.insert(0, str(DATASETS_ROOT))

from rfmotion.config import get_module_config  # noqa: E402
from rfmotion.data.get_data import get_datasets  # noqa: E402
from rfmotion.models.get_model import get_model  # noqa: E402
from models.smpl_joint import SMPLJoint  # type: ignore  # noqa: E402

# reuse utilities from inference script
from infer_custom138_examples import (  # noqa: E402
    add_config_arguments,
    resolve_runtime_config,
    ROOT_PREDICTOR_V3_CKPT,
    ROOT_PREDICTOR_HUMAN3D_MEAN,
    ROOT_PREDICTOR_HUMAN3D_STD,
    ROOT_PREDICTOR_V1_CFG,
    _load_checkpoint_into_model,
    generate_text_features_batch,
    generate_source_text_features_batch,
    load_root_predictor_v3,
    reconstruct_root_predictor_trajectory_joints,
    resolve_smpl_model_path,
    smooth_temporal_features,
)

# ─────────────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the test-split export.

    Returns:
        argparse.Namespace: Parsed options. See the per-argument help strings.
    """
    p = argparse.ArgumentParser(description="Export test-split generations to eval-format .npz")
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
                        "lacks one. Used to let a full-sentence model (fullseq) generate on "
                        "subject-less event texts.")
    return p.parse_args()


# Subject noun-phrases that count as "already has a subject" if present ANYWHERE
# in the text (some event captions carry the subject mid-sentence, not at the start).
_SUBJECT_CONTAINS = (
    "a person", "the person", "a man", "the man", "a woman", "the woman",
    "a human", "the human", "a figure", "the figure", "someone", "somebody",
)
# Pronoun subjects that only count when the text STARTS with them.
_SUBJECT_STARTS = ("he ", "she ", "they ", "it ", "this person", "person ")


def _maybe_prepend_subject(text: str, subject: str) -> str:
    """Prepend `subject` to `text` unless `text` already names a subject.

    Skip if a subject noun-phrase (a person / a man / ...) appears anywhere, or
    a pronoun subject appears at the start. Otherwise the event text is a bare
    verb phrase (e.g. 'punches with right fist') and we prepend the subject.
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
    """Pick a checkpoint from an experiment directory by filename order.

    Note this sorts ``epoch=*.ckpt`` names lexicographically rather than by epoch
    number, so it is not equivalent to
    :func:`infer_custom138_examples.resolve_best_checkpoint`.

    Args:
        exp_dir (Path): Experiment directory containing a ``checkpoints/`` subdir.

    Returns:
        Path: Last checkpoint in lexicographic order.

    Raises:
        FileNotFoundError: If no ``epoch=*.ckpt`` exists.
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
    """Convert normalized 138D features + root predictor trajectory to rotroot135.

    Args:
        feat_smoothed: (T, 138) normalized features
        feature_mean:  (138,) or (1, 138)
        feature_std:   (138,) or (1, 138)
        root_traj:     (T, 3) absolute root positions from root predictor

    Returns:
        float32 (T, 135): rot6d (0:132) + root_pos relative to frame 0 (132:135)
    """
    mean = feature_mean.view(-1)[:138]
    std = feature_std.view(-1)[:138]
    feat_denorm = feat_smoothed * std + mean  # (T, 138)
    rot6d = feat_denorm[:, :132].detach().cpu().numpy().astype(np.float32)
    root_rel = (root_traj - root_traj[:1]).detach().cpu().numpy().astype(np.float32)
    return np.concatenate([rot6d, root_rel], axis=1)  # (T, 135)


def main() -> None:
    """Generate the whole test split and export it in the evaluation NPZ format.

    Iterates the split with a plain DataLoader, generates each batch through the
    route implied by the checkpoint's ``condition_type`` (source_text editing, or
    pure text-to-motion for the event and fullseq baselines), temporally smooths the
    result, replaces the root trajectory with a root predictor v3 prediction, and
    stores each sample as a ``(T, 135)`` rotroot135 array.

    Because the randsample datasets draw one caption per ``__getitem__`` call, the
    seed determines which text each sample was generated from; the chosen text is
    recorded in the JSON sidecar so a run can be reproduced and audited.

    Side effects: writes ``<output>.npz`` keyed by sample key, and a sidecar
    ``<output>.json`` holding run metadata and the per-sample text/length actually
    used. Seeds the global ``torch``/``numpy``/``random`` RNGs and prints progress.

    Raises:
        FileNotFoundError: If the experiment directory has no config or checkpoint.
    """
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    exp_dir = Path(args.experiment_dir).expanduser().resolve()
    cfg = resolve_runtime_config(exp_dir, args.config, args.config_assets,
                                 snapshot_pattern="config_*.yaml")

    # Detect model condition_type from config to decide inference mode
    model_condition_type = str(cfg.model.get("condition_type", "text")).strip()
    if model_condition_type != "source_text":
        # pure-text model: disable boundary prefix (not needed)
        cfg.DATASET.CUSTOM138.USE_BOUNDARY_CONDITION = False
    print(f"[export] condition_type={model_condition_type}")

    checkpoint_path = Path(args.checkpoint).expanduser().resolve() if args.checkpoint else _find_best_checkpoint(exp_dir)
    print(f"[export] checkpoint: {checkpoint_path}")

    # ── load model + dataset ──────────────────────────────────────────────────
    datasets = get_datasets(cfg)
    datamodule = datasets[0]
    dataset = datamodule.test_dataset if args.split == "test" else datamodule.val_dataset
    print(f"[export] {args.split} split: {len(dataset)} samples")

    model = get_model(cfg, datamodule)
    _load_checkpoint_into_model(model, checkpoint_path)
    model = model.to(device).eval()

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
    print(f"[export] root predictor v3 loaded")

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
        # move to device
        batch_gpu = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

        # Optionally prepend a subject to subject-less texts (fullseq-on-events).
        # Mutate both batch_gpu (drives generation) and batch (drives metadata).
        if args.prepend_subject and "text" in batch_gpu and isinstance(batch_gpu["text"], (list, tuple)):
            new_texts = [_maybe_prepend_subject(t, args.prepend_subject) for t in batch_gpu["text"]]
            batch_gpu["text"] = new_texts
            batch["text"] = new_texts

        with torch.no_grad():
            if model_condition_type == "source_text":
                batch_result = generate_source_text_features_batch(model, batch_gpu, stage="demo")
                feat_key = "edited_features"
            else:
                batch_result = generate_text_features_batch(model, batch_gpu, stage="demo")
                feat_key = "inpaint_features"

        raw_len = batch["length"]
        lengths = [int(x) for x in (raw_len.tolist() if isinstance(raw_len, torch.Tensor) else raw_len)]
        keys = [str(k) for k in batch["key"]]
        texts = [str(t) for t in batch.get("text", [""] * len(keys))]

        for i, (key, length) in enumerate(zip(keys, lengths)):
            # raw generated features (normalized 138D), trim to actual length
            feat = batch_result[feat_key][i, :length].to(device=device, dtype=torch.float32)

            # temporal smoothing
            feat_smoothed, _ = smooth_temporal_features(feat, args.smooth_window, args.smooth_passes)

            # root predictor → (joints_3d, root_traj, contact_ids)
            _, root_traj, _ = reconstruct_root_predictor_trajectory_joints(
                feat_smoothed, feature_mean, feature_std, smpl_model, root_predictor_runtime
            )

            # convert to eval rotroot135 format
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

    # ── save .npz ─────────────────────────────────────────────────────────────
    if args.output_npz:
        out_path = Path(args.output_npz).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = exp_dir / "eval_exports"
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_tag = checkpoint_path.stem  # e.g. epoch=844
        if args.run_id >= 0:
            out_path = out_dir / f"{args.split}_{ckpt_tag}_rootv3_run{args.run_id:02d}.npz"
        else:
            out_path = out_dir / f"{args.split}_{ckpt_tag}_rootv3.npz"

    np.savez(str(out_path), **results)
    print(f"[export] saved {len(results)} samples → {out_path}")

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
    print(f"[export] saved text sidecar → {sidecar_path}")


if __name__ == "__main__":
    raise SystemExit(main())
