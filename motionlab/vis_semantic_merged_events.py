#!/usr/bin/env python3
"""Render selected merged semantic events as GT-versus-generation videos.

For each fixed event specification, the script crops raw motion16 into a target
event plus boundary-conditioned source, converts both to normalized CUSTOM138,
runs source-text inference, converts predicted/target features through SMPL, and
renders the two 22-joint sequences side by side.

Inputs:
    A MotionLab experiment/config and merged checkpoint; raw motion16 files
    ``[T,J,>=12]``; CUSTOM138 mean/std ``[138]``; and an SMPL-X neutral model.
    Event ``seg`` values are passed unchanged to the current extraction helper;
    outputs retain the configured frame count with no FPS resampling.

Outputs:
    One MP4 per successfully processed target event, named
    ``{motion_id}_{member+verbs}.mp4`` and rendered at ``--fps`` (30 by default).
    Failed events are reported and skipped.

Example:
    cd motionlab
    python vis_semantic_merged_events.py --output-dir /path/to/out
"""
from __future__ import annotations

import argparse
import sys
import os
from pathlib import Path

import numpy as np
import torch

MOTIONLAB_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = MOTIONLAB_ROOT.parent
DATASETS_ROOT = WORKSPACE_ROOT / "datasets"
for p in [str(MOTIONLAB_ROOT), str(DATASETS_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

# Selected merged events: motion ID, routing verb, segment, and caption.
TARGET_EVENTS = [
    {
        "name": "004985",
        "verb": "take",
        "seg": [20, 299],
        "caption": "a standing man takes a seated position with both hands rested on his knees.",
        "members": ["take", "rest"],
    },
    {
        "name": "014610",
        "verb": "walk",
        "seg": [10, 299],
        "caption": "a person hurts their right ankle while walking and grabs it.",
        "members": ["walk", "hurt"],
    },
    {
        "name": "012593",
        "verb": "sway",
        "seg": [3, 299],
        "caption": "a individual is covering their face swaying back and forth before resting their arms at their sides.",
        "members": ["sway", "cover", "rest"],
    },
    {
        "name": "007082",
        "verb": "crouch",
        "seg": [10, 210],
        "caption": "a person is exercising by crouching down and up.",
        "members": ["crouch", "exercise"],
    },
    {
        "name": "003143",
        "verb": "turn",
        "seg": [0, 288],
        "caption": "the person starts to walk to the right then turns left in a zig zag motion",
        "members": ["turn", "zag"],
    },
    {
        "name": "005874",
        "verb": "move",
        "seg": [0, 295],
        "caption": "this person holds both arms extended to his side and moves them as if to exercise.",
        "members": ["move", "exercise"],
    },
]


def load_model_and_dataset(exp_dir: str, ckpt: str, device: torch.device,
                           config: str = None, config_assets: str = None):
    """Load the experiment config, first datamodule, and merged model.

    Args:
        exp_dir: Directory searched for ``config_*.yaml`` when ``config`` is not
            given; the lexicographically last file is selected.
        ckpt: Stage-2 checkpoint understood by ``load_state_dict_and_meta``.
        device: Torch device receiving the model.
        config: Explicit config yaml. Takes priority over the snapshot search,
            and accepts a raw experiment yaml from ``motionlab/configs/``.
        config_assets: ``assets.yaml`` used when ``config`` is a raw yaml.

    Returns:
        ``(model, cfg, datamodule)`` with the model in eval mode on ``device``.

    Raises:
        FileNotFoundError: If no experiment config exists.
    """
    from omegaconf import OmegaConf
    from rfmotion.models.get_model import get_model
    from rfmotion.data.get_data import get_datasets
    from rfmotion.stage2.verb_lora_utils import load_state_dict_and_meta

    from infer_custom138_examples import resolve_runtime_config

    exp_dir = Path(exp_dir)
    cfg = resolve_runtime_config(exp_dir, config, config_assets,
                                 snapshot_pattern="config_*.yaml")

    datasets = get_datasets(cfg)
    datamodule = datasets[0]
    model = get_model(cfg, datamodule)

    ckpt_path = Path(ckpt).resolve()
    state_dict, _trained_verbs, _verb_best, _state_verbs = load_state_dict_and_meta(str(ckpt_path))
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"[load_model] missing={len(missing)}, unexpected={len(unexpected)}")
    model.to(device).eval()
    return model, cfg, datamodule


def load_smpl(cfg):
    """Return the first available neutral SMPL-X joint model.

    Search order is MotionLab ``checkpoints/smplh``, a sibling InterGen body-model
    directory, then ``datasets/models``. ``cfg`` is retained for the existing
    caller interface but does not affect current fallback resolution.
    """
    from common.datautil import get_config
    from models.smpl_joint import SMPLJoint

    smpl_candidates = [
        MOTIONLAB_ROOT / "checkpoints" / "smplh",
        WORKSPACE_ROOT / "InterGen" / "body_models" / "smplx",
        DATASETS_ROOT / "models",
    ]
    for d in smpl_candidates:
        for f in ["SMPLX_NEUTRAL.npz", "SMPLX_NEUTRAL_2020.npz"]:
            p = d / f
            if p.exists():
                print(f"[smpl] using {p}")
                return SMPLJoint(str(p))
    raise FileNotFoundError("SMPL model not found")


def motion16_to_138(motion16: np.ndarray) -> np.ndarray:
    """Convert raw motion16 ``[T,J,16]`` to float32 CUSTOM138 ``[T,138]``.

    Layout is ``22*6`` joint rot6d, root position ``[3]``, then root velocity
    ``[3]``. Only the first 22 joints are used.
    """
    motion16 = np.asarray(motion16, dtype=np.float32)[:, :22]
    rot6d = motion16[:, :, 6:12].reshape(motion16.shape[0], 22 * 6)
    root_pos = motion16[:, 0, 0:3]
    root_vel = motion16[:, 0, 3:6]
    return np.concatenate([rot6d, root_pos, root_vel], axis=-1).astype(np.float32)


def feat138_to_joints(feat138: np.ndarray, smpl_model, device) -> np.ndarray:
    """Convert raw CUSTOM138 ``[T,138]`` to world joints ``[T,22,3]`` in meters."""
    from common.datautil import split_motion
    T = feat138.shape[0]
    rot6d = torch.from_numpy(feat138[:, :132]).unsqueeze(0).to(device)  # (1,T,132)
    root_pos = torch.from_numpy(feat138[:, 132:135]).unsqueeze(0).to(device)  # (1,T,3)
    joints = split_motion(root_pos, rot6d, smpl_model, 22)  # (1,T,22,>=3)
    return joints[0, :, :, :3].cpu().numpy()  # (T,22,3)


def build_batch_from_semantic_event(
    name: str,
    verb: str,
    seg: list,
    caption: str,
    motion_root: str,
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
    boundary_frames: int = 196,
    target_pre_frames: int = 20,
    target_post_frames: int = 20,
    max_motion_length: int = 196,
) -> dict:
    """Build one normalized source-text batch from a semantic event.

    Args:
        name: Motion stem resolved below ``motion_root``.
        verb: Routing verb stored in the batch and key.
        seg: Two frame indices passed to the boundary extraction helper.
        caption: Source-text condition.
        motion_root: Directory of raw ``{name}.npy`` motion16 arrays.
        mean: CUSTOM138 mean ``[138]``.
        std: CUSTOM138 standard deviation ``[138]`` with nonzero entries.
        device: Device receiving returned tensors.
        boundary_frames: Source-boundary budget in frames.
        target_pre_frames: Requested prefix context in frames.
        target_post_frames: Requested suffix context in frames.
        max_motion_length: Maximum target length; longer targets/masks are cut.

    Returns:
        Batch with normalized float tensors ``motion[1,T,138]`` and
        ``source_motion[1,T_src,138]``, ``core_mask[1,T]``, frame lengths,
        caption, verb, and canonical event key.
    """
    from rfmotion.data.Custom138 import (
        _motion16_to_138,
        _extract_event_and_boundary_motion_from_full,
    )

    motion_path = Path(motion_root) / f"{name}.npy"
    full_motion = np.load(str(motion_path))  # (T, 52, 16)

    motion16, source16, core_mask = _extract_event_and_boundary_motion_from_full(
        full_motion,
        seg,
        align_start_enabled=False,
        boundary_frames=boundary_frames,
        target_pre_frames=target_pre_frames,
        target_post_frames=target_post_frames,
    )

    feat138 = _motion16_to_138(motion16)
    if feat138.shape[0] > max_motion_length:
        feat138 = feat138[:max_motion_length]
        core_mask = core_mask[:max_motion_length]
    feat138 = ((feat138 - mean) / std).astype(np.float32)
    length = int(feat138.shape[0])

    src138 = _motion16_to_138(source16)
    src138 = ((src138 - mean) / std).astype(np.float32)
    src_length = int(src138.shape[0])

    # Batch size is one, so target and source require no cross-sample padding.
    motion_t = torch.from_numpy(feat138).unsqueeze(0).to(device)   # (1,T,138)
    source_t = torch.from_numpy(src138).unsqueeze(0).to(device)    # (1,T_src,138)
    core_mask_t = torch.from_numpy(core_mask[:length]).unsqueeze(0).to(device)

    batch = {
        "text": [caption],
        "motion": motion_t,
        "length": [length],
        "key": [f"{verb}|{name}|{seg[0]}|{seg[1]}"],
        "source_motion": source_t,
        "length_source": [src_length],
        "core_mask": core_mask_t,
        "verb": [verb],
    }
    return batch


def run_inference_on_batch(model, batch: dict, device) -> dict:
    """Move tensor fields to ``device`` and run source-text demo inference.

    Returns:
        Generator result containing normalized ``edited_features`` and
        ``target_features`` tensors shaped ``[1,T,138]`` among its fields.
    """
    from infer_custom138_examples import generate_source_text_features_batch
    batch_gpu = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    return generate_source_text_features_batch(model, batch_gpu, stage="demo")


def main():
    """Load assets once and render every fixed semantic merged-event example."""
    from infer_custom138_examples import add_config_arguments

    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dir", default=(
        "experiments/rfmotion_seperate/debug--custom138_text_stage1_retrain_semantic_2gpu"
    ))
    parser.add_argument("--checkpoint", default=(
        "experiments/rfmotion_seperate/debug--custom138_text_stage1_retrain_semantic_2gpu"
        "/checkpoints/epoch=289.ckpt"
    ))
    parser.add_argument("--motion-root", default=(
        str(DATASETS_ROOT / "HumanML3D" / "single_motionnew")
    ))
    add_config_arguments(parser, snapshot_pattern="config_*.yaml")
    parser.add_argument("--mean", default="datasets/custom138/Mean.npy")
    parser.add_argument("--std", default="datasets/custom138/Std.npy")
    parser.add_argument("--output-dir", default="vis_merged_events_output")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[vis] device={device}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mean = np.load(args.mean)  # (138,)
    std = np.load(args.std)    # (138,)
    std = np.where(std < 1e-8, 1.0, std)

    print("[vis] loading model + dataset (for model params only)...")
    model, cfg, datamodule = load_model_and_dataset(
        args.exp_dir, args.checkpoint, device, args.config, args.config_assets)

    print("[vis] loading SMPL...")
    smpl_model = load_smpl(cfg)

    from common.datautil import animation_multi

    for ev in TARGET_EVENTS:
        name = ev["name"]
        verb = ev["verb"]
        seg = ev["seg"]
        caption = ev["caption"]
        members = ev["members"]
        safe_verb = "+".join(members)

        print(f"\n[vis] {name} | {safe_verb} | seg={seg}")
        print(f"  caption: {caption}")

        # ── 1. Build batch from semantic event spec ───────────────────────────
        try:
            batch = build_batch_from_semantic_event(
                name=name, verb=verb, seg=seg, caption=caption,
                motion_root=args.motion_root, mean=mean, std=std, device=device,
            )
        except Exception as e:
            print(f"  [error] batch construction failed: {e}")
            import traceback; traceback.print_exc()
            continue

        clip_T = batch["length"][0]
        src_T = batch["length_source"][0]
        print(f"  target_T={clip_T} frames ({clip_T/args.fps:.1f}s), source_T={src_T}")

        # ── 2. Run inference ──────────────────────────────────────────────────
        try:
            result = run_inference_on_batch(model, batch, device)
        except Exception as e:
            print(f"  [error] inference failed: {e}")
            import traceback; traceback.print_exc()
            continue

        gen_feat138_norm = result["edited_features"][0, :clip_T].cpu().numpy()
        gt_feat138_norm  = result["target_features"][0, :clip_T].cpu().numpy()

        gen_feat138 = gen_feat138_norm * std + mean
        gt_feat138  = gt_feat138_norm  * std + mean

        # ── 3. Convert to joints ─────────────────────────────────────────────
        gt_joints  = feat138_to_joints(gt_feat138,  smpl_model, device)
        gen_joints = feat138_to_joints(gen_feat138, smpl_model, device)

        # ── 4. Render side-by-side ───────────────────────────────────────────
        mp4_path = out_dir / f"{name}_{safe_verb}.mp4"
        title = f"GT vs Sep_sem  |  {name} {safe_verb}\n{caption[:90]}"
        try:
            animation_multi(
                [gt_joints, gen_joints],
                str(mp4_path),
                title=title,
                fps=args.fps,
            )
            print(f"  [ok] saved: {mp4_path}")
        except Exception as e:
            print(f"  [error] render failed: {e}")
            import traceback; traceback.print_exc()

    print(f"\n[vis] done. outputs in {out_dir.resolve()}")


if __name__ == "__main__":
    main()
