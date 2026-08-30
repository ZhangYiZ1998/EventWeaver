#!/usr/bin/env python3
"""Concatenate saved raise and sit event clips without rerunning generation.

The script translates the second root trajectory to the first clip's final
position, applies a 12-frame linearly decaying rot6d boundary correction, and
concatenates every frame because the independently generated clips share no
prefix. It intentionally does not rotate the second clip's facing direction.

Inputs: Two NPZ files containing float32 ``rotroot135[T,135]`` under that key;
    columns 0:132 are 22-joint rot6d and 132:135 are root position.
Outputs: An NPZ containing ``rotroot135``, float32 ``joints[T,22,3]``, source
    IDs, and the Python-exclusive ``boundary_frame=len(first_clip)``; plus MP4.

Example:
    cd paper_code_release/motionlab
    python chain_concat_raise_sit.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

MOTIONLAB_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = MOTIONLAB_ROOT.parent
DATASETS_ROOT = WORKSPACE_ROOT / "datasets"
if str(DATASETS_ROOT) in sys.path:
    sys.path.remove(str(DATASETS_ROOT))
sys.path.insert(0, str(DATASETS_ROOT))
sys.path.insert(0, str(MOTIONLAB_ROOT))

from common.datautil import split_motion, animation_multi
from models.smpl_joint import SMPLJoint
from infer_custom138_examples import (
    add_config_arguments,
    resolve_runtime_config,
    resolve_smpl_model_path,
)

from gen_custom_single_event_demo import OUT_DIR, FPS, EB_EXP_DIR

FIRST_ID, FIRST_TEXT = "02_raise_rhand", "A person raises their right hand."
SECOND_ID, SECOND_TEXT = "04_sit_down", "A person sits down."
BOUNDARY_SMOOTH_WINDOW = 12
CHAIN_ID = "raise_then_sit_chain"

_ROT6D_END = 22 * 6  # 132
_ROOT_START, _ROOT_END = 132, 135


def concat_tail_aligned(clip_a: np.ndarray, clip_b: np.ndarray, window: int) -> np.ndarray:
    """Tail-align two independent rotroot135 clips and concatenate all frames.

    Args:
        clip_a: Float-compatible array ``[Ta,135]`` placed first.
        clip_b: Float-compatible array ``[Tb,135]`` placed second.
        window: Number of second-clip frames receiving the decaying rot6d jump
            correction. Values <=1 disable rotation smoothing.

    Returns:
        Float32 array ``[Ta+Tb,135]``. Root position is continuous at frame
        ``Ta``; no frame is removed because the inputs have no shared prefix.
    """
    Ta = clip_a.shape[0]

    root_a_end = clip_a[-1, _ROOT_START:_ROOT_END]
    root_b_start = clip_b[0, _ROOT_START:_ROOT_END]
    offset = root_a_end - root_b_start
    clip_b_shifted = clip_b.copy()
    clip_b_shifted[:, _ROOT_START:_ROOT_END] += offset

    combined = np.concatenate([clip_a, clip_b_shifted], axis=0)

    boundary = Ta
    if window > 1 and boundary < combined.shape[0]:
        delta = combined[boundary - 1, :_ROT6D_END] - combined[boundary, :_ROT6D_END]
        n = min(window, combined.shape[0] - boundary)
        weights = np.linspace(1.0, 1.0 / window, n, dtype=np.float32)
        combined[boundary: boundary + n, :_ROT6D_END] += delta[None, :] * weights[:, None]

    return combined.astype(np.float32)


def rotroot135_to_fk_joints(rr135: np.ndarray, smpl_model: SMPLJoint) -> np.ndarray:
    """Recover global joints from rot6d and explicit root translation.

    Args:
        rr135: Float-compatible array ``[T,135]`` with rot6d 0:132 and root
            position 132:135.
        smpl_model: SMPL joint forward-kinematics wrapper used on CPU tensors.

    Returns:
        Float32 global joint coordinates of shape ``[T,22,3]``.
    """
    T = int(rr135.shape[0])
    rot6d = torch.from_numpy(rr135[:, :132].reshape(T, 22, 6)).float()
    root_pos = torch.from_numpy(rr135[:, 132:135]).float()
    root_zero = torch.zeros(T, 3)
    joints = split_motion(root_zero.unsqueeze(0), rot6d.unsqueeze(0), smpl_model, 22)[0, :, :, :3]
    local_joints = joints - joints[:, 0:1, :]
    return (local_joints + root_pos.unsqueeze(1)).numpy().astype(np.float32)


def parse_args() -> argparse.Namespace:
    """Parse the config location, defaulting to the previous constant.

    The config is only read to resolve the SMPL model path, but it used to be
    looked up inside the training experiment directory, which is a symlink into a
    private workspace and does not resolve in a clone.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser(description='Concatenate the raise and sit clips into one chain and render it.')
    p.add_argument("--experiment-dir", default=str(EB_EXP_DIR),
                   help="Experiment directory searched for a config snapshot.")
    add_config_arguments(p)
    return p.parse_args()


def main() -> None:
    """Load the fixed demo clips and write the chained NPZ and MP4 artifacts."""
    args = parse_args()
    clip_a = np.load(str(OUT_DIR / f"{FIRST_ID}_BEST.npz"))["rotroot135"]
    clip_b = np.load(str(OUT_DIR / f"{SECOND_ID}_BEST.npz"))["rotroot135"]
    print(f"[chain] first(raise)={clip_a.shape}  second(sit)={clip_b.shape}")

    combined = concat_tail_aligned(clip_a, clip_b, BOUNDARY_SMOOTH_WINDOW)
    print(f"[chain] combined={combined.shape}  (= {clip_a.shape[0]} + {clip_b.shape[0]}, no frames dropped)")

    cfg = resolve_runtime_config(args.experiment_dir, args.config, args.config_assets)
    smpl_model = SMPLJoint(str(resolve_smpl_model_path(cfg)), ext="npz")
    joints = rotroot135_to_fk_joints(combined, smpl_model)

    out_npz = OUT_DIR / f"{CHAIN_ID}.npz"
    np.savez(str(out_npz), rotroot135=combined, joints=joints,
             first_id=FIRST_ID, second_id=SECOND_ID, boundary_frame=clip_a.shape[0])
    out_mp4 = OUT_DIR / f"{CHAIN_ID}.mp4"
    animation_multi([joints], str(out_mp4),
                     title=f"[CHAIN] raise-rhand -> sit-down (tail-aligned)", fps=FPS)

    print(f"[chain] -> {out_npz}")
    print(f"[chain] -> {out_mp4}")


if __name__ == "__main__":
    main()
