#!/usr/bin/env python3
"""Re-render stored single-event winners through SMPL forward kinematics.

This CPU-capable entry avoids diffusion entirely. It decodes each saved
rotroot135 winner into 22 local SMPL rotations, reconstructs root-centred joints,
adds the stored root trajectory, and replaces the incomplete legacy previews that
were derived from judge-oriented motion16 XYZ channels.

Inputs:
    The event experiment config (for the SMPL asset path) and four existing
    ``<instance>_BEST.npz`` files containing ``rotroot135[T,135]``.

Outputs:
    Overwrites each input NPZ after replacing/adding float32 ``joints[T,22,3]``;
    all other NPZ fields are preserved. Also overwrites the corresponding 30-FPS
    ``<instance>_BEST.mp4``.

Example:
    python rerender_from_saved_rotroot135.py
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

from gen_custom_single_event_demo import OUT_DIR, FPS, INSTANCES, EB_EXP_DIR


def rotroot135_to_fk_joints(rr135: np.ndarray, smpl_model: SMPLJoint) -> np.ndarray:
    """Convert rotroot135 into world-space joints with SMPL FK.

    Args:
        rr135: Float-compatible array shaped ``[T,135]`` with 22 joint rot6d
            values in ``0:132`` and root XYZ in ``132:135``.
        smpl_model: SMPL joint model used by ``split_motion``.

    Returns:
        Float32 array shaped ``[T,22,3]``. FK joints are made root-relative before
        the stored root trajectory is added, avoiding double translation.
    """
    T = int(rr135.shape[0])
    rot6d = torch.from_numpy(rr135[:, :132].reshape(T, 22, 6)).float()
    root_pos = torch.from_numpy(rr135[:, 132:135]).float()

    root_zero = torch.zeros(T, 3)
    joints = split_motion(root_zero.unsqueeze(0), rot6d.unsqueeze(0), smpl_model, 22)[0, :, :, :3]
    local_joints = joints - joints[:, 0:1, :]
    full_joints = local_joints + root_pos.unsqueeze(1)
    return full_joints.numpy().astype(np.float32)


def parse_args() -> argparse.Namespace:
    """Parse the config location, defaulting to the previous constant.

    The config is only read to resolve the SMPL model path, but it used to be
    looked up inside the training experiment directory, which is a symlink into a
    private workspace and does not resolve in a clone.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser(description='Re-render MP4 previews from the stored rotroot135 winners.')
    p.add_argument("--experiment-dir", default=str(EB_EXP_DIR),
                   help="Experiment directory searched for a config snapshot.")
    add_config_arguments(p)
    return p.parse_args()


def main() -> None:
    """Load all stored winners, refresh their FK joints, and render MP4 files."""
    args = parse_args()
    cfg = resolve_runtime_config(args.experiment_dir, args.config, args.config_assets)
    smpl_model = SMPLJoint(str(resolve_smpl_model_path(cfg)), ext="npz")

    for inst_id, verb, text, dur_sec in INSTANCES:
        npz_path = OUT_DIR / f"{inst_id}_BEST.npz"
        data = dict(np.load(str(npz_path)))
        rr135 = data["rotroot135"]

        joints = rotroot135_to_fk_joints(rr135, smpl_model)
        data["joints"] = joints
        np.savez(str(npz_path), **data)

        out_mp4 = OUT_DIR / f"{inst_id}_BEST.mp4"
        animation_multi([joints], str(out_mp4), title=f"[BEST] {inst_id} | {text}", fps=FPS)
        print(f"{inst_id}: joints shape={joints.shape}  root_range=[{joints[:,0].min():.3f},{joints[:,0].max():.3f}]  -> {out_mp4}")

    print("[rerender] done.")


if __name__ == "__main__":
    main()
