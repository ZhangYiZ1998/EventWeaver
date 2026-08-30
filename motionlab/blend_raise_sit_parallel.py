#!/usr/bin/env python3
"""Blend stored sit/raise winners and evaluate the result as an EXP3 pair.

No diffusion model is run. The saved sit rotroot135 is the 48-frame locomotion
base and retains spine, lower-body, root, and unclaimed channels. The saved raise
clip overwrites both hand rot6d channel groups for its first 30 frames; later base
frames remain unchanged. This reuses EXP3's part-ownership copier on denormalized
135D rotroot data, so it does not rerun the normal CUSTOM138 root predictor after
blending.

Inputs:
    ``04_sit_down_BEST.npz`` and ``02_raise_rhand_BEST.npz``, the event experiment
    config for SMPL FK, and the action/part judge assets.

Outputs:
    ``sit_raise_parallel.npz`` containing float32 ``rotroot135[T,135]``, FK
    ``joints[T,22,3]``, and scalar string ids ``lower_id``/``upper_id``; a 30-FPS
    MP4; and ``sit_raise_parallel_eval.json`` with lower/upper metadata plus the
    standard EXP3 segment/intersection/A/P evaluation record.

Example:
    python blend_raise_sit_parallel.py
"""
from __future__ import annotations

import json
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
from infer_custom138_freetext_chain import _blend_parallel_features

from gen_custom_single_event_demo import OUT_DIR, FPS, EB_EXP_DIR

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

LOWER_ID, LOWER_VERB, LOWER_TEXT = "04_sit_down", "sit", "A person sits down."
UPPER_ID, UPPER_VERB, UPPER_TEXT = "02_raise_rhand", "raise", "A person raises their right hand."

PAIR_ID = "sit_raise_parallel"


def rotroot135_to_fk_joints(rr135: np.ndarray, smpl_model: SMPLJoint) -> np.ndarray:
    """Convert denormalized rotroot135 into float32 SMPL joints ``[T,22,3]``.

    Args:
        rr135: Array ``[T,135]`` with rot6d in ``0:132`` and root XYZ in
            ``132:135``.
        smpl_model: SMPL joint model used for forward kinematics.

    Returns:
        World-space joints shaped ``[T,22,3]``. Local FK positions are made
        root-relative before adding the saved root trajectory.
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
    p = argparse.ArgumentParser(description='Blend a raise clip onto a sit clip and render the parallel preview.')
    p.add_argument("--experiment-dir", default=str(EB_EXP_DIR),
                   help="Experiment directory searched for a config snapshot.")
    add_config_arguments(p)
    return p.parse_args()


def main() -> None:
    """Blend the stored winners, render FK joints, and run the EXP3 evaluator."""
    args = parse_args()
    import os
    os.chdir(DATASETS_ROOT)  # Judge initialization resolves assets relative to cwd.

    device = torch.device(DEVICE)

    lower_rr135 = np.load(str(OUT_DIR / f"{LOWER_ID}_BEST.npz"))["rotroot135"]
    upper_rr135 = np.load(str(OUT_DIR / f"{UPPER_ID}_BEST.npz"))["rotroot135"]
    print(f"[blend] lower(sit)={lower_rr135.shape}  upper(raise)={upper_rr135.shape}")

    lower_feat = torch.from_numpy(lower_rr135).float()
    upper_feat = torch.from_numpy(upper_rr135).float()

    blended = _blend_parallel_features([
        ({"active_parts": ["lower", "root"]}, lower_feat),
        ({"active_parts": ["lhand", "rhand"]}, upper_feat),
    ])
    blended_np = blended.numpy().astype(np.float32)
    print(f"[blend] blended shape={blended_np.shape}")

    # Reconstruct full joints for the saved preview.
    cfg = resolve_runtime_config(args.experiment_dir, args.config, args.config_assets)
    smpl_model = SMPLJoint(str(resolve_smpl_model_path(cfg)), ext="npz")
    joints = rotroot135_to_fk_joints(blended_np, smpl_model)

    out_npz = OUT_DIR / f"{PAIR_ID}.npz"
    np.savez(str(out_npz), rotroot135=blended_np, joints=joints,
              lower_id=LOWER_ID, upper_id=UPPER_ID)
    out_mp4 = OUT_DIR / f"{PAIR_ID}.mp4"
    animation_multi([joints], str(out_mp4),
                     title=f"[PARALLEL] sit(lower) + raise-rhand(upper)", fps=FPS)
    print(f"[blend] -> {out_npz}")
    print(f"[blend] -> {out_mp4}")

    # Apply the standard EXP3 segment/intersection evaluation.
    from newproj.trainfile.infer.judge_guidance_loader import _load_judge_for_guidance
    from newproj.trainfile.tools.build_judge_user_study_blockBC_candidate_scores import _refresh_judge_head_masks
    from newproj.trainfile.tools.eval_parallel_core import eval_pair_on_generated, rotroot135_to_motion12

    JUDGE_CFG = DATASETS_ROOT / "configs/dis.yaml"
    JUDGE_CKPT = DATASETS_ROOT / "checkpoints/actdis/stage2_joint/stage2_consolidated.ckpt"
    print("[blend] loading judge...")
    judge = _load_judge_for_guidance(device=device, judge_cfg_path=str(JUDGE_CFG), judge_ckpt_path=str(JUDGE_CKPT))
    _refresh_judge_head_masks(judge)

    pair = {
        "lower": {"act": LOWER_VERB},
        "upper": {"act": UPPER_VERB, "local_text": UPPER_TEXT},
    }
    motion12 = rotroot135_to_motion12(blended_np)
    result = eval_pair_on_generated(judge, pair, motion12, device)
    print("[blend] eval result:")
    print(json.dumps(result, indent=2, ensure_ascii=False))

    result_path = OUT_DIR / f"{PAIR_ID}_eval.json"
    result_path.write_text(json.dumps({
        "lower": {"id": LOWER_ID, "verb": LOWER_VERB, "text": LOWER_TEXT},
        "upper": {"id": UPPER_ID, "verb": UPPER_VERB, "text": UPPER_TEXT},
        "eval": result,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[blend] -> {result_path}")


if __name__ == "__main__":
    main()
