#!/usr/bin/env python3
"""Overlay a saved right-hand raise within a fixed window of a saved sit clip.

No diffusion model is run. At 30 FPS, the sit winner is the 48-frame base and the
raise winner replaces only its model-defined ``rhand`` rot6d channels over the
half-open interval ``[0.6,1.6)`` seconds, i.e. frames ``[18,48)``. All other
channels and the earlier base frames remain unchanged. Copy length falls back to
the minimum of window, overlay, and remaining base lengths.

Inputs:
    ``04_sit_down_BEST.npz`` and ``02_raise_rhand_BEST.npz``, the event experiment
    config for SMPL FK, and action/part judge assets.

Outputs:
    ``sit_raise_timed_rhand.npz`` with float32 ``rotroot135[T,135]``, FK
    ``joints[T,22,3]``, source ids, and effective half-open frame bounds; a 30-FPS
    MP4; and ``sit_raise_timed_rhand_eval.json``. The JSON scores sit over the full
    sequence and raise/part match only over the prescribed overlay window; unlike
    the main EXP3 evaluator, this diagnostic does not localize/intersect segments.

Example:
    python blend_raise_sit_timed.py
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
from infer_custom138_freetext_chain import _part4_channels

from gen_custom_single_event_demo import OUT_DIR, FPS, EB_EXP_DIR

BASE_ID, BASE_VERB, BASE_TEXT = "04_sit_down", "sit", "A person sits down."
OVERLAY_ID, OVERLAY_VERB, OVERLAY_TEXT = "02_raise_rhand", "raise", "A person raises their right hand."

FPS_INT = 30
WINDOW_START_SEC = 0.6
WINDOW_END_SEC = 1.6
PAIR_ID = "sit_raise_timed_rhand"


def rotroot135_to_fk_joints(rr135: np.ndarray, smpl_model: SMPLJoint) -> np.ndarray:
    """Convert denormalized rotroot135 into float32 SMPL joints ``[T,22,3]``.

    Args:
        rr135: Array ``[T,135]`` with rot6d in ``0:132`` and root XYZ in
            ``132:135``.
        smpl_model: SMPL joint model used for forward kinematics.

    Returns:
        World-space joints shaped ``[T,22,3]`` after adding the stored root
        trajectory to root-centred local FK joints.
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
    p = argparse.ArgumentParser(description='Blend a timed raise window onto a sit clip and render the preview.')
    p.add_argument("--experiment-dir", default=str(EB_EXP_DIR),
                   help="Experiment directory searched for a config snapshot.")
    add_config_arguments(p)
    return p.parse_args()


def main() -> None:
    """Apply the timed channel overlay, render it, and score the fixed windows."""
    args = parse_args()
    import os
    os.chdir(DATASETS_ROOT)

    base_rr135 = np.load(str(OUT_DIR / f"{BASE_ID}_BEST.npz"))["rotroot135"]
    overlay_rr135 = np.load(str(OUT_DIR / f"{OVERLAY_ID}_BEST.npz"))["rotroot135"]
    T_base = base_rr135.shape[0]
    T_overlay = overlay_rr135.shape[0]
    print(f"[timed-blend] base(sit)={base_rr135.shape}  overlay(raise)={overlay_rr135.shape}")

    win_start = round(WINDOW_START_SEC * FPS_INT)
    win_end = round(WINDOW_END_SEC * FPS_INT)
    n_window = win_end - win_start
    print(f"[timed-blend] window = [{WINDOW_START_SEC}s,{WINDOW_END_SEC}s) = frames[{win_start}:{win_end}) "
          f"({n_window} frames), overlay clip has {T_overlay} frames")

    rhand_channels = _part4_channels("rhand")

    blended = base_rr135.copy()
    n_copy = min(n_window, T_overlay, T_base - win_start)
    end = win_start + n_copy
    for ch in rhand_channels:
        blended[win_start:end, ch] = overlay_rr135[:n_copy, ch]
    print(f"[timed-blend] replaced rhand channels {rhand_channels} for frames [{win_start}:{end})")

    cfg = resolve_runtime_config(args.experiment_dir, args.config, args.config_assets)
    smpl_model = SMPLJoint(str(resolve_smpl_model_path(cfg)), ext="npz")
    joints = rotroot135_to_fk_joints(blended, smpl_model)

    out_npz = OUT_DIR / f"{PAIR_ID}.npz"
    np.savez(str(out_npz), rotroot135=blended, joints=joints,
              base_id=BASE_ID, overlay_id=OVERLAY_ID,
              window_start_frame=win_start, window_end_frame=end)
    out_mp4 = OUT_DIR / f"{PAIR_ID}.mp4"
    animation_multi([joints], str(out_mp4),
                     title=f"[TIMED] sit + raise-rhand@[{WINDOW_START_SEC}-{WINDOW_END_SEC}s]", fps=FPS)
    print(f"[timed-blend] -> {out_npz}")
    print(f"[timed-blend] -> {out_mp4}")

    # This windowed diagnostic scores upper only in the replacement interval.
    from newproj.trainfile.infer.judge_guidance_loader import _load_judge_for_guidance
    from newproj.trainfile.tools.build_judge_user_study_blockBC_candidate_scores import (
        _refresh_judge_head_masks, _score_event, _judge_part6_result, _part6_checks,
    )
    from newproj.trainfile.tools.eval_parallel_core import rotroot135_to_motion12

    JUDGE_CFG = DATASETS_ROOT / "configs/dis.yaml"
    JUDGE_CKPT = DATASETS_ROOT / "checkpoints/actdis/stage2_joint/stage2_consolidated.ckpt"
    print("[timed-blend] loading judge...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    judge = _load_judge_for_guidance(device=device, judge_cfg_path=str(JUDGE_CFG), judge_ckpt_path=str(JUDGE_CKPT))
    _refresh_judge_head_masks(judge)

    motion12_full = rotroot135_to_motion12(blended)
    motion12_window = motion12_full[win_start:end]

    A_lower_full = _score_event(judge, BASE_VERB, motion12_full, device=device)["topk_010_prob"]
    A_upper_window = _score_event(judge, OVERLAY_VERB, motion12_window, device=device)["topk_010_prob"]
    body_window = _judge_part6_result(judge, OVERLAY_VERB, motion12_window, device=device)
    checks = _part6_checks({"part6": "rhand"}, body_window)
    P_upper = int(bool(checks.get("part6_match_by_mean")))

    result = {
        "base": {"id": BASE_ID, "verb": BASE_VERB, "text": BASE_TEXT},
        "overlay": {"id": OVERLAY_ID, "verb": OVERLAY_VERB, "text": OVERLAY_TEXT},
        "window": {"start_sec": WINDOW_START_SEC, "end_sec": WINDOW_END_SEC,
                   "start_frame": win_start, "end_frame": end},
        "A_lower_full_sequence": A_lower_full,
        "A_upper_in_window": A_upper_window,
        "P_upper_in_window": P_upper,
        "part6_mean_prob_in_window": body_window["part6_mean_prob"],
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    result_path = OUT_DIR / f"{PAIR_ID}_eval.json"
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[timed-blend] -> {result_path}")


if __name__ == "__main__":
    main()
