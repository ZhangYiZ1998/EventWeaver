#!/usr/bin/env python3
"""Regenerate recorded winners and replace their previews with SMPL-FK renders.

The earlier preview path used ``motion135_to_motion16``, whose non-root XYZ
channels are not reconstructed. This entry reads winner seeds from the existing
``report.json``, repeats the four generations deterministically, compares the new
rotroot135 arrays with the stored ones, and renders the full SMPL FK joints. Judge
and part-match scores are not recomputed.

Inputs:
    ``custom_single_event_demo/report.json``, the epoch-194 event checkpoint and
    config, CUSTOM138/root-predictor/SMPL assets, and each existing
    ``<instance>_BEST.npz`` used for the determinism comparison.

Outputs:
    Overwrites each ``<instance>_BEST.npz`` with float32 ``rotroot135[T,135]``,
    FK ``joints[T,22,3]``, and stored winner metadata; overwrites the corresponding
    30-FPS MP4 preview. Existing judge scores remain those in ``report.json``.

Example:
    python rerender_custom_single_event_best.py
"""
from __future__ import annotations

import json
import random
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

from common.datautil import animation_multi
from infer_custom138_examples import (
    ROOT_PREDICTOR_V1_CFG, ROOT_PREDICTOR_V3_CKPT,
    ROOT_PREDICTOR_HUMAN3D_MEAN, ROOT_PREDICTOR_HUMAN3D_STD,
    load_root_predictor_v3, resolve_smpl_model_path,
)
from models.smpl_joint import SMPLJoint

from gen_custom_single_event_demo import (
    EB_EXP_DIR, EB_CKPT, OUT_DIR, FPS, INSTANCES,
    load_motion_model, generate_single_event,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main() -> None:
    """Regenerate all recorded winners and overwrite their NPZ/MP4 artifacts."""
    device = torch.device(DEVICE)
    report_path = OUT_DIR / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))

    print("[rerender] loading event baseline model (epoch=194)...")
    eb_model, eb_mean, eb_std, eb_cfg = load_motion_model(EB_EXP_DIR, EB_CKPT, device)
    smpl_model = SMPLJoint(str(resolve_smpl_model_path(eb_cfg)), ext="npz")
    root_predictor = load_root_predictor_v3(
        cfg_path=ROOT_PREDICTOR_V1_CFG,
        checkpoint_path=ROOT_PREDICTOR_V3_CKPT,
        human3d_mean_path=ROOT_PREDICTOR_HUMAN3D_MEAN,
        human3d_std_path=ROOT_PREDICTOR_HUMAN3D_STD,
        device=device, init_mode="source_first", preserve_source_y=True,
    )

    for inst_id, verb, text, dur_sec in INSTANCES:
        info = report["instances"][inst_id]
        best = info["best"]
        seed, run_id, num_frames = best["seed"], best["run_id"], info["num_frames"]

        print(f"[rerender] {inst_id}  seed={seed} run_id={run_id}  expected A={best['A']:.4f}")
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        rr135, joints_np = generate_single_event(
            eb_model, eb_mean, eb_std, smpl_model, root_predictor,
            text, num_frames, device, key=f"{inst_id}_rerender",
        )

        # The saved winner should reproduce exactly under its recorded seed.
        old_rr135 = np.load(str(OUT_DIR / f"{inst_id}_BEST.npz"))["rotroot135"]
        max_diff = float(np.abs(rr135 - old_rr135).max())
        print(f"    max|rr135_new - rr135_old| = {max_diff:.6f}  (should be near 0, confirming a deterministic reproduction)")

        out_npz = OUT_DIR / f"{inst_id}_BEST.npz"
        np.savez(str(out_npz), rotroot135=rr135, joints=joints_np, **{
            k: v for k, v in best.items() if k not in ("part6_mean_prob",)
        })

        out_mp4 = OUT_DIR / f"{inst_id}_BEST.mp4"
        animation_multi([joints_np], str(out_mp4), title=f"[BEST] {inst_id} | {text}", fps=FPS)
        print(f"    -> rendered {out_mp4} (joints shape={joints_np.shape})")

    print("[rerender] done.")


if __name__ == "__main__":
    main()
