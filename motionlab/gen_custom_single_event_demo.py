#!/usr/bin/env python3
"""Generate, rank, and render four fixed single-event examples.

The epoch-194 event baseline generates 20 seeded candidates for each fixed
prompt/duration. Every candidate receives an action-judge A score; the right-hand
raise example additionally receives the ``single_hand_loose_mean`` part-match
score for ``rhand``. Selection maximizes ``(PM, A)`` for that example and A alone
for the others.

Inputs:
    The event-baseline config/checkpoint, CUSTOM138 normalization statistics,
    SMPL/root-predictor assets, judge assets, and the fixed ``INSTANCES`` table.

Outputs:
    Each instance directory receives ``run_XX.npz`` files containing float32
    ``rotroot135[T,135]`` and FK ``joints[T,22,3]``, plus scalar ``seed`` and
    ``run_id``. ``<id>_BEST.npz`` and ``<id>_BEST.mp4`` hold the selected sample;
    ``report.json`` records prompts, frame counts, candidate scores, and winners.

Example:
    python gen_custom_single_event_demo.py

Determinism: candidate generation is stochastic, but each candidate's seed is fixed by
construction from its instance and run indices rather than exposed as --seed, and the winning
seed is stored alongside the result so the selection can be reproduced exactly.
"""
from __future__ import annotations

import json
import random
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

from omegaconf import OmegaConf
from rfmotion.data.get_data import get_datasets
from rfmotion.models.get_model import get_model
from models.smpl_joint import SMPLJoint
from common.datautil import animation_multi

from infer_custom138_examples import (
    add_config_arguments,
    resolve_runtime_config,
    ROOT_PREDICTOR_V1_CFG, ROOT_PREDICTOR_V3_CKPT,
    ROOT_PREDICTOR_HUMAN3D_MEAN, ROOT_PREDICTOR_HUMAN3D_STD,
    _load_checkpoint_into_model, generate_text_features_batch,
    load_root_predictor_v3, reconstruct_root_predictor_trajectory_joints,
    resolve_smpl_model_path, smooth_temporal_features,
)
from export_custom138_testset_eval_npz import _feats_to_rotroot135

# Four fixed examples use tuple layout ``(id, verb, text, duration_seconds)``.
FPS = 30
INSTANCES = [
    ("01_walk_forward", "walk",  "A person walks forward.",          1.2),
    ("02_raise_rhand",  "raise", "A person raises their right hand.", 1.0),
    ("03_turn_left",    "turn",  "A person turns left.",             1.6),
    ("04_sit_down",     "sit",   "A person sits down.",              1.6),
]
N_CANDIDATES = 20
PM_TARGET_PART6 = {"02_raise_rhand": "rhand"}  # Only the raise example has a PM target.

# -- Model and output paths -----------------------------------------------------
EB_EXP_DIR = MOTIONLAB_ROOT / "experiments/rfmotion_seperate/custom138_text_baseline_2gpu"
EB_CKPT = EB_EXP_DIR / "checkpoints/event_epoch=194.ckpt"

OUT_DIR = EB_EXP_DIR / "custom_single_event_demo"

JUDGE_CFG = DATASETS_ROOT / "configs/dis.yaml"
JUDGE_CKPT = DATASETS_ROOT / "checkpoints/actdis/stage2_joint/stage2_consolidated.ckpt"

SMOOTH_WINDOW = 9
SMOOTH_PASSES = 1
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ─────────────────────────────────────────────────────────────────────────────
# Judge helpers are lazy because their imports initialize dataset-side code.
# ─────────────────────────────────────────────────────────────────────────────
_judge_loaded = False
_load_judge_fn = None
_refresh_masks_fn = None
_score_event_fn = None
_judge_part6_fn = None
_part6_checks_fn = None
_rr135_to_m12_fn = None


def _ensure_judge_helpers():
    """Load and memoize action/part judge helpers on first use."""
    global _judge_loaded, _load_judge_fn, _refresh_masks_fn
    global _score_event_fn, _judge_part6_fn, _part6_checks_fn, _rr135_to_m12_fn
    if _judge_loaded:
        return
    from newproj.trainfile.infer.judge_guidance_loader import _load_judge_for_guidance
    from newproj.trainfile.tools.build_judge_user_study_blockBC_candidate_scores import (
        _refresh_judge_head_masks, _score_event, _judge_part6_result,
        _part6_checks, _rotroot135_to_motion12,
    )
    _load_judge_fn = _load_judge_for_guidance
    _refresh_masks_fn = _refresh_judge_head_masks
    _score_event_fn = _score_event
    _judge_part6_fn = _judge_part6_result
    _part6_checks_fn = _part6_checks
    _rr135_to_m12_fn = _rotroot135_to_motion12
    _judge_loaded = True


# ─────────────────────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────────────────────
def load_motion_model(exp_dir: Path, ckpt: Path, device: torch.device,
                      config=None, config_assets=None):
    """Load the pure-generation event baseline and CUSTOM138 statistics.

    Args:
        exp_dir: Experiment directory containing ``config_*_train.yaml``.
        ckpt: Lightning checkpoint to load.
        device: Torch device for the model and statistics.
        config: Explicit config yaml; wins over the snapshot search and accepts a
            raw experiment yaml from ``motionlab/configs/``.
        config_assets: ``assets.yaml`` used when ``config`` is a raw yaml.

    Returns:
        Tuple ``(model, mean, std, cfg)`` with an evaluation-mode model and
        float32 ``mean``/``std`` tensors shaped ``[138]`` on ``device``.
    """
    cfg = resolve_runtime_config(exp_dir, config, config_assets)
    cfg.DATASET.CUSTOM138.USE_BOUNDARY_CONDITION = False
    dm = get_datasets(cfg)[0]
    model = get_model(cfg, dm)
    _load_checkpoint_into_model(model, ckpt)
    model = model.to(device).eval()
    mean = dm.mean.to(device=device, dtype=torch.float32)
    std = dm.std.to(device=device, dtype=torch.float32)
    return model, mean, std, cfg


def _batch(text: str, length: int, nfeats: int, device: torch.device, key: str = "x"):
    return {
        "text": [text],
        "motion": torch.zeros(1, length, nfeats, device=device),
        "length": [length],
        "key": [key],
    }


def generate_single_event(
    model, mean, std, smpl_model, root_predictor,
    text: str, num_frames: int, device: torch.device, key: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate one text-conditioned event and reconstruct its full-body joints.

    Args:
        model: Event-baseline generator on ``device``.
        mean: Float32 CUSTOM138 mean shaped ``[138]`` on ``device``.
        std: Float32 CUSTOM138 standard deviation shaped ``[138]`` on ``device``.
        smpl_model: SMPL joint model for forward kinematics.
        root_predictor: Root predictor v3 supplying the output trajectory.
        text: Local event prompt.
        num_frames: Requested length in frames at the script's 30 FPS protocol.
        device: Torch inference device.
        key: Sample identifier passed through the generation batch.

    Returns:
        Tuple ``(rotroot135, joints_xyz)`` as float32 arrays shaped ``[T,135]``
        and ``[T,22,3]``. Rotroot135 stores 22-joint rot6d then root XYZ. Joints
        are the SMPL FK output translated by the predicted root trajectory.

    Notes:
        The judge-oriented ``motion135_to_motion16`` adapter does not reconstruct
        non-root XYZ and therefore must not be substituted for the FK output.
    """
    nfeats = int(mean.shape[0])
    with torch.no_grad():
        res = generate_text_features_batch(model, _batch(text, num_frames, nfeats, device, key), stage="demo")
    feat = res["inpaint_features"][0, :num_frames].to(device=device, dtype=torch.float32)
    feat_s, _ = smooth_temporal_features(feat, SMOOTH_WINDOW, SMOOTH_PASSES)
    joints, root_traj, _ = reconstruct_root_predictor_trajectory_joints(feat_s, mean, std, smpl_model, root_predictor)
    rr135 = _feats_to_rotroot135(feat_s, mean, std, root_traj)
    joints_np = joints.detach().cpu().numpy().astype(np.float32)
    return rr135, joints_np


def score_candidate(judge, verb: str, rotroot135: np.ndarray, device: torch.device,
                     pm_target_part6: str | None) -> dict:
    """Score one generated event with the action judge and optional part match.

    Args:
        judge: Loaded action/part judge.
        verb: Action label scored over the full clip.
        rotroot135: Float-compatible ``[T,135]`` rot6d-plus-root array.
        device: Device used for judge inference.
        pm_target_part6: Optional six-part target such as ``"rhand"``.

    Returns:
        Dictionary containing action probability ``A`` and frame count ``T``.
        When a target is provided it also contains binary ``PM``, the fixed
        ``PM_rule``, per-part mean probabilities, and ``J=A*PM``.
    """
    _ensure_judge_helpers()
    motion12 = _rr135_to_m12_fn(rotroot135)
    scores = _score_event_fn(judge, verb, motion12, device=device)
    rec = {"A": float(scores["topk_010_prob"]), "T": int(scores["T"])}
    if pm_target_part6:
        body = _judge_part6_fn(judge, verb, motion12, device=device)
        checks = _part6_checks_fn({"part6": pm_target_part6}, body)
        pm = int(bool(checks.get("part6_match_by_mean")))
        rec["PM"] = pm
        rec["PM_rule"] = "single_hand_loose_mean"
        rec["part6_mean_prob"] = body["part6_mean_prob"]
        rec["J"] = rec["A"] * pm
    return rec


def parse_args() -> argparse.Namespace:
    """Parse the generator paths, defaulting to the previous constants.

    ``EB_EXP_DIR``/``EB_CKPT`` used to be read directly; the experiment directory is
    a symlink into a private workspace and does not resolve in a clone.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser(
        description="Generate the four fixed single-event demo clips.")
    p.add_argument("--experiment-dir", default=str(EB_EXP_DIR),
                   help="Experiment directory searched for a config snapshot.")
    add_config_arguments(p)
    p.add_argument("--checkpoint", default=str(EB_CKPT), help="Event baseline checkpoint.")
    p.add_argument("--out-dir", default=str(OUT_DIR), help="Directory the clips are written to.")
    return p.parse_args()


def main() -> None:
    """Generate all seeded candidates, select winners, and write demo artifacts."""
    import os
    os.chdir(DATASETS_ROOT)  # Judge assets are resolved relative to ``datasets``.

    args = parse_args()
    out_dir = Path(args.out_dir)

    device = torch.device(DEVICE)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[demo] device={device}  n_candidates={N_CANDIDATES}  output → {out_dir}")

    print("[demo] loading event baseline model (epoch=194)...")
    eb_model, eb_mean, eb_std, eb_cfg = load_motion_model(
        Path(args.experiment_dir), Path(args.checkpoint), device,
        args.config, args.config_assets)
    smpl_model = SMPLJoint(str(resolve_smpl_model_path(eb_cfg)), ext="npz")
    root_predictor = load_root_predictor_v3(
        cfg_path=ROOT_PREDICTOR_V1_CFG,
        checkpoint_path=ROOT_PREDICTOR_V3_CKPT,
        human3d_mean_path=ROOT_PREDICTOR_HUMAN3D_MEAN,
        human3d_std_path=ROOT_PREDICTOR_HUMAN3D_STD,
        device=device, init_mode="source_first", preserve_source_y=True,
    )

    print("[demo] loading judge model...")
    _ensure_judge_helpers()
    judge = _load_judge_fn(device=device, judge_cfg_path=str(JUDGE_CFG), judge_ckpt_path=str(JUDGE_CKPT))
    _refresh_masks_fn(judge)

    report = {"n_candidates": N_CANDIDATES, "instances": {}}

    for inst_idx, (inst_id, verb, text, dur_sec) in enumerate(INSTANCES):
        num_frames = round(dur_sec * FPS)
        pm_target = PM_TARGET_PART6.get(inst_id)
        print(f"\n[demo] ═══ {inst_id} ═══  verb={verb}  text=\"{text}\"  "
              f"dur={dur_sec}s → {num_frames} frames  PM={'yes(' + pm_target + ')' if pm_target else 'no'}")

        inst_dir = out_dir / inst_id
        inst_dir.mkdir(parents=True, exist_ok=True)

        candidates = []
        for run_idx in range(N_CANDIDATES):
            seed = 1000 * inst_idx + run_idx
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)

            rr135, joints_np = generate_single_event(
                eb_model, eb_mean, eb_std, smpl_model, root_predictor,
                text, num_frames, device, key=f"{inst_id}_run{run_idx:02d}",
            )
            rec = score_candidate(judge, verb, rr135, device, pm_target)
            rec["run_id"] = run_idx
            rec["seed"] = seed
            candidates.append(rec)

            npz_path = inst_dir / f"run_{run_idx:02d}.npz"
            np.savez(str(npz_path), rotroot135=rr135, joints=joints_np, seed=seed, run_id=run_idx)

            extra = f"  PM={rec['PM']}" if "PM" in rec else ""
            print(f"    run{run_idx:02d} seed={seed}  A={rec['A']:.4f}{extra}")

        # Winner selection prioritizes PM before A only when PM is defined.
        if pm_target:
            # Prefer a matching target part, then break ties with action score.
            best = max(candidates, key=lambda r: (r["PM"], r["A"]))
        else:
            best = max(candidates, key=lambda r: r["A"])

        best_npz = inst_dir / f"run_{best['run_id']:02d}.npz"
        best_data = np.load(str(best_npz))
        best_rr135 = best_data["rotroot135"]
        best_joints = best_data["joints"]
        best_out_npz = out_dir / f"{inst_id}_BEST.npz"
        np.savez(str(best_out_npz), rotroot135=best_rr135, joints=best_joints, **{
            k: v for k, v in best.items() if k not in ("part6_mean_prob",)
        })

        # Render the stored FK joints; judge motion16 lacks non-root XYZ.
        out_mp4 = out_dir / f"{inst_id}_BEST.mp4"
        try:
            animation_multi([best_joints], str(out_mp4), title=f"[BEST] {inst_id} | {text}", fps=FPS)
            print(f"    → rendered {out_mp4.name}")
        except Exception as e:
            print(f"    [warn] render failed: {e}")

        pm_str = f"  PM={best['PM']}" if "PM" in best else ""
        print(f"  [BEST] run{best['run_id']:02d} seed={best['seed']}  A={best['A']:.4f}{pm_str}")

        report["instances"][inst_id] = {
            "verb": verb, "text": text, "duration_sec": dur_sec, "num_frames": num_frames,
            "pm_target_part6": pm_target,
            "candidates": candidates,
            "best": {k: v for k, v in best.items() if k not in ("part6_mean_prob",)},
            "best_part6_mean_prob": best.get("part6_mean_prob"),
        }

    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[demo] report → {report_path}")

    # Print a compact view of the same winners stored in ``report.json``.
    print(f"\n{'='*90}")
    print(f"{'instance':<20} {'verb':<8} {'frames':>7} {'best_run':>9} {'A':>8} {'PM':>5}")
    print(f"{'-'*90}")
    for inst_id, _, _, _ in INSTANCES:
        info = report["instances"][inst_id]
        b = info["best"]
        pm_disp = str(b["PM"]) if "PM" in b else "N/A"
        print(f"{inst_id:<20} {info['verb']:<8} {info['num_frames']:>7} "
              f"{b['run_id']:>9} {b['A']:>8.4f} {pm_disp:>5}")
    print(f"{'='*90}")


if __name__ == "__main__":
    main()
