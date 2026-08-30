#!/usr/bin/env python3
"""Generate and evaluate the custom demo20 parallel-event benchmark.

This EXP3 entry compares the event baseline (epoch 194) with the FullSeq
baseline (epoch 844). The event route generates lower- and upper-body prompts
independently in normalized CUSTOM138 space, blends owned rot6d channels, and
reconstructs root motion. The FullSeq route generates one compound ``while``
prompt. Both are exported as rotroot135 and scored with the frozen EXP3 judge.

Inputs:
    The two experiment configs/checkpoints, CUSTOM138 statistics, root-predictor
    and SMPL assets, judge assets, and the fixed ``CUSTOM_PAIRS`` prompt table.
    Existing per-pair NPZ files may be reused when their stored ``merged_text``
    still matches the current FullSeq prompt.

Outputs:
    Per-pair/run NPZ files with ``eb`` and ``fs`` float arrays shaped ``[T,135]``
    (22-joint rot6d in ``0:132`` and root XYZ in ``132:135``), plus UTF-8 prompt
    bytes in ``merged_text``. Run 0 also attempts MP4 previews. The aggregate
    ``results_multirun.json`` records run ids and per-pair EB/FS judge summaries.

Example:
    python gen_custom_parallel_demo.py --start-run 0 --n-runs 10

Notes:
    Generation is stochastic; by default no RNG seed is assigned, which is how the
    reported numbers were produced (averaged over runs). Pass ``--seed`` to make a
    single invocation reproducible instead. The
    legacy run-0 preview adapter only copies XYZ channels from the judge motion16
    representation; non-root joint XYZ are not reconstructed by SMPL FK there.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

MOTIONLAB_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = MOTIONLAB_ROOT.parent
DATASETS_ROOT  = WORKSPACE_ROOT / "datasets"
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
from infer_custom138_freetext_chain import _blend_parallel_features
from export_custom138_testset_eval_npz import _feats_to_rotroot135
from evalutil.event_embedding_dataset import motion135_to_motion16

# -- Custom parallel-event pairs -----------------------------------------------
# Tuple layout: (id, lower_verb, lower_text, upper_verb, upper_text,
#                fullseq_text, num_frames).
# ``while`` wording is required to express concurrency rather than sequencing.
CUSTOM_PAIRS = [
    ("01_walk_wave",
     "walk",  "a person walks forward",
     "wave",  "a person waves their right hand",
     "a person walks forward while waving their right hand",          150),
    ("02_run_raise",
     "run",   "a person runs forward",
     "raise", "a person raises both arms",
     "a person runs forward while raising both arms",                 150),
    ("03_jog_swing",
     "jog",   "a person jogs",
     "swing", "a person swings their arms",
     "a person jogs while swinging their arms",                      150),
    ("04_walk_throw",
     "walk",  "a person walks forward",
     "throw", "a person throws something with their right hand",
     "a person walks forward while throwing something with their right hand", 150),
    ("05_squat_raise",
     "squat", "a person squats down",
     "raise", "a person raises both hands above their head",
     "a person squats down while raising both hands above their head", 150),
    ("06_kick_raise",
     "kick",  "a person kicks with their right leg",
     "raise", "a person raises their left arm",
     "a person kicks with their right leg while raising their left arm", 150),
    ("07_walk_clap",
     "walk",  "a person walks forward",
     "clap",  "a person claps their hands",
     "a person walks forward while clapping their hands",             150),
    ("08_walk_punch",
     "walk",  "a person walks forward",
     "punch", "a person punches with their right hand",
     "a person walks forward while punching with their right hand",   150),
    ("09_stand_wave",
     "stand", "a person stands",
     "wave",  "a person waves their right arm",
     "a person stands while waving their right arm",                  150),
    ("10_walk_lift",
     "walk",  "a person walks forward",
     "lift",  "a person lifts their right arm",
     "a person walks forward while lifting their right arm",          150),
    # Additional ten pairs retained by the frozen demo20 protocol.
    ("11_hop_wave",
     "hop",   "a person hops",
     "wave",  "a person waves their right hand",
     "a person hops while waving their right hand",                   150),
    ("12_walk_reach",
     "walk",  "a person walks forward",
     "reach", "a person reaches forward with their right hand",
     "a person walks forward while reaching forward with their right hand", 150),
    ("13_stand_point",
     "stand", "a person stands still",
     "point", "a person points with their right hand",
     "a person stands still while pointing with their right hand",    150),
    ("14_shuffle_raise",
     "shuffle", "a person shuffles forward",
     "raise",   "a person raises their right arm",
     "a person shuffles forward while raising their right arm",       150),
    ("15_squat_reach",
     "squat", "a person squats down",
     "reach", "a person reaches out with both hands",
     "a person squats down while reaching out with both hands",       150),
    ("16_walk_stretch",
     "walk",    "a person walks forward",
     "stretch", "a person stretches their left arm",
     "a person walks forward while stretching their left arm",        150),
    ("17_step_wave",
     "step", "a person steps forward",
     "wave", "a person waves their left hand",
     "a person steps forward while waving their left hand",           150),
    ("18_crouch_reach",
     "crouch", "a person crouches down",
     "reach",  "a person reaches out with their right hand",
     "a person crouches down while reaching out with their right hand", 150),
    ("19_run_wave",
     "run",  "a person runs forward",
     "wave", "a person waves their right arm",
     "a person runs forward while waving their right arm",            150),
    ("20_stand_grab",
     "stand", "a person stands",
     "grab",  "a person grabs something with their right hand",
     "a person stands while grabbing something with their right hand", 150),
]

# -- Model and output paths -----------------------------------------------------
EB_EXP_DIR   = MOTIONLAB_ROOT / "experiments/rfmotion_seperate/custom138_text_baseline_2gpu"
EB_CKPT      = EB_EXP_DIR / "checkpoints/event_epoch=194.ckpt"

FS_EXP_DIR   = MOTIONLAB_ROOT / "experiments/rfmotion_seperate/debug--custom138_text_fullseq_randsample_2gpu"
FS_CKPT      = FS_EXP_DIR / "checkpoints/fullseq_epoch=844.ckpt"

OUT_DIR      = MOTIONLAB_ROOT / "experiments/rfmotion_seperate/custom_parallel_demo"

JUDGE_CFG  = DATASETS_ROOT / "configs/dis.yaml"
JUDGE_CKPT = DATASETS_ROOT / "checkpoints/actdis/stage2_joint/stage2_consolidated.ckpt"

SMOOTH_WINDOW = 9
SMOOTH_PASSES = 1
FPS = 30
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ─────────────────────────────────────────────────────────────────────────────
# Judge helpers are loaded lazily because their imports initialize dataset code.
# ─────────────────────────────────────────────────────────────────────────────
_judge_loaded     = False
_load_judge_fn    = None
_refresh_masks_fn = None
_eval_pair_fn     = None
_rr135_to_m12_fn  = None


def _ensure_judge_helpers():
    """Load and memoize the dataset-side EXP3 judge helpers on first use."""
    global _judge_loaded, _load_judge_fn, _refresh_masks_fn, _eval_pair_fn, _rr135_to_m12_fn
    if _judge_loaded:
        return
    from newproj.trainfile.infer.judge_guidance_loader import _load_judge_for_guidance
    from newproj.trainfile.tools.build_judge_user_study_blockBC_candidate_scores import (
        _refresh_judge_head_masks,
    )
    from newproj.trainfile.tools.eval_parallel_core import (
        eval_pair_on_generated,
        rotroot135_to_motion12,
    )
    _load_judge_fn    = _load_judge_for_guidance
    _refresh_masks_fn = _refresh_judge_head_masks
    _eval_pair_fn     = eval_pair_on_generated
    _rr135_to_m12_fn  = rotroot135_to_motion12
    _judge_loaded = True


# ─────────────────────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────────────────────

def load_motion_model(exp_dir: Path, ckpt: Path, device: torch.device,
                      config=None, config_assets=None):
    """Load a MotionLab checkpoint and its CUSTOM138 normalization contract.

    Boundary conditioning is disabled so both compared routes perform pure
    generation, matching the isolated/starting-block EXP3 protocol.

    Args:
        exp_dir: Experiment directory containing at least one
            ``config_*_train.yaml`` file.
        ckpt: Lightning checkpoint loaded into the constructed model.
        device: Torch device for the model and normalization tensors.

    Returns:
        Tuple ``(model, mean, std, cfg)``. ``model`` is in evaluation mode;
        ``mean`` and ``std`` are float32 tensors shaped ``[138]`` on ``device``;
        and ``cfg`` is the effective OmegaConf configuration.
    """
    cfg = resolve_runtime_config(exp_dir, config, config_assets)
    cfg.DATASET.CUSTOM138.USE_BOUNDARY_CONDITION = False
    dm = get_datasets(cfg)[0]
    model = get_model(cfg, dm)
    _load_checkpoint_into_model(model, ckpt)
    model = model.to(device).eval()
    mean = dm.mean.to(device=device, dtype=torch.float32)
    std  = dm.std.to(device=device,  dtype=torch.float32)
    return model, mean, std, cfg


# ─────────────────────────────────────────────────────────────────────────────
# Generation
# ─────────────────────────────────────────────────────────────────────────────

def _batch(text: str, length: int, nfeats: int, device: torch.device, key: str = "x"):
    return {
        "text":   [text],
        "motion": torch.zeros(1, length, nfeats, device=device),
        "length": [length],
        "key":    [key],
    }


def generate_event_baseline(
    model, mean, std, smpl_model, root_predictor,
    lower_text: str, upper_text: str, num_frames: int,
    device: torch.device, pair_id: str,
) -> np.ndarray:
    """Generate independent event motions and blend them by part ownership.

    The lower prompt supplies lower-body, spine, and root channels; the upper
    prompt supplies both hand channels. Both outputs remain normalized CUSTOM138
    while smoothing/blending. Root predictor v3 then supplies the trajectory and
    the result is denormalized into rotroot135.

    Args:
        model: Text-conditioned event-baseline model on ``device``.
        mean: Float32 CUSTOM138 mean tensor shaped ``[138]`` on ``device``.
        std: Float32 CUSTOM138 standard deviation shaped ``[138]`` on ``device``.
        smpl_model: SMPL joint model used by root-trajectory reconstruction.
        root_predictor: Loaded root predictor v3 runtime.
        lower_text: Prompt for the lower-body event.
        upper_text: Prompt for the upper-body event.
        num_frames: Requested event length in frames; demo20 fixes this to 150.
        device: Torch inference device.
        pair_id: Sample key placed in both generation batches.

    Returns:
        Float32 array shaped ``[num_frames,135]`` with rot6d in ``0:132`` and
        first-frame-relative root XYZ in ``132:135``.
    """
    nfeats = int(mean.shape[0])
    with torch.no_grad():
        lr = generate_text_features_batch(model, _batch(lower_text, num_frames, nfeats, device, pair_id), stage="demo")
        ur = generate_text_features_batch(model, _batch(upper_text, num_frames, nfeats, device, pair_id), stage="demo")
    lower_feat = lr["inpaint_features"][0, :num_frames].to(device=device, dtype=torch.float32)
    upper_feat = ur["inpaint_features"][0, :num_frames].to(device=device, dtype=torch.float32)
    lower_s, _ = smooth_temporal_features(lower_feat, SMOOTH_WINDOW, SMOOTH_PASSES)
    upper_s, _ = smooth_temporal_features(upper_feat, SMOOTH_WINDOW, SMOOTH_PASSES)
    blended = _blend_parallel_features([
        ({"active_parts": ["lower", "root"]}, lower_s),
        ({"active_parts": ["lhand", "rhand"]}, upper_s),
    ])
    _, root_traj, _ = reconstruct_root_predictor_trajectory_joints(blended, mean, std, smpl_model, root_predictor)
    return _feats_to_rotroot135(blended, mean, std, root_traj)


def generate_fullseq(
    model, mean, std, smpl_model, root_predictor,
    fullseq_text: str, num_frames: int,
    device: torch.device, pair_id: str,
) -> np.ndarray:
    """Generate one FullSeq motion from a compound concurrent-event prompt.

    Args:
        model: Text-conditioned FullSeq model on ``device``.
        mean: Float32 CUSTOM138 mean tensor shaped ``[138]`` on ``device``.
        std: Float32 CUSTOM138 standard deviation shaped ``[138]`` on ``device``.
        smpl_model: SMPL joint model used by root-trajectory reconstruction.
        root_predictor: Loaded root predictor v3 runtime.
        fullseq_text: Compound prompt using ``while`` concurrency wording.
        num_frames: Requested sequence length in frames.
        device: Torch inference device.
        pair_id: Sample key placed in the generation batch.

    Returns:
        Float32 rotroot135 array shaped ``[num_frames,135]`` with 22-joint
        rot6d followed by first-frame-relative root XYZ.
    """
    nfeats = int(mean.shape[0])
    with torch.no_grad():
        res = generate_text_features_batch(model, _batch(fullseq_text, num_frames, nfeats, device, pair_id), stage="demo")
    feat = res["inpaint_features"][0, :num_frames].to(device=device, dtype=torch.float32)
    feat_s, _ = smooth_temporal_features(feat, SMOOTH_WINDOW, SMOOTH_PASSES)
    _, root_traj, _ = reconstruct_root_predictor_trajectory_joints(feat_s, mean, std, smpl_model, root_predictor)
    return _feats_to_rotroot135(feat_s, mean, std, root_traj)


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation follows the frozen EXP3 judge protocol.
# ─────────────────────────────────────────────────────────────────────────────

def eval_parallel(judge, lower_verb: str, upper_verb: str, upper_text: str,
                  rotroot135: np.ndarray, device: torch.device) -> dict:
    """Score a rotroot135 sequence with the frozen EXP3 parallel protocol.

    The judge localizes both verbs with the fixed traindis5 settings: part
    threshold 0.4, gap merge 10 frames, minimum segment 10 frames, and 20-frame
    context. A temporal intersection shorter than two frames is a failure.

    Args:
        judge: Loaded action/part judge in evaluation mode.
        lower_verb: Verb localized for the lower-body event.
        upper_verb: Verb localized for the upper-body event.
        upper_text: Text used to infer the upper-event part target.
        rotroot135: Float-compatible array shaped ``[T,135]`` with rot6d then
            root XYZ.
        device: Device used for judge inference.

    Returns:
        Evaluation dictionary from ``eval_pair_on_generated``. Successful records
        include half-open segments/intersection, A scores, overlap, and optional
        P_upper fields; failures contain ``error`` and null segment fields.
    """
    _ensure_judge_helpers()
    pair = {
        "lower": {"act": lower_verb},
        "upper": {"act": upper_verb, "local_text": upper_text},
    }
    motion12 = _rr135_to_m12_fn(rotroot135)
    return _eval_pair_fn(judge, pair, motion12, device)


def rotroot135_to_joints(rotroot135: np.ndarray) -> np.ndarray:
    """Expose the judge motion16 XYZ channels used by the legacy preview path.

    Args:
        rotroot135: Float-compatible array shaped ``[T,135]``.

    Returns:
        Array shaped ``[T,22,3]``. ``motion135_to_motion16`` only guarantees the
        root joint's XYZ; this is not an SMPL FK reconstruction of non-root joints.
    """
    t = torch.from_numpy(rotroot135).float()
    m16 = motion135_to_motion16(t)
    arr = m16[:, :22, :3]
    return arr.numpy() if isinstance(arr, torch.Tensor) else np.asarray(arr)


# ─────────────────────────────────────────────────────────────────────────────
# NPZ reuse validates ``merged_text`` so changed FullSeq prompts regenerate.
# ─────────────────────────────────────────────────────────────────────────────

def _load_or_generate(
    npz_path: Path, fullseq_text: str,
    gen_eb_fn, gen_fs_fn,
) -> tuple[np.ndarray, np.ndarray]:
    """Load cached EB/FS motions or regenerate missing or stale components.

    EB is reused whenever the NPZ exists. FS is reused only when both its array
    and its stored UTF-8 ``merged_text`` exactly match ``fullseq_text``; otherwise
    only FS is regenerated. A missing file regenerates both routes.

    Args:
        npz_path: Cache path. Existing files must contain ``eb`` and may contain
            ``fs`` plus uint8 ``merged_text`` bytes.
        fullseq_text: Current prompt used to validate the FS cache.
        gen_eb_fn: Zero-argument callable returning EB rotroot135 ``[T,135]``.
        gen_fs_fn: Zero-argument callable returning FS rotroot135 ``[T,135]``.

    Returns:
        Tuple ``(eb_rotroot135, fs_rotroot135)`` of float-compatible arrays.

    Notes:
        Rewritten caches contain keys ``eb``, ``fs``, and ``merged_text``.
    """
    if npz_path.exists():
        npz = np.load(str(npz_path))
        eb_rr = npz["eb"]

        # Exact prompt matching prevents reuse of a stale FullSeq generation.
        stored_text = ""
        if "merged_text" in npz.files:
            try:
                stored_text = bytes(np.asarray(npz["merged_text"], dtype=np.uint8).tolist()).decode("utf-8", errors="replace")
            except Exception:
                pass

        if stored_text == fullseq_text and "fs" in npz.files:
            print(f"  [skip gen] loading existing NPZ (eb+fs both hit)")
            return eb_rr, npz["fs"]
        else:
            print(f"  [skip eb]  reusing existing eb; fs text changed, regenerating fs")
            fs_rr = gen_fs_fn()
    else:
        print(f"  [gen]      generating eb + fs")
        eb_rr = gen_eb_fn()
        fs_rr = gen_fs_fn()

    # Bytes keep the prompt pickle-free in the NPZ cache.
    np.savez(
        str(npz_path),
        eb=eb_rr,
        fs=fs_rr,
        merged_text=np.frombuffer(fullseq_text.encode("utf-8"), dtype=np.uint8),
    )
    return eb_rr, fs_rr


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

def _npz_path_for_run(pair_id: str, run_id: int, out_dir: Path = OUT_DIR) -> Path:
    """Resolve a run cache path while preserving the legacy run-0 filename."""
    if run_id == 0:
        # Prefer the explicit run name, falling back to a legacy cache.
        p = out_dir / f"{pair_id}_run0.npz"
        if not p.exists() and (out_dir / f"{pair_id}.npz").exists():
            return out_dir / f"{pair_id}.npz"
        return p
    return out_dir / f"{pair_id}_run{run_id}.npz"


def _agg_runs(run_evals: list[dict]) -> dict:
    """Aggregate per-run judge records into mean/std and failure statistics.

    Args:
        run_evals: Judge dictionaries; records containing ``error`` count as
            failures, while successful records must contain A and overlap fields.

    Returns:
        Dictionary with run counts/failure rate, population mean/std for A and
        overlap, and P_upper statistics over eligible successful runs only.
    """
    ok = [e for e in run_evals if "error" not in e]
    n_total = len(run_evals)
    n_ok    = len(ok)

    def _mean_std(vals):
        if not vals:
            return None, None
        arr = np.array(vals, dtype=float)
        return float(arr.mean()), float(arr.std())

    a_lower_vals = [e["A_lower"] for e in ok]
    a_upper_vals = [e["A_upper"] for e in ok]
    a_avg_vals   = [(e["A_lower"] + e["A_upper"]) / 2 for e in ok]
    ovl_vals     = [e["overlap_ratio"] for e in ok]
    pu_vals      = [e["P_upper"] for e in ok if e.get("P_upper") is not None]

    A_lower_mean, A_lower_std = _mean_std(a_lower_vals)
    A_upper_mean, A_upper_std = _mean_std(a_upper_vals)
    A_avg_mean,   A_avg_std   = _mean_std(a_avg_vals)
    ovl_mean,     ovl_std     = _mean_std(ovl_vals)
    pu_mean,      pu_std      = _mean_std(pu_vals)

    return {
        "n_runs":       n_total,
        "n_ok":         n_ok,
        "fail_rate":    (n_total - n_ok) / n_total,
        "A_lower_mean": A_lower_mean, "A_lower_std": A_lower_std,
        "A_upper_mean": A_upper_mean, "A_upper_std": A_upper_std,
        "A_avg_mean":   A_avg_mean,   "A_avg_std":   A_avg_std,
        "overlap_mean": ovl_mean,     "overlap_std": ovl_std,
        "P_upper_mean": pu_mean,      "P_upper_std": pu_std,
        "P_upper_n":    len(pu_vals),
    }


def main() -> None:
    """Run demo20 generation, cache reuse, judge evaluation, and aggregation.

    Side effects include loading GPU/CPU models, changing cwd to ``datasets`` for
    judge-relative assets, writing NPZ/MP4/JSON artifacts under ``OUT_DIR``, and
    printing per-run and aggregate metrics.
    """
    import argparse, os
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-run", type=int, default=0,
                        help="Index of the first run (0-indexed)")
    parser.add_argument("--n-runs", type=int, default=10,
                        help="Number of runs to generate")
    parser.add_argument("--seed", type=int, default=None,
                        help="Seed the RNGs before the first run. Generation is stochastic; "
                             "without this each invocation differs. Omit to keep the unseeded "
                             "behaviour the reported numbers were averaged over.")
    # Two generators are loaded, so the experiment/config/checkpoint triple is
    # per-arm. All six used to be module constants under the training experiment
    # directories, which are symlinks into a private workspace and do not resolve
    # in a clone; every default below reproduces the old constant.
    add_config_arguments(parser)
    parser.add_argument("--eb-experiment-dir", default=str(EB_EXP_DIR),
                        help="Event baseline experiment directory.")
    parser.add_argument("--eb-checkpoint", default=str(EB_CKPT),
                        help="Event baseline checkpoint.")
    parser.add_argument("--fs-experiment-dir", default=str(FS_EXP_DIR),
                        help="FullSeq experiment directory.")
    parser.add_argument("--fs-config", default=None,
                        help="Config yaml for the FullSeq arm; --config covers the event "
                             "baseline arm. Same fallback rule as --config.")
    parser.add_argument("--fs-checkpoint", default=str(FS_CKPT),
                        help="FullSeq checkpoint.")
    parser.add_argument("--out-dir", default=str(OUT_DIR),
                        help="Directory the demo artifacts are written to.")
    args = parser.parse_args()

    if args.seed is not None:
        import random
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    os.chdir(DATASETS_ROOT)   # Judge assets are resolved relative to ``datasets``.

    device = torch.device(DEVICE)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_ids = list(range(args.start_run, args.start_run + args.n_runs))
    print(f"[demo] device={device}  runs={run_ids}  output → {out_dir}")

    print("[demo] loading event baseline model (epoch=194)...")
    eb_model, eb_mean, eb_std, eb_cfg = load_motion_model(
        Path(args.eb_experiment_dir), Path(args.eb_checkpoint), device,
        args.config, args.config_assets)
    smpl_model     = SMPLJoint(str(resolve_smpl_model_path(eb_cfg)), ext="npz")
    root_predictor = load_root_predictor_v3(
        cfg_path=ROOT_PREDICTOR_V1_CFG,
        checkpoint_path=ROOT_PREDICTOR_V3_CKPT,
        human3d_mean_path=ROOT_PREDICTOR_HUMAN3D_MEAN,
        human3d_std_path=ROOT_PREDICTOR_HUMAN3D_STD,
        device=device, init_mode="source_first", preserve_source_y=True,
    )

    print("[demo] loading fullseq model (epoch=844)...")
    fs_model, fs_mean, fs_std, _ = load_motion_model(
        Path(args.fs_experiment_dir), Path(args.fs_checkpoint), device,
        args.fs_config, args.config_assets)

    print("[demo] loading judge model...")
    _ensure_judge_helpers()
    judge = _load_judge_fn(
        device=device,
        judge_cfg_path=str(JUDGE_CFG),
        judge_ckpt_path=str(JUDGE_CKPT),
    )
    _refresh_masks_fn(judge)

    # pair_id → {eb: [eval_run0, eval_run1, ...], fs: [...]}
    pair_run_evals: dict[str, dict] = {}

    for pair_id, lower_verb, lower_text, upper_verb, upper_text, fullseq_text, num_frames in CUSTOM_PAIRS:
        print(f"\n[demo] ═══ {pair_id} ═══  ({lower_verb} + {upper_verb})")
        pair_run_evals[pair_id] = {"eb": [], "fs": []}

        for run_id in run_ids:
            npz_path = _npz_path_for_run(pair_id, run_id, out_dir)

            eb_rr, fs_rr = _load_or_generate(
                npz_path, fullseq_text,
                gen_eb_fn=lambda: generate_event_baseline(
                    eb_model, eb_mean, eb_std, smpl_model, root_predictor,
                    lower_text, upper_text, num_frames, device, pair_id),
                gen_fs_fn=lambda: generate_fullseq(
                    fs_model, fs_mean, fs_std, smpl_model, root_predictor,
                    fullseq_text, num_frames, device, pair_id),
            )

            eb_eval = eval_parallel(judge, lower_verb, upper_verb, upper_text, eb_rr, device)
            fs_eval = eval_parallel(judge, lower_verb, upper_verb, upper_text, fs_rr, device)
            pair_run_evals[pair_id]["eb"].append(eb_eval)
            pair_run_evals[pair_id]["fs"].append(fs_eval)

            def _short(ev):
                if "error" in ev:
                    return f"ERR({ev['error'][:20]})"
                pu = ev.get("P_upper")
                return f"A={(ev['A_lower']+ev['A_upper'])/2:.3f} ovl={ev['overlap_ratio']:.2f} P={pu}"
            print(f"    run{run_id}  EB:{_short(eb_eval)}  FS:{_short(fs_eval)}")

            # Only run 0 receives previews to limit rendering cost.
            if run_id == 0:
                for tag, rr in [("eb", eb_rr), ("fs", fs_rr)]:
                    out_mp4 = out_dir / f"{pair_id}_{tag}.mp4"
                    if not out_mp4.exists():
                        try:
                            joints = rotroot135_to_joints(rr)
                            animation_multi([joints], str(out_mp4),
                                            title=f"[{tag.upper()}] {lower_verb}+{upper_verb}", fps=FPS)
                            print(f"    → {out_mp4.name}")
                        except Exception as e:
                            print(f"    [warn] render {tag}: {e}")

    # Aggregate all requested runs per pair and model.
    agg_results = {}
    for pair_id, evs in pair_run_evals.items():
        agg_results[pair_id] = {
            "eb": _agg_runs(evs["eb"]),
            "fs": _agg_runs(evs["fs"]),
        }

    n_pairs = len(CUSTOM_PAIRS)
    n_runs  = len(run_ids)
    print(f"\n\n{'═'*106}")
    print(f"SUMMARY  (pairs={n_pairs}, runs/pair={n_runs})")
    print(f"{'─'*106}")
    hdr = (f"{'ID':<20} {'EB_fail%':>8} {'EB_ovl':>7} {'EB_avg':>7} {'EB_Pu':>6}  |"
           f"  {'FS_fail%':>8} {'FS_ovl':>7} {'FS_avg':>7} {'FS_Pu':>6}")
    print(hdr)
    print(f"{'─'*106}")

    def _ms(m, s): return f"{m:.4f}±{s:.4f}" if m is not None else "    N/A   "
    def _pct(r):   return f"{r*100:>6.1f}%"

    for pair_id, _, _, _, _, _, _ in CUSTOM_PAIRS:
        ag = agg_results[pair_id]
        e, f = ag["eb"], ag["fs"]
        print(f"{pair_id:<20}"
              f" {_pct(e['fail_rate']):>8}"
              f" {_ms(e['overlap_mean'], e['overlap_std'] or 0):>14}"
              f" {_ms(e['A_avg_mean'],   e['A_avg_std']   or 0):>14}"
              f" {_ms(e['P_upper_mean'], e['P_upper_std'] or 0) if e['P_upper_mean'] is not None else '   N/A':>14}"
              f"  |"
              f" {_pct(f['fail_rate']):>8}"
              f" {_ms(f['overlap_mean'], f['overlap_std'] or 0):>14}"
              f" {_ms(f['A_avg_mean'],   f['A_avg_std']   or 0):>14}"
              f" {_ms(f['P_upper_mean'], f['P_upper_std'] or 0) if f['P_upper_mean'] is not None else '   N/A':>14}")

    # This row averages per-pair aggregates rather than individual runs.
    def _global(model_key, metric):
        vals = [agg_results[pid][model_key][metric]
                for pid in agg_results
                if agg_results[pid][model_key][metric] is not None]
        return float(np.mean(vals)) if vals else None

    print(f"{'─'*106}")
    eb_fail_pct = np.mean([agg_results[pid]["eb"]["fail_rate"] for pid in agg_results]) * 100
    fs_fail_pct = np.mean([agg_results[pid]["fs"]["fail_rate"] for pid in agg_results]) * 100
    print(f"{'MEAN':<20}"
          f" {eb_fail_pct:>7.1f}%"
          f" {_global('eb','overlap_mean') or 0:>14.4f}"
          f" {_global('eb','A_avg_mean')   or 0:>14.4f}"
          f" {_global('eb','P_upper_mean') or 0:>14.4f}"
          f"  |"
          f" {fs_fail_pct:>7.1f}%"
          f" {_global('fs','overlap_mean') or 0:>14.4f}"
          f" {_global('fs','A_avg_mean')   or 0:>14.4f}"
          f" {_global('fs','P_upper_mean') or 0:>14.4f}")

    total_eb = n_pairs * n_runs
    total_fs = n_pairs * n_runs
    fail_eb  = sum(agg_results[pid]["eb"]["n_runs"] - agg_results[pid]["eb"]["n_ok"] for pid in agg_results)
    fail_fs  = sum(agg_results[pid]["fs"]["n_runs"] - agg_results[pid]["fs"]["n_ok"] for pid in agg_results)
    print(f"\n  detection failure rate  EB={eb_fail_pct:.1f}%({fail_eb}/{total_eb})  FS={fs_fail_pct:.1f}%({fail_fs}/{total_fs})")
    print(f"{'═'*106}")

    out_json = out_dir / "results_multirun.json"
    with open(out_json, "w", encoding="utf-8") as fp:
        json.dump({"run_ids": run_ids, "pairs": agg_results}, fp, ensure_ascii=False, indent=2)
    print(f"\n[demo] results → {out_json}")
    print(f"[demo] done → {out_dir}")


if __name__ == "__main__":
    main()
