#!/usr/bin/env python3
"""
export_parallel_eventchain_npz.py

Export the event baseline's EXP3 parallel-event generations as evaluation NPZ files.

Covers the 18 parallel-action pairs (15 from val, 3 from test_parallel). Each pair
describes a lower-body action and an upper-body action happening at the same time,
which the event baseline handles by generating the two events independently and then
merging them by body part — the same treatment a parallel chunk gets in the
free-text chain.

Inputs are fixed module-level paths: a parallel-pair sublibrary, val/test event
caches, a fullseq run-00 NPZ used for frame counts, the event-model experiment
config/checkpoint, and the root-predictor assets. The fullseq NPZ keys use
``"{motion_id}::txt00"`` and each value's leading dimension is interpreted as a
frame count.

Per pair and per run:
  1. lower event: pure text-to-motion, whole-body generation
  2. upper event: pure text-to-motion, whole-body generation
  3. body-part blending: the lower event supplies the lower body plus the root, the
     upper event supplies the hand/arm channels
  4. root predictor v3 replaces the root trajectory
  5. conversion from normalized CUSTOM138 ``float32[T, 138]``
     (22 joints x 6D rotation, root position xyz, root velocity xyz) to
     denormalized rotroot135 ``float32[T, 135]`` (the 132 rotation channels plus
     root position xyz)

Sequence lengths are read back from the fullseq baseline's run00 exports so both
models are evaluated on identically long sequences.

Outputs are ``event_parallel_epoch=194_rootv3_run{00..19}.npz`` files with schema
``{"{motion_id}::txt00": float32[T, 135]}``, plus one JSON sidecar per run. Each
sidecar has run-level fields under ``metadata`` and per-key records under
``samples``; each sample's ``length`` is ``T`` in frames. Missing reference NPZ
files are skipped while collecting lengths, but ``main`` fails if any requested
motion id remains unresolved.

All inputs and outputs are fixed module-level constants; this script has no CLI, so it
takes no arguments.

Example:
    python motionlab/export_parallel_eventchain_npz.py

Determinism: generation is stochastic, but the seed of each run is fixed by construction
from the run index rather than exposed as --seed, so the exported set is reproducible and
cannot be perturbed by accident. Each sample records the seed it was generated under.
"""
from __future__ import annotations

import json
import random
import sys
from datetime import datetime, timezone
import argparse
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

MOTIONLAB_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = MOTIONLAB_ROOT.parent
DATASETS_ROOT  = WORKSPACE_ROOT / "datasets"
if str(DATASETS_ROOT) in sys.path:
    sys.path.remove(str(DATASETS_ROOT))
sys.path.insert(0, str(DATASETS_ROOT))

from infer_custom138_examples import (
    add_config_arguments,
    resolve_runtime_config,
    ROOT_PREDICTOR_V1_CFG,
    ROOT_PREDICTOR_V3_CKPT,
    ROOT_PREDICTOR_HUMAN3D_MEAN,
    ROOT_PREDICTOR_HUMAN3D_STD,
    _load_checkpoint_into_model,
    generate_text_features_batch,
    load_root_predictor_v3,
    reconstruct_root_predictor_trajectory_joints,
    resolve_smpl_model_path,
    smooth_temporal_features,
)
from infer_custom138_freetext_chain import _blend_parallel_features
from export_custom138_testset_eval_npz import _feats_to_rotroot135
from rfmotion.config import get_module_config
from rfmotion.data.get_data import get_datasets
from rfmotion.models.get_model import get_model
from models.smpl_joint import SMPLJoint

# ── Constants ─────────────────────────────────────────────────────────────────
EXP_DIR   = MOTIONLAB_ROOT / "experiments/rfmotion_seperate/custom138_text_baseline_2gpu"
CKPT_PATH = EXP_DIR / "checkpoints/event_epoch=194.ckpt"
OUT_DIR   = EXP_DIR / "fullseq"   # Co-locate outputs to simplify fullseq comparisons.

SUBLIB     = DATASETS_ROOT / "thesis/parallel_eval_sublibrary_raw30v3.json"
VAL_CACHE  = DATASETS_ROOT / "animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_val.json"
TEST_CACHE = DATASETS_ROOT / "animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_test.json"

# Run 00 supplies per-motion frame counts shared with the fullseq baseline.
FULLSEQ_DIR = MOTIONLAB_ROOT / "experiments/rfmotion_seperate/debug--custom138_text_fullseq_randsample_2gpu/fullseq"

SMOOTH_WINDOW = 9
SMOOTH_PASSES = 1
N_RUNS        = 20
BASE_SEED     = 200   # Match fullseq so the stochastic runs remain comparable.
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"
_FEAT_DIM     = 138


def set_seed(seed: int) -> None:
    """Seed the global ``random``, ``numpy`` and ``torch`` RNGs.

    Args:
        seed (int): Seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _get_motion_lengths_from_fullseq(motion_ids: list[str]) -> dict[str, int]:
    """Read each motion's frame count from the fullseq baseline's run00 exports.

    Reusing the fullseq lengths keeps the two models comparable, since sequence
    length is otherwise chosen by each model's own pipeline. Missing NPZ files are
    skipped silently, so the caller must check that every requested id was resolved.

    Args:
        motion_ids (list[str]): Motion ids to look up.

    Returns:
        dict[str, int]: Maps motion id to frame count, containing only the ids found.
    """
    lengths: dict[str, int] = {}
    for npz_glob in ["val_parallel_epoch=844_rootv3_run00.npz", "test_epoch=844_rootv3_run00.npz"]:
        npz_path = FULLSEQ_DIR / npz_glob
        if not npz_path.exists():
            continue
        d = np.load(str(npz_path))
        for mid in motion_ids:
            k = f"{mid}::txt00"
            if k in d:
                lengths[mid] = int(d[k].shape[0])
    return lengths


def _build_event_info(motion_ids: list[str]) -> dict[str, dict]:
    """Collect the lower/upper event descriptions for each parallel pair.

    Texts and verbs come from the parallel evaluation sublibrary; the body-part hints
    come from the motion event cache, falling back to ``["lower"]`` and
    ``["lhand", "rhand"]`` when a cache entry is missing.

    Args:
        motion_ids (list[str]): Motion ids to describe.

    Returns:
        dict[str, dict]: Maps motion id to a dict with ``lower_text``, ``upper_text``,
            ``lower_parts``, ``upper_parts``, ``lower_act`` and ``upper_act``.

    Raises:
        KeyError: If a requested motion id has no entry in the sublibrary.
    """
    sublib = json.loads(SUBLIB.read_text())
    val_cache  = json.loads(VAL_CACHE.read_text())["items"]
    test_cache = json.loads(TEST_CACHE.read_text())["items"]
    all_cache  = {**val_cache, **test_cache}

    # Map each requested motion id to its first matching sublibrary pair.
    pair_map: dict[str, dict] = {}
    for p in sublib["pairs"]:
        mid = p["motion_id"]
        if mid in motion_ids and mid not in pair_map:
            pair_map[mid] = p

    info: dict[str, dict] = {}
    for mid in motion_ids:
        p = pair_map[mid]
        lk = p["lower"]["cache_key"]
        uk = p["upper"]["cache_key"]
        lce = all_cache.get(lk, {})
        uce = all_cache.get(uk, {})
        info[mid] = {
            "lower_text":  p["lower"]["local_text"],
            "upper_text":  p["upper"]["local_text"],
            "lower_parts": lce.get("event", {}).get("parts_hint", ["lower"]),
            "upper_parts": uce.get("event", {}).get("parts_hint", ["lhand", "rhand"]),
            "lower_act":   p["lower"]["act"],
            "upper_act":   p["upper"]["act"],
        }
    return info


def parse_args() -> argparse.Namespace:
    """Parse the paths this export needs, defaulting to the previous constants.

    ``EXP_DIR``/``CKPT_PATH``/``OUT_DIR`` used to be read directly. The experiment
    directory is a symlink into a private workspace and does not resolve in a
    clone, so each is now an argument whose default is the old constant.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser(description='Export EXP3 parallel event-chain generations to eval-format npz.')
    p.add_argument("--experiment-dir", default=str(EXP_DIR),
                   help="Experiment directory searched for a config snapshot.")
    add_config_arguments(p, snapshot_pattern="config_*_train.yaml")
    p.add_argument("--checkpoint", default=str(CKPT_PATH), help="Generator checkpoint to load.")
    p.add_argument("--out-dir", default=str(OUT_DIR), help="Directory the npz/json go to.")
    return p.parse_args()


def main() -> None:
    """Generate and export all runs of the parallel-event evaluation set.

    Resolves the 18 pairs and their reference lengths, loads the event baseline
    checkpoint and the root predictor once, then for each of ``N_RUNS`` seeds
    generates the lower and upper events as two batched calls, blends them per pair,
    and writes the run's rotroot135 arrays.

    Side effects: creates ``out_dir`` and writes one NPZ plus one JSON sidecar per
    run. Each NPZ maps ``"<motion_id>::txt00"`` to a ``float32[T, 135]``
    rotroot135 array, where ``T`` is the reference frame count. The sidecar stores
    run metadata under ``metadata`` and per-key text, parts, length, run, and seed
    fields under ``samples``. Reseeds the global RNGs once per run and prints
    progress to stdout.

    Raises:
        FileNotFoundError: If the experiment directory has no training config snapshot.
        RuntimeError: If any pair's length is missing from the fullseq exports.
    """
    args = parse_args()
    exp_dir   = Path(args.experiment_dir)
    ckpt_path = Path(args.checkpoint)
    out_dir   = Path(args.out_dir)
    device = torch.device(DEVICE)

    # ── Resolve the 18 motion ids ─────────────────────────────────────────────
    sublib = json.loads(SUBLIB.read_text())
    val_ids  = [p["motion_id"] for p in sublib["pairs"] if p["split"] == "val"]
    test_ids = [p["motion_id"] for p in sublib["pairs"]
                if p["split"] == "test" and p.get("source_line_idx") == 0]
    all_ids  = val_ids + test_ids
    print(f"[event_chain] 18 motions: val={len(val_ids)} test={len(test_ids)}")

    # ── Frame counts ──────────────────────────────────────────────────────────
    lengths = _get_motion_lengths_from_fullseq(all_ids)
    for mid in all_ids:
        if mid not in lengths:
            raise RuntimeError(f"No length found for {mid} in fullseq NPZ")
    print(f"[event_chain] motion lengths: {lengths}")

    # ── Event text and body-part hints ────────────────────────────────────────
    event_info = _build_event_info(all_ids)
    for mid in all_ids:
        ei = event_info[mid]
        print(f"  {mid}: lower={ei['lower_act']}({ei['lower_parts']}) upper={ei['upper_act']}({ei['upper_parts']})")

    # ── Load the event model ──────────────────────────────────────────────────
    cfg = resolve_runtime_config(exp_dir, args.config, args.config_assets,
                                 snapshot_pattern="config_*_train.yaml")
    cfg.DATASET.CUSTOM138.USE_BOUNDARY_CONDITION = False

    datasets_list = get_datasets(cfg)
    datamodule = datasets_list[0]
    model = get_model(cfg, datamodule)
    _load_checkpoint_into_model(model, ckpt_path)
    model = model.to(device).eval()
    print(f"[event_chain] model loaded from {ckpt_path.name}")

    feature_mean = datamodule.mean.to(device=device, dtype=torch.float32)
    feature_std  = datamodule.std.to(device=device, dtype=torch.float32)

    # ── Root predictor v3 ─────────────────────────────────────────────────────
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
    print("[event_chain] root predictor v3 loaded")

    out_dir.mkdir(parents=True, exist_ok=True)
    max_T = max(lengths.values())

    # ── Generate all repeated runs ────────────────────────────────────────────
    t_start = datetime.now(timezone.utc)
    for run_id in range(N_RUNS):
        seed = BASE_SEED + run_id
        set_seed(seed)

        # Batch all lower events, padding the 18 rows to max_T frames.
        lower_texts  = [event_info[mid]["lower_text"]  for mid in all_ids]
        upper_texts  = [event_info[mid]["upper_text"]  for mid in all_ids]
        run_lengths  = [lengths[mid] for mid in all_ids]
        lower_verbs  = [event_info[mid]["lower_act"]   for mid in all_ids]
        upper_verbs  = [event_info[mid]["upper_act"]   for mid in all_ids]

        def make_batch(texts, verbs, lens):
            B = len(texts)
            motion_pad = torch.zeros(B, max_T, _FEAT_DIM, device=device)
            return {
                "text":   texts,
                "motion": motion_pad,
                "length": lens,
                "verb":   verbs,
            }

        with torch.no_grad():
            lower_batch = make_batch(lower_texts, lower_verbs, run_lengths)
            lower_result = generate_text_features_batch(model, lower_batch, stage="demo")
            # inpaint_features: (B, max_T, 138)
            lower_feats = lower_result["inpaint_features"].to(device=device, dtype=torch.float32)

            upper_batch = make_batch(upper_texts, upper_verbs, run_lengths)
            upper_result = generate_text_features_batch(model, upper_batch, stage="demo")
            upper_feats = upper_result["inpaint_features"].to(device=device, dtype=torch.float32)

        results:  dict[str, np.ndarray] = {}
        metadata: dict[str, dict]       = {}

        for i, mid in enumerate(all_ids):
            T = run_lengths[i]

            lower_feat_i = lower_feats[i, :T]  # (T, 138)
            upper_feat_i = upper_feats[i, :T]  # (T, 138)

            # Smooth each independently generated event before blending.
            lower_sm, _ = smooth_temporal_features(lower_feat_i, SMOOTH_WINDOW, SMOOTH_PASSES)
            upper_sm, _ = smooth_temporal_features(upper_feat_i, SMOOTH_WINDOW, SMOOTH_PASSES)

            # Reconstruct each event's root trajectory independently.
            def apply_root(feat):
                _, root_traj, _ = reconstruct_root_predictor_trajectory_joints(
                    feat, feature_mean, feature_std, smpl_model, root_predictor_runtime
                )
                from infer_custom138_examples import _replace_custom138_feature_root_positions
                return _replace_custom138_feature_root_positions(
                    feat, root_traj, feature_mean, feature_std
                )

            lower_final = apply_root(lower_sm)
            upper_final = apply_root(upper_sm)

            # Preserve each event only on its requested body parts.
            lparts = event_info[mid]["lower_parts"]
            uparts = event_info[mid]["upper_parts"]
            blended = _blend_parallel_features([
                ({"active_parts": lparts}, lower_final),
                ({"active_parts": uparts}, upper_final),
            ])

            # Reconstruct the blended root before exporting rotroot135.
            _, root_traj_b, _ = reconstruct_root_predictor_trajectory_joints(
                blended, feature_mean, feature_std, smpl_model, root_predictor_runtime
            )
            rotroot135 = _feats_to_rotroot135(blended, feature_mean, feature_std, root_traj_b)

            key = f"{mid}::txt00"
            results[key] = rotroot135
            metadata[key] = {
                "key": key, "motion_id": mid,
                "lower_text": lower_texts[i], "upper_text": upper_texts[i],
                "lower_parts": lparts, "upper_parts": uparts,
                "length": T, "run_id": run_id, "seed": seed,
            }

        out_npz  = out_dir / f"event_parallel_epoch=194_rootv3_run{run_id:02d}.npz"
        out_json = out_npz.with_suffix(".json")
        np.savez(str(out_npz), **results)
        out_json.write_text(json.dumps({
            "metadata": {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "experiment_dir": str(EXP_DIR),
                "checkpoint": str(ckpt_path),
                "split": "parallel_18pairs",
                "seed": seed, "run_id": run_id,
                "num_samples": len(results),
            },
            "samples": metadata,
        }, ensure_ascii=False, indent=2))

        elapsed = (datetime.now(timezone.utc) - t_start).total_seconds()
        print(f"  [run {run_id:02d}] seed={seed}  {len(results)} samples  "
              f"elapsed={elapsed:.0f}s  → {out_npz.name}")

    total = (datetime.now(timezone.utc) - t_start).total_seconds()
    print(f"\n[event_chain] done. {N_RUNS} runs in {total:.0f}s → {out_dir}")


if __name__ == "__main__":
    raise SystemExit(main())
