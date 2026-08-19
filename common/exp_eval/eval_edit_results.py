#!/usr/bin/env python3
"""
Evaluate event correctness and part matching for EXP4 edit B segments.

The script compares ground truth with FullSeq, EventChain, and optional
third-party generated B-segment clips. Event correctness (EC) is the judge's
``topk_010_prob`` for ``verb_b``. Part match (PM) is evaluated only when the
pair has ``b_pm_target_key``: hands use the part6 mean-probability argmax, the
official leg verbs use ``OfficialLegLateralityStandard``, and bilateral targets
use the fixed peak-probability rule implemented by :func:`pm_score`. Both EC and
PM are higher-is-better values in ``[0, 1]``.

Inputs:
    The pair JSON is a list of dictionaries with edit identifiers, ``verb_b``,
    ``seg_b=[start, end]`` as a Python half-open frame interval, and optional PM
    annotations. Each run NPZ maps
    ``"{src_motion_id}|{slot_idx}|{verb_a}|{verb_b}"`` to float32-like
    ``[B_len, 135]`` rotroot135 clips. Ground-truth files are
    ``{dst_motion_id}.npy`` float32-like ``[T, 52, 16]`` motion16 arrays.

Outputs:
    The JSON contains ``meta`` input/run metadata, ``aggregate`` overall and
    grouped metrics, and ``pairs`` per-pair records with GT scores plus per-model
    means, PM rates, successful-run counts, and raw EC score lists. Missing or
    failed scores are represented by ``null`` or omitted from means.

Example (CPU is supported; a GPU is faster):
  cd paper_code_release
  python common/exp_eval/eval_edit_results.py \\
    --pairs-json  datasets/thesis/edit_workspace/edit_pairs_v5.json \\
    --fs-dir      datasets/thesis/edit_workspace/edit_results/fullseq \\
    --ec-dir      datasets/thesis/edit_workspace/edit_results/eventchain \\
    --out-json    datasets/thesis/edit_workspace/eval_edit_results_v5.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

# Paths and import setup.
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent  # paper_code_release/
MOTIONLAB_ROOT = WORKSPACE_ROOT / "motionlab"
DATASETS_ROOT  = WORKSPACE_ROOT / "datasets"

sys.path.insert(0, str(WORKSPACE_ROOT))
sys.path.insert(0, str(DATASETS_ROOT))
sys.path.insert(0, str(MOTIONLAB_ROOT))

os.environ.setdefault("NEWPROJ_HUMAN3D_MEAN_PATH",
                      str(DATASETS_ROOT / "HumanML3D/mean_new.npy"))
os.environ.setdefault("NEWPROJ_HUMAN3D_STD_PATH",
                      str(DATASETS_ROOT / "HumanML3D/std_new.npy"))
os.environ.setdefault("NEWPROJ_HUMAN3D_MOTION12D_PATH",
                      str(DATASETS_ROOT / "HumanML3D/single_motionnew"))

DEFAULT_MOTION_DIR = DATASETS_ROOT / "HumanML3D/single_motionnew"
DEFAULT_JUDGE_CFG  = DATASETS_ROOT / "configs/dis.yaml"
DEFAULT_JUDGE_CKPT = DATASETS_ROOT / "checkpoints/actdis/stage2_joint/stage2_consolidated.ckpt"
_LEG_BINARY_CKPT  = DATASETS_ROOT / "checkpoints/actdis/leg_laterality_head_v1/leg_laterality_heads.pt"
_LEG_REGR_CKPT    = DATASETS_ROOT / "checkpoints/actdis/leg_laterality_regression_head_v1_group_eventkey/single_leg_head.pt"

# Motion-format conversion.

def rotroot135_to_motion12(arr: np.ndarray) -> np.ndarray:
    """Convert a generated rotroot135 B segment to judge motion12 format.

    Args:
        arr: Float-like ``[T, 135]`` array containing 22 rot6d joints in columns
            ``0:132`` and root XYZ positions in ``132:135`` (dataset units).

    Returns:
        Float32 ``[T, 22, 12]`` motion12. Rot6d occupies channels ``6:12``;
        root position and frame-difference velocity occupy root channels
        ``0:3`` and ``3:6``. The first root velocity is zero.
    """
    T = arr.shape[0]
    m = np.zeros((T, 22, 12), dtype=np.float32)
    m[:, :, 6:12] = arr[:, :132].reshape(T, 22, 6)
    rp = arr[:, 132:135].copy()
    m[:, 0, 0:3] = rp
    if T > 1:
        m[1:, 0, 3:6] = rp[1:] - rp[:-1]
    return m


def load_gt_b_clip(dst_motion_id: str, seg_b: list[int],
                   motion_dir: Path) -> Optional[np.ndarray]:
    """Load a ground-truth B segment in judge motion12 format.

    Args:
        dst_motion_id: Stem of the ``{dst_motion_id}.npy`` file.
        seg_b: ``[start, end]`` frame indices interpreted as a Python half-open
            interval; the end is clamped to the stored motion length.
        motion_dir: Directory of float32-like ``[T, 52, 16]`` motion16 arrays.

    Returns:
        Float32 ``[B_len, 22, 12]`` array, or ``None`` when the file is missing
        or the clamped interval contains fewer than two frames.
    """
    path = motion_dir / f"{dst_motion_id}.npy"
    if not path.exists():
        return None
    motion = np.load(str(path)).astype(np.float32)  # (T, 52, 16)
    s, e = seg_b[0], seg_b[1]
    e = min(e, motion.shape[0])
    if e - s < 2:
        return None
    return motion[s:e, :22, :12]  # (B_len, 22, 12)


# Per-clip evaluation.

def score_clip(judge, verb: str, clip: np.ndarray, device, helpers: dict) -> Optional[float]:
    """Compute the higher-is-better event-correctness score for one clip.

    Args:
        judge: Loaded action judge accepted by ``helpers["_score_event"]``.
        verb: Target event verb.
        clip: Float-like motion12 array of shape ``[T, 22, 12]``.
        device: Torch device used for judge inference.
        helpers: Mapping containing the compatible ``_score_event`` callable.

    Returns:
        The judge's ``topk_010_prob`` float in ``[0, 1]``, or ``None`` for a
        clip shorter than two frames or a caught scoring failure.
    """
    if clip is None or clip.shape[0] < 2:
        return None
    try:
        result = helpers["_score_event"](judge, verb, clip, device=device)
        return float(result["topk_010_prob"])
    except Exception as e:
        print(f"    [WARN] score_clip({verb}): {e}")
        return None


def part_pred(judge, verb: str, clip: np.ndarray, device, helpers: dict) -> Optional[str]:
    """Return the mean-probability part6 argmax label for a motion12 clip.

    The part6 order is ``[spine, lhand, rhand, lleg, rleg, root]``. The raw label
    is returned without mapping it to broader categories; failures return
    ``None``.
    """
    if clip is None or clip.shape[0] < 2:
        return None
    try:
        result = helpers["_judge_part6_result"](judge, verb, clip, device=device)
        p6 = result["part6_mean_prob"]
        return max(p6, key=p6.get)
    except Exception as e:
        print(f"    [WARN] part_pred({verb}): {e}")
        return None


def pm_score(judge, leg_std, verb_b: str, pm_target_key: str,
             clip: np.ndarray, device, helpers: dict) -> Optional[bool]:
    """Apply the EXP4 part-match protocol to one generated B segment.

    Hand targets use the part6 mean-probability argmax in fixed order
    ``[spine, lhand, rhand, lleg, rleg, root]``. Eligible unilateral legs use
    the official laterality standard. Bilateral targets require both target
    peak probabilities to be at least 0.30 and the weaker target to exceed all
    non-target peaks; 0.30 is a fixed protocol constant.

    Args:
        judge: Loaded action judge for hand and bilateral targets.
        leg_std: Official leg-laterality evaluator.
        verb_b: Target replacement verb.
        pm_target_key: Part6-side label or ``both_hands``/``both_legs``.
        clip: Float-like motion12 array of shape ``[T, 22, 12]``.
        device: Torch device used for inference.
        helpers: Mapping containing ``_judge_part6_result``.

    Returns:
        A match boolean, or ``None`` for clips shorter than four frames,
        ineligible leg verbs, unknown targets, or caught evaluation failures.
    """
    from newproj.trainfile.tools.leg_laterality_official_standard import OFFICIAL_LEG_VERBS
    if clip is None or clip.shape[0] < 4:
        return None
    try:
        if pm_target_key in ("lhand", "rhand"):
            result = helpers["_judge_part6_result"](judge, verb_b, clip, device=device)
            return result["pred_part6_by_mean"] == pm_target_key

        if pm_target_key in ("lleg", "rleg"):
            if verb_b not in OFFICIAL_LEG_VERBS:
                return None
            rec = leg_std.predict(clip, verb_b, pm_target_key)
            return bool(rec.get("match", False))

        if pm_target_key in ("both_hands", "both_legs"):
            result = helpers["_judge_part6_result"](judge, verb_b, clip, device=device)
            peaks = result["part6_peak_prob"]
            if pm_target_key == "both_hands":
                tgt = [peaks.get("lhand", 0.0), peaks.get("rhand", 0.0)]
                non = [v for k, v in peaks.items() if k not in ("lhand", "rhand")]
            else:
                tgt = [peaks.get("lleg", 0.0), peaks.get("rleg", 0.0)]
                non = [v for k, v in peaks.items() if k not in ("lleg", "rleg")]
            return bool(min(tgt) >= 0.30 and min(tgt) > max(non, default=0.0))
    except Exception as e:
        print(f"    [WARN] pm_score({verb_b}, {pm_target_key}): {e}")
    return None


# Run-NPZ loading.

def load_run_npz(npz_path: Path) -> dict:
    """Load one generated edit run without filtering its NPZ entries.

    Args:
        npz_path: NPZ expected to map composite edit keys to ``[B_len, 135]``
            rotroot135 arrays.

    Returns:
        Every NPZ value cast to float32 in a ``dict[str, np.ndarray]``. A missing
        or unreadable archive returns an empty dictionary; shapes are unchecked.
    """
    if not npz_path.exists():
        return {}
    try:
        data = np.load(str(npz_path))
        return {k: data[k].astype(np.float32) for k in data.files}
    except Exception as e:
        print(f"  [WARN] load npz {npz_path.name}: {e}")
        return {}


def collect_model_runs(result_dir: Path, prefix: str, n_runs: int = 20) -> list[dict]:
    """Load nonempty archives from ``{prefix}_runNN.npz``.

    Args:
        result_dir: Directory containing the numbered run archives.
        prefix: Model/run filename prefix.
        n_runs: Number of zero-based run indices to probe.

    Returns:
        Nonempty run mappings in run-index order. Missing, empty, and unreadable
        archives are omitted, so list positions need not equal original run IDs.
    """
    runs = []
    for i in range(n_runs):
        p = result_dir / f"{prefix}_run{i:02d}.npz"
        d = load_run_npz(p)
        if d:
            runs.append(d)
    return runs


# Main per-pair evaluation.

def eval_all(
    pairs:      list[dict],
    fs_runs:    list[dict],
    ec_runs:    list[dict],
    judge,
    leg_std,
    helpers:    dict,
    motion_dir: Path,
    device,
    verbose:    bool = True,
    ctx_runs:   list[dict] = None,
) -> list[dict]:
    """Evaluate ground truth and all available model runs for every edit pair.

    Ground-truth PM is copied from precomputed ``b_pm_pass``; generated PM is
    recomputed. Missing keys and failed judge calls are omitted from means.

    Args:
        pairs: Edit records containing identifiers, ``verb_b``, half-open
            ``seg_b``, and optional PM/context fields.
        fs_runs: FullSeq mappings from composite key to ``[B_len, 135]`` clips.
        ec_runs: EventChain mappings with the same schema.
        judge: Loaded action judge.
        leg_std: Official leg-laterality evaluator.
        helpers: Judge helper-callable mapping.
        motion_dir: Ground-truth motion16 directory.
        device: Torch evaluation device.
        verbose: Whether to print progress every 20 pairs.
        ctx_runs: Optional third-party run mappings; ``None`` disables them.

    Returns:
        One record per pair with identity/context fields, ``ec_gt``/``pm_gt``,
        and ``fs``, ``ec``, and ``ctx`` model fields. Each model has an EC mean,
        PM rate, raw successful EC list, and ``*_n_runs`` successful-score count
        for that pair (not the number of loaded run archives).
    """
    pair_results = []

    for idx, p in enumerate(pairs):
        key         = f"{p['src_motion_id']}|{p['slot_idx']}|{p['verb_a']}|{p['verb_b']}"
        verb_b      = p["verb_b"]
        seg_b       = p["seg_b"]
        cat_b       = p.get("cat_b", "whole")
        text_b      = p.get("local_text_b", "")
        pm_key      = p.get("b_pm_target_key")   # None excludes this pair from PM.

        if verbose and idx % 20 == 0:
            print(f"  [{idx+1}/{len(pairs)}] key={key}")

        # Ground-truth B segment.
        gt_clip = load_gt_b_clip(p["dst_motion_id"], seg_b, motion_dir)
        ec_gt   = score_clip(judge, verb_b, gt_clip, device, helpers)
        pm_gt   = p.get("b_pm_pass")   # Precomputed by score_edit_pairs_b.py.

        # FullSeq generations.
        fs_scores  = []
        fs_pm_list = []
        for run in fs_runs:
            if key not in run:
                continue
            clip = rotroot135_to_motion12(run[key])
            s = score_clip(judge, verb_b, clip, device, helpers)
            if s is not None:
                fs_scores.append(s)
            if pm_key:
                pm = pm_score(judge, leg_std, verb_b, pm_key, clip, device, helpers)
                if pm is not None:
                    fs_pm_list.append(float(pm))

        # EventChain generations.
        ec_scores  = []
        ec_pm_list = []
        for run in ec_runs:
            if key not in run:
                continue
            clip = rotroot135_to_motion12(run[key])
            s = score_clip(judge, verb_b, clip, device, helpers)
            if s is not None:
                ec_scores.append(s)
            if pm_key:
                pm = pm_score(judge, leg_std, verb_b, pm_key, clip, device, helpers)
                if pm is not None:
                    ec_pm_list.append(float(pm))

        # Optional third-party comparison runs.
        ctx_scores  = []
        ctx_pm_list = []
        for run in (ctx_runs or []):
            if key not in run:
                continue
            clip = rotroot135_to_motion12(run[key])
            s = score_clip(judge, verb_b, clip, device, helpers)
            if s is not None:
                ctx_scores.append(s)
            if pm_key:
                pm = pm_score(judge, leg_std, verb_b, pm_key, clip, device, helpers)
                if pm is not None:
                    ctx_pm_list.append(float(pm))

        pair_results.append({
            "key":        key,
            "verb_b":     verb_b,
            "cat_b":      cat_b,
            "text_b":     text_b,
            "pm_key":     pm_key,
            "seg_b_len":  seg_b[1] - seg_b[0],
            "has_pre":    p.get("has_pre", True),
            "has_post":   p.get("has_post", True),
            "ec_gt":      ec_gt,
            "pm_gt":      pm_gt,
            "fs_ec_mean": float(np.mean(fs_scores))  if fs_scores  else None,
            "fs_pm_rate": float(np.mean(fs_pm_list)) if fs_pm_list else None,
            "fs_ec_runs": fs_scores,
            "fs_n_runs":  len(fs_scores),
            "ec_ec_mean":  float(np.mean(ec_scores))   if ec_scores   else None,
            "ec_pm_rate":  float(np.mean(ec_pm_list))  if ec_pm_list  else None,
            "ec_ec_runs":  ec_scores,
            "ec_n_runs":   len(ec_scores),
            "ctx_ec_mean": float(np.mean(ctx_scores))  if ctx_scores  else None,
            "ctx_pm_rate": float(np.mean(ctx_pm_list)) if ctx_pm_list else None,
            "ctx_ec_runs": ctx_scores,
            "ctx_n_runs":  len(ctx_scores),
        })

    return pair_results


# Aggregate statistics.

def aggregate(pair_results: list[dict]) -> dict:
    """Aggregate per-pair EC and PM values overall and by protocol groups.

    Args:
        pair_results: Records returned by :func:`eval_all`.

    Returns:
        Pair counts, overall means, and ``by_verb``, ``by_cat``, and
        ``by_context`` mappings. Group ``n`` counts non-null ground-truth EC
        values. All means omit ``None`` and remain ``None`` when empty.

    Notes:
        Despite their names, top-level ``*_runs_total`` values copy only the
        first pair's successful-score count. They are not loaded-archive counts
        and can depend on first-pair coverage; :func:`main` writes the actual
        loaded counts under top-level ``meta``.
    """
    def mean_valid(vals):
        v = [x for x in vals if x is not None]
        return float(np.mean(v)) if v else None

    def by_group(key_fn):
        groups = defaultdict(lambda: {"gt": [], "fs": [], "ec": [], "ctx": [],
                                       "fs_pm": [], "ec_pm": [], "ctx_pm": []})
        for r in pair_results:
            g = key_fn(r)
            if r["ec_gt"]       is not None: groups[g]["gt"].append(r["ec_gt"])
            if r["fs_ec_mean"]  is not None: groups[g]["fs"].append(r["fs_ec_mean"])
            if r["ec_ec_mean"]  is not None: groups[g]["ec"].append(r["ec_ec_mean"])
            if r.get("ctx_ec_mean") is not None: groups[g]["ctx"].append(r["ctx_ec_mean"])
            if r["fs_pm_rate"]  is not None: groups[g]["fs_pm"].append(r["fs_pm_rate"])
            if r["ec_pm_rate"]  is not None: groups[g]["ec_pm"].append(r["ec_pm_rate"])
            if r.get("ctx_pm_rate") is not None: groups[g]["ctx_pm"].append(r["ctx_pm_rate"])
        return {
            g: {
                "n":       len(v["gt"]),
                "ec_gt":   mean_valid(v["gt"]),
                "fs_ec":   mean_valid(v["fs"]),
                "ec_ec":   mean_valid(v["ec"]),
                "ctx_ec":  mean_valid(v["ctx"]),
                "fs_pm":   mean_valid(v["fs_pm"]),
                "ec_pm":   mean_valid(v["ec_pm"]),
                "ctx_pm":  mean_valid(v["ctx_pm"]),
            }
            for g, v in sorted(groups.items())
        }

    pm_pairs = [r for r in pair_results if r["pm_key"] is not None]
    return {
        "n_pairs":         len(pair_results),
        "n_pm_pairs":      len(pm_pairs),
        "fs_runs_total":   pair_results[0]["fs_n_runs"]  if pair_results else 0,
        "ec_runs_total":   pair_results[0]["ec_n_runs"]  if pair_results else 0,
        "ctx_runs_total":  pair_results[0].get("ctx_n_runs", 0) if pair_results else 0,
        "ec_gt_mean":      mean_valid([r["ec_gt"]      for r in pair_results]),
        "fs_ec_mean":      mean_valid([r["fs_ec_mean"] for r in pair_results]),
        "ec_ec_mean":      mean_valid([r["ec_ec_mean"] for r in pair_results]),
        "ctx_ec_mean":     mean_valid([r.get("ctx_ec_mean") for r in pair_results]),
        "pm_gt_rate":      mean_valid([float(r["pm_gt"]) for r in pm_pairs if r["pm_gt"] is not None]),
        "fs_pm_rate":      mean_valid([r["fs_pm_rate"] for r in pm_pairs]),
        "ec_pm_rate":      mean_valid([r["ec_pm_rate"] for r in pm_pairs]),
        "ctx_pm_rate":     mean_valid([r.get("ctx_pm_rate") for r in pm_pairs]),
        "by_verb":         by_group(lambda r: r["verb_b"]),
        "by_cat":          by_group(lambda r: r["cat_b"]),
        "by_context": by_group(lambda r:
            "bilateral"  if r["has_pre"] and r["has_post"]  else
            "left_only"  if r["has_pre"]                    else
            "right_only" if r["has_post"]                   else
            "no_context"
        ),
    }


# Console summary.

def print_summary(agg: dict):
    """Print aggregate EC and PM fractions as percentages.

    Args:
        agg: Result of :func:`aggregate`; ``None`` metrics render as ``N/A``.
    """
    def fmt(v):
        return f"{v*100:.1f}%" if v is not None else "  N/A  "

    print("\n" + "="*65)
    print("Edit Experiment Evaluation Summary")
    print("="*65)
    print(f"  Pairs total:      {agg['n_pairs']}  (PM eligible: {agg['n_pm_pairs']})")
    print(f"  FS runs:          {agg['fs_runs_total']}")
    print(f"  EC runs:          {agg['ec_runs_total']}")
    print(f"  CTX runs:         {agg.get('ctx_runs_total', 0)}")
    print()
    print(f"  EC  GT B:         {fmt(agg['ec_gt_mean'])}")
    print(f"  EC  FullSeq:      {fmt(agg['fs_ec_mean'])}")
    print(f"  EC  EventChain:   {fmt(agg['ec_ec_mean'])}")
    print(f"  EC  CtxEvent:     {fmt(agg.get('ctx_ec_mean'))}")
    print()
    print(f"  PM  GT B:         {fmt(agg['pm_gt_rate'])}")
    print(f"  PM  FullSeq:      {fmt(agg['fs_pm_rate'])}")
    print(f"  PM  EventChain:   {fmt(agg['ec_pm_rate'])}")
    print(f"  PM  CtxEvent:     {fmt(agg.get('ctx_pm_rate'))}")

    print("\n  -- By verb_b (EC / PM) --")
    for verb, v in agg["by_verb"].items():
        print(f"  {verb:12s}  GT={fmt(v['ec_gt'])}  FS={fmt(v['fs_ec'])}  EC={fmt(v['ec_ec'])}  CTX={fmt(v.get('ctx_ec'))}"
              f"  | PM FS={fmt(v['fs_pm'])}  EC={fmt(v['ec_pm'])}  CTX={fmt(v.get('ctx_pm'))}  (n={v['n']})")

    print("\n  -- By body part category --")
    for cat, v in agg["by_cat"].items():
        print(f"  {cat:10s}  GT={fmt(v['ec_gt'])}  FS={fmt(v['fs_ec'])}  EC={fmt(v['ec_ec'])}  CTX={fmt(v.get('ctx_ec'))}  (n={v['n']})")

    print("\n  -- By boundary context --")
    for bctx, v in agg["by_context"].items():
        print(f"  {bctx:12s}  GT={fmt(v['ec_gt'])}  FS={fmt(v['fs_ec'])}  EC={fmt(v['ec_ec'])}  CTX={fmt(v.get('ctx_ec'))}  (n={v['n']})")
    print("="*65)


# CLI entry point.

def main():
    ap = argparse.ArgumentParser(description="Edit experiment evaluation")
    ap.add_argument("--pairs-json",  default=str(DATASETS_ROOT / "thesis/edit_workspace/edit_pairs_v5.json"))
    ap.add_argument("--fs-dir",      default=str(DATASETS_ROOT / "thesis/edit_workspace/edit_results/fullseq"))
    ap.add_argument("--ec-dir",      default=str(DATASETS_ROOT / "thesis/edit_workspace/edit_results/eventchain"))
    ap.add_argument("--ctx-dir",     default=None, help="Directory of third-party baseline generations (optional; data not shipped with this repo)")
    ap.add_argument("--motion-dir",  default=str(DEFAULT_MOTION_DIR))
    ap.add_argument("--judge-cfg",   default=str(DEFAULT_JUDGE_CFG))
    ap.add_argument("--judge-ckpt",  default=str(DEFAULT_JUDGE_CKPT))
    ap.add_argument("--out-json",    default=str(DATASETS_ROOT / "thesis/edit_workspace/eval_edit_results_v5.json"))
    ap.add_argument("--n-runs",      type=int, default=20)
    ap.add_argument("--device",      default="cuda" if __import__("torch").cuda.is_available() else "cpu")
    args = ap.parse_args()

    import torch
    device = torch.device(args.device)

    # Load the action judge.
    print("[eval] Loading judge...")
    os.chdir(str(DATASETS_ROOT))
    from newproj.trainfile.tools.eval_parallel_core import (
        load_judge,
        _ensure_judge_helpers,
    )
    import newproj.trainfile.tools.eval_parallel_core as _core
    _ensure_judge_helpers()
    helpers = {
        "_score_event":        _core._score_event,
        "_judge_part6_result": _core._judge_part6_result,
    }
    judge = load_judge(
        judge_cfg  = Path(args.judge_cfg),
        judge_ckpt = Path(args.judge_ckpt),
        device     = device,
    )
    print("[eval] Judge loaded.")

    # Load the dedicated leg-laterality heads.
    from newproj.trainfile.tools.leg_laterality_official_standard import OfficialLegLateralityStandard
    print("[eval] Loading leg laterality heads...")
    leg_std = OfficialLegLateralityStandard(
        binary_head_ckpt     = _LEG_BINARY_CKPT,
        regression_head_ckpt = _LEG_REGR_CKPT,
        judge_cfg            = Path(args.judge_cfg),
        judge_ckpt           = Path(args.judge_ckpt),
        device               = device,
    )
    print("[eval] Leg laterality heads loaded.")

    # Load edit pairs.
    with open(args.pairs_json, encoding="utf-8") as f:
        pairs = json.load(f)
    print(f"[eval] {len(pairs)} pairs loaded from {args.pairs_json}")

    # Load generated runs.
    fs_dir  = Path(args.fs_dir)
    ec_dir  = Path(args.ec_dir)
    fs_runs = collect_model_runs(fs_dir, "edit_fs", args.n_runs)
    ec_runs = collect_model_runs(ec_dir, "edit_ec", args.n_runs)
    print(f"[eval] FS runs found: {len(fs_runs)} / {args.n_runs}")
    print(f"[eval] EC runs found: {len(ec_runs)} / {args.n_runs}")
    ctx_runs = None
    if args.ctx_dir:
        ctx_runs = collect_model_runs(Path(args.ctx_dir), "edit_ctx", args.n_runs)
        print(f"[eval] CTX runs found: {len(ctx_runs)} / {args.n_runs}")

    # Evaluate each pair.
    print("[eval] Evaluating pairs...")
    motion_dir = Path(args.motion_dir)
    pair_results = eval_all(
        pairs      = pairs,
        fs_runs    = fs_runs,
        ec_runs    = ec_runs,
        judge      = judge,
        leg_std    = leg_std,
        helpers    = helpers,
        motion_dir = motion_dir,
        device     = device,
        verbose    = True,
        ctx_runs   = ctx_runs,
    )

    # Aggregate and report.
    agg = aggregate(pair_results)
    print_summary(agg)

    # Save the JSON report.
    out = {
        "meta": {
            "eval_date":      datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "pairs_json":     args.pairs_json,
            "fs_dir":         args.fs_dir,
            "ec_dir":         args.ec_dir,
            "ctx_dir":        args.ctx_dir,
            "fs_runs_found":  len(fs_runs),
            "ec_runs_found":  len(ec_runs),
            "ctx_runs_found": len(ctx_runs) if ctx_runs else 0,
        },
        "aggregate":  agg,
        "pairs":      pair_results,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n[eval] Results saved → {out_path}")


if __name__ == "__main__":
    main()
