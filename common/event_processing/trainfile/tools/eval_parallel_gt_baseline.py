#!/usr/bin/env python3
"""Score ground-truth motions for the parallel-event benchmark.

This EXP3 utility evaluates train, validation, and test pairs from the parallel
sublibrary. It scores each pair's stored temporal intersection and each event's
original interval with the action and six-part judge, then reports an
overlap-weighted reference score.

Inputs: A JSON sublibrary with a top-level ``pairs`` list, HumanML3D Motion16
    ``.npy`` files of shape ``[T, 52, 16]``, and a judge config/checkpoint.
Outputs: JSON containing the input ``meta`` and one result record per pair. Each
    ``eval`` mapping contains half-open frame intervals, frame counts, unitless
    judge/part/quality scores, and part probabilities in mask6 order
    ``[spine, lhand, rhand, lleg, rleg, root]``.

Example:
    python common/event_processing/trainfile/tools/eval_parallel_gt_baseline.py \
        --split all --device cuda
"""
from __future__ import annotations
import argparse, copy, json, os, sys, time
from pathlib import Path
from typing import Any, Dict, Optional

# ``rawdatautil`` reads these variables at import time, so set them first.
_DATA_ROOT = Path(__file__).resolve().parents[4] / "datasets"
os.environ.setdefault("NEWPROJ_HUMAN3D_MEAN_PATH",       str(_DATA_ROOT / "HumanML3D/mean_new.npy"))
os.environ.setdefault("NEWPROJ_HUMAN3D_STD_PATH",        str(_DATA_ROOT / "HumanML3D/std_new.npy"))
os.environ.setdefault("NEWPROJ_HUMAN3D_MOTION12D_PATH",  str(_DATA_ROOT / "HumanML3D/single_motionnew"))

import numpy as np
import torch

# Repository paths.
ROOT = Path(__file__).resolve().parents[4]          # Repository root.
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "datasets"))
sys.path.insert(0, str(ROOT / "motionlab"))

from common.rawdatautil import get_config
from models.action_judge import (
    PartWiseWTALSingleVerb,
    _compute_topk_k,
    mil_topk_pool_2d_masked,
)
from newproj.trainfile.infer.judge_guidance_loader import _load_judge_for_guidance
from newproj.trainfile.tools.build_judge_user_study_blockBC_candidate_scores import (
    PART6_NAMES,          # ["spine","lhand","rhand","lleg","rleg","root"]
    _ensure_human3d_stats_env,
    _score_event,
    _judge_part6_result,
    _refresh_judge_head_masks,
)

# Default protocol assets.
DEFAULT_SUBLIB   = ROOT / "datasets/thesis/parallel_eval_sublibrary_raw30v3.json"
DEFAULT_OUT      = ROOT / "datasets/thesis/parallel_gt_baseline_scores.json"
DEFAULT_JUDGE_CFG  = ROOT / "datasets/configs/dis.yaml"
DEFAULT_JUDGE_CKPT = ROOT / "datasets/checkpoints/actdis/stage2_joint/stage2_consolidated.ckpt"
MOTION_DIR       = ROOT / "datasets/HumanML3D/single_motionnew"

# PART6_NAMES = ["spine","lhand","rhand","lleg","rleg","root"]
LOWER_PARTS = {"lleg", "rleg"}
UPPER_HAND_PARTS = {"lhand", "rhand"}
SPINE_PARTS = {"spine"}


def _motion16_to_motion12(m16: np.ndarray) -> np.ndarray:
    """Select the judge-compatible channels from a Motion16 sequence.

    Args:
        m16: Motion array of shape ``[T, 52, 16]`` (or any array with at least
            22 joints and 12 channels). Positions use dataset motion units.

    Returns:
        A ``float32`` copy of shape ``[T, 22, 12]`` containing the first 22
        joints and first 12 channels in Motion12 layout.
    """
    return m16[:, :22, :12].astype(np.float32)


def _parts_hint_to_eval_parts(parts_hint: list) -> set:
    """Map a coarse event part hint to six-part judge keys.

    Args:
        parts_hint: Iterable of coarse labels such as ``lower``, ``lhand``,
            ``rhand``, or ``spine``.

    Returns:
        A set of keys in fixed mask6 order
        ``[spine, lhand, rhand, lleg, rleg, root]``. Missing or unsupported
        hints fall back to both hand keys, matching the implemented protocol.
    """
    ph = set(parts_hint or [])
    if "lower" in ph:
        return LOWER_PARTS
    if "lhand" in ph or "rhand" in ph:
        return UPPER_HAND_PARTS
    if "spine" in ph:
        return SPINE_PARTS
    return UPPER_HAND_PARTS   # fallback


def _pm_from_part6(part6_result: dict, eval_parts: set) -> float:
    """Average selected probabilities from a six-part judge result.

    Args:
        part6_result: Mapping containing ``part6_mean_prob``, whose keys follow
            mask6 order ``[spine, lhand, rhand, lleg, rleg, root]``.
        eval_parts: Part keys to include in the mean.

    Returns:
        Unitless arithmetic mean of present selected probabilities, or ``0.0``
        when none of the requested keys are available.
    """
    mean_probs = part6_result["part6_mean_prob"]
    vals = [mean_probs[p] for p in eval_parts if p in mean_probs]
    return float(np.mean(vals)) if vals else 0.0


def eval_pair(judge, pair: dict, device: torch.device) -> Optional[dict]:
    """Score one ground-truth parallel-event pair.

    Args:
        judge: Loaded action and six-part judge.
        pair: Sublibrary record with ``motion_id``, ``intersection``,
            ``overlap_ratio``, and nested ``lower``/``upper`` records containing
            ``act``, ``seg``, and ``gp`` fields. Stored interval ends are used
            directly as Python-exclusive slice endpoints.
        device: Torch device used for judge inference.

    Returns:
        A mapping of half-open intersection/original intervals, lengths in
        frames, unitless judge and part-match scores, per-event quality means,
        mask6 probability mappings, and ``parallel_score``. ``parallel_score``
        is the stored overlap ratio times the mean of lower/upper qualities;
        each quality is the equal-weight mean of judge and part-match scores.
        Missing motion files, intervals shorter than two frames, and inference
        exceptions instead return a mapping containing ``error``.

    Notes:
        The ``gp`` mask, rather than the earlier coarse hint result, selects the
        evaluated parts. Its observed layout is interpreted as spine at index 0,
        hands through index 2, and lower body through index 4; lower body wins
        this precedence, then hands, then spine, with hands as the fallback.
    """
    name = pair["motion_id"]
    inter = pair["intersection"]            # [start, end]
    lower = pair["lower"]
    upper = pair["upper"]
    overlap = float(pair["overlap_ratio"])

    # Load the complete ground-truth motion before clipping protocol intervals.
    npy = MOTION_DIR / f"{name}.npy"
    if not npy.exists():
        return {"error": f"motion file not found: {npy}"}

    m16 = np.load(str(npy))                # (T, 52, 16)
    m12 = _motion16_to_motion12(m16)       # (T, 22, 12)
    T   = m12.shape[0]

    s, e = max(0, int(inter[0])), min(T, int(inter[1]))
    if e - s < 2:
        return {"error": f"intersection too short: [{s},{e}] T={T}"}

    seg = m12[s:e]                         # Shared half-open interval.

    lower_verb = lower["act"]
    upper_verb = upper["act"]
    lower_parts = _parts_hint_to_eval_parts(lower.get("gp_hint") or lower.get("gp", []))
    upper_parts = _parts_hint_to_eval_parts(upper.get("gp_hint") or upper.get("gp", []))

    # The stored gp mask is the final part selector used by the score below.
    lower_gp = lower.get("gp", [])
    upper_gp = upper.get("gp", [])

    def gp_to_eval_parts(gp):
        if len(gp) >= 5 and (gp[3] or gp[4]):
            return LOWER_PARTS
        if len(gp) >= 3 and gp[2]:
            return UPPER_HAND_PARTS
        if len(gp) >= 1 and gp[0]:
            return SPINE_PARTS
        return UPPER_HAND_PARTS

    lower_eval_parts = gp_to_eval_parts(lower_gp)
    upper_eval_parts = gp_to_eval_parts(upper_gp)

    # Retain each event's original interval for intersection-vs-original analysis.
    sl0 = max(0, int(lower["seg"][0]));  el0 = min(T, int(lower["seg"][1]))
    su0 = max(0, int(upper["seg"][0]));  eu0 = min(T, int(upper["seg"][1]))
    seg_lower_orig = m12[sl0:el0]
    seg_upper_orig = m12[su0:eu0]

    try:
        # Score the lower verb on the shared interval.
        score_lower  = _score_event(judge, lower_verb, seg, device=device)
        part6_lower  = _judge_part6_result(judge, lower_verb, seg, device=device)
        pm_lower     = _pm_from_part6(part6_lower, lower_eval_parts)
        judge_lower  = float(score_lower["focused_mean_prob"])

        # Score the lower verb on its original event interval.
        score_lower_orig = _score_event(judge, lower_verb, seg_lower_orig, device=device)
        part6_lower_orig = _judge_part6_result(judge, lower_verb, seg_lower_orig, device=device)
        pm_lower_orig    = _pm_from_part6(part6_lower_orig, lower_eval_parts)
        judge_lower_orig = float(score_lower_orig["focused_mean_prob"])

        # Score the upper verb on the shared interval.
        score_upper  = _score_event(judge, upper_verb, seg, device=device)
        part6_upper  = _judge_part6_result(judge, upper_verb, seg, device=device)
        pm_upper     = _pm_from_part6(part6_upper, upper_eval_parts)
        judge_upper  = float(score_upper["focused_mean_prob"])

        # Score the upper verb on its original event interval.
        score_upper_orig = _score_event(judge, upper_verb, seg_upper_orig, device=device)
        part6_upper_orig = _judge_part6_result(judge, upper_verb, seg_upper_orig, device=device)
        pm_upper_orig    = _pm_from_part6(part6_upper_orig, upper_eval_parts)
        judge_upper_orig = float(score_upper_orig["focused_mean_prob"])

    except Exception as exc:
        return {"error": str(exc)}

    # Equal weights are the fixed reference-score aggregation rule.
    quality_lower    = 0.5 * judge_lower + 0.5 * pm_lower
    quality_upper    = 0.5 * judge_upper + 0.5 * pm_upper
    parallel_quality = 0.5 * quality_lower + 0.5 * quality_upper
    parallel_score   = overlap * parallel_quality

    quality_lower_orig  = 0.5 * judge_lower_orig + 0.5 * pm_lower_orig
    quality_upper_orig  = 0.5 * judge_upper_orig + 0.5 * pm_upper_orig

    return {
        "intersection_used": [s, e],
        "intersection_len": e - s,
        "overlap_ratio": overlap,
        # Lower event on the shared interval.
        "lower_verb": lower_verb,
        "lower_seg_orig": [sl0, el0],
        "judge_lower": judge_lower,
        "pm_lower": pm_lower,
        "quality_lower": quality_lower,
        "part6_lower_mean": part6_lower["part6_mean_prob"],
        "judge_lower_topk010": float(score_lower["topk_010_prob"]),
        "judge_lower_topk005": float(score_lower["topk_005_prob"]),
        # Lower event on its original interval.
        "judge_lower_orig": judge_lower_orig,
        "pm_lower_orig": pm_lower_orig,
        "quality_lower_orig": quality_lower_orig,
        # Upper event on the shared interval.
        "upper_verb": upper_verb,
        "upper_seg_orig": [su0, eu0],
        "judge_upper": judge_upper,
        "pm_upper": pm_upper,
        "quality_upper": quality_upper,
        "part6_upper_mean": part6_upper["part6_mean_prob"],
        "judge_upper_topk010": float(score_upper["topk_010_prob"]),
        "judge_upper_topk005": float(score_upper["topk_005_prob"]),
        # Upper event on its original interval.
        "judge_upper_orig": judge_upper_orig,
        "pm_upper_orig": pm_upper_orig,
        "quality_upper_orig": quality_upper_orig,
        # Aggregate scores.
        "parallel_quality": parallel_quality,
        "parallel_score": parallel_score,
    }


def main():
    """Run ground-truth scoring and write the per-pair JSON report."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--sublib",     type=Path, default=DEFAULT_SUBLIB)
    parser.add_argument("--out",        type=Path, default=DEFAULT_OUT)
    parser.add_argument("--judge_cfg",  type=Path, default=DEFAULT_JUDGE_CFG)
    parser.add_argument("--judge_ckpt", type=Path, default=DEFAULT_JUDGE_CKPT)
    parser.add_argument("--device",     type=str,  default="cuda")
    parser.add_argument("--split",      type=str,  default="all",
                        help="all / train / val / test")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[eval_parallel] device={device}")

    # Resolve paths before changing cwd for the judge's legacy relative assets.
    args.sublib     = args.sublib.resolve()
    args.out        = args.out.resolve()
    args.judge_cfg  = args.judge_cfg.resolve()
    args.judge_ckpt = args.judge_ckpt.resolve()

    # The judge stack resolves ``HumanML3D/...`` relative to ``datasets``.
    os.chdir(str(ROOT / "datasets"))

    # Load the frozen judge used by the parallel-event protocol.
    print(f"[eval_parallel] loading judge from {args.judge_ckpt} ...")
    judge = _load_judge_for_guidance(
        device=device,
        judge_cfg_path=str(args.judge_cfg),
        judge_ckpt_path=str(args.judge_ckpt),
    )
    _refresh_judge_head_masks(judge)
    print("[eval_parallel] judge loaded.")

    # Load and optionally filter the pair sublibrary.
    data = json.load(open(args.sublib))
    pairs = data["pairs"]
    if args.split != "all":
        pairs = [p for p in pairs if p["split"] == args.split]
    print(f"[eval_parallel] {len(pairs)} pairs (split={args.split})")

    # Score pairs independently so failures remain visible in the output.
    results = []
    t0 = time.time()
    for idx, pair in enumerate(pairs):
        ev = eval_pair(judge, pair, device)
        record = {
            "id":          pair["id"],
            "motion_id":   pair["motion_id"],
            "split":       pair["split"],
            "lower_act":   pair["lower"]["act"],
            "upper_act":   pair["upper"]["act"],
            "intersection": pair["intersection"],
            "intersection_len": pair["intersection_len"],
            "overlap_ratio":    pair["overlap_ratio"],
            "parallel_caption": pair["parallel_caption"],
            "parallel_local_text": pair["parallel_local_text"],
            "eval": ev,
        }
        results.append(record)
        if (idx+1) % 20 == 0 or (idx+1) == len(pairs):
            elapsed = time.time() - t0
            print(f"  {idx+1}/{len(pairs)}  elapsed={elapsed:.1f}s")

    # Persist complete records before printing derived summaries.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"meta": data["meta"], "results": results}, f, indent=2)
    print(f"[eval_parallel] saved: {args.out}")

    # Summarize successful and failed records.
    ok = [r for r in results if r["eval"] and "error" not in r["eval"]]
    err = [r for r in results if not r["eval"] or "error" in r["eval"]]
    print(f"\nok: {len(ok)}, failed: {len(err)}")
    if err:
        for r in err[:5]:
            print(f"  ERROR [{r['motion_id']}]: {r['eval']}")

    if ok:
        def col(key):
            return [r["eval"][key] for r in ok]

        print(f"\n===== GT upper-bound score statistics (all {len(ok)} pairs) =====")
        print(f"\n  --- Intersection interval ---")
        for metric in ["judge_lower","pm_lower","quality_lower",
                       "judge_upper","pm_upper","quality_upper",
                       "parallel_quality","parallel_score"]:
            vals = col(metric)
            print(f"  {metric:22s}: mean={np.mean(vals):.4f}  "
                  f"median={np.median(vals):.4f}  "
                  f"min={np.min(vals):.4f}  max={np.max(vals):.4f}")
        print(f"\n  --- Original intervals (each verb's own range) ---")
        for metric in ["judge_lower_orig","pm_lower_orig","quality_lower_orig",
                       "judge_upper_orig","pm_upper_orig","quality_upper_orig"]:
            vals = col(metric)
            print(f"  {metric:22s}: mean={np.mean(vals):.4f}  "
                  f"median={np.median(vals):.4f}  "
                  f"min={np.min(vals):.4f}  max={np.max(vals):.4f}")
        # Compare shared-interval scores against each event's original interval.
        print(f"\n  --- Intersection vs original delta (positive = intersection higher) ---")
        dl = np.array(col("judge_lower")) - np.array(col("judge_lower_orig"))
        du = np.array(col("judge_upper")) - np.array(col("judge_upper_orig"))
        print(f"  judge_lower  inter-orig : mean={np.mean(dl):+.4f}  median={np.median(dl):+.4f}")
        print(f"  judge_upper  inter-orig : mean={np.mean(du):+.4f}  median={np.median(du):+.4f}")

        # Report dataset splits separately.
        for sp in ["train","val","test"]:
            sp_ok = [r for r in ok if r["split"]==sp]
            if not sp_ok: continue
            ps = [r["eval"]["parallel_score"] for r in sp_ok]
            ql = [r["eval"]["quality_lower"]  for r in sp_ok]
            qu = [r["eval"]["quality_upper"]  for r in sp_ok]
            print(f"\n[{sp}] {len(sp_ok)} pairs:  parallel_score={np.mean(ps):.4f} "
                  f"| quality_lower={np.mean(ql):.4f} | quality_upper={np.mean(qu):.4f}")

        # Report verb-pair groups with at least three examples.
        from collections import defaultdict
        by_pair = defaultdict(list)
        for r in ok:
            k = f"{r['lower_act']}+{r['upper_act']}"
            by_pair[k].append(r["eval"]["parallel_score"])
        print(f"\nparallel_score by verb pair (>=3 samples):")
        for k, vs in sorted(by_pair.items(), key=lambda x: -np.mean(x[1])):
            if len(vs) >= 3:
                print(f"  {k:20s}: n={len(vs):3d}  mean={np.mean(vs):.4f}")


if __name__ == "__main__":
    main()
