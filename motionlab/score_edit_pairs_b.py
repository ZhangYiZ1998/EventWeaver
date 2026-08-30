#!/usr/bin/env python3
"""Score ground-truth replacement events used to construct EXP4 edit pairs.

This preprocessing/diagnostic entry point loads each B event from an edit-pairs
JSON, crops ``motion16`` as the Python half-open interval ``seg_b[0]:seg_b[1]``,
and computes the judge's ``topk_010_prob`` action-consistency score. It also
applies the production part-match eligibility and laterality rules:

* single hand: ``argmax(part6_mean) == target``;
* kick: binary leg-laterality head;
* hop/jump: regression laterality head (left ``s <= 0.20``, right ``s >= 0.80``);
* bilateral limbs: each target peak is at least 0.30 and exceeds every
  non-target peak.

The fixed part order is ``[spine,lhand,rhand,lleg,rleg,root]``. Inputs are a
JSON list whose records provide ``verb_b``, ``dst_motion_id``, ``seg_b``,
``local_text_b``, and optional ``part_match_b``, plus float32-compatible source
motions ``[T,52,16]`` and judge/laterality checkpoints. Motions are normally 20
FPS. Output is a JSON list with source identifiers, ``ec_score``, PM target,
method/pass/detail, and an error field; stdout additionally reports histograms
and threshold survival counts. At least one valid clip is currently required,
otherwise summary reductions fail before the diagnostic JSON is written.

Example:
    python motionlab/score_edit_pairs_b.py \
        --pairs datasets/thesis/edit_workspace/edit_pairs_v4.json \
        --out datasets/thesis/edit_workspace/edit_pairs_v4_b_scores.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

_ROOT     = Path(__file__).resolve().parent.parent
_DATASETS = _ROOT / "datasets"
sys.path.insert(0, str(_DATASETS))
# The judge resolves HumanML3D paths relative to datasets/, so change cwd here.
os.chdir(str(_DATASETS))

os.environ.setdefault("NEWPROJ_HUMAN3D_MEAN_PATH",
                      str(_DATASETS / "HumanML3D/mean_new.npy"))
os.environ.setdefault("NEWPROJ_HUMAN3D_STD_PATH",
                      str(_DATASETS / "HumanML3D/std_new.npy"))
os.environ.setdefault("NEWPROJ_HUMAN3D_MOTION12D_PATH",
                      str(_DATASETS / "HumanML3D/single_motionnew"))

import torch
DEVICE = torch.device("cpu")

import newproj.trainfile.tools.eval_parallel_core as _core
from newproj.trainfile.tools.eval_parallel_core import (
    load_judge,
    _ensure_judge_helpers,
)
from newproj.trainfile.tools.leg_laterality_official_standard import (
    OfficialLegLateralityStandard,
    OFFICIAL_LEG_VERBS,   # {'kick', 'hop', 'jump'}
)

# Part-match triggering mirrors the edit-pair construction protocol.

from common.part_assign import phrase2part, verb2parts

PART6_NAMES = ["spine", "lhand", "rhand", "lleg", "rleg", "root"]
_SKIP = {"left ", "right ", "back"}
_PHRASE_ITEMS = sorted(
    [(str(k).lower(), [int(v) for v in val])
     for k, val in phrase2part.items()
     if str(k).lower() not in _SKIP],
    key=lambda kv: (-len(kv[0]), kv[0]),
)
BILATERAL = [
    (re.compile(r'\b(?:both\s+hands?|both\s+arms?|(?:left and right|right and left)\s+(?:hands?|arms?))\b'), 'both_hands'),
    (re.compile(r'\b(?:both\s+feet|both\s+foot|both\s+legs?|(?:left and right|right and left)\s+(?:feet|foot|legs?))\b'), 'both_legs'),
]
# Hand-verb allowlist shared with the limb-verb filter.
HAND_WHITE = {"wave","throw","punch","pick","grab","catch","reach","wipe","rub",
              "wash","drink","point","hit","twist","bring","drop","move","place",
              "push","put","raise","take","hold","stretch","swing","touch"}
HAND_BLACK = {"lower","cross","balance","use","open","dance","climb"}
# Leg PM is supported only for the three official laterality verbs.
LEG_PM_VERBS = set(OFFICIAL_LEG_VERBS)   # {'kick', 'hop', 'jump'}


def _phrase_matches(local_text: str):
    blob = f" {str(local_text or '').strip().lower()} "
    kept = []
    for phrase, mask7 in _PHRASE_ITEMS:
        if phrase in blob:
            if any(phrase in str(item["phrase"]) for item in kept): continue
            kept.append({"phrase": phrase, "mask7": list(mask7)})
    return kept


def _extended_target(local_text: str) -> Optional[str]:
    """Infer one unilateral/bilateral limb target from concrete text phrases.

    Returns:
        One of ``lhand``, ``rhand``, ``lleg``, ``rleg``, ``both_hands``, or
        ``both_legs``; ``None`` when phrases do not resolve to exactly one
        supported target.
    """
    matches = _phrase_matches(local_text)
    if not matches: return None
    text = str(local_text or "").lower()
    for pat, tk in BILATERAL:
        if pat.search(text): return tk
    union = [0] * 7
    for m in matches:
        for i, v in enumerate(m["mask7"]):
            if int(v): union[i] = 1
    active = [PART6_NAMES[i] for i in range(6) if union[i]]
    if len(active) == 1 and active[0] in {"lhand", "rhand", "lleg", "rleg"}:
        return active[0]
    return None


def _part_compat(verb: str, tk: str) -> bool:
    gp = list(verb2parts.get(str(verb), []))
    if tk in {"lhand", "rhand", "both_hands"}: return bool(len(gp) > 1 and int(gp[1]))
    if tk in {"lleg", "rleg", "both_legs"}:   return bool(len(gp) > 2 and int(gp[2]))
    return False


def get_pm_target_key(verb: str, local_text: str) -> Optional[str]:
    """Resolve the production part-match target for an edit caption.

    Args:
        verb: Canonical target verb.
        local_text: Local B-event caption used for explicit limb phrases.

    Returns:
        A supported target key or ``None`` when PM should not run. Hand targets
        must pass the verb allow/deny lists and the verb-part mask; leg targets
        are restricted to ``kick``, ``hop``, and ``jump`` and must also pass the
        verb-part mask.
    """
    tk = _extended_target(local_text)
    if not tk: return None
    # Validate hand targets against both semantic part and verb rules.
    if tk in {"lhand", "rhand", "both_hands"}:
        if not _part_compat(verb, tk): return None
        if not ((verb in HAND_WHITE) and (verb not in HAND_BLACK)): return None
        return tk
    # Leg targets are restricted to the three officially supported verbs.
    if tk in {"lleg", "rleg", "both_legs"}:
        if verb not in LEG_PM_VERBS: return None
        if not _part_compat(verb, tk): return None
        return tk
    return None


# GT clip loading.

MOTION_DIR = _DATASETS / "HumanML3D/single_motionnew"


def load_motion12_clip(motion_id: str, seg: list) -> Optional[np.ndarray]:
    """Load an edit target as the judge's motion12 tensor.

    Args:
        motion_id: Source-motion filename stem under ``MOTION_DIR``.
        seg: Two frame indices interpreted as ``[start,end)``; end is clipped to
            the available source length.

    Returns:
        Float32 array ``[T,22,12]`` for clips of at least five frames, otherwise
        ``None`` when the file is missing or the clipped interval is too short.
    """
    path = MOTION_DIR / f"{motion_id}.npy"
    if not path.exists():
        return None
    arr = np.load(str(path)).astype("float32")   # (T, 52, 16)
    s, e = int(seg[0]), min(int(seg[1]), arr.shape[0])
    if e - s < 5:
        return None
    return arr[s:e, :22, :12]                     # (T, 22, 12)


# Scoring pipeline.

def main():
    """Score every B clip and write per-pair JSON plus aggregate stdout reports.

    Raises:
        ValueError: If no pair yields a valid clip, because the current report
            computes ``min``/``max`` on the empty EC-score array before writing.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="datasets/thesis/edit_workspace/edit_pairs_v4.json")
    ap.add_argument("--out",   default="datasets/thesis/edit_workspace/edit_pairs_v4_b_scores.json")
    args = ap.parse_args()

    pairs_path = Path(args.pairs)
    if not pairs_path.is_absolute():
        pairs_path = (_ROOT / args.pairs).resolve()
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = (_ROOT / args.out).resolve()

    pairs = json.loads(pairs_path.read_text())
    print(f"[score] loaded {len(pairs)} pairs")

    # Load the shared action/part judge and its preprocessing helpers.
    print("[score] loading judge model (CPU) ...")
    t0 = time.time()
    _ensure_judge_helpers()
    judge = load_judge(
        judge_cfg  = _DATASETS / "configs/dis.yaml",
        judge_ckpt = _DATASETS / "checkpoints/actdis/stage2_joint/stage2_consolidated.ckpt",
        device     = DEVICE,
    )
    _score_event        = _core._score_event
    _judge_part6_result = _core._judge_part6_result
    print(f"[score] judge loaded in {time.time()-t0:.1f}s")

    # Load the binary and regression leg-laterality heads.
    print("[score] loading dedicated leg-laterality heads ...")
    leg_std = OfficialLegLateralityStandard(
        binary_head_ckpt      = _DATASETS / "checkpoints/actdis/leg_laterality_head_v1/leg_laterality_heads.pt",
        regression_head_ckpt  = _DATASETS / "checkpoints/actdis/leg_laterality_regression_head_v1_group_eventkey/single_leg_head.pt",
        judge_cfg             = _DATASETS / "configs/dis.yaml",
        judge_ckpt            = _DATASETS / "checkpoints/actdis/stage2_joint/stage2_consolidated.ckpt",
        device                = DEVICE,
    )
    print(f"[score] leg-laterality heads loaded in {time.time()-t0:.1f}s")

    # Score each edit pair independently.
    results = []
    t_start = time.time()

    for i, pair in enumerate(pairs):
        verb_b     = pair["verb_b"]
        motion_id  = pair["dst_motion_id"]
        seg_b      = pair["seg_b"]
        local_text = pair["local_text_b"]
        pm_label   = pair.get("part_match_b", False)

        clip = load_motion12_clip(motion_id, seg_b)
        if clip is None:
            results.append({
                "pair_idx": i, "verb_b": verb_b,
                "motion_id": motion_id, "seg_b": seg_b,
                "local_text_b": local_text,
                "ec_score": None,
                "pm_label": pm_label,
                "pm_target_key": None,
                "pm_method": None,
                "pm_pass": None,
                "pm_detail": {},
                "error": "no_clip",
            })
            print(f"  [{i+1:3d}/{len(pairs)}] {verb_b:12s} NO CLIP")
            continue

        # Action-consistency score for the B-event verb.
        ec_res   = _score_event(judge, verb_b, clip, device=DEVICE)
        ec_score = float(ec_res.get("topk_010_prob", 0.0))

        # Part match
        pm_target_key = get_pm_target_key(verb_b, local_text)
        pm_method = pm_pass = None
        pm_detail = {}

        if pm_target_key is not None:
            group = (
                "single_hand"  if pm_target_key in {"lhand", "rhand"} else
                "both_hands"   if pm_target_key == "both_hands"        else
                "single_leg"   if pm_target_key in {"lleg", "rleg"}    else
                "both_legs"
            )

            if group in {"single_hand", "both_hands", "both_legs"}:
                body = _judge_part6_result(judge, verb_b, clip, device=DEVICE)

                if group == "single_hand":
                    # loose_mean: the part6 mean-probability argmax equals the target part
                    pred_mean = str(body.get("pred_part6_by_mean", ""))
                    pm_pass   = (pred_mean == pm_target_key)
                    pm_method = "single_hand_loose_mean"
                    pm_detail = {
                        "pred_mean": pred_mean,
                        "target":    pm_target_key,
                        "part6_mean_prob": body.get("part6_mean_prob", {}),
                    }

                else:
                    # bilateral_strict_peak: min(target_peaks) >= 0.30 AND > max(non_target_peaks)
                    peak = body.get("part6_peak_prob", {})
                    target_parts = (["lhand", "rhand"] if group == "both_hands"
                                    else ["lleg", "rleg"])
                    other_parts  = [p for p in PART6_NAMES if p not in target_parts]
                    pair_peak_min   = min(float(peak.get(p, 0)) for p in target_parts)
                    other_peak_max  = max(float(peak.get(p, 0)) for p in other_parts)
                    pm_pass   = bool(pair_peak_min >= 0.30 and pair_peak_min > other_peak_max)
                    pm_method = "bilateral_strict_peak"
                    pm_detail = {
                        "pair_peak_min":  pair_peak_min,
                        "other_peak_max": other_peak_max,
                        "part6_peak_prob": peak,
                    }

            elif group == "single_leg" and verb_b in LEG_PM_VERBS:
                # The specialized head is defined only for kick/hop/jump.
                leg_rec = leg_std.predict(clip, verb_b, pm_target_key)
                pm_pass   = bool(leg_rec.get("match"))
                pm_method = "leg_laterality_head"
                pm_detail = {k: v for k, v in leg_rec.items() if k != "match"}

            else:
                # This branch is unreachable under the eligibility filter above.
                pm_method = "unsupported"
                pm_pass   = None

        elapsed = time.time() - t_start
        eta     = elapsed / (i + 1) * (len(pairs) - i - 1)
        pm_info = (f"  pm={pm_target_key}/{pm_method} pass={pm_pass}"
                   if pm_target_key else "")
        print(f"  [{i+1:3d}/{len(pairs)}] {verb_b:12s} EC={ec_score:.3f}{pm_info}  ETA={eta:.0f}s",
              flush=True)

        results.append({
            "pair_idx":      i,
            "verb_b":        verb_b,
            "motion_id":     motion_id,
            "seg_b":         seg_b,
            "local_text_b":  local_text,
            "ec_score":      ec_score,
            "pm_label":      pm_label,
            "pm_target_key": pm_target_key,
            "pm_method":     pm_method,
            "pm_pass":       pm_pass,
            "pm_detail":     pm_detail,
            "error":         None,
        })

    print(f"\n[score] done, total time {time.time()-t_start:.1f}s")

    # Aggregate diagnostic report.
    valid = [r for r in results if r["ec_score"] is not None]
    ec    = np.array([r["ec_score"] for r in valid])

    print(f"\n{'='*60}")
    print(f"EC score distribution ({len(valid)} entries)")
    print(f"  min={ec.min():.3f}  max={ec.max():.3f}  "
          f"mean={ec.mean():.3f}  median={float(np.median(ec)):.3f}")
    print()

    # PM candidates are exactly records with a resolved target key.
    pm_cands = [r for r in valid if r["pm_target_key"] is not None]
    print(f"Part-match candidates (official rules): {len(pm_cands)}  "
          f"(hands={sum(r['pm_target_key'] in {'lhand','rhand'} for r in pm_cands)}, "
          f"legs={sum(r['pm_target_key'] in {'lleg','rleg'} for r in pm_cands)})")
    print()

    print("Threshold sweep (entries surviving EC >= thr, with pm_pass counts):")
    for thr in [0.30, 0.35, 0.40, 0.45, 0.50]:
        surv   = [r for r in valid if r["ec_score"] >= thr]
        pm_s   = [r for r in surv  if r["pm_target_key"] is not None]
        pm_ok  = [r for r in pm_s  if r["pm_pass"]]
        print(f"  EC >= {thr:.2f}: {len(surv):3d}/{len(valid)} survive | "
              f"pm_cand={len(pm_s)}, pm_pass={len(pm_ok)}")

    print()
    print("EC histogram:")
    for lo in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        cnt = int(((ec >= lo) & (ec < lo + 0.1)).sum())
        print(f"  [{lo:.1f},{lo+0.1:.1f}): {cnt:3d}  " + "#" * cnt)

    from collections import defaultdict
    vb_ec  = defaultdict(list)
    vb_pm  = defaultdict(lambda: {"cand": 0, "pass": 0})
    for r in valid:
        vb_ec[r["verb_b"]].append(r["ec_score"])
        if r["pm_target_key"] is not None:
            vb_pm[r["verb_b"]]["cand"] += 1
            if r["pm_pass"]: vb_pm[r["verb_b"]]["pass"] += 1

    print()
    print(f"{'verb_b':14s} {'n':>3} {'mean EC':>8} {'min EC':>8} {'pm_cand':>8} {'pm_pass':>8} {'method':>25}")
    for v, scores in sorted(vb_ec.items(), key=lambda x: -np.mean(x[1])):
        s  = np.array(scores)
        pc = vb_pm[v]["cand"]
        pp = vb_pm[v]["pass"]
        # method
        methods = {r["pm_method"] for r in valid if r["verb_b"] == v and r["pm_method"]}
        mstr = "/".join(sorted(methods)) if methods else "—"
        print(f"{v:14s} {len(s):3d} {s.mean():8.3f} {s.min():8.3f} "
              + (f"{pc:8d} {pp:8d}" if pc else f"{'—':>8} {'—':>8}")
              + f" {mstr:>25}")

    # Persist the per-pair records after printing aggregate diagnostics.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"\n[score] results written to: {out_path}")


if __name__ == "__main__":
    main()
