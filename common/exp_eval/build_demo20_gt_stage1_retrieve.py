#!/usr/bin/env python3
"""Retrieve candidate real-event fragments for demo20 stitched ground truth.

This first EXP3 construction stage samples candidates for each demo's lower and
upper verb, scores them with the action judge, and optionally ranks upper events
by the six-part match. It records candidates only; motion stitching is deferred
to later stages.

Inputs: ``CUSTOM_PAIRS`` from ``motionlab/gen_custom_parallel_demo.py``, raw30-v3
    train/validation/test event-cache JSON files, HumanML3D Motion12 source
    arrays, and the consolidated judge checkpoint.
Outputs: JSON with a ``summary`` and per-demo ``results``. Candidate records hold
    motion name, stored slice ``seg=[start,end]``, split, frame length, rounded
    unitless action score ``A``, and optional binary ``PM``.

Example:
    python common/exp_eval/build_demo20_gt_stage1_retrieve.py \
        --device cuda --topk 5
"""
from __future__ import annotations
import argparse, json, sys, ast
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent  # Repository root.
sys.path.insert(0, str(ROOT / "motionlab"))
sys.path.insert(0, str(ROOT / "common"))
sys.path.insert(0, str(ROOT / "datasets"))  # Compatibility aliases expose legacy imports.

from event_processing.trainfile.tools.eval_parallel_core import (
    load_judge, compute_P_upper,
)
from event_processing.trainfile.tools.build_judge_user_study_blockBC_candidate_scores import (
    _score_event, _judge_part6_result, _load_motion12,
)
_SM_DIRS = [ROOT / "datasets/HumanML3D/single_motion"]
_MOTION12_CACHE = {}
def _get_motion12(name, seg):
    """Load and slice a cached HumanML3D Motion12 sequence.

    Args:
        name: Motion identifier accepted by ``_load_motion12``.
        seg: Two stored endpoints used directly as a Python half-open slice.

    Returns:
        Motion12 view of shape ``[T_segment, 22, 12]`` in the loader's dtype and
        dataset motion units.
    """
    if name not in _MOTION12_CACHE:
        m12, _ = _load_motion12(name, _SM_DIRS)
        _MOTION12_CACHE[name] = m12
    full = _MOTION12_CACHE[name]
    return full[seg[0]:seg[1]]

CACHE_DIR = ROOT / "datasets/animation/newproj/motion_event_cache_raw30_v3"
JUDGE_CFG = ROOT / "common/configs/dis.yaml"
JUDGE_CKPT = ROOT / "common/judge_model/checkpoints/judge_stage2_consolidated.ckpt"
HAND_TO_TARGET = {"rhand": "rhand", "lhand": "lhand", "both": "both_hands"}

def _hand_from_text(t):
    """Infer the script's coarse hand target from English surface forms.

    Args:
        t: Upper-event text.

    Returns:
        ``rhand``, ``lhand``, ``both``, or ``None``. Generic plural words map to
        ``both`` only when no explicit side occurs; simultaneous explicit left
        and right mentions also map to ``both``.
    """
    t=t.lower()
    has_r="right hand" in t or "right arm" in t or "right fist" in t
    has_l="left hand" in t or "left arm" in t or "left fist" in t
    both="both" in t or "hands" in t or "arms" in t
    if both and not (has_r or has_l): return "both"
    if has_r and not has_l: return "rhand"
    if has_l and not has_r: return "lhand"
    if has_r and has_l: return "both"
    return None

def load_demo_pairs():
    """Parse the literal ``CUSTOM_PAIRS`` list from the demo generator.

    Returns:
        Demo mappings with ID, lower/upper verbs and text, parallel text,
        optional requested length, and inferred ``upper_hand``.

    Raises:
        OSError: If the generator source cannot be read.
        SyntaxError: If the extracted list is not a Python literal.
    """
    src = (ROOT / "motionlab/gen_custom_parallel_demo.py").read_text(encoding="utf-8", errors="replace")
    i = src.find("CUSTOM_PAIRS"); j = src.find("[", i)
    depth = 0
    for k in range(j, len(src)):
        if src[k] == "[": depth += 1
        elif src[k] == "]":
            depth -= 1
            if depth == 0:
                lst = src[j:k+1]; break
    tuples = ast.literal_eval(lst)
    out = []
    for t in tuples:
        # Tuple schema: ID, lower verb/text, upper verb/text, parallel text, length.
        out.append({"id": t[0], "lower_verb": t[1], "lower_text": t[2],
                    "upper_verb": t[3], "upper_text": t[4],
                    "parallel_text": t[5], "length": t[6] if len(t)>6 else None,
                    "upper_hand": _hand_from_text(t[4])})
    return out

def load_all_events(splits=("train", "val", "test")):
    """Index available raw30-v3 cache events by verb.

    Args:
        splits: Cache split names to inspect. Missing split files are skipped.

    Returns:
        Mapping from verb to ``(motion_name, seg, split)`` tuples. ``seg`` is
        copied as two stored frame endpoints and later used as a half-open slice.
        Records missing verb, motion name, or segment are omitted.
    """
    by_verb = defaultdict(list)
    for sp in splits:
        f = CACHE_DIR / ("motion_event_cache_%s.json" % sp)
        if not f.exists(): continue
        items = json.loads(f.read_text()).get("items", {})
        for ev in items.values():
            verb = ev.get("act", ""); name = ev.get("name", ""); seg = ev.get("seg", None)
            if not verb or not name or not seg: continue
            by_verb[verb].append((name, list(seg), sp))
    return by_verb

def main():
    """Score sampled candidates and write the stage-1 JSON artifact."""
    ap = argparse.ArgumentParser()
    # The default thesis workspace may need to be created or overridden.
    ap.add_argument("--out_json", default=str(ROOT / "datasets/thesis/demo20_gt_stage1.json"))
    ap.add_argument("--a_thr_lower", type=float, default=0.5)
    ap.add_argument("--a_thr_upper", type=float, default=0.5)
    ap.add_argument("--max_eval_per_verb", type=int, default=40)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--seg_len_lo", type=int, default=30)
    ap.add_argument("--seg_len_hi", type=int, default=196)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--only_demos", default="", help="Comma-separated demo ids; empty = all demos")
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    print("[stage1] device=%s" % device, flush=True)
    demos = load_demo_pairs()
    if args.only_demos:
        keep = set(args.only_demos.split(","))
        demos = [d for d in demos if d["id"] in keep]
    print("[stage1] demos=%d" % len(demos), flush=True)
    by_verb = load_all_events()
    print("[stage1] verbs=%d walk=%d" % (len(by_verb), len(by_verb.get("walk", []))), flush=True)
    judge = load_judge(JUDGE_CFG, JUDGE_CKPT, device)
    print("[stage1] judge loaded", flush=True)
    rng = np.random.default_rng(args.seed)

    def eval_candidates(verb, want_pm=False, target_key=None):
        """Sample, score, rank, and truncate one verb's candidate pool.

        Args:
            verb: Event-cache verb to retrieve.
            want_pm: Whether to compute binary part match for each candidate.
            target_key: Part target passed to ``compute_P_upper`` when enabled.

        Returns:
            Mapping with source-pool count, evaluated count when available, and
            at most ``topk`` candidate records. Sampling is seeded and capped at
            ``max_eval_per_verb``; only stored lengths in the inclusive filter
            ``[seg_len_lo, seg_len_hi]`` are scored. Rankings use ``A`` alone or
            lexicographic ``(PM, A)`` when part matching is requested.
        """
        cands = by_verb.get(verb, [])
        if not cands:
            return {"verb": verb, "n_cand": 0, "picked": [], "note": "OOV/no candidate"}
        idx = np.arange(len(cands)); rng.shuffle(idx); idx = idx[:args.max_eval_per_verb]
        scored = []
        for ii in idx:
            name, seg, sp = cands[ii]
            length = int(seg[1] - seg[0])
            if not (args.seg_len_lo <= length <= args.seg_len_hi): continue
            try:
                m12 = _get_motion12(name, seg)
            except Exception:
                continue
            a = float(_score_event(judge, verb, m12, device=device).get("topk_010_prob", 0.0))
            rec = {"name": name, "seg": seg, "split": sp, "A": round(a, 4), "length": length}
            if want_pm and target_key is not None:
                try:
                    p6 = _judge_part6_result(judge, verb, m12, device=device).get("part6_mean_prob", {})
                    rec["PM"] = int(compute_P_upper(p6, target_key))
                except Exception: rec["PM"] = 0
            scored.append(rec)
        scored.sort(key=lambda x: (x.get("PM", 0), x["A"]) if want_pm else x["A"], reverse=True)
        return {"verb": verb, "n_cand": len(cands), "n_eval": len(scored), "picked": scored[:args.topk]}

    results = []
    for d in sorted(demos, key=lambda x: x["id"]):
        lo = eval_candidates(d["lower_verb"], False)
        tk = HAND_TO_TARGET.get(d.get("upper_hand", ""), None)
        up = eval_candidates(d["upper_verb"], True, tk)
        lo_ok = bool(lo["picked"]) and lo["picked"][0]["A"] >= args.a_thr_lower
        up_ok = bool(up["picked"]) and up["picked"][0]["A"] >= args.a_thr_upper and (tk is None or up["picked"][0].get("PM", 0) == 1)
        results.append({"id": d["id"], "lower_verb": d["lower_verb"], "upper_verb": d["upper_verb"],
                        "upper_hand": d.get("upper_hand"), "lower_ok": lo_ok, "upper_ok": up_ok,
                        "both_ok": bool(lo_ok and up_ok), "lower": lo, "upper": up})
        bl = lo["picked"][0]["A"] if lo["picked"] else None
        bu = up["picked"][0]["A"] if up["picked"] else None
        print("[%s] L=%s(A=%s) U=%s(A=%s,tk=%s) both_ok=%s" % (d["id"], d["lower_verb"], bl, d["upper_verb"], bu, tk, lo_ok and up_ok), flush=True)

    n = sum(1 for r in results if r["both_ok"])
    out = {"summary": {"n_demos": len(results), "n_both_ok": n,
                       "failed": [r["id"] for r in results if not r["both_ok"]]},
           "results": results}
    Path(args.out_json).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("\n[stage1] both_ok %d/%d saved -> %s" % (n, len(results), args.out_json), flush=True)

if __name__ == "__main__":
    main()
