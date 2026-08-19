#!/usr/bin/env python3
"""Pair real-event fragments for demo20 stitched ground truth.

This EXP3 construction stage builds an exact ``upper_verb + semantic_part``
pool and a verb-only lower pool. A passing upper candidate anchors the desired
length; lower candidates within the configured tolerance are scored, and the
pair with maximal rounded-upper-plus-raw-lower action score is retained.

Inputs: ``CUSTOM_PAIRS`` from ``motionlab/gen_custom_parallel_demo.py``, semantic
    part cache JSON files for train/validation/test, HumanML3D Motion12 arrays,
    and the consolidated judge checkpoint.
Outputs: JSON with ``summary``, selected ``params``, and per-demo ``results``.
    A successful ``best`` record contains its rounded score sum and upper/lower
    records with motion name, stored slice endpoints, rounded unitless ``A``, and
    length in frames.

Notes:
    ``load_demos`` currently reads an uppercase ``MotionLab`` path. On a
    case-sensitive checkout containing only ``motionlab``, the entry point raises
    ``FileNotFoundError`` before candidate pairing; this path requires a separate
    implementation fix.

Example:
    python common/exp_eval/build_demo20_gt_stage2_pair.py \
        --a_thr 0.5 --tol 10 --device cuda
"""
import json, sys, argparse, time
from pathlib import Path
from collections import defaultdict
import numpy as np, torch

ROOT = Path(__file__).resolve().parent.parent.parent  # Repository root.
sys.path.insert(0, str(ROOT / "motionlab"))
sys.path.insert(0, str(ROOT / "common"))
sys.path.insert(0, str(ROOT / "datasets"))  # Compatibility aliases expose legacy imports.
from event_processing.trainfile.tools.eval_parallel_core import load_judge
from event_processing.trainfile.tools.build_judge_user_study_blockBC_candidate_scores import _score_event, _load_motion12
from event_processing.trainfile.tools.export_judge_partmatch_fulltest_events import _extended_target_from_local_text as parse_part

CACHE = ROOT / "datasets/animation/newproj/motion_event_cache_raw30_v3"
JUDGE_CFG = ROOT / "common/configs/dis.yaml"
JUDGE_CKPT = ROOT / "common/judge_model/checkpoints/judge_stage2_consolidated.ckpt"
SM_DIRS = [ROOT / "datasets/HumanML3D/single_motion"]

# These side-unspecified plural descriptions are fixed as bilateral targets.
FORCE_PART = {"03_jog_swing": "both_hands", "07_walk_clap": "both_hands"}

_M12 = {}
def get_m12(name, seg):
    """Load and slice a cached HumanML3D Motion12 sequence.

    Args:
        name: Motion identifier accepted by ``_load_motion12``.
        seg: Two stored endpoints used directly as a Python half-open slice.

    Returns:
        Motion12 view of shape ``[T_segment, 22, 12]`` in the loader's dtype and
        dataset motion units.
    """
    if name not in _M12:
        m, _ = _load_motion12(name, SM_DIRS); _M12[name] = m
    return _M12[name][seg[0]:seg[1]]

def load_demos():
    """Parse demo definitions and their upper semantic-part targets.

    Returns:
        Demo mappings containing ID, lower/upper verbs, upper text, parsed
        ``upper_part``, and optional requested length.

    Raises:
        OSError: If the uppercase ``MotionLab`` generator path cannot be read;
            this occurs in a case-sensitive checkout containing only
            ``motionlab``.
        SyntaxError: If its extracted ``CUSTOM_PAIRS`` value is not literal data.
    """
    src = (ROOT / "MotionLab/gen_custom_parallel_demo.py").read_text(encoding="utf-8", errors="replace")
    i = src.find("CUSTOM_PAIRS"); j = src.find("[", i); d = 0
    for k in range(j, len(src)):
        if src[k] == "[": d += 1
        elif src[k] == "]":
            d -= 1
            if d == 0: lst = src[j:k+1]; break
    import ast
    out = []
    for t in ast.literal_eval(lst):
        # Tuple schema: ID, lower verb/text, upper verb/text, parallel text, length.
        r = parse_part(t[4]); tk = r.get("target_key") if isinstance(r, dict) else r
        out.append({"id": t[0], "lower_verb": t[1], "upper_verb": t[3],
                    "upper_text": t[4], "upper_part": tk, "length": t[6] if len(t) > 6 else None})
    return out

def load_pools():
    """Load full-library semantic-part candidate pools by verb.

    Returns:
        Mapping from verb to ``(motion_name, seg, semantic_part)`` tuples across
        train, validation, and test caches. ``seg`` is copied as stored endpoints
        and later used directly as a half-open Python slice. Incomplete records
        are skipped.

    Raises:
        OSError: If any required semantic-part cache cannot be read.
        KeyError: If a cache lacks its top-level ``items`` mapping.
    """
    by_v = defaultdict(list)
    for sp in ["train", "val", "test"]:
        f = CACHE / ("motion_event_cache_%s_sempart.json" % sp)
        items = json.loads(f.read_text())["items"]
        for ev in items.values():
            v = ev.get("act", ""); name = ev.get("name", ""); seg = ev.get("seg")
            if not v or not name or not seg: continue
            by_v[v].append((name, list(seg), ev.get("semantic_part")))
    return by_v

def main():
    """Select the best compatible fragment pair for each demo and write JSON."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_json", default=str(ROOT / "datasets/thesis/experiments/demo20_gt_stage2_pairs.json"))
    ap.add_argument("--a_thr", type=float, default=0.5)
    ap.add_argument("--tol", type=int, default=10)
    ap.add_argument("--max_upper_eval", type=int, default=60, help="Max upper candidates scored per demo")
    ap.add_argument("--max_lower_eval", type=int, default=60, help="Max lower candidates scored per upper candidate")
    ap.add_argument("--seg_len_lo", type=int, default=30)
    ap.add_argument("--seg_len_hi", type=int, default=196)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only", default="")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = args.device if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(args.seed)
    print("[s2] device=%s" % dev, flush=True)

    demos = load_demos()
    if args.only:
        keep = set(args.only.split(",")); demos = [d for d in demos if d["id"] in keep]
    by_v = load_pools()
    print("[s2] demos=%d pools_loaded verbs=%d" % (len(demos), len(by_v)), flush=True)
    judge = load_judge(JUDGE_CFG, JUDGE_CKPT, dev)
    print("[s2] judge loaded", flush=True)

    def a_score(verb, name, seg):
        try:
            m12 = get_m12(name, seg)
            return float(_score_event(judge, verb, m12, device=dev).get("topk_010_prob", 0.0))
        except Exception:
            return None

    results = []
    for d in demos:
        did = d["id"]; uverb = d["upper_verb"]; lverb = d["lower_verb"]
        upart = FORCE_PART.get(did, d["upper_part"])
        # Exact part matching keeps bilateral examples distinct from either side.
        upool = [(n, s) for (n, s, p) in by_v.get(uverb, [])
                 if p == upart and args.seg_len_lo <= (s[1]-s[0]) <= args.seg_len_hi]
        lpool_all = [(n, s) for (n, s, p) in by_v.get(lverb, [])
                     if args.seg_len_lo <= (s[1]-s[0]) <= args.seg_len_hi]
        # Seeded caps bound judge cost without changing the eligibility rules.
        ui = np.arange(len(upool)); rng.shuffle(ui); ui = ui[:args.max_upper_eval]
        upper_scored = []
        for idx in ui:
            n, s = upool[idx]; a = a_score(uverb, n, s)
            if a is not None and a >= args.a_thr:
                upper_scored.append({"name": n, "seg": s, "A": round(a, 4), "length": s[1]-s[0]})
        # Similar lengths are required because stage 3 truncates before stitching.
        best = None
        # Filter the lower pool around each upper anchor before seeded sampling.
        for us in upper_scored:
            Lu = us["length"]
            cand = [(n, s) for (n, s) in lpool_all if abs((s[1]-s[0]) - Lu) <= args.tol]
            if not cand: continue
            li = np.arange(len(cand)); rng.shuffle(li); li = li[:args.max_lower_eval]
            for idx in li:
                n, s = cand[idx]; a = a_score(lverb, n, s)
                if a is not None and a >= args.a_thr:
                    tot = us["A"] + a
                    if best is None or tot > best["sum"]:
                        best = {"sum": round(tot, 4),
                                "upper": us,
                                "lower": {"name": n, "seg": s, "A": round(a, 4), "length": s[1]-s[0]}}
        ok = best is not None
        results.append({"id": did, "upper_verb": uverb, "upper_part": upart, "lower_verb": lverb,
                        "n_upper_pool": len(upool), "n_lower_pool": len(lpool_all),
                        "n_upper_ok": len(upper_scored), "matched": ok, "best": best})
        if ok:
            print("[%s] OK sum=%.3f U=%s(A=%.3f,len=%d) L=%s(A=%.3f,len=%d)" % (
                did, best["sum"], best["upper"]["name"], best["upper"]["A"], best["upper"]["length"],
                best["lower"]["name"], best["lower"]["A"], best["lower"]["length"]), flush=True)
        else:
            print("[%s] NO_MATCH upool=%d upper_ok=%d lpool=%d" % (did, len(upool), len(upper_scored), len(lpool_all)), flush=True)

    n_ok = sum(1 for r in results if r["matched"])
    out = {"summary": {"n_demos": len(results), "n_matched": n_ok,
                       "failed": [r["id"] for r in results if not r["matched"]]},
           "params": {"a_thr": args.a_thr, "tol": args.tol}, "results": results}
    Path(args.out_json).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("\n[s2] matched %d/%d saved -> %s" % (n_ok, len(results), args.out_json), flush=True)

if __name__ == "__main__":
    main()
