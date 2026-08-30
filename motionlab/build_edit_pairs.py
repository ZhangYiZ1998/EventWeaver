#!/usr/bin/env python3
"""
Build the EXP4 replacement-pair JSON from A slots and a B event pool.

A slots: multi-event test samples in ``edit_experiment_event_doc.json``.
B slots: the larger test+validation ``motion_event_cache`` pool.

A-slot filters:
  1. ``end-start >= min_seg_a`` (40 frames by default).
  2. ``local_text_a`` has 2--9 tokens.
  3. A covers at most ``max_seg_a_ratio`` of the source (0.70 by default), which
     removes likely parallel events misidentified as sequential multi-events.
  4. At least one of ``has_pre`` or ``has_post`` preserves boundary context.

B-slot filters:
  5. ``end-start`` is within ``[min_seg_b,max_seg_b]`` (40--100 by default).
  6. ``verb_b`` is not in ``BORING_VERBS``.
  7. ``local_text_b`` has 2--9 tokens.
  8. The motion ID does not start with ``M`` (mirrored data).

Pairing rules:
  9. verb_a != verb_b
  10. src_motion_id != dst_motion_id
  11. Upper-only and lower-only categories are not interchanged.
  12. Each ``verb_b`` occurs at most ``max_per_verb_b`` times.
  13. Prefer ``part_match_b=True`` until the target ratio (0.40 by default) is
      approached; the ratio is not guaranteed when the pool is insufficient.

Inputs:
  A JSON object with ``samples`` and nested slot records; cache JSON files with
  an ``items`` mapping; and, for judge filtering, raw motion16 ``[T,J,>=12]``.
  Segment pairs are consumed as Python half-open ``[start,end)`` bounds.

Outputs:
  A JSON list whose records contain source/destination IDs, captions, A/B verbs
  and segments, context flags, broad part categories, cache metadata, and
  ``part_match_b``.

Example (without judge filtering):
  python motionlab/build_edit_pairs.py \\
    --out datasets/thesis/edit_workspace/edit_pairs_v4.json \\
    --n-target 120

Example (with the slower judge filter):
  python motionlab/build_edit_pairs.py \\
    --out datasets/thesis/edit_workspace/edit_pairs_v4.json \\
    --judge-filter --judge-ec-threshold 0.40
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import os
from collections import Counter, defaultdict
from pathlib import Path
import random

# -- Path defaults -------------------------------------------------------------
_ROOT = Path(__file__).resolve().parent.parent   # repo root
_DATASETS = _ROOT / "datasets"

DOC_DEFAULT         = _DATASETS / "thesis/edit_workspace/edit_experiment_event_doc.json"
CACHE_DIR_DEFAULT   = _DATASETS / "animation/newproj/motion_event_cache_semantic_v1"
OUT_DEFAULT         = _DATASETS / "thesis/edit_workspace/edit_pairs_v4.json"
MOTION_DIR_DEFAULT  = _DATASETS / "HumanML3D/single_motionnew"

# -- Verb sets -----------------------------------------------------------------
BORING_VERBS = {
    "stand", "step", "pace", "look", "hold", "balance",
    "come", "use", "place", "put", "stop", "move",
}

PRIORITY_VERBS = {
    "jump", "run", "kick", "punch", "spin", "dance", "throw",
    "bend", "crouch", "hop", "fall", "wave", "swing", "dodge",
    "crawl", "climb", "squat", "bow", "roll", "lift", "catch",
    "sit", "lean", "stretch", "pour", "pick",
}

COMPAT = {
    ("upper", "upper"): True,
    ("lower", "lower"): True,
    ("whole", "upper"): True,
    ("whole", "lower"): True,
    ("whole", "whole"): True,
    ("upper", "whole"): True,
    ("lower", "whole"): True,
    ("upper", "lower"): False,
    ("lower", "upper"): False,
}


def text_word_count(s: str) -> int:
    return len(re.findall(r"[A-Za-z0-9']+", s))


def parts_to_cat(parts: list[str]) -> str:
    """Collapse an event-document ``parts_hint`` list to upper/lower/whole."""
    UPPER = {"spine", "right_arm", "left_arm", "head"}
    LOWER = {"lower", "right_leg", "left_leg"}
    ps = set(parts)
    has_upper = bool(ps & UPPER)
    has_lower = bool(ps & LOWER)
    if has_upper and has_lower: return "whole"
    if has_upper: return "upper"
    if has_lower: return "lower"
    return "whole"


def gp_to_cat(gp: list) -> str:
    """Collapse an event-cache part mask to upper/lower/whole.

    ``gp`` uses ``[spine,lhand,rhand,lleg,rleg,root]``. Spine/hands count as
    upper, legs as lower, and root alone falls back to whole.
    """
    if not gp:
        return "whole"
    has_upper = bool((len(gp) > 0 and gp[0]) or
                     (len(gp) > 1 and gp[1]) or
                     (len(gp) > 2 and gp[2]))
    has_lower = bool((len(gp) > 3 and gp[3]) or
                     (len(gp) > 4 and gp[4]))
    if has_upper and has_lower: return "whole"
    if has_upper: return "upper"
    if has_lower: return "lower"
    return "whole"


def compatible(cat_a: str, cat_b: str) -> bool:
    return COMPAT.get((cat_a, cat_b), True)


# -- Part-match trigger policy -------------------------------------------------

def _build_part_match_checker():
    """Build the EXP4 callable that recognizes supported part-match prompts.

    Phrase masks use ``[spine,lhand,rhand,lleg,rleg,root]`` (the source mask has
    a seventh auxiliary bit). Only explicit single-limb or bilateral targets
    survive, followed by verb-specific hand/leg allowlists.

    Returns:
        Callable ``has_part_match_trigger(verb, local_text) -> bool``.
    """
    sys.path.insert(0, str(_DATASETS))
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
    LEG_WHITE   = {"kick", "hop", "jump", "stretch", "twist"}
    HAND_WHITE  = {"wave","throw","punch","pick","grab","catch","reach","wipe","rub",
                   "wash","drink","point","hit","twist","bring","drop","move","place",
                   "push","put","raise","take","hold","stretch","swing","touch"}
    HAND_BLACK  = {"lower","cross","balance","use","open","dance","climb"}

    def _phrase_matches(local_text):
        blob = f" {str(local_text or '').strip().lower()} "
        kept = []
        for phrase, mask7 in _PHRASE_ITEMS:
            if phrase in blob:
                if any(phrase in str(item["phrase"]) for item in kept): continue
                kept.append({"phrase": phrase, "mask7": list(mask7)})
        return kept

    def _extended_target(local_text):
        matches = _phrase_matches(local_text)
        if not matches: return None
        text = str(local_text or "").lower()
        for pat, tk in BILATERAL:
            if pat.search(text): return tk
        union = [0]*7
        for m in matches:
            for i, v in enumerate(m["mask7"]):
                if int(v): union[i] = 1
        active = [PART6_NAMES[i] for i in range(6) if union[i]]
        if len(active) == 1 and active[0] in {"lhand","rhand","lleg","rleg"}:
            return active[0]
        return None

    def _part_compat(verb, tk):
        gp = list(verb2parts.get(str(verb), []))
        if tk in {"lhand","rhand","both_hands"}: return bool(len(gp)>1 and int(gp[1]))
        if tk in {"lleg","rleg","both_legs"}:   return bool(len(gp)>2 and int(gp[2]))
        return False

    def _passes_limb_filter(verb, tk):
        if tk in {"lleg","rleg","both_legs"}:
            return verb in LEG_WHITE
        if tk in {"lhand","rhand","both_hands"}:
            return (verb in HAND_WHITE) and (verb not in HAND_BLACK)
        return False

    def has_part_match_trigger(verb: str, local_text: str) -> bool:
        tk = _extended_target(local_text)
        if not tk: return False
        return _part_compat(verb, tk) and _passes_limb_filter(verb, tk)

    return has_part_match_trigger


# -- B-candidate loading (test and val event caches) --------------------------

def load_b_pool(
    cache_dir: Path,
    min_seg_b: int,
    max_seg_b: int,
    min_text_words: int,
    max_text_words: int,
    has_pm_trigger,  # callable
) -> list[dict]:
    """Load and filter replacement-B candidates from test and val caches.

    Args:
        cache_dir: Directory containing ``motion_event_cache_{test,val}.json``.
        min_seg_b: Minimum ``end-start`` length in frames.
        max_seg_b: Maximum ``end-start`` length in frames.
        min_text_words: Minimum alphanumeric caption-token count.
        max_text_words: Maximum caption-token count.
        has_pm_trigger: Callable returned by :func:`_build_part_match_checker`.

    Returns:
        Candidate dictionaries with ``motion_id``, ``verb``, half-open ``seg``,
        ``local_text``, ``cat``, ``part_match``, and ``cache_key``. Duplicates and
        mirrored IDs are removed; missing split files are skipped.
    """
    all_items: dict[str, dict] = {}
    for split in ("test", "val"):
        path = cache_dir / f"motion_event_cache_{split}.json"
        if not path.exists():
            print(f"[load_b] warning: {path} does not exist, skipping")
            continue
        cache = json.loads(path.read_text())
        for k, item in cache.get("items", {}).items():
            if k not in all_items:
                all_items[k] = item

    pool: list[dict] = []
    seen_keys: set[str] = set()
    for key, item in all_items.items():
        name = str(item.get("name", ""))
        if name.startswith("M"):
            continue  # mirror
        verb = str(item.get("act", ""))
        if not verb or verb in BORING_VERBS:
            continue
        seg = item.get("seg")
        if not seg or len(seg) < 2:
            continue
        seg_len = int(seg[1]) - int(seg[0])
        if not (min_seg_b <= seg_len <= max_seg_b):
            continue
        local_text = str((item.get("event") or {}).get("local_text") or "")
        if not local_text:
            continue
        wc = text_word_count(local_text)
        if not (min_text_words <= wc <= max_text_words):
            continue
        # Deduplicate identical motion, verb, and segment tuples.
        dedup_key = f"{name}|{verb}|{seg[0]}|{seg[1]}"
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        gp = item.get("gp") or []
        cat = gp_to_cat(gp)
        pm = has_pm_trigger(verb, local_text)
        pool.append({
            "motion_id":   name,
            "verb":        verb,
            "seg":         [int(seg[0]), int(seg[1])],
            "local_text":  local_text,
            "cat":         cat,
            "part_match":  pm,
            "cache_key":   key,
        })

    print(f"[load_b] B candidate pool: {len(pool)} entries  "
          f"(part_match={sum(c['part_match'] for c in pool)}, "
          f"{100*sum(c['part_match'] for c in pool)/max(len(pool),1):.1f}%)")
    return pool


# -- Optional judge prefilter --------------------------------------------------

def load_judge_tools():
    """Load the fixed CPU judge and its single-event scoring callable."""
    os.chdir(str(_ROOT))
    os.environ.setdefault("NEWPROJ_HUMAN3D_MEAN_PATH",
                          str(_DATASETS / "HumanML3D/mean_new.npy"))
    os.environ.setdefault("NEWPROJ_HUMAN3D_STD_PATH",
                          str(_DATASETS / "HumanML3D/std_new.npy"))
    os.environ.setdefault("NEWPROJ_HUMAN3D_MOTION12D_PATH",
                          str(_DATASETS / "HumanML3D/single_motionnew"))
    sys.path.insert(0, str(_DATASETS))
    from newproj.trainfile.tools.eval_parallel_core import (
        load_judge, _ensure_judge_helpers,
    )
    import newproj.trainfile.tools.eval_parallel_core as _core
    _ensure_judge_helpers()
    import torch
    judge = load_judge(
        judge_cfg  = _DATASETS / "configs/dis.yaml",
        judge_ckpt = _DATASETS / "checkpoints/actdis/stage2_joint/stage2_consolidated.ckpt",
        device     = torch.device("cpu"),
    )
    return judge, _core._score_event


def judge_filter_pool(b_pool: list[dict], judge, score_fn,
                      motion_dir: Path, ec_threshold: float) -> list[dict]:
    """Keep B candidates whose judge edit-consistency score passes a threshold.

    Raw float32 motion16 is cropped as ``arr[start:end,:22,:12]``. Missing files,
    clips shorter than five frames, scoring exceptions, and low scores are
    rejected.
    """
    import torch, numpy as np
    passed = []
    filtered = 0
    for i, b in enumerate(b_pool):
        if (i + 1) % 200 == 0:
            print(f"  judge filter progress: {i+1}/{len(b_pool)} ...", flush=True)
        path = motion_dir / f"{b['motion_id']}.npy"
        if not path.exists():
            filtered += 1
            continue
        arr = np.load(str(path)).astype("float32")
        s, e = b["seg"][0], min(b["seg"][1], arr.shape[0])
        if e - s < 5:
            filtered += 1
            continue
        clip = arr[s:e, :22, :12]
        try:
            ec = float(score_fn(judge, b["verb"], clip,
                                device=torch.device("cpu"))["topk_010_prob"])
        except Exception:
            filtered += 1
            continue
        if ec < ec_threshold:
            filtered += 1
            continue
        passed.append(b)
    print(f"[judge_filter] {len(b_pool)} -> {len(passed)} passed  "
          f"(filtered={filtered}, threshold={ec_threshold})")
    return passed


# -- Core pairing --------------------------------------------------------------

def build_pairs(
    a_samples:              list[dict],
    b_pool:                 list[dict],
    n_target:               int   = 120,
    min_seg_a:              int   = 40,
    max_seg_a_ratio:        float = 0.70,
    min_text_words:         int   = 2,
    max_text_words:         int   = 9,
    max_per_verb_b:         int   = 8,
    target_pm_ratio:        float = 0.40,
    max_b_per_slot:         int   = 2,
    seed:                   int   = 42,
) -> list[dict]:
    """Select deterministic, diverse EXP4 edit pairs.

    Args:
        a_samples: Source samples with motion/caption metadata and nested slots.
        b_pool: Candidate schema returned by :func:`load_b_pool`.
        n_target: Maximum output pair count.
        min_seg_a: Minimum A-slot duration in frames.
        max_seg_a_ratio: Maximum A duration divided by source length.
        min_text_words: Minimum A-caption token count.
        max_text_words: Maximum A-caption token count.
        max_per_verb_b: Per-replacement-verb output cap.
        target_pm_ratio: Desired part-match share, used as a preference.
        max_b_per_slot: Maximum replacements for one A slot.
        seed: Python-random seed controlling selection order.

    Returns:
        Up to ``n_target`` JSON-compatible pair dictionaries. Source/destination
        motions and A/B verbs differ, and upper/lower-only swaps are disallowed.
    """
    random.seed(seed)

    # Step 1: retain eligible A slots.
    valid_a: list[tuple] = []
    for s in a_samples:
        n_frames = s.get("n_frames", 0)
        for sl in s["slots"]:
            seg_len = sl["seg"][1] - sl["seg"][0]
            if seg_len < min_seg_a:
                continue
            wc = text_word_count(sl["local_text"])
            if not (min_text_words <= wc <= max_text_words):
                continue
            if not (sl.get("has_pre") or sl.get("has_post")):
                continue
            if n_frames > 0 and seg_len / n_frames > max_seg_a_ratio:
                continue
            cat = parts_to_cat(sl.get("parts_hint", []))
            valid_a.append((s, sl, cat))

    print(f"[build] valid A slots: {len(valid_a)}")

    # Step 2: index B candidates by verb and PM eligibility.
    by_verb_pm:    dict[str, list[dict]] = defaultdict(list)
    by_verb_no_pm: dict[str, list[dict]] = defaultdict(list)
    for b in b_pool:
        if b["part_match"]:
            by_verb_pm[b["verb"]].append(b)
        else:
            by_verb_no_pm[b["verb"]].append(b)

    # Shuffle within each verb pool under the configured global seed.
    for v in list(by_verb_pm):  random.shuffle(by_verb_pm[v])
    for v in list(by_verb_no_pm): random.shuffle(by_verb_no_pm[v])

    all_b_verbs = (
        sorted(PRIORITY_VERBS & (by_verb_pm.keys() | by_verb_no_pm.keys()),
               key=lambda v: -(len(by_verb_pm.get(v,[])) + len(by_verb_no_pm.get(v,[]))))
        + sorted((by_verb_pm.keys() | by_verb_no_pm.keys()) - PRIORITY_VERBS,
                 key=lambda v: -(len(by_verb_pm.get(v,[])) + len(by_verb_no_pm.get(v,[]))))
    )

    # Step 3: select pairs.
    verb_b_count: Counter = Counter()
    pm_count = 0         # Number of selected part-match-eligible pairs.
    pairs: list[dict] = []
    used_keys: set = set()     # Deduplicate (src_motion_id, slot_idx, verb_b).

    # Round-robin cursors reduce repeated use of one B candidate.
    pm_ptr:    dict[str, int] = defaultdict(int)
    no_pm_ptr: dict[str, int] = defaultdict(int)

    def pick_b(verb_b: str, src_motion_id: str, use_pm: bool) -> dict | None:
        """Round-robin one eligible B candidate, or return ``None``."""
        pool = by_verb_pm[verb_b] if use_pm else by_verb_no_pm[verb_b]
        start = pm_ptr[verb_b] if use_pm else no_pm_ptr[verb_b]
        n = len(pool)
        for offset in range(n):
            idx = (start + offset) % n
            b = pool[idx]
            if b["motion_id"] == src_motion_id:
                continue
            if use_pm:
                pm_ptr[verb_b] = idx + 1
            else:
                no_pm_ptr[verb_b] = idx + 1
            return b
        return None

    def try_add(src_s, src_sl, src_cat, b: dict) -> bool:
        nonlocal pm_count
        verb_b = b["verb"]
        if src_sl["verb"] == verb_b: return False
        if not compatible(src_cat, b["cat"]): return False
        if verb_b_count[verb_b] >= max_per_verb_b: return False
        key = (src_s["motion_id"], src_sl["slot_idx"], verb_b)
        if key in used_keys: return False
        used_keys.add(key)
        pairs.append({
            "src_motion_id":  src_s["motion_id"],
            "src_line_idx":   src_s["line_idx"],
            "src_caption":    src_s["caption"],
            "src_n_frames":   src_s["n_frames"],
            "slot_idx":       src_sl["slot_idx"],
            "n_slots":        src_s["n_slots"],
            "verb_a":         src_sl["verb"],
            "seg_a":          src_sl["seg"],
            "local_text_a":   src_sl["local_text"],
            "word_start_a":   src_sl.get("word_start"),
            "word_end_a":     src_sl.get("word_end"),
            "cat_a":          src_cat,
            "has_pre":        src_sl["has_pre"],
            "has_post":       src_sl["has_post"],
            "dst_motion_id":  b["motion_id"],
            "dst_cache_key":  b["cache_key"],
            "verb_b":         verb_b,
            "seg_b":          b["seg"],
            "local_text_b":   b["local_text"],
            "cat_b":          b["cat"],
            "part_match_b":   b["part_match"],
        })
        verb_b_count[verb_b] += 1
        if b["part_match"]:
            pm_count += 1
        return True

    random.shuffle(valid_a)
    for src_s, src_sl, src_cat in valid_a:
        if len(pairs) >= n_target:
            break
        b_added = 0
        for verb_b in all_b_verbs:
            if b_added >= max_b_per_slot: break
            if len(pairs) >= n_target: break
            if verb_b == src_sl["verb"]: continue
            if verb_b_count[verb_b] >= max_per_verb_b: continue

            # Prefer PM candidates while the requested quota remains unmet.
            remaining = n_target - len(pairs)
            pm_needed = max(0, int(target_pm_ratio * n_target) - pm_count)
            prefer_pm = (pm_needed > 0) and (len(by_verb_pm.get(verb_b, [])) > 0)

            b = None
            if prefer_pm:
                b = pick_b(verb_b, src_s["motion_id"], use_pm=True)
                if b is None:
                    b = pick_b(verb_b, src_s["motion_id"], use_pm=False)
            else:
                # Once the quota is met, prefer the non-PM pool for balance.
                b = pick_b(verb_b, src_s["motion_id"], use_pm=False)
                if b is None:
                    b = pick_b(verb_b, src_s["motion_id"], use_pm=True)

            if b and try_add(src_s, src_sl, src_cat, b):
                b_added += 1

    return pairs


# -- Summary report -----------------------------------------------------------

def print_stats(pairs: list[dict]):
    """Print duration, text-length, context, PM, and verb summaries for pairs."""
    import statistics
    seg_a = [p["seg_a"][1]-p["seg_a"][0] for p in pairs]
    seg_b = [p["seg_b"][1]-p["seg_b"][0] for p in pairs]
    wc_a  = [text_word_count(p["local_text_a"]) for p in pairs]
    wc_b  = [text_word_count(p["local_text_b"]) for p in pairs]
    pm    = sum(1 for p in pairs if p.get("part_match_b"))

    print(f"\n[build] built {len(pairs)} pairs")
    print(f"  seg_a length:  min={min(seg_a)} max={max(seg_a)} mean={statistics.mean(seg_a):.1f}")
    print(f"  seg_b length:  min={min(seg_b)} max={max(seg_b)} mean={statistics.mean(seg_b):.1f}")
    print(f"  text_a words:  min={min(wc_a)} max={max(wc_a)} mean={statistics.mean(wc_a):.1f}")
    print(f"  text_b words:  min={min(wc_b)} max={max(wc_b)} mean={statistics.mean(wc_b):.1f}")
    print(f"  part_match_b:  {pm}/{len(pairs)} = {100*pm/max(len(pairs),1):.1f}%")

    ratios = [(p["seg_a"][1]-p["seg_a"][0]) / max(p["src_n_frames"],1) for p in pairs]
    print(f"  seg_a/motion ratio: min={min(ratios):.2f} max={max(ratios):.2f} mean={statistics.mean(ratios):.2f}")

    bilateral  = sum(1 for p in pairs if p["has_pre"] and p["has_post"])
    print(f"  boundary context: bilateral={bilateral} unilateral={len(pairs)-bilateral}")

    vb_cnt = Counter(p["verb_b"] for p in pairs)
    vb_pm  = Counter(p["verb_b"] for p in pairs if p.get("part_match_b"))
    print(f"\n  verb_b distribution ({len(vb_cnt)} verbs):")
    for v, c in sorted(vb_cnt.items(), key=lambda x: -x[1]):
        marker = " ★" if v in PRIORITY_VERBS else ""
        pm_c = vb_pm.get(v, 0)
        print(f"    {v:14s}: {c:3d}  (pm={pm_c}){marker}")


# -- CLI entry ----------------------------------------------------------------

def main():
    """Parse builder settings, construct pairs, print stats, and write JSON."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc",           default=str(DOC_DEFAULT),
                    help="A slot source: edit_experiment_event_doc.json")
    ap.add_argument("--cache-dir",     default=str(CACHE_DIR_DEFAULT),
                    help="B slot source: motion_event_cache directory (holds the test/val json)")
    ap.add_argument("--out",           default=str(OUT_DEFAULT))
    ap.add_argument("--n-target",      type=int,   default=120)
    ap.add_argument("--min-seg-a",     type=int,   default=40,   help="Minimum frame length of segment A")
    ap.add_argument("--min-seg-b",     type=int,   default=40,   help="Minimum frame length of segment B")
    ap.add_argument("--max-seg-b",     type=int,   default=100,  help="Maximum frame length of segment B")
    ap.add_argument("--max-seg-a-ratio", type=float, default=0.70)
    ap.add_argument("--min-text-words", type=int,  default=2)
    ap.add_argument("--max-text-words", type=int,  default=9)
    ap.add_argument("--max-per-verb-b", type=int,  default=8,
                    help="Maximum number of pairs per verb_b (diversity control)")
    ap.add_argument("--target-pm-ratio", type=float, default=0.40,
                    help="Target part_match ratio (default: 0.40)")
    ap.add_argument("--max-b-per-slot", type=int,  default=2)
    ap.add_argument("--seed",           type=int,  default=42)
    ap.add_argument("--judge-filter",   action="store_true",
                    help="Enable judge EC pre-filtering (needs a GPU or CPU judge; slow)")
    ap.add_argument("--judge-ec-threshold", type=float, default=0.40,
                    help="Judge EC threshold (default: 0.40)")
    args = ap.parse_args()

    # Load A slots.
    doc = json.loads(Path(args.doc).read_text())
    a_samples = doc["samples"]
    print(f"[main] loaded {len(a_samples)} A samples")

    # Build the part-match trigger checker.
    print("[main] building part-match trigger checker ...")
    has_pm_trigger = _build_part_match_checker()

    # Load the B pool.
    b_pool = load_b_pool(
        cache_dir      = Path(args.cache_dir),
        min_seg_b      = args.min_seg_b,
        max_seg_b      = args.max_seg_b,
        min_text_words = args.min_text_words,
        max_text_words = args.max_text_words,
        has_pm_trigger = has_pm_trigger,
    )

    # Apply the optional judge prefilter.
    if args.judge_filter:
        print("[main] loading judge (CPU) ...")
        judge, score_fn = load_judge_tools()
        b_pool = judge_filter_pool(
            b_pool, judge, score_fn,
            motion_dir   = Path(args.motion_dir) if hasattr(args,"motion_dir") else MOTION_DIR_DEFAULT,
            ec_threshold = args.judge_ec_threshold,
        )

    # Select pairs.
    pairs = build_pairs(
        a_samples        = a_samples,
        b_pool           = b_pool,
        n_target         = args.n_target,
        min_seg_a        = args.min_seg_a,
        max_seg_a_ratio  = args.max_seg_a_ratio,
        min_text_words   = args.min_text_words,
        max_text_words   = args.max_text_words,
        max_per_verb_b   = args.max_per_verb_b,
        target_pm_ratio  = args.target_pm_ratio,
        max_b_per_slot   = args.max_b_per_slot,
        seed             = args.seed,
    )

    print_stats(pairs)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(pairs, ensure_ascii=False, indent=2))
    print(f"\n[main] wrote: {out}")


if __name__ == "__main__":
    main()
