#!/usr/bin/env python3
"""Select source events for the Block-B/C judge user study.

This EXP1 user-study preparation stage selects two diverse, non-mirrored test
events per supported verb, with a preference for prompts that identify one
judge-compatible limb target.

Inputs: The event-cache JSON at ``CACHE_TEST_JSON`` (top-level ``items`` map)
    and ``VERB_POOL_41`` from the Block-A index builder.
Outputs: ``DEFAULT_OUTPUT``, a JSON object with ``metadata`` and a ``verbs``
    map; each verb records candidate counts and an ``events`` list containing
    keys, frame segments, text, part hints, judge masks, and optional
    ``c_target`` metadata.

Example:
    python common/event_processing/trainfile/tools/build_judge_user_study_blockBC_source_events_v2.py
"""

from __future__ import annotations

import ast
import json
import re
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from common.part_assign import phrase2part, verb2parts


CACHE_TEST_JSON = Path(
    "datasets/animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_test.json"
)
BLOCKA_INDEX_SCRIPT = Path("datasets/newproj/trainfile/tools/build_judge_user_study_blockA_index.py")
DEFAULT_OUTPUT = Path("datasets/thesis/judge_user_study_blockBC_source_events_v2.json")
TARGET_PER_VERB = 2
SIDE_TOKENS = {"left", "right"}
POSSESSIVE_TOKENS = {"his", "her", "their"}
PART6_NAMES = ["spine", "lhand", "rhand", "lleg", "rleg", "root"]
LIMB_PART6 = {"lhand", "rhand", "lleg", "rleg"}
_SKIP_PHRASES = {"left ", "right ", "back"}
_PHRASE_ITEMS = sorted(
    [
        (str(key).lower(), [int(v) for v in value])
        for key, value in phrase2part.items()
        if str(key).lower() not in _SKIP_PHRASES
    ],
    key=lambda kv: (-len(kv[0]), kv[0]),
)


def _load_verb_pool() -> List[str]:
    """Load the Block-A ``VERB_POOL_41`` literal without importing its script.

    Returns:
        Ordered verb strings parsed from the assignment in
        ``BLOCKA_INDEX_SCRIPT``.

    Raises:
        RuntimeError: If the source file has no supported assignment.
    """
    module = ast.parse(BLOCKA_INDEX_SCRIPT.read_text())
    for node in module.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "VERB_POOL_41":
                    return list(ast.literal_eval(node.value))
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "VERB_POOL_41"
        ):
            return list(ast.literal_eval(node.value))
    raise RuntimeError("VERB_POOL_41 not found")


def _load_items() -> Dict[str, Any]:
    """Load the event-cache ``items`` mapping from ``CACHE_TEST_JSON``."""
    return json.loads(CACHE_TEST_JSON.read_text())["items"]


def _is_mirror_item(item: Dict[str, Any]) -> bool:
    return bool(
        item.get("mirror_augmented")
        or item.get("mirror_base_name")
        or str(item.get("name", "")).startswith("M")
    )


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z']+", text.lower())


def _normalize_template(tokens: Sequence[str]) -> str:
    norm: List[str] = []
    for tok in tokens:
        if tok in SIDE_TOKENS:
            norm.append("<side>")
        elif tok in POSSESSIVE_TOKENS:
            norm.append("<poss>")
        else:
            norm.append(tok)
    return " ".join(norm)


def _moderate_len_score(n_words: int) -> Tuple[int, int]:
    # Purely text-based preference: avoid bare-short prompts and overlong messy descriptions.
    in_band = 1 if 4 <= n_words <= 12 else 0
    distance = -abs(n_words - 7)
    return in_band, distance


def _collect_phrase_matches_from_local_text(local_text: str) -> List[Dict[str, Any]]:
    text = str(local_text or "").strip().lower()
    if not text:
        return []
    blob = f" {text} "
    kept: List[Dict[str, Any]] = []
    for phrase, mask7 in _PHRASE_ITEMS:
        if phrase in blob:
            # suppress shorter substrings once a longer matched phrase already contains them
            if any(phrase in str(item["phrase"]) for item in kept):
                continue
            kept.append({"phrase": phrase, "mask7": list(mask7)})
    return kept


def _target_from_phrase_matches(matches: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not matches:
        return None
    union = [0] * 7
    for m in matches:
        for i, v in enumerate(list(m["mask7"])):
            if int(v):
                union[i] = 1
    active_part6 = [PART6_NAMES[i] for i in range(6) if union[i]]
    if len(active_part6) != 1:
        return None
    target_part6 = active_part6[0]
    if target_part6 == "lhand":
        family = "hands"
        target_group5 = "left_hand"
        side_tokens = ["left"]
        body_tokens = ["hand"]
    elif target_part6 == "rhand":
        family = "hands"
        target_group5 = "right_hand"
        side_tokens = ["right"]
        body_tokens = ["hand"]
    elif target_part6 == "lleg":
        family = "legs"
        target_group5 = "legs"
        side_tokens = ["left"]
        body_tokens = ["leg"]
    elif target_part6 == "rleg":
        family = "legs"
        target_group5 = "legs"
        side_tokens = ["right"]
        body_tokens = ["leg"]
    elif target_part6 == "spine":
        family = "spine"
        target_group5 = "spine"
        side_tokens = []
        body_tokens = ["spine"]
    elif target_part6 == "root":
        family = "orientation"
        target_group5 = "orientation"
        side_tokens = []
        body_tokens = ["head"]
    else:
        return None
    return {
        "family4": family,
        "group5": target_group5,
        "part6": target_part6,
        "side_tokens": side_tokens,
        "body_tokens": body_tokens,
        "phrase_match": str(matches[0]["phrase"]),
        "phrase_matches_all": [str(m["phrase"]) for m in matches],
        "phrase_mask7": list(union),
    }


def _target_part6_compatible_with_verb(verb: str, c_target: Optional[Dict[str, Any]]) -> bool:
    if not c_target:
        return False
    target_part6 = str(c_target.get("part6") or "")
    gp = list(verb2parts.get(str(verb), []))
    # Keep this mapping aligned with the current judge head-mask refresh logic:
    # gp[0]=spine family, gp[1]=hands family, gp[2]=legs family, gp[3]=orientation/root family.
    if target_part6 in {"lhand", "rhand"}:
        return bool(len(gp) > 1 and int(gp[1]))
    if target_part6 in {"lleg", "rleg"}:
        return bool(len(gp) > 2 and int(gp[2]))
    if target_part6 == "spine":
        return bool(len(gp) > 0 and int(gp[0]))
    if target_part6 == "root":
        return bool(len(gp) > 3 and int(gp[3]))
    return False


def _event_record(key: str, item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    event = dict(item.get("event", {}) or {})
    local_text = str(event.get("local_text", "") or "").strip()
    if not local_text:
        return None
    tokens = _tokenize(local_text)
    if len(tokens) < 2:
        return None
    phrase_matches = _collect_phrase_matches_from_local_text(local_text)
    verb = str(item.get("act", ""))
    c_target = _target_from_phrase_matches(phrase_matches)
    if c_target and str(c_target.get("part6", "")) not in LIMB_PART6:
        c_target = None
    if c_target and not _target_part6_compatible_with_verb(verb, c_target):
        c_target = None
    side_tokens = sorted({tok for tok in tokens if tok in SIDE_TOKENS})
    body_tokens = list((c_target or {}).get("body_tokens", []) or [])
    c_prompt_level = "part6_specific" if c_target else "verb_only"
    n_words = len(tokens)
    len_band, len_dist = _moderate_len_score(n_words)
    return {
        "key": key,
        "verb": verb,
        "name": str(item.get("name", "")),
        "split": "test",
        "seg": [int(x) for x in item.get("seg", [])],
        "core_seg": [int(x) for x in event.get("seg", [])] if event.get("seg") else None,
        "score": float(item.get("score", 0.0)),
        "caption": str(item.get("caption", "") or "").strip(),
        "local_text": local_text,
        "modifier_text": str(event.get("modifier_text", "") or "").strip(),
        "parts_hint": list(event.get("parts_hint", []) or []),
        "gp": [int(x) for x in item.get("gp", [])],
        "body_tokens": body_tokens,
        "side_tokens": side_tokens,
        "body_part_prompt_eligible": bool(c_target),
        "template_key": _normalize_template(tokens),
        "slots": dict(event.get("slots", {}) or {}),
        "c_target": c_target,
        "_n_words": n_words,
        "_len_band": len_band,
        "_len_dist": len_dist,
        "_phrase_count": len((c_target or {}).get("phrase_matches_all", []) or []),
    }


def _iter_per_verb_records(verb_pool: Sequence[str]) -> Dict[str, List[Dict[str, Any]]]:
    items = _load_items()
    per_verb: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for key, item in items.items():
        verb = str(item.get("act", ""))
        if verb not in verb_pool or _is_mirror_item(item):
            continue
        rec = _event_record(key, item)
        if rec is None:
            continue
        per_verb[verb].append(rec)
    return per_verb


def _sort_c_first(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    # Text-only ordering. Prefer clean unique-part6 prompts, then clearer medium-length text.
    def key_fn(rec: Dict[str, Any]):
        c_target = dict(rec.get("c_target") or {})
        target_part6 = str(c_target.get("part6") or "")
        side_specific = 1 if target_part6 in {"lhand", "rhand", "lleg", "rleg"} else 0
        clean_phrase = 1 if int(rec.get("_phrase_count", 0)) == 1 else 0
        has_side = 1 if len(rec.get("side_tokens", []) or []) == 1 else 0
        return (
            1 if rec.get("c_target") else 0,
            side_specific,
            clean_phrase,
            has_side,
            int(rec.get("_len_band", 0)),
            int(rec.get("_len_dist", -999)),
            -len(str(rec.get("local_text", ""))),
            str(rec.get("local_text", "")),
            str(rec.get("key", "")),
        )

    return sorted(records, key=key_fn, reverse=True)


def _pick_two(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    ordered = _sort_c_first(records)
    chosen: List[Dict[str, Any]] = []
    used_templates: set[str] = set()
    used_names: set[str] = set()

    def _try_add(pool: Sequence[Dict[str, Any]], *, require_c: Optional[bool], distinct_part6: bool) -> None:
        nonlocal chosen
        for rec in pool:
            if len(chosen) >= TARGET_PER_VERB:
                return
            if str(rec.get("key")) in {str(x.get("key")) for x in chosen}:
                continue
            if str(rec.get("template_key", "")) in used_templates:
                continue
            if str(rec.get("name", "")) in used_names:
                continue
            if require_c is True and not rec.get("c_target"):
                continue
            if require_c is False and rec.get("c_target"):
                continue
            if distinct_part6 and chosen and rec.get("c_target") and chosen[0].get("c_target"):
                if str(rec["c_target"].get("part6")) == str(chosen[0]["c_target"].get("part6")):
                    continue
            chosen.append(rec)
            used_templates.add(str(rec.get("template_key", "")))
            used_names.add(str(rec.get("name", "")))

    c_records = [r for r in ordered if r.get("c_target")]
    non_c_records = [r for r in ordered if not r.get("c_target")]

    # Best case for C: same limb family, opposite side, e.g. left/right hand or left/right leg.
    best_pair = None
    best_pair_rank = None
    for i, a in enumerate(c_records):
        pa = str((a.get("c_target") or {}).get("part6", ""))
        fa = str((a.get("c_target") or {}).get("family4", ""))
        for j, b in enumerate(c_records[i + 1 :], start=i + 1):
            pb = str((b.get("c_target") or {}).get("part6", ""))
            fb = str((b.get("c_target") or {}).get("family4", ""))
            if fa != fb:
                continue
            if {pa, pb} not in ({"lhand", "rhand"}, {"lleg", "rleg"}):
                continue
            if a.get("template_key") == b.get("template_key"):
                continue
            if a.get("name") == b.get("name"):
                continue
            rank = i + j
            if best_pair is None or rank < best_pair_rank:
                best_pair = (a, b)
                best_pair_rank = rank
    if best_pair is not None:
        for rec in best_pair:
            chosen.append(rec)
            used_templates.add(str(rec.get("template_key", "")))
            used_names.add(str(rec.get("name", "")))
        return chosen

    # Prefer two clean C-capable events when the verb naturally supports side-specific limb control.
    _try_add(c_records, require_c=True, distinct_part6=False)
    _try_add(c_records, require_c=True, distinct_part6=False)
    _try_add(non_c_records, require_c=False, distinct_part6=False)
    _try_add(ordered, require_c=None, distinct_part6=False)
    return chosen[:TARGET_PER_VERB]


def build_output(verb_pool: Sequence[str]) -> Dict[str, Any]:
    """Build the deterministic Block-B/C source-event manifest.

    Selection is text-only: mirror augmentations and empty prompts are
    excluded, prompt templates and source names are kept diverse, and at most
    ``TARGET_PER_VERB`` (currently two) events are retained. Judge/GT scores
    are deliberately not thresholded at this preparation stage.

    Args:
        verb_pool: Ordered verbs to include, including verbs with no candidates.

    Returns:
        JSON-serializable mapping with ``metadata`` and ``verbs``. Each
        ``verbs[verb]`` entry contains selection counts and ``events``; event
        segments are integer frame-index pairs and ``gp``/``phrase_mask7`` are
        integer part masks.
    """
    per_verb = _iter_per_verb_records(verb_pool)
    verbs_out: Dict[str, Any] = {}
    c_focus_count = 0
    for verb in verb_pool:
        candidates = list(per_verb.get(verb, []))
        chosen = _pick_two(candidates)
        c_count = sum(1 for rec in chosen if rec.get("c_target"))
        if c_count:
            c_focus_count += 1
        for rec in chosen:
            rec.pop("_n_words", None)
            rec.pop("_len_band", None)
            rec.pop("_len_dist", None)
            rec.pop("_phrase_count", None)
        verbs_out[verb] = {
            "available_text_candidates_test": len(candidates),
            "selected_count": len(chosen),
            "c_focus_verb": bool(c_count),
            "selected_c_count": c_count,
            "events": chosen,
        }
    return {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "study_version": "blockBC_source_events_v2",
            "source_cache_json": str(CACHE_TEST_JSON),
            "splits": ["test"],
            "mirror_filtered": True,
            "selection_policy": (
                "Select exactly two source events per verb from the test-set event cache. "
                "Use text-only criteria: non-empty local_text, no mirror, template diversity, "
                "moderate prompt length, and preference for events whose local_text resolves to a unique part6 target. "
                "For C-capable events, the parsed part6 target must also be compatible with the current judge verb-part family mask. "
                "No judge/GT score filtering is used for this source-event selection."
            ),
            "target_per_verb": TARGET_PER_VERB,
            "num_verbs": len(verb_pool),
            "c_focus_verbs": c_focus_count,
        },
        "verbs": verbs_out,
    }


def main() -> None:
    verb_pool = _load_verb_pool()
    out = build_output(verb_pool)
    DEFAULT_OUTPUT.write_text(json.dumps(out, ensure_ascii=True, indent=2), encoding="utf-8")
    total_events = sum(len(rec["events"]) for rec in out["verbs"].values())
    print(f"[blockBC-source-v2] wrote: {DEFAULT_OUTPUT}")
    print(
        f"[blockBC-source-v2] verbs={out['metadata']['num_verbs']} "
        f"events={total_events} c_focus_verbs={out['metadata']['c_focus_verbs']}"
    )


if __name__ == "__main__":
    main()
