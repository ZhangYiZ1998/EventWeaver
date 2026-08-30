#!/usr/bin/env python3
"""Event records: read the event cache and build one record per event.

``_load_items`` reads the test-split event cache named by ``CACHE_TEST_JSON``;
``_is_mirror_item`` identifies the mirror-augmented entries that validation and
test must exclude. ``_collect_phrase_matches_from_local_text`` resolves an
event's ``local_text`` against the body-part phrase table, and ``_event_record``
assembles the verb, segment bounds, part target and compatibility flags that the
part-match rules consume.

This is a library module: it has no command-line interface, and the evaluation
entry points under this directory import from it.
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


