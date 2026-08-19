#!/usr/bin/env python3
"""Export limb-target events eligible for full-test part-match diagnostics.

The exporter parses local-text phrases into unique single-side or explicit
bilateral targets, checks compatibility with the verb part family, removes
mirrors, and applies limb-specific verb filters. Target mask6 order is
``[spine,lhand,rhand,lleg,rleg,root]``; phrase masks additionally carry a
seventh residual slot from the source phrase mapping.

Inputs: A raw-30-fps motion-event cache JSON and an optional exact verb filter.
Outputs: JSON with ``metadata`` selection counts/rules and an
    ``eligible_events`` list containing source records plus ``c_target``,
    ``target_mode``, ``target_key``, and ``target_parts``.

Example:
    python common/event_processing/trainfile/tools/export_judge_partmatch_fulltest_events.py \
        --cache_json motion_event_cache_test.json --output_json eligible.json

Determinism: no model is run and no random numbers are drawn, so there is no --seed;
the same event cache always yields the same export.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from pathlib import Path as _Path

CACHE_TEST_JSON = _Path("datasets/animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_test.json")
DEFAULT_ELIGIBLE_EVENTS_JSON = _Path("datasets/thesis/judge_partmatch_fulltest_events_v1.json")
from newproj.trainfile.tools.build_judge_user_study_blockBC_source_events_v2 import (
    PART6_NAMES,
    _collect_phrase_matches_from_local_text,
    _event_record,
    _is_mirror_item,
    _load_items,
)
from common.part_assign import verb2parts

LEG_VERB_WHITELIST = {"kick", "hop", "jump", "stretch", "twist"}
HAND_VERB_WHITELIST = {
    "wave",
    "throw",
    "punch",
    "pick",
    "grab",
    "catch",
    "reach",
    "wipe",
    "rub",
    "wash",
    "drink",
    "point",
    "hit",
    "twist",
    "bring",
    "drop",
    "move",
    "place",
    "push",
    "put",
    "raise",
    "take",
    "hold",
    "stretch",
    "swing",
    "touch",
}
HAND_VERB_BLACKLIST = {
    "lower",
    "cross",
    "balance",
    "use",
    "open",
    "dance",
    "climb",
}

BILATERAL_PATTERNS = [
    (re.compile(r'\b(?:both\s+hands?|both\s+arms?|(?:left and right|right and left)\s+(?:hands?|arms?))\b'), 'both_hands', ['lhand', 'rhand']),
    (re.compile(r'\b(?:both\s+feet|both\s+foot|both\s+legs?|(?:left and right|right and left)\s+(?:feet|foot|legs?))\b'), 'both_legs', ['lleg', 'rleg']),
]


def _target_part_compatible_with_verb(verb: str, target_key: str) -> bool:
    """Check whether a parsed limb target belongs to the verb's part family.

    Args:
        verb: Key in the configured verb-to-part mapping.
        target_key: One of the single/bilateral hand or leg target names.

    Returns:
        ``True`` when the verb's family mask enables hands for a hand target or
        lower body for a leg target. Unknown targets return ``False``.
    """
    gp = list(verb2parts.get(str(verb), []))
    if target_key in {"lhand", "rhand", "both_hands"}:
        return bool(len(gp) > 1 and int(gp[1]))
    if target_key in {"lleg", "rleg", "both_legs"}:
        return bool(len(gp) > 2 and int(gp[2]))
    return False


def _extended_target_from_local_text(local_text: str) -> Optional[Dict[str, Any]]:
    """Extract one unambiguous single-side or explicit bilateral limb target.

    Explicit ``both``/``left and right`` expressions take precedence. Otherwise
    all matched phrase masks are unioned, and exactly one active mask6 limb is
    required. Mask6 order is ``[spine,lhand,rhand,lleg,rleg,root]``; ``mask7``
    has the same first six positions plus the source mapping's seventh slot.

    Args:
        local_text: Event-local caption searched case-insensitively.

    Returns:
        Target metadata with mode/key/parts, family/group names, phrase matches,
        and optional ``phrase_mask7``; ``None`` for no or ambiguous limb target.
    """
    matches = _collect_phrase_matches_from_local_text(local_text)
    if not matches:
        return None
    text = str(local_text or "").lower()
    for pat, target_key, parts in BILATERAL_PATTERNS:
        m = pat.search(text)
        if m:
            family = 'hands' if target_key == 'both_hands' else 'legs'
            return {
                "target_mode": "bilateral",
                "target_key": target_key,
                "target_parts": list(parts),
                "family4": family,
                "group5": target_key,
                "part6": None,
                "phrase_match": m.group(0),
                "phrase_matches_all": [str(mm["phrase"]) for mm in matches],
                "phrase_mask7": None,
            }
    union = [0] * 7
    for m in matches:
        for i, v in enumerate(list(m["mask7"])):
            if int(v):
                union[i] = 1
    active_part6 = [PART6_NAMES[i] for i in range(6) if union[i]]
    if len(active_part6) == 1:
        target_key = active_part6[0]
        if target_key == "lhand":
            return {
                "target_mode": "single",
                "target_key": "lhand",
                "target_parts": ["lhand"],
                "family4": "hands",
                "group5": "left_hand",
                "part6": "lhand",
                "phrase_match": str(matches[0]["phrase"]),
                "phrase_matches_all": [str(m["phrase"]) for m in matches],
                "phrase_mask7": list(union),
            }
        if target_key == "rhand":
            return {
                "target_mode": "single",
                "target_key": "rhand",
                "target_parts": ["rhand"],
                "family4": "hands",
                "group5": "right_hand",
                "part6": "rhand",
                "phrase_match": str(matches[0]["phrase"]),
                "phrase_matches_all": [str(m["phrase"]) for m in matches],
                "phrase_mask7": list(union),
            }
        if target_key == "lleg":
            return {
                "target_mode": "single",
                "target_key": "lleg",
                "target_parts": ["lleg"],
                "family4": "legs",
                "group5": "legs",
                "part6": "lleg",
                "phrase_match": str(matches[0]["phrase"]),
                "phrase_matches_all": [str(m["phrase"]) for m in matches],
                "phrase_mask7": list(union),
            }
        if target_key == "rleg":
            return {
                "target_mode": "single",
                "target_key": "rleg",
                "target_parts": ["rleg"],
                "family4": "legs",
                "group5": "legs",
                "part6": "rleg",
                "phrase_match": str(matches[0]["phrase"]),
                "phrase_matches_all": [str(m["phrase"]) for m in matches],
                "phrase_mask7": list(union),
            }
        return None
    active = set(active_part6)
    return None


def _passes_limb_verb_filter(row: Dict[str, Any]) -> bool:
    """Apply the diagnostic exporter's fixed hand/leg verb filters.

    The leg whitelist includes kick/hop/jump plus legacy stretch/twist records;
    this filter alone does not define the current official single-leg P scope.

    Args:
        row: Mapping containing ``verb`` and parsed ``target_key``.

    Returns:
        Whether the event is admitted by the corresponding limb whitelist and,
        for hands, excluded from the fixed blacklist.
    """
    target_key = str(row.get("target_key") or "")
    verb = str(row.get("verb") or "")
    if target_key in {"lleg", "rleg", "both_legs"}:
        return verb in LEG_VERB_WHITELIST
    if target_key in {"lhand", "rhand", "both_hands"}:
        return (verb in HAND_VERB_WHITELIST) and (verb not in HAND_VERB_BLACKLIST)
    return False


def export_eligible_events(*, cache_json: Path, output_json: Path, only_verb: str = "") -> None:
    """Select eligible part-target events and write the export JSON.

    Args:
        cache_json: Cache path recorded in metadata and error messages.
            The current implementation's loader resolves its own fixed test
            cache rather than consuming this path directly.
        output_json: Destination for ``metadata`` and ``eligible_events``.
        only_verb: Optional exact verb filter; empty selects all eligible verbs.

    Returns:
        None. Writes UTF-8 JSON; no motion arrays are loaded or emitted.

    Raises:
        RuntimeError: If selection produces no eligible events.
    """
    cache_json = cache_json.resolve()
    output_json = output_json.resolve()
    items = _load_items()
    rows: List[Dict[str, Any]] = []
    for key, item in items.items():
        if _is_mirror_item(item):
            continue
        verb = str(item.get("act", ""))
        if only_verb and verb != only_verb.strip():
            continue
        rec = _event_record(key, item)
        if rec is None:
            continue
        target = _extended_target_from_local_text(str(rec.get("local_text") or ""))
        if not target:
            continue
        target_key = str(target.get("target_key") or "")
        if not _target_part_compatible_with_verb(verb, target_key):
            continue
        rec["c_target"] = dict(target)
        rec["target_mode"] = str(target.get("target_mode") or "")
        rec["target_key"] = target_key
        rec["target_parts"] = list(target.get("target_parts") or [])
        rows.append(rec)
    rows = [row for row in rows if _passes_limb_verb_filter(row)]
    if not rows:
        raise RuntimeError(f"No eligible C events found under {cache_json} (only_verb={only_verb!r}).")

    part_counts = Counter(str(row.get("target_key") or "") for row in rows)
    mode_counts = Counter(str(row.get("target_mode") or "") for row in rows)
    payload: Dict[str, Any] = {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "export_version": "judge_partmatch_fulltest_events_v1",
            "cache_json": str(cache_json),
            "only_verb": str(only_verb or ""),
            "num_eligible_events": int(len(rows)),
            "num_eligible_verbs": int(len({str(row.get('verb', '')) for row in rows})),
            "target_key_counts": dict(sorted(part_counts.items())),
            "target_mode_counts": dict(sorted(mode_counts.items())),
            "selection_rule": (
                "Test-cache events whose local_text resolves via phrase2part to either a unique limb-side target "
                "(lhand/rhand/lleg/rleg) or a bilateral target (both_hands/both_legs), after excluding ambiguous phrases such as 'back', "
                "and whose target family is compatible with the current judge verb-part family mask; then apply limb-specific verb filtering "
                f"(leg whitelist={sorted(LEG_VERB_WHITELIST)}, hand whitelist={sorted(HAND_VERB_WHITELIST)}, "
                f"hand blacklist={sorted(HAND_VERB_BLACKLIST)})."
            ),
        },
        "eligible_events": rows,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[partmatch-events] wrote: {output_json}")
    print(f"[partmatch-events] eligible_events={len(rows)} eligible_verbs={payload['metadata']['num_eligible_verbs']}")
    print(f"[partmatch-events] target_key_counts={payload['metadata']['target_key_counts']}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export the full-test eligible C-event list for part-match evaluation.")
    parser.add_argument("--cache_json", type=Path, default=CACHE_TEST_JSON)
    parser.add_argument("--output_json", type=Path, default=DEFAULT_ELIGIBLE_EVENTS_JSON)
    parser.add_argument("--only_verb", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    export_eligible_events(
        cache_json=args.cache_json,
        output_json=args.output_json,
        only_verb=str(args.only_verb or ""),
    )


if __name__ == "__main__":
    main()
