"""Map normalized action verbs to fixed-order active body-part masks."""

from __future__ import annotations

import json
import os
from typing import Dict, List

from common.part_assign import verb2parts

_OVERRIDE_ENV = "NEWPROJ_VERB_PARTS_OVERRIDE_JSON"
_override_cache_path = None
_override_cache_mtime = None
_override_cache_data: Dict[str, List[int]] = {}


def _load_override_map() -> Dict[str, List[int]]:
    global _override_cache_path, _override_cache_mtime, _override_cache_data
    path = str(os.environ.get(_OVERRIDE_ENV, "") or "").strip()
    if not path:
        _override_cache_path = None
        _override_cache_mtime = None
        _override_cache_data = {}
        return _override_cache_data
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Verb parts override file from {_OVERRIDE_ENV} does not exist: {path}"
        )
    mtime = os.path.getmtime(path)
    if path == _override_cache_path and mtime == _override_cache_mtime:
        return _override_cache_data
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"Verb parts override JSON must be an object: {path}")
    parsed: Dict[str, List[int]] = {}
    for key, value in raw.items():
        verb = str(key).strip().lower()
        vals = [int(x) for x in list(value)]
        if len(vals) < 5:
            raise ValueError(
                f"Override verb '{verb}' must provide at least 5 entries, got {len(vals)}"
            )
        parsed[verb] = vals
    _override_cache_path = path
    _override_cache_mtime = mtime
    _override_cache_data = parsed
    print(
        f"[verb_parts] loaded override map from {path}: "
        f"{sorted(parsed.keys())}"
    )
    return _override_cache_data


def get_mask5_for_verb(act_name: str) -> List[int]:
    """Return the five-part mask configured for a verb.

    The source order is ``[spine, hands, legs, orientation, trajectory]``. An optional
    JSON object selected by ``NEWPROJ_VERB_PARTS_OVERRIDE_JSON`` takes precedence; unknown
    verbs without an override raise ``KeyError``.
    """
    verb = str(act_name).strip().lower()
    override = _load_override_map()
    if verb in override:
        return list(override[verb])
    if verb not in verb2parts:
        raise KeyError(f"Unknown verb '{verb}' in verb2parts.")
    return list(verb2parts[verb])


def has_override_for_verb(act_name: str) -> bool:
    """Report whether the runtime JSON contains an explicit entry for ``act_name``."""
    verb = str(act_name).strip().lower()
    override = _load_override_map()
    return verb in override


def verb_to_active_parts_fullbody(act_name: str):
    """Resolve a verb to the canonical four-group activity mask.

    Returns:
        Boolean list in fixed order ``[spine, left_hand, right_hand, lower]``. The coarse
        source ``hands`` bit is copied to both hands, and ``lower`` is the OR of source
        ``legs``, ``orientation``, and ``trajectory`` bits.
    """
    mask5 = get_mask5_for_verb(act_name)
    if len(mask5) < 5:
        raise ValueError(f"verb2parts['{act_name}'] must have at least 5 entries, got {len(mask5)}")
    return [
        bool(mask5[0]),
        bool(mask5[1]),
        bool(mask5[1]),
        bool(mask5[2] or mask5[3] or mask5[4]),
    ]
