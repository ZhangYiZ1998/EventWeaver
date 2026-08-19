"""Resolve event semantics into generator and judge body-part masks.

Generator masks use the fixed order ``[spine, lhand, rhand, lower]``. Judge
focus masks use ``[spine, lhand, rhand, lleg, rleg, root]``. The helpers accept
legacy GP masks, seven-part phrase masks, and event dictionaries so training and
inference share one explicit conversion boundary.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Iterable, List, Sequence

import torch

from common.part_assign import phrase2part
from newproj.data.traindis_utils import gp_to_legacy6
from newproj.verb_parts import verb_to_active_parts_fullbody

PART4_NAMES = ["spine", "lhand", "rhand", "lower"]
PART7_TO_4 = {
    "spine": 0,
    "lhand": 1,
    "rhand": 2,
    "lleg": 3,
    "rleg": 3,
    "orient": 3,
    "traj": 3,
}
PART7_NAMES = ["spine", "lhand", "rhand", "lleg", "rleg", "orient", "traj"]
_SKIP_PHRASES = {"left ", "right "}
_UNION_OVERRIDE_ENV = "NEWPROJ_EVENT_MASK_UNION_VERB_OVERRIDE"
_PHRASE_ITEMS = sorted(
    [
        (str(key).lower(), [int(v) for v in value])
        for key, value in phrase2part.items()
        if str(key).lower() not in _SKIP_PHRASES
    ],
    key=lambda kv: (-len(kv[0]), kv[0]),
)


def _coerce_bool_list(values: Sequence[Any], expected_len: int) -> List[bool]:
    vals = [bool(x) for x in list(values)]
    if len(vals) != int(expected_len):
        raise ValueError(f"Expected sequence of length {expected_len}, got {len(vals)}")
    return vals


def _coerce_part7(mask7: Sequence[Any]) -> List[bool]:
    return _coerce_bool_list(mask7, 7)


def part7_to_active_parts_mask4(mask7: Sequence[Any]) -> List[bool]:
    """Collapse a semantic seven-part mask into generator mask4.

    Args:
        mask7: Boolean-like values in order ``[spine, lhand, rhand, lleg,
            rleg, orient, traj]``.

    Returns:
        Boolean list in order ``[spine, lhand, rhand, lower]``. Leg,
        orientation, and trajectory activation are all merged into ``lower``.

    Raises:
        ValueError: If ``mask7`` does not contain exactly seven values.
    """
    vals7 = _coerce_part7(mask7)
    out = [False, False, False, False]
    for idx7, flag in enumerate(vals7):
        if not flag:
            continue
        out[PART7_TO_4[PART7_NAMES[idx7]]] = True
    return out


def legacy6_gp_to_active_parts_mask4(gp6: Sequence[Any]) -> List[bool]:
    """Collapse a legacy six-channel GP mask into generator mask4.

    Args:
        gp6: Boolean-like values whose first six positions are ``[spine, lhand,
            rhand, lleg, rleg, root]``.

    Returns:
        Boolean list in fixed order ``[spine, lhand, rhand, lower]``. The
        ``lower`` bit is the union of both legs and root.

    Raises:
        ValueError: If fewer than six values are provided.
    """
    vals = [bool(x) for x in list(gp6)]
    if len(vals) < 6:
        raise ValueError(f"Expected gp6 length >= 6, got {len(vals)}")
    return [
        bool(vals[0]),
        bool(vals[1]),
        bool(vals[2]),
        bool(vals[3] or vals[4] or vals[5]),
    ]


def _truthy_env(name: str) -> bool:
    raw = str(os.environ.get(name, "") or "").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def _event_verb(event: Dict[str, Any] | None) -> str:
    ev = dict(event or {})
    verb = str(ev.get("verb", "") or "").strip().lower()
    if verb:
        return verb
    nested = dict(ev.get("event", {}) or {})
    verb = str(nested.get("verb", "") or "").strip().lower()
    if verb:
        return verb
    act = str(ev.get("act", "") or "").strip().lower()
    return act


def _maybe_union_with_override(mask4: Sequence[Any], verb: str) -> List[bool]:
    out = _coerce_bool_list(mask4, 4)
    if not _truthy_env(_UNION_OVERRIDE_ENV):
        return out
    verb = str(verb or "").strip().lower()
    if not verb:
        return out
    try:
        verb_mask4 = [bool(x) for x in verb_to_active_parts_fullbody(verb)]
    except Exception:
        return out
    return [bool(a or b) for a, b in zip(out, verb_mask4)]


def gp_any_to_active_parts_mask4(gp: Sequence[Any]) -> List[bool]:
    """Normalize a supported GP representation to generator mask4.

    Args:
        gp: Sequence or tensor accepted by ``gp_to_legacy6``.

    Returns:
        Boolean list in fixed order ``[spine, lhand, rhand, lower]``.
    """
    gp6 = gp_to_legacy6(gp)
    if torch.is_tensor(gp6):
        gp6 = gp6.detach().cpu().view(-1).tolist()
    return legacy6_gp_to_active_parts_mask4(gp6)


def training_event_active_parts_mask4(event: Dict[str, Any], gp: Sequence[Any]) -> List[bool]:
    """Resolve the training mask, optionally unioning a verb override.

    Args:
        event: Event mapping used to resolve ``verb``, nested ``event.verb``, or
            legacy ``act``.
        gp: Stored GP mask accepted by ``gp_any_to_active_parts_mask4``.

    Returns:
        Boolean generator mask in order ``[spine, lhand, rhand, lower]``.

    Notes:
        By default the stored GP mask is authoritative. Setting
        ``NEWPROJ_EVENT_MASK_UNION_VERB_OVERRIDE`` to a truthy value unions it
        with the verb-derived mask for backward-compatible experiments.
    """
    base = gp_any_to_active_parts_mask4(gp)
    return _maybe_union_with_override(base, _event_verb(event))


def active_parts_mask4_to_judge_focus_mask6(mask4: Sequence[Any], include_root: bool = False) -> List[bool]:
    """Expand generator mask4 into the judge's six-part focus mask.

    Args:
        mask4: Boolean-like values in order ``[spine, lhand, rhand, lower]``.
        include_root: Whether to activate the judge's root channel independently.

    Returns:
        Boolean list in order ``[spine, lhand, rhand, lleg, rleg, root]``.
        ``lower`` activates both leg channels.

    Raises:
        ValueError: If ``mask4`` does not contain exactly four values.
    """
    vals4 = _coerce_bool_list(mask4, 4)
    return [
        bool(vals4[0]),
        bool(vals4[1]),
        bool(vals4[2]),
        bool(vals4[3]),
        bool(vals4[3]),
        bool(include_root),
    ]


def _add_mask7(dst: List[bool], src: Sequence[Any]):
    vals = _coerce_part7(src)
    for i, flag in enumerate(vals):
        if flag:
            dst[i] = True


def _normalized_text(values: Iterable[Any]) -> str:
    parts: List[str] = []
    for value in values:
        text = str(value or "").strip().lower()
        if text:
            parts.append(text)
    return " " + " | ".join(parts) + " "


def _apply_side_hint(mask7: List[bool], side: str) -> List[bool]:
    side = str(side or "").strip().lower()
    out = list(mask7)
    if side == "left":
        if out[1] and out[2]:
            out[2] = False
        if out[3] and out[4]:
            out[4] = False
    elif side == "right":
        if out[1] and out[2]:
            out[1] = False
        if out[3] and out[4]:
            out[3] = False
    return out


def _collect_explicit_part_slot_texts(event: Dict[str, Any]) -> List[str]:
    slots = dict(event.get("slots", {}) or {})
    texts: List[str] = []
    for key in ("effector",):
        val = slots.get(key, None)
        if val not in (None, ""):
            texts.append(str(val))
    for key in ("body_parts",):
        vals = slots.get(key, []) or []
        if not isinstance(vals, (list, tuple)):
            vals = [vals]
        texts.extend(str(x) for x in vals if x not in (None, ""))
    return texts


def _collect_free_texts(event: Dict[str, Any]) -> List[str]:
    ev = dict(event or {})
    return [
        ev.get("modifier_text", ""),
        ev.get("local_text", ""),
    ]


def _match_phrase_part7(texts: Iterable[Any], side: str) -> List[bool]:
    blob = _normalized_text(texts)
    out = [False] * 7
    for phrase, mask7 in _PHRASE_ITEMS:
        if phrase in blob:
            _add_mask7(out, _apply_side_hint(mask7, side=side))
    return out


def _parts_hint_to_mask4(parts_hint: Sequence[Any]) -> List[bool]:
    hints = {str(x).strip().lower() for x in parts_hint if x not in (None, "")}
    return [
        "spine" in hints,
        "lhand" in hints,
        "rhand" in hints,
        "lower" in hints,
    ]


def _apply_side_hint_mask4(mask4: Sequence[Any], side: str) -> List[bool]:
    vals = _coerce_bool_list(mask4, 4)
    side = str(side or "").strip().lower()
    out = list(vals)
    if side == "left" and out[1] and out[2]:
        out[2] = False
    elif side == "right" and out[1] and out[2]:
        out[1] = False
    return out


def _merge_hint_with_phrase_mask4(hint_mask4: Sequence[Any], phrase_mask4: Sequence[Any]) -> List[bool]:
    """Merge phrase activations with retained hint activations element by element.

    Notes:
        Current compatibility behavior is effectively a boolean union: a true
        phrase bit wins at that position, while true hint bits at other positions
        remain set. Consequently, a one-hand phrase does not by itself clear the
        opposite-hand bit from a broad two-hand hint unless a separate side hint
        narrows the mask.
    """
    hint_vals = _coerce_bool_list(hint_mask4, 4)
    phrase_vals = _coerce_bool_list(phrase_mask4, 4)
    out = [False, False, False, False]

    # Preserve legacy hint bits while allowing a phrase to activate its own bits.
    for idx in range(4):
        out[idx] = phrase_vals[idx] if phrase_vals[idx] else hint_vals[idx]
    return out


def event_to_active_parts_mask4(event: Dict[str, Any], fallback_to_verb: bool = True) -> List[bool]:
    """Infer generator-active body parts from an event mapping.

    Args:
        event: Event mapping. Recognized fields include ``parts_hint``,
            ``slots.side``, ``slots.effector``, ``slots.body_parts``,
            ``modifier_text``, ``local_text``, and ``verb``.
        fallback_to_verb: If true and semantic parsing yields no active bit, use
            ``verb_to_active_parts_fullbody`` when the verb is known.

    Returns:
        Boolean list in fixed order ``[spine, lhand, rhand, lower]``. Returns an
        all-false mask when no source resolves and verb fallback is disabled or
        unavailable.

    Notes:
        Explicit body-part slots are attempted before free text to avoid treating
        direction or manner words as anatomy. For compatibility, merging a parsed
        phrase with ``parts_hint`` retains true hint bits outside the parsed bits;
        an explicit ``slots.side`` can subsequently narrow paired hand bits.
    """
    ev = dict(event or {})
    slots = dict(ev.get("slots", {}) or {})
    side = str(slots.get("side", "") or "").strip().lower()

    parts_hint = ev.get("parts_hint", []) or []
    if isinstance(parts_hint, (list, tuple)) and len(parts_hint) > 0:
        hint_mask4 = _apply_side_hint_mask4(_parts_hint_to_mask4(parts_hint), side=side)
    else:
        hint_mask4 = [False, False, False, False]

    explicit_slot_texts = _collect_explicit_part_slot_texts(ev)
    explicit_slot_mask7 = _match_phrase_part7(explicit_slot_texts, side=side)
    explicit_slot_mask4 = part7_to_active_parts_mask4(explicit_slot_mask7)

    # Prefer explicit body-part slots (body_parts / effector) over free-text parsing.
    # This avoids direction/manner words such as "back" in phrases like
    # "raise ... back to their side" being mistaken for the torso body-part "back".
    if any(explicit_slot_mask4):
        merged = _merge_hint_with_phrase_mask4(hint_mask4, explicit_slot_mask4)
        merged = _apply_side_hint_mask4(merged, side=side)
        if any(merged):
            return merged

    free_texts = _collect_free_texts(ev)
    phrase_mask7 = _match_phrase_part7(free_texts, side=side)
    phrase_mask4 = part7_to_active_parts_mask4(phrase_mask7)

    merged = _merge_hint_with_phrase_mask4(hint_mask4, phrase_mask4)
    merged = _apply_side_hint_mask4(merged, side=side)
    if any(merged):
        return merged

    if fallback_to_verb:
        verb = str(ev.get("verb", "")).strip().lower()
        if verb:
            try:
                return list(verb_to_active_parts_fullbody(verb))
            except Exception:
                pass
    return [False, False, False, False]


def resolve_event_active_parts_mask4_for_infer(event: Dict[str, Any]) -> List[bool]:
    """Resolve an inference mask with a conservative all-parts fallback.

    Args:
        event: Event mapping accepted by ``event_to_active_parts_mask4``.

    Returns:
        Boolean list in order ``[spine, lhand, rhand, lower]``. Resolution uses
        event-local semantics first, then a known verb mapping, and finally all
        four parts when neither source identifies an active channel.
    """
    ev = dict(event or {})
    parsed_mask4 = event_to_active_parts_mask4(ev, fallback_to_verb=False)
    verb = _event_verb(ev)
    if any(parsed_mask4):
        return _maybe_union_with_override(parsed_mask4, verb)

    if verb:
        try:
            verb_mask4 = [bool(x) for x in verb_to_active_parts_fullbody(verb)]
            if any(verb_mask4):
                return _maybe_union_with_override(verb_mask4, verb)
        except Exception:
            pass

    return [True, True, True, True]


def event_to_judge_focus_mask6(event: Dict[str, Any], fallback_to_verb: bool = True, include_root: bool = False) -> List[bool]:
    """Resolve an event into the judge's six-part focus mask.

    Args:
        event: Event mapping accepted by ``event_to_active_parts_mask4``.
        fallback_to_verb: Whether an unresolved semantic mask may use the verb's
            active-part mapping.
        include_root: Whether to activate the root channel in the returned mask.

    Returns:
        Boolean list in order ``[spine, lhand, rhand, lleg, rleg, root]``.

    Notes:
        If semantic parsing activates a part outside the verb-derived mask, the
        current compatibility rule discards the parsed mask and uses the complete
        verb mask. The optional environment override may then union the verb mask
        once more before conversion to mask6.
    """
    ev = dict(event or {})
    parsed_mask4 = event_to_active_parts_mask4(ev, fallback_to_verb=False)

    verb_mask4 = None
    verb = str(ev.get("verb", "")).strip().lower()
    if verb:
        try:
            verb_mask4 = [bool(x) for x in verb_to_active_parts_fullbody(verb)]
        except Exception:
            verb_mask4 = None

    focus_mask4 = parsed_mask4
    if verb_mask4 is not None:
        parsed_has_out_of_verb = any(bool(p) and not bool(v) for p, v in zip(parsed_mask4, verb_mask4))
        if parsed_has_out_of_verb:
            focus_mask4 = verb_mask4
        elif not any(focus_mask4) and fallback_to_verb:
            focus_mask4 = verb_mask4
    elif not any(focus_mask4) and fallback_to_verb:
        focus_mask4 = event_to_active_parts_mask4(ev, fallback_to_verb=True)

    focus_mask4 = _maybe_union_with_override(focus_mask4, verb)
    return active_parts_mask4_to_judge_focus_mask6(focus_mask4, include_root=include_root)
