"""Associate normalized long-text events with inclusive annotation windows."""

from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from newproj.data.longtext_event_normalizer import LongTextEventNormalizer
from newproj.data.motion_event_cache import select_high_confidence_events_from_lines


InclusiveSeg = Tuple[int, int]


@lru_cache(maxsize=1)
def _default_normalizer() -> LongTextEventNormalizer:
    return LongTextEventNormalizer.from_files()


def union_inclusive_segments(segments: Iterable[Sequence[int]], *, merge_touching: bool = True) -> List[InclusiveSeg]:
    """Return the union of valid inclusive frame segments.

    Args:
        segments: Two-element ``(start, end)`` segments. ``None``, wrong-length,
            and reversed entries are ignored. Endpoints are inclusive raw 30-fps
            frame indices and must be integer-convertible.
        merge_touching: If true, merge adjacent segments as well as overlaps.

    Returns:
        Sorted, non-overlapping inclusive ``(start, end)`` tuples. Input objects
        are not modified.

    Raises:
        TypeError: If an entry or endpoint does not support the required operations.
        ValueError: If an endpoint cannot be converted to an integer.
    """
    cleaned: List[InclusiveSeg] = []
    for seg in segments:
        if seg is None or len(seg) != 2:
            continue
        s = int(seg[0])
        e = int(seg[1])
        if e < s:
            continue
        cleaned.append((s, e))
    if not cleaned:
        return []
    cleaned.sort(key=lambda x: (x[0], x[1]))

    out: List[InclusiveSeg] = []
    cur_s, cur_e = cleaned[0]
    gap_allow = 1 if merge_touching else 0
    for s, e in cleaned[1:]:
        if s <= cur_e + gap_allow:
            cur_e = max(cur_e, e)
            continue
        out.append((cur_s, cur_e))
        cur_s, cur_e = s, e
    out.append((cur_s, cur_e))
    return out


def covering_segment(segments: Iterable[Sequence[int]]) -> Optional[InclusiveSeg]:
    """Return one inclusive segment spanning all valid input segments.

    Disjoint gaps are included in the returned cover. ``None`` is returned when
    no valid segment exists.
    """

    cleaned = union_inclusive_segments(segments)
    if not cleaned:
        return None
    return int(cleaned[0][0]), int(cleaned[-1][1])


def _event_span_key(event: Dict[str, Any], verb: Optional[str] = None) -> Tuple[str, Optional[int], Optional[int]]:
    return (
        str(verb or event.get("verb") or event.get("raw_verb") or "").strip().lower(),
        _maybe_int(event.get("local_start")),
        _maybe_int(event.get("local_end")),
    )


def _maybe_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except Exception:
        return None


def _candidate_core_seg(row: Dict[str, Any]) -> Optional[InclusiveSeg]:
    seg = row.get("core_seg") or row.get("seg")
    if seg is None or len(seg) != 2:
        return None
    s = int(seg[0])
    e = int(seg[1])
    if e < s:
        return None
    return s, e


def _candidate_match_score(candidate: Dict[str, Any]) -> Tuple[float, int, int]:
    seg = _candidate_core_seg(candidate) or (10**9, 10**9)
    return (float(candidate.get("score", 0.0)), -int(seg[0]), -int(seg[1]))


def _build_candidate_index(candidates: Sequence[Dict[str, Any]]) -> Tuple[Dict[int, List[Dict[str, Any]]], Dict[Tuple[str, Optional[int], Optional[int]], List[Dict[str, Any]]]]:
    by_raw_index: Dict[int, List[Dict[str, Any]]] = {}
    by_span: Dict[Tuple[str, Optional[int], Optional[int]], List[Dict[str, Any]]] = {}
    for row in candidates:
        ev = dict(row.get("event") or {})
        raw_idx = _maybe_int(row.get("source_event_idx"))
        if raw_idx is not None:
            by_raw_index.setdefault(raw_idx, []).append(row)
        key = _event_span_key(ev, row.get("act") or ev.get("verb"))
        by_span.setdefault(key, []).append(row)
    return by_raw_index, by_span


def _best_candidate(
    *,
    raw_index: Optional[int],
    verbs: Sequence[str],
    local_start: Optional[int],
    local_end: Optional[int],
    by_raw_index: Dict[int, List[Dict[str, Any]]],
    by_span: Dict[Tuple[str, Optional[int], Optional[int]], List[Dict[str, Any]]],
) -> Optional[Dict[str, Any]]:
    verb_set = {str(v).strip().lower() for v in verbs if str(v).strip()}
    pool: List[Dict[str, Any]] = []
    if raw_index is not None:
        pool.extend(by_raw_index.get(int(raw_index), []))
    for verb in verb_set:
        pool.extend(by_span.get((verb, local_start, local_end), []))
    dedup: Dict[str, Dict[str, Any]] = {}
    for row in pool:
        seg = _candidate_core_seg(row)
        if seg is None:
            continue
        act = str(row.get("act") or "").strip().lower()
        if verb_set and act not in verb_set:
            continue
        key = f"{act}|{seg[0]}|{seg[1]}|{row.get('source_event_idx')}"
        dedup[key] = row
    if not dedup:
        return None
    return sorted(dedup.values(), key=_candidate_match_score, reverse=True)[0]


def _segment_member(kind: str, row: Dict[str, Any], *, raw_verb: str, raw_index: Optional[int]) -> Optional[Dict[str, Any]]:
    seg = _candidate_core_seg(row)
    if seg is None:
        return None
    return {
        "kind": kind,
        "raw_verb": str(raw_verb),
        "raw_index": raw_index,
        "act": str(row.get("act") or ""),
        "seg": [int(seg[0]), int(seg[1])],
        "gp": [int(x) for x in list(row.get("gp") or [])],
        "source_event_idx": _maybe_int(row.get("source_event_idx")),
        "score": float(row.get("score", 0.0)),
        "local_text": str((row.get("event") or {}).get("local_text") or ""),
    }


def build_semantic_event_windows(
    *,
    text: str,
    sample_name: str,
    sample_act_entries: Dict[str, List[Dict[str, Any]]],
    normalizer: Optional[LongTextEventNormalizer] = None,
    gap_threshold_frames: int = 30,
    expand_short_segments_to: int = 0,
    sample_total_frames: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Build strict anchor-plus-OOV windows for normalized long-text events.

    The text is first parsed without a verb allow-list and normalized to supported
    generation verbs. Localization candidates are parsed separately with the verbs
    available in ``sample_act_entries``. A normalized event is localizable only
    when its supported/raw anchor matches a candidate; matched merged-OOV events
    may expand that anchor but may not replace it. All motion segments are inclusive
    raw 30-fps frame indices. Disjoint member intervals remain in
    ``semantic_segments``, while ``semantic_seg`` covers the outermost endpoints
    and therefore includes intervening gaps.

    Args:
        text: One HumanML3D-style text record or caption-only string.
        sample_name: Motion sample identifier stored in localization candidates.
        sample_act_entries: Mapping from annotation verb to rows containing
            inclusive ``seg`` endpoints and a ``gp`` part mask. Candidate masks are
            emitted as ``mask6=[spine,lhand,rhand,lleg,rleg,root]``.
        normalizer: Optional configured normalizer. The process-cached default is
            used when omitted.
        gap_threshold_frames: Maximum raw-frame endpoint distance used when merging
            same-verb annotation segments. The default 30 assumes 30-fps source
            annotations.
        expand_short_segments_to: Minimum inclusive candidate length in raw frames;
            zero disables expansion.
        sample_total_frames: Optional raw-frame count used to clamp expansion.

    Returns:
        Newly allocated normalized-event dictionaries. Each adds ``anchor_window``,
        ``semantic_members``, ``semantic_segments``, ``semantic_seg``, and
        ``semantic_window_source``. Missing anchors are retained with empty windows
        and source ``"missing_anchor"``; otherwise the source is ``"anchor_only"``
        or ``"anchor_plus_merged_oov_union"``. The scoring/generation verb remains
        the normalized supported verb.
    """
    normalizer = normalizer or _default_normalizer()
    norm_result = normalizer.parse_and_normalize(str(text), file_id=str(sample_name)).to_dict()
    if not sample_act_entries:
        return []

    candidates = [
        row.to_dict()
        for row in select_high_confidence_events_from_lines(
            raw_lines=[str(text)],
            name=str(sample_name),
            act_entries_by_act=sample_act_entries,
            gap_threshold_frames=int(gap_threshold_frames),
            expand_short_segments_to=int(expand_short_segments_to),
            sample_total_frames=sample_total_frames,
        )
    ]
    by_raw_index, by_span = _build_candidate_index(candidates)

    out: List[Dict[str, Any]] = []
    for ev in norm_result.get("normalized_events", []):
        event_dict = dict(ev.get("event") or {})
        raw_index = _maybe_int(ev.get("raw_index"))
        raw_verb = str(ev.get("raw_verb") or event_dict.get("raw_verb") or "")
        gen_verb = str(ev.get("gen_verb") or event_dict.get("gen_verb") or event_dict.get("verb") or "")
        local_start = _maybe_int(event_dict.get("local_start"))
        local_end = _maybe_int(event_dict.get("local_end"))

        anchor = _best_candidate(
            raw_index=raw_index,
            verbs=[raw_verb, gen_verb],
            local_start=local_start,
            local_end=local_end,
            by_raw_index=by_raw_index,
            by_span=by_span,
        )
        members: List[Dict[str, Any]] = []
        if anchor is not None:
            m = _segment_member("anchor", anchor, raw_verb=raw_verb, raw_index=raw_index)
            if m is not None:
                members.append(m)

        # Strict eval policy: the supported anchor must be localized. Merged
        # OOV windows may only expand an existing anchor, never replace it.
        if not members:
            row = deepcopy(ev)
            row["anchor_window"] = None
            row["semantic_members"] = []
            row["semantic_segments"] = []
            row["semantic_seg"] = None
            row["semantic_window_source"] = "missing_anchor"
            out.append(row)
            continue

        for merged in ev.get("merged_oov_events", []):
            m_raw_index = _maybe_int(merged.get("raw_index"))
            m_raw_verb = str(merged.get("raw_verb") or "")
            m_start = _maybe_int(merged.get("local_start"))
            m_end = _maybe_int(merged.get("local_end"))
            cand = _best_candidate(
                raw_index=m_raw_index,
                verbs=[m_raw_verb],
                local_start=m_start,
                local_end=m_end,
                by_raw_index=by_raw_index,
                by_span=by_span,
            )
            if cand is None:
                continue
            member = _segment_member("merged_oov", cand, raw_verb=m_raw_verb, raw_index=m_raw_index)
            if member is not None:
                member["merge_reason"] = str(merged.get("merge_reason") or "")
                members.append(member)

        member_segs = [m["seg"] for m in members]
        semantic_segments = union_inclusive_segments(member_segs)
        semantic_seg = covering_segment(semantic_segments)
        row = deepcopy(ev)
        row["anchor_window"] = members[0] if members and members[0].get("kind") == "anchor" else None
        row["semantic_members"] = members
        row["semantic_segments"] = [[int(s), int(e)] for s, e in semantic_segments]
        row["semantic_seg"] = [int(semantic_seg[0]), int(semantic_seg[1])] if semantic_seg is not None else None
        row["semantic_window_source"] = "anchor_plus_merged_oov_union" if len(members) > 1 else "anchor_only"
        out.append(row)
    return out
