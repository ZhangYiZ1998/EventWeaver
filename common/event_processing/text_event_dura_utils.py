
"""Build event chunks and inclusive-frame schedules for duration planning.

The planner represents source and scheduled segments as inclusive ``[start, end]``
frame bounds at 30 fps. Durations are raw frame counts, and parallel events share
one chunk when their source segments overlap within the configured tolerance.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

from newproj.data.motion_event_parser import BODY_PART_CANONICAL, MANNER_WORDS

DURA_STRIDE = 1
DURATION_UNIT = "frames_30fps"
PART4_VOCAB: Tuple[str, ...] = ("spine", "lhand", "rhand", "lower")
SIDE_VOCAB: Tuple[str, ...] = ("none", "left", "right", "both")
DIRECTION_VOCAB: Tuple[str, ...] = (
    "none",
    "forward",
    "backward",
    "front",
    "up",
    "down",
    "left",
    "right",
    "sideways",
    "sideway",
    "clockwise",
    "counterclockwise",
)
RELATION_VOCAB: Tuple[str, ...] = ("none", "while", "then", "after", "before", "seq")
TARGET_RELATION_VOCAB: Tuple[str, ...] = (
    "none",
    "on",
    "above",
    "under",
    "behind",
    "toward",
    "to",
    "into",
    "in_front_of",
)
EFFECTOR_VOCAB: Tuple[str, ...] = ("none", "hands", "arms", "lower")
BODY_PART_VOCAB: Tuple[str, ...] = tuple(sorted(set(BODY_PART_CANONICAL.values())))
MANNER_VOCAB: Tuple[str, ...] = tuple(sorted(set(MANNER_WORDS)))


def normalize_relation(rel: Optional[str]) -> str:
    """Normalize a relation token to the planner vocabulary.

    Args:
        rel: Optional relation label.

    Returns:
        ``"while"`` for parallel synonyms, a supported serial relation unchanged,
        or ``"none"`` for missing and unsupported values.
    """
    if rel is None:
        return "none"
    rel = str(rel).strip().lower()
    if rel in {"parallel", "while", "simultaneously"}:
        return "while"
    if rel in {"then", "after", "before", "seq"}:
        return rel
    return "none"


def duration_from_seg(seg: Sequence[int]) -> int:
    """Return the length of an inclusive frame segment.

    Args:
        seg: Two frame indices ``[start, end]`` with an inclusive endpoint.

    Returns:
        ``max(1, end - start + 1)`` frames.
    """
    return max(1, int(seg[1]) - int(seg[0]) + 1)


def frames_to_dura(num_frames: int, stride: int = DURA_STRIDE) -> int:
    """Convert a raw frame count to the current planner duration unit.

    Args:
        num_frames: Number of frames at 30 fps.
        stride: Retained for source compatibility; current raw30 behavior ignores
            this value.

    Returns:
        The raw frame count clamped to at least one.

    Notes:
        Earlier callers expressed duration through a stride. The raw30 migration
        defines ``dura`` directly in frames, so applying ``stride`` here would
        silently change cached schedule lengths.
    """
    # Raw30 migration: planner "dura" is now the raw frame count itself.
    # Keep this helper for compatibility with existing call sites.
    num_frames = int(num_frames)
    return max(1, int(num_frames))


def event_to_text(event: Dict[str, Any]) -> str:
    """Join an event verb and optional modifier into conditioning text.

    Args:
        event: Mapping with optional ``verb`` and ``modifier_text`` fields.

    Returns:
        Whitespace-trimmed ``"verb modifier"`` text, or the verb alone.
    """
    verb = str(event.get("verb", "")).strip()
    modifier = str(event.get("modifier_text", "")).strip()
    if modifier:
        return f"{verb} {modifier}".strip()
    return verb


def _new_chunk(event_id: int, source_relation: str) -> Dict[str, Any]:
    return {
        "chunk_id": -1,
        "events": [int(event_id)],
        "mode": "serial",
        "source_relation": str(source_relation),
    }


def build_chunks_from_events(events: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Normalize events and group them into serial or parallel chunks.

    Args:
        events: Ordered event mappings. ``relation_to_prev`` links each event to
            its predecessor; parallel synonyms normalize to ``"while"``.

    Returns:
        A tuple ``(ordered_events, chunks)``. Events are copied and assigned
        zero-based ``event_id`` values. Each chunk contains ``chunk_id``, event ID
        list, ``mode`` (``"serial"`` or ``"parallel"``), and ``source_relation``.

    Raises:
        ValueError: If a ``before`` relation would have to reorder a previous
            parallel or otherwise non-singleton chunk.
    """
    ordered_events: List[Dict[str, Any]] = []
    chunks: List[Dict[str, Any]] = []
    for idx, ev in enumerate(events):
        item = dict(ev)
        item["event_id"] = int(idx)
        item["relation_to_prev"] = normalize_relation(item.get("relation_to_prev"))
        ordered_events.append(item)

        rel = item["relation_to_prev"]
        if idx == 0:
            chunks.append(_new_chunk(idx, "none"))
            continue

        if rel == "while":
            chunks[-1]["events"].append(int(idx))
            chunks[-1]["mode"] = "parallel"
            chunks[-1]["source_relation"] = "while"
            continue

        if rel == "before":
            new_chunk = _new_chunk(idx, "before")
            prev_chunk = chunks[-1]
            if prev_chunk["mode"] != "serial" or len(prev_chunk["events"]) != 1:
                raise ValueError("complex_before_relation")
            chunks[-1] = new_chunk
            chunks.append(prev_chunk)
            continue

        chunks.append(_new_chunk(idx, rel if rel != "none" else "none"))

    for chunk_id, chunk in enumerate(chunks):
        chunk["chunk_id"] = int(chunk_id)
    return ordered_events, chunks


def _overlap_ok(spans: Sequence[Tuple[int, int]], tol: int = 2) -> bool:
    if len(spans) <= 1:
        return True
    starts = [int(s) for s, _ in spans]
    ends = [int(e) for _, e in spans]
    return max(starts) <= min(ends) + int(tol)


def assign_events_to_segments(
    ordered_events: Sequence[Dict[str, Any]],
    chunks: Sequence[Dict[str, Any]],
    candidates: Sequence[Dict[str, Any]],
    *,
    parallel_overlap_tolerance: int = 2,
) -> Optional[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]]:
    """Assign source candidate segments to planned events in temporal order.

    Args:
        ordered_events: Event records with ``event_id`` and ``verb``.
        chunks: Chunk records whose ``events`` index ``ordered_events``.
        candidates: Candidate mappings containing ``event.verb`` and inclusive
            ``seg=[start, end]`` frame bounds, plus optional ``key`` and ``caption``.
        parallel_overlap_tolerance: Maximum separation in frames accepted by the
            inclusive overlap test for events in one parallel chunk. The default
            two-frame tolerance preserves the cache-building protocol.

    Returns:
        ``(events_out, chunks_out)`` with copied records populated with inclusive
        segments and raw-frame durations, or ``None`` if a verb has no unused
        candidate after the serial cursor or a parallel chunk fails the overlap
        test. Event records also receive ``cache_key`` and ``caption``. Chunk
        segments span the minimum start through maximum end; parallel chunk
        duration is the longest member duration.

    Notes:
        Candidates are consumed once, ordered by start, end, and key. After each
        chunk, the next serial search begins at ``chunk_end + 1``.
    """
    sorted_candidates = sorted(
        [dict(c) for c in candidates],
        key=lambda x: (int(x["seg"][0]), int(x["seg"][1]), str(x.get("key", ""))),
    )
    by_verb: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
    for cand_idx, cand in enumerate(sorted_candidates):
        verb = str(cand["event"]["verb"]).strip().lower()
        by_verb.setdefault(verb, []).append((cand_idx, cand))

    used = set()
    cursor = 0
    events_out = [dict(ev) for ev in ordered_events]
    chunks_out = [dict(ch) for ch in chunks]

    def _pick_candidate(verb: str, min_start: int) -> Optional[Tuple[int, Dict[str, Any]]]:
        for cand_idx, cand in by_verb.get(verb, []):
            if cand_idx in used:
                continue
            if int(cand["seg"][0]) < int(min_start):
                continue
            return cand_idx, cand
        return None

    for chunk in chunks_out:
        spans: List[Tuple[int, int]] = []
        for event_id in chunk["events"]:
            ev = events_out[int(event_id)]
            picked = _pick_candidate(str(ev["verb"]).lower(), cursor)
            if picked is None:
                return None
            cand_idx, cand = picked
            used.add(cand_idx)
            seg = [int(cand["seg"][0]), int(cand["seg"][1])]
            spans.append((seg[0], seg[1]))
            ev["seg"] = seg
            ev["dura"] = duration_from_seg(seg)
            ev["cache_key"] = cand.get("key", "")
            ev["caption"] = cand.get("caption", "")
        if chunk["mode"] == "parallel" and not _overlap_ok(spans, tol=parallel_overlap_tolerance):
            return None
        chunk_start = min(s for s, _ in spans)
        chunk_end = max(e for _, e in spans)
        chunk["seg"] = [int(chunk_start), int(chunk_end)]
        chunk["dura"] = max(duration_from_seg([s, e]) for s, e in spans)
        cursor = int(chunk_end) + 1

    return events_out, chunks_out


def schedule_chunks(
    chunk_duras: Sequence[int],
    *,
    min_gap: int,
    total_base: int,
) -> Dict[str, Any]:
    """Place chunk durations sequentially with a fixed minimum gap.

    Args:
        chunk_duras: Raw frame counts; each is clamped to at least one.
        min_gap: Minimum number of uncovered frames between adjacent chunks.
        total_base: Requested total sequence length in frames.

    Returns:
        Mapping with inclusive ``chunk_starts`` and ``chunk_ends``, normalized
        ``chunk_duras``, ``min_required_dura``, final ``total_dura``, and trailing
        ``tail_slack``. The final duration is expanded when the requested base
        cannot contain all chunks and gaps. Empty input returns empty schedules
        and treats the nonnegative base duration as tail slack.
    """
    durs = [max(1, int(x)) for x in chunk_duras]
    c = len(durs)
    if c == 0:
        return {
            "chunk_starts": [],
            "chunk_ends": [],
            "chunk_duras": [],
            "min_required_dura": 0,
            "total_dura": max(0, int(total_base)),
            "tail_slack": max(0, int(total_base)),
        }

    gap = max(0, int(min_gap))
    l_min = sum(durs) + max(0, c - 1) * gap
    t_final = max(int(total_base), int(l_min))

    starts: List[int] = []
    ends: List[int] = []
    cursor = 0
    for idx, dur in enumerate(durs):
        starts.append(int(cursor))
        ends.append(int(cursor + dur - 1))
        cursor += dur
        if idx < c - 1:
            cursor += gap

    tail_slack = int(t_final - l_min)
    return {
        "chunk_starts": starts,
        "chunk_ends": ends,
        "chunk_duras": durs,
        "min_required_dura": int(l_min),
        "total_dura": int(t_final),
        "tail_slack": int(tail_slack),
    }


def schedule_chunks_with_gap_extras(
    chunk_duras: Sequence[int],
    *,
    min_gap: int,
    total_base: int,
    gap_extras: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Place chunks with a base gap plus per-boundary extra frames.

    Args:
        chunk_duras: Raw frame counts; each is clamped to at least one.
        min_gap: Nonnegative base number of uncovered frames between chunks.
        total_base: Requested total sequence length in frames.
        gap_extras: Optional extra frame counts for the ``C - 1`` boundaries.
            Extra values are clamped nonnegative, truncated when too long, and
            zero-padded when too short.

    Returns:
        Mapping with inclusive ``chunk_starts`` and ``chunk_ends``, normalized
        ``chunk_duras``, realized ``gap_frames``, normalized ``gap_extras``,
        ``min_required_dura``, final ``total_dura``, and trailing ``tail_slack``.
        Empty input returns empty arrays and nonnegative base duration as slack.
    """
    durs = [max(1, int(x)) for x in chunk_duras]
    c = len(durs)
    if c == 0:
        return {
            "chunk_starts": [],
            "chunk_ends": [],
            "chunk_duras": [],
            "gap_frames": [],
            "gap_extras": [],
            "min_required_dura": 0,
            "total_dura": max(0, int(total_base)),
            "tail_slack": max(0, int(total_base)),
        }

    base_gap = max(0, int(min_gap))
    if gap_extras is None:
        extras = [0] * max(0, c - 1)
    else:
        extras = [max(0, int(x)) for x in list(gap_extras)[: max(0, c - 1)]]
        if len(extras) < max(0, c - 1):
            extras.extend([0] * (max(0, c - 1) - len(extras)))
    gap_frames = [int(base_gap + extra) for extra in extras]

    l_min = sum(durs) + sum(gap_frames)
    t_final = max(int(total_base), int(l_min))

    starts: List[int] = []
    ends: List[int] = []
    cursor = 0
    for idx, dur in enumerate(durs):
        starts.append(int(cursor))
        ends.append(int(cursor + dur - 1))
        cursor += dur
        if idx < c - 1:
            cursor += gap_frames[idx]

    tail_slack = int(t_final - l_min)
    return {
        "chunk_starts": starts,
        "chunk_ends": ends,
        "chunk_duras": durs,
        "gap_frames": [int(x) for x in gap_frames],
        "gap_extras": [int(x) for x in extras],
        "min_required_dura": int(l_min),
        "total_dura": int(t_final),
        "tail_slack": int(tail_slack),
    }
