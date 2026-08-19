"""Build and serialize text-aligned motion-event caches.

Cache ``seg`` and ``core_seg`` endpoints are stored as inclusive indices in the
raw 30-fps annotation timeline. Part masks use the legacy six-element order
``[spine, lhand, rhand, lleg, rleg, root]``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from newproj.data.motion_event_parser import MotionEvent, parse_motion_text_events
from newproj.data.traindis_utils import gp_to_legacy6, merge_segments_with_gap


EVENT_CACHE_VERSION = 3
DEFAULT_GAP_THRESHOLD_FRAMES = 30


@dataclass
class CachedMotionEvent:
    """One selected text event aligned to an annotated motion segment.

    ``key`` encodes ``act|name|core_start|core_end``. ``seg`` is the possibly
    expanded inclusive window, ``core_seg`` preserves the pre-expansion window,
    and ``gp`` is ``mask6=[spine,lhand,rhand,lleg,rleg,root]``. ``event`` follows
    the ``MotionEvent.to_dict()`` schema and token indices therein are inclusive.
    """

    key: str
    split: str
    act: str
    name: str
    seg: Tuple[int, int]
    gp: List[int]
    event: Dict[str, Any]
    source_line_idx: int
    source_event_idx: int
    caption: str
    f_tag: Optional[float]
    to_tag: Optional[float]
    score: float
    tag_match: str
    match_mode: str = 'sequence_align_raw30'
    core_seg: Optional[Tuple[int, int]] = None
    seg_was_expanded: bool = False
    seg_expand_target_len: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this record with JSON-compatible segment and mask lists."""

        out = asdict(self)
        out['seg'] = [int(self.seg[0]), int(self.seg[1])]
        if self.core_seg is not None:
            out['core_seg'] = [int(self.core_seg[0]), int(self.core_seg[1])]
        out['gp'] = [int(x) for x in self.gp]
        return out


def make_event_cache_key(act: str, name: str, seg: Sequence[int]) -> str:
    return f"{act}|{name}|{int(seg[0])}|{int(seg[1])}"


def segment_len_inclusive(seg: Sequence[int]) -> int:
    return max(0, int(seg[1]) - int(seg[0]) + 1)


def expand_segment_to_min_len(
    seg: Sequence[int],
    *,
    min_len: int,
    total_frames: Optional[int] = None,
) -> Tuple[Tuple[int, int], bool]:
    """Expand an inclusive segment to a requested minimum raw-frame length.

    Expansion is split as evenly as possible, assigning an odd extra frame to the
    right. Clamping at frame zero or ``total_frames - 1`` shifts the remaining
    expansion to the other side when possible. No temporal resampling is performed;
    callers use raw 30-fps annotation units.

    Args:
        seg: Inclusive ``(start, end)`` frame indices.
        min_len: Desired inclusive length. Nonpositive values disable expansion.
        total_frames: Optional sequence length used to clamp the inclusive end.

    Returns:
        ``(expanded_segment, changed)``. A reversed input segment is returned
        unchanged with ``changed=False``. The requested length can remain
        unattainable when a provided sequence is shorter than ``min_len``.
    """
    s = int(seg[0])
    e = int(seg[1])
    if e < s:
        return (s, e), False
    min_len = int(min_len)
    if min_len <= 0 or segment_len_inclusive((s, e)) >= min_len:
        return (s, e), False

    max_end = None
    if total_frames is not None and int(total_frames) > 0:
        max_end = int(total_frames) - 1

    need = min_len - segment_len_inclusive((s, e))
    left = need // 2
    right = need - left
    ns = max(0, s - left)
    ne = e + right
    if max_end is not None:
        ne = min(max_end, ne)

    missing = min_len - segment_len_inclusive((ns, ne))
    if missing > 0:
        old_ns = ns
        ns = max(0, ns - missing)
        missing -= old_ns - ns
    if missing > 0 and max_end is not None:
        ne = min(max_end, ne + missing)
    elif missing > 0:
        ne = ne + missing

    return (int(ns), int(ne)), (int(ns) != s or int(ne) != e)


def _freeze_slot_value(value: Any) -> Any:
    if isinstance(value, dict):
        return tuple(sorted((k, _freeze_slot_value(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_slot_value(v) for v in value)
    return value


def _event_signature(ev: MotionEvent) -> Tuple[Any, ...]:
    slot_items = [(k, _freeze_slot_value(v)) for k, v in (ev.slots or {}).items()]
    slots = tuple(sorted(slot_items, key=lambda kv: kv[0]))
    return (ev.verb, ev.local_text, ev.modifier_text, ev.relation_to_prev, slots)


def _cluster_payloads_for_sample(
    act_entries_by_act: Dict[str, List[Dict[str, Any]]],
    gap_threshold_frames: int,
) -> List[Dict[str, Any]]:
    clusters: List[Dict[str, Any]] = []
    for act, entries in act_entries_by_act.items():
        merged = merge_segments_with_gap(
            [
                (item.get('seg'), item.get('gp'))
                for item in entries
                if isinstance(item, dict)
            ],
            gap_threshold=int(gap_threshold_frames),
        )
        for cl in merged:
            clusters.append(
                {
                    'act': str(act),
                    'seg': (int(cl['seg'][0]), int(cl['seg'][1])),
                    'gp': gp_to_legacy6(cl['gp']).tolist(),
                    'members': [tuple(map(int, seg)) for seg in cl.get('members', [])],
                }
            )
    clusters.sort(key=lambda x: (int(x['seg'][0]), int(x['seg'][1]), str(x['act'])))
    return clusters


def _align_line_events_to_clusters(
    events: Sequence[MotionEvent],
    clusters: Sequence[Dict[str, Any]],
) -> Optional[List[List[Dict[str, Any]]]]:
    if not events or not clusters:
        return None
    verbs = [str(ev.verb) for ev in events]
    if len(set(verbs)) == len(verbs):
        assignments: List[List[Dict[str, Any]]] = []
        for verb in verbs:
            assigned = [cl for cl in clusters if str(cl['act']) == verb]
            assignments.append(assigned)
        return assignments
    if len(set(verbs)) == 1 and len(verbs) > 1:
        return None

    filtered = [(idx, cl) for idx, cl in enumerate(clusters) if str(cl['act']) in set(verbs)]
    if not filtered:
        return None

    @lru_cache(maxsize=None)
    def _solve(i: int, j: int):
        if i >= len(events):
            return (0, 0, ())
        if j >= len(filtered):
            return None

        best = None

        skip = _solve(i, j + 1)
        if skip is not None:
            best = (skip[0], skip[1] + 1, skip[2])

        want = str(events[i].verb)
        if str(filtered[j][1]['act']) == want:
            t = j
            while t < len(filtered) and str(filtered[t][1]['act']) == want:
                rest = _solve(i + 1, t + 1)
                if rest is not None:
                    cand = (rest[0] + (t - j + 1), rest[1], ((j, t),) + rest[2])
                    if best is None or (cand[0], -cand[1]) > (best[0], -best[1]):
                        best = cand
                t += 1
        return best

    solved = _solve(0, 0)
    if solved is None:
        return None
    assignments: List[List[Dict[str, Any]]] = []
    for j0, j1 in solved[2]:
        assignments.append([filtered[k][1] for k in range(j0, j1 + 1)])
    return assignments


def _score_candidate(*, line_event_count: int, assigned_cluster_count: int, ev: MotionEvent) -> float:
    score = 4.0
    if line_event_count == 1:
        score += 2.0
    else:
        score += 1.0
    score += 0.5 * float(max(int(assigned_cluster_count), 1))
    if ev.local_text:
        score += 0.5
    if ev.relation_to_prev is None:
        score += 0.25
    return score


def select_high_confidence_events_from_lines(
    *,
    raw_lines: Iterable[str],
    name: str,
    act_entries_by_act: Dict[str, List[Dict[str, Any]]],
    gap_threshold_frames: int = DEFAULT_GAP_THRESHOLD_FRAMES,
    expand_short_segments_to: int = 0,
    sample_total_frames: Optional[int] = None,
) -> List[CachedMotionEvent]:
    """Align parsed text events to same-sample annotation clusters.

    Same-verb annotation segments are first merged in raw 30-fps units. Their verb
    keys form the parser allow-list, so unsupported/unannotated verbs never become
    candidates. Lines with ambiguous repeated occurrences of a single verb are
    rejected; otherwise candidates are aligned in temporal/event order. For each
    ``act|name|core_seg`` key, the highest heuristic score wins, with the earlier
    source line breaking ties. Extra clusters assigned to one text event become
    copies whose ``relation_to_prev`` is set to ``"then"``.

    Args:
        raw_lines: HumanML3D-style text records for one motion sample.
        name: Sample identifier included in every cache record and key.
        act_entries_by_act: Mapping from verb to annotation rows with inclusive
            ``seg`` endpoints and ``gp`` masks. Input masks are converted to
            ``mask6=[spine,lhand,rhand,lleg,rleg,root]``.
        gap_threshold_frames: Maximum endpoint distance for merging same-verb
            annotation segments; the default 30 assumes raw 30-fps frames.
        expand_short_segments_to: Minimum inclusive cached length in raw frames;
            zero preserves each core cluster.
        sample_total_frames: Optional raw sequence length for clamping expansion.

    Returns:
        Deterministically sorted ``CachedMotionEvent`` records. ``seg`` may be
        expanded, ``core_seg`` is always the merged pre-expansion segment, and the
        input text lines and annotation mappings are not mutated.
    """

    clusters = _cluster_payloads_for_sample(act_entries_by_act, gap_threshold_frames=int(gap_threshold_frames))
    if not clusters:
        return []
    allowed_verbs = {str(cl["act"]) for cl in clusters if str(cl.get("act", "")).strip()}

    candidates: List[CachedMotionEvent] = []
    for line_idx, raw_line in enumerate(raw_lines):
        record, events = parse_motion_text_events(
            raw_line,
            file_id=name,
            line_idx=line_idx,
            allowed_verbs=allowed_verbs,
        )
        if not events:
            continue
        aligned = _align_line_events_to_clusters(events, clusters)
        if aligned is None or len(aligned) != len(events):
            continue

        for event_idx, (assigned, ev) in enumerate(zip(aligned, events)):
            if not assigned:
                continue
            occ_score = _score_candidate(
                line_event_count=len(events),
                assigned_cluster_count=len(assigned),
                ev=ev,
            )
            for local_copy_idx, cl in enumerate(assigned):
                ev_dict = ev.to_dict()
                if local_copy_idx > 0:
                    ev_dict['relation_to_prev'] = 'then'
                core_seg = cl['seg']
                seg, was_expanded = expand_segment_to_min_len(
                    core_seg,
                    min_len=int(expand_short_segments_to),
                    total_frames=sample_total_frames,
                )
                candidates.append(
                    CachedMotionEvent(
                        key=make_event_cache_key(str(ev.verb), name, core_seg),
                        split='',
                        act=str(ev.verb),
                        name=name,
                        seg=(int(seg[0]), int(seg[1])),
                        gp=[int(x) for x in cl['gp']],
                        event=ev_dict,
                        source_line_idx=int(line_idx),
                        source_event_idx=int(event_idx),
                        caption=record.caption,
                        f_tag=None,
                        to_tag=None,
                        score=float(occ_score),
                        tag_match='sequence_align',
                        match_mode='sequence_align_raw30',
                        core_seg=(int(core_seg[0]), int(core_seg[1])),
                        seg_was_expanded=bool(was_expanded),
                        seg_expand_target_len=int(expand_short_segments_to),
                    )
                )

    if not candidates:
        return []

    best_by_key: Dict[str, CachedMotionEvent] = {}
    best_sig_by_key: Dict[str, Tuple[Any, ...]] = {}
    for cand in candidates:
        ev = MotionEvent(**cand.event)
        sig = _event_signature(ev)
        prev = best_by_key.get(cand.key)
        if prev is None:
            best_by_key[cand.key] = cand
            best_sig_by_key[cand.key] = sig
            continue
        prev_sig = best_sig_by_key[cand.key]
        if sig == prev_sig:
            if cand.score > prev.score or (cand.score == prev.score and cand.source_line_idx < prev.source_line_idx):
                best_by_key[cand.key] = cand
                best_sig_by_key[cand.key] = sig
            continue
        if cand.score > prev.score or (cand.score == prev.score and cand.source_line_idx < prev.source_line_idx):
            best_by_key[cand.key] = cand
            best_sig_by_key[cand.key] = sig
    ranked = sorted(best_by_key.values(), key=lambda x: (x.name, x.seg[0], x.seg[1], x.source_line_idx))
    return ranked


def load_motion_event_cache(path: str | Path, *, split: Optional[str] = None) -> Dict[str, Any]:
    """Load a motion-event cache JSON payload, optionally filtering its items.

    Args:
        path: Cache JSON path. The expected payload has top-level ``version``,
            ``split``, ``items``, ``stats``, and ``per_act`` fields. Each item is
            keyed by its cache key and follows ``CachedMotionEvent.to_dict()``.
        split: If provided, retain only items whose string-valued ``split`` field
            equals this value; other top-level metadata is left unchanged.

    Returns:
        The decoded payload. Filtering creates a shallow top-level copy and a new
        ``items`` mapping; item dictionaries are not deep-copied.

    Raises:
        OSError: If the file cannot be opened.
        json.JSONDecodeError: If the file is not valid JSON.
    """

    path = Path(path)
    with path.open('r', encoding='utf-8') as f:
        payload = json.load(f)
    items = payload.get('items', {})
    if split is None:
        return payload
    filtered = {k: v for k, v in items.items() if str(v.get('split', '')) == str(split)}
    out = dict(payload)
    out['items'] = filtered
    return out


def save_motion_event_cache(path: str | Path, payload: Dict[str, Any]) -> None:
    """Write a motion-event cache payload as deterministic indented JSON.

    Parent directories are created as needed. The payload is not mutated and must
    already be JSON serializable; keys are sorted and non-ASCII text is escaped.

    Args:
        path: Destination JSON path, overwritten if it exists.
        payload: Cache mapping, conventionally with ``version``, ``split``,
            ``items``, ``stats``, and ``per_act`` fields.

    Raises:
        OSError: If the directory or file cannot be created or written.
        TypeError: If ``payload`` contains non-JSON-serializable values.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=True, indent=2, sort_keys=True)


def event_seg_to_frame_bounds(seg: Sequence[int], seg_scale: int) -> Tuple[int, int]:
    """Scale stored event endpoints for current dataset crop consumers.

    Args:
        seg: Two stored segment indices. Cache builders define these endpoints as
            inclusive raw 30-fps frame indices.
        seg_scale: Integer scale applied independently to both endpoints. This
            function does not resample motion; current Custom138/242 callers use 1.

    Returns:
        ``(start, end)`` integers, with start clamped to zero and end forced to be
        at least ``start + 1``.

    Notes:
        The returned end is not incremented even though cache construction models
        it as inclusive. Current Custom138/242 and evaluator consumers use it as a
        Python-exclusive slice bound, so one stored endpoint frame can be omitted.
        This behavior is preserved for compatibility with existing caches.
    """

    start = max(int(seg[0]) * int(seg_scale), 0)
    end = max(int(seg[1]) * int(seg_scale), start + 1)
    return start, end
