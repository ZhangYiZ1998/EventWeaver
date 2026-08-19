"""Build sequence-level JSONL supervision for Event Duration V2.

Cache events are grouped by source caption, represented in raw 30-fps frame units, and
projected so overlapping events cannot own the same frame within the same active body-part
group. This preserves parallel activity across different groups while producing effective
per-event duration targets.

Inputs: Per-split motion-event cache JSON files, train-cache verb priors, raw motion NPY
    arrays used for total frame counts, and the dataset-path YAML.
Outputs: ``event_dura_v2_sequence_{split}.jsonl`` plus ``build_summary.json``. Each JSONL
    row contains source identity/caption fields, ``total_frames_gt``/``total_dura_gt`` in
    raw frames, a detailed ``events`` list, and planner ``chunks``. The summary records
    paths and per-split filtering/overlap statistics.

Example:
    python common/event_processing/trainfile/tools/build_event_dura_v2_sequence_dataset.py \
        --splits train,val,test
"""

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import yaml

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from newproj.active_parts import PART4_NAMES, gp_any_to_active_parts_mask4
from newproj.data.motion_event_cache import load_motion_event_cache
from newproj.models.event_dura_predictor import UNKNOWN_VERB_KEY, resolve_verb_prior_log_dura
from newproj.text_event_dura_utils import build_chunks_from_events, event_to_text


def parse_args():
    parser = argparse.ArgumentParser('Build event_dura V2 sequence-level dataset')
    parser.add_argument('--splits', type=str, default='train,val,test')
    parser.add_argument('--cache_dir', type=str, default='animation/newproj/motion_event_cache_raw30_v3')
    parser.add_argument('--out_dir', type=str, default='checkpoints/newproj/event_dura_v2_sequence_dataset_raw30')
    parser.add_argument('--max_groups_per_split', type=int, default=-1)
    parser.add_argument('--only_names', type=str, default='', help='Optional comma-separated sample names for quick debugging.')
    return parser.parse_args()


def _datasets_root() -> Path:
    """Return the repository's ``datasets`` directory.

    Notes:
        From either ``trainfile/tools`` or ``trainfile/oneoff``, the repository root is
        ``parents[4]``. The expected ``datasets/configs/datasets.yaml`` is absent from this
        checkout, so correcting this path calculation alone does not make the historical
        entry point runnable.
    """

    return Path(__file__).resolve().parents[4] / "datasets"


def _load_dataset_paths(root: Path) -> Dict[str, Any]:
    cfg_path = root / 'configs' / 'datasets.yaml'
    with cfg_path.open('r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    return cfg['human3d_path']


def _save_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    """Write dictionaries as one ASCII-escaped JSON object per UTF-8 line.

    Args:
        path: Destination JSONL path; missing parent directories are created.
        rows: Sequence-dataset records described by :func:`_build_split_rows`.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + '\n')


def _motion_total_frames(name: str, motion_root: Path, cache: Dict[str, int]) -> Optional[int]:
    """Read and memoize the leading frame dimension of ``<motion_root>/<name>.npy``.

    Returns:
        Raw 30-fps frame count, or ``None`` when the motion file is missing.
    """

    if name in cache:
        return cache[name]
    npy_path = motion_root / f'{name}.npy'
    if not npy_path.exists():
        return None
    arr = np.load(npy_path, mmap_mode='r')
    total = int(arr.shape[0])
    cache[name] = total
    return total


def _frames_duration(num_frames: int) -> int:
    return max(1, int(num_frames))


def _raw_seg_num_frames(seg: Sequence[int]) -> int:
    """Return at least one frame for inclusive raw segment ``[start,end]``."""

    return max(1, int(seg[1]) - int(seg[0]) + 1)


def _build_event_duration_prior_stats_frames(cache_path: str) -> Dict[str, Any]:
    """Estimate robust per-verb duration priors from the training event cache.

    Args:
        cache_path: Motion-event cache JSON. Each usable item has a nonblank event verb
            and inclusive ``seg=[start,end]`` in raw 30-fps frame indices.

    Returns:
        Mapping with per-verb median natural-log frame counts under
        ``verb_prior_log_dura``, integer ``verb_counts``, the global median under
        ``global_prior_log_dura``, and ``duration_unit="frames_30fps"``. The global median
        is also stored under the unknown-verb key as the lookup fallback.

    Raises:
        FileNotFoundError: If ``cache_path`` does not exist.
        RuntimeError: If no valid verb/segment duration is available.
    """

    cache_path = str(cache_path)
    if not os.path.exists(cache_path):
        raise FileNotFoundError(cache_path)

    payload = load_motion_event_cache(cache_path)
    by_verb: Dict[str, List[float]] = {}
    all_logs: List[float] = []
    for item in payload.get("items", {}).values():
        event = item.get("event", {}) or {}
        seg = item.get("seg", None)
        if not event or seg is None:
            continue
        verb = str(event.get("verb", "")).strip().lower()
        if not verb:
            continue
        dura = _raw_seg_num_frames(seg)
        log_dura = math.log(float(dura))
        by_verb.setdefault(verb, []).append(log_dura)
        all_logs.append(log_dura)

    if not all_logs:
        raise RuntimeError(f"No valid raw-frame event durations in {cache_path}")

    priors = {verb: float(np.median(vals)) for verb, vals in by_verb.items() if vals}
    counts = {verb: int(len(vals)) for verb, vals in by_verb.items() if vals}
    global_prior = float(np.median(all_logs))
    priors[UNKNOWN_VERB_KEY] = global_prior
    return {
        "verb_prior_log_dura": priors,
        "verb_counts": counts,
        "global_prior_log_dura": global_prior,
        "duration_unit": "frames_30fps",
    }


def _group_cache_items(items: Dict[str, Any], only_names: Optional[set[str]] = None) -> List[Tuple[Tuple[str, str, int, str], List[Dict[str, Any]]]]:
    """Group cache items by ``(split,name,source_line_idx,caption)`` deterministically."""

    grouped: Dict[Tuple[str, str, int, str], List[Dict[str, Any]]] = defaultdict(list)
    for _, item in items.items():
        name = str(item.get('name', ''))
        if only_names and name not in only_names:
            continue
        key = (
            str(item.get('split', '')),
            name,
            int(item.get('source_line_idx', -1)),
            str(item.get('caption', '')),
        )
        grouped[key].append(item)
    return sorted(grouped.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3]))


def _sort_line_items(items: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(
        [dict(x) for x in items],
        key=lambda x: (
            int(x.get('source_event_idx', -1)),
            int((x.get('seg') or [0, 0])[0]),
            int((x.get('seg') or [0, 0])[1]),
            str(x.get('key', '')),
        ),
    )


def _active_groups_from_gp(gp: Sequence[Any]) -> Tuple[List[bool], List[str]]:
    """Convert a source ``gp`` value to ``mask4=[spine,lhand,rhand,lower]`` and names."""

    mask4 = list(gp_any_to_active_parts_mask4(gp))
    names = [PART4_NAMES[i] for i, flag in enumerate(mask4) if bool(flag)]
    return mask4, names


def _event_center(seg: Sequence[int]) -> float:
    return 0.5 * (float(seg[0]) + float(seg[1]))


def _same_group_overlap_projection(events: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, int]], bool]:
    """Assign each overlapping same-group frame to its nearest event center.

    Args:
        events: Ordered event mappings with inclusive ``raw_seg_frames=[start,end]`` and
            bool ``active_parts_mask4=[spine,lhand,rhand,lower]``.

    Returns:
        A list parallel to ``events`` whose mappings give owned raw-frame counts for every
        mask4 group, and a flag indicating whether any same-group overlap existed before
        projection. Cross-group overlaps are retained. Distance ties go to the earlier
        event in sequence order.
    """
    counts = [{name: 0 for name in PART4_NAMES} for _ in events]
    overlap_before = False

    for group_idx, group_name in enumerate(PART4_NAMES):
        active_event_indices = [i for i, ev in enumerate(events) if bool(ev['active_parts_mask4'][group_idx])]
        if not active_event_indices:
            continue
        min_start = min(int(events[i]['raw_seg_frames'][0]) for i in active_event_indices)
        max_end = max(int(events[i]['raw_seg_frames'][1]) for i in active_event_indices)
        centers = {i: _event_center(events[i]['raw_seg_frames']) for i in active_event_indices}

        for frame in range(int(min_start), int(max_end) + 1):
            covers = [i for i in active_event_indices if int(events[i]['raw_seg_frames'][0]) <= frame <= int(events[i]['raw_seg_frames'][1])]
            if not covers:
                continue
            if len(covers) > 1:
                overlap_before = True
            chosen = min(covers, key=lambda i: (abs(frame - centers[i]), i))
            counts[chosen][group_name] += 1

    return counts, overlap_before


def _build_sequence_events(
    items: Sequence[Dict[str, Any]],
    prior_stats: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Convert one caption's cache items into effective event targets and chunks.

    Args:
        items: Cache entries for one ``(split,name,line,caption)`` group. Stored
            ``seg=[start,end]`` endpoints are inclusive raw 30-fps indices.
        prior_stats: Natural-log frame priors accepted by
            ``resolve_verb_prior_log_dura``; unknown verbs use its global fallback.

    Returns:
        ``(events, meta)``. Each event records source/copy identity, parsed event fields,
        inclusive ``raw_seg_frames``, raw/effective frame durations, ``gp``,
        ``active_parts_mask4=[spine,lhand,rhand,lower]``, per-group owned-frame counts, and
        verb prior in frame/log-frame units. ``meta`` contains event/fanout/overlap flags
        and planner chunks with ``chunk_id``, ``event_indices``, ``mode``, and
        ``source_relation``.

    Notes:
        Effective duration is the maximum owned-frame count over active groups, not the
        sum across groups. If ``build_chunks_from_events`` raises ``ValueError``, the
        fallback emits one serial chunk per event and sets ``chunk_builder_fallback``.
    """

    sorted_items = _sort_line_items(items)
    source_event_counter = Counter(int(x.get('source_event_idx', -1)) for x in sorted_items)
    sequence_events: List[Dict[str, Any]] = []
    copy_counter: Counter[int] = Counter()

    for seq_idx, item in enumerate(sorted_items):
        event = dict(item.get('event', {}) or {})
        seg = item.get('seg', None) or [0, 0]
        gp = list(item.get('gp', []) or [])
        source_event_idx = int(item.get('source_event_idx', -1))
        source_copy_idx = int(copy_counter[source_event_idx])
        copy_counter[source_event_idx] += 1
        active_mask4, active_groups = _active_groups_from_gp(gp)
        verb = str(event.get('verb', '')).strip().lower()
        prior_log = float(resolve_verb_prior_log_dura(prior_stats, verb))
        sequence_events.append(
            {
                'event_idx': int(seq_idx),
                'source_event_idx': int(source_event_idx),
                'source_copy_idx': int(source_copy_idx),
                'source_kind': 'expanded_copy' if source_event_counter[source_event_idx] > 1 else 'direct',
                'cache_key': str(item.get('key', '')),
                'verb': verb,
                'modifier_text': str(event.get('modifier_text', '')),
                'relation_to_prev': event.get('relation_to_prev', None),
                'slots': dict(event.get('slots', {}) or {}),
                'parts_hint': list(event.get('parts_hint', []) or []),
                'event_text': event_to_text(event),
                'raw_seg_frames': [int(seg[0]), int(seg[1])],
                'raw_event_frames': _raw_seg_num_frames(seg),
                'raw_event_dura': _raw_seg_num_frames(seg),
                'gp': [int(x) for x in gp],
                'active_parts_mask4': [bool(x) for x in active_mask4],
                'active_groups': list(active_groups),
                'verb_prior_dura': float(np.exp(prior_log)),
                'verb_prior_log_dura': float(prior_log),
                'event': event,
            }
        )

    group_counts, overlap_before = _same_group_overlap_projection(sequence_events)
    for ev, per_group in zip(sequence_events, group_counts):
        ev['effective_frames_by_group'] = {k: int(v) for k, v in per_group.items()}
        ev['effective_event_frames'] = int(max(per_group.values()) if per_group else 0)
        ev['effective_event_dura'] = int(_frames_duration(ev['effective_event_frames'])) if ev['effective_event_frames'] > 0 else 0

    repeated_verbs = len({ev['verb'] for ev in sequence_events}) < len(sequence_events)
    expanded_event_count = sum(1 for ev in sequence_events if ev['source_kind'] == 'expanded_copy')
    has_source_event_fanout = len({ev['source_event_idx'] for ev in sequence_events}) < len(sequence_events)

    chunk_input = []
    for ev in sequence_events:
        chunk_input.append(
            {
                'verb': ev['verb'],
                'modifier_text': ev['modifier_text'],
                'relation_to_prev': ev['relation_to_prev'],
                'slots': ev['slots'],
                'parts_hint': ev['parts_hint'],
            }
        )
    chunk_builder_fallback = False
    try:
        ordered_events, chunks = build_chunks_from_events(chunk_input)
    except ValueError:
        chunk_builder_fallback = True
        ordered_events = []
        chunks = []
        for idx, ev in enumerate(chunk_input):
            rel = ev.get('relation_to_prev', None)
            ordered_events.append(
                {
                    **ev,
                    'event_id': int(idx),
                    'relation_to_prev': rel,
                }
            )
            chunks.append(
                {
                    'chunk_id': int(idx),
                    'events': [int(idx)],
                    'mode': 'serial',
                    'source_relation': str(rel if rel is not None else 'none'),
                }
            )
    chunk_payload = []
    for ch in chunks:
        chunk_payload.append(
            {
                'chunk_id': int(ch['chunk_id']),
                'event_indices': [int(x) for x in ch['events']],
                'mode': str(ch['mode']),
                'source_relation': str(ch['source_relation']),
            }
        )

    meta = {
        'num_events': int(len(sequence_events)),
        'repeated_verbs': bool(repeated_verbs),
        'expanded_event_count': int(expanded_event_count),
        'same_group_overlap_before': bool(overlap_before),
        'same_group_overlap_after': False,
        'has_source_event_fanout': bool(has_source_event_fanout),
        'chunk_builder_fallback': bool(chunk_builder_fallback),
        'chunks': chunk_payload,
    }
    return sequence_events, meta


def _build_split_rows(
    *,
    split: str,
    cache_path: Path,
    motion_root: Path,
    prior_stats: Dict[str, Any],
    max_groups_per_split: int,
    only_names: Optional[set[str]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build sequence JSONL rows and filtering statistics for one split.

    Args:
        split: Requested split label used only when a cache group has no split value.
        cache_path: Motion-event cache JSON for the split.
        motion_root: Directory containing ``<name>.npy`` raw motion arrays.
        prior_stats: Train-derived per-verb natural-log frame priors.
        max_groups_per_split: Positive values truncate deterministic grouped input order.
        only_names: Optional sample-name allowlist; ``None`` keeps every name.

    Returns:
        ``(rows, stats)``. Each row has ``split``, ``name``, ``source_line_idx``,
        ``caption``, ``line_key``, integer raw-frame ``total_frames_gt`` and
        ``total_dura_gt``, ``duration_unit="frames_30fps"``, ``num_events``, ``events``,
        and ``chunks``. ``stats`` counts retained/dropped groups and reports mean event
        count/effective duration.
    """

    payload = load_motion_event_cache(cache_path)
    grouped = _group_cache_items(payload.get('items', {}), only_names=only_names)
    if int(max_groups_per_split) > 0:
        grouped = grouped[: int(max_groups_per_split)]

    total_frames_cache: Dict[str, int] = {}
    rows: List[Dict[str, Any]] = []
    stats = {
        'groups_total': len(grouped),
        'groups_kept': 0,
        'groups_dropped_missing_motion': 0,
        'groups_dropped_empty_sequence': 0,
        'groups_with_overlap_before': 0,
        'groups_with_overlap_after': 0,
        'groups_with_expanded_copy': 0,
        'groups_with_repeated_verbs': 0,
        'groups_with_source_event_fanout': 0,
        'groups_with_chunk_builder_fallback': 0,
        'mean_events_per_group': 0.0,
        'mean_effective_event_dura': 0.0,
    }

    total_events = 0
    total_effective_dura = 0

    for (group_split, name, line_idx, caption), items in grouped:
        total_frames_gt = _motion_total_frames(name, motion_root, total_frames_cache)
        if total_frames_gt is None:
            stats['groups_dropped_missing_motion'] += 1
            continue

        events, meta = _build_sequence_events(items, prior_stats=prior_stats)
        if not events or not any(int(ev.get('effective_event_frames', 0)) > 0 for ev in events):
            stats['groups_dropped_empty_sequence'] += 1
            continue

        total_dura_gt = int(_frames_duration(total_frames_gt))
        rows.append(
            {
                'split': str(group_split or split),
                'name': str(name),
                'source_line_idx': int(line_idx),
                'caption': str(caption),
                'line_key': f'{name}:{line_idx}',
                'total_frames_gt': int(total_frames_gt),
                'total_dura_gt': int(total_dura_gt),
                'duration_unit': 'frames_30fps',
                'num_events': int(meta['num_events']),
                'events': events,
                'chunks': list(meta['chunks']),
            }
        )

        stats['groups_kept'] += 1
        stats['groups_with_overlap_before'] += int(bool(meta['same_group_overlap_before']))
        stats['groups_with_overlap_after'] += int(bool(meta['same_group_overlap_after']))
        stats['groups_with_expanded_copy'] += int(int(meta['expanded_event_count']) > 0)
        stats['groups_with_repeated_verbs'] += int(bool(meta['repeated_verbs']))
        stats['groups_with_source_event_fanout'] += int(bool(meta['has_source_event_fanout']))
        stats['groups_with_chunk_builder_fallback'] += int(bool(meta['chunk_builder_fallback']))
        total_events += int(meta['num_events'])
        total_effective_dura += sum(int(ev['effective_event_dura']) for ev in events)

    if stats['groups_kept'] > 0:
        stats['mean_events_per_group'] = float(total_events) / float(stats['groups_kept'])
    if total_events > 0:
        stats['mean_effective_event_dura'] = float(total_effective_dura) / float(total_events)
    return rows, stats


def main():
    """Build requested split JSONL files and the aggregate build-summary JSON.

    Verb priors always come from ``motion_event_cache_train.json``. Missing motion arrays
    and groups with no positive effective event are counted and skipped; chunk-construction
    failures use the serial fallback documented by :func:`_build_sequence_events`.
    """

    args = parse_args()
    root = _datasets_root()
    path_cfg = _load_dataset_paths(root)
    motion_root = Path(path_cfg['12d'])
    cache_dir = root / args.cache_dir
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    train_cache_for_priors = cache_dir / 'motion_event_cache_train.json'
    prior_stats = _build_event_duration_prior_stats_frames(str(train_cache_for_priors))
    only_names = {x.strip() for x in str(args.only_names).split(',') if x.strip()}
    if not only_names:
        only_names = None

    summary = {
        'cache_dir': str(cache_dir),
        'motion_root': str(motion_root),
        'duration_unit': 'frames_30fps',
        'splits': {},
        'note': 'Sequence-level builder for Event Dura V2 in raw30 frame units. Active groups come from gp. Effective event dura uses same-group overlap projection.',
    }

    for split in [s.strip() for s in str(args.splits).split(',') if s.strip()]:
        cache_path = cache_dir / f'motion_event_cache_{split}.json'
        rows, stats = _build_split_rows(
            split=split,
            cache_path=cache_path,
            motion_root=motion_root,
            prior_stats=prior_stats,
            max_groups_per_split=int(args.max_groups_per_split),
            only_names=only_names,
        )
        out_path = out_dir / f'event_dura_v2_sequence_{split}.jsonl'
        _save_jsonl(out_path, rows)
        summary['splits'][split] = {
            'jsonl': str(out_path),
            **stats,
        }
        print(json.dumps({'split': split, **stats}, ensure_ascii=True, indent=2))

    with (out_dir / 'build_summary.json').open('w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=True, indent=2)


if __name__ == '__main__':
    main()
