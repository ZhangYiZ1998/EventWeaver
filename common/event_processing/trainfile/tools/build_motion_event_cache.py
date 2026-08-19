"""Build split-specific MotionEvent caches from traindis annotations and text.

The builder reads HumanML3D split lists, a traindis pickle, and HumanML3D text
records, then aligns parsed events with same-verb annotation clusters. Cache keys
are ``act|name|core_start|core_end``. Stored ``seg`` and ``core_seg`` use inclusive
raw 30-fps endpoints; they are not Python half-open crop bounds. Traindis
``mask5=[spine,lhand,rhand,lower,root_or_turn]`` inputs are normalized to
``mask6=[spine,lhand,rhand,lleg,rleg,root]`` in serialized ``gp`` fields.

Each requested split writes ``motion_event_cache_<split>.json`` with top-level
``version``, ``split``, ``items``, ``stats``, and ``per_act`` mappings. Mirrored
``M{id}`` samples may enter train through their base ID but are always excluded
from validation and test.

Example:
    python common/event_processing/trainfile/tools/build_motion_event_cache.py \\
        --splits train,val,test --out_dir animation/newproj/motion_event_cache
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from data.datasetutil import read_split_names
from newproj.data.motion_event_cache import (
    DEFAULT_GAP_THRESHOLD_FRAMES,
    EVENT_CACHE_VERSION,
    select_high_confidence_events_from_lines,
    save_motion_event_cache,
)
from newproj.data.traindis_utils import load_traindis_dict, resolve_traindis_path


def _datasets_root() -> Path:
    """Resolve ``datasets/`` from this script's fixed repository location."""

    # An ancestor search no longer works because event_processing and datasets
    # are siblings after the repository reorganization.
    return Path(__file__).resolve().parents[4] / "datasets"


def _resolve_split_file(root: Path, split: str) -> Path:
    split_dir = root / 'HumanML3D' / 'split'
    names, files = read_split_names(split_dir, 'human3d', split)
    return names, [Path(p) for p in files]


def _read_split_names(root: Path, split: str):
    split_names, split_paths = _resolve_split_file(root, split)
    print(f'Using split file(s) for cache build [{split}]: {[str(p) for p in split_paths]}')
    return set(split_names)


def _load_act_segments(root: Path, traindis_path: str | None = None):
    path = Path(traindis_path) if traindis_path else resolve_traindis_path(prefer_new=True)
    if not path.is_absolute():
        path = (root / path).resolve() if not str(path).startswith(str(root)) else path
    return load_traindis_dict(path)


def _text_path(root: Path, name: str) -> Path:
    return root / 'HumanML3D' / 'texts' / f'{name}.txt'


def _is_mirror_name(name: str) -> bool:
    return str(name).startswith('M') and len(str(name)) > 1


def _base_name(name: str) -> str:
    name = str(name)
    return name[1:] if _is_mirror_name(name) else name


def _group_sample_entries(act_dic, split_names, *, split: str, include_train_mirror: bool):
    """Filter traindis rows into per-sample, per-verb annotation groups.

    Args:
        act_dic: Pickle payload mapping verbs to annotation dictionaries with
            ``name``, inclusive raw-30-fps ``seg``, and ``gp`` masks.
        split_names: Motion IDs in the selected HumanML3D split.
        split: One split label, normally ``train``, ``val``, or ``test``.
        include_train_mirror: Admit ``M{id}`` rows through the base ``id`` only
            for train. This flag never enables mirrors in validation or test.

    Returns:
        ``(sample_map, total_candidates, mirror_candidates)``. ``sample_map`` is
        ``name -> verb -> [{seg, gp}, ...]`` and retains the input mask layout for
        later normalization by the cache selector.
    """
    sample_map = defaultdict(lambda: defaultdict(list))
    total = 0
    mirror_total = 0
    allow_mirror = bool(include_train_mirror) and str(split) == 'train'
    for act, entries in act_dic.items():
        if not isinstance(entries, (list, tuple)):
            continue
        for md in entries:
            if not isinstance(md, dict):
                continue
            name = md.get('name')
            seg = md.get('seg')
            gp = md.get('gp')
            if name is None or seg is None or gp is None:
                continue
            name = str(name)
            is_mirror = _is_mirror_name(name)
            if is_mirror:
                if not allow_mirror:
                    continue
                # HumanML split files normally contain only the original id.
                # Let M{id} train examples through when their base id belongs
                # to train, while keeping val/test mirror-free.
                if name not in split_names and _base_name(name) not in split_names:
                    continue
            elif name not in split_names:
                continue
            sample_map[name][str(act)].append({'seg': seg, 'gp': gp})
            total += 1
            if is_mirror:
                mirror_total += 1
    return sample_map, total, mirror_total


def build_cache_for_split(
    root: Path,
    split: str,
    gap_threshold_frames: int = DEFAULT_GAP_THRESHOLD_FRAMES,
    traindis_path: str | None = None,
    expand_short_segments_to: int = 0,
    default_total_frames: int = 300,
    include_train_mirror: bool = True,
):
    """Build one JSON-serializable event-cache payload.

    Args:
        root: Dataset directory containing ``HumanML3D`` and cache resources.
        split: Split label resolved through HumanML3D split files.
        gap_threshold_frames: Merge threshold on inclusive annotation endpoints,
            measured in raw 30-fps frames. The default 30 is about one second.
        traindis_path: Optional traindis pickle path; the shared resolver supplies
            a fallback when omitted. Its schema is ``verb -> [{name, seg, gp}]``.
        expand_short_segments_to: Minimum inclusive output-window length in raw
            frames. ``core_seg`` preserves the unexpanded cluster.
        default_total_frames: Fallback raw motion length used to clamp segment
            expansion because this builder does not load motion arrays.
        include_train_mirror: Include ``M{id}`` only when building train and its
            base ID is in the split.

    Returns:
        Mapping with ``version``, ``split``, ``items``, ``stats``, and ``per_act``.
        Each item contains event/text provenance, inclusive raw-frame ``seg`` and
        ``core_seg``, and integer ``gp`` in
        ``mask6=[spine,lhand,rhand,lleg,rleg,root]``. Consumers that crop arrays
        must explicitly convert the inclusive end to a half-open slice bound.
    """
    split_names = _read_split_names(root, split)
    act_dic = _load_act_segments(root, traindis_path=traindis_path)
    sample_map, total_candidates, mirror_candidates = _group_sample_entries(
        act_dic,
        split_names,
        split=str(split),
        include_train_mirror=bool(include_train_mirror),
    )

    items = {}
    stats = {
        'split': split,
        'total_candidates': int(total_candidates),
        'samples_considered': int(len(sample_map)),
        'samples_with_text': 0,
        'kept': 0,
        'missing_text': 0,
        'no_match': 0,
        'gap_threshold_frames': int(gap_threshold_frames),
        'expand_short_segments_to': int(expand_short_segments_to),
        'default_total_frames': int(default_total_frames),
        'expanded_segments': 0,
        'include_train_mirror': bool(include_train_mirror),
        'mirror_candidates': int(mirror_candidates),
        'mirror_samples_considered': int(sum(1 for name in sample_map if _is_mirror_name(name))),
        'mirror_kept': 0,
    }
    per_act = defaultdict(lambda: {'total': 0, 'kept': 0})

    for name, act_entries_by_act in sample_map.items():
        for act, entries in act_entries_by_act.items():
            per_act[act]['total'] += len(entries)
        text_path = _text_path(root, name)
        if not text_path.exists():
            stats['missing_text'] += 1
            continue
        stats['samples_with_text'] += 1
        with text_path.open('r', encoding='utf-8') as f:
            raw_lines = list(f)
        sample_total_frames = int(default_total_frames) if int(default_total_frames) > 0 else None
        chosen = select_high_confidence_events_from_lines(
            raw_lines=raw_lines,
            name=name,
            act_entries_by_act=act_entries_by_act,
            gap_threshold_frames=int(gap_threshold_frames),
            expand_short_segments_to=int(expand_short_segments_to),
            sample_total_frames=sample_total_frames,
        )
        if not chosen:
            stats['no_match'] += 1
            continue
        for cand in chosen:
            cand.split = split
            items[cand.key] = cand.to_dict()
            stats['kept'] += 1
            if _is_mirror_name(cand.name):
                stats['mirror_kept'] += 1
            if bool(cand.seg_was_expanded):
                stats['expanded_segments'] += 1
            per_act[cand.act]['kept'] += 1

    stats['keep_ratio'] = float(stats['kept']) / float(max(stats['total_candidates'], 1))
    per_act_out = {}
    for act, rec in sorted(per_act.items()):
        total = int(rec['total'])
        kept = int(rec['kept'])
        per_act_out[act] = {
            'total': total,
            'kept': kept,
            'keep_ratio': float(kept) / float(max(total, 1)),
        }
    return {
        'version': EVENT_CACHE_VERSION,
        'split': split,
        'items': items,
        'stats': stats,
        'per_act': per_act_out,
    }


def parse_args():
    parser = argparse.ArgumentParser('Build offline MotionEvent cache for event-conditioned training (raw 30fps segs)')
    parser.add_argument('--splits', type=str, default='train,val', help='Comma-separated splits, e.g. train,val')
    parser.add_argument('--out_dir', type=str, default='animation/newproj/motion_event_cache')
    parser.add_argument('--gap_threshold_frames', type=int, default=DEFAULT_GAP_THRESHOLD_FRAMES)
    parser.add_argument('--traindis_path', type=str, default='')
    parser.add_argument(
        '--expand_short_segments_to',
        type=int,
        default=0,
        help='If >0, expand cached seg to at least this many inclusive frames while preserving core_seg.',
    )
    parser.add_argument(
        '--default_total_frames',
        type=int,
        default=300,
        help='Upper clamp for segment expansion when raw motion length is not loaded.',
    )
    parser.add_argument(
        '--include_train_mirror',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='If enabled, train split also builds M{id} mirror events when the base id is in train. Mirrors are always excluded from val/test.',
    )
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    root = _datasets_root()
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in [s.strip() for s in args.splits.split(',') if s.strip()]:
        payload = build_cache_for_split(
            root,
            split,
            gap_threshold_frames=int(args.gap_threshold_frames),
            traindis_path=(args.traindis_path or None),
            expand_short_segments_to=int(args.expand_short_segments_to),
            default_total_frames=int(args.default_total_frames),
            include_train_mirror=bool(args.include_train_mirror),
        )
        out_path = out_dir / f'motion_event_cache_{split}.json'
        save_motion_event_cache(out_path, payload)
        print(json.dumps({'split': split, **payload['stats']}, ensure_ascii=True, indent=2))
        print(f'saved: {out_path}')
