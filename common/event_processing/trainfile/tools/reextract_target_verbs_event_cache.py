"""Re-extract selected verbs and replace only their event-cache records.

This migration reads all three cache JSONs, HumanML3D split IDs and text files,
and a traindis pickle. Non-target records remain in their original splits. Target
verbs are reparsed from non-mirrored motions, grouped by motion ID to prevent
cross-split leakage, assigned with a total/verb-balance objective, and then given
train-only ``M{id}`` augmentation. Traindis
``mask5=[spine,lhand,rhand,lower,root_or_turn]`` is normalized by the shared
selector to ``mask6=[spine,lhand,rhand,lleg,rleg,root]``.

It writes three standard MotionEvent cache JSON files plus
``target_verb_reextract_report.json``. Stored ``seg``/``core_seg`` endpoints are
inclusive raw 30-fps indices, not Python half-open crop bounds. In-place writes
can create timestamped backups; ``--dry_run`` still writes the report but does not
write cache JSONs.

Example:
    python common/event_processing/trainfile/tools/reextract_target_verbs_event_cache.py \\
        --verbs cross,balance,twist,spread,bounce,fall --dry_run
"""

import argparse
import copy
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from data.datasetutil import read_split_names
from newproj.data.motion_event_cache import (
    DEFAULT_GAP_THRESHOLD_FRAMES,
    EVENT_CACHE_VERSION,
    select_high_confidence_events_from_lines,
    save_motion_event_cache,
)
from newproj.data.traindis_utils import load_traindis_dict, resolve_traindis_path
from newproj.tools.rebuild_event_cache_verb_stratified_split import _assign_groups
from newproj.trainfile.tools.augment_train_event_cache_mirror import (
    _base_name,
    _build_mirror_events,
    _collect_train_base_ids,
    _group_mirror_entries,
    _is_mirror_name,
)

SPLITS = ("train", "val", "test")
DEFAULT_TARGET_VERBS = ("cross", "balance", "twist", "spread", "bounce", "fall")


def _datasets_root() -> Path:
    """Resolve ``datasets/`` from this script's fixed repository location."""

    # An ancestor search no longer works because event_processing and datasets
    # are siblings after the repository reorganization.
    return Path(__file__).resolve().parents[4] / "datasets"


def _resolve_path(root: Path, path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    candidates = [
        Path.cwd() / path,
        root / path,
        root.parent / path,
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return root / path


def _load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _backup(path: Path, *, tag: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = path.with_name(f"{path.stem}.{tag}_{stamp}{path.suffix}")
    shutil.copy2(path, backup_path)
    return backup_path


def _text_path(root: Path, name: str) -> Path:
    return root / "HumanML3D" / "texts" / f"{name}.txt"


def _split_union_names(root: Path) -> set:
    split_dir = root / "HumanML3D" / "split"
    out = set()
    for split in SPLITS:
        names, _paths = read_split_names(split_dir, "human3d", split)
        out.update(str(x) for x in names if str(x).strip())
    return out


def _load_act_segments(root: Path, traindis_path: str | None):
    path = Path(traindis_path) if traindis_path else resolve_traindis_path(prefer_new=True)
    if not path.is_absolute():
        path = (root / path).resolve() if not str(path).startswith(str(root)) else path
    return load_traindis_dict(path)


def _parse_key(key: str) -> Tuple[str, str]:
    parts = str(key).split("|")
    if len(parts) < 2:
        raise ValueError(f"Invalid event key: {key}")
    return parts[0], parts[1]


def _load_source_payloads(cache_dir: Path):
    """Load train/validation/test MotionEvent cache JSON mappings."""
    payloads = {}
    for split in SPLITS:
        path = cache_dir / f"motion_event_cache_{split}.json"
        payloads[split] = _load_json(path)
    return payloads


def _collect_non_target_items(source_payloads: Dict[str, dict], target_verbs: set):
    """Partition source records by the verb encoded in each event key.

    Args:
        source_payloads: Split-keyed cache mappings with dictionary ``items``.
        target_verbs: Key-prefix verbs to remove and rebuild.

    Returns:
        ``(kept, dropped)`` dictionaries keyed by split and then event key. The
        original record objects are retained by reference and are not mutated.
    """
    kept = {split: {} for split in SPLITS}
    dropped = {split: {} for split in SPLITS}
    for split in SPLITS:
        items = source_payloads[split].get("items", {})
        for key, item in items.items():
            verb, _motion_id = _parse_key(key)
            if verb in target_verbs:
                dropped[split][key] = item
            else:
                kept[split][key] = item
    return kept, dropped


def _group_target_base_entries(act_dic, *, allowed_names: set, target_verbs: set):
    """Collect non-mirrored target annotations eligible for re-extraction.

    Args:
        act_dic: Traindis mapping ``verb -> [{name, seg, gp}, ...]`` where ``seg``
            has inclusive raw-30-fps endpoints and ``gp`` may be mask5 or mask6.
        allowed_names: Union of motion IDs present in current HumanML3D splits.
        target_verbs: Verbs to rebuild.

    Returns:
        ``(sample_map, candidate_count)`` with annotations nested by motion ID and
        verb. Mirror rows are deliberately excluded until the final train split is
        known.
    """
    sample_map = defaultdict(lambda: defaultdict(list))
    total = 0
    for act, entries in act_dic.items():
        act = str(act)
        if act not in target_verbs:
            continue
        if not isinstance(entries, (list, tuple)):
            continue
        for md in entries:
            if not isinstance(md, dict):
                continue
            name = str(md.get("name", "") or "")
            if not name or _is_mirror_name(name):
                continue
            if name not in allowed_names:
                continue
            seg = md.get("seg")
            gp = md.get("gp")
            if seg is None or gp is None:
                continue
            sample_map[name][act].append({"seg": seg, "gp": gp})
            total += 1
    return sample_map, total


def _build_target_base_events(
    *,
    root: Path,
    sample_map,
    gap_threshold_frames: int,
    expand_short_segments_to: int,
    default_total_frames: int,
):
    """Align target annotations with text for non-mirrored motions.

    Args:
        root: Dataset root containing HumanML3D text files.
        sample_map: Nested annotations returned by
            ``_group_target_base_entries``.
        gap_threshold_frames: Same-verb merge threshold on inclusive endpoints in
            raw 30-fps frames.
        expand_short_segments_to: Minimum inclusive cached length in raw frames;
            zero disables expansion while ``core_seg`` always preserves the core.
        default_total_frames: Fallback raw sequence length used to clamp expansion.

    Returns:
        ``(items, stats, per_act)``. Items use inclusive ``seg``/``core_seg`` and
        ``mask6=[spine,lhand,rhand,lleg,rleg,root]``; stats summarize sample/text/
        match/expansion counts and ``per_act`` is a verb counter.
    """
    items = {}
    stats = {
        "samples_considered": int(len(sample_map)),
        "samples_with_text": 0,
        "missing_text": 0,
        "no_match": 0,
        "kept": 0,
        "expanded_segments": 0,
    }
    per_act = Counter()
    for name, act_entries_by_act in sample_map.items():
        path = _text_path(root, name)
        if not path.exists():
            stats["missing_text"] += 1
            continue
        stats["samples_with_text"] += 1
        raw_lines = path.read_text(encoding="utf-8").splitlines()
        chosen = select_high_confidence_events_from_lines(
            raw_lines=raw_lines,
            name=name,
            act_entries_by_act=act_entries_by_act,
            gap_threshold_frames=int(gap_threshold_frames),
            expand_short_segments_to=int(expand_short_segments_to),
            sample_total_frames=int(default_total_frames) if int(default_total_frames) > 0 else None,
        )
        if not chosen:
            stats["no_match"] += 1
            continue
        for cand in chosen:
            rec = cand.to_dict()
            items[cand.key] = rec
            stats["kept"] += 1
            if bool(cand.seg_was_expanded):
                stats["expanded_segments"] += 1
            per_act[str(cand.act)] += 1
    return items, stats, per_act


def _group_items_by_motion(items: Dict[str, dict]):
    """Group event-keyed records by motion ID for leakage-free assignment.

    Returns:
        List of ``{motion_id, items, verbs}`` mappings, where ``items`` contains
        ``(event_key, record)`` pairs and ``verbs`` is a ``Counter``.

    Raises:
        ValueError: If any event key lacks the ``verb|motion_id`` prefix.
    """
    groups = {}
    for key, item in items.items():
        verb, motion_id = _parse_key(key)
        rec = groups.setdefault(motion_id, {"motion_id": motion_id, "items": [], "verbs": Counter()})
        rec["items"].append((key, item))
        rec["verbs"][verb] += 1
    return list(groups.values())


def _build_payload(split: str, split_items: Dict[str, dict], source_stats: Dict[str, dict]):
    """Build the final standard cache envelope for one split.

    Args:
        split: Destination split label.
        split_items: Event-keyed records after target replacement and mirror
            augmentation. Frame segments remain inclusive raw-30-fps endpoints.
        source_stats: Original split stats used to retain the first available
            default-frame, expansion, and gap-threshold settings.

    Returns:
        JSON-compatible mapping with sorted ``items``, ``per_act``, ``split``,
        recomputed ``stats``, and ``version``.
    """
    per_act_raw = Counter()
    expanded = 0
    motion_ids = set()
    mirror_items_total = 0
    for key, item in split_items.items():
        verb, motion_id = _parse_key(key)
        act = str(item.get("act", verb))
        per_act_raw[act] += 1
        name = str(item.get("name", motion_id))
        motion_ids.add(name)
        if bool(item.get("seg_was_expanded", False)):
            expanded += 1
        if _is_mirror_name(name):
            mirror_items_total += 1
    per_act = {
        verb: {
            "total": int(count),
            "kept": int(count),
            "keep_ratio": 1.0,
        }
        for verb, count in sorted(per_act_raw.items())
    }
    stats = {
        "split": split,
        "kept": int(len(split_items)),
        "total_candidates": int(len(split_items)),
        "keep_ratio": 1.0,
        "verbs": int(len(per_act)),
        "motion_ids": int(len(motion_ids)),
        "expanded_segments": int(expanded),
        "mirror_items_total": int(mirror_items_total),
        "split_method": "target_verb_partial_reextract_with_train_mirror",
    }
    for key in ("default_total_frames", "expand_short_segments_to", "gap_threshold_frames"):
        vals = [s.get(key) for s in source_stats.values() if isinstance(s, dict) and key in s]
        if vals:
            stats[key] = vals[0]
    return {
        "items": dict(sorted(split_items.items())),
        "per_act": per_act,
        "split": split,
        "stats": stats,
        "version": int(EVENT_CACHE_VERSION),
    }


def parse_args():
    parser = argparse.ArgumentParser("Partially re-extract target verbs in motion event cache and rebuild split/train-mirror consistently.")
    parser.add_argument("--cache_dir", default="animation/newproj/motion_event_cache_raw30_v3")
    parser.add_argument("--output_dir", default="", help="If set, write rebuilt jsons to a new directory instead of modifying cache_dir in place.")
    parser.add_argument("--traindis_path", default="HumanML3D/traindis5_dic.pkl")
    parser.add_argument("--verbs", default=",".join(DEFAULT_TARGET_VERBS))
    parser.add_argument("--seed", type=int, default=20260502)
    parser.add_argument("--ratios", nargs=3, type=float, default=[0.8, 0.1, 0.1])
    parser.add_argument("--total_weight", type=float, default=20.0)
    parser.add_argument("--verb_weight", type=float, default=1.0)
    parser.add_argument("--improve_passes", type=int, default=5)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--no_backup", action="store_true")
    return parser.parse_args()


def main():
    """Re-extract targets, stratify by motion, augment train, and serialize."""
    args = parse_args()
    root = _datasets_root()
    cache_dir = _resolve_path(root, args.cache_dir)
    output_dir = _resolve_path(root, args.output_dir) if str(args.output_dir).strip() else cache_dir
    target_verbs = {x.strip() for x in str(args.verbs).split(",") if x.strip()}
    if not target_verbs:
        raise ValueError("No target verbs provided.")

    source_payloads = _load_source_payloads(cache_dir)
    source_stats = {split: source_payloads[split].get("stats", {}) for split in SPLITS}
    kept_items_by_split, dropped_items_by_split = _collect_non_target_items(source_payloads, target_verbs)
    allowed_names = _split_union_names(root)
    act_dic = _load_act_segments(root, args.traindis_path or None)
    sample_map, target_candidates = _group_target_base_entries(
        act_dic,
        allowed_names=allowed_names,
        target_verbs=target_verbs,
    )
    base_items, base_stats, _per_act = _build_target_base_events(
        root=root,
        sample_map=sample_map,
        gap_threshold_frames=int(source_stats["train"].get("gap_threshold_frames", DEFAULT_GAP_THRESHOLD_FRAMES)),
        expand_short_segments_to=int(source_stats["train"].get("expand_short_segments_to", 0)),
        default_total_frames=int(source_stats["train"].get("default_total_frames", 300)),
    )

    groups = _group_items_by_motion(base_items)
    ratios = [float(x) for x in args.ratios]
    ratio_sum = sum(ratios)
    ratios = [x / ratio_sum for x in ratios]
    assignment, counts_total, counts_verb, verb_totals, target_total, target_verb, objective = _assign_groups(
        groups,
        ratios,
        int(args.seed),
        total_weight=float(args.total_weight),
        verb_weight=float(args.verb_weight),
        improve_passes=int(args.improve_passes),
    )
    groups_by_id = {g["motion_id"]: g for g in groups}
    rebuilt_target_by_split = {split: {} for split in SPLITS}
    for motion_id, split in assignment.items():
        for key, item in groups_by_id[motion_id]["items"]:
            rec = copy.deepcopy(item)
            rec["split"] = split
            rebuilt_target_by_split[split][key] = rec

    # Build mirrors only after motion-level assignment so a base ID cannot leak
    # from validation/test into augmented training data.
    train_payload_no_mirror = {"items": rebuilt_target_by_split["train"]}
    train_base_ids = _collect_train_base_ids(root, train_payload_no_mirror, None)
    sample_map_m, mirror_candidates = _group_mirror_entries(
        act_dic,
        train_base_ids=train_base_ids,
        kept_verbs=target_verbs,
    )
    mirror_items, mirror_stats = _build_mirror_events(
        root=root,
        sample_map=sample_map_m,
        gap_threshold_frames=int(source_stats["train"].get("gap_threshold_frames", DEFAULT_GAP_THRESHOLD_FRAMES)),
        expand_short_segments_to=int(source_stats["train"].get("expand_short_segments_to", 0)),
        default_total_frames=int(source_stats["train"].get("default_total_frames", 300)),
    )
    existing_train_keys = set(rebuilt_target_by_split["train"])
    mirror_add = {k: v for k, v in mirror_items.items() if k not in existing_train_keys}
    for key, item in mirror_add.items():
        rec = copy.deepcopy(item)
        rec["split"] = "train"
        rebuilt_target_by_split["train"][key] = rec

    final_split_items = {split: {} for split in SPLITS}
    for split in SPLITS:
        final_split_items[split].update(kept_items_by_split[split])
        final_split_items[split].update(rebuilt_target_by_split[split])

    report = {
        "cache_dir": str(cache_dir),
        "output_dir": str(output_dir),
        "target_verbs": sorted(target_verbs),
        "source_target_items_removed": {split: int(len(dropped_items_by_split[split])) for split in SPLITS},
        "non_target_items_kept": {split: int(len(kept_items_by_split[split])) for split in SPLITS},
        "target_base_candidates": int(target_candidates),
        "target_base_items_kept": int(len(base_items)),
        "target_base_stats": base_stats,
        "target_split_counts_before_mirror": {split: int(len(rebuilt_target_by_split[split]) - (len(mirror_add) if split == "train" else 0)) for split in SPLITS},
        "mirror_candidates": int(mirror_candidates),
        "mirror_extracted": int(len(mirror_items)),
        "mirror_added_train": int(len(mirror_add)),
        "target_split_counts_after_mirror": {split: int(len(rebuilt_target_by_split[split])) for split in SPLITS},
        "total_weight": float(args.total_weight),
        "verb_weight": float(args.verb_weight),
        "improve_passes": int(args.improve_passes),
        "objective": float(objective),
        "target_total": {k: float(v) for k, v in target_total.items()},
        "actual_total": {k: int(v) for k, v in counts_total.items()},
        "verb_totals": {k: int(v) for k, v in sorted(verb_totals.items())},
        "counts_verb": {split: {k: int(v) for k, v in sorted(counts_verb[split].items())} for split in SPLITS},
        "final_split_sizes": {split: int(len(final_split_items[split])) for split in SPLITS},
        "mirror_stats": mirror_stats,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "target_verb_reextract_report.json"
    if bool(args.dry_run):
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        print("[target-verb-reextract] dry_run: no cache json written")
        return

    backups = []
    for split in SPLITS:
        out_path = output_dir / f"motion_event_cache_{split}.json"
        if output_dir.resolve() == cache_dir.resolve():
            if out_path.exists() and not bool(args.no_backup):
                backups.append(str(_backup(out_path, tag="before_target_verb_reextract")))
        payload = _build_payload(split, final_split_items[split], source_stats)
        save_motion_event_cache(out_path, payload)
        print(f"[target-verb-reextract] saved {out_path}")

    report["backups"] = backups
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[target-verb-reextract] saved report: {report_path}")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
