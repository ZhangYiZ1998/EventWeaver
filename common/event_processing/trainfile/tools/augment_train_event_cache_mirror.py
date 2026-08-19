"""Augment a training MotionEvent cache with mirrored HumanML3D samples.

This post-processing stage reads ``motion_event_cache_train.json``, the raw
``traindis`` pickle, HumanML3D train IDs, and per-motion text files. It extracts
only ``M{id}`` events whose base motion is in train and whose verb already exists
in the cache; validation and test data are never augmented. Stored ``seg`` and
``core_seg`` endpoints are inclusive raw 30-fps frame indices. Source ``gp`` may
use ``mask5=[spine,lhand,rhand,lower,root_or_turn]``; serialized records use
``mask6=[spine,lhand,rhand,lleg,rleg,root]`` after the shared cache selector
duplicates ``lower`` into both leg slots.

Outputs are an updated cache JSON, ``mirror_train_augmentation_report.json``, and
optional CLIP text-bank ``.pt`` files. Existing destinations can be timestamp-
backed up; ``--dry_run`` prints statistics without writing cache data.

Example:
    python common/event_processing/trainfile/tools/augment_train_event_cache_mirror.py \\
        --cache_dir animation/newproj/motion_event_cache_raw30_v3 --dry_run
"""

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from newproj.data.motion_event_cache import (
    DEFAULT_GAP_THRESHOLD_FRAMES,
    select_high_confidence_events_from_lines,
    save_motion_event_cache,
)
from newproj.data.traindis_utils import load_traindis_dict, resolve_traindis_path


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


def _is_mirror_name(name: str) -> bool:
    return str(name).startswith("M") and len(str(name)) > 1


def _base_name(name: str) -> str:
    name = str(name)
    return name[1:] if _is_mirror_name(name) else name


def _load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _read_names(path: Path) -> List[str]:
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _text_path(root: Path, name: str) -> Path:
    return root / "HumanML3D" / "texts" / f"{name}.txt"


def _load_act_segments(root: Path, traindis_path: str | None):
    path = Path(traindis_path) if traindis_path else resolve_traindis_path(prefer_new=True)
    if not path.is_absolute():
        path = (root / path).resolve() if not str(path).startswith(str(root)) else path
    return load_traindis_dict(path)


def _event_key_parts(key: str) -> Tuple[str, str]:
    parts = str(key).split("|")
    if len(parts) < 2:
        return "", ""
    return parts[0], parts[1]


def _collect_train_base_ids(root: Path, payload: Dict, split_file: str | None) -> set:
    names = set()
    if split_file:
        names.update(_base_name(x) for x in _read_names(_resolve_path(root, split_file)) if x)
    else:
        default_split = root / "HumanML3D" / "split" / "train_humanml_usable.txt"
        names.update(_base_name(x) for x in _read_names(default_split) if x)
    for key, item in payload.get("items", {}).items():
        _verb, key_name = _event_key_parts(key)
        item_name = str(item.get("name", key_name))
        if item_name and not _is_mirror_name(item_name):
            names.add(item_name)
    return names


def _collect_kept_verbs(payload: Dict) -> set:
    verbs = set()
    per_act = payload.get("per_act", {})
    if isinstance(per_act, dict):
        verbs.update(str(v) for v in per_act.keys())
    for key, item in payload.get("items", {}).items():
        verb, _name = _event_key_parts(key)
        if verb:
            verbs.add(verb)
        act = str(item.get("act", "") or "").strip()
        if act:
            verbs.add(act)
    return verbs


def _group_mirror_entries(act_dic, *, train_base_ids: set, kept_verbs: set):
    """Collect eligible mirrored annotations by sample and verb.

    Args:
        act_dic: Traindis mapping ``verb -> annotation rows``. Each row supplies
            ``name``, inclusive raw-30-fps ``seg``, and ``gp`` in either the
            five-part or legacy six-part representation.
        train_base_ids: Non-mirrored motion IDs allowed in the training split.
        kept_verbs: Verbs already represented by the source cache.

    Returns:
        ``(sample_map, candidate_count)``. ``sample_map`` is nested as
        ``M{id} -> verb -> [{seg, gp}, ...]``; conversion to the serialized
        six-part mask is deferred to the shared event selector.
    """
    sample_map = defaultdict(lambda: defaultdict(list))
    mirror_candidates = 0
    for act, entries in act_dic.items():
        act = str(act)
        if act not in kept_verbs:
            continue
        if not isinstance(entries, (list, tuple)):
            continue
        for md in entries:
            if not isinstance(md, dict):
                continue
            name = str(md.get("name", "") or "")
            if not _is_mirror_name(name):
                continue
            if _base_name(name) not in train_base_ids:
                continue
            seg = md.get("seg")
            gp = md.get("gp")
            if seg is None or gp is None:
                continue
            sample_map[name][act].append({"seg": seg, "gp": gp})
            mirror_candidates += 1
    return sample_map, mirror_candidates


def _build_mirror_events(
    *,
    root: Path,
    sample_map,
    gap_threshold_frames: int,
    expand_short_segments_to: int,
    default_total_frames: int,
):
    """Parse text and align eligible mirrored annotations to cache events.

    Args:
        root: Dataset root containing ``HumanML3D/texts``.
        sample_map: Nested mirrored annotation mapping returned by
            ``_group_mirror_entries``.
        gap_threshold_frames: Inclusive-endpoint distance used to merge
            same-verb segments, in raw 30-fps frames.
        expand_short_segments_to: Minimum inclusive cached segment length in raw
            frames; zero disables expansion.
        default_total_frames: Raw sequence length used only to clamp expansion;
            nonpositive values disable the upper clamp.

    Returns:
        ``(items, stats)`` where ``items`` maps event keys to cache records with
        inclusive ``seg``/``core_seg``, legacy ``mask6`` ``gp``, and mirror
        provenance; ``stats`` counts missing text, unmatched samples, and expanded
        segments. No Python half-open crop bounds are produced here.
    """
    out = {}
    missing_text = 0
    no_match = 0
    expanded = 0
    for name, act_entries_by_act in sample_map.items():
        path = _text_path(root, name)
        if not path.exists():
            missing_text += 1
            continue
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
            no_match += 1
            continue
        for cand in chosen:
            cand.split = "train"
            rec = cand.to_dict()
            rec["mirror_augmented"] = True
            rec["mirror_base_name"] = _base_name(cand.name)
            out[cand.key] = rec
            if bool(cand.seg_was_expanded):
                expanded += 1
    stats = {
        "mirror_missing_text": int(missing_text),
        "mirror_no_match": int(no_match),
        "mirror_expanded_segments": int(expanded),
    }
    return out, stats


def _recompute_payload(payload: Dict, *, mirror_stats: Dict, mirror_candidates: int, added_keys: Sequence[str]) -> Dict:
    """Rebuild aggregate cache metadata after mirror items have been inserted.

    Args:
        payload: Cache mapping with ``items`` keyed by
            ``act|name|core_start|core_end`` and optional prior ``stats``.
        mirror_stats: Counters returned by ``_build_mirror_events``.
        mirror_candidates: Number of eligible traindis mirror annotations.
        added_keys: Keys newly added rather than already present.

    Returns:
        A deep-copied payload with recomputed ``per_act`` and summary ``stats``.
        Event records and their inclusive frame endpoints are unchanged.
    """
    out = copy.deepcopy(payload)
    items = out.get("items", {})
    per_act_counts = Counter()
    motion_ids = set()
    expanded = 0
    mirror_items_total = 0
    for key, item in items.items():
        verb, motion_id = _event_key_parts(key)
        act = str(item.get("act", verb))
        per_act_counts[act] += 1
        name = str(item.get("name", motion_id))
        motion_ids.add(name)
        if bool(item.get("seg_was_expanded", False)):
            expanded += 1
        if _is_mirror_name(name):
            mirror_items_total += 1
    out["per_act"] = {
        act: {"total": int(count), "kept": int(count), "keep_ratio": 1.0}
        for act, count in sorted(per_act_counts.items())
    }
    stats = dict(out.get("stats", {}) or {})
    stats.update(
        {
            "split": "train",
            "kept": int(len(items)),
            "total_candidates": int(stats.get("total_candidates", 0)) + int(mirror_candidates),
            "expanded_segments": int(expanded),
            "motion_ids": int(len(motion_ids)),
            "mirror_train_augmentation": True,
            "mirror_candidates": int(mirror_candidates),
            "mirror_added": int(len(added_keys)),
            "mirror_items_total": int(mirror_items_total),
            **mirror_stats,
        }
    )
    stats["keep_ratio"] = float(stats["kept"]) / float(max(int(stats.get("total_candidates", stats["kept"])), 1))
    out["stats"] = stats
    return out


def _backup(path: Path, *, tag: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = path.with_name(f"{path.stem}.{tag}_{stamp}{path.suffix}")
    shutil.copy2(path, backup_path)
    return backup_path


def _run_text_bank_builders(args, *, root: Path, cache_dir: Path, train_cache: Path, backups: List[str]):
    """Rebuild local/modifier CLIP banks from all three cache splits.

    Args:
        args: CLI namespace containing Python, CLIP, device, batch, and backup
            options.
        root: Dataset root used as the subprocess working directory.
        cache_dir: Directory containing train/validation/test cache JSON files.
        train_cache: Effective augmented training-cache path.
        backups: Mutable list receiving paths of any pre-existing text-bank
            backups.

    Raises:
        subprocess.CalledProcessError: If either text-bank builder fails.
    """
    script = Path(__file__).resolve().with_name("build_modifier_clip_text_bank.py")
    python = str(args.python or sys.executable)
    common = [
        "--cache_paths",
        str(train_cache),
        str(cache_dir / "motion_event_cache_val.json"),
        str(cache_dir / "motion_event_cache_test.json"),
        "--clip_model",
        str(args.clip_model),
        "--batch_size",
        str(int(args.clip_batch_size)),
    ]
    if str(args.clip_device).strip():
        common.extend(["--device", str(args.clip_device).strip()])
    for text_field, out_name in (
        ("local_text", "local_text_clip_bank_vitl14_336.pt"),
        ("modifier_text", "modifier_text_clip_bank_vitl14_336.pt"),
    ):
        out_path = cache_dir / out_name
        if out_path.exists() and not bool(args.no_backup):
            backups.append(str(_backup(out_path, tag="before_mirror")))
        cmd = [
            python,
            str(script),
            *common,
            "--output_path",
            str(out_path),
            "--text_field",
            text_field,
        ]
        print("[mirror-augment] running:", " ".join(cmd))
        subprocess.run(cmd, cwd=str(root), check=True)


def parse_args():
    parser = argparse.ArgumentParser("Add train-only M{id} mirror events to a motion_event_cache train JSON and optionally rebuild CLIP text banks.")
    parser.add_argument("--cache_dir", default="animation/newproj/motion_event_cache_raw30_v3")
    parser.add_argument("--train_cache", default="")
    parser.add_argument("--output_train_cache", default="", help="Defaults to in-place train cache update.")
    parser.add_argument("--train_split_file", default="", help="Defaults to HumanML3D/split/train_humanml_usable.txt plus ids already in train cache.")
    parser.add_argument("--traindis_path", default="")
    parser.add_argument("--gap_threshold_frames", type=int, default=-1)
    parser.add_argument("--expand_short_segments_to", type=int, default=-1)
    parser.add_argument("--default_total_frames", type=int, default=-1)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--no_backup", action="store_true")
    parser.add_argument("--rebuild_text_banks", action="store_true")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--clip_model", default="ViT-L/14@336px")
    parser.add_argument("--clip_batch_size", type=int, default=256)
    parser.add_argument("--clip_device", default="")
    return parser.parse_args()


def main():
    """Run mirror extraction, cache serialization, reporting, and optional banks."""
    args = parse_args()
    root = _datasets_root()
    cache_dir = _resolve_path(root, args.cache_dir)
    train_cache = _resolve_path(root, args.train_cache) if args.train_cache else cache_dir / "motion_event_cache_train.json"
    output_train_cache = _resolve_path(root, args.output_train_cache) if args.output_train_cache else train_cache
    payload = _load_json(train_cache)
    if "items" not in payload or not isinstance(payload["items"], dict):
        raise ValueError(f"{train_cache} does not contain dict field 'items'")

    stats = dict(payload.get("stats", {}) or {})
    gap_threshold = int(args.gap_threshold_frames if args.gap_threshold_frames >= 0 else stats.get("gap_threshold_frames", DEFAULT_GAP_THRESHOLD_FRAMES))
    expand_short = int(args.expand_short_segments_to if args.expand_short_segments_to >= 0 else stats.get("expand_short_segments_to", 0))
    default_total = int(args.default_total_frames if args.default_total_frames >= 0 else stats.get("default_total_frames", 300))

    train_base_ids = _collect_train_base_ids(root, payload, args.train_split_file or None)
    kept_verbs = _collect_kept_verbs(payload)
    act_dic = _load_act_segments(root, args.traindis_path or None)
    sample_map, mirror_candidates = _group_mirror_entries(
        act_dic,
        train_base_ids=train_base_ids,
        kept_verbs=kept_verbs,
    )
    mirror_items, mirror_stats = _build_mirror_events(
        root=root,
        sample_map=sample_map,
        gap_threshold_frames=gap_threshold,
        expand_short_segments_to=expand_short,
        default_total_frames=default_total,
    )

    existing = set(payload["items"])
    add_items = {k: v for k, v in mirror_items.items() if k not in existing}
    merged = copy.deepcopy(payload)
    merged["items"].update(add_items)
    merged = _recompute_payload(
        merged,
        mirror_stats=mirror_stats,
        mirror_candidates=mirror_candidates,
        added_keys=sorted(add_items),
    )

    report = {
        "train_cache": str(train_cache),
        "output_train_cache": str(output_train_cache),
        "train_base_ids": int(len(train_base_ids)),
        "kept_verbs": int(len(kept_verbs)),
        "mirror_samples_considered": int(len(sample_map)),
        "mirror_candidates": int(mirror_candidates),
        "mirror_events_extracted": int(len(mirror_items)),
        "mirror_events_added": int(len(add_items)),
        "pre_items": int(len(payload["items"])),
        "post_items": int(len(merged["items"])),
        **mirror_stats,
    }

    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    if bool(args.dry_run):
        print("[mirror-augment] dry_run: no files written")
        return

    backups: List[str] = []
    output_train_cache.parent.mkdir(parents=True, exist_ok=True)
    if output_train_cache.exists() and output_train_cache.resolve() == train_cache.resolve() and not bool(args.no_backup):
        backups.append(str(_backup(output_train_cache, tag="before_mirror")))
    save_motion_event_cache(output_train_cache, merged)
    print(f"[mirror-augment] saved train cache: {output_train_cache}")

    report_path = output_train_cache.with_name("mirror_train_augmentation_report.json")
    report["backups"] = backups
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(f"[mirror-augment] saved report: {report_path}")

    if bool(args.rebuild_text_banks):
        _run_text_bank_builders(args, root=root, cache_dir=cache_dir, train_cache=output_train_cache, backups=backups)


if __name__ == "__main__":
    main()
