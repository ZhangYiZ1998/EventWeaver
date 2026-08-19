#!/usr/bin/env python3
"""Build strict semantic-window MotionEvent caches for long-text experiments.

For each split motion and HumanML3D text line, this stage parses and normalizes
events, requires a localized supported-verb anchor, and optionally unions aligned
out-of-vocabulary context windows with that anchor. It reads split files, a
traindis pickle, normalizer JSON resources, and per-motion text files. Traindis
``mask5=[spine,lhand,rhand,lower,root_or_turn]`` is converted by the localization
selector to ``mask6=[spine,lhand,rhand,lleg,rleg,root]``.

It writes ``motion_event_cache_<split>.json`` payloads with semantic audit fields.
All ``seg``, ``core_seg``, ``anchor_core_seg``, and ``semantic_segments`` values
are inclusive raw 30-fps frame endpoints, never Python half-open slice bounds.
Mirrors are train-only and admitted through their base motion ID.

Example:
    python common/event_processing/trainfile/tools/build_semantic_motion_event_cache.py \\
        --splits train,val,test --out_dir animation/newproj/motion_event_cache_semantic_v1

Notes:
    The shared normalizer's repository-default config paths currently resolve
    under a missing ``common/newproj`` directory, and this CLI exposes no resource
    override. The expected files must be made available at those default paths
    before running this entry point.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from newproj.data.longtext_event_windows import build_semantic_event_windows  # noqa: E402
from newproj.data.motion_event_cache import EVENT_CACHE_VERSION, make_event_cache_key, save_motion_event_cache  # noqa: E402
from newproj.data.traindis_utils import load_traindis_dict, resolve_traindis_path  # noqa: E402


SEMANTIC_CACHE_VERSION = 1


def _datasets_root() -> Path:
    """Resolve ``datasets/`` from this script's fixed repository location."""

    # An ancestor search no longer works because event_processing and datasets
    # are siblings after the repository reorganization.
    return Path(__file__).resolve().parents[4] / "datasets"


def _read_split_names(root: Path, split: str) -> set[str]:
    """Read one split with usable-to-raw fallback, or union all three splits.

    Args:
        root: Dataset root containing ``HumanML3D/split``.
        split: Split label or ``"all"``. For an ordinary label, resolution tries
            ``*_humanml_usable.txt``, ``*_humanml.txt``, then ``<split>.txt``.

    Returns:
        Unique motion IDs from the first complete matching layout.

    Raises:
        FileNotFoundError: If no supported split-file layout exists.
    """
    split_dir = root / "HumanML3D" / "split"
    if split == "all":
        candidates = [
            [split_dir / "train_humanml_usable.txt", split_dir / "val_humanml_usable.txt", split_dir / "test_humanml_usable.txt"],
            [split_dir / "train_humanml.txt", split_dir / "val_humanml.txt", split_dir / "test_humanml.txt"],
        ]
        for paths in candidates:
            if all(p.exists() for p in paths):
                names = []
                for p in paths:
                    names.extend(x.strip() for x in p.read_text(encoding="utf-8").splitlines() if x.strip())
                print(f"[semantic-cache] split={split} files={[str(p) for p in paths]}", flush=True)
                return set(names)
    candidates = [
        split_dir / f"{split}_humanml_usable.txt",
        split_dir / f"{split}_humanml.txt",
        split_dir / f"{split}.txt",
    ]
    for path in candidates:
        if path.exists():
            names = {x.strip() for x in path.read_text(encoding="utf-8").splitlines() if x.strip()}
            print(f"[semantic-cache] split={split} files={[str(path)]}", flush=True)
            return names
    tried = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Cannot find split file for split={split!r}. Tried: {tried}")


def _load_act_segments(root: Path, traindis_path: str | None = None):
    path = Path(traindis_path) if traindis_path else resolve_traindis_path(prefer_new=True)
    if not path.is_absolute():
        path = (root / path).resolve() if not str(path).startswith(str(root)) else path
    return load_traindis_dict(path)


def _text_path(root: Path, name: str) -> Path:
    return root / "HumanML3D" / "texts" / f"{name}.txt"


def _is_mirror_name(name: str) -> bool:
    return str(name).startswith("M") and len(str(name)) > 1


def _base_name(name: str) -> str:
    name = str(name)
    return name[1:] if _is_mirror_name(name) else name


def _group_sample_entries(act_dic, split_names: set[str], *, split: str, include_train_mirror: bool):
    """Filter traindis annotations into localization input groups.

    Args:
        act_dic: Mapping ``verb -> [{name, seg, gp}, ...]``. ``seg`` is inclusive
            in raw 30-fps frames and ``gp`` may use mask5 or mask6.
        split_names: IDs allowed in the requested split.
        split: Requested split label.
        include_train_mirror: Admit ``M{id}`` through its base ID only for train.

    Returns:
        ``(sample_map, total_candidates, mirror_candidates)`` with ``sample_map``
        nested as ``name -> verb -> annotation rows``.
    """
    sample_map = defaultdict(lambda: defaultdict(list))
    total = 0
    mirror_total = 0
    allow_mirror = bool(include_train_mirror) and str(split) == "train"
    for act, entries in dict(act_dic).items():
        if not isinstance(entries, (list, tuple)):
            continue
        for md in entries:
            if not isinstance(md, dict):
                continue
            name = str(md.get("name") or "")
            seg = md.get("seg")
            gp = md.get("gp")
            if not name or seg is None or gp is None:
                continue
            is_mirror = _is_mirror_name(name)
            if is_mirror:
                if not allow_mirror:
                    continue
                if name not in split_names and _base_name(name) not in split_names:
                    continue
            elif name not in split_names:
                continue
            sample_map[name][str(act)].append({"seg": seg, "gp": gp})
            total += 1
            if is_mirror:
                mirror_total += 1
    return sample_map, total, mirror_total


def _inclusive_len(seg: Sequence[int]) -> int:
    return max(0, int(seg[1]) - int(seg[0]) + 1) if seg is not None and len(seg) == 2 else 0


def _or_gp_from_members(members: Sequence[Dict[str, Any]]) -> List[int]:
    """OR semantic-member masks in legacy six-part order.

    Members come from the shared localization selector and therefore already use
    ``mask6=[spine,lhand,rhand,lleg,rleg,root]``; this helper does not reinterpret
    raw mask5 input.
    """
    out = [0, 0, 0, 0, 0, 0]
    for m in members:
        gp = list(m.get("gp") or [])
        for i in range(min(len(out), len(gp))):
            out[i] = int(bool(out[i]) or bool(gp[i]))
    return out


def _anchor_seg(row: Dict[str, Any]) -> Optional[List[int]]:
    anchor = row.get("anchor_window")
    if isinstance(anchor, dict) and anchor.get("seg") and len(anchor["seg"]) == 2:
        return [int(anchor["seg"][0]), int(anchor["seg"][1])]
    return None


def _make_cache_key(act: str, name: str, seg: Sequence[int], *, line_idx: int, norm_index: int) -> str:
    base = make_event_cache_key(act, name, seg)
    return f"{base}|line{int(line_idx)}|norm{int(norm_index)}"


def _row_to_cache_item(*, row: Dict[str, Any], split: str, name: str, line_idx: int, caption: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Convert one localized normalized event to the cache item schema.

    Args:
        row: Semantic-window mapping from ``build_semantic_event_windows``.
            ``semantic_seg`` and member ``seg`` values are inclusive raw-30-fps
            endpoints; member ``gp`` uses the legacy six-part order.
        split: Destination split label.
        name: Motion ID, possibly an ``M{id}`` training mirror.
        line_idx: Zero-based nonblank source-text line index used in the key.
        caption: Caption portion of the HumanML3D text record.

    Returns:
        ``(key, item)`` or ``None`` when no semantic window or supported verb is
        available. The item stores the covering semantic interval in ``seg`` and
        ``core_seg``, the anchor interval separately in ``anchor_core_seg``, and
        audit lists for members, disjoint semantic segments, normalization, and
        merged OOV events. All endpoints remain inclusive; callers must convert
        explicitly before Python slicing.
    """
    semantic_seg = row.get("semantic_seg")
    if semantic_seg is None or len(semantic_seg) != 2:
        return None
    act = str(row.get("gen_verb") or row.get("event", {}).get("gen_verb") or row.get("event", {}).get("verb") or "")
    if not act:
        return None
    norm_index = int(row.get("norm_index", 0))
    seg = [int(semantic_seg[0]), int(semantic_seg[1])]
    anchor_core = _anchor_seg(row)
    members = list(row.get("semantic_members") or [])
    gp = _or_gp_from_members(members)
    if not any(gp) and members:
        # If older member records lack gp, preserve a valid shape and let
        # downstream rely on the normalized event metadata.
        gp = [0, 0, 0, 0, 0, 0]

    event = dict(row.get("event") or {})
    event["verb"] = act
    event["gen_verb"] = act
    event["raw_verb"] = str(row.get("raw_verb") or event.get("raw_verb") or "")
    event["normalize_type"] = str(row.get("normalize_type") or event.get("normalize_type") or "")
    event["local_text"] = str(row.get("normalized_local_text") or event.get("normalized_local_text") or event.get("local_text") or act)
    event["normalized_local_text"] = event["local_text"]
    event["semantic_seg"] = list(seg)
    event["semantic_segments"] = row.get("semantic_segments") or []
    event["semantic_window_source"] = row.get("semantic_window_source")
    event["semantic_members"] = members
    event["anchor_core_seg"] = anchor_core
    event["merged_oov_events"] = row.get("merged_oov_events") or []

    key = _make_cache_key(act, name, seg, line_idx=line_idx, norm_index=norm_index)
    item = {
        "key": key,
        "split": str(split),
        "act": act,
        "name": str(name),
        "seg": list(seg),
        "core_seg": list(seg),
        "anchor_core_seg": anchor_core,
        "gp": [int(x) for x in gp],
        "event": event,
        "source_line_idx": int(line_idx),
        "source_event_idx": int(norm_index),
        "raw_source_event_idx": int(row.get("raw_index", norm_index)),
        "caption": str(caption),
        "f_tag": None,
        "to_tag": None,
        "score": float((members[0] or {}).get("score", 0.0)) if members else 0.0,
        "tag_match": "semantic_normalized_strict",
        "match_mode": "semantic_anchor_plus_merged_oov_union",
        "semantic_cache_version": SEMANTIC_CACHE_VERSION,
        "semantic_segments": row.get("semantic_segments") or [],
        "semantic_members": members,
        "semantic_window_source": row.get("semantic_window_source"),
        "seg_was_expanded": False,
        "seg_expand_target_len": 0,
    }
    return key, item


def build_cache_for_split(
    root: Path,
    split: str,
    *,
    gap_threshold_frames: int,
    traindis_path: str | None,
    include_train_mirror: bool,
    max_names: int,
) -> Dict[str, Any]:
    """Build one semantic MotionEvent cache payload.

    Args:
        root: Dataset root containing HumanML3D split, text, and traindis data.
        split: Split label to build.
        gap_threshold_frames: Same-verb merge threshold on inclusive endpoints in
            raw 30-fps frames. The CLI default 30 is about one second.
        traindis_path: Optional pickle path with ``verb -> [{name, seg, gp}]``;
            the shared resolver supplies a fallback when omitted.
        include_train_mirror: Include ``M{id}`` only for train when its base ID is
            in that split.
        max_names: Deterministic sorted-name smoke-test limit; zero builds all.

    Returns:
        JSON-compatible mapping with ``version``, ``semantic_cache_version``,
        ``split``, ``items``, ``stats``, ``per_act``, and ``metadata``. Items use
        inclusive raw-frame segments and
        ``mask6=[spine,lhand,rhand,lleg,rleg,root]``. Normalized events without a
        supported localized anchor are counted as ``missing_anchor`` and omitted;
        matched OOV members can expand but never replace the anchor.
    """
    split_names = _read_split_names(root, split)
    act_dic = _load_act_segments(root, traindis_path=traindis_path)
    sample_map, total_candidates, mirror_candidates = _group_sample_entries(
        act_dic,
        split_names,
        split=str(split),
        include_train_mirror=bool(include_train_mirror),
    )
    names = sorted(sample_map)
    if int(max_names) > 0:
        names = names[: int(max_names)]

    items: Dict[str, Dict[str, Any]] = {}
    per_act = defaultdict(lambda: {"kept": 0})
    source_counts = Counter()
    stats = {
        "split": str(split),
        "semantic_cache_version": SEMANTIC_CACHE_VERSION,
        "base_event_cache_version": EVENT_CACHE_VERSION,
        "total_candidates": int(total_candidates),
        "samples_considered": int(len(names)),
        "samples_with_text": 0,
        "text_lines_seen": 0,
        "normalized_events_seen": 0,
        "kept": 0,
        "missing_text": 0,
        "missing_anchor": 0,
        "anchor_only": 0,
        "anchor_plus_merged_oov_union": 0,
        "semantic_multiseg": 0,
        "include_train_mirror": bool(include_train_mirror),
        "mirror_candidates": int(mirror_candidates),
        "mirror_samples_considered": int(sum(1 for name in names if _is_mirror_name(name))),
        "mirror_kept": 0,
        "gap_threshold_frames": int(gap_threshold_frames),
        "max_names": int(max_names),
    }

    for name in names:
        text_path = _text_path(root, name)
        if not text_path.exists():
            stats["missing_text"] += 1
            continue
        stats["samples_with_text"] += 1
        raw_lines = [x.rstrip("\n") for x in text_path.read_text(encoding="utf-8").splitlines() if x.strip()]
        for line_idx, raw_line in enumerate(raw_lines):
            stats["text_lines_seen"] += 1
            caption = str(raw_line).split("#", 1)[0].strip()
            rows = build_semantic_event_windows(
                text=raw_line,
                sample_name=name,
                sample_act_entries=sample_map.get(name, {}),
                gap_threshold_frames=int(gap_threshold_frames),
            )
            stats["normalized_events_seen"] += len(rows)
            for row in rows:
                source = str(row.get("semantic_window_source") or "")
                source_counts[source] += 1
                if source == "missing_anchor":
                    stats["missing_anchor"] += 1
                    continue
                built = _row_to_cache_item(row=row, split=split, name=name, line_idx=line_idx, caption=caption)
                if built is None:
                    continue
                key, item = built
                items[key] = item
                stats["kept"] += 1
                if source == "anchor_plus_merged_oov_union":
                    stats["anchor_plus_merged_oov_union"] += 1
                elif source == "anchor_only":
                    stats["anchor_only"] += 1
                if len(item.get("semantic_segments") or []) > 1:
                    stats["semantic_multiseg"] += 1
                if _is_mirror_name(name):
                    stats["mirror_kept"] += 1
                per_act[item["act"]]["kept"] += 1

    stats["keep_ratio_vs_normalized_events"] = float(stats["kept"]) / float(max(stats["normalized_events_seen"], 1))
    stats["semantic_window_source_counts"] = dict(sorted(source_counts.items()))
    per_act_out = {
        act: {"kept": int(rec["kept"])}
        for act, rec in sorted(per_act.items())
    }
    return {
        "version": EVENT_CACHE_VERSION,
        "semantic_cache_version": SEMANTIC_CACHE_VERSION,
        "split": str(split),
        "items": items,
        "stats": stats,
        "per_act": per_act_out,
        "metadata": {
            "builder": "build_semantic_motion_event_cache.py",
            "window_policy": "strict: supported anchor required; merged OOV windows only expand anchor by inclusive-segment union",
            "scoring_verb_policy": "act is normalized supported verb",
        },
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Build semantic normalized MotionEvent cache with strict anchor+merged-OOV windows.")
    p.add_argument("--splits", default="train,val,test")
    p.add_argument("--out_dir", default="animation/newproj/motion_event_cache_semantic_v1")
    p.add_argument("--gap_threshold_frames", type=int, default=30)
    p.add_argument("--traindis_path", default="")
    p.add_argument("--include_train_mirror", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--max_names", type=int, default=0, help="Smoke-test limit per split; 0 means full split.")
    return p.parse_args()


def main() -> None:
    """Build requested semantic-cache splits and print their statistics."""
    args = parse_args()
    root = _datasets_root()
    out_dir = root / str(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in [x.strip() for x in str(args.splits).split(",") if x.strip()]:
        payload = build_cache_for_split(
            root,
            split,
            gap_threshold_frames=int(args.gap_threshold_frames),
            traindis_path=(args.traindis_path or None),
            include_train_mirror=bool(args.include_train_mirror),
            max_names=int(args.max_names),
        )
        out_path = out_dir / f"motion_event_cache_{split}.json"
        save_motion_event_cache(out_path, payload)
        print(json.dumps({"split": split, **payload["stats"]}, ensure_ascii=False, indent=2), flush=True)
        print(f"[semantic-cache] saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
