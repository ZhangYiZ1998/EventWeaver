"""Re-split the event cache so that every verb is represented in train, val and test.

The event cache ships as three per-split json files. A naive split leaves rare verbs
absent from val or test, which makes per-verb evaluation numbers unstable. This script
pools all three splits, keeps only the whitelisted verbs, and reassigns them under two
constraints at once: the overall train/val/test ratio, and the per-verb ratio within each
verb. Assignment works on whole motion ids rather than individual events, so no motion
can appear on both sides of a split boundary; a greedy pass seeded for reproducibility is
followed by `--improve_passes` refinement passes that move a group only when it lowers the
combined objective.

Mirror-augmented events (motion ids beginning with ``M``) are rejected by default: they are
train-only augmentation and must be added after the split is fixed, otherwise a motion and
its mirror can land in different splits. Pass ``--allow_mirror_items`` only when the source
cache is known not to have that problem.

Inputs:
    --source_dir DIR      Directory holding motion_event_cache_{train,val,test}.json.
    --whitelist PATH      Verb whitelist; verbs outside it are dropped.
    --output_dir DIR      Where the rebuilt per-split caches are written.
    --ratios A B C        Target train/val/test proportions, normalized (default 0.8 0.1 0.1).
    --seed INT            Seed for the initial greedy assignment (default 20260502).
    --total_weight FLOAT  Weight on the overall ratio term of the objective (default 20.0).
    --verb_weight FLOAT   Weight on the per-verb ratio term of the objective (default 1.0).
    --improve_passes INT  Refinement passes after the greedy assignment (default 5).
    --link_text_banks     Also symlink the CLIP text banks into the output directory.
    --allow_mirror_items  Accept mirror (``M``-prefixed) motion ids instead of failing.

Outputs:
    Rebuilt motion_event_cache_{train,val,test}.json under --output_dir, written with sorted
    keys so the result is byte-stable, plus a split report json. A summary is printed to
    stdout: source/kept/dropped event counts, kept verb count, achieved per-split counts and
    ratios, and the motion-id overlap between splits, which must be zero.

Example:
    python common/event_processing/tools/rebuild_event_cache_verb_stratified_split.py \
        --source_dir datasets/animation/newproj/motion_event_cache_raw30_v3 \
        --whitelist datasets/animation/newproj/motion_event_cache_raw30_v3/verb_whitelist_ge100_plus_selected_50_100.json \
        --output_dir /path/to/rebuilt_event_cache
"""

import argparse
import copy
import json
import math
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


SPLITS = ("train", "val", "test")


def _load_json(path: Path):
    with path.open("r") as f:
        return json.load(f)


def _save_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _parse_key(key: str) -> Tuple[str, str]:
    parts = str(key).split("|")
    if len(parts) < 2:
        raise ValueError(f"Invalid event key: {key}")
    return parts[0], parts[1]


def _load_all_items(source_dir: Path) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for split in SPLITS:
        path = source_dir / f"motion_event_cache_{split}.json"
        payload = _load_json(path)
        items = payload.get("items", {})
        if not isinstance(items, dict):
            raise ValueError(f"{path} does not contain dict field 'items'")
        overlap = set(out).intersection(items)
        if overlap:
            sample = sorted(overlap)[:5]
            raise ValueError(f"Duplicate event keys across splits, sample={sample}")
        out.update(items)
    return out


def _is_mirror_motion_id(motion_id: str) -> bool:
    return str(motion_id).startswith("M") and len(str(motion_id)) > 1


def _load_kept_verbs(path: Path) -> set:
    payload = _load_json(path)
    if "kept_verbs" in payload:
        return set(str(v) for v in payload["kept_verbs"])
    if "verbs" in payload:
        verbs = payload["verbs"]
        if isinstance(verbs, list) and verbs and isinstance(verbs[0], dict):
            return set(str(r["verb"]) for r in verbs if bool(r.get("keep", False)))
        return set(str(v) for v in verbs)
    raise ValueError(f"Cannot find kept verbs in whitelist: {path}")


def _group_items(items: Dict[str, dict]):
    groups = {}
    for key, item in items.items():
        verb, motion_id = _parse_key(key)
        rec = groups.setdefault(motion_id, {"motion_id": motion_id, "items": [], "verbs": Counter()})
        rec["items"].append((key, item))
        rec["verbs"][verb] += 1
    return list(groups.values())


def _objective(counts_total, counts_verb, target_total, target_verb, verb_totals, *, total_weight: float, verb_weight: float) -> float:
    total_n = max(1.0, float(sum(target_total.values())))
    obj = 0.0
    for split in SPLITS:
        obj += float(total_weight) * ((counts_total[split] - target_total[split]) / total_n) ** 2
    for verb, vtot in verb_totals.items():
        denom = max(1.0, float(vtot))
        for split in SPLITS:
            obj += float(verb_weight) * ((counts_verb[split].get(verb, 0) - target_verb[split][verb]) / denom) ** 2
    return obj


def _delta_add_group(split, group, counts_total, counts_verb, target_total, target_verb, verb_totals, *, total_weight: float, verb_weight: float) -> float:
    g_total = len(group["items"])
    total_n = max(1.0, float(sum(target_total.values())))
    cur = counts_total[split]
    tgt = target_total[split]
    delta = float(total_weight) * (((cur + g_total - tgt) / total_n) ** 2 - ((cur - tgt) / total_n) ** 2)
    for verb, cnt in group["verbs"].items():
        denom = max(1.0, float(verb_totals[verb]))
        cur_v = counts_verb[split].get(verb, 0)
        tgt_v = target_verb[split][verb]
        delta += float(verb_weight) * (((cur_v + cnt - tgt_v) / denom) ** 2 - ((cur_v - tgt_v) / denom) ** 2)
    return delta


def _delta_move_group(src, dst, group, counts_total, counts_verb, target_total, target_verb, verb_totals, *, total_weight: float, verb_weight: float) -> float:
    g_total = len(group["items"])
    total_n = max(1.0, float(sum(target_total.values())))
    delta = 0.0
    for split, sign in ((src, -1), (dst, 1)):
        cur = counts_total[split]
        tgt = target_total[split]
        new = cur + sign * g_total
        delta += float(total_weight) * (((new - tgt) / total_n) ** 2 - ((cur - tgt) / total_n) ** 2)
    for verb, cnt in group["verbs"].items():
        denom = max(1.0, float(verb_totals[verb]))
        for split, sign in ((src, -1), (dst, 1)):
            cur_v = counts_verb[split].get(verb, 0)
            tgt_v = target_verb[split][verb]
            new_v = cur_v + sign * cnt
            delta += float(verb_weight) * (((new_v - tgt_v) / denom) ** 2 - ((cur_v - tgt_v) / denom) ** 2)
    return delta


def _assign_groups(groups, ratios, seed: int, *, total_weight: float, verb_weight: float, improve_passes: int):
    rng = random.Random(seed)
    total_events = sum(len(g["items"]) for g in groups)
    verb_totals = Counter()
    for g in groups:
        verb_totals.update(g["verbs"])

    target_total = {split: float(ratios[i]) * total_events for i, split in enumerate(SPLITS)}
    target_verb = {
        split: {verb: float(ratios[i]) * total for verb, total in verb_totals.items()}
        for i, split in enumerate(SPLITS)
    }

    counts_total = {split: 0 for split in SPLITS}
    counts_verb = {split: Counter() for split in SPLITS}
    assignment = {}

    def rarity_score(group):
        score = 0.0
        for verb, cnt in group["verbs"].items():
            score += float(cnt) / max(1.0, float(verb_totals[verb]))
        return score

    shuffled = list(groups)
    rng.shuffle(shuffled)
    shuffled.sort(key=lambda g: (-rarity_score(g), -len(g["items"]), g["motion_id"]))

    for group in shuffled:
        choices = []
        for split in SPLITS:
            delta = _delta_add_group(
                split,
                group,
                counts_total,
                counts_verb,
                target_total,
                target_verb,
                verb_totals,
                total_weight=total_weight,
                verb_weight=verb_weight,
            )
            choices.append((delta + rng.random() * 1e-12, split))
        _, split = min(choices)
        assignment[group["motion_id"]] = split
        counts_total[split] += len(group["items"])
        counts_verb[split].update(group["verbs"])

    current_obj = _objective(
        counts_total,
        counts_verb,
        target_total,
        target_verb,
        verb_totals,
        total_weight=total_weight,
        verb_weight=verb_weight,
    )
    by_id = {g["motion_id"]: g for g in groups}
    for _ in range(max(0, int(improve_passes))):
        moved = 0
        ids = list(assignment)
        rng.shuffle(ids)
        for motion_id in ids:
            src = assignment[motion_id]
            group = by_id[motion_id]
            best = (0.0, src)
            for dst in SPLITS:
                if dst == src:
                    continue
                delta = _delta_move_group(
                    src,
                    dst,
                    group,
                    counts_total,
                    counts_verb,
                    target_total,
                    target_verb,
                    verb_totals,
                    total_weight=total_weight,
                    verb_weight=verb_weight,
                )
                if delta < best[0]:
                    best = (delta, dst)
            delta, dst = best
            if dst != src:
                assignment[motion_id] = dst
                counts_total[src] -= len(group["items"])
                counts_total[dst] += len(group["items"])
                for verb, cnt in group["verbs"].items():
                    counts_verb[src][verb] -= cnt
                    if counts_verb[src][verb] <= 0:
                        counts_verb[src].pop(verb, None)
                    counts_verb[dst][verb] += cnt
                current_obj += delta
                moved += 1
        if moved == 0:
            break

    return assignment, counts_total, counts_verb, verb_totals, target_total, target_verb, current_obj


def _build_payload(split: str, split_items: Dict[str, dict], source_version: int, source_stats: Dict[str, dict], kept_total_events: int, dropped_total_events: int):
    per_act_raw = Counter()
    expanded = 0
    motion_ids = set()
    for key, item in split_items.items():
        verb, motion_id = _parse_key(key)
        per_act_raw[verb] += 1
        motion_ids.add(motion_id)
        if bool(item.get("seg_was_expanded", False)):
            expanded += 1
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
        "filtered_kept_total_events": int(kept_total_events),
        "filtered_dropped_total_events": int(dropped_total_events),
        "split_method": "verb_whitelist_motion_id_group_stratified",
    }
    for key in ("default_total_frames", "expand_short_segments_to", "gap_threshold_frames"):
        vals = [s.get(key) for s in source_stats.values() if isinstance(s, dict) and key in s]
        if vals:
            stats[key] = vals[0]
    return {
        "items": split_items,
        "per_act": per_act,
        "split": split,
        "stats": stats,
        "version": int(source_version),
    }


def _summarize(split_items_by_name):
    total = sum(len(v) for v in split_items_by_name.values())
    split_counts = {s: len(split_items_by_name[s]) for s in SPLITS}
    split_ratios = {s: (split_counts[s] / total if total else 0.0) for s in SPLITS}
    verb_counts = {s: Counter(k.split("|", 1)[0] for k in split_items_by_name[s]) for s in SPLITS}
    all_verbs = sorted(set().union(*(set(c) for c in verb_counts.values())))
    rows = []
    for verb in all_verbs:
        tr, va, te = [verb_counts[s].get(verb, 0) for s in SPLITS]
        vt = tr + va + te
        rows.append(
            {
                "verb": verb,
                "total": int(vt),
                "train": int(tr),
                "val": int(va),
                "test": int(te),
                "train_ratio": tr / vt if vt else 0.0,
                "val_ratio": va / vt if vt else 0.0,
                "test_ratio": te / vt if vt else 0.0,
            }
        )
    rows.sort(key=lambda r: (-r["total"], r["verb"]))
    return {
        "total_events": int(total),
        "total_verbs": int(len(all_verbs)),
        "split_counts": split_counts,
        "split_ratios": split_ratios,
        "verbs": rows,
    }


def main():
    parser = argparse.ArgumentParser("Filter event cache by verb whitelist and rebuild train/val/test with motion-id group stratification.")
    parser.add_argument("--source_dir", required=True)
    parser.add_argument("--whitelist", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--ratios", nargs=3, type=float, default=[0.8, 0.1, 0.1])
    parser.add_argument("--seed", type=int, default=20260502)
    parser.add_argument("--total_weight", type=float, default=20.0)
    parser.add_argument("--verb_weight", type=float, default=1.0)
    parser.add_argument("--improve_passes", type=int, default=5)
    parser.add_argument("--link_text_banks", action="store_true")
    parser.add_argument(
        "--allow_mirror_items",
        action="store_true",
        help=(
            "Allow source cache items whose motion id starts with M. Disabled by default because "
            "mirror events are train-only augmentation and should be added after final split assignment."
        ),
    )
    args = parser.parse_args()

    source_dir = Path(args.source_dir)
    whitelist_path = Path(args.whitelist)
    output_dir = Path(args.output_dir)
    ratios = [float(x) for x in args.ratios]
    s = sum(ratios)
    if s <= 0:
        raise ValueError("ratios must sum to > 0")
    ratios = [x / s for x in ratios]

    source_payloads = {split: _load_json(source_dir / f"motion_event_cache_{split}.json") for split in SPLITS}
    source_stats = {split: source_payloads[split].get("stats", {}) for split in SPLITS}
    source_version = int(source_payloads["train"].get("version", 3))
    all_items = _load_all_items(source_dir)
    mirror_keys = []
    for key, item in all_items.items():
        _verb, motion_id = _parse_key(key)
        item_name = str(item.get("name", motion_id))
        if _is_mirror_motion_id(motion_id) or _is_mirror_motion_id(item_name):
            mirror_keys.append(key)
    if mirror_keys and not bool(args.allow_mirror_items):
        sample = sorted(mirror_keys)[:5]
        raise ValueError(
            "Source cache contains M-id mirror events. Mirror events are train-only augmentation; "
            "run verb-stratified splitting on a non-mirrored source cache, then rebuild the final "
            "train cache with build_motion_event_cache.py --include_train_mirror. "
            f"mirror_count={len(mirror_keys)} sample={sample}"
        )
    kept_verbs = _load_kept_verbs(whitelist_path)

    filtered_items = {}
    dropped_items = {}
    for key, item in all_items.items():
        verb, _ = _parse_key(key)
        if verb in kept_verbs:
            filtered_items[key] = item
        else:
            dropped_items[key] = item

    groups = _group_items(filtered_items)
    assignment, counts_total, counts_verb, verb_totals, target_total, target_verb, objective = _assign_groups(
        groups,
        ratios,
        int(args.seed),
        total_weight=float(args.total_weight),
        verb_weight=float(args.verb_weight),
        improve_passes=int(args.improve_passes),
    )

    groups_by_id = {g["motion_id"]: g for g in groups}
    split_items = {split: {} for split in SPLITS}
    for motion_id, split in assignment.items():
        for key, item in groups_by_id[motion_id]["items"]:
            new_item = copy.deepcopy(item)
            new_item["split"] = split
            split_items[split][key] = new_item

    # Sort for deterministic JSON output.
    split_items = {split: dict(sorted(items.items())) for split, items in split_items.items()}

    output_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        payload = _build_payload(
            split,
            split_items[split],
            source_version,
            source_stats,
            kept_total_events=len(filtered_items),
            dropped_total_events=len(dropped_items),
        )
        _save_json(output_dir / f"motion_event_cache_{split}.json", payload)

    if bool(args.link_text_banks):
        for name in ("local_text_clip_bank_vitl14_336.pt", "modifier_text_clip_bank_vitl14_336.pt"):
            src = source_dir / name
            dst = output_dir / name
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            os.symlink(os.path.relpath(src, output_dir), dst)

    summary = _summarize(split_items)
    motion_sets = {}
    for split, items in split_items.items():
        ids = set()
        for key in items:
            _, motion_id = _parse_key(key)
            ids.add(motion_id)
        motion_sets[split] = ids
    overlaps = {
        "train_val": len(motion_sets["train"] & motion_sets["val"]),
        "train_test": len(motion_sets["train"] & motion_sets["test"]),
        "val_test": len(motion_sets["val"] & motion_sets["test"]),
    }
    report = {
        "source_dir": str(source_dir),
        "whitelist": str(whitelist_path),
        "output_dir": str(output_dir),
        "seed": int(args.seed),
        "ratios": {split: ratios[i] for i, split in enumerate(SPLITS)},
        "total_weight": float(args.total_weight),
        "verb_weight": float(args.verb_weight),
        "improve_passes": int(args.improve_passes),
        "source_events": int(len(all_items)),
        "kept_events": int(len(filtered_items)),
        "dropped_events": int(len(dropped_items)),
        "kept_verbs": int(len(kept_verbs)),
        "groups_motion_ids": int(len(groups)),
        "objective": float(objective),
        "target_total": {k: float(v) for k, v in target_total.items()},
        "actual_total": {k: int(v) for k, v in counts_total.items()},
        "motion_id_overlaps": overlaps,
        "summary": summary,
    }
    _save_json(output_dir / "split_report.json", report)

    print(f"source_events={len(all_items)}")
    print(f"kept_events={len(filtered_items)} dropped_events={len(dropped_items)}")
    print(f"kept_verbs={len(kept_verbs)} groups_motion_ids={len(groups)}")
    print("actual_total", {k: int(v) for k, v in counts_total.items()})
    print("split_ratios", {k: f"{v:.2%}" for k, v in summary["split_ratios"].items()})
    print("motion_id_overlaps", overlaps)
    print(f"output_dir={output_dir}")


if __name__ == "__main__":
    main()
