#!/usr/bin/env python3
"""Build the clean multi-event sample manifest used by edit experiments.

The script groups records from the semantic-v1 test event-cache JSON by
``(motion_id, line_idx)``, merges strongly overlapping events into temporal
slots, and retains captions having at least two single-event slots. Cache
``seg=[start,end]`` values are inclusive raw 30-fps frame indices; the overlap
heuristic nevertheless uses endpoint differences exactly as implemented.

Inputs:
    A semantic event-cache JSON whose ``items`` mapping uses keys containing
    ``verb|motion_id|start|end|line_idx|...``, plus HumanML3D ``.npy`` motion
    arrays used only to obtain ``n_frames``.
Outputs:
    ``edit_experiment_event_doc.json`` with ``meta`` counts and ``samples``.
    Each sample stores caption provenance and ordered ``slots`` containing the
    inclusive segment, local text/token offsets, part hints, and context flags.

Example:
    python common/event_processing/trainfile/tools/build_edit_event_doc.py \
      --cache      datasets/animation/newproj/motion_event_cache_semantic_v1/motion_event_cache_test.json \
      --motion-dir datasets/HumanML3D/single_motion \
      --out        <WORK>/edit_experiment_event_doc.json

Notes:
    Neither input ships with the repository: the semantic-v1 cache is rebuilt with
    build_semantic_motion_event_cache.py, and the motion cache is regenerated
    locally (see datasets/README.md). The defaults point at the layout the authors
    used; pass the three arguments to run against your own.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import date
import argparse
from pathlib import Path

import numpy as np

# Fixed legacy paths.
_THIS = Path(__file__).resolve()
_DATASETS = _THIS.parents[4] / "datasets"   # <repo>/datasets

SEMANTIC_V1_TEST = _DATASETS / "animation/newproj/motion_event_cache_semantic_v1/motion_event_cache_test.json"
MOTION_DIR       = _DATASETS / "HumanML3D/single_motion"
OUT_PATH         = _DATASETS / "thesis/edit_workspace/edit_experiment_event_doc.json"

# Events are parallel only when overlap exceeds 50% of the shorter span.
PARALLEL_THR = 0.5


# Helpers.

def overlap_ratio(seg_a: list, seg_b: list) -> float:
    """Measure overlap relative to the shorter endpoint-difference span.

    Args:
        seg_a: Two raw-frame endpoints ``[start, end]``.
        seg_b: Two raw-frame endpoints ``[start, end]``.

    Returns:
        Overlap ratio in ``[0, 1]``, or ``0`` for disjoint/degenerate spans.

    Notes:
        Although source-cache endpoints are inclusive, this legacy heuristic uses
        ``end - start`` and ``s >= e`` as if the intervals were half-open. The
        distinction can affect one-frame or boundary-touching events.
    """
    s = max(seg_a[0], seg_b[0])
    e = min(seg_a[1], seg_b[1])
    if s >= e:
        return 0.0
    min_len = min(seg_a[1] - seg_a[0], seg_b[1] - seg_b[0])
    if min_len <= 0:
        return 0.0
    return (e - s) / min_len


def tokenize_caption(caption: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9\-']+", caption)


def get_motion_n_frames(motion_id: str, motion_dir: Path = MOTION_DIR) -> int | None:
    """Return the raw motion-array length, or ``None`` if its file is absent."""
    path = Path(motion_dir) / f"{motion_id}.npy"
    if not path.is_file():
        return None
    arr = np.load(str(path))
    return int(arr.shape[0])


# Manifest construction.

def build_doc(cache_json: Path = None, motion_dir: Path = None) -> dict:
    """Construct the edit-event manifest from the fixed cache and motion roots.

    Returns:
        A JSON-serializable mapping with ``meta`` build/source/count fields and a
        ``samples`` list. Each sample contains ``motion_id``, ``line_idx``, caption,
        raw motion length, and time-ordered single-event slots. Slot ``seg`` ends
        are inclusive raw 30-fps indices; ``word_start``/``word_end`` preserve the
        cache parser's caption-token offsets.

    Raises:
        FileNotFoundError: If the fixed semantic-cache path is unavailable.
        ValueError: If a cache key cannot supply integer segment endpoints.
    """
    cache_json = Path(cache_json) if cache_json else SEMANTIC_V1_TEST
    motion_dir = Path(motion_dir) if motion_dir else MOTION_DIR
    print(f"Loading {cache_json} ...")
    with cache_json.open(encoding="utf-8") as f:
        raw = json.load(f)
    items: dict = raw.get("items", raw)
    print(f"  {len(items)} entries total")

    # ── step 1: parse keys, group by (motion_id, line_idx) ──────────────────
    groups: dict[tuple, list] = defaultdict(list)
    for key, val in items.items():
        parts = key.split("|")
        if len(parts) < 6:
            continue
        verb       = parts[0]
        motion_id  = parts[1]
        seg_start  = int(parts[2])
        seg_end    = int(parts[3])
        line_idx   = parts[4]   # e.g. "line2"
        ev         = val.get("event", {})
        groups[(motion_id, line_idx)].append({
            "verb":           verb,
            "seg":            [seg_start, seg_end],
            "local_text":     ev.get("local_text", ""),
            "local_start":    ev.get("local_start"),
            "local_end":      ev.get("local_end"),
            "normalize_type": ev.get("normalize_type", ""),
            "parts_hint":     ev.get("parts_hint", []),
            "raw_index":      ev.get("raw_index", 999),
            "caption":        val.get("caption", ""),
        })

    # Raw parser order is needed later to report each slot's textual position.
    for k in groups:
        groups[k].sort(key=lambda x: x["raw_index"])

    # ── step 2: parallel detection → build slots ────────────────────────────
    samples = []
    n_multi_before = 0
    n_multi_after  = 0

    for (motion_id, line_idx), evs in groups.items():
        # A slot grows transitively as each event overlaps any existing member.
        slots: list[list[dict]] = []
        for ev in evs:
            merged = False
            for slot in slots:
                if any(overlap_ratio(ev["seg"], other["seg"]) > PARALLEL_THR for other in slot):
                    slot.append(ev)
                    merged = True
                    break
            if not merged:
                slots.append([ev])

        if len(slots) < 2:
            continue
        n_multi_before += 1

        # Compound slots are excluded so each edit target has one unambiguous verb.
        if not all(len(s) == 1 for s in slots):
            continue
        n_multi_after += 1

        caption  = evs[0]["caption"]
        words    = tokenize_caption(caption)
        n_frames = get_motion_n_frames(motion_id, motion_dir)

        # Edit context is defined by temporal order, not caption order.
        slots_sorted = sorted(slots, key=lambda s: s[0]["seg"][0])

        slot_recs = []
        for time_rank, slot in enumerate(slots_sorted):
            ev = slot[0]
            # Retain the original textual rank for temporal/text-order comparisons.
            text_rank = next(
                i for i, s in enumerate(slots) if s[0]["verb"] == ev["verb"]
                and s[0]["seg"] == ev["seg"]
            )
            slot_recs.append({
                "slot_idx":   time_rank,
                "text_idx":   text_rank,
                "verb":       ev["verb"],
                "seg":        ev["seg"],
                "local_text": ev["local_text"],
                "word_start": ev["local_start"],
                "word_end":   ev["local_end"],
                "parts_hint": ev["parts_hint"],
                # These flags determine which sides can provide edit context.
                "has_pre":    time_rank > 0,
                "has_post":   time_rank < len(slots_sorted) - 1,
            })

        samples.append({
            "motion_id": motion_id,
            "line_idx":  line_idx,
            "caption":   caption,
            "n_frames":  n_frames,
            "n_slots":   len(slot_recs),
            "slots":     slot_recs,
        })

    samples.sort(key=lambda x: (x["motion_id"], x["line_idx"]))
    print(f"  Groups with >=2 parallel-filtered slots: {n_multi_before}")
    print(f"  Clean samples (all single-event slots):  {n_multi_after}")
    print(f"  Final (after motion file check):         {len(samples)}")

    # Bilateral slots are the cleanest middle-action edit candidates.
    n_bilateral = sum(
        1 for s in samples
        for slot in s["slots"] if slot["has_pre"] and slot["has_post"]
    )
    print(f"  Slots with bilateral context: {n_bilateral}")

    doc = {
        "meta": {
            "build_date":      str(date.today()),
            "source_cache":    str(cache_json),
            "parallel_thr":    PARALLEL_THR,
            "n_samples":       len(samples),
            "n_slots_total":   sum(s["n_slots"] for s in samples),
            "n_bilateral_slots": n_bilateral,
        },
        "samples": samples,
    }
    return doc


def parse_args() -> argparse.Namespace:
    """Parse the input and output paths, defaulting to the previous constants.

    The semantic event cache and the motion cache are not shipped with the
    repository, and the output used to be written to a fixed location inside a
    working directory that a clone does not have, so all three are arguments now.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser(
        description="Build the EXP4 A-slot document from the semantic event cache.")
    p.add_argument("--cache", default=str(SEMANTIC_V1_TEST),
                   help="Semantic-v1 test event cache json.")
    p.add_argument("--motion-dir", default=str(MOTION_DIR),
                   help="Per-joint motion cache directory the segment lengths come from.")
    p.add_argument("--out", default=str(OUT_PATH), help="Output document path.")
    return p.parse_args()


def main():
    """Build the fixed manifest, write indented JSON, and print sample previews."""
    args = parse_args()
    out_path = Path(args.out)
    doc = build_doc(Path(args.cache), Path(args.motion_dir))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved → {out_path}")

    # Representative previews make obvious slot-ordering errors easy to spot.
    print("\n--- Sample previews ---")
    shown = 0
    for s in doc["samples"]:
        if s["n_slots"] >= 3 and shown < 2:
            print(f"\n[3-slot] {s['motion_id']} {s['line_idx']}: {s['caption'][:80]}")
            for slot in s["slots"]:
                ctx = ("bilateral" if slot["has_pre"] and slot["has_post"]
                       else "left" if slot["has_pre"] else "right" if slot["has_post"] else "none")
                print(f"  [{slot['slot_idx']}] {slot['verb']:10s} seg={slot['seg']}  ctx={ctx}  '{slot['local_text'][:40]}'")
            shown += 1
    for s in doc["samples"][:3]:
        if s["n_slots"] == 2:
            print(f"\n[2-slot] {s['motion_id']} {s['line_idx']}: {s['caption'][:80]}")
            for slot in s["slots"]:
                ctx = "left" if slot["has_pre"] else "right"
                print(f"  [{slot['slot_idx']}] {slot['verb']:10s} seg={slot['seg']}  ctx={ctx}  '{slot['local_text'][:40]}'")


if __name__ == "__main__":
    main()
