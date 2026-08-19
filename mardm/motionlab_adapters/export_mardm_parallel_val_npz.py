#!/usr/bin/env python3
"""Export MARDM full-sequence motions for EXP3 parallel-event evaluation.

This is the MARDM analogue of ``motionlab/export_parallel_val_npz.py``:
generate the whole-sentence caption directly (no
event splitting), matching rfmotion_seperate's own export_parallel_val_npz.py
strategy.

Two pair sources (--pair-source), both shared/model-agnostic, reused unchanged:
  sublib18 (the "official" 18 real parallel pairs, val15+test3 with
    source_line_idx==0 -- exact filter ported from eval_parallel_core.py's
    own load_official_18pairs; an earlier naive val+test filter without the
    source_line_idx condition gave 22, a real bug caught by cross-checking
    against eval_parallel_18pairs.py). Text comes from the real caption for
    that motion_id (whole-sentence, matching how the fullseq model was
    trained) -- NOT the sublibrary's own lower/upper local_text fields.
    Getting the real caption requires bypassing dm.test_dataloader() (a
    config quirk: EVAL.SPLIT="test" makes datamodule.val_dataset actually
    read the test split file) -- instantiate Custom138TextDataset directly
    per split ("val"/"test") instead, exactly mirroring rfmotion's own fix
    (see its export_parallel_val_npz.py comment).
  demo20 (20 hand-authored parallel pairs, fixed 150-frame length -- CUSTOM_
    PAIRS imported directly from eval_molingo_exp3_demo20.py, using its
    fullseq_text field, the same merged single-sentence description already
    used/validated for MoLingo's own demo20 fullseq generation).

Output NPZ contract (matches eval_parallel_18pairs.py / eval_molingo_exp3_
demo20.py's expectation): key = "{pair_id}::txt00" -> (T,135) rotroot135
(pair_id = motion_id for sublib18, e.g. "01_walk_wave" for demo20).

The MARDM-specific deviation is direct generation through
``MARDMDecodePipeline``. Dataset caption recovery deliberately instantiates
the true val/test ``Custom138TextDataset`` rather than the configured
DataModule, whose evaluation split may point both loaders at test. Output still
uses the unified ``float32[T, 135]`` layout: 132 rot6d values and root position
relative to frame 0.

Example:
    python mardm/motionlab_adapters/export_mardm_parallel_val_npz.py \
        --mardm-cfg motionlab/configs/config_mardm_custom138_text_baseline_2gpu.yaml \
        --mardm-ckpt motionlab/experiments/mardm/debug--mardm_custom138_text_baseline_2gpu/checkpoints/epoch=234.ckpt \
        --output-npz /path/to/mardm_parallel_val.npz
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent  # Repository root.
MOTIONLAB_ROOT = WORKSPACE_ROOT / "motionlab"
DATASETS_ROOT = WORKSPACE_ROOT / "datasets"
for _p in (str(DATASETS_ROOT), str(MOTIONLAB_ROOT)):
    if _p in sys.path:
        sys.path.remove(_p)
sys.path.insert(0, str(MOTIONLAB_ROOT))
sys.path.insert(0, str(DATASETS_ROOT))
MOLINGO_ADAPTERS_ROOT = WORKSPACE_ROOT / "molingo" / "motionlab_adapters"  # Shared demo20 definitions.
if str(MOLINGO_ADAPTERS_ROOT) not in sys.path:
    sys.path.insert(0, str(MOLINGO_ADAPTERS_ROOT))

from mardm_decode_pipeline import MARDMDecodePipeline  # noqa: E402

SUBLIB = DATASETS_ROOT / "thesis" / "parallel_eval_sublibrary_raw30v3.json"
SINGLE_MOTION_DIR = DATASETS_ROOT / "HumanML3D" / "single_motion"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mardm-cfg", required=True)
    ap.add_argument("--mardm-ckpt", required=True)
    ap.add_argument("--output-npz", required=True)
    ap.add_argument("--pair-source", choices=["sublib18", "demo20"], default="sublib18")
    ap.add_argument("--gen-batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=-1, help="Only process the first N pairs (smoke test).")
    ap.add_argument("--device", default="cuda")
    return ap.parse_args()


def _gt_length(motion_id: str) -> int | None:
    """Return the ground-truth motion length in frames, if available."""
    npy = SINGLE_MOTION_DIR / f"{motion_id}.npy"
    if not npy.is_file():
        return None
    return int(np.load(npy).shape[0])


def _names_and_texts_for_split(cfg, split: str, target_names: set[str]) -> dict[str, str]:
    """Load the first whole-sentence caption for requested split members.

    Args:
        cfg: MARDM/Custom138 configuration.
        split: Literal dataset split name, normally ``"val"`` or ``"test"``.
        target_names: Bare motion ids to resolve.

    Returns:
        dict[str, str]: Motion id to first candidate caption. Missing names are
        omitted.

    Notes:
        Direct dataset construction bypasses the DataModule evaluation-split
        override described in the module docstring.
    """
    from rfmotion.data.Custom138 import Custom138TextDataset

    ds = Custom138TextDataset(cfg=cfg, dataset_name="custom138", split_file="", split=split)
    out: dict[str, str] = {}
    for item in ds.items:
        name = str(item.get("name", ""))
        if name in target_names and name not in out:
            texts = item.get("texts") or [item.get("text", "")]
            out[name] = str(texts[0])
    return out


def _load_items_sublib18(cfg) -> list[dict]:
    """Resolve official pair ids to whole captions and GT frame lengths.

    Args:
        cfg: MARDM/Custom138 configuration used to instantiate each split.

    Returns:
        list[dict]: Records with ``pair_id``, ``text``, and ``length`` in frames.
        Missing captions and missing ground-truth motion files are omitted.
    """
    sys.path.insert(0, str(DATASETS_ROOT / "newproj" / "trainfile" / "tools"))
    from eval_parallel_core import load_official_18pairs  # noqa: E402

    pairs = load_official_18pairs(SUBLIB)
    by_split: dict[str, set[str]] = {"val": set(), "test": set()}
    for p in pairs:
        by_split[str(p["split"])].add(str(p["motion_id"]))
    print(f"[mardm_parallel_val] sublib18: val={len(by_split['val'])}, test={len(by_split['test'])}")

    name_to_text: dict[str, str] = {}
    for split, names in by_split.items():
        if not names:
            continue
        found = _names_and_texts_for_split(cfg, split, names)
        print(f"[mardm_parallel_val] split={split}: {len(found)}/{len(names)} names found")
        name_to_text.update(found)

    items = []
    for mid, text in name_to_text.items():
        length = _gt_length(mid)
        if length is None:
            print(f"[mardm_parallel_val] SKIP {mid}: no GT single_motion npy")
            continue
        items.append({"pair_id": mid, "text": text, "length": length})
    return items


def _load_items_demo20() -> list[dict]:
    """Return shared demo20 ids, full-sequence captions, and frame lengths."""
    from eval_molingo_exp3_demo20 import CUSTOM_PAIRS  # noqa: E402

    items = []
    for pair_id, _lower_verb, _lower_text, _upper_verb, _upper_text, fullseq_text, num_frames in CUSTOM_PAIRS:
        items.append({"pair_id": pair_id, "text": fullseq_text, "length": int(num_frames)})
    return items


def main() -> int:
    """Generate whole-caption motions and export the parallel-pair NPZ.

    Returns:
        int: Zero on successful export.

    Outputs:
        ``--output-npz`` maps ``{pair_id}::txt00`` to
        ``float32[T, 135]`` rotroot135 arrays, with ``T`` in frames.
    """
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    pipe = MARDMDecodePipeline(cfg_path=args.mardm_cfg, ckpt_path=args.mardm_ckpt, device=str(device))
    print(f"[mardm_parallel_val] MARDM pipeline ready (device={pipe.device})")

    items = _load_items_sublib18(pipe.cfg) if args.pair_source == "sublib18" else _load_items_demo20()
    if args.limit > 0:
        items = items[: args.limit]
    print(f"[mardm_parallel_val] {len(items)} pairs (source={args.pair_source}) with resolved text+length")

    npz_data: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for start in range(0, len(items), args.gen_batch_size):
            batch = items[start:start + args.gen_batch_size]
            rotroot135_list = pipe.generate_rotroot135(
                texts=[it["text"] for it in batch],
                target_lengths=[it["length"] for it in batch],
            )
            for it, arr in zip(batch, rotroot135_list):
                npz_data[f"{it['pair_id']}::txt00"] = arr
            print(f"[mardm_parallel_val] generated {min(start + args.gen_batch_size, len(items))}/{len(items)}", flush=True)

    for it in items:
        print(f"  {it['pair_id']} | T={it['length']} | {it['text'][:60]}")

    out_path = Path(args.output_npz).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **npz_data)
    print(f"[mardm_parallel_val] done. {len(npz_data)} pairs -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
