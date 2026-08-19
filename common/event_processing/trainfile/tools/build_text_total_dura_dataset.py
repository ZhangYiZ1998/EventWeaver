"""Build caption-to-total-duration JSONL datasets in raw 30-fps frame units.

The script joins split names, caption text files, and raw motion NPY arrays. Every valid
caption line for a motion receives that motion's complete leading-dimension frame count;
caption crop tags are preserved as metadata but do not change the duration target.

Inputs: Dataset split/text/motion paths from ``datasets/configs/datasets.yaml``, split name
    lists, ``<name>.txt`` caption files, and ``<name>.npy`` motion arrays.
Outputs: ``text_total_dura_{split}.jsonl`` and ``build_summary.json``. Each JSONL record
    contains ``split``, ``name``, ``source_line_idx``, ``caption``, ``pos_tag_seq``,
    ``f_tag``, ``to_tag``, ``total_frames``, ``total_dura``, and
    ``duration_unit="frames_30fps"``. The summary records paths and per-split counts.

Example:
    python common/event_processing/trainfile/tools/build_text_total_dura_dataset.py \
        --splits train,val,test
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from data.datasetutil import read_split_names


def parse_args():
    parser = argparse.ArgumentParser("Build text->total_dura dataset in raw30 frame units")
    parser.add_argument("--splits", type=str, default="train,val,test")
    parser.add_argument("--out_dir", type=str, default="checkpoints/newproj/text_total_dura_dataset_raw30")
    parser.add_argument("--max_names_per_split", type=int, default=-1)
    parser.add_argument("--max_samples_per_split", type=int, default=-1)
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
    cfg_path = root / "configs" / "datasets.yaml"
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg["human3d_path"]


def _parse_text_line(raw_line: str) -> Optional[Tuple[str, str, float, float]]:
    """Parse ``caption#pos_tags#from#to`` metadata with tolerant tag fallback.

    Args:
        raw_line: One caption-file line.

    Returns:
        ``(caption, pos_tag_seq, f_tag, to_tag)`` or ``None`` for an empty caption. Missing
        or malformed numeric tags fall back to ``0.0``; the tags are metadata and do not
        crop the total-duration target.
    """

    line = str(raw_line).rstrip("\n")
    if not line:
        return None
    parts = line.split("#")
    if not parts:
        return None
    caption = parts[0].strip()
    if not caption:
        return None
    pos = parts[1].strip() if len(parts) > 1 else ""
    try:
        f_tag = float(parts[2]) if len(parts) > 2 and parts[2] != "" else 0.0
        to_tag = float(parts[3]) if len(parts) > 3 and parts[3] != "" else 0.0
    except ValueError:
        f_tag = 0.0
        to_tag = 0.0
    return caption, pos, f_tag, to_tag


def _motion_total_frames(name: str, motion_root: Path, cache: Dict[str, int]) -> Optional[int]:
    """Read and memoize an NPY motion's leading raw-frame dimension.

    Returns:
        Raw 30-fps frame count, or ``None`` if ``<motion_root>/<name>.npy`` is absent.
    """

    if name in cache:
        return cache[name]
    npy_path = motion_root / f"{name}.npy"
    if not npy_path.exists():
        return None
    arr = np.load(npy_path, mmap_mode="r")
    total = int(arr.shape[0])
    cache[name] = total
    return total


def save_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    """Write total-duration records as one ASCII-escaped JSON object per line.

    Args:
        path: Destination JSONL path; missing parents are created.
        records: Mappings with source metadata and integer ``total_frames``/``total_dura``
            in raw 30-fps frames.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=True) + "\n")


if __name__ == "__main__":
    args = parse_args()
    root = _datasets_root()
    path_cfg = _load_dataset_paths(root)
    split_root = root / path_cfg["split"]
    text_root = root / path_cfg["text"]
    motion_root = Path(path_cfg["12d"])
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    total_frames_cache: Dict[str, int] = {}
    summary = {
        "split_root": str(split_root),
        "text_root": str(text_root),
        "motion_root": str(motion_root),
        "duration_unit": "frames_30fps",
        "splits": {},
    }

    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        names, split_files = read_split_names(split_root, "human3d", split)
        if int(args.max_names_per_split) > 0:
            names = names[: int(args.max_names_per_split)]
        stats = {
            "split_files": split_files,
            "names": len(names),
            "missing_motion": 0,
            "missing_text": 0,
            "kept": 0,
        }
        records: List[Dict[str, Any]] = []
        for name in names:
            total_frames = _motion_total_frames(name, motion_root, total_frames_cache)
            if total_frames is None:
                stats["missing_motion"] += 1
                continue
            text_path = text_root / f"{name}.txt"
            if not text_path.exists():
                stats["missing_text"] += 1
                continue
            with text_path.open("r", encoding="utf-8") as f:
                for line_idx, raw_line in enumerate(f):
                    parsed = _parse_text_line(raw_line)
                    if parsed is None:
                        continue
                    caption, pos_tag_seq, f_tag, to_tag = parsed
                    records.append(
                        {
                            "split": split,
                            "name": str(name),
                            "source_line_idx": int(line_idx),
                            "caption": caption,
                            "pos_tag_seq": pos_tag_seq,
                            "f_tag": float(f_tag),
                            "to_tag": float(to_tag),
                            "total_frames": int(total_frames),
                            "total_dura": int(total_frames),
                            "duration_unit": "frames_30fps",
                        }
                    )
                    if int(args.max_samples_per_split) > 0 and len(records) >= int(args.max_samples_per_split):
                        break
                if int(args.max_samples_per_split) > 0 and len(records) >= int(args.max_samples_per_split):
                    break
        stats["kept"] = len(records)
        out_path = out_dir / f"text_total_dura_{split}.jsonl"
        save_jsonl(out_path, records)
        summary["splits"][split] = {
            "jsonl": str(out_path),
            **stats,
        }
        print(json.dumps({"split": split, **stats}, ensure_ascii=True, indent=2))

    with (out_dir / "build_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=True, indent=2)
