#!/usr/bin/env python3
"""Export MARDM event-baseline motions for EXP3 parallel-event evaluation.

This is the MARDM analogue of
``motionlab/export_parallel_eventchain_npz.py``: parallel (simultaneous upper/lower) event
generation. Mirrors rfmotion_seperate's own export_parallel_eventchain_npz.py
generation strategy exactly (pure independent lower/upper generation +
_blend_parallel_features body-part blending) -- MARDM needs zero new model
capability for this, since both halves are plain independent text-to-motion
calls (unlike EXP4's editing task, which genuinely needs new prefix/suffix
clamping).

Two pair sources (--pair-source), both shared/model-agnostic, reused unchanged:
  sublib18 (the "official" 18 real parallel pairs, val15+test3 with
    source_line_idx==0 -- exact filter ported from eval_parallel_core.py's
    own load_official_18pairs, not reimplemented differently; an earlier
    naive val+test filter without the source_line_idx condition gave 22, a
    real bug caught by cross-checking against eval_parallel_18pairs.py):
    datasets/thesis/parallel_eval_sublibrary_raw30v3.json + the raw30_v3
    event cache (for each half's parts_hint lookup via its cache_key).
  demo20 (20 hand-authored parallel pairs, fixed 150-frame length, no
    natural real occurrence -- CUSTOM_PAIRS imported directly from
    eval_molingo_exp3_demo20.py, the exact same list already used to
    generate+eval this set for MoLingo, not redefined here).

GT length source (sublib18 only; demo20 pairs hardcode length=150):
  single_motion/{motion_id}.npy frame count (decoupled from any other
  model's own generated output, unlike rfmotion's script which reads length
  from an existing fullseq NPZ -- simpler, no cross-model dependency).

Output NPZ contract (matches eval_parallel_18pairs.py / eval_molingo_exp3_
demo20.py's expectation, same as rfmotion's own EXP3① output):
  key = "{pair_id}::txt00" -> (T,135) rotroot135
  (pair_id = motion_id for sublib18, e.g. "01_walk_wave" for demo20).

The MARDM-specific deviation is generation through independent
``MARDM.generate_motion`` calls for the two halves. MotionLab's body-part
feature blender, smoothing, optional root predictor, and unified
``float32[T, 135]`` layout (132 rot6d + root position relative to frame 0)
remain unchanged. Ground-truth frame counts replace the first-party script's
dependency on a separate full-sequence export.

Example:
    python mardm/motionlab_adapters/export_mardm_parallel_eventchain_npz.py \
        --mardm-cfg motionlab/configs/config_mardm_custom138_text_baseline_2gpu.yaml \
        --mardm-ckpt motionlab/experiments/mardm/debug--mardm_custom138_text_baseline_2gpu/checkpoints/epoch=234.ckpt \
        --output-npz /path/to/mardm_parallel_eventchain.npz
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

from infer_custom138_examples import (  # noqa: E402
    reconstruct_selected_trajectory_joints,
    smooth_temporal_features,
)
from infer_custom138_freetext_chain import _blend_parallel_features  # noqa: E402
from mardm_decode_pipeline import MARDMDecodePipeline  # noqa: E402

SUBLIB = DATASETS_ROOT / "thesis" / "parallel_eval_sublibrary_raw30v3.json"
EVENT_CACHE_VAL = DATASETS_ROOT / "animation" / "newproj" / "motion_event_cache_raw30_v3" / "motion_event_cache_val.json"
EVENT_CACHE_TEST = DATASETS_ROOT / "animation" / "newproj" / "motion_event_cache_raw30_v3" / "motion_event_cache_test.json"
SINGLE_MOTION_DIR = DATASETS_ROOT / "HumanML3D" / "single_motion"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mardm-cfg", required=True)
    ap.add_argument("--mardm-ckpt", required=True)
    ap.add_argument("--output-npz", required=True)
    ap.add_argument("--pair-source", choices=["sublib18", "demo20"], default="sublib18")
    ap.add_argument("--gen-batch-size", type=int, default=32)
    ap.add_argument("--smooth-window", type=int, default=9)
    ap.add_argument("--smooth-passes", type=int, default=1)
    ap.add_argument("--root-traj-source", choices=["feature", "root_predictor_v3"], default="root_predictor_v3")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=-1, help="Only process the first N pairs (smoke test).")
    ap.add_argument("--device", default="cuda")
    return ap.parse_args()


def _load_event_caches() -> dict:
    """Load and merge val/test event-cache item mappings.

    Returns:
        dict: Cache key to event record, including ``event.parts_hint`` when
        available.
    """
    val = json.loads(EVENT_CACHE_VAL.read_text(encoding="utf-8")).get("items", {})
    test = json.loads(EVENT_CACHE_TEST.read_text(encoding="utf-8")).get("items", {})
    return {**val, **test}


def _parts_hint(cache: dict, cache_key: str, fallback: list[str]) -> list[str]:
    item = cache.get(cache_key)
    if not item:
        return fallback
    hint = item.get("event", {}).get("parts_hint")
    return list(hint) if hint else fallback


def _gt_length(motion_id: str) -> int | None:
    """Read a HumanML3D motion's frame count without loading it permanently.

    Args:
        motion_id: Bare motion identifier.

    Returns:
        int or None: Number of frames in ``single_motion/{motion_id}.npy``, or
        ``None`` if the file does not exist.
    """
    npy = SINGLE_MOTION_DIR / f"{motion_id}.npy"
    if not npy.is_file():
        return None
    return int(np.load(npy).shape[0])


def _load_items_sublib18() -> list[dict]:
    """Load the official 18 real-motion parallel pairs.

    Returns:
        list[dict]: Pair records containing id, frame length, lower/upper text,
        and active-part hints. Pairs missing ground-truth motion are omitted.

    Notes:
        The shared loader enforces 15 val plus 3 test pairs with
        ``source_line_idx == 0``; importing it prevents filter drift.
    """
    sys.path.insert(0, str(DATASETS_ROOT / "newproj" / "trainfile" / "tools"))
    from eval_parallel_core import load_official_18pairs  # noqa: E402

    pairs = load_official_18pairs(SUBLIB)
    event_cache = _load_event_caches()

    items = []
    for p in pairs:
        mid = str(p["motion_id"])
        length = _gt_length(mid)
        if length is None:
            print(f"[mardm_parallel] SKIP {mid}: no GT single_motion npy")
            continue
        items.append({
            "pair_id": mid,
            "length": length,
            "lower_text": str(p["lower"]["local_text"]),
            "upper_text": str(p["upper"]["local_text"]),
            "lower_parts": _parts_hint(event_cache, p["lower"]["cache_key"], ["lower"]),
            "upper_parts": _parts_hint(event_cache, p["upper"]["cache_key"], ["lhand", "rhand"]),
        })
    return items


def _load_items_demo20() -> list[dict]:
    """Load the shared 20 hand-authored parallel pairs.

    Returns:
        list[dict]: Pair records with fixed frame counts, lower/upper text, and
        lower-body/both-hand active-part hints.
    """
    from eval_molingo_exp3_demo20 import CUSTOM_PAIRS  # noqa: E402

    items = []
    for pair_id, lower_verb, lower_text, upper_verb, upper_text, _fullseq_text, num_frames in CUSTOM_PAIRS:
        items.append({
            "pair_id": pair_id,
            "length": int(num_frames),
            "lower_text": lower_text,
            "upper_text": upper_text,
            "lower_parts": ["lower"],
            "upper_parts": ["lhand", "rhand"],
        })
    return items


def main() -> int:
    """Generate, body-part blend, and export all selected parallel pairs.

    Returns:
        int: Zero on successful export.

    Outputs:
        ``--output-npz`` maps ``{pair_id}::txt00`` to
        ``float32[T, 135]`` rotroot135 arrays.

    Notes:
        Each lower/upper request uses the same target length in frames. Root
        prediction runs once after blending because the blender retains the
        lower event's root channels and discards the upper event's root channels.
    """
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    items = _load_items_sublib18() if args.pair_source == "sublib18" else _load_items_demo20()
    if args.limit > 0:
        items = items[: args.limit]
    print(f"[mardm_parallel] {len(items)} pairs (source={args.pair_source})")

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    pipe = MARDMDecodePipeline(cfg_path=args.mardm_cfg, ckpt_path=args.mardm_ckpt, device=str(device))
    print(f"[mardm_parallel] MARDM pipeline ready (device={pipe.device})")

    # ── flatten lower+upper into one batched generation request list ──────────
    requests = []  # (pair_id, half, text, length)
    for it in items:
        requests.append((it["pair_id"], "lower", it["lower_text"], it["length"]))
        requests.append((it["pair_id"], "upper", it["upper_text"], it["length"]))

    raw_by_key: dict[tuple[str, str], torch.Tensor] = {}
    with torch.no_grad():
        for start in range(0, len(requests), args.gen_batch_size):
            batch = requests[start:start + args.gen_batch_size]
            texts = [r[2] for r in batch]
            lens = [r[3] for r in batch]
            gen = pipe.model.generate_motion(texts=texts, target_lengths=lens)  # (B, maxT, 138)
            for j, (pid, half, _text, length) in enumerate(batch):
                raw_by_key[(pid, half)] = gen[j, :length].detach().cpu()
            print(f"[mardm_parallel] generation {min(start + args.gen_batch_size, len(requests))}/{len(requests)}", flush=True)

    # ── per-pair post-process (smoothing + root predictor) + blend ───────────
    npz_data: dict[str, np.ndarray] = {}
    mean_np = pipe.mean138.cpu().float().numpy()
    std_np = pipe.std138.cpu().float().numpy()

    with torch.no_grad():
        for it in items:
            pid = it["pair_id"]
            # Only smooth each half here -- root prediction happens once below,
            # AFTER blending, since _blend_parallel_features always keeps the
            # "lower" half's root_pos/root_vel channels (132:138) verbatim and
            # discards the "upper" half's entirely; running root predictor
            # per-half before blending would be pure wasted compute (its output
            # never survives the blend either way).
            per_half_feats: list[tuple[dict, torch.Tensor]] = []
            for half, parts_key in (("lower", "lower_parts"), ("upper", "upper_parts")):
                raw_feat = raw_by_key[(pid, half)].to(device=pipe.device, dtype=torch.float32)
                feat_sm, eff_win = smooth_temporal_features(raw_feat, args.smooth_window, args.smooth_passes)
                traj_features = feat_sm if eff_win > 1 else raw_feat
                per_half_feats.append(({"active_parts": it[parts_key]}, traj_features))

            blended = _blend_parallel_features(per_half_feats)  # (T, 138) normalised

            feat_denorm = blended.detach().cpu().numpy() * std_np[None] + mean_np[None]
            rot6d = feat_denorm[:, :132]
            if args.root_traj_source == "root_predictor_v3":
                _, root_traj, _ = reconstruct_selected_trajectory_joints(
                    blended, pipe.mean138, pipe.std138, pipe.smpl_model,
                    root_traj_source="root_predictor_v3", root_predictor_runtime=pipe.root_runtime,
                )
                root_np = root_traj.detach().cpu().numpy()
            else:
                root_np = feat_denorm[:, 132:135]
            root_rel = root_np - root_np[:1]
            motion135 = np.concatenate([rot6d, root_rel], axis=1).astype(np.float32)

            npz_data[f"{pid}::txt00"] = motion135
            print(f"  {pid} | T={motion135.shape[0]} | lower='{it['lower_text'][:30]}' upper='{it['upper_text'][:30]}'", flush=True)

    out_path = Path(args.output_npz).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **npz_data)
    print(f"[mardm_parallel] done. {len(npz_data)} pairs -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
