#!/usr/bin/env python3
"""
infer_custom138_freetext_chain.py

End-to-end pipeline: free text → event plan → custom138 chain generation.

Pipeline:
  1. Text  →  build_event_sequence_plan  →  event_plan  (text + num_frames per event)
  2. Event 0:  generate_text_features_batch  (pure text-to-motion)
  3. Event N:  generate_text_inpaint_features_batch  (tail-prefix inpainting)
  4. Boundary & temporal smoothing, root predictor v3, chain assembly
  5. Output: chain_sequence.npz  (same schema as infer_custom138_event_chain.py)

Usage:
  python infer_custom138_freetext_chain.py \\
    --experiment-dir /path/to/custom138_text_baseline_2gpu \\
    --text "A person punches with right fist then kicks with left foot." \\
    [--plan-json /path/to/pre_computed_plan.json]   # skip re-planning
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

# ── path setup ────────────────────────────────────────────────────────────────
MOTIONLAB_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = MOTIONLAB_ROOT.parent
DATASETS_ROOT = WORKSPACE_ROOT / "datasets"
if str(DATASETS_ROOT) in sys.path:
    sys.path.remove(str(DATASETS_ROOT))
sys.path.insert(0, str(DATASETS_ROOT))

# ── MotionLab imports ─────────────────────────────────────────────────────────
from infer_custom138_examples import (  # noqa: E402
    _apply_rigid_transform_to_joints,
    _extract_aligned_generated_tail_source,
    _normalize_lengths,
    _replace_custom138_feature_root_positions,
    _resolve_root_predictor_checkpoint,
    ROOT_PREDICTOR_V1_CFG,
    ROOT_PREDICTOR_V3_CKPT,
    ROOT_PREDICTOR_HUMAN3D_MEAN,
    ROOT_PREDICTOR_HUMAN3D_STD,
    ROOT_PREDICTOR_GLOBAL_MEAN,
    ROOT_PREDICTOR_GLOBAL_STD,
    decode_custom138_root_rotation_matrices,
    generate_text_features_batch,
    generate_text_inpaint_features_batch,
    load_model_and_dataset,
    load_root_predictor_v3,
    load_runtime_config,
    maybe_render,
    reconstruct_selected_trajectory_joints,
    resolve_best_checkpoint,
    resolve_latest_config,
    resolve_runtime_device,
    resolve_smpl_model_path,
    smooth_temporal_features,
)
from infer_custom138_event_chain import (  # noqa: E402
    _assemble_chain_features_138d,
    _smooth_inpaint_boundary,
)
from models.smpl_joint import SMPLJoint  # noqa: E402

# ── duration predictor ────────────────────────────────────────────────────────
# Paths are relative to DATASETS_ROOT (the script changes sys.path to include it)
_DEFAULT_TOTAL_CFG = str(DATASETS_ROOT / "newproj/configs/archive_20260506/text_total_dura_raw30.yaml")
_DEFAULT_EVENT_CFG = str(DATASETS_ROOT / "newproj/configs/archive_20260506/event_dura_v2_raw30.yaml")
_DEFAULT_TOTAL_CKPT = str(WORKSPACE_ROOT / "datasets/checkpoints/newproj/text_total_dura_predictor_raw30/total_best.ckpt")
_DEFAULT_EVENT_CKPT = str(WORKSPACE_ROOT / "datasets/checkpoints/newproj/event_dura_v2_predictor_raw30/event_best.ckpt")

# ─────────────────────────────────────────────────────────────────────────────
# build_event_sequence_plan reads TRAIN_JSONL as a path relative to CWD.
# The config uses "checkpoints/newproj/...", which resolves only from DATASETS_ROOT.
# Use this context manager to temporarily chdir so the relative path resolves.

@contextmanager
def _chdir(path: Path):
    """Context manager that chdirs into ``path`` and restores the previous cwd on exit.

    Args:
        path (Path): Directory to switch into for the duration of the block.
    """
    prev = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)


# ── 138D feature layout ───────────────────────────────────────────────────────
_FEAT_DIM = 138
_ROOT_POS_START = 22 * 6  # 132

# ── PART4 → SMPL joint indices (22-joint SMPL, standard order) ────────────────
# Derived from T2M kinematic chains in common/datautil.py:
#   spine:  [0,3,6,9,12,15]       rhand: [14,17,19,21]
#   lower:  [1,2,4,5,7,8,10,11]
# NOTE: part.py model convention (partlst[1]=lhand, partlst[2]=rhand) uses
#   lhand → joints [14,17,19,21]  (SMPL anatomically right arm, viewer's left)
#   rhand → joints [13,16,18,20]  (SMPL anatomically left arm, viewer's right)
# This is a viewer-perspective naming. Match it exactly so blend copies the
# correct channels.
# root_pos/root_vel (channels 132:138) follow "lower" (locomotion source).
_PART4_JOINTS: dict[str, list[int]] = {
    "spine": [0, 3, 6, 9, 12, 15],
    "lhand": [14, 17, 19, 21],   # model's lhand: viewer-left / SMPL-right arm
    "rhand": [13, 16, 18, 20],   # model's rhand: viewer-right / SMPL-left arm
    "lower": [1, 2, 4, 5, 7, 8, 10, 11],
}

def _part4_channels(part: str) -> list[int]:
    """Return the rot6d channel indices (into 138D) for a PART4 name.

    Args:
        part (str): One of ``"spine"``, ``"lhand"``, ``"rhand"``, ``"lower"``.

    Returns:
        list[int]: Channel indices in ``[0, 132)``, six per owned joint.

    Raises:
        KeyError: If ``part`` is not a PART4 name.
    """
    joints = _PART4_JOINTS[part]
    chs: list[int] = []
    for j in joints:
        chs.extend(range(j * 6, j * 6 + 6))
    return chs


def _blend_parallel_features(
    results: list[tuple[dict, torch.Tensor]],
) -> torch.Tensor:
    """Blend full-body features from parallel events by body-part ownership.

    Args:
        results: list of (event_plan_entry, chain_feat (T,138)) for each
                 parallel event. chain_feat is already in normalised feature
                 space with root predictor applied.

    Returns:
        Blended (T, 138) tensor.

    Blending rule:
      - The event that owns 'lower' is the "locomotion base": it provides
        spine, lower, root_pos/root_vel (132:138), and any part not claimed
        by any other event.
      - Each other event contributes only its explicitly listed active_parts
        channels (rhand / lhand).
      - If no event owns 'lower', the first event acts as the base.
    """
    if not results:
        raise ValueError("_blend_parallel_features: results list is empty")
    if len(results) == 1:
        return results[0][1]

    # Determine the "base" event (lower owner)
    base_feat: torch.Tensor | None = None
    for ep, feat in results:
        parts = {str(p) for p in ep.get("active_parts", [])}
        if "lower" in parts:
            base_feat = feat
            break
    if base_feat is None:
        base_feat = results[0][1]  # fallback: first event

    T = base_feat.shape[0]
    blended = base_feat.clone()

    # For each non-base event, overwrite its claimed part channels
    for ep, feat in results:
        if feat is base_feat:
            continue
        parts = {str(p) for p in ep.get("active_parts", [])}
        for part in parts:
            if part in _PART4_JOINTS:
                channels = _part4_channels(part)
                # Trim to T in case lengths differ (take min)
                t_use = min(T, feat.shape[0])
                blended[:t_use, channels] = feat[:t_use, channels]

    return blended


# ─────────────────────────────────────────────────────────────────────────────
# Batch construction helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_text_gen_batch(text: str, num_frames: int, verb: str, device: torch.device) -> dict:
    """Build a batch for the chain head: pure text-to-motion, no inpainting prefix.

    Args:
        text (str): Prompt for this event.
        num_frames (int): Requested output length; only the zero ``motion`` tensor's
            shape communicates it to the generator.
        verb (str): Verb label, used for stage2 LoRA selection.
        device (torch.device): Device the placeholder motion tensor is created on.

    Returns:
        dict: Batch with ``text``, ``motion`` ``(1, num_frames, 138)`` zeros,
            ``length``, ``verb`` and ``key``.
    """
    return {
        "text": [text],
        "motion": torch.zeros(1, num_frames, _FEAT_DIM, dtype=torch.float32, device=device),
        "length": [num_frames],
        "verb": [verb],
        "key": ["freetext_event_0"],
    }


def _make_inpaint_batch(
    text: str,
    num_frames: int,
    verb: str,
    tail_features: torch.Tensor,
    device: torch.device,
) -> dict:
    """Build a batch for a non-head event: inpainting on the previous event's tail.

    Args:
        text (str): Prompt for this event.
        num_frames (int): Requested length of the newly generated segment, excluding
            the prefix.
        verb (str): Verb label, used for stage2 LoRA selection.
        tail_features (torch.Tensor): Shape ``(Tb, 138)``. Normalized, already
            re-anchored prefix frames from the previous event.
        device (torch.device): Device the tensors are placed on.

    Returns:
        dict: Batch with ``text``, ``source_motion`` ``(1, Tb, 138)``,
            ``length_source``, ``motion`` ``(1, num_frames, 138)`` zeros, ``length``,
            ``verb`` and ``key``.
    """
    # tail_features: (boundary_frames, 138) cpu
    source_len = int(tail_features.shape[0])
    return {
        "text": [text],
        "source_motion": tail_features.unsqueeze(0).to(device=device, dtype=torch.float32),
        "length_source": [source_len],
        "motion": torch.zeros(1, num_frames, _FEAT_DIM, dtype=torch.float32, device=device),
        "length": [num_frames],
        "verb": [verb],
        "key": ["freetext_event_n"],
    }


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    """Parse command-line options for the free-text chain pipeline.

    Exactly one of ``--text`` (plan on the fly) and ``--plan-json`` (reuse a stored
    plan) must be given; the check itself lives in :func:`main`.

    Returns:
        argparse.Namespace: Parsed options.
    """
    p = argparse.ArgumentParser(
        description="Free-text → event plan → custom138 chain generation."
    )
    # ── model ──
    p.add_argument("--experiment-dir", required=True,
                   help="Experiment directory with config snapshot and checkpoints.")
    p.add_argument("--checkpoint", default=None,
                   help="Checkpoint path. Defaults to highest epoch=*.ckpt found.")
    p.add_argument("--config", default=None)
    p.add_argument("--config-assets", default=str(MOTIONLAB_ROOT / "configs" / "assets.yaml"))

    # ── input ──
    p.add_argument("--text", default="",
                   help="Input text for motion generation. Mutually exclusive with --plan-json.")
    p.add_argument("--plan-json", default="",
                   help="Path to pre-computed event_sequence_plan JSON. Skips the planner.")

    # ── duration planner ──
    p.add_argument("--total-cfg", default=_DEFAULT_TOTAL_CFG)
    p.add_argument("--event-cfg", default=_DEFAULT_EVENT_CFG)
    p.add_argument("--total-ckpt", default=_DEFAULT_TOTAL_CKPT)
    p.add_argument("--event-ckpt", default=_DEFAULT_EVENT_CKPT)
    p.add_argument("--given-total-dura", type=int, default=-1,
                   help="Override total duration in 30fps frames (skips total-dura predictor).")
    p.add_argument("--min-gap-frames", type=int, default=0,
                   help="Minimum gap frames between chunks. Default 0 (no gap — all time "
                        "goes to events). The planner redistributes any remaining slack to "
                        "chunk durations instead of gaps.")

    # ── generation ──
    p.add_argument("--boundary-frames", type=int, default=8,
                   help="Number of tail frames used as inpainting prefix.")
    p.add_argument("--smooth-window", type=int, default=9)
    p.add_argument("--smooth-passes", type=int, default=1)
    p.add_argument("--boundary-smooth-window", type=int, default=12)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)

    # ── root predictor ──
    p.add_argument("--root-traj-source",
                   choices=["feature", "root_predictor_v3"], default="root_predictor_v3")
    p.add_argument("--root-predictor-checkpoint", default=str(ROOT_PREDICTOR_V3_CKPT))
    p.add_argument("--root-predictor-human3d-mean", default=str(ROOT_PREDICTOR_HUMAN3D_MEAN))
    p.add_argument("--root-predictor-human3d-std", default=str(ROOT_PREDICTOR_HUMAN3D_STD))
    p.add_argument("--root-predictor-init-mode",
                   choices=["source_first", "zero"], default="source_first")
    p.add_argument("--root-predictor-preserve-source-y",
                   action=argparse.BooleanOptionalAction, default=True)

    # ── output ──
    p.add_argument("--output-dir", default=None)
    p.add_argument("--render-fps", type=int, default=30)
    p.add_argument("--no-render", action="store_true")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> int:
    """Turn one free-text description into a single stitched motion sequence.

    Runs the full pipeline: plan the text into timed events (or load a stored plan),
    generate the chain head with pure text-to-motion, generate every later chunk by
    inpainting on the previous chunk's re-anchored tail, blend body parts within
    parallel chunks, and stitch everything into one global joint sequence plus one
    138D feature sequence.

    Chunks come from the plan's schedule. A ``parallel`` chunk generates each of its
    events independently from the same prefix and then merges them by body-part
    ownership; a ``serial`` chunk has a single event. With ``--min-gap-frames 0`` any
    residual planner gap is folded into the preceding chunk's duration, mutating the
    loaded plan dict before it is written out.

    Side effects: writes ``event_plan.json``, one directory per sub-event and per
    chunk (each with ``motions.npz``, ``prompt.txt`` and optional MP4s),
    ``chain_sequence.npz``, an optional ``chain_global.mp4`` and ``summary.json``
    under the output directory. Seeds the global ``random``/``numpy``/``torch`` RNGs
    and prints progress plus one JSON line per event to stdout.

    Returns:
        int: 0 on success (used as the process exit code).

    Raises:
        ValueError: If neither or both of ``--text`` and ``--plan-json`` were given.
        RuntimeError: If the resulting plan contains no events.
    """
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ── validate inputs ───────────────────────────────────────────────────────
    if not args.text and not args.plan_json:
        raise ValueError("Either --text or --plan-json is required.")
    if args.text and args.plan_json:
        raise ValueError("--text and --plan-json are mutually exclusive.")

    experiment_dir = Path(args.experiment_dir).resolve()
    config_path = Path(args.config).resolve() if args.config else resolve_latest_config(experiment_dir)
    config_assets_path = Path(args.config_assets).resolve()
    checkpoint_path = (
        Path(args.checkpoint).resolve() if args.checkpoint else resolve_best_checkpoint(experiment_dir)
    )
    device, accelerator, cfg_devices = resolve_runtime_device(args.device)

    # ── load & patch config ───────────────────────────────────────────────────
    cfg = load_runtime_config(config_path, config_assets_path)
    cfg.DEBUG = False
    cfg.DEVICE = cfg_devices
    cfg.ACCELERATOR = accelerator
    cfg.FOLDER_EXP = str(experiment_dir)
    cfg.TRAIN.RESUME = None
    cfg.TRAIN.PRETRAINED = str(checkpoint_path)
    cfg.TEST.CHECKPOINTS = str(checkpoint_path)
    cfg.DEMO.CHECKPOINTS = str(checkpoint_path)
    # Force inpainting boundary support; actual boundary frames come from args
    cfg.DATASET.CUSTOM138.USE_BOUNDARY_CONDITION = True
    cfg.DATASET.CUSTOM138.BOUNDARY_FRAMES = int(args.boundary_frames)

    # ── load model + SMPL ─────────────────────────────────────────────────────
    model, datamodule, _, checkpoint_meta = load_model_and_dataset(
        cfg, checkpoint_path, "val", device
    )
    smpl_model = SMPLJoint(str(resolve_smpl_model_path(cfg)), ext="npz")
    feature_mean = datamodule.mean.to(device=device, dtype=torch.float32)
    feature_std = datamodule.std.to(device=device, dtype=torch.float32)

    # ── root predictor v3 ─────────────────────────────────────────────────────
    root_predictor_runtime = None
    if args.root_traj_source == "root_predictor_v3":
        root_pred_ckpt = _resolve_root_predictor_checkpoint(
            args.root_traj_source, args.root_predictor_checkpoint
        )
        root_predictor_runtime = load_root_predictor_v3(
            cfg_path=Path(ROOT_PREDICTOR_V1_CFG).resolve(),
            checkpoint_path=root_pred_ckpt,
            human3d_mean_path=Path(args.root_predictor_human3d_mean).resolve(),
            human3d_std_path=Path(args.root_predictor_human3d_std).resolve(),
            device=device,
            init_mode=str(args.root_predictor_init_mode),
            preserve_source_y=bool(args.root_predictor_preserve_source_y),
        )

    # ── event plan ────────────────────────────────────────────────────────────
    if args.plan_json:
        plan = json.loads(Path(args.plan_json).read_text(encoding="utf-8"))
        print(f"[freetext_chain] loaded pre-computed plan from {args.plan_json}")
    else:
        from newproj.event_sequence_plan import build_event_sequence_plan  # noqa: E402
        given_total = None if int(args.given_total_dura) < 0 else int(args.given_total_dura)
        print(f"[freetext_chain] planning: {args.text!r}")
        # chdir to DATASETS_ROOT so that relative paths inside the config
        # (e.g. TRAIN_JSONL: "checkpoints/newproj/...") resolve correctly.
        with _chdir(DATASETS_ROOT):
            plan = build_event_sequence_plan(
                args.text,
                total_cfg_path=args.total_cfg,
                event_cfg_path=args.event_cfg,
                total_ckpt_path=args.total_ckpt,
                event_ckpt_path=args.event_ckpt,
                given_total_dura=given_total,
                min_gap_dura=int(args.min_gap_frames),
                seed=int(args.seed),
                device=str(device),
            )

    # When min_gap_frames==0 (default), absorb any residual gap frames into the
    # preceding chunk so that the full planned duration is filled by events.
    # The planner may still allocate small extras to gaps via slack redistribution
    # even with min_gap=0; merging them here ensures chunk sum == total_frames.
    if int(args.min_gap_frames) == 0:
        plan_chunks = plan.get("chunks", [])
        sorted_chunks = sorted(plan_chunks, key=lambda c: int(c.get("start_frame", 0)))
        for i, c in enumerate(sorted_chunks):
            gap_after = int(c.get("gap_after_frames", 0))
            if gap_after > 0:
                c["chunk_dura"] = int(c.get("chunk_dura", 0)) + gap_after
                c["gap_after_frames"] = 0
                if i + 1 < len(sorted_chunks):
                    sorted_chunks[i + 1]["start_frame"] = (
                        int(sorted_chunks[i]["start_frame"]) + int(sorted_chunks[i]["chunk_dura"])
                    )
        # update schedule total_frames to reflect merged durations
        plan["schedule"]["gap_frames"] = [0] * max(0, len(sorted_chunks) - 1)

    event_plan = plan["event_plan"]
    if not event_plan:
        raise RuntimeError("event_plan is empty — no events found in the plan.")

    print(f"[freetext_chain] {len(event_plan)} events planned, total {plan['schedule']['total_frames']} frames")
    for ep in event_plan:
        print(f"  event {ep['plan_index']:02d}: verb={ep['verb']!r:12s}  "
              f"frames={ep['num_frames']:4d}  text={ep['local_text']!r}")

    # ── output directory ──────────────────────────────────────────────────────
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else (experiment_dir / "freetext_chain" / f"{timestamp}_{checkpoint_path.stem}")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "event_plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ── chain state ───────────────────────────────────────────────────────────
    chain_prev_tail_source: torch.Tensor | None = None  # (boundary_frames, 138) cpu
    chain_prev_global_joints: torch.Tensor | None = None
    chain_prev_global_root_rot: torch.Tensor | None = None
    chain_combined_joints: torch.Tensor | None = None

    all_inpaint_features: list[torch.Tensor] = []
    all_source_lengths: list[int] = []
    per_event_summaries: list[dict] = []

    # Build event_id → event_plan lookup for chunk-based iteration
    event_by_id = {int(ep["event_id"]): ep for ep in event_plan}
    # Sort chunks by their start frame
    chunks = sorted(plan.get("chunks", []), key=lambda c: int(c.get("start_frame", c.get("start_frame_idx", 0))))
    chunk_rank = 0  # counts emitted chain segments

    # ── main generation loop (chunk-based) ────────────────────────────────────
    with torch.inference_mode():
        for chunk_idx, chunk in enumerate(chunks):
            chunk_mode = str(chunk.get("mode", "serial"))
            chunk_event_ids = [int(x) for x in chunk.get("events", [])]
            chunk_events = [event_by_id[eid] for eid in chunk_event_ids if eid in event_by_id]

            if not chunk_events:
                continue

            # All events in a parallel chunk share the same num_frames (chunk_dura)
            chunk_num_frames = int(chunk.get("chunk_dura", chunk_events[0]["num_frames"]))
            if chunk_num_frames <= 0:
                continue

            # ── per-event generation (same prefix for all events in chunk) ────
            per_event_chain_feats: list[tuple[dict, torch.Tensor]] = []

            for ep in chunk_events:
                text = str(ep["local_text"])
                verb = str(ep.get("verb", ""))
                num_frames = chunk_num_frames  # parallel events use chunk duration

                # ── construct batch ───────────────────────────────────────────
                if chain_prev_tail_source is None:
                    batch = _make_text_gen_batch(text, num_frames, verb, device)
                    batch_result = generate_text_features_batch(model, batch)
                    source_length = 0
                    target_length = num_frames
                else:
                    # All parallel events receive the SAME prefix
                    batch = _make_inpaint_batch(text, num_frames, verb, chain_prev_tail_source, device)
                    batch_result = generate_text_inpaint_features_batch(model, batch)
                    source_length = _normalize_lengths(batch["length_source"])[0]
                    target_length = num_frames

                full_length = source_length + target_length

                # ── unpack + smooth ───────────────────────────────────────────
                inpaint_features = (
                    batch_result["inpaint_features"][0, :full_length]
                    .to(device=device, dtype=torch.float32)
                )
                source_features = (
                    batch_result["source_features"][0, :source_length]
                    .to(device=device, dtype=torch.float32)
                ) if source_length > 0 else torch.zeros(0, _FEAT_DIM, device=device, dtype=torch.float32)

                inpaint_features = _smooth_inpaint_boundary(
                    inpaint_features,
                    boundary_frame=source_length,
                    window=args.boundary_smooth_window,
                    mean=feature_mean,
                    std=feature_std,
                )
                inpaint_features_smoothed, eff_win = smooth_temporal_features(
                    inpaint_features, args.smooth_window, args.smooth_passes
                )
                traj_features = inpaint_features_smoothed if eff_win > 1 else inpaint_features

                # ── root predictor ────────────────────────────────────────────
                chain_feat = traj_features.clone()
                if args.root_traj_source == "root_predictor_v3" and root_predictor_runtime is not None:
                    _, chain_root_traj, _ = reconstruct_selected_trajectory_joints(
                        chain_feat, feature_mean, feature_std, smpl_model,
                        root_traj_source=args.root_traj_source,
                        root_predictor_runtime=root_predictor_runtime,
                    )
                    chain_feat = _replace_custom138_feature_root_positions(
                        chain_feat, chain_root_traj, feature_mean, feature_std
                    )
                if source_length > 0:
                    chain_feat[:source_length] = source_features

                per_event_chain_feats.append((ep, chain_feat))

                # ── save per-sub-event artifacts ──────────────────────────────
                sub_label = f"chunk{chunk_rank:02d}_{chunk_mode}_{verb}"
                sample_dir = output_dir / sub_label
                sample_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    sample_dir / "motions.npz",
                    inpaint_features=inpaint_features.detach().cpu().numpy(),
                    chain_feat=chain_feat.detach().cpu().numpy(),
                    event_only_features=inpaint_features[source_length:].detach().cpu().numpy(),
                    source_length=np.array(source_length, dtype=np.int32),
                )
                (sample_dir / "prompt.txt").write_text(text + "\n", encoding="utf-8")

                if not args.no_render:
                    local_joints_vis, _, _ = reconstruct_selected_trajectory_joints(
                        traj_features, feature_mean, feature_std, smpl_model,
                        root_traj_source=args.root_traj_source,
                        root_predictor_runtime=root_predictor_runtime,
                    )
                    maybe_render(
                        local_joints_vis.detach().cpu().numpy(),
                        sample_dir / "local.mp4",
                        f"chunk {chunk_rank:02d} ({chunk_mode}) | {verb} | {text[:50]}",
                        args.render_fps,
                    )

                event_summary = {
                    "chunk_rank": chunk_rank,
                    "chunk_mode": chunk_mode,
                    "plan_index": int(ep["plan_index"]),
                    "verb": verb,
                    "text": text,
                    "active_parts": list(ep.get("active_parts", [])),
                    "num_frames_planned": num_frames,
                    "source_length": source_length,
                    "target_length": target_length,
                    "full_length": full_length,
                    "smoothing_window": eff_win,
                    "root_traj_source": args.root_traj_source,
                    "dir": str(sample_dir),
                }
                per_event_summaries.append(event_summary)
                print(json.dumps(event_summary, ensure_ascii=False))

            # ── blend parallel events by body part ────────────────────────────
            if chunk_mode == "parallel" and len(per_event_chain_feats) > 1:
                chain_feat = _blend_parallel_features(per_event_chain_feats)
                # source_length is already correct: all parallel events used the same prefix length
                chunk_label = f"chunk{chunk_rank:02d}_parallel_blended"
                print(f"[freetext_chain] blended parallel chunk {chunk_rank:02d}: "
                      f"parts={[ep.get('active_parts',[]) for ep,_ in per_event_chain_feats]}")
            else:
                # Serial: chain_feat is already the single event's result
                _, chain_feat = per_event_chain_feats[0]
                chunk_label = f"chunk{chunk_rank:02d}_serial"

            # ── global-coordinate joints for this chunk ───────────────────────
            chain_local_joints, _, _ = reconstruct_selected_trajectory_joints(
                chain_feat, feature_mean, feature_std, smpl_model,
                root_traj_source="feature", root_predictor_runtime=None,
            )
            chain_local_root_rot = decode_custom138_root_rotation_matrices(
                chain_feat, feature_mean, feature_std
            )

            if chain_prev_global_joints is None:
                attach_rot = torch.eye(3, dtype=chain_local_root_rot.dtype, device=chain_local_root_rot.device)
                attach_trans = torch.zeros(3, dtype=chain_local_joints.dtype, device=chain_local_joints.device)
            else:
                anchor_frame = max(int(chain_prev_global_joints.shape[0]) - source_length, 0)
                attach_trans = chain_prev_global_joints[anchor_frame, 0, :]
                anchor_rot = chain_prev_global_root_rot[anchor_frame]
                attach_rot = anchor_rot @ chain_local_root_rot[0].transpose(0, 1)

            chain_global_joints = _apply_rigid_transform_to_joints(
                chain_local_joints, attach_rot, attach_trans
            )
            chain_global_root_rot = torch.matmul(attach_rot.unsqueeze(0), chain_local_root_rot)

            if chain_combined_joints is None:
                chain_combined_joints = chain_global_joints.clone()
            else:
                chain_combined_joints = torch.cat(
                    [chain_combined_joints, chain_global_joints[source_length:]], dim=0
                )

            # ── save blended chunk artifacts ──────────────────────────────────
            chunk_dir = output_dir / chunk_label
            chunk_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                chunk_dir / "motions.npz",
                chain_feat=chain_feat.detach().cpu().numpy(),
                chain_global_joints=chain_global_joints.detach().cpu().numpy(),
                source_length=np.array(source_length, dtype=np.int32),
            )
            if not args.no_render:
                maybe_render(
                    chain_global_joints.detach().cpu().numpy(),
                    chunk_dir / "chain_global.mp4",
                    f"chunk {chunk_rank:02d} ({chunk_mode}) global",
                    args.render_fps,
                )

            # ── accumulate for final assembly ─────────────────────────────────
            all_inpaint_features.append(chain_feat.detach().cpu())
            all_source_lengths.append(source_length)

            # ── update chain state for next chunk ─────────────────────────────
            chain_prev_tail_source, _ = _extract_aligned_generated_tail_source(
                chain_feat,
                boundary_frames=args.boundary_frames,
                mean=feature_mean,
                std=feature_std,
            )
            chain_prev_global_joints = chain_global_joints.to(dtype=feature_mean.dtype, device=feature_mean.device)
            chain_prev_global_root_rot = chain_global_root_rot
            chunk_rank += 1

    # ── assemble 138D chain ───────────────────────────────────────────────────
    chain_features_138d = _assemble_chain_features_138d(
        all_inpaint_features, all_source_lengths, feature_mean, feature_std
    )

    chain_joints_np = (
        chain_combined_joints.detach().cpu().numpy()
        if chain_combined_joints is not None
        else np.zeros((0, 22, 3), dtype=np.float32)
    )

    chain_npz_path = output_dir / "chain_sequence.npz"
    np.savez_compressed(
        chain_npz_path,
        chain_features_138d=chain_features_138d.numpy(),
        chain_joints=chain_joints_np,
        event_source_lengths=np.asarray(all_source_lengths, dtype=np.int32),
    )

    if not args.no_render and chain_combined_joints is not None:
        maybe_render(
            chain_joints_np,
            output_dir / "chain_global.mp4",
            "full chain (global coordinates)",
            args.render_fps,
        )

    # ── summary JSON ─────────────────────────────────────────────────────────
    summary = {
        "text": args.text if args.text else plan.get("text", ""),
        "experiment_dir": str(experiment_dir),
        "checkpoint": str(checkpoint_path),
        "boundary_frames": args.boundary_frames,
        "root_traj_source": args.root_traj_source,
        "n_events": len(per_event_summaries),
        "total_frames_138d": int(chain_features_138d.shape[0]),
        "total_frames_joints": int(chain_joints_np.shape[0]),
        "chain_npz": str(chain_npz_path),
        "events": per_event_summaries,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[freetext_chain] saved chain → {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
