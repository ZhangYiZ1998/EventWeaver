#!/usr/bin/env python3
"""
infer_custom138_event_chain.py

Chain-sequence inference for custom138 pure-text inpainting models.

Given a sequence of dataset event indices, generates each event in order:
  - Event 0: uses the dataset-provided boundary prefix
  - Event N>0: uses the tail of event N-1's generated output as its inpainting prefix

Outputs:
  - Per-event directory: inpaint_features (full = prefix + generated), event_only_features
    (just the new generated frames), source/target features, optional MP4
  - Combined chain NPZ (chain_sequence.npz):
    - chain_features_138d: 138D features assembled with root-position continuity
    - chain_joints: global-coordinate joint sequence
  - summary.json

Example:
    python motionlab/infer_custom138_event_chain.py \
        --experiment-dir motionlab/experiments/rfmotion_seperate/custom138_text_baseline_2gpu \
        --checkpoint event_epoch=194.ckpt \
        --num-examples 8
"""
from __future__ import annotations

import argparse
import json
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

# ── imports from the main infer script (reuse everything) ────────────────────
from infer_custom138_examples import (  # noqa: E402
    _apply_rigid_transform_to_joints,
    _extract_aligned_generated_tail_source,
    _get_batch_verb_labels_for_inference,
    _normalize_lengths,
    _override_batch_source_with_generated_tail,
    _replace_custom138_feature_root_positions,
    _resolve_root_predictor_checkpoint,
    _set_active_verb_from_batch,
    choose_indices,
    decode_custom138_root_rotation_matrices,
    generate_text_inpaint_features_batch,
    load_model_and_dataset,
    load_root_predictor_v1,
    load_root_predictor_v3,
    load_runtime_config,
    maybe_render,
    move_batch_to_device,
    reconstruct_selected_trajectory_joints,
    resolve_best_checkpoint,
    resolve_inference_mode,
    resolve_latest_config,
    resolve_runtime_device,
    resolve_smpl_model_path,
    smooth_temporal_features,
    ROOT_PREDICTOR_V1_CFG,
    ROOT_PREDICTOR_V1_CKPT,
    ROOT_PREDICTOR_V3_CKPT,
    ROOT_PREDICTOR_HUMAN3D_MEAN,
    ROOT_PREDICTOR_HUMAN3D_STD,
    ROOT_PREDICTOR_GLOBAL_MEAN,
    ROOT_PREDICTOR_GLOBAL_STD,
)

from models.smpl_joint import SMPLJoint  # noqa: E402  (DATASETS_ROOT in path after above import)

# ── 138D feature layout ───────────────────────────────────────────────────────
_ROOT_POS_START = 22 * 6       # index 132
_ROOT_POS_END = _ROOT_POS_START + 3  # index 135  (root_vel is 135:138)


# ─────────────────────────────────────────────────────────────────────────────
# Chain assembly in 138D feature space
# ─────────────────────────────────────────────────────────────────────────────

def _assemble_chain_features_138d(
    event_inpaint_features: list[torch.Tensor],
    event_source_lengths: list[int],
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """
    Concatenate per-event 138D features into a continuous long sequence.

    De-duplication: the first source_length frames of every event beyond the
    first are skipped (they are a copy of the previous event's tail that was
    used as the inpainting prefix).

    Root-position continuity: the absolute root position (channels 132:135)
    of each new segment is offset so it starts exactly where the previous
    segment ended.  Root velocity (135:138) is left unchanged.

    Args:
        event_inpaint_features: per-event inpaint_features tensors, each of
            shape (source_len + target_len, 138), in normalised space.
        event_source_lengths: corresponding source_length values.
        mean / std: normalisation statistics, broadcastable to (T, 138).

    Returns:
        Tensor of shape (total_frames, 138) in normalised space.
    """
    mean_1d = mean.view(-1).cpu().float()   # (138,)
    std_1d = std.view(-1).cpu().float()     # (138,)

    chain_parts: list[torch.Tensor] = []
    prev_last_root: torch.Tensor | None = None  # (3,) in denorm space

    for event_idx, (features, source_len) in enumerate(
        zip(event_inpaint_features, event_source_lengths)
    ):
        features = features.cpu().float()

        # De-duplicate: drop the prefix frames for events beyond the first
        new_frames = features if event_idx == 0 else features[source_len:]
        if new_frames.shape[0] == 0:
            continue

        if prev_last_root is not None:
            # Shift root position so this event continues from the previous endpoint
            new_frames_denorm = new_frames * std_1d + mean_1d
            first_new_root = new_frames_denorm[0, _ROOT_POS_START:_ROOT_POS_END].clone()
            root_offset = prev_last_root - first_new_root          # (3,)
            new_frames_denorm[:, _ROOT_POS_START:_ROOT_POS_END] += root_offset.unsqueeze(0)
            new_frames = (new_frames_denorm - mean_1d) / std_1d

        chain_parts.append(new_frames)

        # Update endpoint for the next iteration
        last_denorm = new_frames[-1] * std_1d + mean_1d
        prev_last_root = last_denorm[_ROOT_POS_START:_ROOT_POS_END].clone()

    if not chain_parts:
        return torch.zeros(0, 138)
    return torch.cat(chain_parts, dim=0)


# ─────────────────────────────────────────────────────────────────────────────
# Inpainting boundary smoother
# ─────────────────────────────────────────────────────────────────────────────

def _smooth_inpaint_boundary(
    features: torch.Tensor,
    boundary_frame: int,
    window: int,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """
    Reduce the joint-angle discontinuity at the inpainting boundary.

    At `boundary_frame`, the source prefix (frames < boundary_frame) ends and
    the model-generated frames begin.  The last source frame and the first
    generated frame often have a step-change in rot6d values.

    This function computes the per-joint delta between the two sides and
    applies a linearly decaying correction to the generated frames so the
    transition is absorbed over `window` frames.  The correction is applied to
    the first `n = min(window, T - boundary_frame)` generated frames with
    weights decaying linearly from 1.0 down to 1/window across those n frames,
    so the full delta is added at the boundary and almost nothing at the end of
    the fade.

    Only rot6d channels (0:132) are modified; root position / velocity are left
    unchanged (the root predictor handles those separately).

    Args:
        features:       (T, 138) tensor in normalised feature space.
        boundary_frame: first frame of the generated segment (= source_length).
        window:         number of generated frames over which to fade the delta.
                        ≤ 1 disables the correction.
        mean / std:     normalisation statistics (same shape as features[-1]).

    Returns:
        (T, 138) tensor with corrected boundary region, same normalisation.
    """
    if window <= 1 or boundary_frame <= 0 or boundary_frame >= features.shape[0]:
        return features

    _ROT6D_END = 22 * 6  # 132

    mean_1d = mean.view(-1).to(features.device, dtype=torch.float32)
    std_1d = std.view(-1).to(features.device, dtype=torch.float32)

    feat_denorm = features.to(dtype=torch.float32) * std_1d + mean_1d
    result = feat_denorm.clone()

    # Jump delta: last source frame – first generated frame (rot6d only)
    delta = feat_denorm[boundary_frame - 1, :_ROT6D_END] - feat_denorm[boundary_frame, :_ROT6D_END]

    n_frames = min(window, features.shape[0] - boundary_frame)
    weights = torch.linspace(1.0, 1.0 / window, n_frames, device=features.device, dtype=torch.float32)
    result[boundary_frame: boundary_frame + n_frames, :_ROT6D_END] += (
        delta.unsqueeze(0) * weights.unsqueeze(1)
    )

    return (result - mean_1d) / std_1d


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    """Parse command-line options for chain inference.

    Note the root-trajectory defaults differ from the single-event entry point:
    the chain defaults to ``root_predictor_v3`` because per-event root replacement
    is what keeps a stitched long sequence from drifting.

    Returns:
        argparse.Namespace: Parsed options.
    """
    parser = argparse.ArgumentParser(
        description="Chain-sequence inference for custom138 text inpainting models."
    )
    # Experiment / model
    parser.add_argument("--experiment-dir", type=str, required=True,
                        help="Experiment directory with config snapshot and checkpoints.")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Checkpoint path. Defaults to the highest epoch=*.ckpt found.")
    parser.add_argument("--config", type=str, default=None,
                        help="Merged config yaml. Defaults to the latest config_*_train.yaml.")
    parser.add_argument("--config-assets", type=str,
                        default=str(MOTIONLAB_ROOT / "configs" / "assets.yaml"))
    parser.add_argument("--split", choices=["val", "test"], default="val")

    # Event selection
    parser.add_argument(
        "--indices", type=str, default="",
        help="Comma-separated dataset indices for the event chain, in order. "
             "When empty, --num-examples evenly-spaced indices are used.",
    )
    parser.add_argument("--num-examples", type=int, default=4,
                        help="Number of events when --indices is not given.")

    # Device / seed
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)

    # Output
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory. Defaults to <experiment>/event_chain/<timestamp>_<ckpt>.")
    parser.add_argument("--render-fps", type=int, default=30)
    parser.add_argument("--no-render", action="store_true",
                        help="Skip MP4 rendering (still saves NPZ/JSON).")
    parser.add_argument("--smooth-window", type=int, default=9,
                        help="Temporal smoothing window for 138D features. <=1 disables.")
    parser.add_argument("--smooth-passes", type=int, default=1)
    parser.add_argument("--boundary-smooth-window", type=int, default=12,
                        help="Frames over which to fade the rot6d jump at the inpainting "
                             "boundary (source prefix / generated segment). <=1 disables.")
    parser.add_argument("--boundary-frames", type=int, default=None,
                        help="Override BOUNDARY_FRAMES in the dataset config (default: use config value).")

    # Root trajectory — default to root_predictor_v3 (approach-1: per-event replacement)
    parser.add_argument("--root-traj-source",
                        choices=["feature", "root_predictor_v1", "root_predictor_v3"],
                        default="root_predictor_v3")
    parser.add_argument("--root-predictor-cfg", type=str, default=str(ROOT_PREDICTOR_V1_CFG))
    parser.add_argument("--root-predictor-checkpoint", type=str, default=str(ROOT_PREDICTOR_V3_CKPT))
    parser.add_argument("--root-predictor-human3d-mean", type=str,
                        default=str(ROOT_PREDICTOR_HUMAN3D_MEAN))
    parser.add_argument("--root-predictor-human3d-std", type=str,
                        default=str(ROOT_PREDICTOR_HUMAN3D_STD))
    parser.add_argument("--root-predictor-global-mean", type=str,
                        default=str(ROOT_PREDICTOR_GLOBAL_MEAN))
    parser.add_argument("--root-predictor-global-std", type=str,
                        default=str(ROOT_PREDICTOR_GLOBAL_STD))
    parser.add_argument("--root-predictor-init-mode",
                        choices=["source_first", "zero"], default="source_first")
    parser.add_argument("--root-predictor-preserve-source-y",
                        action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> int:
    """Generate an ordered chain of dataset events and stitch them into one sequence.

    Events are produced one at a time with the prefix-inpainting route: event 0 uses
    the dataset's own boundary prefix, and every later event is re-conditioned on the
    re-anchored tail of the previously generated event. Each event is boundary
    smoothed, temporally smoothed, optionally given a root-predictor trajectory, then
    rigidly attached to the previous event's boundary pose to build the global joint
    chain; a parallel 138D chain is assembled separately with root-position continuity.

    Only pure-text inpainting checkpoints are accepted, and boundary conditioning is
    force-enabled in the config regardless of what the snapshot said.

    Side effects: creates ``<output_dir>/event_<rank>_idx_<index>_<key>/`` per event
    with ``motions.npz``, ``prompt.txt`` and optional MP4s; writes
    ``chain_sequence.npz``, an optional ``chain_global.mp4`` and ``summary.json`` at
    the top level. Seeds the global ``random``/``numpy``/``torch`` RNGs and prints one
    JSON line per event to stdout.

    Returns:
        int: 0 on success (used as the process exit code).

    Raises:
        ValueError: If the checkpoint is not a pure-text inpainting model.
    """
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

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

    # Only pure-text inpainting models are supported for chain inference
    inference_mode = resolve_inference_mode("auto", OmegaConf.select(cfg, "model.condition_type"))
    if inference_mode != "text_inpaint":
        raise ValueError(
            f"Event chain requires a pure-text inpainting model (condition_type='text'), "
            f"got {OmegaConf.select(cfg, 'model.condition_type')!r}"
        )
    cfg.DATASET.CUSTOM138.USE_BOUNDARY_CONDITION = True
    if args.boundary_frames is not None:
        cfg.DATASET.CUSTOM138.BOUNDARY_FRAMES = int(args.boundary_frames)

    # ── model / dataset / SMPL ────────────────────────────────────────────────
    model, datamodule, dataset, checkpoint_meta = load_model_and_dataset(
        cfg, checkpoint_path, args.split, device
    )
    smpl_model_path = resolve_smpl_model_path(cfg)
    smpl_model = SMPLJoint(str(smpl_model_path), ext="npz")
    collate_fn = datamodule.test_dataloader_options["collate_fn"]
    feature_mean = datamodule.mean.to(device=device, dtype=torch.float32)
    feature_std = datamodule.std.to(device=device, dtype=torch.float32)

    # ── optional root predictor ───────────────────────────────────────────────
    root_predictor_runtime = None
    root_pred_ckpt = _resolve_root_predictor_checkpoint(
        args.root_traj_source, args.root_predictor_checkpoint
    )
    if args.root_traj_source == "root_predictor_v1":
        root_predictor_runtime = load_root_predictor_v1(
            cfg_path=Path(args.root_predictor_cfg).resolve(),
            checkpoint_path=root_pred_ckpt,
            human3d_mean_path=Path(args.root_predictor_human3d_mean).resolve(),
            human3d_std_path=Path(args.root_predictor_human3d_std).resolve(),
            global_mean_path=Path(args.root_predictor_global_mean).resolve(),
            global_std_path=Path(args.root_predictor_global_std).resolve(),
            device=device,
        )
    elif args.root_traj_source == "root_predictor_v3":
        root_predictor_runtime = load_root_predictor_v3(
            cfg_path=Path(args.root_predictor_cfg).resolve(),
            checkpoint_path=root_pred_ckpt,
            human3d_mean_path=Path(args.root_predictor_human3d_mean).resolve(),
            human3d_std_path=Path(args.root_predictor_human3d_std).resolve(),
            device=device,
            init_mode=str(args.root_predictor_init_mode),
            preserve_source_y=bool(args.root_predictor_preserve_source_y),
        )

    # ── event index list ──────────────────────────────────────────────────────
    indices = choose_indices(len(dataset), args.num_examples, args.indices)

    # ── output directory ──────────────────────────────────────────────────────
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else (experiment_dir / "event_chain" / f"{timestamp}_{checkpoint_path.stem}")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    boundary_frames = int(getattr(dataset, "boundary_frames", 8))

    # ── chain state ───────────────────────────────────────────────────────────
    # These mirror the generated_tail_chain variables in infer_custom138_examples.py
    chain_prev_tail_source: torch.Tensor | None = None   # aligned prefix for next event
    chain_prev_tail_length = 0
    chain_prev_global_joints: torch.Tensor | None = None
    chain_prev_global_root_rot: torch.Tensor | None = None
    chain_combined_joints: torch.Tensor | None = None    # assembled in global joint space

    # For 138D chain assembly (done after the loop)
    all_inpaint_features: list[torch.Tensor] = []
    all_source_lengths: list[int] = []

    per_event_summaries: list[dict] = []

    # ── main generation loop ──────────────────────────────────────────────────
    with torch.inference_mode():
        for rank, index in enumerate(indices):
            # Load event from dataset
            sample = dataset[index]
            cpu_batch = collate_fn([sample])

            # Override source prefix for events beyond the first
            if chain_prev_tail_source is not None:
                _override_batch_source_with_generated_tail(
                    cpu_batch,
                    source_features=chain_prev_tail_source,
                )

            batch = move_batch_to_device(cpu_batch, device)
            _set_active_verb_from_batch(model, batch, checkpoint_meta)

            # Generate this event via text inpainting
            batch_result = generate_text_inpaint_features_batch(model, batch)

            source_length = _normalize_lengths(batch["length_source"])[0]
            target_length = _normalize_lengths(batch["length_target"])[0]
            full_length = source_length + target_length
            key = str(batch["key"][0])
            verb = (_get_batch_verb_labels_for_inference(batch) or [""])[0]
            text = batch["text"]
            prompt = str(text[0] if isinstance(text, (list, tuple)) else text)

            # Unpack per-event tensors
            source_features = (
                batch_result["source_features"][0, :source_length]
                .to(device=device, dtype=torch.float32)
            )
            target_features = (
                batch_result["target_features"][0, :target_length]
                .to(device=device, dtype=torch.float32)
            )
            inpaint_features = (
                batch_result["inpaint_features"][0, :full_length]
                .to(device=device, dtype=torch.float32)
            )
            # ── boundary smoothing: fade rot6d jump at source/generated boundary ─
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

            # ── build chain features (for global-coordinate stitching) ────────
            # Follow the same pipeline as generated_tail_chain in infer_custom138_examples.py:
            #   1. Start from smoothed features
            #   2. Optionally replace root trajectory via root predictor
            #   3. Restore the prefix to the exact boundary condition
            chain_feat = traj_features.clone()
            if args.root_traj_source != "feature":
                _, chain_root_traj, _ = reconstruct_selected_trajectory_joints(
                    chain_feat, feature_mean, feature_std, smpl_model,
                    root_traj_source=args.root_traj_source,
                    root_predictor_runtime=root_predictor_runtime,
                )
                chain_feat = _replace_custom138_feature_root_positions(
                    chain_feat, chain_root_traj, feature_mean, feature_std
                )
            if source_length > 0:
                # Restore exact boundary frames so the chain anchor is exact
                chain_feat[:source_length] = source_features

            # ── compute global-coordinate joints for this event ───────────────
            chain_local_joints, _, _ = reconstruct_selected_trajectory_joints(
                chain_feat, feature_mean, feature_std, smpl_model,
                root_traj_source="feature", root_predictor_runtime=None,
            )
            chain_local_root_rot = decode_custom138_root_rotation_matrices(
                chain_feat, feature_mean, feature_std
            )

            # Rigid transform to align with end of previous event
            if chain_prev_global_joints is None:
                attach_rot = torch.eye(
                    3, dtype=chain_local_root_rot.dtype, device=chain_local_root_rot.device
                )
                attach_trans = torch.zeros(
                    3, dtype=chain_local_joints.dtype, device=chain_local_joints.device
                )
            else:
                anchor_frame = max(
                    int(chain_prev_global_joints.shape[0]) - chain_prev_tail_length, 0
                )
                attach_trans = chain_prev_global_joints[anchor_frame, 0, :]
                anchor_rot = chain_prev_global_root_rot[anchor_frame]
                attach_rot = anchor_rot @ chain_local_root_rot[0].transpose(0, 1)

            chain_global_joints = _apply_rigid_transform_to_joints(
                chain_local_joints, attach_rot, attach_trans
            )
            chain_global_root_rot = torch.matmul(
                attach_rot.unsqueeze(0), chain_local_root_rot
            )

            # Append to combined joint chain, skipping the prefix frames (de-dup)
            if chain_combined_joints is None:
                chain_combined_joints = chain_global_joints.clone()
            else:
                chain_combined_joints = torch.cat(
                    [chain_combined_joints, chain_global_joints[source_length:]], dim=0
                )

            # ── save per-event artifacts ──────────────────────────────────────
            sample_dir = output_dir / f"event_{rank:02d}_idx_{index:05d}_{key}"
            sample_dir.mkdir(parents=True, exist_ok=True)

            np.savez_compressed(
                sample_dir / "motions.npz",
                source_features=source_features.detach().cpu().numpy(),
                target_features=target_features.detach().cpu().numpy(),
                # Full generated segment (prefix + new frames)
                inpaint_features=inpaint_features.detach().cpu().numpy(),
                # New frames only (no de-dup prefix)
                event_only_features=inpaint_features[source_length:].detach().cpu().numpy(),
                # Global-coordinate joint positions for this event
                chain_global_joints=chain_global_joints.detach().cpu().numpy(),
            )
            (sample_dir / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")

            if not args.no_render:
                # Render in local (root-at-origin) coordinates for easy inspection
                local_joints_vis, _, _ = reconstruct_selected_trajectory_joints(
                    traj_features, feature_mean, feature_std, smpl_model,
                    root_traj_source=args.root_traj_source,
                    root_predictor_runtime=root_predictor_runtime,
                )
                maybe_render(
                    local_joints_vis.detach().cpu().numpy(),
                    sample_dir / "inpaint_local.mp4",
                    f"event {rank:02d} | {verb} | {prompt[:50]}",
                    args.render_fps,
                )
                maybe_render(
                    chain_global_joints.detach().cpu().numpy(),
                    sample_dir / "chain_global.mp4",
                    f"event {rank:02d} | {verb} (global)",
                    args.render_fps,
                )

            # ── accumulate for 138D chain assembly ────────────────────────────
            # chain_feat already has: temporal smooth + root predictor + source prefix restored
            all_inpaint_features.append(chain_feat.detach().cpu())
            all_source_lengths.append(source_length)

            # ── update chain state for next event ─────────────────────────────
            chain_prev_tail_source, chain_prev_tail_length = _extract_aligned_generated_tail_source(
                chain_feat,
                boundary_frames=boundary_frames,
                mean=feature_mean,
                std=feature_std,
            )
            chain_prev_global_joints = chain_global_joints.to(
                device=feature_mean.device, dtype=feature_mean.dtype
            )
            chain_prev_global_root_rot = chain_global_root_rot

            event_summary = {
                "rank": rank,
                "dataset_index": index,
                "key": key,
                "verb": verb,
                "prompt": prompt,
                "source_length": source_length,
                "target_length": target_length,
                "full_length": full_length,
                "smoothing_window": eff_win,
                "boundary_smooth_window": args.boundary_smooth_window,
                "root_traj_source": args.root_traj_source,
                "dir": str(sample_dir),
            }
            per_event_summaries.append(event_summary)
            print(json.dumps(event_summary, ensure_ascii=False))

    # ── assemble 138D chain ───────────────────────────────────────────────────
    # De-duplicate prefix frames and adjust root positions for continuity.
    chain_features_138d = _assemble_chain_features_138d(
        all_inpaint_features, all_source_lengths, feature_mean, feature_std
    )

    # ── save combined chain ───────────────────────────────────────────────────
    chain_npz_path = output_dir / "chain_sequence.npz"
    chain_joints_np = (
        chain_combined_joints.detach().cpu().numpy()
        if chain_combined_joints is not None
        else np.zeros((0, 22, 3), dtype=np.float32)
    )
    np.savez_compressed(
        chain_npz_path,
        chain_features_138d=chain_features_138d.numpy(),
        chain_joints=chain_joints_np,
        event_indices=np.asarray(indices, dtype=np.int32),
        event_source_lengths=np.asarray(all_source_lengths, dtype=np.int32),
    )

    if not args.no_render and chain_combined_joints is not None:
        maybe_render(
            chain_joints_np,
            output_dir / "chain_global.mp4",
            "full event chain (global coordinates)",
            args.render_fps,
        )

    # ── summary JSON ─────────────────────────────────────────────────────────
    summary = {
        "experiment_dir": str(experiment_dir),
        "checkpoint": str(checkpoint_path),
        "split": args.split,
        "inference_mode": inference_mode,
        "boundary_frames": boundary_frames,
        "root_traj_source": args.root_traj_source,
        "indices": indices,
        "events": per_event_summaries,
        "chain": {
            "n_events": len(per_event_summaries),
            "total_frames_138d": int(chain_features_138d.shape[0]),
            "total_frames_joints": int(chain_joints_np.shape[0]),
            "npz": str(chain_npz_path),
        },
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved event chain to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
