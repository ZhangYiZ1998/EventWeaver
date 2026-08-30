#!/usr/bin/env python3
"""
infer_custom138_freetext_chain_batch.py

Batched version of infer_custom138_freetext_chain.py.

Instead of running samples one by one, all samples proceed in lockstep by
chunk-round.  In each round the diffusion model is called once with a batch
containing one sub-event per sample (more for parallel chunks), dramatically
improving GPU utilisation for test-set evaluation.

Key design:
  - Round 0 of every sample: pure text-to-motion (no prefix) → one batched call
  - Round k>0: inpaint with boundary prefix → one batched call
  - Samples with fewer chunks than max_rounds get a dummy sub-event (empty
    text, arbitrary num_frames) so batch dimensions stay constant; their
    results are discarded during final assembly.
  - Parallel chunks (e.g. wave + walk) each contribute a separate row to the
    batch; blending happens after the diffusion call, per sample.
  - Large batches are split into sub-batches of --max-diffusion-batch rows to
    avoid OOM.

Usage:
  python infer_custom138_freetext_chain_batch.py \\
    --experiment-dir /path/to/custom138_text_baseline_2gpu \\
    --input-jsonl /path/to/test_texts.jsonl \\
    --output-dir /path/to/results \\
    [--max-diffusion-batch 32]

Input JSONL format (one JSON object per line):
  {"text": "A person walks forward then jumps."}
  or just a bare string per line:
  "A person walks forward then jumps."
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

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
    ROOT_PREDICTOR_V1_CFG,
    ROOT_PREDICTOR_V3_CKPT,
    ROOT_PREDICTOR_HUMAN3D_MEAN,
    ROOT_PREDICTOR_HUMAN3D_STD,
    _apply_rigid_transform_to_joints,
    _extract_aligned_generated_tail_source,
    _normalize_lengths,
    _replace_custom138_feature_root_positions,
    _resolve_root_predictor_checkpoint,
    decode_custom138_root_rotation_matrices,
    generate_source_text_features_batch,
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
from chain_stitch import stitch_events  # noqa: E402
from infer_custom138_event_chain import (  # noqa: E402
    _assemble_chain_features_138d,
    _smooth_inpaint_boundary,
)
from infer_custom138_freetext_chain import (  # noqa: E402
    _FEAT_DIM,
    _ROOT_POS_START,
    _PART4_JOINTS,
    _part4_channels,
    _blend_parallel_features,
    _chdir,
    _DEFAULT_TOTAL_CFG,
    _DEFAULT_EVENT_CFG,
    _DEFAULT_TOTAL_CKPT,
    _DEFAULT_EVENT_CKPT,
)
from models.smpl_joint import SMPLJoint  # noqa: E402

# ─────────────────────────────────────────────────────────────────────────────
# Per-sample state
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class _SampleState:
    """Mutable per-sample chain state carried across generation rounds.

    One instance tracks a single input text from planning through final assembly:
    its gap-merged plan, the prefix handed to the next round, the running global
    joint chain, and the per-round features kept for 138D assembly.

    Attributes:
        sample_idx (int): Index into the (post-planning) valid sample list.
        text (str): Original input text.
        plan (dict): Event sequence plan, gap-merged in place.
        event_by_id (dict): Maps ``event_id`` to its event plan entry.
        chunks (list): Plan chunks sorted by ``start_frame``.
        n_real_rounds (int): Number of chunks this sample actually generates; later
            rounds emit discarded dummy sub-events.
        chain_prev_tail (torch.Tensor, optional): Shape ``(boundary_frames, 138)`` CPU
            tensor, the re-anchored prefix for the next round. None before round 0.
        chain_prev_global_joints (torch.Tensor, optional): Shape ``(T, 22, 3)``, the
            previous round's globally placed joints, used as the attachment anchor.
        chain_prev_global_root_rot (torch.Tensor, optional): Shape ``(T, 3, 3)``, the
            matching global root rotations.
        chain_combined_joints (torch.Tensor, optional): Shape ``(T_total, 22, 3)``,
            the stitched global joint sequence so far.
        all_chain_feats (list): Per-round ``(T, 138)`` CPU feature tensors.
        all_source_lengths (list): Per-round prefix length, used to de-duplicate.
        per_event_summaries (list): One metadata dict per generated sub-event.
    """

    sample_idx: int
    text: str
    plan: dict
    event_by_id: dict
    chunks: list                        # sorted list of chunk dicts (gap-merged)
    n_real_rounds: int                  # number of real chunks to generate

    # chain state updated each round
    chain_prev_tail: Optional[torch.Tensor] = None   # (boundary_frames, 138) cpu
    chain_prev_global_joints: Optional[torch.Tensor] = None
    chain_prev_global_root_rot: Optional[torch.Tensor] = None
    chain_combined_joints: Optional[torch.Tensor] = None

    # accumulated results (only real rounds)
    all_chain_feats: list = field(default_factory=list)
    all_source_lengths: list = field(default_factory=list)
    per_event_summaries: list = field(default_factory=list)


# ─────────────────────────────────────────────────────────────────────────────
# Sub-event: one diffusion-call row
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class _SubEvent:
    """One row of a batched diffusion call.

    A serial chunk contributes one sub-event; a parallel chunk contributes one per
    concurrent event. Samples that have run out of chunks contribute a dummy
    sub-event so the batch keeps a constant shape across rounds.

    Attributes:
        sample_idx (int): Owning sample.
        round_idx (int): Generation round this row belongs to.
        ep (dict): Event plan entry, or a placeholder for dummy rows.
        chunk (dict, optional): Owning plan chunk; None for dummy rows.
        chunk_mode (str): ``"serial"`` or ``"parallel"``.
        num_frames (int): Frames to generate for this row, excluding any prefix.
        tail (torch.Tensor, optional): Shape ``(Tb, 138)`` inpainting prefix. None
            routes the row through pure text-to-motion generation instead.
        is_dummy (bool): True when the result is discarded after the diffusion call.
    """

    sample_idx: int
    round_idx: int
    ep: dict                            # event plan entry (or dummy placeholder)
    chunk: Optional[dict]
    chunk_mode: str
    num_frames: int
    tail: Optional[torch.Tensor]        # None → pure-gen; else inpaint prefix
    is_dummy: bool                      # result will be discarded


# ─────────────────────────────────────────────────────────────────────────────
# Gap merging (same logic as single-sample script)
# ─────────────────────────────────────────────────────────────────────────────

def _merge_gaps(plan: dict) -> None:
    """Absorb every chunk's trailing gap into its own duration, in place.

    Applied when no minimum inter-chunk gap is requested, so the planned total
    duration is entirely covered by events and consecutive chunks stay contiguous.
    Mutates the chunk dicts (``chunk_dura``, ``gap_after_frames``, ``start_frame``)
    and resets ``plan["schedule"]["gap_frames"]`` to all zeros.

    Args:
        plan (dict): Event sequence plan. Mutated in place.
    """
    plan_chunks = plan.get("chunks", [])
    sorted_c = sorted(plan_chunks, key=lambda c: int(c.get("start_frame", 0)))
    for i, c in enumerate(sorted_c):
        gap_after = int(c.get("gap_after_frames", 0))
        if gap_after > 0:
            c["chunk_dura"] = int(c.get("chunk_dura", 0)) + gap_after
            c["gap_after_frames"] = 0
            if i + 1 < len(sorted_c):
                sorted_c[i + 1]["start_frame"] = (
                    int(sorted_c[i]["start_frame"]) + int(sorted_c[i]["chunk_dura"])
                )
    plan["schedule"]["gap_frames"] = [0] * max(0, len(sorted_c) - 1)


# ─────────────────────────────────────────────────────────────────────────────
# Batched diffusion call helpers
# ─────────────────────────────────────────────────────────────────────────────

def _run_pure_gen_batch(
    sub_events: list[_SubEvent],
    model,
    device: torch.device,
) -> list[torch.Tensor]:
    """Generate a group of prefix-free sub-events in one pure text-to-motion call.

    Rows are zero-padded to the longest requested length and then trimmed back to
    each row's own ``num_frames``.

    Args:
        sub_events (list[_SubEvent]): Rows to generate; all must have ``tail=None``.
        model: rfmotion model with ``condition_type='text'``.
        device (torch.device): Device the placeholder motion tensor is built on.

    Returns:
        list[torch.Tensor]: One normalized ``(num_frames, 138)`` CPU tensor per row,
            in input order.
    """
    max_T = max(se.num_frames for se in sub_events)
    target_motion = torch.zeros(len(sub_events), max_T, _FEAT_DIM, device=device)
    batch = {
        "text": [se.ep.get("local_text", "") for se in sub_events],
        "motion": target_motion,
        "length": [se.num_frames for se in sub_events],
        "verb": [se.ep.get("verb", "") for se in sub_events],
        "key": ["batch_round0"] * len(sub_events),
    }
    result = generate_text_features_batch(model, batch)
    inpaint_feats = result["inpaint_features"]  # (B, max_T, 138) cpu
    return [inpaint_feats[i, :sub_events[i].num_frames] for i in range(len(sub_events))]


def _run_inpaint_batch(
    sub_events: list[_SubEvent],
    model,
    device: torch.device,
) -> list[torch.Tensor]:
    """Generate a group of sub-events in one prefix-inpainting call.

    All rows must carry a prefix of the same length, since the prefixes are stacked
    into a single tensor.

    Args:
        sub_events (list[_SubEvent]): Rows to generate; all must have a ``tail``.
        model: rfmotion model with ``condition_type='text'``.
        device (torch.device): Device the batch tensors are built on.

    Returns:
        list[torch.Tensor]: One normalized ``(source_len + num_frames, 138)`` CPU
            tensor per row, in input order, with the clamped prefix still attached.
    """
    src_len = int(sub_events[0].tail.shape[0])
    max_T = max(se.num_frames for se in sub_events)
    source_motion = torch.stack(
        [se.tail.to(dtype=torch.float32) for se in sub_events], dim=0
    ).to(device)
    target_motion = torch.zeros(len(sub_events), max_T, _FEAT_DIM, device=device)
    batch = {
        "text": [se.ep.get("local_text", "") for se in sub_events],
        "source_motion": source_motion,
        "length_source": [src_len] * len(sub_events),
        "motion": target_motion,
        "length": [se.num_frames for se in sub_events],
        "verb": [se.ep.get("verb", "") for se in sub_events],
        "key": ["batch_roundN"] * len(sub_events),
    }
    result = generate_text_inpaint_features_batch(model, batch)
    inpaint_feats = result["inpaint_features"]  # (B, src+max_T, 138) cpu
    full_lens = [src_len + se.num_frames for se in sub_events]
    return [inpaint_feats[i, :full_lens[i]] for i in range(len(sub_events))]


def _run_source_text_batch(
    sub_events: list[_SubEvent],
    model,
    device: torch.device,
) -> list[torch.Tensor]:
    """Generate a group of sub-events through the source_text editing route.

    Used when the checkpoint is a source_text model, which has no inpainting path:
    the previous round's tail is fed as source conditioning instead of being clamped
    into the output. Rows without a tail (round 0) get an all-zero dummy source, and
    the source length for the whole call is the largest tail present.

    Args:
        sub_events (list[_SubEvent]): Rows to generate; tails may be None.
        model: rfmotion model with ``condition_type='source_text'``.
        device (torch.device): Device the batch tensors are built on.

    Returns:
        list[torch.Tensor]: One normalized ``(num_frames, 138)`` CPU tensor per row.
            Unlike the inpainting route, the source is not prepended to the output.
    """
    # Source length = tail size; use 1 for round-0 dummy
    src_len = max(
        (int(se.tail.shape[0]) for se in sub_events if se.tail is not None),
        default=1,
    )
    max_T = max(se.num_frames for se in sub_events)

    source_motion = torch.zeros(len(sub_events), src_len, _FEAT_DIM, device=device)
    for i, se in enumerate(sub_events):
        if se.tail is not None:
            t = se.tail.to(dtype=torch.float32)
            actual = min(t.shape[0], src_len)
            source_motion[i, :actual] = t[:actual]
    # else: zeros remain as dummy source for round-0 events

    target_motion = torch.zeros(len(sub_events), max_T, _FEAT_DIM, device=device)
    batch = {
        "text":          [se.ep.get("local_text", "") for se in sub_events],
        "source_motion": source_motion,
        "length_source": [src_len] * len(sub_events),
        "motion":        target_motion,
        "length":        [se.num_frames for se in sub_events],
        "verb":          [se.ep.get("verb", "") for se in sub_events],
        "key":           ["chain_ar_source_text"] * len(sub_events),
    }
    result = generate_source_text_features_batch(model, batch, stage="demo")
    edited = result["edited_features"]  # (B, max_T, 138) cpu
    return [edited[i, :sub_events[i].num_frames] for i in range(len(sub_events))]


def _run_diffusion_round(
    sub_events: list[_SubEvent],
    model,
    device: torch.device,
    max_diffusion_batch: int,
) -> list[torch.Tensor]:
    """Generate every sub-event of one round, routed by model type and prefix presence.

    A source_text model sends all rows through the editing route. A pure-text model
    splits rows into a prefix-free group and an inpainting group, since the two need
    different batch layouts. Each group is further split into sub-batches so a wide
    round cannot exhaust GPU memory. Results are written back in the original order.

    Args:
        sub_events (list[_SubEvent]): All rows for this round, dummies included.
        model: rfmotion model.
        device (torch.device): Device the batch tensors are built on.
        max_diffusion_batch (int): Maximum rows per forward pass.

    Returns:
        list[torch.Tensor]: One raw normalized CPU feature tensor per input row.
            Rows produced by the inpainting route still carry their prefix.
    """
    results: list[Optional[torch.Tensor]] = [None] * len(sub_events)

    def _process_group(indices, runner):
        group = [sub_events[i] for i in indices]
        for start in range(0, len(group), max_diffusion_batch):
            chunk = group[start:start + max_diffusion_batch]
            chunk_results = runner(chunk, model, device)
            for j, feat in enumerate(chunk_results):
                results[indices[start + j]] = feat

    condition_type = getattr(model, "condition_type", "text")
    if condition_type == "source_text":
        # AR chain: every round uses source_text inference.
        # tail=None → dummy 1-frame zero source (round 0).
        # tail≠None → last boundary_frames of accumulated generation.
        _process_group(list(range(len(sub_events))), _run_source_text_batch)
    else:
        pg_indices = [i for i, se in enumerate(sub_events) if se.tail is None]
        ip_indices = [i for i, se in enumerate(sub_events) if se.tail is not None]
        if pg_indices:
            _process_group(pg_indices, _run_pure_gen_batch)
        if ip_indices:
            _process_group(ip_indices, _run_inpaint_batch)

    return results  # type: ignore[return-value]


# ─────────────────────────────────────────────────────────────────────────────
# Per-sample post-processing after diffusion
# ─────────────────────────────────────────────────────────────────────────────

def _post_process_round(
    state: _SampleState,
    round_idx: int,
    # sub-events for this sample this round (usually 1, may be 2+ for parallel)
    ep_raw_feats: list[tuple[dict, torch.Tensor]],  # (ep, raw inpaint_features cpu)
    source_length: int,
    feature_mean: torch.Tensor,
    feature_std: torch.Tensor,
    smpl_model,
    root_predictor_runtime,
    device: torch.device,
    boundary_smooth_window: int,
    smooth_window: int,
    smooth_passes: int,
    root_traj_source: str,
) -> tuple[torch.Tensor, int]:   # (chain_feat, source_length)
    """Post-process one sample's sub-events for a round and merge them into one clip.

    Each sub-event is trimmed to its valid length, boundary smoothed across the
    prefix/generated seam, temporally smoothed, optionally given a root-predictor
    trajectory, and has its prefix frames restored exactly. A parallel chunk's
    sub-events are then blended by body-part ownership; a serial chunk passes through.

    Args:
        state (_SampleState): Owning sample state; read for its chunk list.
        round_idx (int): Round being processed, indexing into ``state.chunks``.
        ep_raw_feats (list): ``(event_plan_entry, raw_feature)`` pairs for this
            sample's sub-events this round.
        source_length (int): Prefix length shared by this round's sub-events; 0 for
            the chain head and for source_text models.
        feature_mean (torch.Tensor): Dataset mean.
        feature_std (torch.Tensor): Dataset std.
        smpl_model: Body model used for forward kinematics.
        root_predictor_runtime: Loaded root predictor bundle, or None.
        device (torch.device): Device the work is done on.
        boundary_smooth_window (int): Frames over which the seam jump is faded.
        smooth_window (int): Temporal smoothing window.
        smooth_passes (int): Temporal smoothing passes.
        root_traj_source (str): ``"feature"`` or ``"root_predictor_v3"``.

    Returns:
        tuple: ``(chain_feat, source_length)`` where ``chain_feat`` is the merged
            normalized ``(source_length + chunk_frames, 138)`` clip. ``source_length``
            is returned unchanged, for call-site symmetry.
    """
    chunk = state.chunks[round_idx]
    chunk_mode = str(chunk.get("mode", "serial"))
    chunk_num_frames = int(chunk.get("chunk_dura", 0))
    full_length = source_length + chunk_num_frames

    per_event_chain_feats: list[tuple[dict, torch.Tensor]] = []

    for ep, raw_feat in ep_raw_feats:
        inpaint_features = raw_feat[:full_length].to(device=device, dtype=torch.float32)
        source_features = (
            inpaint_features[:source_length]
            if source_length > 0
            else torch.zeros(0, _FEAT_DIM, device=device, dtype=torch.float32)
        )

        inpaint_features = _smooth_inpaint_boundary(
            inpaint_features,
            boundary_frame=source_length,
            window=boundary_smooth_window,
            mean=feature_mean,
            std=feature_std,
        )
        inpaint_features_smoothed, eff_win = smooth_temporal_features(
            inpaint_features, smooth_window, smooth_passes
        )
        traj_features = inpaint_features_smoothed if eff_win > 1 else inpaint_features

        chain_feat = traj_features.clone()
        if root_traj_source == "root_predictor_v3" and root_predictor_runtime is not None:
            _, chain_root_traj, _ = reconstruct_selected_trajectory_joints(
                chain_feat, feature_mean, feature_std, smpl_model,
                root_traj_source=root_traj_source,
                root_predictor_runtime=root_predictor_runtime,
            )
            chain_feat = _replace_custom138_feature_root_positions(
                chain_feat, chain_root_traj, feature_mean, feature_std
            )
        if source_length > 0:
            chain_feat[:source_length] = source_features

        per_event_chain_feats.append((ep, chain_feat))

    if chunk_mode == "parallel" and len(per_event_chain_feats) > 1:
        blended = _blend_parallel_features(per_event_chain_feats)
    else:
        _, blended = per_event_chain_feats[0]

    return blended, source_length


# ─────────────────────────────────────────────────────────────────────────────
# Chain state update (global joints, tail extraction)
# ─────────────────────────────────────────────────────────────────────────────

def _update_chain_state(
    state: _SampleState,
    chain_feat: torch.Tensor,
    source_length: int,
    feature_mean: torch.Tensor,
    feature_std: torch.Tensor,
    smpl_model,
    root_predictor_runtime,
    root_traj_source: str,
    boundary_frames: int,
    device: torch.device,
) -> None:
    """Attach one round's clip to the running chain and prepare the next prefix.

    Reconstructs the clip's joints in its own local frame, rigidly transforms them so
    the clip's first frame matches the previous round's anchor pose, appends the
    non-overlapping part to the sample's combined joint sequence, and extracts a
    re-anchored tail to use as the next round's prefix.

    All updates are written into ``state``: ``chain_combined_joints``,
    ``chain_prev_global_joints``, ``chain_prev_global_root_rot``,
    ``chain_prev_tail``, ``all_chain_feats`` and ``all_source_lengths``.

    Args:
        state (_SampleState): Sample state, mutated in place.
        chain_feat (torch.Tensor): Shape ``(T, 138)``. This round's merged clip.
        source_length (int): Prefix frames at the head of ``chain_feat``; these are
            dropped when appending to avoid duplicating the overlap.
        feature_mean (torch.Tensor): Dataset mean.
        feature_std (torch.Tensor): Dataset std.
        smpl_model: Body model used for forward kinematics.
        root_predictor_runtime: Loaded root predictor bundle, or None.
        root_traj_source (str): Root trajectory source label.
        boundary_frames (int): Tail length extracted for the next round.
        device (torch.device): Device the work is done on.
    """
    chain_local_joints, _, _ = reconstruct_selected_trajectory_joints(
        chain_feat, feature_mean, feature_std, smpl_model,
        root_traj_source="feature", root_predictor_runtime=None,
    )
    chain_local_root_rot = decode_custom138_root_rotation_matrices(
        chain_feat, feature_mean, feature_std
    )

    if state.chain_prev_global_joints is None:
        attach_rot = torch.eye(3, dtype=chain_local_root_rot.dtype,
                               device=chain_local_root_rot.device)
        attach_trans = torch.zeros(3, dtype=chain_local_joints.dtype,
                                   device=chain_local_joints.device)
    else:
        # source_length=0 (source_text models) → anchor at last frame (no overlap);
        # source_length>0 (inpaint models) → anchor at first frame of the shared prefix.
        anchor_frame = max(int(state.chain_prev_global_joints.shape[0]) - max(source_length, 1), 0)
        attach_trans = state.chain_prev_global_joints[anchor_frame, 0, :]
        anchor_rot = state.chain_prev_global_root_rot[anchor_frame]
        attach_rot = anchor_rot @ chain_local_root_rot[0].transpose(0, 1)

    chain_global_joints = _apply_rigid_transform_to_joints(
        chain_local_joints, attach_rot, attach_trans
    )
    chain_global_root_rot = torch.matmul(attach_rot.unsqueeze(0), chain_local_root_rot)

    if state.chain_combined_joints is None:
        state.chain_combined_joints = chain_global_joints.clone()
    else:
        state.chain_combined_joints = torch.cat(
            [state.chain_combined_joints, chain_global_joints[source_length:]], dim=0
        )

    state.chain_prev_global_joints = chain_global_joints.to(
        dtype=feature_mean.dtype, device=feature_mean.device
    )
    state.chain_prev_global_root_rot = chain_global_root_rot

    state.chain_prev_tail, _ = _extract_aligned_generated_tail_source(
        chain_feat,
        boundary_frames=boundary_frames,
        mean=feature_mean,
        std=feature_std,
    )

    state.all_chain_feats.append(chain_feat.detach().cpu())
    state.all_source_lengths.append(source_length)


# ─────────────────────────────────────────────────────────────────────────────
# Final assembly & save for one sample
# ─────────────────────────────────────────────────────────────────────────────

def _save_sample(
    state: _SampleState,
    sample_out_dir: Path,
    feature_mean: torch.Tensor,
    feature_std: torch.Tensor,
    experiment_dir: Path,
    checkpoint_path: Path,
    boundary_frames: int,
    root_traj_source: str,
    render_fps: int,
    no_render: bool,
) -> None:
    """Assemble and write one sample's chain outputs to its own directory.

    Side effects: creates ``sample_out_dir`` and writes ``chain_sequence.npz``
    (assembled 138D features, global joints, per-round prefix lengths),
    ``event_plan.json``, ``summary.json`` and an optional ``chain_global.mp4``.

    Args:
        state (_SampleState): Completed sample state.
        sample_out_dir (Path): Directory to create and write into.
        feature_mean (torch.Tensor): Dataset mean, used for chain assembly.
        feature_std (torch.Tensor): Dataset std.
        experiment_dir (Path): Recorded in the summary for provenance.
        checkpoint_path (Path): Recorded in the summary for provenance.
        boundary_frames (int): Recorded in the summary.
        root_traj_source (str): Recorded in the summary.
        render_fps (int): Playback frame rate for the optional MP4.
        no_render (bool): Skip MP4 rendering when True.
    """
    sample_out_dir.mkdir(parents=True, exist_ok=True)

    chain_features_138d = _assemble_chain_features_138d(
        state.all_chain_feats, state.all_source_lengths, feature_mean, feature_std
    )

    chain_joints_np = (
        state.chain_combined_joints.detach().cpu().numpy()
        if state.chain_combined_joints is not None
        else np.zeros((0, 22, 3), dtype=np.float32)
    )

    chain_npz_path = sample_out_dir / "chain_sequence.npz"
    np.savez_compressed(
        chain_npz_path,
        chain_features_138d=chain_features_138d.numpy(),
        chain_joints=chain_joints_np,
        event_source_lengths=np.asarray(state.all_source_lengths, dtype=np.int32),
    )
    (sample_out_dir / "event_plan.json").write_text(
        json.dumps(state.plan, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if not no_render and chain_joints_np.shape[0] > 0:
        maybe_render(
            chain_joints_np,
            sample_out_dir / "chain_global.mp4",
            f"sample {state.sample_idx} | {state.text[:60]}",
            render_fps,
        )

    summary = {
        "sample_idx": state.sample_idx,
        "text": state.text,
        "experiment_dir": str(experiment_dir),
        "checkpoint": str(checkpoint_path),
        "boundary_frames": boundary_frames,
        "root_traj_source": root_traj_source,
        "n_real_rounds": state.n_real_rounds,
        "total_frames_138d": int(chain_features_138d.shape[0]),
        "total_frames_joints": int(chain_joints_np.shape[0]),
        "chain_npz": str(chain_npz_path),
        "events": state.per_event_summaries,
    }
    (sample_out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    """Parse command-line options for the batched free-text chain pipeline.

    Exactly one input source (``--input-jsonl`` or repeated ``--text``) is required,
    and at least one output destination (``--output-dir`` or ``--output-npz``) must be
    given; the output check itself lives in :func:`main`.

    Returns:
        argparse.Namespace: Parsed options, with repeated ``--text`` collected into
            ``texts``.
    """
    p = argparse.ArgumentParser(
        description="Batched free-text → event plan → custom138 chain generation."
    )
    p.add_argument("--experiment-dir", required=True)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--config", default=None)
    p.add_argument("--config-assets",
                   default=str(MOTIONLAB_ROOT / "configs" / "assets.yaml"))

    # input: jsonl or repeated --text
    input_grp = p.add_mutually_exclusive_group(required=True)
    input_grp.add_argument("--input-jsonl", default=None,
                           help="JSONL file: one {\"text\":...} object or bare string per line.")
    input_grp.add_argument("--text", action="append", dest="texts",
                           help="Repeat for multiple texts.")

    # duration planner
    p.add_argument("--total-cfg", default=_DEFAULT_TOTAL_CFG)
    p.add_argument("--event-cfg", default=_DEFAULT_EVENT_CFG)
    p.add_argument("--total-ckpt", default=_DEFAULT_TOTAL_CKPT)
    p.add_argument("--event-ckpt", default=_DEFAULT_EVENT_CKPT)
    p.add_argument("--given-total-dura", type=int, default=-1,
                   help="Override total duration (frames @30fps). Applied to all samples.")
    p.add_argument("--min-gap-frames", type=int, default=0,
                   help="Min gap between chunks (default 0 = no gap).")

    # generation
    p.add_argument("--boundary-frames", type=int, default=8)
    p.add_argument("--smooth-window", type=int, default=9)
    p.add_argument("--smooth-passes", type=int, default=1)
    p.add_argument("--boundary-smooth-window", type=int, default=12)
    # Final assembly mode. 'legacy' reproduces the published artifacts; 'aligned'
    # corrects the seams (see chain_stitch.py).
    p.add_argument("--stitch", choices=["legacy", "aligned", "both"], default="legacy",
                   help="How per-event clips are glued into the saved sequence. "
                        "'legacy' reproduces the published artifacts: root positions are "
                        "offset but headings are never aligned and seams are never blended. "
                        "'aligned' aligns heading and ground-plane position at every seam "
                        "and blends both sides of it. 'both' writes one file per method from "
                        "a single generation pass, so the two differ only in the assembly "
                        "(the aligned file gets a '.aligned' suffix).")
    p.add_argument("--seam-smooth", type=int, default=6,
                   help="--stitch aligned: half-width in frames of the pose blend at a seam.")
    p.add_argument("--height-smooth", type=int, default=14,
                   help="--stitch aligned: half-width in frames of the root-height blend.")
    p.add_argument("--root-traj-source",
                   choices=["feature", "root_predictor_v3"],
                   default="root_predictor_v3")
    p.add_argument("--root-predictor-checkpoint",
                   default=str(ROOT_PREDICTOR_V3_CKPT))
    p.add_argument("--root-predictor-human3d-mean",
                   default=str(ROOT_PREDICTOR_HUMAN3D_MEAN))
    p.add_argument("--root-predictor-human3d-std",
                   default=str(ROOT_PREDICTOR_HUMAN3D_STD))
    p.add_argument("--root-predictor-init-mode", default="source_first")
    p.add_argument("--root-predictor-preserve-source-y",
                   action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)

    # batch
    p.add_argument("--max-diffusion-batch", type=int, default=32,
                   help="Max rows per diffusion forward pass.")
    p.add_argument("--plan-batch-size", type=int, default=64,
                   help="Batch size for build_event_sequence_plans_batched.")

    # output
    p.add_argument("--output-dir", default=None,
                   help="Directory for per-sample outputs. Required unless --output-npz is set.")
    p.add_argument("--output-npz", default=None,
                   help="If set, save all results to a single .npz (no per-sample dirs).")
    p.add_argument("--render-fps", type=int, default=30)
    p.add_argument("--no-render", action="store_true")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> int:
    """Generate chained motions for a whole set of free-text inputs in lockstep.

    All inputs are planned first (batched, with a per-sample retry and a skip on
    repeated failure), then generation proceeds round by round: every sample
    contributes its round-``k`` chunk to one shared diffusion call, samples that have
    already finished contribute a discarded dummy row to keep the batch shape fixed.
    After each round every sample is post-processed and stitched independently.

    Two output modes: a directory of per-sample subdirectories, or a single NPZ keyed
    by ``"<name>::txt00"`` holding ``(T, 135)`` rotroot135 arrays (132 rot6d plus a
    root position relative to the first frame) alongside ``"<name>::text"`` holding
    the UTF-8 prompt bytes.

    Side effects: writes the chosen outputs to disk, seeds the global torch RNG, and
    prints planning and per-round progress to stdout.

    Returns:
        int: 0 on success (used as the process exit code).

    Raises:
        ValueError: If no input texts were supplied, or neither output option was set.
    """
    args = parse_args()
    torch.manual_seed(args.seed)

    # ── load texts ────────────────────────────────────────────────────────────
    texts: list[str] = []
    names: list[str] = []          # sample name/id for npz keys
    per_sample_total_frames: list[int | None] = []   # per-sample GT total duration if provided in JSONL
    if args.input_jsonl:
        for line in Path(args.input_jsonl).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    texts.append(str(obj["text"]))
                    names.append(str(obj.get("name", str(len(texts) - 1))))
                    tf = obj.get("total_frames", None)
                    per_sample_total_frames.append(int(tf) if tf is not None else None)
                else:
                    texts.append(str(obj))
                    names.append(str(len(texts) - 1))
                    per_sample_total_frames.append(None)
            except json.JSONDecodeError:
                texts.append(line)
                names.append(str(len(texts) - 1))
                per_sample_total_frames.append(None)
    else:
        texts = list(args.texts or [])
        names = [str(i) for i in range(len(texts))]

    if not texts:
        raise ValueError("No input texts provided.")

    N = len(texts)
    print(f"[batch_chain] {N} samples to process")

    # ── model & runtime setup ─────────────────────────────────────────────────
    device, accelerator, cfg_devices = resolve_runtime_device(args.device)
    experiment_dir = Path(args.experiment_dir).resolve()
    config_path = (Path(args.config).resolve() if args.config
                   else resolve_latest_config(experiment_dir))
    config_assets_path = Path(args.config_assets).resolve()
    checkpoint_path = (Path(args.checkpoint).resolve() if args.checkpoint
                       else resolve_best_checkpoint(experiment_dir))

    cfg = load_runtime_config(config_path, config_assets_path)
    cfg.DEBUG = False
    cfg.DEVICE = cfg_devices
    cfg.ACCELERATOR = accelerator
    cfg.FOLDER_EXP = str(experiment_dir)
    cfg.TRAIN.RESUME = None
    cfg.TRAIN.PRETRAINED = str(checkpoint_path)
    cfg.TEST.CHECKPOINTS = str(checkpoint_path)
    cfg.DEMO.CHECKPOINTS = str(checkpoint_path)
    cfg.DATASET.CUSTOM138.USE_BOUNDARY_CONDITION = True
    cfg.DATASET.CUSTOM138.BOUNDARY_FRAMES = int(args.boundary_frames)

    model, datamodule, _, _ckpt_meta = load_model_and_dataset(
        cfg, checkpoint_path, "val", device
    )
    smpl_model = SMPLJoint(str(resolve_smpl_model_path(cfg)), ext="npz")
    feature_mean = datamodule.mean.to(device=device, dtype=torch.float32)
    feature_std = datamodule.std.to(device=device, dtype=torch.float32)

    root_predictor_runtime = None
    if args.root_traj_source == "root_predictor_v3":
        rp_ckpt = _resolve_root_predictor_checkpoint(
            args.root_traj_source, args.root_predictor_checkpoint
        )
        root_predictor_runtime = load_root_predictor_v3(
            cfg_path=Path(ROOT_PREDICTOR_V1_CFG).resolve(),
            checkpoint_path=rp_ckpt,
            human3d_mean_path=Path(args.root_predictor_human3d_mean).resolve(),
            human3d_std_path=Path(args.root_predictor_human3d_std).resolve(),
            device=device,
            init_mode=str(args.root_predictor_init_mode),
            preserve_source_y=bool(args.root_predictor_preserve_source_y),
        )

    if args.output_npz is None and args.output_dir is None:
        raise ValueError("Either --output-dir or --output-npz must be specified.")
    output_npz_path = Path(args.output_npz).resolve() if args.output_npz else None
    output_dir = Path(args.output_dir).resolve() if args.output_dir else None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    # ── batch planning ────────────────────────────────────────────────────────
    from newproj.event_sequence_plan import (  # noqa: E402
        build_event_sequence_plans_batched,
        load_planning_models,
    )

    given_total = None if args.given_total_dura < 0 else int(args.given_total_dura)
    plan_batch_size = int(args.plan_batch_size)
    print(f"[batch_chain] planning {N} samples (batch_size={plan_batch_size}) ...")

    # Load planning models once — avoids repeated disk I/O inside the loop.
    with _chdir(DATASETS_ROOT):
        planning_models = load_planning_models(
            total_cfg_path=args.total_cfg,
            event_cfg_path=args.event_cfg,
            total_ckpt_path=args.total_ckpt,
            event_ckpt_path=args.event_ckpt,
            device=str(device),
        )
    print(f"[batch_chain] planning models loaded on {planning_models.dev}", flush=True)

    all_recs = [
        {"text": texts[i], "name": names[i],
         **({"given_total_dura": per_sample_total_frames[i]}
            if per_sample_total_frames and per_sample_total_frames[i] is not None
            else ({"given_total_dura": given_total} if given_total is not None else {}))}
        for i in range(N)
    ]

    # Map from original index → plan (None = failed/skipped)
    plan_map: dict[int, dict] = {}
    with _chdir(DATASETS_ROOT):
        for batch_start in range(0, N, plan_batch_size):
            batch_end = min(batch_start + plan_batch_size, N)
            batch_recs = all_recs[batch_start:batch_end]
            batch_indices = list(range(batch_start, batch_end))
            try:
                batch_plans = build_event_sequence_plans_batched(
                    batch_recs,
                    total_cfg_path=args.total_cfg,
                    event_cfg_path=args.event_cfg,
                    total_ckpt_path=args.total_ckpt,
                    event_ckpt_path=args.event_ckpt,
                    _preloaded_models=planning_models,
                    min_gap_dura=int(args.min_gap_frames),
                    seed=int(args.seed),
                    device=str(device),
                )
                for local_i, plan in enumerate(batch_plans):
                    plan_map[batch_indices[local_i]] = plan
            except Exception as e:
                print(f"[batch_chain] batch {batch_start}-{batch_end-1} failed ({e}); "
                      f"falling back to per-sample", flush=True)
                for local_i, rec in enumerate(batch_recs):
                    orig_i = batch_indices[local_i]
                    try:
                        plans = build_event_sequence_plans_batched(
                            [rec],
                            total_cfg_path=args.total_cfg,
                            event_cfg_path=args.event_cfg,
                            total_ckpt_path=args.total_ckpt,
                            event_ckpt_path=args.event_ckpt,
                            _preloaded_models=planning_models,
                            min_gap_dura=int(args.min_gap_frames),
                            seed=int(args.seed),
                            device=str(device),
                        )
                        plan_map[orig_i] = plans[0]
                    except Exception as e2:
                        print(f"[batch_chain] SKIP sample {orig_i} ({names[orig_i]}): {e2}", flush=True)
            print(f"[batch_chain] planning progress: {batch_end}/{N}", flush=True)

    all_plans: list[dict] = []
    valid_texts: list[str] = []
    valid_names: list[str] = []
    plan_skip_count = 0
    for i in range(N):
        if i in plan_map:
            all_plans.append(plan_map[i])
            valid_texts.append(texts[i])
            valid_names.append(names[i])
        else:
            plan_skip_count += 1
    texts = valid_texts
    names = valid_names
    N = len(texts)
    print(f"[batch_chain] planning done: {N} valid, {plan_skip_count} skipped")

    # ── initialise per-sample states ──────────────────────────────────────────
    sample_states: list[_SampleState] = []
    for i, (text, plan) in enumerate(zip(texts, all_plans)):
        if args.min_gap_frames == 0:
            _merge_gaps(plan)
        event_plan = plan["event_plan"]
        event_by_id = {int(ep["event_id"]): ep for ep in event_plan}
        chunks = sorted(
            plan.get("chunks", []),
            key=lambda c: int(c.get("start_frame", 0)),
        )
        state = _SampleState(
            sample_idx=i,
            text=text,
            plan=plan,
            event_by_id=event_by_id,
            chunks=chunks,
            n_real_rounds=len(chunks),
        )
        sample_states.append(state)
        print(f"  [{i:04d}] {len(chunks)} chunks | total "
              f"{plan['schedule']['total_frames']} frames | {text[:60]}")

    max_rounds = max(s.n_real_rounds for s in sample_states)
    print(f"[batch_chain] max_rounds={max_rounds}, starting generation ...")

    # ── main round-based generation loop ─────────────────────────────────────
    with torch.inference_mode():
        for round_idx in range(max_rounds):
            # ── build sub-event list for this round ───────────────────────────
            sub_events: list[_SubEvent] = []
            # track which sub-events belong to which sample (may be >1 per sample
            # for parallel chunks)
            # se_map[sample_idx] → list of indices into sub_events
            se_map: dict[int, list[int]] = {i: [] for i in range(N)}

            for state in sample_states:
                s_idx = state.sample_idx
                if round_idx < state.n_real_rounds:
                    chunk = state.chunks[round_idx]
                    chunk_mode = str(chunk.get("mode", "serial"))
                    chunk_num_frames = int(chunk.get("chunk_dura", 0))
                    chunk_event_ids = [int(x) for x in chunk.get("events", [])]
                    chunk_events = [
                        state.event_by_id[eid]
                        for eid in chunk_event_ids
                        if eid in state.event_by_id
                    ]
                    for ep in chunk_events:
                        se_map[s_idx].append(len(sub_events))
                        sub_events.append(_SubEvent(
                            sample_idx=s_idx,
                            round_idx=round_idx,
                            ep=ep,
                            chunk=chunk,
                            chunk_mode=chunk_mode,
                            num_frames=chunk_num_frames,
                            tail=state.chain_prev_tail,
                            is_dummy=False,
                        ))
                else:
                    # dummy: maintain batch shape; result is discarded after diffusion.
                    # Use "walk" as a valid placeholder verb to pass Stage2 LoRA validation.
                    dummy_frames = 60
                    se_map[s_idx].append(len(sub_events))
                    sub_events.append(_SubEvent(
                        sample_idx=s_idx,
                        round_idx=round_idx,
                        ep={"local_text": "walk", "verb": "walk", "active_parts": []},
                        chunk=None,
                        chunk_mode="serial",
                        num_frames=dummy_frames,
                        tail=state.chain_prev_tail,
                        is_dummy=True,
                    ))

            print(f"[batch_chain] round {round_idx}: "
                  f"{sum(1 for se in sub_events if not se.is_dummy)} real + "
                  f"{sum(1 for se in sub_events if se.is_dummy)} dummy "
                  f"= {len(sub_events)} sub-events total")

            # ── batched diffusion ──────────────────────────────────────────────
            raw_feats = _run_diffusion_round(
                sub_events, model, device, args.max_diffusion_batch
            )

            # ── per-sample post-processing ────────────────────────────────────
            for state in sample_states:
                s_idx = state.sample_idx
                if round_idx >= state.n_real_rounds:
                    continue  # dummy: skip post-processing, don't update chain state

                chunk = state.chunks[round_idx]
                chunk_num_frames = int(chunk.get("chunk_dura", 0))
                _condition_type = getattr(model, "condition_type", "text")
                if _condition_type == "source_text":
                    # source_text output is only the newly generated T frames;
                    # source context is passed as conditioning, NOT prepended to output.
                    source_length = 0
                else:
                    source_length = (
                        int(state.chain_prev_tail.shape[0])
                        if state.chain_prev_tail is not None else 0
                    )

                # collect (ep, raw_feat) for this sample's sub-events this round
                ep_raw: list[tuple[dict, torch.Tensor]] = [
                    (sub_events[se_idx].ep, raw_feats[se_idx])
                    for se_idx in se_map[s_idx]
                ]

                chain_feat, source_length = _post_process_round(
                    state=state,
                    round_idx=round_idx,
                    ep_raw_feats=ep_raw,
                    source_length=source_length,
                    feature_mean=feature_mean,
                    feature_std=feature_std,
                    smpl_model=smpl_model,
                    root_predictor_runtime=root_predictor_runtime,
                    device=device,
                    boundary_smooth_window=args.boundary_smooth_window,
                    smooth_window=args.smooth_window,
                    smooth_passes=args.smooth_passes,
                    root_traj_source=args.root_traj_source,
                )

                _update_chain_state(
                    state=state,
                    chain_feat=chain_feat,
                    source_length=source_length,
                    feature_mean=feature_mean,
                    feature_std=feature_std,
                    smpl_model=smpl_model,
                    root_predictor_runtime=root_predictor_runtime,
                    root_traj_source=args.root_traj_source,
                    boundary_frames=args.boundary_frames,
                    device=device,
                )

                # event summary for this round
                chunk_mode = str(chunk.get("mode", "serial"))
                for se_idx in se_map[s_idx]:
                    ep = sub_events[se_idx].ep
                    state.per_event_summaries.append({
                        "round_idx": round_idx,
                        "chunk_mode": chunk_mode,
                        "plan_index": int(ep.get("plan_index", -1)),
                        "verb": ep.get("verb", ""),
                        "text": ep.get("local_text", ""),
                        "active_parts": list(ep.get("active_parts", [])),
                        "num_frames_planned": chunk_num_frames,
                        "source_length": source_length,
                    })

    # ── save all samples ──────────────────────────────────────────────────────
    print("[batch_chain] saving results ...")

    if output_npz_path is not None:
        # Single-npz mode: accumulate and save once, no per-sample dirs
        npz_data: dict[str, np.ndarray] = {}
        npz_aligned: dict[str, np.ndarray] = {}
        seam_log: dict[str, dict] = {}
        mean_np = feature_mean.cpu().float().numpy()
        std_np  = feature_std.cpu().float().numpy()
        for state in sample_states:
            name = names[state.sample_idx]
            text = state.text
            def _assemble_legacy() -> np.ndarray:
                chain_feat = _assemble_chain_features_138d(
                    state.all_chain_feats, state.all_source_lengths, feature_mean, feature_std
                ).numpy()                                      # (T, 138) normalised
                # denorm → rot6d + root_pos_rel  →  (T, 135)
                feats_denorm = chain_feat * std_np[None] + mean_np[None]
                rot6d    = feats_denorm[:, :132]
                joints_np = (
                    state.chain_combined_joints.detach().cpu().numpy()
                    if state.chain_combined_joints is not None
                    else np.zeros((chain_feat.shape[0], 22, 3), dtype=np.float32)
                )
                root_rel = joints_np[:, 0, :] - joints_np[:1, 0, :]
                return np.concatenate([rot6d, root_rel], axis=1).astype(np.float32)

            def _assemble_aligned() -> np.ndarray:
                # Glue the denormalised per-event clips in rotroot135 space, so the
                # rotation and translation channels of the saved array come from one
                # and the same assembly instead of two different ones.
                segments = [
                    (f.numpy() * std_np[None] + mean_np[None])[:, :135].astype(np.float32)
                    for f in state.all_chain_feats
                ]
                seq, seam_idx = stitch_events(
                    segments, state.all_source_lengths,
                    seam_window=int(args.seam_smooth),
                    height_window=int(args.height_smooth),
                )
                # Same storage convention as the legacy branch: root relative to frame 0.
                if seq.shape[0]:
                    seq[:, 132:135] -= seq[:1, 132:135]
                seam_log[name] = {"seams": [int(x) for x in seam_idx],
                                  "n_events": len(state.all_chain_feats),
                                  "T": int(seq.shape[0])}
                return seq

            text_bytes = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
            if args.stitch in ("legacy", "both"):
                m = _assemble_legacy()
                npz_data[f"{name}::txt00"] = m
                npz_data[f"{name}::text"] = text_bytes
            if args.stitch in ("aligned", "both"):
                m = _assemble_aligned()
                target = npz_aligned if args.stitch == "both" else npz_data
                target[f"{name}::txt00"] = m
                target[f"{name}::text"] = text_bytes
            print(f"  [{state.sample_idx:04d}] {name} | T={m.shape[0]} | {text[:50]}")
        output_npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output_npz_path, **npz_data)
        print(f"[batch_chain] done. {N} samples → {output_npz_path}")
        if args.stitch == "both":
            aligned_path = output_npz_path.with_suffix(".aligned.npz")
            np.savez_compressed(aligned_path, **npz_aligned)
            print(f"[batch_chain] done. {N} samples → {aligned_path}  (--stitch aligned)")
        if seam_log:
            # Seam positions are needed to tell a genuine seam artefact from ordinary
            # fast motion; they live in a sidecar so the npz keeps only motion arrays.
            seam_path = output_npz_path.with_suffix(".seams.json")
            seam_path.write_text(json.dumps(seam_log, indent=1), encoding="utf-8")
            print(f"[batch_chain] seam index → {seam_path}")
    else:
        for state in sample_states:
            sample_out_dir = output_dir / f"sample_{state.sample_idx:05d}"
            _save_sample(
                state=state,
                sample_out_dir=sample_out_dir,
                feature_mean=feature_mean,
                feature_std=feature_std,
                experiment_dir=experiment_dir,
                checkpoint_path=checkpoint_path,
                boundary_frames=args.boundary_frames,
                root_traj_source=args.root_traj_source,
                render_fps=args.render_fps,
                no_render=args.no_render,
            )
            print(f"  [{state.sample_idx:04d}] saved → {sample_out_dir}")
        print(f"[batch_chain] done. {N} samples → {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
