#!/usr/bin/env python3
"""Generate MARDM event chains for EXP2 from free-text JSONL input.

This is the MARDM analogue of
``motionlab/infer_custom138_freetext_chain_batch.py``: free text -> event plan
-> per-event MARDM generation -> per-sample rigid-transform stitching. Events
are batched across all samples because the event-independent ``Option A``
chain has no generation-time cross-event dependency.

Why not mirror infer_custom138_freetext_chain_batch.py's inpainting path:
MARDM (as ported in this project) has no boundary-conditioned / source_text
generation mode -- MARDMGenerator.generate() (generator.py) always starts
every latent token fully masked and unmasks via a random cosine schedule;
there is no code path to fix a "known" prefix subset of tokens. So every
event in the chain is generated *independently* from its own local text
alone. Continuity across events is achieved purely by post-hoc rigid
alignment: each event's whole generated clip is rotated+translated so it
starts exactly where the previous event's clip ended (the same
"source_length=0 / anchor-at-last-frame" branch the rfmotion script already
has for its own source_text models -- reused unmodified, just always taken).

Because Option A events have no generation-time dependency on each other at
all (unlike the rfmotion inpaint/source_text chain, where round k needs round
k-1's tail as a literal model input), every (sample, event) pair across the
WHOLE input set can be flattened into one list and generated in ordinary
batches via MARDM's existing generate_motion(texts, target_lengths) batching
-- there is no need for the round-lockstep-across-samples machinery the
rfmotion script uses (that exists there only to keep inpaint/source_text
tensors batchable despite the cross-round data dependency). This flattening
is what makes a 1934-sample production run tractable at all.

Shared, model-agnostic infra reused verbatim (no changes):
  - event_sequence_plan: build_event_sequence_plans_batched /
    load_planning_models (long-text -> ordered per-event duration plan)
  - infer_custom138_examples: _apply_rigid_transform_to_joints,
    reconstruct_selected_trajectory_joints, decode_custom138_root_rotation_matrices,
    _replace_custom138_feature_root_positions, smooth_temporal_features
  - infer_custom138_event_chain._assemble_chain_features_138d (root-position
    continuity in feature space)
  - infer_custom138_freetext_chain._blend_parallel_features (only exercised
    if the plan emits a "parallel" chunk)

Input JSONL: one {"name":..., "text":..., "total_frames": optional} per line
(same format/contract as infer_custom138_freetext_chain_batch.py).

Output NPZ contract (identical to EXP2① so eval scripts need zero changes):
  key "{name}::txt00" -> (T,135) rotroot135 (rot6d(132) + root_pos_rel(3))
  key "{name}::text"  -> uint8 utf-8 bytes of the input text

The substantive MARDM deviation is independent masked-autoregressive
generation for every event: MARDM has no source-text boundary-conditioning
route, so all ``(sample, event)`` requests can be flattened into global
batches. Continuity is imposed afterward by the same first-party rigid
alignment and feature-chain assembly used by MotionLab. Parallel chunks still
reuse MotionLab's body-part feature blending.

Example:
    python mardm/motionlab_adapters/infer_mardm_freetext_chain_batch.py \
        --mardm-cfg motionlab/configs/config_mardm_custom138_text_baseline_2gpu.yaml \
        --mardm-ckpt motionlab/experiments/mardm/debug--mardm_custom138_text_baseline_2gpu/checkpoints/epoch=234.ckpt \
        --output-npz /path/to/mardm_freetext_chain.npz \
        --text "a person walks forward then sits down"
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

from infer_custom138_examples import (  # noqa: E402
    _apply_rigid_transform_to_joints,
    _replace_custom138_feature_root_positions,
    decode_custom138_root_rotation_matrices,
    reconstruct_selected_trajectory_joints,
    smooth_temporal_features,
)
from infer_custom138_event_chain import _assemble_chain_features_138d  # noqa: E402
from infer_custom138_freetext_chain import (  # noqa: E402
    _blend_parallel_features,
    _chdir,
    _DEFAULT_TOTAL_CFG,
    _DEFAULT_EVENT_CFG,
    _DEFAULT_TOTAL_CKPT,
    _DEFAULT_EVENT_CKPT,
)
from mardm_decode_pipeline import MARDMDecodePipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mardm-cfg", required=True, help="①-MARDM training config (architecture + DATASET).")
    p.add_argument("--mardm-ckpt", required=True, help="①-MARDM checkpoint.")

    input_grp = p.add_mutually_exclusive_group(required=True)
    input_grp.add_argument("--input-jsonl", default=None)
    input_grp.add_argument("--text", action="append", dest="texts")

    p.add_argument("--plan-total-cfg", default=_DEFAULT_TOTAL_CFG)
    p.add_argument("--plan-event-cfg", default=_DEFAULT_EVENT_CFG)
    p.add_argument("--plan-total-ckpt", default=_DEFAULT_TOTAL_CKPT)
    p.add_argument("--plan-event-ckpt", default=_DEFAULT_EVENT_CKPT)
    p.add_argument("--given-total-dura", type=int, default=-1,
                   help="Override total duration (frames) for every sample; "
                        "per-sample 'total_frames' in the JSONL takes precedence.")
    p.add_argument("--min-gap-frames", type=int, default=0)
    p.add_argument("--plan-batch-size", type=int, default=64)

    p.add_argument("--smooth-window", type=int, default=9)
    p.add_argument("--smooth-passes", type=int, default=1)
    p.add_argument("--root-traj-source", choices=["feature", "root_predictor_v3"],
                   default="root_predictor_v3")

    p.add_argument("--gen-batch-size", type=int, default=32,
                   help="Max (sample,event) rows per MARDM generate_motion() call.")

    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=-1, help="Only process the first N samples (smoke test).")

    p.add_argument("--output-npz", required=True)
    return p.parse_args()


def _load_texts(args: argparse.Namespace) -> tuple[list[str], list[str], list[int | None]]:
    """Load free-text samples from JSONL or repeated command-line values.

    Args:
        args: Parsed CLI namespace. JSONL rows require ``text`` and may contain
            ``name`` and ``total_frames``; the latter is a frame count.

    Returns:
        tuple: Parallel ``(texts, names, total_frames)`` lists after applying
        ``--limit``. Missing durations are represented by ``None``.

    Raises:
        KeyError: If a nonempty JSONL row has no ``text`` field.
        json.JSONDecodeError: If a nonempty row is not valid JSON.
    """
    texts: list[str] = []
    names: list[str] = []
    total_frames: list[int | None] = []
    if args.input_jsonl:
        for line in Path(args.input_jsonl).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            texts.append(str(obj["text"]))
            names.append(str(obj.get("name", str(len(texts) - 1))))
            tf = obj.get("total_frames", None)
            total_frames.append(int(tf) if tf is not None else None)
    else:
        texts = list(args.texts or [])
        names = [str(i) for i in range(len(texts))]
        total_frames = [None] * len(texts)
    if args.limit > 0:
        texts, names, total_frames = texts[:args.limit], names[:args.limit], total_frames[:args.limit]
    return texts, names, total_frames


def _build_plans(
    records: list[dict],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[int, dict]:
    """Run batched event parsing and duration planning for input records.

    Args:
        records: Sample mappings with ``text``, ``name``, and optional
            ``given_total_dura`` in frames.
        args: Planning configuration paths, batch size, minimum gap in frames,
            and random seed.
        device: Device used by the planning models.

    Returns:
        dict[int, dict]: Input-row index to valid event-sequence plan. A plan
        contains ``event_plan`` entries and frame-indexed ``chunks``; samples
        that fail both batch and single-sample planning are omitted.

    Notes:
        A failed planning batch is retried sample by sample so one malformed
        input does not discard the rest of that batch.
    """
    from newproj.event_sequence_plan import build_event_sequence_plans_batched, load_planning_models

    with _chdir(DATASETS_ROOT):
        planning_models = load_planning_models(
            total_cfg_path=args.plan_total_cfg,
            event_cfg_path=args.plan_event_cfg,
            total_ckpt_path=args.plan_total_ckpt,
            event_ckpt_path=args.plan_event_ckpt,
            device=str(device),
        )
    print(f"[mardm_chain] planning models loaded on {planning_models.dev}", flush=True)

    plan_map: dict[int, dict] = {}
    N = len(records)
    with _chdir(DATASETS_ROOT):
        for start in range(0, N, args.plan_batch_size):
            end = min(start + args.plan_batch_size, N)
            batch_recs = records[start:end]
            idxs = list(range(start, end))
            try:
                plans = build_event_sequence_plans_batched(
                    batch_recs,
                    total_cfg_path=args.plan_total_cfg, event_cfg_path=args.plan_event_cfg,
                    total_ckpt_path=args.plan_total_ckpt, event_ckpt_path=args.plan_event_ckpt,
                    _preloaded_models=planning_models,
                    min_gap_dura=int(args.min_gap_frames), seed=int(args.seed), device=str(device),
                )
                for i, plan in zip(idxs, plans):
                    plan_map[i] = plan
            except Exception as e:
                print(f"[mardm_chain] batch {start}-{end-1} failed ({e}); per-sample fallback", flush=True)
                for i, rec in zip(idxs, batch_recs):
                    try:
                        plans = build_event_sequence_plans_batched(
                            [rec],
                            total_cfg_path=args.plan_total_cfg, event_cfg_path=args.plan_event_cfg,
                            total_ckpt_path=args.plan_total_ckpt, event_ckpt_path=args.plan_event_ckpt,
                            _preloaded_models=planning_models,
                            min_gap_dura=int(args.min_gap_frames), seed=int(args.seed), device=str(device),
                        )
                        plan_map[i] = plans[0]
                    except Exception as e2:
                        print(f"[mardm_chain] SKIP sample {i}: {e2}", flush=True)
            print(f"[mardm_chain] planning progress: {end}/{N}", flush=True)
    return plan_map


def _flatten_chunks(plan_map: dict[int, dict]) -> tuple[dict[int, list[dict]], list[dict]]:
    """Resolve plan event ids and flatten chunks into generation requests.

    Args:
        plan_map: Mapping from sample index to a planner result. Chunk durations
            and start positions are measured in frames.

    Returns:
        tuple: ``(sample_chunks, gen_requests)``. ``sample_chunks`` maps a
        sample index to ordered dictionaries with ``mode``, ``num_frames``,
        resolved ``events``, and indices into ``gen_requests``. Each request is
        ``{"text": str, "num_frames": int}``.

    Notes:
        Empty/nonpositive chunks and chunks whose event ids cannot be resolved
        are omitted. Empty event text falls back to ``"a person moves"``.
    """
    sample_chunks: dict[int, list[dict]] = {}
    gen_requests: list[dict] = []

    for sample_idx, plan in plan_map.items():
        event_by_id = {int(ep["event_id"]): ep for ep in plan["event_plan"]}
        chunks = sorted(plan.get("chunks", []), key=lambda c: int(c.get("start_frame", 0)))
        resolved_chunks: list[dict] = []
        for chunk in chunks:
            num_frames = int(chunk.get("chunk_dura", 0))
            if num_frames <= 0:
                continue
            mode = str(chunk.get("mode", "serial"))
            ev_ids = [int(x) for x in chunk.get("events", [])]
            events = [event_by_id[eid] for eid in ev_ids if eid in event_by_id]
            if not events:
                continue
            req_indices = []
            for ep in events:
                local_text = str(ep.get("local_text", "")).strip() or "a person moves"
                req_indices.append(len(gen_requests))
                gen_requests.append({"text": local_text, "num_frames": num_frames})
            resolved_chunks.append({"mode": mode, "num_frames": num_frames,
                                     "events": events, "req_indices": req_indices})
        if resolved_chunks:
            sample_chunks[sample_idx] = resolved_chunks

    return sample_chunks, gen_requests


@torch.no_grad()
def _run_batched_generation(
    pipe: MARDMDecodePipeline,
    gen_requests: list[dict],
    gen_batch_size: int,
) -> list[torch.Tensor]:
    """Generate every flattened event request in ordinary MARDM batches.

    Args:
        pipe: Loaded MARDM decode pipeline.
        gen_requests: Requests containing text and target length in frames.
        gen_batch_size: Maximum requests per ``generate_motion`` call.

    Returns:
        list[torch.Tensor]: CPU tensors of shape ``[num_frames, 138]`` in
        normalized CUSTOM138 space, aligned with request order.
    """
    raw_feats: list[torch.Tensor] = [None] * len(gen_requests)  # type: ignore[list-item]
    n = len(gen_requests)
    for start in range(0, n, gen_batch_size):
        end = min(start + gen_batch_size, n)
        batch = gen_requests[start:end]
        texts = [r["text"] for r in batch]
        lens = [r["num_frames"] for r in batch]
        gen = pipe.model.generate_motion(texts=texts, target_lengths=lens)  # (B, maxT, 138)
        for j, r in enumerate(batch):
            raw_feats[start + j] = gen[j, :r["num_frames"]].detach().cpu()
        print(f"[mardm_chain] generation {end}/{n}", flush=True)
    return raw_feats  # type: ignore[return-value]


@torch.no_grad()
def _stitch_sample(
    pipe: MARDMDecodePipeline,
    chunks: list[dict],
    raw_feats: list[torch.Tensor],
    smooth_window: int,
    smooth_passes: int,
    root_traj_source: str,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Post-process and rigidly stitch all chunks for one sample.

    Args:
        pipe: Loaded pipeline providing statistics, SMPL, and root predictor.
        chunks: Ordered resolved chunks from :func:`_flatten_chunks`.
        raw_feats: Global request-aligned normalized feature tensors.
        smooth_window: Requested moving-average width in frames.
        smooth_passes: Number of smoothing passes.
        root_traj_source: ``"root_predictor_v3"`` to replace each event's root
            trajectory, or ``"feature"`` to retain generated root channels.

    Returns:
        tuple or None: ``(chain_feat_138, chain_combined_joints)`` with CPU
        normalized ``float[T, 138]`` features and device ``float[T, 22, 3]``
        global joints in dataset spatial coordinates, or ``None`` for no chunks.

    Notes:
        Parallel chunks are blended before reconstruction. Serial chunks use
        the first resolved event. Every new chunk is rotated and translated so
        its first root pose attaches to the preceding chunk's final root pose;
        no overlap frames are removed because MARDM events are independent.
    """
    chain_prev_global_joints: torch.Tensor | None = None
    chain_prev_global_root_rot: torch.Tensor | None = None
    chain_combined_joints: torch.Tensor | None = None
    all_chain_feats: list[torch.Tensor] = []
    all_source_lengths: list[int] = []

    for chunk in chunks:
        per_event_chain_feats: list[tuple[dict, torch.Tensor]] = []
        for ep, req_idx in zip(chunk["events"], chunk["req_indices"]):
            raw_feat = raw_feats[req_idx].to(device=pipe.device, dtype=torch.float32)
            feat_sm, eff_win = smooth_temporal_features(raw_feat, smooth_window, smooth_passes)
            traj_features = feat_sm if eff_win > 1 else raw_feat

            chain_feat = traj_features.clone()
            if root_traj_source == "root_predictor_v3":
                _, chain_root_traj, _ = reconstruct_selected_trajectory_joints(
                    chain_feat, pipe.mean138, pipe.std138, pipe.smpl_model,
                    root_traj_source="root_predictor_v3", root_predictor_runtime=pipe.root_runtime,
                )
                chain_feat = _replace_custom138_feature_root_positions(
                    chain_feat, chain_root_traj, pipe.mean138, pipe.std138
                )
            per_event_chain_feats.append((ep, chain_feat))

        if chunk["mode"] == "parallel" and len(per_event_chain_feats) > 1:
            blended = _blend_parallel_features(per_event_chain_feats)
        else:
            _, blended = per_event_chain_feats[0]

        chain_local_joints, _, _ = reconstruct_selected_trajectory_joints(
            blended, pipe.mean138, pipe.std138, pipe.smpl_model,
            root_traj_source="feature", root_predictor_runtime=None,
        )
        chain_local_root_rot = decode_custom138_root_rotation_matrices(blended, pipe.mean138, pipe.std138)

        if chain_prev_global_joints is None:
            attach_rot = torch.eye(3, dtype=chain_local_root_rot.dtype, device=chain_local_root_rot.device)
            attach_trans = torch.zeros(3, dtype=chain_local_joints.dtype, device=chain_local_joints.device)
        else:
            attach_trans = chain_prev_global_joints[-1, 0, :]
            anchor_rot = chain_prev_global_root_rot[-1]
            attach_rot = anchor_rot @ chain_local_root_rot[0].transpose(0, 1)

        chain_global_joints = _apply_rigid_transform_to_joints(chain_local_joints, attach_rot, attach_trans)
        chain_global_root_rot = torch.matmul(attach_rot.unsqueeze(0), chain_local_root_rot)

        chain_combined_joints = (
            chain_global_joints.clone() if chain_combined_joints is None
            else torch.cat([chain_combined_joints, chain_global_joints], dim=0)
        )
        chain_prev_global_joints = chain_global_joints
        chain_prev_global_root_rot = chain_global_root_rot

        all_chain_feats.append(blended.detach().cpu())
        all_source_lengths.append(0)

    if not all_chain_feats:
        return None

    chain_feat_138 = _assemble_chain_features_138d(
        all_chain_feats, all_source_lengths, pipe.mean138.cpu(), pipe.std138.cpu()
    )
    return chain_feat_138, chain_combined_joints


def main() -> int:
    """Plan, generate, stitch, and export all requested free-text chains.

    Returns:
        int: Zero on successful export.

    Outputs:
        ``--output-npz`` contains ``{name}::txt00 -> float32[T, 135]`` and
        ``{name}::text -> uint8[N]`` UTF-8 bytes. Samples without valid chunks
        are omitted.

    Raises:
        ValueError: If no input texts are provided.
    """
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    texts, names, total_frames = _load_texts(args)
    N = len(texts)
    if N == 0:
        raise ValueError("No input texts provided.")
    print(f"[mardm_chain] {N} samples to process")

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    pipe = MARDMDecodePipeline(cfg_path=args.mardm_cfg, ckpt_path=args.mardm_ckpt, device=str(device))
    print(f"[mardm_chain] MARDM pipeline ready (device={pipe.device})")

    given_total = None if args.given_total_dura < 0 else int(args.given_total_dura)
    records = [
        {"text": texts[i], "name": names[i],
         **({"given_total_dura": total_frames[i]} if total_frames[i] is not None
            else ({"given_total_dura": given_total} if given_total is not None else {}))}
        for i in range(N)
    ]

    plan_map = _build_plans(records, args, device)
    print(f"[mardm_chain] planning done: {len(plan_map)}/{N} valid")

    sample_chunks, gen_requests = _flatten_chunks(plan_map)
    print(f"[mardm_chain] flattened: {len(sample_chunks)} samples with real chunks, "
          f"{len(gen_requests)} total (sample,event) generation requests")

    raw_feats = _run_batched_generation(pipe, gen_requests, args.gen_batch_size)
    print(f"[mardm_chain] generation done: {len(raw_feats)} rows")

    npz_data: dict[str, np.ndarray] = {}
    mean_np = pipe.mean138.cpu().float().numpy()
    std_np = pipe.std138.cpu().float().numpy()

    for i in range(N):
        if i not in sample_chunks:
            continue
        name, text = names[i], texts[i]
        result = _stitch_sample(
            pipe, sample_chunks[i], raw_feats, args.smooth_window, args.smooth_passes, args.root_traj_source
        )
        if result is None:
            print(f"[mardm_chain] SKIP {name}: empty chain (no chunks)")
            continue
        chain_feat_138, chain_combined_joints = result

        feats_denorm = chain_feat_138.numpy() * std_np[None] + mean_np[None]
        rot6d = feats_denorm[:, :132]
        joints_np = chain_combined_joints.detach().cpu().numpy()
        root_rel = joints_np[:, 0, :] - joints_np[:1, 0, :]
        motion135 = np.concatenate([rot6d, root_rel], axis=1).astype(np.float32)

        npz_data[f"{name}::txt00"] = motion135
        npz_data[f"{name}::text"] = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
        print(f"  [{i:04d}] {name} | T={motion135.shape[0]} | {text[:50]}", flush=True)

    out_path = Path(args.output_npz).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **npz_data)
    print(f"[mardm_chain] done. {len(npz_data) // 2} samples -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
