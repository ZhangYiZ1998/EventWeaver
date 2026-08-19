"""Compute matching, retrieval, and FID metrics for event embeddings.

The batchwise retrieval protocol first performs a seeded shuffle, then constructs
batches in which neither the event identity (normally ``verb::motion_name``) nor the
event text is repeated. This prevents duplicate positives inside a retrieval pool
while keeping the evaluation deterministic.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import torch


# ── metrics (from bundled lib/metrics.py) ───────────────────────────────────
from metrics import (
    calculate_activation_statistics,
    calculate_frechet_distance,
    calculate_matching_score,
    calculate_R_precision,
)


# ── batch dedup ──────────────────────────────────────────────────────────────

def build_randomized_identity_batches(
    identity_keys: List[str],
    *,
    batch_size: int,
    seed: int,
    extra_unique_keys: List[str] | None = None,
) -> List[List[int]]:
    """Build seeded batches with unique identity and optional auxiliary keys.

    Args:
        identity_keys: One identity string per sample. A key may occur in several
            output batches but at most once within any one batch.
        batch_size: Maximum number of indices in a batch; must be positive.
        seed: Torch RNG seed used to shuffle sample indices before greedy placement.
        extra_unique_keys: Optional second key per sample, such as local event text,
            which must also be unique within each batch.

    Returns:
        Lists of original sample indices. Every input index occurs exactly once;
        full batches are returned before partially filled batches.

    Raises:
        ValueError: If ``batch_size`` is not positive or the optional key list has a
            different length from ``identity_keys``.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if not identity_keys:
        return []
    if extra_unique_keys is not None and len(extra_unique_keys) != len(identity_keys):
        raise ValueError("extra_unique_keys must match identity_keys length")

    generator = torch.Generator()
    generator.manual_seed(int(seed))
    sampled_indices = torch.randperm(len(identity_keys), generator=generator).tolist()

    full_batches: List[List[int]] = []
    open_batches: List[Dict[str, object]] = []
    for idx in sampled_indices:
        identity_key = str(identity_keys[idx])
        extra_key = str(extra_unique_keys[idx]) if extra_unique_keys is not None else None
        open_batches.sort(key=lambda item: len(item["indices"]), reverse=True)
        placed = False
        target_batch = None
        for batch_state in open_batches:
            if identity_key in batch_state["seen_keys"]:
                continue
            if extra_key is not None and extra_key in batch_state["seen_extra_keys"]:
                continue
            batch_state["indices"].append(int(idx))
            batch_state["seen_keys"].add(identity_key)
            if extra_key is not None:
                batch_state["seen_extra_keys"].add(extra_key)
            placed = True
            target_batch = batch_state
            break

        if not placed:
            target_batch = {
                "indices": [int(idx)],
                "seen_keys": {identity_key},
                "seen_extra_keys": ({extra_key} if extra_key is not None else set()),
            }
            open_batches.append(target_batch)

        if target_batch is not None and len(target_batch["indices"]) == batch_size:
            full_batches.append(list(target_batch["indices"]))
            open_batches.remove(target_batch)

    open_batches.sort(key=lambda item: len(item["indices"]), reverse=True)
    return full_batches + [list(b["indices"]) for b in open_batches if b["indices"]]


# ── text helper ──────────────────────────────────────────────────────────────

def event_text_or_fallback(row: Mapping[str, Any]) -> str:
    """Select the text paired with an event embedding.

    Args:
        row: Event metadata mapping.

    Returns:
        The first non-empty stripped value among ``event_text``, ``caption``, and
        ``token_caption``; otherwise an empty string.
    """
    event_text = str(row.get("event_text", "") or "").strip()
    if event_text:
        return event_text
    caption = str(row.get("caption", "") or "").strip()
    if caption:
        return caption
    return str(row.get("token_caption", "") or "").strip()


# ── R-precision helpers ──────────────────────────────────────────────────────

def summarize_r_precision(
    text_emb: np.ndarray, motion_emb: np.ndarray
) -> tuple[Dict[str, float], np.ndarray]:
    """Compute global text-to-motion R@1/2/3 over aligned embedding rows.

    Args:
        text_emb: Text embeddings of shape ``[N, D]``.
        motion_emb: Motion embeddings of shape ``[N, D]``. Row ``i`` is the positive
            match for text row ``i``.

    Returns:
        ``(summary, hits)`` where ``summary`` maps ``R1``/``R2``/``R3`` to mean
        recall and ``hits`` has shape ``[N, 3]``. The current protocol fills ranks
        beyond an available candidate count with zeros.
    """
    if len(text_emb) == 0:
        return {"R1": 0.0, "R2": 0.0, "R3": 0.0}, np.zeros((0, 3), dtype=np.float64)
    top_k = max(1, min(3, int(len(text_emb))))
    top_k_mat = np.asarray(
        calculate_R_precision(text_emb, motion_emb, top_k=top_k, sum_all=False),
        dtype=np.float64,
    )
    if top_k < 3:
        pad = np.zeros((top_k_mat.shape[0], 3 - top_k), dtype=np.float64)
        top_k_mat = np.concatenate([top_k_mat, pad], axis=1)
    return {
        "R1": float(top_k_mat[:, 0].mean()),
        "R2": float(top_k_mat[:, 1].mean()),
        "R3": float(top_k_mat[:, 2].mean()),
    }, top_k_mat


def summarize_r_precision_batchwise(
    rows: Sequence[Mapping[str, Any]],
    text_emb: np.ndarray,
    motion_emb: np.ndarray,
    batch_size: int,
    batch_seed: int,
) -> tuple[Dict[str, float], np.ndarray]:
    """Compute R@1/2/3 within seeded, duplicate-free retrieval pools.

    Args:
        rows: ``N`` event metadata mappings. ``verb`` and ``name`` form the identity
            key; :func:`event_text_or_fallback` supplies the auxiliary unique key.
        text_emb: Text embeddings of shape ``[N, D]``.
        motion_emb: Motion embeddings of shape ``[N, D]`` aligned row-wise to text.
        batch_size: Maximum retrieval-pool size.
        batch_seed: Seed controlling pool construction.

    Returns:
        ``(summary, hits)`` with mean ``R1``/``R2``/``R3`` and per-row cumulative hit
        indicators of shape ``[N, 3]`` in the original row order. The current
        protocol fills ranks beyond a pool's candidate count with zeros.
    """
    if len(text_emb) == 0:
        return {"R1": 0.0, "R2": 0.0, "R3": 0.0}, np.zeros((0, 3), dtype=np.float64)
    batch_size = max(1, int(batch_size))
    identity_keys = [
        f"{str(row.get('verb', ''))}::{str(row.get('name', ''))}" for row in rows
    ]
    local_text_keys = [str(event_text_or_fallback(row)).strip() for row in rows]
    batch_index_groups = build_randomized_identity_batches(
        identity_keys,
        batch_size=batch_size,
        seed=int(batch_seed),
        extra_unique_keys=local_text_keys,
    )
    full_top_k_mat = np.zeros((len(text_emb), 3), dtype=np.float64)
    for batch_indices in batch_index_groups:
        text_chunk = text_emb[batch_indices]
        motion_chunk = motion_emb[batch_indices]
        top_k = max(1, min(3, int(len(text_chunk))))
        top_k_mat = np.asarray(
            calculate_R_precision(text_chunk, motion_chunk, top_k=top_k, sum_all=False),
            dtype=np.float64,
        )
        if top_k < 3:
            pad = np.zeros((top_k_mat.shape[0], 3 - top_k), dtype=np.float64)
            top_k_mat = np.concatenate([top_k_mat, pad], axis=1)
        full_top_k_mat[np.asarray(batch_indices, dtype=np.int64)] = top_k_mat
    return {
        "R1": float(full_top_k_mat[:, 0].mean()) if len(full_top_k_mat) else 0.0,
        "R2": float(full_top_k_mat[:, 1].mean()) if len(full_top_k_mat) else 0.0,
        "R3": float(full_top_k_mat[:, 2].mean()) if len(full_top_k_mat) else 0.0,
    }, full_top_k_mat


# ── public API ───────────────────────────────────────────────────────────────

def evaluate_split(
    rows: Sequence[Mapping[str, Any]],
    text_emb: np.ndarray,
    motion_emb: np.ndarray,
    *,
    batch_size: int,
    retrieval_scope: str = "batch",
    batch_seed: int = 3407,
) -> Dict[str, Any]:
    """Evaluate matching distance and text-to-motion retrieval for one split.

    This is the evaluator package's public retrieval interface used for the paper's
    event-level MMDist and R@K metrics.

    Args:
        rows: ``N`` event metadata records aligned with the embedding rows.
        text_emb: Text embeddings of shape ``[N, D]``.
        motion_emb: Motion embeddings of shape ``[N, D]``.
        batch_size: Retrieval-pool size for batchwise evaluation.
        retrieval_scope: ``"global"`` compares against all ``N`` motions; any other
            value uses duplicate-free batchwise pools.
        batch_seed: Seed for batchwise pool construction. Defaults to 3407.

    Returns:
        Mapping with per-row matching distances ``mm_dist`` of shape ``[N]``, scalar
        ``R_summary`` values, and the per-row ``top_k_mat`` of shape ``[N, 3]``.
    """
    mm = np.asarray(
        calculate_matching_score(text_emb, motion_emb, sum_all=False), dtype=np.float64
    )
    if str(retrieval_scope) == "global":
        r_summary, top_k_mat = summarize_r_precision(text_emb, motion_emb)
    else:
        r_summary, top_k_mat = summarize_r_precision_batchwise(
            rows, text_emb, motion_emb, batch_size=batch_size, batch_seed=int(batch_seed)
        )
    return {"mm_dist": mm, "R_summary": r_summary, "top_k_mat": top_k_mat}


def compute_fid(motion_emb_gen: np.ndarray, motion_emb_gt: np.ndarray) -> float:
    """Compute Fréchet distance between generated and ground-truth motion embeddings.

    Args:
        motion_emb_gen: Generated motion embeddings of shape ``[N_gen, D]``.
        motion_emb_gt: Ground-truth motion embeddings of shape ``[N_gt, D]``.

    Returns:
        Scalar Fréchet distance between fitted Gaussian activation distributions.
    """
    mu_gen, cov_gen = calculate_activation_statistics(motion_emb_gen)
    mu_gt, cov_gt = calculate_activation_statistics(motion_emb_gt)
    return float(calculate_frechet_distance(mu_gen, cov_gen, mu_gt, cov_gt))


def make_json_serializable(x: Any) -> Any:
    """Recursively convert NumPy containers/scalars into JSON-compatible values.

    Args:
        x: Arbitrarily nested mapping, list/tuple, NumPy array/scalar, or value already
            accepted by the JSON encoder.

    Returns:
        Equivalent structure using string mapping keys, Python scalars, and lists.
    """
    if isinstance(x, dict):
        return {str(k): make_json_serializable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [make_json_serializable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x
