"""
evalutil/eval_event_metrics_standardized.py
Standardized metric computation utilities for eval_ab_chain_event138.py.

evaluate_split signature:
  evaluate_split(rows, text_emb, motion_emb, *, batch_size, retrieval_scope, batch_seed)
  → {"mm_dist": np.ndarray(N,), "top_k_mat": np.ndarray(N, 3)}

retrieval_scope:
  "batch"  – R@ computed within random batches of batch_size (CLIP-eval style)
  "global" – R@ computed over all N samples at once
"""
from __future__ import annotations
from typing import Any, Dict, List, Optional

import numpy as np

from evalutil.metrics import (
    calculate_activation_statistics,
    calculate_frechet_distance,
    calculate_R_precision,
    calculate_matching_score,
    euclidean_distance_matrix,
)


def compute_fid(gen_emb: np.ndarray, gt_emb: np.ndarray) -> float:
    """Compute evaluator-space FID between generated and reference motions.

    Args:
        gen_emb: Generated motion embeddings with shape ``(N_gen, D)``.
        gt_emb: Ground-truth motion embeddings with shape ``(N_gt, D)``.

    Returns:
        Non-negative Fréchet distance between Gaussian fits to the two sets.
        The activation-statistics helper applies the protocol's fixed embedding
        scale of 6 before fitting each Gaussian.
    """
    mu_gen, cov_gen = calculate_activation_statistics(gen_emb)
    mu_gt,  cov_gt  = calculate_activation_statistics(gt_emb)
    return float(max(calculate_frechet_distance(mu_gen, cov_gen, mu_gt, cov_gt), 0.0))


def _r_precision_global(text_emb: np.ndarray, motion_emb: np.ndarray) -> np.ndarray:
    """Compute cumulative text-to-motion R@1/2/3 over the full candidate set.

    Row ``i`` treats ``text_emb[i]`` as the query and ``motion_emb[i]`` as its
    correct match. If fewer than three candidates exist, unavailable R@K
    columns are retained as zeros for compatibility rather than copied from
    the largest available K.
    """
    N = len(text_emb)
    top_k = min(3, N)
    mat = np.asarray(calculate_R_precision(text_emb, motion_emb, top_k=top_k, sum_all=False),
                     dtype=np.float32)
    if top_k < 3:
        mat = np.concatenate([mat, np.zeros((N, 3 - top_k), dtype=np.float32)], axis=1)
    return mat


def _r_precision_batch(
    text_emb: np.ndarray,
    motion_emb: np.ndarray,
    batch_size: int,
    seed: int,
) -> np.ndarray:
    """Compute cumulative text-to-motion R@1/2/3 in seeded random batches.

    Full batches contain ``batch_size`` paired rows from a seeded permutation.
    A final partial batch is ranked only against itself. This helper does not
    inspect row metadata, so callers that require unique identities or unique
    text within a batch receive no such guarantee from this helper.

    Returns:
        A float32 array of shape ``(N, 3)`` containing cumulative binary hits.
        For a tail with fewer than three candidates, unavailable columns are
        zero-padded; for example, a correct one-item tail yields ``[1, 0, 0]``.
    """
    N = len(text_emb)
    top_k_mat = np.zeros((N, 3), dtype=np.float32)
    covered = np.zeros(N, dtype=bool)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)

    for start in range(0, N - batch_size + 1, batch_size):
        batch_idx = perm[start:start + batch_size]
        t_b = text_emb[batch_idx]    # (B, D)
        m_b = motion_emb[batch_idx]  # (B, D)
        top_k = min(3, len(batch_idx))
        hits = np.asarray(
            calculate_R_precision(t_b, m_b, top_k=top_k, sum_all=False),
            dtype=np.float32,
        )  # (B, top_k)
        if top_k < 3:
            hits = np.concatenate([hits, np.zeros((len(batch_idx), 3 - top_k), dtype=np.float32)], axis=1)
        top_k_mat[batch_idx] = hits
        covered[batch_idx] = True

    # Fallback for leftover items (partial last batch)
    leftover = np.where(~covered)[0]
    if len(leftover) > 0:
        gl = _r_precision_global(text_emb[leftover], motion_emb[leftover])
        top_k_mat[leftover] = gl

    return top_k_mat


def evaluate_split(
    rows: List[Dict[str, Any]],
    text_emb: np.ndarray,
    motion_emb: np.ndarray,
    *,
    batch_size: int = 32,
    retrieval_scope: str = "batch",
    batch_seed: int = 3407,
) -> Dict[str, Any]:
    """Compute matching distance and cumulative text-to-motion retrieval hits.

    Args:
        rows: Metadata records corresponding to the embedding rows. They are
            accepted for interface compatibility but are not used to enforce
            within-batch identity or text uniqueness in this implementation.
        text_emb: Text-query embeddings with shape ``(N, D)``.
        motion_emb: Paired motion-candidate embeddings with shape ``(N, D)``.
        batch_size: Candidate-pool size for batch retrieval. If ``N`` is no
            larger than this value, the full set is ranked globally.
        retrieval_scope: ``"global"`` ranks every text against all motions;
            any other value follows the legacy seeded-batch path.
        batch_seed: Seed used to permute rows for batch retrieval.

    Returns:
        A dictionary with ``mm_dist`` (float32 ``(N,)`` paired Euclidean
        distances, also called MMDist) and ``top_k_mat`` (float32 ``(N, 3)``
        cumulative R@1/R@2/R@3 binary hits).

    Raises:
        AssertionError: If the text and motion embedding shapes are
            incompatible, as checked by the low-level metric functions.
    """
    text_emb   = np.asarray(text_emb,   dtype=np.float32)
    motion_emb = np.asarray(motion_emb, dtype=np.float32)
    N = len(text_emb)

    mm_dist = np.asarray(calculate_matching_score(text_emb, motion_emb, sum_all=False),
                         dtype=np.float32)

    if retrieval_scope == "global" or N <= batch_size:
        top_k_mat = _r_precision_global(text_emb, motion_emb)
    else:
        top_k_mat = _r_precision_batch(text_emb, motion_emb, batch_size, batch_seed)

    return {
        "mm_dist":   mm_dist,
        "top_k_mat": top_k_mat,
    }


def make_json_serializable(x: Any) -> Any:
    """Recursively convert NumPy containers and scalars to JSON-safe values."""
    if isinstance(x, dict):
        return {str(k): make_json_serializable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [make_json_serializable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x
