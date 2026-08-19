"""
evalutil/eval_event_cache_mm_dist_textcond_batch.py
Batch-building utilities for R-Precision evaluation.
"""
from __future__ import annotations
import random
from typing import List, Optional


def build_randomized_identity_batches(
    identity_keys: List[str],
    batch_size: int = 32,
    seed: int = 3407,
    extra_unique_keys: Optional[List[str]] = None,
) -> List[List[int]]:
    """
    Partition indices into batches of `batch_size` such that within each
    batch, `identity_keys[i]` are unique (each identity appears at most once).
    If `extra_unique_keys` is provided, those are also deduplicated within batches.

    Returns list of index-lists (batches). Indices not placed in full batches
    are dropped to avoid partial-batch bias in R@ computation.
    """
    rng = random.Random(seed)
    n = len(identity_keys)
    indices = list(range(n))
    rng.shuffle(indices)

    batches: List[List[int]] = []
    current_batch: List[int] = []
    seen_ids: set = set()
    seen_extra: set = set()

    for idx in indices:
        ik = identity_keys[idx]
        ek = extra_unique_keys[idx] if extra_unique_keys else None
        # Skip if already seen in current batch
        if ik in seen_ids:
            continue
        if ek is not None and ek in seen_extra:
            continue
        current_batch.append(idx)
        seen_ids.add(ik)
        if ek is not None:
            seen_extra.add(ek)
        if len(current_batch) == batch_size:
            batches.append(current_batch)
            current_batch = []
            seen_ids = set()
            seen_extra = set()

    # Drop the last partial batch for clean R@ statistics
    return batches
