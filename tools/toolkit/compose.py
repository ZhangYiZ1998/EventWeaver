"""Composition primitives: chaining clips and blending body-part channels.

Everything here works on already-generated ``rotroot135`` clips. No diffusion
model is involved, which is what makes these operations cheap enough to iterate
on when assembling a figure.

Reuse, not reimplementation
---------------------------
Body-part channel ownership is defined once in the inference pipeline
(``motionlab/infer_custom138_freetext_chain.py``). The parallel-blend and
channel-index helpers are imported from there instead of being copied, so the
composition tools and the real chain inference cannot drift apart.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .convert import ROOT_END, ROOT_START, ROT6D_END

PART_NAMES = ("spine", "lhand", "rhand", "lower")


def part_channels(part: str) -> list[int]:
    """Return the rot6d channel indices owned by one body part.

    Args:
        part: One of ``spine``, ``lhand``, ``rhand``, ``lower``.

    Returns:
        Channel indices in ``[0,132)``, six per owned joint.

    Raises:
        KeyError: If ``part`` is not a known part name.
    """
    from infer_custom138_freetext_chain import _part4_channels  # noqa: PLC0415

    return _part4_channels(part)


def blend_by_part_ownership(entries: Sequence[tuple[dict[str, Any], np.ndarray]]) -> np.ndarray:
    """Blend several clips into one by body-part ownership.

    The clip that claims ``lower`` is the locomotion base: it supplies spine,
    lower body, root and every channel no other clip claims. Every other clip
    contributes only the channels of the parts it lists. If no clip claims
    ``lower``, the first entry becomes the base.

    Args:
        entries: ``(plan, clip)`` pairs, where ``plan`` has an ``active_parts``
            list and ``clip`` is a float array ``[T,135]``.

    Returns:
        Float32 blended array ``[T,135]``.
    """
    import torch

    from infer_custom138_freetext_chain import _blend_parallel_features  # noqa: PLC0415

    tensor_entries = [
        (plan, torch.as_tensor(np.asarray(clip, dtype=np.float32)).float())
        for plan, clip in entries
    ]
    blended = _blend_parallel_features(list(tensor_entries))
    return blended.detach().cpu().numpy().astype(np.float32)


def concat_tail_aligned(clip_a: np.ndarray, clip_b: np.ndarray, boundary_frames: int) -> np.ndarray:
    """Tail-align two independent clips and concatenate every frame.

    The second clip's root trajectory is translated so it starts where the first
    ends, then a linearly decaying rot6d correction removes the rotation jump
    over the first ``boundary_frames`` frames of the second clip. Facing
    direction is deliberately not rotated.

    No frame is dropped: the clips were generated independently and share no
    prefix, so the seam is at exactly ``len(clip_a)``.

    Args:
        clip_a: Float array ``[Ta,135]`` placed first.
        clip_b: Float array ``[Tb,135]`` placed second.
        boundary_frames: Frames receiving the decaying correction. Values of one
            or less disable rotation smoothing.

    Returns:
        Float32 array ``[Ta+Tb,135]``, root-continuous at frame ``Ta``.
    """
    a = np.asarray(clip_a, dtype=np.float32)
    b = np.asarray(clip_b, dtype=np.float32)
    ta = a.shape[0]

    offset = a[-1, ROOT_START:ROOT_END] - b[0, ROOT_START:ROOT_END]
    b_shifted = b.copy()
    b_shifted[:, ROOT_START:ROOT_END] += offset

    combined = np.concatenate([a, b_shifted], axis=0)

    window = int(boundary_frames)
    if window > 1 and ta < combined.shape[0]:
        delta = combined[ta - 1, :ROT6D_END] - combined[ta, :ROT6D_END]
        n = min(window, combined.shape[0] - ta)
        weights = np.linspace(1.0, 1.0 / window, n, dtype=np.float32)
        combined[ta: ta + n, :ROT6D_END] += delta[None, :] * weights[:, None]

    return combined.astype(np.float32)


def blend_timed_channels(
    base: np.ndarray,
    overlay: np.ndarray,
    part: str,
    start_frame: int,
    end_frame: int,
) -> tuple[np.ndarray, int, int]:
    """Overwrite one body part's channels inside a half-open frame window.

    The overlay clip is read from its own frame zero, so frame ``start_frame``
    of the result shows the overlay's first frame. The copy length is clamped to
    the shortest of the window, the overlay and the remaining base.

    Args:
        base: Float array ``[T,135]`` that supplies every other channel.
        overlay: Float array ``[T2,135]`` supplying the part channels.
        part: Body part whose channels are replaced.
        start_frame: First replaced frame, inclusive.
        end_frame: First frame after the window, exclusive.

    Returns:
        ``(blended, effective_start, effective_end)`` with a float32 array
        ``[T,135]`` and the half-open bounds that were actually written.
    """
    b = np.asarray(base, dtype=np.float32).copy()
    o = np.asarray(overlay, dtype=np.float32)
    channels = part_channels(part)
    start = max(0, int(start_frame))
    n_copy = min(int(end_frame) - start, o.shape[0], b.shape[0] - start)
    n_copy = max(0, n_copy)
    end = start + n_copy
    for ch in channels:
        b[start:end, ch] = o[:n_copy, ch]
    return b, start, end


def seconds_to_frames(seconds: float, fps: int) -> int:
    """Convert a time in seconds to a frame index at ``fps``, rounding to nearest."""
    return int(round(float(seconds) * int(fps)))
