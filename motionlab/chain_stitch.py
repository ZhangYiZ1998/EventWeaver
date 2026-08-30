"""Seam-aware assembly of per-event clips into one rotroot135 sequence.

Why this module exists
----------------------
The original assembly (``_assemble_chain_features_138d`` in
``infer_custom138_event_chain.py``) offsets only the root position channels and
leaves the rotation channels untouched, so nothing aligns the heading of a new
event to the end of the previous one and nothing blends the two sides of a seam.
Measured on a real 3-event chain, that leaves a heading pop of 3.65 deg / 6.63 deg
at the two seams, against a non-seam 99.9th percentile of 2.29 deg.

The routines here are the ones validated on the edit-stitching path. Three
properties matter and each is a deliberate choice, not an implementation detail:

1. **Alignment touches the ground plane only** - heading (rotation about Y) plus
   the X and Z translation channels. Pitch, roll and height are never forced.
   Rigidly matching pitch or roll tilts everything downstream of the seam and
   breaks the ground contact of the following context.
2. **Rotations are left-multiplied and written back as rows.** ``rot6d`` stores
   the first two *rows* of the rotation matrix (see ``rot6d_to_rotmat``), so a
   world-frame rotation M composes as ``M @ R`` and must be written back to rows.
3. **Seams are blended on both sides** with a raised-cosine ramp, each side
   taking half of the discontinuity, and the 6D block is re-orthonormalised
   afterwards because a linear blend of two valid 6D frames is not itself valid.
   Height gets its own, usually longer, window: a vertical step reads as the
   character sinking or hopping and needs a gentler ramp than a pose change.

Everything is pure NumPy on ``[T,135]`` arrays in denormalised space, with no
module-level state, so the same code can back both inference and visualisation.
"""
from __future__ import annotations

import numpy as np

ROT6D_END = 132
ROOT_X, ROOT_Y, ROOT_Z = 132, 133, 134


def rot6d_to_rotmat(d6: np.ndarray) -> np.ndarray:
    """Convert row-vector rot6d ``[...,6]`` to rotation matrices ``[...,3,3]``.

    Matches ``tools/toolkit/convert.rot6d_to_rotmat``: the two input vectors are
    Gram-Schmidt orthonormalised and stacked as **rows** (``axis=-2``).
    """
    a1, a2 = d6[..., :3], d6[..., 3:]
    n1 = np.linalg.norm(a1, axis=-1, keepdims=True)
    b1 = a1 / np.where(n1 > 1e-8, n1, 1.0)
    b2_ = a2 - (b1 * a2).sum(-1, keepdims=True) * b1
    n2 = np.linalg.norm(b2_, axis=-1, keepdims=True)
    b2 = b2_ / np.where(n2 > 1e-8, n2, 1.0)
    return np.stack([b1, b2, np.cross(b1, b2, axis=-1)], axis=-2)


def renorm6d(block: np.ndarray) -> np.ndarray:
    """Re-orthonormalise a ``[...,132]`` 6D block after linear blending."""
    shape = block.shape
    d6 = block.reshape(*shape[:-1], shape[-1] // 6, 6)
    rot = rot6d_to_rotmat(d6)
    out = np.concatenate([rot[..., 0, :], rot[..., 1, :]], axis=-1)
    return out.reshape(shape).astype(block.dtype)


def yaw_of(frame135: np.ndarray) -> float:
    """Heading of the root in radians, from the world-forward column."""
    rot = rot6d_to_rotmat(np.asarray(frame135[:6], dtype=np.float32).reshape(1, 6)).squeeze()
    return float(np.arctan2(rot[0, 2], rot[2, 2]))


def apply_yaw(seg: np.ndarray, yaw: float) -> np.ndarray:
    """Rotate a whole clip about the world Y axis by ``yaw`` radians.

    Only the root rotation and the X/Z translation change; every other joint is
    parent-relative and therefore already carried along by the root.
    """
    seg = seg.copy()
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    m = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
    x, z = seg[:, ROOT_X].copy(), seg[:, ROOT_Z].copy()
    seg[:, ROOT_X] = c * x + s * z
    seg[:, ROOT_Z] = -s * x + c * z
    rot_new = m @ rot6d_to_rotmat(seg[:, :6])          # left-multiply: world frame
    seg[:, :3] = rot_new[:, 0, :]                      # write back ROWS
    seg[:, 3:6] = rot_new[:, 1, :]
    return seg


def align_by_frame(seg: np.ndarray, anchor_idx: int, target_pos, target_yaw: float) -> np.ndarray:
    """Place ``seg[anchor_idx]`` at ``target_pos`` facing ``target_yaw``.

    Height (channel 133), pitch and roll are left exactly as generated; only the
    heading and the two ground-plane translation channels move.
    """
    seg = seg.copy()
    a = int(np.clip(anchor_idx, 0, seg.shape[0] - 1))
    cur_yaw = yaw_of(seg[a])
    cur_x, cur_z = float(seg[a, ROOT_X]), float(seg[a, ROOT_Z])
    seg[:, ROOT_X] -= cur_x
    seg[:, ROOT_Z] -= cur_z
    seg = apply_yaw(seg, target_yaw - cur_yaw)
    seg[:, ROOT_X] += float(target_pos[0])
    seg[:, ROOT_Z] += float(target_pos[2])
    return seg


def smooth_seams(seq: np.ndarray, seams, window: int, height_window: int = 0) -> np.ndarray:
    """Blend the two sides of every seam with a raised-cosine ramp.

    ``window`` and ``height_window`` are half-widths in frames: each side of the
    seam absorbs half of the discontinuity over that many frames. Pose (the 6D
    block) and height are handled separately because they need different ramps.
    """
    if (window <= 0 and height_window <= 0) or len(seq) < 2:
        return seq
    out = seq.copy()
    n = len(out)
    for s in seams:
        s = int(s)
        if s <= 0 or s >= n:
            continue
        if height_window > 0:
            dy = float(out[s - 1, ROOT_Y] - out[s, ROOT_Y])
            if abs(dy) > 1e-6:
                for d in range(height_window):
                    w = 0.5 * (1.0 + np.cos(np.pi * (d + 0.5) / float(height_window)))
                    if s - 1 - d >= 0:
                        out[s - 1 - d, ROOT_Y] -= 0.5 * w * dy
                    if s + d < n:
                        out[s + d, ROOT_Y] += 0.5 * w * dy
        if window <= 0:
            continue
        delta = out[s - 1, :ROT6D_END] - out[s, :ROT6D_END]
        if not np.any(np.abs(delta) > 1e-9):
            continue
        touched: set[int] = set()
        for d in range(window):
            w = 0.5 * (1.0 + np.cos(np.pi * (d + 0.5) / float(window)))
            i, j = s - 1 - d, s + d
            if i >= 0:
                out[i, :ROT6D_END] -= 0.5 * w * delta
                touched.add(i)
            if j < n:
                out[j, :ROT6D_END] += 0.5 * w * delta
                touched.add(j)
        idx = sorted(touched)
        out[idx, :ROT6D_END] = renorm6d(out[idx, :ROT6D_END])
    return out


def stitch_events(
    segments,
    source_lengths,
    seam_window: int = 6,
    height_window: int = 14,
):
    """Assemble denormalised per-event clips into one ``[T,135]`` sequence.

    Each event beyond the first carries ``source_length`` prefix frames copied
    from the previous event's tail. Those frames are the overlap: the segment is
    aligned so that its **last prefix frame** lands on the running sequence's
    final frame, and only the frames after the prefix are appended. Aligning on
    the first kept frame instead would advance the motion by one frame at every
    seam.

    Args:
        segments: Per-event arrays shaped ``[T_k,135]``, denormalised.
        source_lengths: Prefix length of each event; the first entry is ignored.
        seam_window: Half-width in frames of the pose blend. 0 disables it.
        height_window: Half-width in frames of the height blend. 0 disables it.

    Returns:
        ``(sequence, seams)`` - the assembled ``[T,135]`` float32 array and the
        frame index of the first appended frame of every event after the first.
    """
    parts: list[np.ndarray] = []
    seams: list[int] = []
    total = 0
    for k, seg in enumerate(segments):
        seg = np.asarray(seg, dtype=np.float32)
        src = int(source_lengths[k]) if k < len(source_lengths) else 0
        if k == 0:
            parts.append(seg)
            total += seg.shape[0]
            continue
        prev_last = parts[-1][-1]
        seg = align_by_frame(seg, max(src - 1, 0), prev_last[[ROOT_X, ROOT_Y, ROOT_Z]], yaw_of(prev_last))
        new = seg[src:]
        if new.shape[0] == 0:
            continue
        seams.append(total)
        parts.append(new)
        total += new.shape[0]
    if not parts:
        return np.zeros((0, 135), dtype=np.float32), []
    seq = np.concatenate(parts, axis=0).astype(np.float32)
    seq = smooth_seams(seq, seams, seam_window, height_window)
    return seq, seams
