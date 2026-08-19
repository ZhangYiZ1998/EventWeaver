"""Load event clips and convert motion/evaluator representations.

The evaluation package uses motion16 arrays ``[T, 22, 16]``, normalized CUSTOM138
features ``[T, 138]``, and generated rotroot135 arrays ``[T, 135]``. This module is
the format boundary between those representations and also defines the NPZ contract
for cached text/motion embeddings.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


# External dependencies become importable after the entry point configures sys.path.
def _lazy_imports():
    from common.datautil import align_start, split_motion
    from common.rotation_conversions import rotation_6d_to_matrix
    from data.datasetutil import MotionNormalizer
    from models.smpl_joint import SMPLJoint
    return align_start, split_motion, rotation_6d_to_matrix, MotionNormalizer, SMPLJoint


# Event segment conversion kept local so the package remains self-contained.
def event_seg_to_frame_bounds(seg: Sequence[int], seg_scale: int = 1) -> Tuple[int, int]:
    """Scale stored event-segment endpoints for the current crop consumers.

    Args:
        seg: Two-element ``(start, end)`` event segment.
        seg_scale: Integer frame-scale multiplier. Defaults to 1.

    Returns:
        ``(start, end)`` integers. Start is clamped to zero and end is forced to be at
        least ``start + 1``; current consumers use end as a Python-exclusive bound.

    Notes:
        Event-cache construction helpers model the stored end as inclusive, whereas
        this function does not add one before consumers slice ``motion[start:end]``.
        The discrepancy is preserved for compatibility with existing evaluator caches.
    """
    start = max(int(seg[0]) * int(seg_scale), 0)
    end   = max(int(seg[1]) * int(seg_scale), start + 1)
    return start, end


# Process-wide SMPL model cache; model construction is expensive.
_DEFAULT_SMPL: Any = None

def get_default_smpl(smpl_path: Optional[str] = None) -> Any:
    """Return the process-cached SMPLJoint instance used for forward kinematics.

    Args:
        smpl_path: Optional SMPL-X neutral model file. When omitted, the package's
            conventional ``models/SMPLX_NEUTRAL.npz`` location is used.

    Returns:
        A cached ``SMPLJoint`` instance. After the first call, later ``smpl_path``
        values do not replace the cached model.
    """
    global _DEFAULT_SMPL
    if _DEFAULT_SMPL is None:
        _, _, _, _, SMPLJoint = _lazy_imports()
        if smpl_path is None:
            smpl_path = str((Path(__file__).resolve().parents[2] / "models" / "SMPLX_NEUTRAL.npz").resolve())
        _DEFAULT_SMPL = SMPLJoint(smpl_path)
    return _DEFAULT_SMPL


def _extract_aligned_joint_xz_and_vel(
    root_rot6d: torch.Tensor,
    joints_xyz: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Express root-relative joint XZ positions and velocities in heading coordinates.

    Args:
        root_rot6d: Root rotations of shape ``[..., T, 6]`` or ``[T, 6]``.
        joints_xyz: Joint positions of shape ``[..., T, J, 3]`` or ``[T, J, 3]``.

    Returns:
        ``(aligned_xz, aligned_xz_velocity)`` tensors of shape ``[..., T, J, 2]``.
        Velocity is a one-frame backward difference; its first frame is zero.
    """
    _, _, rotation_6d_to_matrix, _, _ = _lazy_imports()

    rotation_mats = rotation_6d_to_matrix(root_rot6d)
    xznorm = torch.norm(rotation_mats[..., [0, 2], 2], dim=-1)
    target_z = torch.stack([torch.zeros_like(xznorm), rotation_mats[..., 1, 2], xznorm], dim=-1)
    target_z = F.normalize(target_z, dim=-1, eps=1e-8)
    target_x = torch.zeros_like(target_z)
    target_x[..., 0] = 1.0
    target_y = torch.cross(target_z, target_x, dim=-1)
    target_y = F.normalize(target_y, dim=-1, eps=1e-8)

    flip_mask = target_y[..., 1] < 0
    if flip_mask.any():
        target_y = target_y.clone()
        target_z = target_z.clone()
        target_y[flip_mask] = -target_y[flip_mask]
        target_z[flip_mask] = -target_z[flip_mask]

    target_rot = torch.stack([target_x, target_y, target_z], dim=-1)
    align_rot = torch.matmul(target_rot, rotation_mats.transpose(-1, -2))

    rel_xyz = joints_xyz - joints_xyz[..., 0:1, :]
    aligned_rel_xyz = torch.einsum('...ij,...kj->...ki', align_rot, rel_xyz)
    aligned_joint_xz = aligned_rel_xyz[..., [0, 2]]

    aligned_joint_xz_vel = torch.zeros_like(aligned_joint_xz)
    td = aligned_joint_xz.dim() - 3
    if aligned_joint_xz.shape[td] > 1:
        sa = [slice(None)] * aligned_joint_xz.dim()
        sb = [slice(None)] * aligned_joint_xz.dim()
        sd = [slice(None)] * aligned_joint_xz.dim()
        sa[td] = slice(1, None); sb[td] = slice(None, -1); sd[td] = slice(1, None)
        aligned_joint_xz_vel[tuple(sd)] = aligned_joint_xz[tuple(sa)] - aligned_joint_xz[tuple(sb)]

    return aligned_joint_xz, aligned_joint_xz_vel


def motion18_to_motion16(motion18: torch.Tensor) -> torch.Tensor:
    """Convert joint motion features to the evaluator's 16-channel layout.

    Args:
        motion18: Tensor of shape ``[T, J, D]`` with ``D >= 12``. Channels 0:3 are
            joint positions, 3:6 velocities, and 6:12 rot6d rotations.

    Returns:
        Tensor of shape ``[T, J, 16]`` containing the original position, velocity,
        and rot6d channels plus root-relative heading-aligned joint XZ position and
        one-frame XZ velocity.

    Raises:
        ValueError: If the input is not rank 3 or has fewer than 12 channels.
    """
    if motion18.ndim != 3 or motion18.shape[-1] < 12:
        raise ValueError(f'Expected (T,J,D>=12), got {tuple(motion18.shape)}')
    pos   = motion18[..., 0:3]
    vel   = motion18[..., 3:6]
    rot6d = motion18[..., 6:12]
    aligned_rel_xz, aligned_rel_xz_vel = _extract_aligned_joint_xz_and_vel(rot6d[:, 0], pos)
    return torch.cat([pos, vel, rot6d, aligned_rel_xz, aligned_rel_xz_vel], dim=-1)


def motion135_to_motion16(
    motion135: np.ndarray,
    *,
    smpl_model: Any = None,
    smpl_path: Optional[str] = None,
) -> np.ndarray:
    """Convert generated rotroot135 motion into evaluator motion16 features.

    Args:
        motion135: Float-like array of shape ``[T, 135]`` with 132 joint rot6d
            channels followed by the 3D root position.
        smpl_model: Optional preloaded ``SMPLJoint`` instance.
        smpl_path: SMPL-X neutral model path used only when ``smpl_model`` is absent.

    Returns:
        Float32 array of shape ``[T, 22, 16]``. Per-joint channels are XYZ position,
        XYZ velocity, rot6d, heading-aligned root-relative XZ, and its velocity.

    Raises:
        ValueError: If ``motion135`` does not have shape ``[T, 135]``.
    """
    align_start_fn, split_motion_fn, _, _, _ = _lazy_imports()

    motion135 = np.asarray(motion135, dtype=np.float32)
    if motion135.ndim != 2 or motion135.shape[1] != 135:
        raise ValueError(f'Expected (T,135), got {motion135.shape}')

    full_rot6d = motion135[:, :22 * 6].reshape(motion135.shape[0], 22, 6)
    root_pos   = motion135[:, 22 * 6: 22 * 6 + 3]

    sm = smpl_model if smpl_model is not None else get_default_smpl(smpl_path)
    motion12 = split_motion_fn(
        torch.from_numpy(root_pos).float().unsqueeze(0),
        torch.from_numpy(full_rot6d).float().unsqueeze(0),
        sm, 22,
    ).squeeze(0)
    motion16 = motion18_to_motion16(motion12).cpu().numpy().astype(np.float32)
    return motion16


def load_motion_crop(
    name: str,
    seg: Sequence[int],
    motion_root: Path,
    *,
    apply_align: bool = False,
) -> np.ndarray:
    """Load one motion16 file and crop it to an event segment.

    Args:
        name: Motion filename stem, for example ``"000001"``.
        seg: Two stored frame endpoints passed through
            :func:`event_seg_to_frame_bounds`; current behavior uses the returned end
            as a Python-exclusive slice bound after clipping to the stored sequence.
        motion_root: Directory containing ``<name>.npy`` motion arrays.
        apply_align: Whether to apply :func:`apply_align_start` to the crop.

    Returns:
        Float32 copy of shape ``[T_crop, 22, 16]``.

    Raises:
        FileNotFoundError: If ``<motion_root>/<name>.npy`` is absent.
        ValueError: If the stored array is not at least ``[T, 22, 16]``.
    """
    motion_path = Path(motion_root) / f'{name}.npy'
    if not motion_path.is_file():
        raise FileNotFoundError(f'Missing motion file: {motion_path}')
    motion = np.load(motion_path).astype(np.float32)
    if motion.ndim != 3 or motion.shape[1] < 22 or motion.shape[2] < 16:
        raise ValueError(f'Expected (T,>=22,>=16), got {motion.shape} for {motion_path}')
    start, end = event_seg_to_frame_bounds(seg, seg_scale=1)
    t_all = int(motion.shape[0])
    start = min(max(start, 0), max(t_all - 1, 0))
    end   = min(max(end, start + 1), t_all)
    crop  = motion[start:end, :22, :16].copy()
    if apply_align:
        crop = apply_align_start(crop)
    return crop


def apply_align_start(motion16: np.ndarray) -> np.ndarray:
    """Re-anchor a motion16 clip to its first-frame root pose and position.

    Args:
        motion16: Float-like array of shape ``[T, J, 16]``.

    Returns:
        Float32 array of shape ``[T, J, 16]``. All rot6d channels are rotated by the
        start alignment and the root XYZ position is re-anchored; other stored
        position/velocity channels retain the behavior of the shared aligner.
    """
    align_start_fn, _, _, _, _ = _lazy_imports()
    t = torch.from_numpy(np.asarray(motion16, dtype=np.float32)).float().unsqueeze(0)
    rot6d_a, root_pos_a = align_start_fn(t[..., 6:12], t[..., 0, 0:3])
    t[..., 6:12]    = rot6d_a
    t[..., 0, 0:3]  = root_pos_a
    return t.squeeze(0).cpu().numpy().astype(np.float32)


def motion16_to_feat138(motion16: np.ndarray, normalizer: Any) -> np.ndarray:
    """Normalize motion16 and pack the evaluator's CUSTOM138 feature vector.

    Args:
        motion16: Float-like array of shape ``[T, >=22, >=16]``.
        normalizer: ``MotionNormalizer`` with ``motion_mean`` and ``motion_std`` set.

    Returns:
        Float32 array of shape ``[T, 138]``: normalized rot6d for 22 joints
        (channels 0:132), normalized root position (132:135), and normalized root
        velocity (135:138).
    """
    t  = torch.from_numpy(np.asarray(motion16[:, :22], dtype=np.float32)).float()
    tn = normalizer.forward(t)               # (T, 22, 16), normalized
    rot6d = tn[:, :, 6:12].reshape(tn.shape[0], 22 * 6)   # (T, 132)
    root  = tn[:, 0, :]                                    # (T, 16)
    return torch.cat([rot6d, root[:, 0:3], root[:, 3:6]], dim=-1).cpu().numpy().astype(np.float32)


def build_normalizer(mean_path: Path, std_path: Path) -> Any:
    """Build the evaluator MotionNormalizer from saved motion16 statistics.

    Args:
        mean_path: NumPy mean array of shape ``[J, 16]``; only the first 22 joints
            are used.
        std_path: NumPy standard-deviation array with the same layout. Magnitudes
            below ``1e-8`` are replaced with 1 to prevent division by zero.

    Returns:
        ``MotionNormalizer('human3d')`` with float32 mean/std tensors installed.
    """
    _, _, _, MotionNormalizer, _ = _lazy_imports()
    n    = MotionNormalizer('human3d')
    mean = np.load(mean_path).astype(np.float32)[:22]
    std  = np.load(std_path).astype(np.float32)[:22]
    std  = np.where(np.abs(std) < 1e-8, 1.0, std)
    n.motion_mean = torch.from_numpy(mean).float()
    n.motion_std  = torch.from_numpy(std).float()
    return n


# Embedding-cache I/O shared by GT construction and generated-run evaluation.
def save_embedding_dataset(
    out_path: Path,
    *,
    metadata: Dict[str, Any],
    rows: Sequence[Mapping[str, Any]],
    text_emb: np.ndarray,
    motion_emb: np.ndarray,
) -> Path:
    """Write a text/motion embedding cache in the evaluator NPZ contract.

    Args:
        out_path: Destination NPZ; parent directories are created automatically.
        metadata: JSON-serializable evaluator/checkpoint/feature metadata.
        rows: ``N`` event metadata records. The persisted subset includes identity,
            text, segment, source-line, and frame-length fields.
        text_emb: Text embeddings of shape ``[N, D]``.
        motion_emb: Motion embeddings of shape ``[N, D]``.

    Returns:
        Absolute destination path.

    Notes:
        The NPZ stores float32 ``text_emb`` and ``motion_emb`` arrays plus scalar
        object arrays ``metadata_json`` and ``rows_json`` containing JSON strings.
    """
    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    row_payloads = [
        {
            'uid':                str(r.get('uid', '')),
            'verb':               str(r.get('verb', '')),
            'key':                str(r.get('key', '')),
            'name':               str(r.get('name', '')),
            'caption':            str(r.get('caption', '')),
            'event_text':         str(r.get('event_text', '')),
            'seg':                list(r.get('seg', [0, 0])),
            'source_line_idx':    int(r.get('source_line_idx', -1)),
            'event_length_frames':int(r.get('length', r.get('event_length_frames', 0))),
        }
        for r in rows
    ]
    np.savez_compressed(
        out_path,
        text_emb=np.asarray(text_emb, dtype=np.float32),
        motion_emb=np.asarray(motion_emb, dtype=np.float32),
        metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False), dtype=object),
        rows_json=np.asarray(json.dumps(row_payloads, ensure_ascii=False), dtype=object),
    )
    return out_path


def load_embedding_dataset(
    npz_path: Path,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], np.ndarray, np.ndarray]:
    """Read an embedding cache written by :func:`save_embedding_dataset`.

    Args:
        npz_path: Embedding-cache NPZ path. Pickle loading is enabled because its JSON
            strings are stored as scalar object arrays.

    Returns:
        ``(metadata, rows, text_emb, motion_emb)`` where embeddings are float32 arrays
        of shape ``[N, D]`` and ``rows`` has one metadata mapping per row.
    """
    payload    = np.load(npz_path, allow_pickle=True)
    metadata   = json.loads(str(payload['metadata_json'].item()))
    rows       = json.loads(str(payload['rows_json'].item()))
    text_emb   = np.asarray(payload['text_emb'],   dtype=np.float32)
    motion_emb = np.asarray(payload['motion_emb'], dtype=np.float32)
    return metadata, rows, text_emb, motion_emb
