"""Motion-format conversions used by the qualitative tools.

Formats
-------
``rotroot135``
    ``float32[T,135]``. Columns ``0:132`` are 22 joints x local 6D rotation,
    columns ``132:135`` are the root translation in metres. This is the
    cross-model contract format and the only bank format the tools advertise.

``motion16``
    ``[T,22,16]`` raw ground-truth motion. Read, never produced here.

``motion12``
    ``[T,22,12]`` judge-facing representation. Supported as a **compatibility
    layer only**, for reading files that already exist; it is not an advertised
    input format. The conversion itself is not reimplemented here — it is taken
    from the evaluation package that owns it, so there is one implementation.

Two different joint reconstructions, deliberately kept apart
------------------------------------------------------------
``rotroot135_to_joints(..., backend="smpl_fk")``
    Runs real SMPL forward kinematics through the repository's ``SMPLJoint``
    model. This is what the offline renderers and the composition tools use,
    and it is the reason the composition scripts exist at all: the older
    ``motion135_to_motion16`` preview path leaves non-root XYZ channels
    unreconstructed.

``rotroot135_to_joints(..., backend="approx")``
    Pure-NumPy forward kinematics over a fixed 22-joint rest skeleton. This is
    the browser-side approximation used by the interactive review pages. It
    needs no SMPL body model and no torch device, which is exactly why it
    exists, but it is *not* interchangeable with the SMPL path.

Callers must pick a backend explicitly. Do not let one silently stand in for
the other.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

ROT6D_END = 132
ROOT_START = 132
ROOT_END = 135
NUM_JOINTS = 22

# Kinematic tree and rest pose of the 22-joint skeleton, used only by the
# "approx" backend. Values are in metres.
PARENTS_22 = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
REST_JOINTS_22 = np.array(
    [
        [0.00312, -0.35141, 0.01204], [0.06131, -0.44417, -0.01396],
        [-0.06014, -0.45532, -0.00921], [0.00036, -0.24152, -0.01558],
        [0.11601, -0.82292, -0.02336], [-0.10435, -0.81770, -0.02604],
        [0.00981, -0.10966, -0.02152], [0.07255, -1.22598, -0.05524],
        [-0.08894, -1.22842, -0.04623], [-0.00152, -0.05743, 0.00693],
        [0.11981, -1.28398, 0.06298], [-0.12775, -1.28676, 0.07282],
        [-0.01369, 0.10774, -0.02469], [0.04484, 0.02752, -0.00029],
        [-0.04922, 0.02691, -0.00647], [0.01110, 0.26819, -0.00395],
        [0.16408, 0.08524, -0.01576], [-0.15179, 0.08043, -0.01914],
        [0.41820, 0.01309, -0.05821], [-0.42294, 0.04394, -0.04561],
        [0.67019, 0.03631, -0.06069], [-0.67221, 0.03941, -0.06093],
    ],
    dtype=np.float32,
)


def split_rotroot135(rr135: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a rotroot135 array into root translations and local rotations.

    Args:
        rr135: Float-compatible array ``[T,135]``.

    Returns:
        ``(root_pos, rot6d)`` as float32 ``[T,3]`` in metres and ``[T,22,6]``.
    """
    a = np.asarray(rr135)
    if a.ndim != 2 or a.shape[-1] != ROOT_END:
        raise ValueError(f"Expected rotroot135 shape [T,135], got {a.shape}")
    root = a[:, ROOT_START:ROOT_END].astype(np.float32)
    rot = a[:, :ROT6D_END].reshape(a.shape[0], NUM_JOINTS, 6).astype(np.float32)
    return root, rot


def join_rotroot135(root_pos: np.ndarray, rot6d: np.ndarray) -> np.ndarray:
    """Inverse of :func:`split_rotroot135`. Returns float32 ``[T,135]``."""
    root = np.asarray(root_pos, dtype=np.float32)
    rot = np.asarray(rot6d, dtype=np.float32).reshape(len(root), ROT6D_END)
    return np.concatenate([rot, root], axis=1).astype(np.float32)


def motion_score(arr: np.ndarray) -> int:
    """Rank how likely an NPZ entry is to be the motion array.

    Returns a positive score for recognisable motion layouts and ``-1`` for
    anything else, so a bank can auto-select its main entry.
    """
    a = np.asarray(arr)
    if a.dtype == object:
        return -1
    if a.ndim == 2 and a.shape[-1] == 135:
        return 100
    if a.ndim == 3 and a.shape[-2:] == (22, 6):
        return 80
    if a.ndim == 3 and a.shape[-1] == 135:
        return 70
    return -1


def _extract_from_obj(obj: Any) -> tuple[np.ndarray, np.ndarray, str]:
    if isinstance(obj, dict):
        lower = {str(k).lower(): k for k in obj.keys()}
        if "full_rot6d" in lower and "root_pos" in lower:
            rot = np.asarray(obj[lower["full_rot6d"]], dtype=np.float32)
            root = np.asarray(obj[lower["root_pos"]], dtype=np.float32)
            return root, rot, "dict:root_pos+full_rot6d"
        if "rot6d" in lower and "root_pos" in lower:
            rot = np.asarray(obj[lower["rot6d"]], dtype=np.float32)
            root = np.asarray(obj[lower["root_pos"]], dtype=np.float32)
            return root, rot, "dict:root_pos+rot6d"
        for k, v in obj.items():
            try:
                return parse_motion_array(np.asarray(v), source=f"dict:{k}")
            except Exception:  # noqa: BLE001 - probing heterogeneous legacy dicts
                continue
    raise ValueError(f"Unsupported object entry type: {type(obj)}")


def parse_motion_array(arr: np.ndarray, source: str = "array") -> tuple[np.ndarray, np.ndarray, str]:
    """Normalize one supported motion array to the SMPL-X input contract.

    Args:
        arr: A rotroot135 array ``[T,135]`` or a local-rotation array
            ``[T,22,6]``; a leading singleton batch dimension is accepted.
            Scalar object arrays may hold dictionaries with ``root_pos`` plus
            ``full_rot6d`` or ``rot6d``.
        source: Human-readable label copied into the returned description.

    Returns:
        ``(root_pos, rot6d, source_description)`` with float32 ``[T,3]`` root
        positions in metres and float32 ``[T,22,6]`` rotations. Rotation-only
        input receives a zero root.
    """
    a = np.asarray(arr)
    if a.dtype == object:
        if a.shape == ():
            return _extract_from_obj(a.item())
        return _extract_from_obj(a.flat[0])
    if a.ndim == 3 and a.shape[0] == 1:
        a = a[0]
    if a.ndim == 2 and a.shape[-1] == ROOT_END:
        root, rot = split_rotroot135(a)
        return root, rot, f"{source}:T135"
    if a.ndim == 3 and a.shape[-2:] == (NUM_JOINTS, 6):
        root = np.zeros((a.shape[0], 3), dtype=np.float32)
        return root, a.astype(np.float32), f"{source}:rot6d_only_zero_root"
    raise ValueError(f"Unsupported motion array shape/dtype from {source}: shape={a.shape}, dtype={a.dtype}")


# --- "approx" backend: NumPy forward kinematics over a fixed rest skeleton ---


def rot6d_to_rotmat(d6: np.ndarray) -> np.ndarray:
    """Convert row-vector rot6d features ``[...,6]`` to matrices ``[...,3,3]``."""
    a1 = d6[..., :3]
    a2 = d6[..., 3:]
    n1 = np.linalg.norm(a1, axis=-1, keepdims=True)
    b1 = a1 / np.where(n1 > 1e-8, n1, 1.0)
    b2_ = a2 - (b1 * a2).sum(-1, keepdims=True) * b1
    n2 = np.linalg.norm(b2_, axis=-1, keepdims=True)
    b2 = b2_ / np.where(n2 > 1e-8, n2, 1.0)
    return np.stack([b1, b2, np.cross(b1, b2, axis=-1)], axis=-2)


def forward_kinematics_approx(rot_mats: np.ndarray, root_pos: np.ndarray) -> np.ndarray:
    """Recover world-space joints from the fixed 22-joint rest skeleton.

    Args:
        rot_mats: Float array shaped ``[T,22,3,3]``.
        root_pos: Float array shaped ``[T,3]`` in metres.

    Returns:
        Float32 joint positions shaped ``[T,22,3]`` in metres.
    """
    T, J = rot_mats.shape[:2]
    rj = REST_JOINTS_22
    lt = np.zeros((T, J, 4, 4), dtype=np.float32)
    lt[..., 3, 3] = 1.0
    lt[..., :3, :3] = rot_mats
    for j in range(J):
        p = PARENTS_22[j]
        lt[:, j, :3, 3] = rj[j] if p < 0 else rj[j] - rj[p]
    gt = lt.copy()
    for j in range(1, J):
        gt[:, j] = gt[:, PARENTS_22[j]] @ lt[:, j]
    joints = gt[..., :3, 3]
    joints -= joints[:, 0:1, :]
    joints += root_pos[:, None, :]
    return joints.astype(np.float32)


# --- "smpl_fk" backend: real SMPL forward kinematics -------------------------


def rotroot135_to_fk_joints(rr135: np.ndarray, smpl_model: Any) -> np.ndarray:
    """Recover global joints through SMPL forward kinematics.

    The FK output is made root-relative before the stored root trajectory is
    added, so the translation is applied exactly once.

    Args:
        rr135: Float-compatible array ``[T,135]``.
        smpl_model: A ``SMPLJoint`` instance from the repository model package.

    Returns:
        Float32 global joint coordinates shaped ``[T,22,3]``.
    """
    import torch

    from common.datautil import split_motion  # noqa: PLC0415 - needs sys.path bootstrap

    a = np.asarray(rr135, dtype=np.float32)
    T = int(a.shape[0])
    rot6d = torch.from_numpy(a[:, :ROT6D_END].reshape(T, NUM_JOINTS, 6)).float()
    root_pos = torch.from_numpy(a[:, ROOT_START:ROOT_END]).float()
    root_zero = torch.zeros(T, 3)
    joints = split_motion(root_zero.unsqueeze(0), rot6d.unsqueeze(0), smpl_model, NUM_JOINTS)[0, :, :, :3]
    local_joints = joints - joints[:, 0:1, :]
    return (local_joints + root_pos.unsqueeze(1)).numpy().astype(np.float32)


def rotroot135_to_joints(
    rr135: np.ndarray,
    backend: str = "smpl_fk",
    smpl_model: Any | None = None,
) -> np.ndarray:
    """Convert rotroot135 to world-space joints ``[T,22,3]``.

    Args:
        rr135: Float-compatible array ``[T,135]``.
        backend: ``"smpl_fk"`` for real SMPL forward kinematics (requires
            ``smpl_model``), or ``"approx"`` for the model-free rest-skeleton
            reconstruction used by the browser viewers. The two are not
            interchangeable; see this module's docstring.
        smpl_model: Required by, and only used by, the ``smpl_fk`` backend.

    Returns:
        Float32 joints shaped ``[T,22,3]`` in metres.

    Raises:
        ValueError: On an unknown backend, or ``smpl_fk`` without a model.
    """
    if backend == "approx":
        root, rot6d = split_rotroot135(rr135)
        return forward_kinematics_approx(rot6d_to_rotmat(rot6d), root)
    if backend == "smpl_fk":
        if smpl_model is None:
            raise ValueError("backend='smpl_fk' requires an SMPLJoint instance")
        return rotroot135_to_fk_joints(rr135, smpl_model)
    raise ValueError(f"Unknown backend: {backend!r}. Use 'smpl_fk' or 'approx'.")


def load_smpl_joint_model(smpl_model_path: str | Path) -> Any:
    """Instantiate the repository ``SMPLJoint`` wrapper for the FK backend."""
    from models.smpl_joint import SMPLJoint  # noqa: PLC0415 - needs sys.path bootstrap

    return SMPLJoint(str(smpl_model_path), ext="npz")


# --- motion12 compatibility layer -------------------------------------------


def rotroot135_to_motion12(rr135: np.ndarray) -> np.ndarray:
    """Convert rotroot135 to the judge-facing ``motion12`` representation.

    Delegates to the evaluation package that owns this conversion rather than
    adding another copy of it.
    """
    from event_processing.trainfile.tools.eval_parallel_core import (  # noqa: PLC0415
        rotroot135_to_motion12 as _impl,
    )

    return _impl(rr135)


def read_motion12(arr: np.ndarray) -> np.ndarray:
    """Validate a legacy ``motion12`` array read from an old bank.

    Args:
        arr: Array expected to be ``[T,22,12]``.

    Returns:
        The array as float32.

    Raises:
        ValueError: If the shape is not a motion12 layout.
    """
    a = np.asarray(arr)
    if a.ndim == 4 and a.shape[0] == 1:
        a = a[0]
    if a.ndim != 3 or a.shape[-2:] != (NUM_JOINTS, 12):
        raise ValueError(f"Expected motion12 shape [T,22,12], got {a.shape}")
    return a.astype(np.float32)
