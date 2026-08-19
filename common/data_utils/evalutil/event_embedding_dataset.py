"""
evalutil/event_embedding_dataset.py
Utility functions for motion embedding datasets used by eval138_bundle.
"""
from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, List, Tuple

import json
import numpy as np
import torch


# ---------------------------------------------------------------------------
# Motion format conversions
# ---------------------------------------------------------------------------

def motion135_to_motion16(arr: np.ndarray) -> np.ndarray:
    """Convert a rotroot135 sequence to the evaluator's motion16 layout.

    Args:
        arr: Array with shape ``(T, 135)`` and layout
            ``[rot6d(22*6), root_pos_xyz(3)]``. Values are converted to
            float32 on CPU.

    Returns:
        A float32 array with shape ``(T, 22, 16)``. Channels ``0:3`` and
        ``3:6`` hold root position and forward-difference root velocity on
        joint 0, channels ``6:12`` hold per-joint rot6d, and all other values
        are zero. The final root-velocity sample is zero.
    """
    arr = np.asarray(arr, dtype=np.float32)
    T = arr.shape[0]
    rot6d    = arr[:, :132].reshape(T, 22, 6)   # (T, 22, 6)
    root_pos = arr[:, 132:135]                   # (T, 3)
    root_vel = np.zeros_like(root_pos)
    if T > 1:
        root_vel[:-1] = root_pos[1:] - root_pos[:-1]
    m16 = np.zeros((T, 22, 16), dtype=np.float32)
    m16[:, 0, 0:3] = root_pos
    m16[:, 0, 3:6] = root_vel
    m16[:, :, 6:12] = rot6d
    return m16


def motion18_to_motion16(motion18_t) -> np.ndarray:
    """Return the first 16 channels of a motion18 array as CPU float32.

    Args:
        motion18_t: NumPy array or PyTorch tensor with shape ``(T, J, >=16)``.

    Returns:
        A CPU float32 NumPy array with shape ``(T, J, 16)``.
    """
    if isinstance(motion18_t, torch.Tensor):
        return motion18_t[..., :16].cpu().numpy().astype(np.float32)
    return np.asarray(motion18_t, dtype=np.float32)[..., :16]


# ---------------------------------------------------------------------------
# Motion crop loader
# ---------------------------------------------------------------------------

def load_motion_crop(name: str, seg: List[int], motion_root) -> np.ndarray:
    """Load one motion16 crop using Python-exclusive slice endpoints.

    Args:
        name: Motion basename without the ``.npy`` suffix.
        seg: Two frame indices ``[start, end]`` consumed as ``arr[start:end]``.
            Historical event-cache records may describe ``end`` as inclusive;
            this loader deliberately preserves the established exclusive-slice
            behavior, which can omit that stored endpoint frame.
        motion_root: Directory containing ``<name>.npy`` motion arrays.

    Returns:
        A float32 array with shape ``(T_crop, 22, 16)`` after Python slicing
        and truncating extra joints and channels.

    Raises:
        FileNotFoundError: If the named motion file does not exist.
        ValueError: If the loaded crop is not three-dimensional.
    """
    path = Path(motion_root) / f"{name}.npy"
    if not path.is_file():
        raise FileNotFoundError(f"Motion file not found: {path}")
    arr = np.load(str(path)).astype(np.float32)
    s, e = int(seg[0]), int(seg[1])
    crop = arr[s:e]
    # Ensure shape (T, 22, 16) — truncate extra joints/channels
    if crop.ndim == 3:
        return crop[:, :22, :16]
    raise ValueError(f"Unexpected motion shape {crop.shape} for {name}")


# ---------------------------------------------------------------------------
# Embedding dataset I/O
# ---------------------------------------------------------------------------

def save_embedding_dataset(
    out_path,
    *,
    metadata: Dict[str, Any],
    rows: List[Dict[str, Any]],
    text_emb: np.ndarray,
    motion_emb: np.ndarray,
) -> None:
    """Save paired evaluator embeddings and metadata as a compressed NPZ.

    Args:
        out_path: Destination file; parent directories are created.
        metadata: JSON-serializable cache-level metadata, including the model
            or checkpoint identity supplied by the caller.
        rows: JSON-serializable per-pair records in embedding row order.
        text_emb: Text embeddings with shape ``(N, D)``.
        motion_emb: Motion embeddings with shape ``(N, D)``.

    Notes:
        The NPZ schema is ``metadata_json`` and ``rows_json`` as scalar object
        arrays containing JSON strings, plus float32 ``text_emb`` and
        ``motion_emb`` arrays. Loading therefore requires pickle-enabled NumPy.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_path),
        metadata_json=np.array(json.dumps(metadata, ensure_ascii=False), dtype=object),
        rows_json=np.array(json.dumps(rows, ensure_ascii=False), dtype=object),
        text_emb=text_emb.astype(np.float32),
        motion_emb=motion_emb.astype(np.float32),
    )


def load_embedding_dataset(
    path,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], np.ndarray, np.ndarray]:
    """Load an embedding cache written by :func:`save_embedding_dataset`.

    Args:
        path: NPZ cache path. The loader enables pickle to read the scalar
            object arrays that contain the two JSON strings.

    Returns:
        ``(metadata, rows, text_emb, motion_emb)``, where the first two values
        are decoded Python objects and both embeddings are CPU float32 arrays
        with shape ``(N, D)``.

    Raises:
        KeyError: If a required NPZ key is absent.
        json.JSONDecodeError: If either stored JSON string is invalid.
    """
    path = Path(path)
    payload = np.load(str(path), allow_pickle=True)
    metadata = json.loads(str(payload["metadata_json"]))
    rows     = json.loads(str(payload["rows_json"]))
    text_emb   = payload["text_emb"].astype(np.float32)
    motion_emb = payload["motion_emb"].astype(np.float32)
    return metadata, rows, text_emb, motion_emb
