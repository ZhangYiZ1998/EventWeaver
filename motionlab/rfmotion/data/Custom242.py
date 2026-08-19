"""Derived MotionLab data interface for event-conditioned 242D motion training.

This module adapts cached event segments and ``single_motionnew`` arrays to the
compact batch contract consumed by the MotionLab training stack. Each output frame
is joint-major ``22 * 11 = 242`` with per-joint
``[global_xyz(3), rot6d(6), local_xz(2)]``. Features and optional boundary-prefix
features are normalized with configured 242D statistics.

The source event cache stores inclusive raw 30-fps ``seg=[start,end]`` indices.
The imported legacy bound converter returns the scaled end unchanged, and this
module uses that value as a Python-exclusive slice end; current crops can therefore
omit the stored final frame. This describes retained behavior rather than changing
the training protocol.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any
from collections.abc import Iterable

import numpy as np
import torch
from torch.utils import data

from .base import BASEDataModule


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
_DATASETS_CANDIDATES = [
    Path(str(os.environ.get("MOTIONLAB_DATASETS_ROOT", ""))).expanduser() if os.environ.get("MOTIONLAB_DATASETS_ROOT") else None,
    WORKSPACE_ROOT.parent.parent / "datasets",
    WORKSPACE_ROOT.parent / "datasets",
    WORKSPACE_ROOT / "datasets",
]
DATASETS_ROOT = next((p.resolve() for p in _DATASETS_CANDIDATES if p is not None and p.exists()), (WORKSPACE_ROOT.parent / "datasets").resolve())
if str(DATASETS_ROOT) not in sys.path:
    sys.path.append(str(DATASETS_ROOT))

from common.datautil import align_start  # type: ignore  # noqa: E402
from newproj.data.motion_event_cache import event_seg_to_frame_bounds, load_motion_event_cache  # type: ignore  # noqa: E402


def _normalize_allowed_verbs(value: Any) -> set[str] | None:
    """Normalize a comma-separated or iterable verb filter.

    Args:
        value: ``None``, a comma-separated string, or an iterable of values.

    Returns:
        A set of stripped verb strings, or ``None`` when no usable filter is given.
        Matching remains case-sensitive because event-cache verbs are not lowered.
    """
    if value is None:
        return None
    if isinstance(value, str):
        verbs = [verb.strip() for verb in value.split(",") if verb.strip()]
    elif isinstance(value, Iterable):
        verbs = [str(verb).strip() for verb in value if str(verb).strip()]
    else:
        return None
    return set(verbs) if verbs else None


def _resolve_path(path_like: str | Path) -> Path:
    """Resolve an asset against the MotionLab workspace or datasets root.

    Absolute paths are returned resolved. Relative paths prefer ``WORKSPACE_ROOT``
    when that candidate exists (or the spelling begins ``./datasets/``); remaining
    paths are resolved beneath the discovered ``DATASETS_ROOT``.
    """
    path = Path(path_like)
    if path.is_absolute():
        return path.resolve()
    workspace_candidate = (WORKSPACE_ROOT / path).resolve()
    if workspace_candidate.exists() or str(path).startswith("./datasets/"):
        return workspace_candidate
    return (DATASETS_ROOT / path).resolve()


def _require_single_motionnew(motion: np.ndarray, *, context: str) -> np.ndarray:
    """Validate and cast a ``single_motionnew`` array.

    Args:
        motion: Array expected as ``[T,J,16]`` with at least 22 joints.
        context: Human-readable source description included in validation errors.

    Returns:
        NumPy float32 view/copy with the original shape.

    Raises:
        ValueError: If rank, joint count, or the exact 16-channel layout is invalid.
    """
    motion = np.asarray(motion, dtype=np.float32)
    if motion.ndim != 3 or motion.shape[1] < 22:
        raise ValueError(f"Expected motion shape (T,>=22,16), got {motion.shape} for {context}")
    if motion.shape[2] != 16:
        raise ValueError(
            f"Custom242 expects single_motionnew 16D input, got {motion.shape} for {context}. "
            "Check DATASET.CUSTOM242.MOTION_ROOT and custom242 stats inputs."
        )
    return motion


def _motion16_to_242(motion16: np.ndarray) -> np.ndarray:
    """Convert 16-channel joint motion to the Custom242 feature layout.

    Args:
        motion16: NumPy-compatible float array ``[T,J,16]`` with ``J >= 22``.
            Source channels ``0:3``, ``6:12``, and ``12:14`` are respectively
            global XYZ, rot6d, and local XZ.

    Returns:
        Float32 array ``[T,242]``. Flattening is joint-major: each of 22 joints
        contributes ``[global_xyz(3),rot6d(6),local_xz(2)]`` contiguously.

    Raises:
        ValueError: If the source is not a valid ``[T,>=22,16]`` array.
    """
    motion16 = _require_single_motionnew(motion16, context="custom242 feature conversion")
    motion16 = motion16[:, :22]
    feat = np.concatenate([motion16[:, :, 0:3], motion16[:, :, 6:12], motion16[:, :, 12:14]], axis=-1)
    return feat.reshape(motion16.shape[0], 22 * 11).astype(np.float32)


def _crop_event_motion_from_full(motion: np.ndarray, seg, *, align_start_enabled: bool) -> np.ndarray:
    """Crop one event and optionally align its initial root frame.

    Args:
        motion: Float-compatible ``single_motionnew`` array ``[T,>=22,16]``.
        seg: Two inclusive raw 30-fps cache endpoints. The imported converter's end
            is used as a half-open slice bound by the retained implementation.
        align_start_enabled: Whether to align rot6d and root translation to frame 0.

    Returns:
        Float32 ``[Te,22,16]`` crop with at least one frame after bound clamping.
    """
    motion = _require_single_motionnew(motion, context="custom242 event crop")
    start, end = event_seg_to_frame_bounds(seg, seg_scale=1)
    total = int(motion.shape[0])
    start = min(max(int(start), 0), max(total - 1, 0))
    end = min(max(int(end), start + 1), total)
    motion_crop = motion[start:end, :22, :16].copy()
    if not align_start_enabled:
        return motion_crop.astype(np.float32)
    motion_t = torch.from_numpy(motion_crop).float().unsqueeze(0)
    rot6d_aligned, root_pos_aligned = align_start(motion_t[..., 6:12], motion_t[..., 0, 0:3])
    motion_t[..., 6:12] = rot6d_aligned
    motion_t[..., 0, 0:3] = root_pos_aligned
    return motion_t.squeeze(0).cpu().numpy().astype(np.float32)


def _extract_event_and_boundary_motion_from_full(
    motion: np.ndarray,
    seg,
    *,
    align_start_enabled: bool,
    boundary_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract an event crop and its preceding boundary-conditioning prefix.

    Args:
        motion: Float-compatible ``single_motionnew`` array ``[T,>=22,16]``.
        seg: Inclusive raw 30-fps cache endpoints; the retained crop consumes the
            converted end as a Python-exclusive bound.
        align_start_enabled: Align the combined prefix/event crop before splitting.
        boundary_frames: Requested prefix length, clamped to at least one; near the
            sequence start the available prefix can be shorter.

    Returns:
        ``(event_motion, source_motion)`` as float32 ``[Te,22,16]`` and
        ``[Ts,22,16]`` arrays. ``source_motion`` is the immediately preceding
        prefix, or the event's first frame when no preceding frame exists.
    """
    motion = _require_single_motionnew(motion, context="custom242 event+boundary crop")
    start, end = event_seg_to_frame_bounds(seg, seg_scale=1)
    total = int(motion.shape[0])
    start = min(max(int(start), 0), max(total - 1, 0))
    end = min(max(int(end), start + 1), total)

    boundary_frames = max(int(boundary_frames), 1)
    boundary_start = max(0, start - boundary_frames)
    full_crop = motion[boundary_start:end, :22, :16].copy()

    if align_start_enabled:
        motion_t = torch.from_numpy(full_crop).float().unsqueeze(0)
        rot6d_aligned, root_pos_aligned = align_start(motion_t[..., 6:12], motion_t[..., 0, 0:3])
        motion_t[..., 6:12] = rot6d_aligned
        motion_t[..., 0, 0:3] = root_pos_aligned
        full_crop = motion_t.squeeze(0).cpu().numpy().astype(np.float32)
    else:
        full_crop = full_crop.astype(np.float32)

    event_start_in_crop = max(0, min(start - boundary_start, full_crop.shape[0] - 1))
    event_motion = full_crop[event_start_in_crop:]
    if event_motion.shape[0] == 0:
        event_motion = full_crop[-1:]

    if event_start_in_crop > 0:
        source_motion = full_crop[max(0, event_start_in_crop - boundary_frames):event_start_in_crop]
    else:
        source_motion = event_motion[:1]
    if source_motion.shape[0] == 0:
        source_motion = event_motion[:1]

    return event_motion.astype(np.float32), source_motion.astype(np.float32)


class Custom242TextDataset(data.Dataset):
    """Load normalized event clips for the derived Custom242 training path.

    The cache is filtered to nonempty local text, optional allowed verbs, valid
    two-endpoint segments, and the configured minimum endpoint-difference length.
    Source motions are loaded lazily from ``MOTION_ROOT/<name>.npy``. Clips longer
    than ``MAX_MOTION_LENGTH`` are truncated at the tail.

    Args:
        cfg: Configuration containing ``DATASET.<DATASET_NAME>`` cache, motion,
            normalization, length, verb-filter, alignment, and boundary settings.
        dataset_name: Config subsection name, conventionally ``custom242``.
        split_file: Compatibility argument accepted but unused by this cache-backed
            dataset.
        split: Cache split name used to choose ``EVENT_CACHE_<SPLIT>`` and validate
            the loaded payload.
        progress_bar: Compatibility argument accepted but unused.
        **kwargs: Additional compatibility arguments, ignored.

    Notes:
        Mean/std arrays must be float-compatible shape ``[242]``. Standard-deviation
        magnitudes below ``1e-8`` are replaced by ``1`` to avoid division by zero.
    """

    def __init__(
        self,
        cfg,
        dataset_name,
        split_file,
        split="train",
        progress_bar=True,
        **kwargs,
    ):
        del split_file, progress_bar, kwargs
        self.cfg = cfg
        self.dataset_name = str(dataset_name)
        self.split = str(split)
        custom_cfg = getattr(cfg.DATASET, self.dataset_name.upper())
        self.align_start = bool(getattr(custom_cfg, "ALIGN_START", False))
        self.use_boundary_condition = bool(getattr(custom_cfg, "USE_BOUNDARY_CONDITION", True))
        self.boundary_frames = max(int(getattr(custom_cfg, "BOUNDARY_FRAMES", 8)), 1)
        self.min_motion_length = int(getattr(custom_cfg, "MIN_MOTION_LENGTH", 1))
        self.max_motion_length = int(getattr(custom_cfg, "MAX_MOTION_LENGTH", 196))
        self.allowed_verbs = _normalize_allowed_verbs(getattr(custom_cfg, "ALLOWED_VERBS", None))
        self.motion_root = _resolve_path(str(custom_cfg.MOTION_ROOT))
        self.event_cache = _resolve_path(str(getattr(custom_cfg, f"EVENT_CACHE_{self.split.upper()}")))

        self.mean = np.load(_resolve_path(str(custom_cfg.MEAN_PATH))).astype(np.float32)
        self.std = np.load(_resolve_path(str(custom_cfg.STD_PATH))).astype(np.float32)
        if self.mean.shape != (242,) or self.std.shape != (242,):
            raise ValueError(f"Expected 242D mean/std, got mean={self.mean.shape}, std={self.std.shape}")
        self.std = np.where(np.abs(self.std) < 1e-8, 1.0, self.std).astype(np.float32)

        payload = load_motion_event_cache(str(self.event_cache), split=self.split)
        raw_items = list(dict(payload.get("items", {})).values())

        items = []
        for item in raw_items:
            event = dict(item.get("event", {}) or {})
            text = str(event.get("local_text", "") or "").strip()
            verb = str(event.get("verb", "") or "").strip()
            if not text:
                continue
            if self.allowed_verbs is not None and verb not in self.allowed_verbs:
                continue
            seg = item.get("seg")
            if not isinstance(seg, (list, tuple)) or len(seg) != 2:
                continue
            event_len = max(int(seg[1]) - int(seg[0]), 0)
            if event_len < self.min_motion_length:
                continue
            items.append({
                "key": str(item.get("key", "")),
                "name": str(item.get("name", "")),
                "seg": [int(seg[0]), int(seg[1])],
                "text": text,
                "verb": verb,
            })

        items.sort(key=lambda x: (x["name"], x["seg"][0], x["seg"][1], x["key"]))
        self.items = items
        self.nfeats = 242

    def __len__(self):
        return len(self.items)

    def _load_full_motion(self, name: str) -> np.ndarray:
        """Load and validate ``MOTION_ROOT/<name>.npy`` as float32 ``[T,>=22,16]``."""
        motion_path = self.motion_root / f"{name}.npy"
        if not motion_path.is_file():
            raise FileNotFoundError(f"Missing motion file: {motion_path}")
        motion = np.load(motion_path)
        return _require_single_motionnew(motion, context=str(motion_path))

    def __getitem__(self, idx):
        """Return one text-conditioned normalized event example.

        Args:
            idx: Integer index into the deterministically sorted cache items.

        Returns:
            Without boundary conditioning, ``(text, motion, length, key, verb)``.
            With it, ``(text, motion, length, key, source_motion, source_length,
            verb)``. Motion arrays are normalized float32 ``[T,242]``; lengths are
            Python integers; source motion is the preceding boundary prefix.
        """
        item = self.items[idx]
        full_motion = self._load_full_motion(item["name"])
        if self.use_boundary_condition:
            motion16, source16 = _extract_event_and_boundary_motion_from_full(
                full_motion,
                item["seg"],
                align_start_enabled=self.align_start,
                boundary_frames=self.boundary_frames,
            )
            source242 = _motion16_to_242(source16)
            source242 = ((source242 - self.mean) / self.std).astype(np.float32)
            source_length = int(source242.shape[0])
        else:
            motion16 = _crop_event_motion_from_full(full_motion, item["seg"], align_start_enabled=self.align_start)

        feat242 = _motion16_to_242(motion16)
        if feat242.shape[0] > self.max_motion_length:
            feat242 = feat242[: self.max_motion_length]
        feat242 = ((feat242 - self.mean) / self.std).astype(np.float32)
        length = int(feat242.shape[0])
        if self.use_boundary_condition:
            return item["text"], feat242, length, item["key"], source242, source_length, item["verb"]
        return item["text"], feat242, length, item["key"], item["verb"]


class Custom242DataModule(BASEDataModule):
    """Lightning DataModule exposing Custom242 datasets and geometry conversion.

    The inherited lazy split loaders use ``Custom242TextDataset`` and the supplied
    collate function. ``nfeats=242`` and ``njoints=22`` are inferred/declared for
    model construction; configured statistics are also retained as CPU tensors.

    Args:
        cfg: Custom242 dataset and split configuration.
        dataset_name: Config subsection name, conventionally ``custom242``.
        train_batch_size: Training loader batch size.
        eval_batch_size: Validation loader batch size.
        test_batch_size: Test/prediction loader batch size.
        num_workers: Loader worker count; inherited loaders require it to be positive
            because they enable persistent workers.
        collate_fn: Usually ``custom242_collate``, producing list-valued text/length/
            key/verb fields and padded float ``motion=[B,Tmax,242]`` plus optional
            boundary-source fields.
        phase: Compatibility phase retained in the module.
        **kwargs: Additional saved hyperparameters.
    """

    def __init__(
        self,
        cfg,
        dataset_name,
        train_batch_size,
        eval_batch_size,
        test_batch_size,
        num_workers,
        collate_fn=None,
        phase="train",
        **kwargs,
    ):
        super().__init__(
            train_batch_size=train_batch_size,
            eval_batch_size=eval_batch_size,
            test_batch_size=test_batch_size,
            num_workers=num_workers,
            collate_fn=collate_fn,
        )
        self.save_hyperparameters(logger=False)
        self.name = dataset_name
        self.cfg = cfg
        self.phase = phase
        self.njoints = 22
        self.Dataset = Custom242TextDataset
        self._sample_set = self.get_sample_set(overrides={"split": "val"})
        self.nfeats = self._sample_set.nfeats

        custom_cfg = getattr(cfg.DATASET, dataset_name.upper())
        self.mean = torch.from_numpy(np.load(_resolve_path(str(custom_cfg.MEAN_PATH))).astype(np.float32))
        self.std = torch.from_numpy(np.load(_resolve_path(str(custom_cfg.STD_PATH))).astype(np.float32))
        self.mean_motion = torch.zeros((22, 3), dtype=torch.float32)
        self.std_motion = torch.ones((22, 3), dtype=torch.float32)

    def feats2joints(self, features):
        """Denormalize Custom242 features and return stored global XYZ joints.

        Args:
            features: Tensor or array shaped ``[...,242]`` on any torch device/dtype.

        Returns:
            Tensor shaped ``[...,22,3]`` on the input tensor's device and dtype.
            These are the global-XYZ channels embedded in Custom242, not SMPL FK.

        Raises:
            ValueError: If the final feature dimension is not 242.
        """
        if not torch.is_tensor(features):
            features = torch.as_tensor(features, dtype=torch.float32)

        mean = self.mean.to(device=features.device, dtype=features.dtype)
        std = self.std.to(device=features.device, dtype=features.dtype)
        denorm = features * std + mean

        if denorm.shape[-1] != 242:
            raise ValueError(f"Expected feature dimension 242, got {tuple(denorm.shape)}")

        joint_features = denorm.reshape(*denorm.shape[:-1], 22, 11)
        return joint_features[..., :3]

    def joints2feats(self, features):
        """Reject inverse conversion because XYZ alone cannot recover 242D features."""
        raise NotImplementedError(
            "Custom242DataModule does not define joints->242D yet."
        )

    def renorm4t2m(self, features):
        """Reject HumanML evaluator renormalization for the Custom242 layout."""
        raise NotImplementedError(
            "Custom242DataModule does not support HumanML/T2M evaluator renormalization."
        )
