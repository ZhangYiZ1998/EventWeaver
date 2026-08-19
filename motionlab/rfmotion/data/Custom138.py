"""CUSTOM138 event/full-sequence dataset for the MotionLab-derived backbone.

Raw motions are float32-compatible motion16 arrays ``[T,>=22,>=16]`` at the
cache's raw 30-fps timeline. Each frame becomes 138 features: 22-joint rot6d
(132), root position (3), and root velocity (3), then normalizes with configured
``Mean.npy``/``Std.npy``. Event mode supports optional pre/post context, boundary
conditioning, verb filters, semantic-text fallback, and start alignment.

Stored cache ``seg=[start,end]`` values originate with inclusive endpoints, but
the current conversion result is consumed by Python half-open slices without
adding one to ``end``. This module documents and preserves that training/cache
compatibility behavior.
"""

from __future__ import annotations

import os
import random
import sys
import re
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
    """Normalize an optional comma-separated or iterable verb filter.

    Args:
        value: ``None``, string, or iterable of verb-like values.

    Returns:
        Non-empty stripped verb set, or ``None`` for no effective filter.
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


def _safe_text_key(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]", "_", name)


def _load_text_candidates(
    text_path: Path,
    *,
    only_zero_span: bool,
) -> list[str]:
    """Load caption candidates from a HumanML-style text file.

    Args:
        text_path: UTF-8 file whose lines use ``caption#tokens#from#to`` fields.
        only_zero_span: Keep only rows whose parsed from/to tags are both zero.
            Malformed numeric tags fall back to zero under current behavior.

    Returns:
        Captions in file order, or an empty list when the file is absent.
    """
    if not text_path.is_file():
        return []

    texts: list[str] = []
    with text_path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split("#")
            caption = parts[0].strip()
            if not caption:
                continue

            if only_zero_span and len(parts) >= 4:
                try:
                    from_tag = float(parts[2])
                    to_tag = float(parts[3])
                except ValueError:
                    from_tag = 0.0
                    to_tag = 0.0
                if abs(from_tag) > 1e-6 or abs(to_tag) > 1e-6:
                    continue
            texts.append(caption)
    return texts


def _resolve_path(path_like: str | Path) -> Path:
    """Resolve configured paths against MotionLab or the discovered datasets root.

    Args:
        path_like: Absolute or relative filesystem path.

    Returns:
        Absolute resolved path. Existing MotionLab-relative paths and strings
        beginning ``./datasets/`` prefer ``WORKSPACE_ROOT``; other relative
        paths fall back to ``DATASETS_ROOT``.
    """
    path = Path(path_like)
    if path.is_absolute():
        return path.resolve()
    workspace_candidate = (WORKSPACE_ROOT / path).resolve()
    if workspace_candidate.exists() or str(path).startswith("./datasets/"):
        return workspace_candidate
    return (DATASETS_ROOT / path).resolve()


def _motion16_to_138(motion16: np.ndarray) -> np.ndarray:
    """Convert raw motion16 joints to the model's CUSTOM138 layout.

    Args:
        motion16: Float-compatible array ``[T,>=22,>=12]``. For the first 22
            joints, columns 6:12 are rot6d; joint-0 columns 0:3 and 3:6 are root
            position and root velocity.

    Returns:
        Float32 array ``[T,138]`` laid out as rot6d 0:132, root position
        132:135, and root velocity 135:138.

    Raises:
        ValueError: If rank, joint count, or feature width is insufficient.
    """
    motion16 = np.asarray(motion16, dtype=np.float32)
    if motion16.ndim != 3 or motion16.shape[1] < 22 or motion16.shape[2] < 12:
        raise ValueError(f"Expected motion shape (T,>=22,>=12), got {motion16.shape}")
    motion16 = motion16[:, :22]
    rot6d = motion16[:, :, 6:12].reshape(motion16.shape[0], 22 * 6)
    root_pos = motion16[:, 0, 0:3]
    root_vel = motion16[:, 0, 3:6]
    return np.concatenate([rot6d, root_pos, root_vel], axis=-1).astype(np.float32)


def _resolve_target_bounds(
    motion: np.ndarray,
    seg,
    *,
    target_pre_frames: int,
    target_post_frames: int,
) -> tuple[int, int, int, int]:
    """Resolve cache segment and context bounds on the raw 30-fps timeline.

    Args:
        motion: Raw motion16 array ``[T,>=22,>=16]``.
        seg: Stored two-index cache segment. Its inclusive end is returned
            unchanged by the shared converter and then treated as exclusive by
            this module's Python slices.
        target_pre_frames: Nonnegative context frames added before ``start``.
        target_post_frames: Nonnegative context frames added after ``end``.

    Returns:
        ``(start,end,target_start,target_end)`` clamped to ``[0,T]`` with end
        values intended for current half-open slicing.

    Raises:
        ValueError: If ``motion`` is not ``[T,>=22,>=16]``.
    """
    if motion.ndim != 3 or motion.shape[1] < 22 or motion.shape[2] < 16:
        raise ValueError(f"Expected motion shape (T,>=22,>=16), got {motion.shape}")
    start, end = event_seg_to_frame_bounds(seg, seg_scale=1)
    total = int(motion.shape[0])
    start = min(max(int(start), 0), max(total - 1, 0))
    end = min(max(int(end), start + 1), total)

    target_start = max(0, start - max(int(target_pre_frames), 0))
    target_end = min(total, end + max(int(target_post_frames), 0))
    return start, end, target_start, target_end


def _maybe_align_motion_crop(motion_crop: np.ndarray, *, align_start_enabled: bool) -> np.ndarray:
    """Optionally align root translation and rot6d to the crop's first frame.

    Args:
        motion_crop: Float-compatible motion16 ``[T,22,16]``.
        align_start_enabled: Whether to call the shared ``align_start`` helper.

    Returns:
        Float32 motion16 with unchanged shape. Disabled mode only casts dtype.
    """
    if not align_start_enabled:
        return motion_crop.astype(np.float32)
    motion_t = torch.from_numpy(motion_crop).float().unsqueeze(0)
    rot6d_aligned, root_pos_aligned = align_start(motion_t[..., 6:12], motion_t[..., 0, 0:3])
    motion_t[..., 6:12] = rot6d_aligned
    motion_t[..., 0, 0:3] = root_pos_aligned
    return motion_t.squeeze(0).cpu().numpy().astype(np.float32)


def _crop_event_motion_from_full(
    motion: np.ndarray,
    seg,
    *,
    align_start_enabled: bool,
    target_pre_frames: int,
    target_post_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Crop one event plus context and mark its core frames.

    Args:
        motion: Full raw motion16 ``[T,>=22,>=16]`` at 30 fps.
        seg: Stored cache segment with the endpoint convention described by
            :func:`_resolve_target_bounds`.
        align_start_enabled: Whether to align the crop to its first frame.
        target_pre_frames: Context added before the event.
        target_post_frames: Context added after the event.

    Returns:
        ``(motion_crop,core_mask)`` where motion is float32 ``[Tc,22,16]`` and
        mask is float32 ``[Tc]`` with ones on the current half-open core range.
    """
    start, end, target_start, target_end = _resolve_target_bounds(
        motion,
        seg,
        target_pre_frames=target_pre_frames,
        target_post_frames=target_post_frames,
    )
    motion_crop = motion[target_start:target_end, :22, :16].copy()
    motion_crop = _maybe_align_motion_crop(motion_crop, align_start_enabled=align_start_enabled)

    core_start = max(0, min(start - target_start, motion_crop.shape[0]))
    core_end = max(core_start, min(core_start + (end - start), motion_crop.shape[0]))
    core_mask = np.zeros((motion_crop.shape[0],), dtype=np.float32)
    core_mask[core_start:core_end] = 1.0
    return motion_crop.astype(np.float32), core_mask


def _extract_event_and_boundary_motion_from_full(
    motion: np.ndarray,
    seg,
    *,
    align_start_enabled: bool,
    boundary_frames: int,
    target_pre_frames: int,
    target_post_frames: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create target, prefix-boundary, and core-mask arrays for conditioning.

    Args:
        motion: Full raw motion16 ``[T,>=22,>=16]`` at 30 fps.
        seg: Stored cache event segment.
        align_start_enabled: Whether one shared alignment is applied before the
            full crop is split, preserving source/target coordinates.
        boundary_frames: Maximum prefix frames; clamped to at least one.
        target_pre_frames: Context included before the event target.
        target_post_frames: Context included after the event target.

    Returns:
        ``(event_motion,source_motion,core_mask)`` as float32 arrays shaped
        ``[Te,22,16]``, ``[Ts,22,16]``, and ``[Te]``. When no prefix exists,
        the first target frame is the one-frame source fallback.

    Raises:
        ValueError: If the full motion lacks rank, joints, or 16 features.
    """
    if motion.ndim != 3 or motion.shape[1] < 22 or motion.shape[2] < 16:
        raise ValueError(f"Expected motion shape (T,>=22,>=16), got {motion.shape}")
    target_pre_frames = max(int(target_pre_frames), 0)
    target_post_frames = max(int(target_post_frames), 0)
    start, end, target_start, target_end = _resolve_target_bounds(
        motion,
        seg,
        target_pre_frames=target_pre_frames,
        target_post_frames=target_post_frames,
    )

    boundary_frames = max(int(boundary_frames), 1)
    boundary_start = max(0, target_start - boundary_frames)
    full_crop = motion[boundary_start:target_end, :22, :16].copy()
    full_crop = _maybe_align_motion_crop(full_crop, align_start_enabled=align_start_enabled)

    target_start_in_crop = max(0, min(target_start - boundary_start, full_crop.shape[0] - 1))
    event_motion = full_crop[target_start_in_crop:]
    if event_motion.shape[0] == 0:
        event_motion = full_crop[-1:]

    if target_start_in_crop > 0:
        source_motion = full_crop[:target_start_in_crop][-boundary_frames:]
    else:
        source_motion = event_motion[:1]
    if source_motion.shape[0] == 0:
        source_motion = event_motion[:1]

    core_start = max(0, min(start - target_start, event_motion.shape[0]))
    core_end = max(core_start, min(core_start + (end - start), event_motion.shape[0]))
    core_mask = np.zeros((event_motion.shape[0],), dtype=np.float32)
    core_mask[core_start:core_end] = 1.0

    return event_motion.astype(np.float32), source_motion.astype(np.float32), core_mask


class Custom138TextDataset(data.Dataset):
    """Load normalized CUSTOM138 event clips or full motions with text.

    Event-cache records require motion ``name``, two-index ``seg``, and usable
    local/modifier/normalized text according to configuration. Event clips are
    filtered by verb and minimum stored span, cropped with configured context,
    truncated to ``MAX_MOTION_LENGTH`` (default 196 raw-30-fps frames), and
    normalized. Full-sequence mode derives motion names from the cache and loads
    text files, falling back from zero-span captions to all captions.

    ``__getitem__`` returns either ``(text,motion,length,key,verb)`` or, with
    boundary conditioning, ``(text,target,length,key,source,source_length,
    core_mask,verb)``. Motions are float32 ``[T,138]`` and masks are float32
    ``[T]``; the collator pads them to batch-major tensors.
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
        self.target_pre_frames = max(int(getattr(custom_cfg, "TARGET_PRE_FRAMES", 0)), 0)
        self.target_post_frames = max(int(getattr(custom_cfg, "TARGET_POST_FRAMES", 0)), 0)
        self.min_motion_length = int(getattr(custom_cfg, "MIN_MOTION_LENGTH", 1))
        self.max_motion_length = int(getattr(custom_cfg, "MAX_MOTION_LENGTH", 196))
        self.allowed_verbs = _normalize_allowed_verbs(getattr(custom_cfg, "ALLOWED_VERBS", None))
        self.excluded_verbs = _normalize_allowed_verbs(getattr(custom_cfg, "EXCLUDED_VERBS", None))
        # When True, use modifier_text (verb-stripped) instead of local_text for Stage1 verb-agnostic training.
        # Items with empty modifier_text are skipped (~8% of events that are bare single-verb annotations).
        self.use_modifier_text = bool(getattr(custom_cfg, "USE_MODIFIER_TEXT", False))
        # When True, use gen_verb (normalized supported verb) and normalized_local_text (OOV-merged text)
        # from semantic cache. Falls back gracefully to verb/local_text (clean cache compatible).
        self.use_normalized_text = bool(getattr(custom_cfg, "USE_NORMALIZED_TEXT", False))
        self.use_event_segments = bool(getattr(custom_cfg, "USE_EVENT_SEGMENTS", True))
        self.text_root = _resolve_path(str(getattr(custom_cfg, "TEXT_ROOT", "../datasets/HumanML3D/texts/")))
        self.full_text_only_zero_span = bool(getattr(custom_cfg, "FULL_TEXT_ONLY_ZERO_SPAN", True))
        self.full_text_pick_first = bool(getattr(custom_cfg, "FULL_TEXT_PICK_FIRST", True))
        # When True, __getitem__ randomly samples one text from all candidates each call.
        # Intended for training. Set False at inference to always use the first text.
        self.full_text_random_sample = bool(getattr(custom_cfg, "FULL_TEXT_RANDOM_SAMPLE", False))
        self.motion_root = _resolve_path(str(custom_cfg.MOTION_ROOT))
        self.event_cache = _resolve_path(str(getattr(custom_cfg, f"EVENT_CACHE_{self.split.upper()}")))

        self.mean = np.load(_resolve_path(str(custom_cfg.MEAN_PATH))).astype(np.float32)
        self.std = np.load(_resolve_path(str(custom_cfg.STD_PATH))).astype(np.float32)
        if self.mean.shape != (138,) or self.std.shape != (138,):
            raise ValueError(f"Expected 138D mean/std, got mean={self.mean.shape}, std={self.std.shape}")
        self.std = np.where(np.abs(self.std) < 1e-8, 1.0, self.std).astype(np.float32)

        payload = load_motion_event_cache(str(self.event_cache), split=self.split)
        raw_items = list(dict(payload.get("items", {})).values())

        items = []
        if self.use_event_segments:
            for item in raw_items:
                event = dict(item.get("event", {}) or {})
                if self.use_normalized_text:
                    verb = str(event.get("gen_verb", "") or event.get("verb", "") or "").strip()
                else:
                    verb = str(event.get("verb", "") or "").strip()
                if self.use_modifier_text:
                    text = str(event.get("modifier_text", "") or "").strip()
                elif self.use_normalized_text:
                    text = str(event.get("normalized_local_text", "") or event.get("local_text", "") or "").strip()
                else:
                    text = str(event.get("local_text", "") or "").strip()
                if not text:
                    continue
                if self.allowed_verbs is not None and verb not in self.allowed_verbs:
                    continue
                if self.excluded_verbs is not None and verb in self.excluded_verbs:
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
        else:
            names = sorted({str(item.get("name", "")).strip() for item in raw_items if str(item.get("name", "")).strip()})
            for name in names:
                text_path = self.text_root / f"{name}.txt"
                texts = _load_text_candidates(text_path, only_zero_span=self.full_text_only_zero_span)
                if not texts and self.full_text_only_zero_span:
                    texts = _load_text_candidates(text_path, only_zero_span=False)
                if not texts:
                    continue
                if self.full_text_random_sample:
                    # One item per motion; __getitem__ will randomly sample a text at runtime.
                    items.append({
                        "key": f"{_safe_text_key(name)}::txt00",
                        "name": name,
                        "seg": None,
                        "texts": texts,
                        "text": texts[0],
                        "verb": "",
                    })
                else:
                    # Legacy: one item per (motion, text) pair, or only first text.
                    if self.full_text_pick_first:
                        texts = texts[:1]
                    for text_idx, text in enumerate(texts):
                        items.append({
                            "key": f"{_safe_text_key(name)}::txt{text_idx:02d}",
                            "name": name,
                            "seg": None,
                            "texts": [text],
                            "text": text,
                            "verb": "",
                        })
            items.sort(key=lambda x: (x["name"], x["key"]))
        self.items = items
        self.nfeats = 138

    def __len__(self):
        return len(self.items)

    def _load_full_motion(self, name: str) -> np.ndarray:
        """Load one raw motion16 file as float32 ``[T,>=22,>=16]``.

        Raises:
            FileNotFoundError: If ``<motion_root>/<name>.npy`` is absent.
            ValueError: If the loaded array violates the motion16 contract.
        """
        motion_path = self.motion_root / f"{name}.npy"
        if not motion_path.is_file():
            raise FileNotFoundError(f"Missing motion file: {motion_path}")
        motion = np.load(motion_path).astype(np.float32)
        if motion.ndim != 3 or motion.shape[1] < 22 or motion.shape[2] < 16:
            raise ValueError(f"Expected motion shape (T,>=22,>=16), got {motion.shape} for {motion_path}")
        return motion

    def __getitem__(self, idx):
        """Load, crop, convert, normalize, and package one text-motion item.

        Args:
            idx: Dataset item index.

        Returns:
            Tuple schema documented on the class. In random full-text mode one
            caption is sampled independently on every access; otherwise the
            stored deterministic caption is returned.
        """
        item = self.items[idx]
        full_motion = self._load_full_motion(item["name"])
        if self.use_event_segments:
            if self.use_boundary_condition:
                motion16, source16, core_mask = _extract_event_and_boundary_motion_from_full(
                    full_motion,
                    item["seg"],
                    align_start_enabled=self.align_start,
                    boundary_frames=self.boundary_frames,
                    target_pre_frames=self.target_pre_frames,
                    target_post_frames=self.target_post_frames,
                )
                source138 = _motion16_to_138(source16)
                source138 = ((source138 - self.mean) / self.std).astype(np.float32)
                source_length = int(source138.shape[0])
            else:
                motion16, _ = _crop_event_motion_from_full(
                    full_motion,
                    item["seg"],
                    align_start_enabled=self.align_start,
                    target_pre_frames=self.target_pre_frames,
                    target_post_frames=self.target_post_frames,
                )
        else:
            motion16 = full_motion[:, :22, :16].copy()
            motion16 = _maybe_align_motion_crop(motion16, align_start_enabled=self.align_start)
            core_mask = np.ones((motion16.shape[0],), dtype=np.float32)
            if self.use_boundary_condition:
                source16 = motion16[:1]
                source138 = _motion16_to_138(source16)
                source138 = ((source138 - self.mean) / self.std).astype(np.float32)
                source_length = int(source138.shape[0])

        feat138 = _motion16_to_138(motion16)
        if feat138.shape[0] > self.max_motion_length:
            feat138 = feat138[: self.max_motion_length]
            if self.use_boundary_condition:
                core_mask = core_mask[: self.max_motion_length]
        feat138 = ((feat138 - self.mean) / self.std).astype(np.float32)
        length = int(feat138.shape[0])
        if self.full_text_random_sample and "texts" in item and len(item["texts"]) > 1:
            text = random.choice(item["texts"])
        else:
            text = item["text"]
        if self.use_boundary_condition:
            return text, feat138, length, item["key"], source138, source_length, core_mask.astype(np.float32), item["verb"]
        return text, feat138, length, item["key"], item["verb"]


class Custom138DataModule(BASEDataModule):
    """Lightning DataModule exposing CUSTOM138 loaders and normalization stats.

    The inherited base creates split datasets using ``Custom138TextDataset`` and
    the supplied collator. Public attributes include ``nfeats=138``,
    ``njoints=22``, float32 torch ``mean/std[138]``, and placeholder joint-space
    statistics. Joint conversion and HumanML evaluator renormalization remain
    intentionally unsupported.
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
        self.Dataset = Custom138TextDataset
        self._sample_set = self.get_sample_set(overrides={"split": "val"})
        self.nfeats = self._sample_set.nfeats

        custom_cfg = getattr(cfg.DATASET, dataset_name.upper())
        self.mean = torch.from_numpy(np.load(_resolve_path(str(custom_cfg.MEAN_PATH))).astype(np.float32))
        self.std = torch.from_numpy(np.load(_resolve_path(str(custom_cfg.STD_PATH))).astype(np.float32))
        self.mean_motion = torch.zeros((22, 3), dtype=torch.float32)
        self.std_motion = torch.ones((22, 3), dtype=torch.float32)

    def feats2joints(self, features):
        raise NotImplementedError(
            "Custom138DataModule does not define 138D->joints yet. "
            "Add your existing conversion function when you wire application-time skeleton recovery."
        )

    def joints2feats(self, features):
        raise NotImplementedError(
            "Custom138DataModule does not define joints->138D yet. "
            "Add your existing conversion function when needed."
        )

    def renorm4t2m(self, features):
        raise NotImplementedError(
            "Custom138DataModule does not support HumanML/T2M evaluator renormalization. "
            "Keep METRIC.TYPE empty or add a custom evaluator path."
        )
