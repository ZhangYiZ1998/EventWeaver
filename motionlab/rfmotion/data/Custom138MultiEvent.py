"""CUSTOM138 dataset and collator for ordered multi-event training.

Semantic-cache records are grouped by motion and source text line, ordered by
normalized event index, cropped from raw-30-fps motion16, converted to normalized
float32 CUSTOM138, and packaged as variable-event sequences. Groups longer than
``MAX_EVENTS`` yield every consecutive maximum-length window. This is derived
MotionLab integration code; the interface description does not claim authorship
of the underlying MotionLab framework.
"""
from __future__ import annotations

import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils import data

from .base import BASEDataModule
from .Custom138 import (
    DATASETS_ROOT, WORKSPACE_ROOT,
    _resolve_path, _motion16_to_138, _maybe_align_motion_crop,
    _crop_event_motion_from_full,
)

if str(DATASETS_ROOT) not in sys.path:
    sys.path.append(str(DATASETS_ROOT))

from newproj.data.motion_event_cache import load_motion_event_cache  # type: ignore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_key(key: str):
    """Parse a semantic-cache event key.

    Args:
        key: ``act|name|start|end|line_id|norm<index>`` string.

    Returns:
        ``(name,line_id,norm_index)`` or ``None`` for malformed keys.
    """
    parts = key.split("|")
    if len(parts) < 6:
        return None
    try:
        norm_idx = int(parts[5].replace("norm", ""))
    except ValueError:
        return None
    return parts[1], parts[4], norm_idx


def _collate_tensors_to_max(tensors: list[torch.Tensor]) -> torch.Tensor:
    """Zero-pad ``[L_i,D]`` tensors and stack them as ``[B,max_L,D]``.

    Args:
        tensors: Non-empty CPU tensor list sharing feature width and dtype.

    Returns:
        CPU tensor padded with zeros along time.
    """
    max_len = max(t.shape[0] for t in tensors)
    d = tensors[0].shape[1]
    out = torch.zeros(len(tensors), max_len, d, dtype=tensors[0].dtype)
    for i, t in enumerate(tensors):
        out[i, :t.shape[0]] = t
    return out


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class Custom138MultiEventDataset(data.Dataset):
    """Load ordered multi-event samples from a semantic event cache.

    Every item is a temporal list of N event dictionaries sorted by ``norm_idx``.
    Each event carries normalized float32 ``motion[L,138]``, text, verb, length,
    cache key, full caption, and raw-30-fps ``seg_start``. Stored cache segment
    ends originate as inclusive but are consumed by the imported CUSTOM138 crop
    helper as Python-exclusive ends, preserving the current training convention.

    Config keys under DATASET.CUSTOM138_MULTI_EVENT (all in the yaml):
        MOTION_ROOT, EVENT_CACHE_{TRAIN,VAL,TEST}, MEAN_PATH, STD_PATH,
        ALIGN_START, TARGET_PRE_FRAMES, TARGET_POST_FRAMES,
        MIN_MOTION_LENGTH, MAX_MOTION_LENGTH,
        MIN_EVENTS (default 1), MAX_EVENTS (default 6),
        USE_NORMALIZED_TEXT (default True).
    """

    def __init__(
        self,
        cfg,
        dataset_name,
        split_file=None,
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
        self.target_pre_frames = max(int(getattr(custom_cfg, "TARGET_PRE_FRAMES", 0)), 0)
        self.target_post_frames = max(int(getattr(custom_cfg, "TARGET_POST_FRAMES", 0)), 0)
        self.min_motion_length = int(getattr(custom_cfg, "MIN_MOTION_LENGTH", 1))
        self.max_motion_length = int(getattr(custom_cfg, "MAX_MOTION_LENGTH", 196))
        self.min_events = int(getattr(custom_cfg, "MIN_EVENTS", 1))
        self.max_events = int(getattr(custom_cfg, "MAX_EVENTS", 6))
        self.use_normalized_text = bool(getattr(custom_cfg, "USE_NORMALIZED_TEXT", True))

        # ── Verb isolation for two-stage LoRA training ────────────────────────
        # STAGE2_VERBS: list of target verbs handled by LoRA in Stage2.
        # VERB_ISOLATION_MODE:
        #   "none"    (default) — no filtering, use all groups.
        #   "exclude" (Stage1)  — drop any window containing a target verb, so the
        #                         backbone never sees / updates on those verbs.
        #   "only"    (Stage2)  — keep only windows containing >=1 target verb.
        # "exclude" and "only" over the same verb set form a clean partition.
        raw_stage2_verbs = getattr(custom_cfg, "STAGE2_VERBS", None) or []
        self.stage2_verbs = {
            str(v).strip() for v in raw_stage2_verbs if str(v).strip()
        }
        self.verb_isolation_mode = str(
            getattr(custom_cfg, "VERB_ISOLATION_MODE", "none")
        ).strip().lower()
        if self.verb_isolation_mode not in ("none", "exclude", "only"):
            raise ValueError(
                f"VERB_ISOLATION_MODE must be none/exclude/only, got {self.verb_isolation_mode!r}"
            )

        self.motion_root = _resolve_path(str(custom_cfg.MOTION_ROOT))
        cache_key = f"EVENT_CACHE_{self.split.upper()}"
        self.event_cache_path = _resolve_path(str(getattr(custom_cfg, cache_key)))

        self.mean = np.load(_resolve_path(str(custom_cfg.MEAN_PATH))).astype(np.float32)
        self.std = np.load(_resolve_path(str(custom_cfg.STD_PATH))).astype(np.float32)
        if self.mean.shape != (138,) or self.std.shape != (138,):
            raise ValueError(f"Expected 138D mean/std, got {self.mean.shape}, {self.std.shape}")
        self.std = np.where(np.abs(self.std) < 1e-8, 1.0, self.std).astype(np.float32)

        self.nfeats = 138
        self.groups = self._build_groups()

    def _build_groups(self) -> list[list[dict]]:
        """Build filtered consecutive event windows from the semantic cache.

        Returns:
            List of groups; every group is a temporally ordered list of event
            dictionaries. Groups above ``max_events`` contribute all consecutive
            windows rather than one random window.
        """
        payload = load_motion_event_cache(str(self.event_cache_path), split=self.split)
        raw_items = dict(payload.get("items", {}))

        # Group by (name, line_id) -> list of (norm_idx, item_dict)
        bucket: dict[tuple[str, str], list[tuple[int, dict]]] = defaultdict(list)
        for key, item in raw_items.items():
            parsed = _parse_key(key)
            if parsed is None:
                continue
            name, line_id, norm_idx = parsed
            event = item.get("event") or {}
            # Determine text
            if self.use_normalized_text:
                text = str(event.get("normalized_local_text", "") or event.get("local_text", "") or "").strip()
                verb = str(event.get("gen_verb", "") or event.get("verb", "") or "").strip()
            else:
                text = str(event.get("local_text", "") or "").strip()
                verb = str(event.get("verb", "") or "").strip()
            if not text:
                continue
            seg = item.get("seg")
            if not isinstance(seg, (list, tuple)) or len(seg) != 2:
                continue
            seg_len = max(int(seg[1]) - int(seg[0]), 0)
            if seg_len < self.min_motion_length:
                continue
            bucket[(name, line_id)].append((norm_idx, {
                "key": key,
                "name": name,
                "seg": [int(seg[0]), int(seg[1])],
                "text": text,
                "verb": verb,
                "caption": str(item.get("caption", "") or ""),
            }))

        groups = []
        for (name, line_id), entries in bucket.items():
            # Sort by norm_idx to get temporal order
            entries.sort(key=lambda x: x[0])
            items_ordered = [e[1] for e in entries]
            N = len(items_ordered)
            if N < self.min_events:
                continue
            if N <= self.max_events:
                if self._keep_window(items_ordered):
                    groups.append(items_ordered)
            else:
                # Window: add all possible consecutive windows of max_events
                for start in range(N - self.max_events + 1):
                    window = items_ordered[start: start + self.max_events]
                    if self._keep_window(window):
                        groups.append(window)
        return groups

    def _keep_window(self, window: list[dict]) -> bool:
        """Apply Stage-1/Stage-2 verb isolation to one event window.

        Args:
            window: Ordered event dictionaries containing ``verb``.

        Returns:
            In ``exclude`` mode, true only if no target verb occurs; in ``only``
            mode, true if at least one target occurs; ``none`` always keeps.
        """
        if self.verb_isolation_mode == "none" or not self.stage2_verbs:
            return True
        has_target = any(
            str(ev.get("verb", "")).strip() in self.stage2_verbs for ev in window
        )
        if self.verb_isolation_mode == "exclude":
            return not has_target
        # "only"
        return has_target

    def __len__(self):
        return len(self.groups)

    def _load_full_motion(self, name: str) -> np.ndarray:
        """Load one raw motion16 file as float32 ``[T,>=22,>=16]``.

        Raises:
            FileNotFoundError: If the named ``.npy`` does not exist.
            ValueError: If the array violates the motion16 shape contract.
        """
        path = self.motion_root / f"{name}.npy"
        if not path.is_file():
            raise FileNotFoundError(f"Missing motion file: {path}")
        m = np.load(path).astype(np.float32)
        if m.ndim != 3 or m.shape[1] < 22 or m.shape[2] < 16:
            raise ValueError(f"Unexpected motion shape {m.shape} for {path}")
        return m

    def __getitem__(self, idx: int) -> list[dict]:
        """Load and normalize all events of one temporal group.

        Args:
            idx: Group index.

        Returns:
            Ordered event dictionaries with ``text``, ``verb``, normalized
            float32 ``motion[L,138]``, ``length``, ``key``, shared ``caption``,
            and integer raw-timeline ``seg_start``. Clips are truncated to
            ``MAX_MOTION_LENGTH`` after context cropping.
        """
        group = self.groups[idx]
        name = group[0]["name"]
        full_motion = self._load_full_motion(name)

        result = []
        for ev in group:
            motion16, _ = _crop_event_motion_from_full(
                full_motion,
                ev["seg"],
                align_start_enabled=self.align_start,
                target_pre_frames=self.target_pre_frames,
                target_post_frames=self.target_post_frames,
            )
            feat138 = _motion16_to_138(motion16)
            if feat138.shape[0] > self.max_motion_length:
                feat138 = feat138[: self.max_motion_length]
            feat138 = ((feat138 - self.mean) / self.std).astype(np.float32)
            result.append({
                "text": ev["text"],
                "verb": ev["verb"],
                "motion": feat138,
                "length": int(feat138.shape[0]),
                "key": ev["key"],
                "caption": ev["caption"],
                "seg_start": int(ev["seg"][0]),
            })
        return result


# ---------------------------------------------------------------------------
# Collate
# ---------------------------------------------------------------------------

def custom138_multievent_collate(batch: list[list[dict]]) -> dict:
    """Pad variable event counts and motion lengths into a rectangular batch.

    Args:
        batch: Lists returned by ``Custom138MultiEventDataset``. Empty/``None``
            samples are removed.

    Returns:
        Dictionary containing ``texts[N][B]``, float32
        ``motions[N][B,L_n,138]``, int64 ``lengths[N][B]``, int64
        ``seg_starts[B,N]``, ``keys[N][B]``, ``verbs[N][B]``, captions, and
        int64 ``n_events[B]``. Padding events use empty strings, a one-frame
        zero motion, length 0, and segment start 0. Returns ``{}`` if all inputs
        are empty.
    """
    notnone = [b for b in batch if b is not None and len(b) > 0]
    if not notnone:
        return {}

    B = len(notnone)
    max_N = max(len(g) for g in notnone)

    # Per-event accumulators indexed [n][b]
    texts_per_event: list[list[str]] = [[] for _ in range(max_N)]
    motions_per_event: list[list[torch.Tensor]] = [[] for _ in range(max_N)]
    lengths_per_event: list[list[int]] = [[] for _ in range(max_N)]
    seg_starts_per_event: list[list[int]] = [[] for _ in range(max_N)]
    keys_per_event: list[list[str]] = [[] for _ in range(max_N)]
    verbs_per_event: list[list[str]] = [[] for _ in range(max_N)]
    captions: list[str] = []
    n_events: list[int] = []

    nfeats = notnone[0][0]["motion"].shape[1]

    for g in notnone:
        n_events.append(len(g))
        captions.append(g[0]["caption"])
        for n in range(max_N):
            if n < len(g):
                ev = g[n]
                texts_per_event[n].append(ev["text"])
                motions_per_event[n].append(torch.tensor(ev["motion"]).float())
                lengths_per_event[n].append(ev["length"])
                seg_starts_per_event[n].append(ev.get("seg_start", 0))
                keys_per_event[n].append(ev["key"])
                verbs_per_event[n].append(ev["verb"])
            else:
                # Padding event: zero motion of length 1 (length=0 masks it out)
                texts_per_event[n].append("")
                motions_per_event[n].append(torch.zeros(1, nfeats))
                lengths_per_event[n].append(0)
                seg_starts_per_event[n].append(0)
                keys_per_event[n].append("")
                verbs_per_event[n].append("")

    # Stack per-event motions to [B, max_L_n, nfeats]
    motions_stacked = [
        _collate_tensors_to_max(motions_per_event[n])
        for n in range(max_N)
    ]
    lengths_tensors = [
        torch.tensor(lengths_per_event[n], dtype=torch.long)
        for n in range(max_N)
    ]
    # seg_starts: list[N][B] → transpose to [B, N] then tensor
    seg_starts_tensor = torch.tensor(
        list(zip(*seg_starts_per_event)), dtype=torch.long
    )  # [B, N_max]

    return {
        "texts": texts_per_event,          # list[N_max][B] of str
        "motions": motions_stacked,         # list[N_max] of Tensor[B, L, 138]
        "lengths": lengths_tensors,         # list[N_max] of LongTensor[B]
        "seg_starts": seg_starts_tensor,    # LongTensor[B, N_max]
        "keys": keys_per_event,            # list[N_max][B] of str
        "verbs": verbs_per_event,          # list[N_max][B] of str
        "captions": captions,              # list[B] of str
        "n_events": torch.tensor(n_events, dtype=torch.long),  # [B]
    }


# ---------------------------------------------------------------------------
# DataModule
# ---------------------------------------------------------------------------

class Custom138MultiEventDataModule(BASEDataModule):
    """Lightning DataModule for ordered CUSTOM138 multi-event batches.

    The inherited loader machinery is forced to use
    :func:`custom138_multievent_collate`, regardless of the optional constructor
    argument. Public shape attributes are ``nfeats=138`` and ``njoints=22``;
    float32 torch ``mean/std[138]`` are loaded for downstream denormalization.
    Joint conversion and HumanML evaluator renormalization are unsupported.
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
            collate_fn=custom138_multievent_collate,
        )
        self.save_hyperparameters(logger=False)
        self.name = dataset_name
        self.cfg = cfg
        self.phase = phase
        self.njoints = 22
        self.Dataset = Custom138MultiEventDataset
        self._sample_set = self.get_sample_set(overrides={"split": "val"})
        self.nfeats = self._sample_set.nfeats

        custom_cfg = getattr(cfg.DATASET, dataset_name.upper())
        self.mean = torch.from_numpy(
            np.load(_resolve_path(str(custom_cfg.MEAN_PATH))).astype(np.float32)
        )
        self.std = torch.from_numpy(
            np.load(_resolve_path(str(custom_cfg.STD_PATH))).astype(np.float32)
        )

    def feats2joints(self, features):
        raise NotImplementedError

    def joints2feats(self, features):
        raise NotImplementedError

    def renorm4t2m(self, features):
        raise NotImplementedError
