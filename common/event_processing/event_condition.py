"""Build event-modifier conditioning tensors for motion and judge models.

The public helpers convert parsed event dictionaries into a fixed batch contract. Text is
represented by frozen CLIP features (optionally served from an embedding bank), while
structured slots are represented by stable hashed token IDs.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import clip
import torch
from torch import nn


PAD_ID = 0
TEXT_BANK_MISSING_ID = -1
_TEXT_BANK_LOOKUP_CACHE: Dict[str, Tuple[Dict[str, int], int]] = {}


@dataclass
class EventConditionConfig:
    """Configuration for the optional event-modifier conditioning branch."""
    enabled: bool = False
    event_dim: int = 128
    text_hash_size: int = 8192
    slot_hash_size: int = 4096
    text_emb_dim: int = 128
    slot_emb_dim: int = 128
    text_hidden_dim: int = 128
    mlp_hidden_dim: int = 256
    text_max_tokens: int = 24
    slot_max_tokens: int = 20
    null_event_prob: float = 0.2
    force_null_event: bool = False
    stage1_broadcast_gcond_to_all_parts: bool = False
    use_gate: bool = False
    clip_model: str = "ViT-L/14@336px"
    text_embed_cache_path: str = ""

    @classmethod
    def from_obj(cls, obj: Any) -> "EventConditionConfig":
        """Coerce a mapping or attribute object into an event-condition config.

        ``None`` disables conditioning. Objects that omit ``enabled`` are treated as
        enabled, preserving the historical config behavior.
        """
        if obj is None:
            return cls(enabled=False)
        if isinstance(obj, cls):
            return obj
        keys = cls.__dataclass_fields__.keys()
        vals = {}
        for k in keys:
            if isinstance(obj, dict):
                if k in obj:
                    vals[k] = obj[k]
            elif hasattr(obj, k):
                vals[k] = getattr(obj, k)
        if "enabled" not in vals:
            vals["enabled"] = True
        return cls(**vals)


def _stable_hash(text: str, num_buckets: int) -> int:
    if num_buckets <= 1:
        return 1
    h = hashlib.sha1(text.encode("utf-8")).hexdigest()
    return (int(h[:8], 16) % (num_buckets - 1)) + 1


def _slot_tokens(event: Dict[str, Any]) -> List[str]:
    slots = dict(event.get("slots", {}) or {})
    out: List[str] = []
    single_keys = ["side", "direction", "target_relation", "target", "effector"]
    for k in single_keys:
        v = slots.get(k, None)
        if v is None or v == "":
            continue
        out.append(f"{k}={str(v).lower()}")
    for k in ("manner", "body_parts"):
        vals = slots.get(k, None)
        if vals is None:
            continue
        if not isinstance(vals, (list, tuple)):
            vals = [vals]
        for v in vals:
            if v is None or v == "":
                continue
            out.append(f"{k}={str(v).lower()}")
    return out


def make_null_event() -> Dict[str, Any]:
    """Return the canonical parsed-event placeholder for unconditional examples."""
    return {
        "verb": "",
        "trigger_lemma": "",
        "trigger_idx": -1,
        "local_text": "",
        "modifier_text": "",
        "parts_hint": [],
        "relation_to_prev": None,
        "slots": {},
        "is_null_event": True,
    }


def _condition_text(ev: Dict[str, Any]) -> str:
    if "modifier_text" in ev:
        return str(ev.get("modifier_text", "") or "").strip()
    return str(ev.get("local_text", "") or "").strip()


def _get_text_bank_lookup(path: str) -> Tuple[Dict[str, int], int]:
    key = str(path or "").strip()
    if not key:
        return {}, 0
    cached = _TEXT_BANK_LOOKUP_CACHE.get(key, None)
    if cached is not None:
        return cached
    bank = ModifierTextClipEncoder._maybe_load_bank(key)
    if bank is None:
        lookup = ({}, 0)
    else:
        texts = [str(x) for x in bank["texts"]]
        lookup = ({t: i for i, t in enumerate(texts)}, len(texts))
    _TEXT_BANK_LOOKUP_CACHE[key] = lookup
    return lookup


def prepare_event_condition_item(
    event: Optional[Dict[str, Any]],
    *,
    text_embed_cache_path: str,
    slot_hash_size: int,
    slot_max_tokens: int,
) -> Dict[str, Any]:
    """Attach cache and hashed-slot metadata to one parsed event.

    Args:
        event: Parsed event mapping, or ``None`` for the canonical null event.
        text_embed_cache_path: Optional ``torch.load`` bank with ``texts`` and float
            ``embeddings`` shaped ``[N, D_clip]``. Missing nonempty paths raise.
        slot_hash_size: Number of embedding buckets, including padding ID 0.
        slot_max_tokens: Maximum number of slot tokens retained.

    Returns:
        A shallow event copy with ``_modifier_text_bank_idx`` (``-1`` on a cache miss),
        ``_slot_ids_precomputed`` (``list[int]`` of length ``slot_max_tokens``), and the
        parallel boolean ``_slot_mask_precomputed``.
    """
    ev = make_null_event() if event is None else dict(event)
    modifier_text = _condition_text(ev)
    text_to_idx, bank_size = _get_text_bank_lookup(text_embed_cache_path)
    bank_idx = TEXT_BANK_MISSING_ID
    if modifier_text and bank_size > 0:
        bank_idx = int(text_to_idx.get(modifier_text, TEXT_BANK_MISSING_ID))

    slot_tokens = _slot_tokens(ev)
    slot_ids: List[int] = [0] * int(slot_max_tokens)
    slot_mask: List[bool] = [False] * int(slot_max_tokens)
    for j, tok in enumerate(slot_tokens[:slot_max_tokens]):
        slot_ids[j] = int(_stable_hash(tok, slot_hash_size))
        slot_mask[j] = True

    ev["_modifier_text_bank_idx"] = int(bank_idx)
    ev["_slot_ids_precomputed"] = slot_ids
    ev["_slot_mask_precomputed"] = slot_mask
    return ev


def collate_motion_events(
    events: Sequence[Optional[Dict[str, Any]]],
    *,
    text_hash_size: int,
    slot_hash_size: int,
    text_max_tokens: int,
    slot_max_tokens: int,
) -> Dict[str, Any]:
    """Collate parsed events into the fixed conditioning-batch schema.

    Args:
        events: Sequence of parsed event mappings or ``None`` placeholders.
        text_hash_size: Legacy compatibility argument; currently ignored.
        slot_hash_size: Hash-bucket count used when slot IDs were not precomputed.
        text_max_tokens: Legacy compatibility argument; currently ignored.
        slot_max_tokens: Width ``S`` of slot tensors.

    Returns:
        ``modifier_texts`` (length ``B``), ``modifier_text_bank_idx`` (int64 ``[B]``;
        ``-1`` means unavailable), ``text_nonempty_mask`` (bool ``[B]``), ``slot_ids``
        (int64 ``[B,S]``), ``slot_mask`` (bool ``[B,S]``), and ``null_mask`` (bool
        ``[B]``). True mask entries denote valid content.
    """
    del text_hash_size, text_max_tokens  # legacy args kept for interface compatibility
    batch = len(events)
    slot_ids = torch.zeros(batch, slot_max_tokens, dtype=torch.long)
    slot_mask = torch.zeros(batch, slot_max_tokens, dtype=torch.bool)
    modifier_text_bank_idx = torch.full((batch,), TEXT_BANK_MISSING_ID, dtype=torch.long)
    null_mask = torch.zeros(batch, dtype=torch.bool)
    text_nonempty_mask = torch.zeros(batch, dtype=torch.bool)
    modifier_texts: List[str] = []

    for i, event in enumerate(events):
        ev = make_null_event() if event is None else dict(event)
        is_null = bool(ev.get("is_null_event", False))
        if is_null:
            null_mask[i] = True
        modifier_text = _condition_text(ev)
        modifier_texts.append(modifier_text)
        if modifier_text:
            text_nonempty_mask[i] = True
        bank_idx = ev.get("_modifier_text_bank_idx", ev.get("modifier_text_bank_idx", TEXT_BANK_MISSING_ID))
        try:
            bank_idx = int(bank_idx)
        except Exception:
            bank_idx = TEXT_BANK_MISSING_ID
        if modifier_text and bank_idx >= 0:
            modifier_text_bank_idx[i] = bank_idx

        pre_slot_ids = ev.get("_slot_ids_precomputed", None)
        pre_slot_mask = ev.get("_slot_mask_precomputed", None)
        if pre_slot_ids is not None and pre_slot_mask is not None:
            n = min(int(slot_max_tokens), len(pre_slot_ids), len(pre_slot_mask))
            if n > 0:
                slot_ids[i, :n] = torch.as_tensor(pre_slot_ids[:n], dtype=torch.long)
                slot_mask[i, :n] = torch.as_tensor(pre_slot_mask[:n], dtype=torch.bool)
        else:
            slot_tokens = _slot_tokens(ev)

            if (not modifier_text) and len(slot_tokens) == 0:
                null_mask[i] = True

            for j, tok in enumerate(slot_tokens[:slot_max_tokens]):
                slot_ids[i, j] = _stable_hash(tok, slot_hash_size)
                slot_mask[i, j] = True
        if (not modifier_text) and (not bool(slot_mask[i].any())):
            null_mask[i] = True

    return {
        "modifier_texts": modifier_texts,
        "modifier_text_bank_idx": modifier_text_bank_idx,
        "text_nonempty_mask": text_nonempty_mask,
        "slot_ids": slot_ids,
        "slot_mask": slot_mask,
        "null_mask": null_mask,
    }


def event_batch_to_device(event_batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    """Move tensor values in an event batch to ``device`` without mutating the input."""
    return {
        k: v.to(device=device) if torch.is_tensor(v) else v
        for k, v in event_batch.items()
    }


def apply_null_event_dropout(
    event_batch: Dict[str, Any],
    *,
    drop_prob: float,
    training: bool,
) -> Dict[str, Any]:
    """Randomly replace complete conditioning rows by null events during training.

    Tensor and list values are cloned only when at least one row is dropped. ``drop_prob``
    is applied independently per batch row; existing null rows remain null.
    """
    if (not training) or drop_prob <= 0.0:
        return event_batch
    null_mask = event_batch["null_mask"]
    B = int(null_mask.shape[0])
    if B <= 0:
        return event_batch
    drop = torch.bernoulli(
        torch.full((B,), float(drop_prob), device=null_mask.device, dtype=torch.float32)
    ).bool()
    if not bool(drop.any()):
        return event_batch
    out: Dict[str, Any] = {}
    for k, v in event_batch.items():
        if torch.is_tensor(v):
            out[k] = v.clone()
        elif isinstance(v, list):
            out[k] = list(v)
        else:
            out[k] = v
    if "modifier_texts" in out:
        for idx in torch.nonzero(drop, as_tuple=False).view(-1).tolist():
            out["modifier_texts"][int(idx)] = ""
    if "text_nonempty_mask" in out:
        out["text_nonempty_mask"][drop] = False
    if "modifier_text_bank_idx" in out:
        out["modifier_text_bank_idx"][drop] = TEXT_BANK_MISSING_ID
    for key in ("slot_ids",):
        if key in out:
            out[key][drop] = 0
    for key in ("slot_mask",):
        if key in out:
            out[key][drop] = False
    out["null_mask"][drop] = True
    return out


def force_null_event_batch(event_batch: Dict[str, Any]) -> Dict[str, Any]:
    """Return a cloned conditioning batch with every row made unconditional."""
    null_mask = event_batch["null_mask"]
    B = int(null_mask.shape[0])
    if B <= 0:
        return event_batch
    out: Dict[str, Any] = {}
    for k, v in event_batch.items():
        if torch.is_tensor(v):
            out[k] = v.clone()
        elif isinstance(v, list):
            out[k] = list(v)
        else:
            out[k] = v
    if "modifier_texts" in out:
        out["modifier_texts"] = [""] * B
    if "text_nonempty_mask" in out:
        out["text_nonempty_mask"].fill_(False)
    if "modifier_text_bank_idx" in out:
        out["modifier_text_bank_idx"].fill_(TEXT_BANK_MISSING_ID)
    if "slot_ids" in out:
        out["slot_ids"].zero_()
    if "slot_mask" in out:
        out["slot_mask"].fill_(False)
    out["null_mask"].fill_(True)
    return out


class ModifierTextClipEncoder(nn.Module):
    """Encode modifier text with frozen CLIP features and a trainable projection.

    A configured embedding bank is preferred, followed by an in-memory runtime cache and
    online CLIP encoding. CLIP model weights are intentionally excluded from checkpoints.
    """
    CLIP_DIM_HINTS = {
        "ViT-B/32": 512,
        "ViT-B/16": 512,
        "ViT-L/14": 768,
        "ViT-L/14@336px": 768,
    }

    def __init__(self, cfg: EventConditionConfig):
        super().__init__()
        self.cfg = cfg
        self.clip_model_name = str(cfg.clip_model)
        bank = self._maybe_load_bank(str(cfg.text_embed_cache_path or "").strip())
        self.clip_dim = int(bank["embeddings"].shape[-1]) if bank is not None else self._infer_clip_dim(self.clip_model_name)
        self.text_proj = nn.Sequential(
            nn.LayerNorm(self.clip_dim),
            nn.Linear(self.clip_dim, cfg.text_hidden_dim),
            nn.SiLU(),
        )
        self._clip_model = None
        self._clip_device = None
        self._runtime_cache: Dict[str, torch.Tensor] = {}
        self._text_to_idx: Dict[str, int] = {}
        self._precomputed_embeddings_cpu: Optional[torch.Tensor] = None
        if bank is not None:
            texts = [str(x) for x in bank["texts"]]
            self._text_to_idx = {t: i for i, t in enumerate(texts)}
            self._precomputed_embeddings_cpu = bank["embeddings"].cpu().float()

    @classmethod
    def _infer_clip_dim(cls, clip_model_name: str) -> int:
        if clip_model_name in cls.CLIP_DIM_HINTS:
            return int(cls.CLIP_DIM_HINTS[clip_model_name])
        model, _ = clip.load(clip_model_name, device="cpu", jit=False)
        dim = int(model.ln_final.weight.shape[0])
        del model
        return dim

    @staticmethod
    def _maybe_load_bank(path: str) -> Optional[Dict[str, Any]]:
        if not path:
            return None
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing EVENTCOND.text_embed_cache_path: {path}")
        bank = torch.load(path, map_location="cpu")
        if not isinstance(bank, dict) or "texts" not in bank or "embeddings" not in bank:
            raise ValueError(f"Invalid text embedding bank: {path}")
        return bank

    def _ensure_clip_model(self, device: torch.device):
        if self._clip_model is not None and self._clip_device == str(device):
            return self._clip_model
        model, _ = clip.load(self.clip_model_name, device=device, jit=False)
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        self._clip_model = model
        self._clip_device = str(device)
        return model

    def state_dict(self, destination=None, prefix="", keep_vars=False):
        """Return trainable state while excluding lazily attached frozen CLIP weights."""
        state = super().state_dict(destination=destination, prefix=prefix, keep_vars=keep_vars)
        clip_prefix = f"{prefix}_clip_model."
        for key in [k for k in list(state.keys()) if k.startswith(clip_prefix)]:
            state.pop(key, None)
        return state

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Discard legacy serialized CLIP keys before normal PyTorch state restoration."""
        clip_prefix = f"{prefix}_clip_model."
        for key in [k for k in list(state_dict.keys()) if k.startswith(clip_prefix)]:
            state_dict.pop(key, None)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def _encode_online(self, texts: Sequence[str], device: torch.device) -> torch.Tensor:
        clean = [t if str(t).strip() else " " for t in texts]
        model = self._ensure_clip_model(device)
        with torch.no_grad():
            toks = clip.tokenize(list(clean), truncate=True).to(device)
            emb = model.encode_text(toks).float()
        return emb

    def _lookup_or_encode(
        self,
        texts: Sequence[str],
        device: torch.device,
        text_bank_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = len(texts)
        out = torch.zeros(B, self.clip_dim, device=device, dtype=torch.float32)
        nonempty_pos = [i for i, t in enumerate(texts) if str(t).strip()]
        if not nonempty_pos:
            return out

        remaining_nonempty_pos = list(nonempty_pos)
        if text_bank_idx is not None and self._precomputed_embeddings_cpu is not None:
            idx_cpu = text_bank_idx.detach().to(device="cpu", dtype=torch.long)
            valid = (idx_cpu >= 0) & (idx_cpu < int(self._precomputed_embeddings_cpu.shape[0]))
            valid_pos = torch.nonzero(valid, as_tuple=False).view(-1)
            if int(valid_pos.numel()) > 0:
                cached = self._precomputed_embeddings_cpu[idx_cpu[valid_pos]].to(device=device, dtype=torch.float32)
                out[valid_pos.to(device=device, dtype=torch.long)] = cached
                valid_pos_set = set(valid_pos.tolist())
                remaining_nonempty_pos = [i for i in remaining_nonempty_pos if i not in valid_pos_set]
        if not remaining_nonempty_pos:
            return out

        missing_pos: List[int] = []
        missing_texts: List[str] = []
        cached_pos: List[int] = []
        cached_tensors: List[torch.Tensor] = []

        for pos in remaining_nonempty_pos:
            text = str(texts[pos]).strip()
            idx = self._text_to_idx.get(text, None)
            if idx is not None and self._precomputed_embeddings_cpu is not None:
                cached_pos.append(pos)
                cached_tensors.append(self._precomputed_embeddings_cpu[int(idx)])
                continue
            runtime = self._runtime_cache.get(text, None)
            if runtime is not None:
                cached_pos.append(pos)
                cached_tensors.append(runtime)
                continue
            missing_pos.append(pos)
            missing_texts.append(text)

        if cached_pos:
            cached = torch.stack(cached_tensors, dim=0).to(device=device, dtype=torch.float32)
            out[torch.as_tensor(cached_pos, device=device, dtype=torch.long)] = cached

        if missing_pos:
            encoded = self._encode_online(missing_texts, device=device)
            out[torch.as_tensor(missing_pos, device=device, dtype=torch.long)] = encoded
            for text, emb in zip(missing_texts, encoded.detach().cpu()):
                self._runtime_cache[str(text)] = emb.float()
        return out

    def forward(
        self,
        modifier_texts: Sequence[str],
        *,
        device: torch.device,
        text_bank_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Project modifier texts to conditioning features.

        Args:
            modifier_texts: Sequence of ``B`` strings; blank strings map to zero CLIP
                features before projection.
            device: Device on which lookup or encoding is performed.
            text_bank_idx: Optional int tensor ``[B]`` into the precomputed bank; invalid
                entries fall back to text lookup or online encoding.

        Returns:
            Float tensor shaped ``[B, text_hidden_dim]``.
        """
        clip_feat = self._lookup_or_encode(modifier_texts, device=device, text_bank_idx=text_bank_idx)
        return self.text_proj(clip_feat)


class EventEncoder(nn.Module):
    """Fuse modifier-text, structured-slot, and null indicators per event."""
    def __init__(self, cfg: EventConditionConfig):
        super().__init__()
        self.cfg = cfg
        self.text_encoder = ModifierTextClipEncoder(cfg)
        self.slot_embedding = nn.Embedding(cfg.slot_hash_size, cfg.slot_emb_dim, padding_idx=PAD_ID)
        self.slot_proj = nn.Sequential(
            nn.Linear(cfg.slot_emb_dim, cfg.text_hidden_dim),
            nn.SiLU(),
            nn.Linear(cfg.text_hidden_dim, cfg.text_hidden_dim),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(cfg.text_hidden_dim * 2 + 1, cfg.mlp_hidden_dim),
            nn.SiLU(),
            nn.Linear(cfg.mlp_hidden_dim, cfg.event_dim),
        )

    @staticmethod
    def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected [B,T,D], got {tuple(x.shape)}")
        w = mask.to(dtype=x.dtype).unsqueeze(-1)
        den = w.sum(dim=1).clamp_min(1.0)
        return (x * w).sum(dim=1) / den

    def forward(self, event_batch: Dict[str, Any]) -> torch.Tensor:
        """Encode a collated event batch as float features shaped ``[B, event_dim]``."""
        slot_ids = event_batch["slot_ids"]
        slot_mask = event_batch["slot_mask"]
        null_mask = event_batch["null_mask"].to(dtype=torch.float32).unsqueeze(-1)
        text_nonempty_mask = event_batch["text_nonempty_mask"].to(dtype=torch.float32).unsqueeze(-1)
        device = slot_ids.device

        text_feat = self.text_encoder(
            event_batch.get("modifier_texts", []),
            device=device,
            text_bank_idx=event_batch.get("modifier_text_bank_idx", None),
        )
        text_feat = text_feat * text_nonempty_mask

        slot_emb = self.slot_embedding(slot_ids)
        slot_mean = self._masked_mean(slot_emb, slot_mask)
        slot_feat = self.slot_proj(slot_mean)

        feat = torch.cat([text_feat, slot_feat, null_mask], dim=-1)
        return self.out_proj(feat)


class ModifierConditioner(nn.Module):
    """Apply null-conditioning policy and expose the event vector as ``gcond``."""
    def __init__(self, cfg: EventConditionConfig):
        super().__init__()
        self.cfg = EventConditionConfig.from_obj(cfg)
        if not self.cfg.enabled:
            raise ValueError("ModifierConditioner requires EVENTCOND.enabled=true.")
        self.encoder = EventEncoder(self.cfg)

    def forward(
        self,
        event_batch: Dict[str, Any],
        *,
        dtype: torch.dtype = torch.float32,
        device: Optional[torch.device] = None,
        training: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Condition one collated event batch.

        Args:
            event_batch: Schema returned by :func:`collate_motion_events`.
            dtype: Output dtype for ``gcond``.
            device: Target device, defaulting to this module's parameter device.
            training: Optional dropout override; ``None`` follows ``self.training``.

        Returns:
            ``{"gcond": tensor[B,event_dim], "event_batch": processed_batch}``, where
            ``processed_batch`` includes any forced or sampled null rows.
        """
        if device is None:
            device = next(self.parameters()).device
        event_batch = event_batch_to_device(event_batch, device=device)
        if bool(self.cfg.force_null_event):
            event_batch = force_null_event_batch(event_batch)
        else:
            apply_dropout = self.training if training is None else bool(training)
            event_batch = apply_null_event_dropout(
                event_batch,
                drop_prob=float(self.cfg.null_event_prob),
                training=apply_dropout,
            )
        gcond = self.encoder(event_batch).to(device=device, dtype=dtype)
        return {
            "gcond": gcond,
            "event_batch": event_batch,
        }
