"""Legacy single-event duration predictor and its training/inference contracts.

Durations are raw frame counts at the dataset frame rate (30 fps in the released configs).
The model predicts a residual in natural-log frame space over a median per-verb prior.
"""

import math
import os
import statistics
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import clip
import torch
import torch.nn as nn
import torch.nn.functional as F

from newproj.data.motion_event_cache import load_motion_event_cache
from newproj.text_event_dura_utils import (
    BODY_PART_VOCAB,
    DIRECTION_VOCAB,
    EFFECTOR_VOCAB,
    MANNER_VOCAB,
    PART4_VOCAB,
    SIDE_VOCAB,
    TARGET_RELATION_VOCAB,
    duration_from_seg,
)

UNKNOWN_VERB_KEY = "__global__"
FIELD_CLS = 0
FIELD_VERB = 1
FIELD_MODIFIER = 2
FIELD_SIDE = 3
FIELD_DIRECTION = 4
FIELD_TARGET_RELATION = 5
FIELD_EFFECTOR = 6
FIELD_BODY_PART = 7
FIELD_MANNER = 8
FIELD_PART_HINT = 9
NUM_FIELD_TYPES = 10
BODY_PART_NONE_IDX = len(BODY_PART_VOCAB)
MANNER_NONE_IDX = len(MANNER_VOCAB)
PART_HINT_NONE_IDX = len(PART4_VOCAB)

SIDE_TO_IDX = {v: i for i, v in enumerate(SIDE_VOCAB)}
DIR_TO_IDX = {v: i for i, v in enumerate(DIRECTION_VOCAB)}
TARGET_REL_TO_IDX = {v: i for i, v in enumerate(TARGET_RELATION_VOCAB)}
EFFECTOR_TO_IDX = {v: i for i, v in enumerate(EFFECTOR_VOCAB)}
BODY_PART_TO_IDX = {v: i for i, v in enumerate(BODY_PART_VOCAB)}
MANNER_TO_IDX = {v: i for i, v in enumerate(MANNER_VOCAB)}
PART_TO_IDX = {v: i for i, v in enumerate(PART4_VOCAB)}


def build_event_duration_prior_stats(cache_path: str) -> Dict[str, Any]:
    """Build median log-duration priors from a motion-event cache.

    Args:
        cache_path: Cache file accepted by ``load_motion_event_cache``. Stored segment
            endpoints are interpreted by ``duration_from_seg`` (inclusive end).

    Returns:
        ``verb_prior_log_dura`` and ``verb_counts`` mappings plus
        ``global_prior_log_dura``. Log durations are natural logs of frame counts.

    Raises:
        FileNotFoundError: If ``cache_path`` does not exist.
        RuntimeError: If the cache contains no positive event duration.
    """
    cache_path = str(cache_path)
    if not os.path.exists(cache_path):
        raise FileNotFoundError(cache_path)

    payload = load_motion_event_cache(cache_path)
    by_verb: Dict[str, list] = {}
    all_logs = []
    for item in payload.get("items", {}).values():
        event = item.get("event", {}) or {}
        seg = item.get("seg", None)
        if not event or seg is None:
            continue
        verb = str(event.get("verb", "")).strip().lower()
        if not verb:
            continue
        dura = duration_from_seg(seg)
        if dura <= 0:
            continue
        log_dura = math.log(float(dura))
        by_verb.setdefault(verb, []).append(log_dura)
        all_logs.append(log_dura)

    if not all_logs:
        raise RuntimeError(f"No valid event durations in {cache_path}")

    priors = {verb: float(statistics.median(vals)) for verb, vals in by_verb.items() if vals}
    counts = {verb: int(len(vals)) for verb, vals in by_verb.items() if vals}
    global_prior = float(statistics.median(all_logs))
    priors[UNKNOWN_VERB_KEY] = global_prior
    return {
        "verb_prior_log_dura": priors,
        "verb_counts": counts,
        "global_prior_log_dura": global_prior,
    }


def build_event_duration_verb_vocab(cache_path: str) -> Dict[str, Any]:
    """Build a deterministic lowercase verb vocabulary from a motion-event cache.

    Returns ``verb_to_idx``, sorted ``idx_to_verb``, and ``unk_idx=len(idx_to_verb)``.
    """
    cache_path = str(cache_path)
    if not os.path.exists(cache_path):
        raise FileNotFoundError(cache_path)
    payload = load_motion_event_cache(cache_path)
    verbs = sorted(
        {
            str((item.get("event", {}) or {}).get("verb", "")).strip().lower()
            for item in payload.get("items", {}).values()
            if str((item.get("event", {}) or {}).get("verb", "")).strip()
        }
    )
    verb_to_idx = {verb: idx for idx, verb in enumerate(verbs)}
    unk_idx = len(verbs)
    return {
        "verb_to_idx": verb_to_idx,
        "idx_to_verb": verbs,
        "unk_idx": unk_idx,
    }


def resolve_verb_prior_log_dura(prior_stats: Mapping[str, Any], verb: Any) -> float:
    """Look up a verb's natural-log frame prior, falling back to ``__global__``."""
    priors = prior_stats.get("verb_prior_log_dura", prior_stats)
    if not isinstance(priors, Mapping):
        raise TypeError("prior_stats must contain a mapping under 'verb_prior_log_dura'")
    default = float(priors.get(UNKNOWN_VERB_KEY, 0.0))
    key = str(verb).strip().lower() if verb is not None else ""
    return float(priors.get(key, default))


def _lookup(mapping: Dict[str, int], value: Any, default: str = "none") -> int:
    key = str(value).strip().lower() if value is not None else default
    return int(mapping.get(key, mapping[default]))


def _pad_index_sequences(seqs: Sequence[Sequence[int]], pad_value: int) -> Tuple[torch.Tensor, torch.Tensor]:
    batch_size = len(seqs)
    max_len = max((len(seq) for seq in seqs), default=0)
    if max_len <= 0:
        max_len = 1
    ids = torch.full((batch_size, max_len), int(pad_value), dtype=torch.long)
    mask = torch.zeros((batch_size, max_len), dtype=torch.bool)
    for i, seq in enumerate(seqs):
        if not seq:
            continue
        n = len(seq)
        ids[i, :n] = torch.tensor(list(seq), dtype=torch.long)
        mask[i, :n] = True
    return ids, mask


def collate_event_dura_records(
    batch: Sequence[Dict[str, Any]],
    *,
    verb_to_idx: Optional[Mapping[str, int]] = None,
    unk_verb_idx: Optional[int] = None,
) -> Dict[str, Any]:
    """Collate independent event records for :class:`EventDuraPredictor`.

    Args:
        batch: Records containing ``event``, ``event_dura`` in frames, and optional
            identity metadata and ``verb_prior_log_dura``.
        verb_to_idx: Optional lowercase-verb vocabulary used when records omit ``verb_id``.
        unk_verb_idx: Unknown-verb ID paired with ``verb_to_idx``.

    Returns:
        A dictionary of float32 ``[B]`` duration/prior tensors, int64 ``[B]`` categorical
        tensors, padded int64 ``[B,S]`` body/manner/part IDs with parallel bool masks where
        true means valid, and unmodified text/identity lists.

    Raises:
        ValueError: If a record omits ``verb_id`` and no vocabulary fallback is supplied.
    """
    B = len(batch)
    verb_ids = torch.zeros(B, dtype=torch.long)
    side_ids = torch.zeros(B, dtype=torch.long)
    direction_ids = torch.zeros(B, dtype=torch.long)
    target_relation_ids = torch.zeros(B, dtype=torch.long)
    effector_ids = torch.zeros(B, dtype=torch.long)
    event_dura = torch.zeros(B, dtype=torch.float32)
    verb_prior_log_dura = torch.zeros(B, dtype=torch.float32)

    modifier_texts: List[str] = []
    names: List[str] = []
    line_indices: List[int] = []
    verbs: List[str] = []
    body_part_seqs: List[List[int]] = []
    manner_seqs: List[List[int]] = []
    parts_hint_seqs: List[List[int]] = []

    for i, rec in enumerate(batch):
        event = rec["event"]
        slots = event.get("slots", {}) or {}
        verb = str(rec.get("verb", event.get("verb", ""))).strip().lower()
        verbs.append(verb)
        names.append(str(rec.get("name", "")))
        line_indices.append(int(rec.get("source_line_idx", -1)))
        modifier_texts.append(str(event.get("modifier_text", "")))
        event_dura[i] = float(rec["event_dura"])
        verb_prior_log_dura[i] = float(rec.get("verb_prior_log_dura", 0.0))

        if "verb_id" in rec:
            verb_ids[i] = int(rec["verb_id"])
        else:
            if verb_to_idx is None or unk_verb_idx is None:
                raise ValueError("verb_id missing and no verb vocab was provided to collate_event_dura_records")
            verb_ids[i] = int(verb_to_idx.get(verb, int(unk_verb_idx)))

        side_ids[i] = _lookup(SIDE_TO_IDX, slots.get("side"))
        direction_ids[i] = _lookup(DIR_TO_IDX, slots.get("direction"))
        target_relation_ids[i] = _lookup(TARGET_REL_TO_IDX, slots.get("target_relation"))
        effector_ids[i] = _lookup(EFFECTOR_TO_IDX, slots.get("effector"))

        body_part_seqs.append([
            int(BODY_PART_TO_IDX[p])
            for p in [str(x).strip().lower() for x in (slots.get("body_parts", []) or [])]
            if p in BODY_PART_TO_IDX
        ])
        manner_seqs.append([
            int(MANNER_TO_IDX[m])
            for m in [str(x).strip().lower() for x in (slots.get("manner", []) or [])]
            if m in MANNER_TO_IDX
        ])
        parts_hint_seqs.append([
            int(PART_TO_IDX[p])
            for p in [str(x).strip().lower() for x in (event.get("parts_hint", []) or [])]
            if p in PART_TO_IDX
        ])

    body_part_ids, body_part_mask = _pad_index_sequences(body_part_seqs, BODY_PART_NONE_IDX)
    manner_ids, manner_mask = _pad_index_sequences(manner_seqs, MANNER_NONE_IDX)
    parts_hint_ids, parts_hint_mask = _pad_index_sequences(parts_hint_seqs, PART_HINT_NONE_IDX)

    return {
        "verb_ids": verb_ids,
        "modifier_texts": modifier_texts,
        "event_dura": event_dura,
        "verb_prior_log_dura": verb_prior_log_dura,
        "side_ids": side_ids,
        "direction_ids": direction_ids,
        "target_relation_ids": target_relation_ids,
        "effector_ids": effector_ids,
        "body_part_ids": body_part_ids,
        "body_part_mask": body_part_mask,
        "manner_ids": manner_ids,
        "manner_mask": manner_mask,
        "parts_hint_ids": parts_hint_ids,
        "parts_hint_mask": parts_hint_mask,
        "names": names,
        "line_indices": line_indices,
        "verbs": verbs,
    }


def event_dura_residual_loss(
    pred_delta_log_dura: torch.Tensor,
    verb_prior_log_dura: torch.Tensor,
    event_dura: torch.Tensor,
    *,
    residual_weight_alpha: float = 1.0,
    residual_weight_clip: float = 1.5,
) -> Dict[str, torch.Tensor]:
    """Compute weighted Smooth-L1 residual loss in natural-log frame space.

    Args:
        pred_delta_log_dura: Predicted log-duration residual, shape ``[B]``.
        verb_prior_log_dura: Natural-log per-verb prior in frames, shape ``[B]``.
        event_dura: Ground-truth frame counts, shape ``[B]``; values are clamped to 1
            only when taking the logarithm.
        residual_weight_alpha: Scale applied to absolute target residuals.
        residual_weight_clip: Maximum residual magnitude used in sample weights.

    Returns:
        Scalar ``loss`` and MAE diagnostics, plus detached predicted durations and log
        durations shaped ``[B]``.
    """
    gt_log = torch.log(event_dura.clamp_min(1.0))
    delta_target = gt_log - verb_prior_log_dura
    per_sample = F.smooth_l1_loss(pred_delta_log_dura, delta_target, reduction="none")
    weights = 1.0 + float(residual_weight_alpha) * delta_target.abs().clamp(max=float(residual_weight_clip))
    loss = (per_sample * weights).mean()
    pred_log = verb_prior_log_dura + pred_delta_log_dura
    pred = torch.exp(pred_log)
    prior_pred = torch.exp(verb_prior_log_dura)
    return {
        "loss": loss,
        "mae_event_dura": (pred - event_dura).abs().mean(),
        "mae_prior_event_dura": (prior_pred - event_dura).abs().mean(),
        "pred_event_dura": pred.detach(),
        "pred_event_log_dura": pred_log.detach(),
        "mean_abs_delta_target": delta_target.abs().mean(),
        "mean_abs_delta_pred": pred_delta_log_dura.detach().abs().mean(),
    }


class EventDuraPredictor(nn.Module):
    """Predict one event's log-duration residual from verb, slots, and modifier text."""
    def __init__(self, cfg):
        super().__init__()
        d_model = int(cfg.MODEL.D_MODEL)
        nhead = int(getattr(cfg.MODEL, "NHEAD", 4))
        num_layers = int(getattr(cfg.MODEL, "NUM_LAYERS", 2))
        ffn_dim = int(getattr(cfg.MODEL, "FFN_DIM", d_model * 2))
        dropout = float(cfg.MODEL.DROPOUT)
        max_tokens = int(getattr(cfg.MODEL, "MAX_TOKENS", 32))
        clip_name = str(cfg.MODEL.CLIP_MODEL)

        clip_model, _ = clip.load(clip_name, device="cpu", jit=False)
        self.clip_model = clip_model
        for p in self.clip_model.parameters():
            p.requires_grad = False
        clip_dim = int(self.clip_model.ln_final.weight.shape[0])

        verb_vocab = build_event_duration_verb_vocab(str(cfg.DATA.TRAIN_CACHE))
        self.verb_to_idx = dict(verb_vocab["verb_to_idx"])
        self.idx_to_verb = list(verb_vocab["idx_to_verb"])
        self.unk_verb_idx = int(verb_vocab["unk_idx"])
        self.max_tokens = int(max_tokens)

        self.text_proj = nn.Linear(clip_dim, d_model)
        self.verb_emb = nn.Embedding(len(self.idx_to_verb) + 1, d_model)
        self.side_emb = nn.Embedding(len(SIDE_VOCAB), d_model)
        self.direction_emb = nn.Embedding(len(DIRECTION_VOCAB), d_model)
        self.target_relation_emb = nn.Embedding(len(TARGET_RELATION_VOCAB), d_model)
        self.effector_emb = nn.Embedding(len(EFFECTOR_VOCAB), d_model)
        self.body_part_emb = nn.Embedding(len(BODY_PART_VOCAB) + 1, d_model)
        self.manner_emb = nn.Embedding(len(MANNER_VOCAB) + 1, d_model)
        self.parts_hint_emb = nn.Embedding(len(PART4_VOCAB) + 1, d_model)
        self.field_type_emb = nn.Embedding(NUM_FIELD_TYPES, d_model)
        self.position_emb = nn.Embedding(self.max_tokens, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.input_norm = nn.LayerNorm(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def _encode_modifier_texts(self, texts: Sequence[str], device: torch.device) -> torch.Tensor:
        clean = [t if str(t).strip() else " " for t in texts]
        with torch.no_grad():
            toks = clip.tokenize(list(clean), truncate=True).to(device)
            emb = self.clip_model.encode_text(toks).float()
        return self.text_proj(emb)

    def _field_add(self, token: torch.Tensor, field_idx: int) -> torch.Tensor:
        field = self.field_type_emb.weight[field_idx]
        if token.dim() == 2:
            return token + field.unsqueeze(0)
        return token + field.view(1, 1, -1)

    def _build_tokens(self, batch: Dict[str, torch.Tensor], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        B = int(batch["verb_ids"].shape[0])
        modifier_tok = self._encode_modifier_texts(batch["modifier_texts"], device=device).unsqueeze(1)
        cls_tok = self.cls_token.expand(B, -1, -1)
        verb_tok = self.verb_emb(batch["verb_ids"].to(device)).unsqueeze(1)
        side_tok = self.side_emb(batch["side_ids"].to(device)).unsqueeze(1)
        direction_tok = self.direction_emb(batch["direction_ids"].to(device)).unsqueeze(1)
        target_relation_tok = self.target_relation_emb(batch["target_relation_ids"].to(device)).unsqueeze(1)
        effector_tok = self.effector_emb(batch["effector_ids"].to(device)).unsqueeze(1)
        body_part_tok = self.body_part_emb(batch["body_part_ids"].to(device))
        manner_tok = self.manner_emb(batch["manner_ids"].to(device))
        parts_hint_tok = self.parts_hint_emb(batch["parts_hint_ids"].to(device))

        fixed_tokens = [
            self._field_add(cls_tok, FIELD_CLS),
            self._field_add(verb_tok, FIELD_VERB),
            self._field_add(modifier_tok, FIELD_MODIFIER),
            self._field_add(side_tok, FIELD_SIDE),
            self._field_add(direction_tok, FIELD_DIRECTION),
            self._field_add(target_relation_tok, FIELD_TARGET_RELATION),
            self._field_add(effector_tok, FIELD_EFFECTOR),
        ]
        fixed_mask = [torch.ones(B, 1, dtype=torch.bool, device=device) for _ in fixed_tokens]

        body_part_mask = batch["body_part_mask"].to(device)
        manner_mask = batch["manner_mask"].to(device)
        parts_hint_mask = batch["parts_hint_mask"].to(device)
        all_tokens = fixed_tokens + [
            self._field_add(body_part_tok, FIELD_BODY_PART),
            self._field_add(manner_tok, FIELD_MANNER),
            self._field_add(parts_hint_tok, FIELD_PART_HINT),
        ]
        all_masks = fixed_mask + [body_part_mask, manner_mask, parts_hint_mask]

        tokens = torch.cat(all_tokens, dim=1)
        token_mask = torch.cat(all_masks, dim=1)
        seq_len = int(tokens.shape[1])
        if seq_len > self.max_tokens:
            raise ValueError(f"Token sequence length {seq_len} exceeds MODEL.MAX_TOKENS={self.max_tokens}")
        pos_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(B, seq_len)
        tokens = self.input_norm(tokens + self.position_emb(pos_ids))
        return tokens, token_mask

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Predict deterministic event duration parameters.

        Args:
            batch: Output of :func:`collate_event_dura_records`, moved to one device.

        Returns:
            Float tensors ``event_log_dura_mu``, ``event_log_dura_delta``, and
            ``verb_prior_log_dura``, each shaped ``[B]`` and expressed as natural logs of
            30-fps frame counts under the released configuration. No variance head exists.
        """
        device = batch["event_dura"].device
        tokens, token_mask = self._build_tokens(batch, device=device)
        encoded = self.encoder(tokens, src_key_padding_mask=~token_mask)
        event_feat = encoded[:, 0]
        delta = self.head(event_feat).squeeze(-1)
        prior = batch.get("verb_prior_log_dura", None)
        if prior is None:
            prior = torch.zeros_like(delta)
        prior = prior.to(device=delta.device, dtype=delta.dtype)
        mu = delta + prior
        return {
            "event_log_dura_mu": mu,
            "event_log_dura_delta": delta,
            "verb_prior_log_dura": prior,
        }
