"""Sequence-aware event-duration allocation conditioned on text and total frames.

Version 2 predicts both per-event log-duration residuals and within-sequence share logits.
Durations are raw 30-fps frame counts in the released data/configuration.
"""

import json
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import clip
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.datautil import get_config
from newproj.text_event_dura_utils import (
    BODY_PART_VOCAB,
    DIRECTION_VOCAB,
    EFFECTOR_VOCAB,
    MANNER_VOCAB,
    PART4_VOCAB,
    RELATION_VOCAB,
    SIDE_VOCAB,
    TARGET_RELATION_VOCAB,
    normalize_relation,
)
from newproj.models.text_total_dura_predictor import TextTotalDuraPredictor

SIDE_TO_IDX = {v: i for i, v in enumerate(SIDE_VOCAB)}
DIR_TO_IDX = {v: i for i, v in enumerate(DIRECTION_VOCAB)}
TARGET_REL_TO_IDX = {v: i for i, v in enumerate(TARGET_RELATION_VOCAB)}
EFFECTOR_TO_IDX = {v: i for i, v in enumerate(EFFECTOR_VOCAB)}
RELATION_TO_IDX = {v: i for i, v in enumerate(RELATION_VOCAB)}
BODY_PART_TO_IDX = {v: i for i, v in enumerate(BODY_PART_VOCAB)}
MANNER_TO_IDX = {v: i for i, v in enumerate(MANNER_VOCAB)}
PART_TO_IDX = {v: i for i, v in enumerate(PART4_VOCAB)}


def _strip_module_prefix(state_dict: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if not any(str(k).startswith("module.") for k in state_dict.keys()):
        return dict(state_dict)
    return {k[7:] if str(k).startswith("module.") else str(k): v for k, v in state_dict.items()}


def _load_frozen_text_total_context(cfg) -> Tuple[Optional[nn.Module], Optional[Dict[str, Any]]]:
    """Optionally load and freeze the text projection from a total-duration checkpoint.

    Loading accepts raw, ``module.*``, or Lightning ``model.*`` state dictionaries with
    ``strict=False``. Only the loaded model's ``text_proj`` module is retained.
    """
    use_ctx = bool(getattr(getattr(cfg, "MODEL", cfg), "USE_TEXT_TOTAL_CONTEXT", False))
    if not use_ctx:
        return None, None

    model_cfg = getattr(cfg, "MODEL", cfg)
    total_cfg_path = str(getattr(model_cfg, "TEXT_TOTAL_CONTEXT_CFG", "")).strip()
    total_ckpt_path = str(getattr(model_cfg, "TEXT_TOTAL_CONTEXT_CKPT", "")).strip()
    if not total_cfg_path or not total_ckpt_path:
        raise ValueError("USE_TEXT_TOTAL_CONTEXT=true requires MODEL.TEXT_TOTAL_CONTEXT_CFG and MODEL.TEXT_TOTAL_CONTEXT_CKPT")
    if not os.path.exists(total_ckpt_path):
        raise FileNotFoundError(total_ckpt_path)

    total_cfg = get_config(total_cfg_path)
    total_model = TextTotalDuraPredictor(total_cfg)
    ckpt = torch.load(total_ckpt_path, map_location="cpu")
    raw = ckpt.get("state_dict", ckpt)
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid checkpoint format: {total_ckpt_path}")
    raw = _strip_module_prefix(raw)
    model_state = {k[len("model."):]: v for k, v in raw.items() if str(k).startswith("model.")}
    if not model_state:
        model_state = raw
    total_model.load_state_dict(model_state, strict=False)
    total_model.eval()
    text_proj = total_model.text_proj
    for p in text_proj.parameters():
        p.requires_grad = False
    return text_proj, {
        "cfg_path": total_cfg_path,
        "ckpt_path": total_ckpt_path,
        "hidden_dim": int(text_proj.out_features),
    }


def build_event_dura_v2_verb_vocab(jsonl_path: str) -> Dict[str, Any]:
    """Build sorted lowercase verb IDs from sequence-record JSONL.

    Returns ``verb_to_idx``, ``idx_to_verb``, and a final ``unk_idx``.
    """
    jsonl_path = str(jsonl_path)
    if not os.path.exists(jsonl_path):
        raise FileNotFoundError(jsonl_path)
    verbs = set()
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            for ev in rec.get('events', []):
                verb = str(ev.get('verb', '')).strip().lower()
                if verb:
                    verbs.add(verb)
    verbs = sorted(verbs)
    verb_to_idx = {verb: idx for idx, verb in enumerate(verbs)}
    unk_idx = len(verbs)
    return {
        'verb_to_idx': verb_to_idx,
        'idx_to_verb': verbs,
        'unk_idx': unk_idx,
    }


def _lookup(mapping: Mapping[str, int], value: Any, default: str = 'none') -> int:
    key = str(value).strip().lower() if value is not None else default
    return int(mapping.get(key, mapping[default]))


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.float()
    denom = mask_f.sum().clamp_min(1.0)
    return (values * mask_f).sum() / denom


def collate_event_dura_v2_records(
    batch: Sequence[Dict[str, Any]],
    *,
    verb_to_idx: Mapping[str, int],
    unk_verb_idx: int,
) -> Dict[str, Any]:
    """Pad variable-length event sequences into the V2 batch schema.

    Args:
        batch: Sequence records with ``caption``, ``total_dura_gt`` in frames, and an
            ``events`` list. Each event may contain categorical slots, multi-hot sources,
            ``effective_event_dura``, and a natural-log verb duration prior.
        verb_to_idx: Lowercase-verb vocabulary.
        unk_verb_idx: ID assigned to unseen or blank verbs.

    Returns:
        Tensors padded to ``[B,L]`` (or ``[B,L,D]`` for multi-hot fields), nested modifier
        strings, and metadata lists. ``event_mask`` is bool with true for real events;
        ``active_parts_mask4`` uses ``[spine,left_hand,right_hand,lower]``. ``L`` is at
        least one even for an empty batch row.
    """
    B = len(batch)
    lengths = [int(len(rec.get('events', []))) for rec in batch]
    L = max(max(lengths, default=0), 1)

    event_mask = torch.zeros((B, L), dtype=torch.bool)
    verb_ids = torch.full((B, L), int(unk_verb_idx), dtype=torch.long)
    relation_ids = torch.zeros((B, L), dtype=torch.long)
    side_ids = torch.zeros((B, L), dtype=torch.long)
    direction_ids = torch.zeros((B, L), dtype=torch.long)
    target_relation_ids = torch.zeros((B, L), dtype=torch.long)
    effector_ids = torch.zeros((B, L), dtype=torch.long)
    event_dura = torch.zeros((B, L), dtype=torch.float32)
    verb_prior_log_dura = torch.zeros((B, L), dtype=torch.float32)
    active_parts_mask4 = torch.zeros((B, L, len(PART4_VOCAB)), dtype=torch.float32)
    body_part_multi_hot = torch.zeros((B, L, len(BODY_PART_VOCAB)), dtype=torch.float32)
    manner_multi_hot = torch.zeros((B, L, len(MANNER_VOCAB)), dtype=torch.float32)
    parts_hint_multi_hot = torch.zeros((B, L, len(PART4_VOCAB)), dtype=torch.float32)
    modifier_texts: List[List[str]] = [['' for _ in range(L)] for _ in range(B)]

    captions: List[str] = []
    total_dura_gt = torch.zeros(B, dtype=torch.float32)
    names: List[str] = []
    line_indices: List[int] = []

    for i, rec in enumerate(batch):
        captions.append(str(rec.get('caption', '')))
        total_dura_gt[i] = float(rec.get('total_dura_gt', 0.0))
        names.append(str(rec.get('name', '')))
        line_indices.append(int(rec.get('source_line_idx', -1)))
        for j, ev in enumerate(rec.get('events', [])[:L]):
            event_mask[i, j] = True
            verb = str(ev.get('verb', '')).strip().lower()
            verb_ids[i, j] = int(verb_to_idx.get(verb, int(unk_verb_idx)))
            relation_ids[i, j] = _lookup(RELATION_TO_IDX, normalize_relation(ev.get('relation_to_prev')))
            slots = ev.get('slots', {}) or {}
            side_ids[i, j] = _lookup(SIDE_TO_IDX, slots.get('side'))
            direction_ids[i, j] = _lookup(DIR_TO_IDX, slots.get('direction'))
            target_relation_ids[i, j] = _lookup(TARGET_REL_TO_IDX, slots.get('target_relation'))
            effector_ids[i, j] = _lookup(EFFECTOR_TO_IDX, slots.get('effector'))
            event_dura[i, j] = float(ev.get('effective_event_dura', 0.0))
            verb_prior_log_dura[i, j] = float(ev.get('verb_prior_log_dura', 0.0))
            modifier_texts[i][j] = str(ev.get('modifier_text', ''))

            for k, flag in enumerate(ev.get('active_parts_mask4', []) or []):
                if k < len(PART4_VOCAB) and bool(flag):
                    active_parts_mask4[i, j, k] = 1.0

            for p in (slots.get('body_parts', []) or []):
                p = str(p).strip().lower()
                if p in BODY_PART_TO_IDX:
                    body_part_multi_hot[i, j, BODY_PART_TO_IDX[p]] = 1.0

            for m in (slots.get('manner', []) or []):
                m = str(m).strip().lower()
                if m in MANNER_TO_IDX:
                    manner_multi_hot[i, j, MANNER_TO_IDX[m]] = 1.0

            for p in (ev.get('parts_hint', []) or []):
                p = str(p).strip().lower()
                if p in PART_TO_IDX:
                    parts_hint_multi_hot[i, j, PART_TO_IDX[p]] = 1.0

    return {
        'captions': captions,
        'modifier_texts': modifier_texts,
        'total_dura_gt': total_dura_gt,
        'event_mask': event_mask,
        'verb_ids': verb_ids,
        'relation_ids': relation_ids,
        'side_ids': side_ids,
        'direction_ids': direction_ids,
        'target_relation_ids': target_relation_ids,
        'effector_ids': effector_ids,
        'event_dura': event_dura,
        'verb_prior_log_dura': verb_prior_log_dura,
        'active_parts_mask4': active_parts_mask4,
        'body_part_multi_hot': body_part_multi_hot,
        'manner_multi_hot': manner_multi_hot,
        'parts_hint_multi_hot': parts_hint_multi_hot,
        'lengths': torch.tensor(lengths, dtype=torch.long),
        'names': names,
        'line_indices': line_indices,
    }


def event_dura_v2_loss(
    pred_delta_log_dura: torch.Tensor,
    pred_share_logits: torch.Tensor,
    verb_prior_log_dura: torch.Tensor,
    event_dura: torch.Tensor,
    event_mask: torch.Tensor,
    *,
    residual_weight_alpha: float = 1.0,
    residual_weight_clip: float = 1.5,
    share_loss_weight: float = 0.5,
) -> Dict[str, torch.Tensor]:
    """Combine per-event residual regression with sequence share cross-entropy.

    All ``[B,L]`` inputs use ``event_mask=True`` for valid events. The regression target
    is ``log(max(event_dura,1))-verb_prior_log_dura``; share targets normalize valid frame
    counts within each sequence. Returns scalar losses/diagnostics and detached ``[B,L]``
    predicted durations and shares.
    """
    gt_dura = event_dura.clamp_min(1.0)
    gt_log = torch.log(gt_dura)
    delta_target = gt_log - verb_prior_log_dura

    per_elem_reg = F.smooth_l1_loss(pred_delta_log_dura, delta_target, reduction='none')
    reg_weights = 1.0 + float(residual_weight_alpha) * delta_target.abs().clamp(max=float(residual_weight_clip))
    reg_loss = _masked_mean(per_elem_reg * reg_weights, event_mask)

    pred_log = verb_prior_log_dura + pred_delta_log_dura
    pred_dura = torch.exp(pred_log)
    prior_dura = torch.exp(verb_prior_log_dura)

    masked_logits = pred_share_logits.masked_fill(~event_mask, -1e9)
    pred_share = torch.softmax(masked_logits, dim=1)
    target_mass = gt_dura * event_mask.float()
    target_mass_sum = target_mass.sum(dim=1, keepdim=True).clamp_min(1.0)
    target_share = target_mass / target_mass_sum
    share_loss = -(target_share * torch.log(pred_share.clamp_min(1e-8))).sum(dim=1).mean()

    loss = reg_loss + float(share_loss_weight) * share_loss
    per_seq_share_l1 = (pred_share - target_share).abs().sum(dim=1)
    share_l1 = per_seq_share_l1.mean()
    pred_mass_dura = pred_share * target_mass_sum
    share_dura_mae = _masked_mean((pred_mass_dura - gt_dura).abs(), event_mask)

    return {
        'loss': loss,
        'reg_loss': reg_loss.detach(),
        'share_loss': share_loss.detach(),
        'mae_event_dura': _masked_mean((pred_dura - gt_dura).abs(), event_mask),
        'mae_prior_event_dura': _masked_mean((prior_dura - gt_dura).abs(), event_mask),
        'mae_gain_vs_prior': _masked_mean((prior_dura - gt_dura).abs(), event_mask) - _masked_mean((pred_dura - gt_dura).abs(), event_mask),
        'mean_abs_delta_target': _masked_mean(delta_target.abs(), event_mask),
        'mean_abs_delta_pred': _masked_mean(pred_delta_log_dura.abs(), event_mask),
        'share_l1': share_l1,
        'share_dura_mae': share_dura_mae,
        'mean_target_mass_sum': target_mass_sum.detach().mean(),
        'pred_event_dura': pred_dura.detach(),
        'pred_share': pred_share.detach(),
        'target_share': target_share.detach(),
    }


class EventDuraV2Predictor(nn.Module):
    """Allocate total sequence duration across parsed events with a Transformer."""
    def __init__(self, cfg, verb_vocab: Mapping[str, Any]):
        super().__init__()
        d_model = int(cfg.MODEL.D_MODEL)
        nhead = int(getattr(cfg.MODEL, 'NHEAD', 4))
        num_layers = int(getattr(cfg.MODEL, 'NUM_LAYERS', 2))
        ffn_dim = int(getattr(cfg.MODEL, 'FFN_DIM', d_model * 2))
        dropout = float(cfg.MODEL.DROPOUT)
        max_events = int(getattr(cfg.MODEL, 'MAX_EVENTS', 32))
        clip_name = str(cfg.MODEL.CLIP_MODEL)

        clip_model, _ = clip.load(clip_name, device='cpu', jit=False)
        self.clip_model = clip_model
        for p in self.clip_model.parameters():
            p.requires_grad = False
        clip_dim = int(self.clip_model.ln_final.weight.shape[0])

        self.text_total_context_proj_model, self.text_total_context_meta = _load_frozen_text_total_context(cfg)
        self.use_text_total_context = self.text_total_context_proj_model is not None

        self.max_events = int(max_events)
        self.verb_to_idx = dict(verb_vocab['verb_to_idx'])
        self.idx_to_verb = list(verb_vocab['idx_to_verb'])
        self.unk_verb_idx = int(verb_vocab['unk_idx'])

        self.caption_proj = nn.Linear(clip_dim, d_model)
        self.modifier_proj = nn.Linear(clip_dim, d_model)
        self.verb_emb = nn.Embedding(len(self.idx_to_verb) + 1, d_model)
        self.relation_emb = nn.Embedding(len(RELATION_VOCAB), d_model)
        self.side_emb = nn.Embedding(len(SIDE_VOCAB), d_model)
        self.direction_emb = nn.Embedding(len(DIRECTION_VOCAB), d_model)
        self.target_relation_emb = nn.Embedding(len(TARGET_RELATION_VOCAB), d_model)
        self.effector_emb = nn.Embedding(len(EFFECTOR_VOCAB), d_model)
        self.body_part_proj = nn.Linear(len(BODY_PART_VOCAB), d_model)
        self.manner_proj = nn.Linear(len(MANNER_VOCAB), d_model)
        self.parts_hint_proj = nn.Linear(len(PART4_VOCAB), d_model)
        self.active_group_proj = nn.Linear(len(PART4_VOCAB), d_model)
        self.prior_proj = nn.Sequential(nn.Linear(1, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.total_proj = nn.Sequential(nn.Linear(1, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        if self.use_text_total_context:
            total_hidden_dim = int(self.text_total_context_meta["hidden_dim"])
            if total_hidden_dim == d_model:
                self.total_context_proj = nn.Identity()
            else:
                self.total_context_proj = nn.Linear(total_hidden_dim, d_model)
            self.total_context_gate = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        else:
            self.total_context_proj = None
            self.total_context_gate = None
        self.pos_emb = nn.Embedding(self.max_events, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.token_norm = nn.LayerNorm(d_model)
        self.delta_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.share_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def _encode_clip_texts(self, texts: Sequence[str], device: torch.device) -> torch.Tensor:
        clean = [t if str(t).strip() else ' ' for t in texts]
        with torch.no_grad():
            toks = clip.tokenize(list(clean), truncate=True).to(device)
            emb = self.clip_model.encode_text(toks).float()
        return emb

    def _encode_modifier_texts(self, modifier_texts: Sequence[Sequence[str]], event_mask: torch.Tensor, device: torch.device) -> torch.Tensor:
        B, L = event_mask.shape
        out = torch.zeros((B, L, self.modifier_proj.out_features), dtype=torch.float32, device=device)
        flat_texts: List[str] = []
        flat_pos: List[Tuple[int, int]] = []
        for i in range(B):
            for j in range(L):
                if not bool(event_mask[i, j]):
                    continue
                flat_texts.append(str(modifier_texts[i][j]) if j < len(modifier_texts[i]) else ' ')
                flat_pos.append((i, j))
        if not flat_texts:
            return out
        with torch.no_grad():
            toks = clip.tokenize([t if str(t).strip() else ' ' for t in flat_texts], truncate=True).to(device)
            emb = self.clip_model.encode_text(toks).float()
        proj = self.modifier_proj(emb)
        for (i, j), vec in zip(flat_pos, proj):
            out[i, j] = vec
        return out

    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Predict per-event log residuals and unnormalized duration shares.

        Args:
            batch: Output of :func:`collate_event_dura_v2_records`. ``total_dura_gt`` is
                required even at inference and denotes raw frame count; ``event_mask`` is
                true for valid events.

        Returns:
            ``event_log_dura_delta`` and ``event_share_logits``, float tensors ``[B,L]``.
            Callers add the verb prior and exponentiate for frame durations, or mask and
            softmax share logits when allocating a fixed total.

        Raises:
            ValueError: If padded sequence width exceeds ``MODEL.MAX_EVENTS``.
        """
        device = batch['total_dura_gt'].device
        event_mask = batch['event_mask']
        B, L = event_mask.shape
        if L > self.max_events:
            raise ValueError(f'num events {L} exceeds MODEL.MAX_EVENTS={self.max_events}')

        caption_clip_emb = self._encode_clip_texts(batch['captions'], device=device)
        caption_emb = self.caption_proj(caption_clip_emb)
        modifier_emb = self._encode_modifier_texts(batch['modifier_texts'], event_mask, device=device)

        pos_ids = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
        total_log = torch.log(batch['total_dura_gt'].clamp_min(1.0)).unsqueeze(-1)
        total_emb = self.total_proj(total_log).unsqueeze(1).expand(B, L, -1)
        caption_ctx = caption_emb.unsqueeze(1).expand(B, L, -1)
        if self.use_text_total_context:
            with torch.no_grad():
                total_hidden = self.text_total_context_proj_model(caption_clip_emb).float()
            total_ctx = self.total_context_proj(total_hidden).unsqueeze(1).expand(B, L, -1)
            caption_ctx = caption_ctx + self.total_context_gate * total_ctx
        prior_emb = self.prior_proj(batch['verb_prior_log_dura'].unsqueeze(-1))

        token = (
            caption_ctx
            + total_emb
            + modifier_emb
            + self.verb_emb(batch['verb_ids'])
            + self.relation_emb(batch['relation_ids'])
            + self.side_emb(batch['side_ids'])
            + self.direction_emb(batch['direction_ids'])
            + self.target_relation_emb(batch['target_relation_ids'])
            + self.effector_emb(batch['effector_ids'])
            + self.body_part_proj(batch['body_part_multi_hot'])
            + self.manner_proj(batch['manner_multi_hot'])
            + self.parts_hint_proj(batch['parts_hint_multi_hot'])
            + self.active_group_proj(batch['active_parts_mask4'])
            + prior_emb
            + self.pos_emb(pos_ids)
        )
        token = self.token_norm(token)
        encoded = self.encoder(token, src_key_padding_mask=~event_mask)
        pred_delta = self.delta_head(encoded).squeeze(-1)
        pred_share_logits = self.share_head(encoded).squeeze(-1)
        return {
            'event_log_dura_delta': pred_delta,
            'event_share_logits': pred_share_logits,
        }
