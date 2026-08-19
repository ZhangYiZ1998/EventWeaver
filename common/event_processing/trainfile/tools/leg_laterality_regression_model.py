"""Model definition for the official single-leg laterality regression head.

Extracted from train_leg_laterality_regression_head.py (training script, not part of this
release per the application/inference-only publication policy) because
leg_laterality_official_standard.py needs the class definition to load the shipped checkpoint
(CHECKPOINTS.md: leg_laterality_regression_head_v1_group_eventkey/single_leg_head.pt)
at inference time.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


def _pool_leg_features(feat: torch.Tensor, time_mask: torch.Tensor) -> torch.Tensor:
    leg = feat[:, :, 3:5, :]
    m = time_mask[:, :, None, None].to(dtype=feat.dtype)
    denom = m.sum(dim=1).clamp_min(1.0)
    mean_pool = (leg * m).sum(dim=1) / denom
    fill = torch.finfo(feat.dtype).min / 4
    max_pool = leg.masked_fill(~time_mask[:, :, None, None], fill).amax(dim=1)
    return torch.cat([mean_pool.reshape(feat.shape[0], -1), max_pool.reshape(feat.shape[0], -1)], dim=-1)


class VerbLateralityRegressionHeads(nn.Module):
    def __init__(self, hidden_dim: int, verbs: Sequence[str], head_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.verbs = list(verbs)
        self.heads = nn.ModuleDict({
            v: nn.Sequential(
                nn.LayerNorm(hidden_dim * 4),
                nn.Linear(hidden_dim * 4, head_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(head_dim, 1),
            )
            for v in self.verbs
        })

    def forward_pooled(self, pooled: torch.Tensor, verbs: Sequence[str]) -> torch.Tensor:
        logits = pooled.new_empty((pooled.shape[0],))
        for v in sorted(set(verbs)):
            idx = torch.tensor([i for i, vv in enumerate(verbs) if vv == v], device=pooled.device, dtype=torch.long)
            logits[idx] = self.heads[str(v)](pooled.index_select(0, idx)).squeeze(-1)
        return torch.sigmoid(logits)

    def forward(self, feat: torch.Tensor, time_mask: torch.Tensor, verbs: Sequence[str]) -> torch.Tensor:
        pooled = _pool_leg_features(feat, time_mask)
        return self.forward_pooled(pooled, verbs)


class LegLateralityRegressionModel(nn.Module):
    def __init__(self, judge, verbs: Sequence[str], *, head_dim: int, dropout: float, finetune_backbone: bool):
        super().__init__()
        self.judge = judge
        self.heads = VerbLateralityRegressionHeads(int(judge.cfg.hidden_dim), verbs, head_dim=head_dim, dropout=dropout)
        for p in self.judge.parameters():
            p.requires_grad_(bool(finetune_backbone))
        if not finetune_backbone:
            self.judge.eval()

    def forward(self, motion: torch.Tensor, time_mask: torch.Tensor, verbs: Sequence[str]) -> torch.Tensor:
        x = self.judge._prepare_input(motion)
        feat = self.judge.backbone(x, time_mask=time_mask.bool())
        return self.heads(feat, time_mask.bool(), verbs)


def _extract_leg_target(local_text: str) -> str | None:
    import re
    text = ' ' + re.sub(r'[^a-zA-Z]+', ' ', str(local_text).lower()) + ' '
    # Length/phrase priority. Avoid broad "left" without leg/foot nearby.
    patterns = [
        ('lleg', [r'\bleft\s+(?:leg|foot)\b', r'\bon\s+(?:his|her|their|the)?\s*left\s+foot\b']),
        ('rleg', [r'\bright\s+(?:leg|foot)\b', r'\bon\s+(?:his|her|their|the)?\s*right\s+foot\b']),
    ]
    hits = []
    for part, pats in patterns:
        for pat in pats:
            m = re.search(pat, text)
            if m:
                hits.append((m.start(), -(m.end() - m.start()), part, m.group(0).strip()))
                break
    if not hits:
        return None
    # If both sides explicitly appear, skip: this is not a single-leg laterality label.
    parts = {h[2] for h in hits}
    if len(parts) > 1:
        return None
    return sorted(hits)[0][2]
