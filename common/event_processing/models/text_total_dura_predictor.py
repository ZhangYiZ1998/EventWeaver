"""Predict a log-normal total-duration distribution from a complete caption.

Durations are raw frame counts (30 fps in the released configuration). Frozen CLIP text
features feed a trainable projection and a two-parameter Gaussian head in log space.
"""

import clip
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Sequence


def _positive_sigma(raw_sigma: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    return F.softplus(raw_sigma) + float(eps)


def total_dura_distribution_loss(pred_mu_log_dura: torch.Tensor, pred_sigma_log_dura: torch.Tensor, total_dura: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Compute Gaussian NLL in natural-log frame space and frame-domain diagnostics.

    Args:
        pred_mu_log_dura: Predicted log-duration mean, float tensor ``[B]``.
        pred_sigma_log_dura: Positive log-duration standard deviation, ``[B]``.
        total_dura: Ground-truth frame counts, ``[B]``; clamped to one for the logarithm.

    Returns:
        Scalar ``loss`` and MAE, detached mean-duration predictions ``[B]``, and mean
        log-space sigma.
    """
    gt_log = torch.log(total_dura.clamp_min(1.0))
    var = pred_sigma_log_dura.square().clamp_min(1e-6)
    loss = F.gaussian_nll_loss(pred_mu_log_dura, gt_log, var, full=False, eps=1e-6)
    pred = torch.exp(pred_mu_log_dura)
    mae = (pred - total_dura).abs().mean()
    return {
        'loss': loss,
        'mae_total_dura': mae,
        'pred_total_dura': pred.detach(),
        'mean_sigma_log_dura': pred_sigma_log_dura.detach().mean(),
    }


class TextTotalDuraPredictor(nn.Module):
    """Estimate total motion duration from frozen CLIP caption features."""
    def __init__(self, cfg):
        super().__init__()
        d_model = int(cfg.MODEL.D_MODEL)
        dropout = float(cfg.MODEL.DROPOUT)
        clip_name = str(cfg.MODEL.CLIP_MODEL)

        clip_model, _ = clip.load(clip_name, device='cpu', jit=False)
        self.clip_model = clip_model
        for p in self.clip_model.parameters():
            p.requires_grad = False
        clip_dim = int(self.clip_model.ln_final.weight.shape[0])

        self.text_proj = nn.Linear(clip_dim, d_model)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 2),
        )

    def _encode_clip_texts(self, texts: Sequence[str], device: torch.device) -> torch.Tensor:
        clean = [t if str(t).strip() else ' ' for t in texts]
        with torch.no_grad():
            toks = clip.tokenize(list(clean), truncate=True).to(device)
            emb = self.clip_model.encode_text(toks).float()
        return emb

    def encode_text_features(self, texts: Sequence[str], device: torch.device) -> torch.Tensor:
        """Encode ``B`` captions as projected float features ``[B,D_model]``."""
        clip_emb = self._encode_clip_texts(texts, device=device)
        return self.text_proj(clip_emb)

    def encode_text_features_from_clip(self, clip_emb: torch.Tensor) -> torch.Tensor:
        """Project precomputed CLIP features ``[B,D_clip]`` to ``[B,D_model]``."""
        return self.text_proj(clip_emb)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Predict a Gaussian distribution over natural-log total frame count.

        ``batch`` must contain ``captions`` (length ``B``) and a tensor ``total_dura`` used
        to select the device. Returns ``total_log_dura_mu`` and positive
        ``total_log_dura_sigma`` shaped ``[B]``, plus ``text_hidden`` shaped
        ``[B,D_model]``.
        """
        device = batch['total_dura'].device
        text_emb = self.encode_text_features(batch['captions'], device=device)
        head_out = self.head(text_emb)
        mu = head_out[:, 0]
        sigma = _positive_sigma(head_out[:, 1])
        return {
            'total_log_dura_mu': mu,
            'total_log_dura_sigma': sigma,
            'text_hidden': text_emb,
        }


def collate_fn(batch):
    """Collate caption records for total-duration inference.

    Returns caption/name lists, int source-line metadata, and float32 ``total_dura`` frame
    counts shaped ``[B]``. ``total_dura`` is still required by ``forward`` to locate the
    device even when its values are not used as prediction inputs.
    """
    return {
        'captions': [str(x['caption']) for x in batch],
        'total_dura': torch.tensor([float(x['total_dura']) for x in batch], dtype=torch.float32),
        'names': [str(x.get('name', '')) for x in batch],
        'line_indices': [int(x.get('source_line_idx', -1)) for x in batch],
    }
