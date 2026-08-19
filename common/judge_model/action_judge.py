from __future__ import annotations
from common.part_assign import verb2parts
from typing import Dict, Tuple, Optional, List, Iterable
from models.utils import GroupwiseLinear
from data.datasetutil import MotionNormalizer
import torch
import torch.nn as nn
import torch.nn.functional as F
import pickle
def _compute_topk_k(tp: int, cfg) -> int:
    """Choose the MIL Top-k count for a set of valid time-part instances.

    Args:
        tp: Number of valid instances, equal to valid frames times parts.
        cfg: Judge configuration exposing ``topk_ratio``, ``topk_min``, and
            ``topk_max``.

    Returns:
        The ratio-derived count clipped first to the configured bounds and
        finally to ``tp``.

    Notes:
        These three configuration values define the weakly supervised action
        judge's Top-k pooling protocol; changing them changes judge scores.
    """
    k = int(torch.ceil(torch.tensor(cfg.topk_ratio * tp)).item())
    k = max(cfg.topk_min, k)
    k = min(cfg.topk_max, k)
    k = min(tp, k)
    return k


def mil_topk_pool_2d_masked(
    logits_tp: torch.Tensor,
    time_mask: torch.Tensor,
    cfg,
) -> torch.Tensor:
    """Pool valid frame-part logits with per-sample MIL Top-k averaging.

    Implements the action judge's weakly supervised temporal localization
    score: each sample is flattened over its valid frames and all parts, then
    its highest-k logits are averaged.

    Args:
        logits_tp: Floating-point logits of shape ``[B, T, P]`` on any device.
        time_mask: Boolean-compatible tensor of shape ``[B, T]`` on the same
            device; ``True`` marks a valid, non-padding frame.
        cfg: Judge configuration consumed by :func:`_compute_topk_k`.

    Returns:
        Floating-point pooled logits of shape ``[B]``, preserving the input
        dtype and device. An all-padding sample receives zero.

    Raises:
        ValueError: If the logits or mask do not have the required ranks and
            matching batch/time dimensions.
    """

    if logits_tp.dim() != 3:
        raise ValueError(f"Expected logits of shape (B,T,P), got {logits_tp.shape}")
    if time_mask.dim() != 2:
        raise ValueError(f"Expected time_mask of shape (B,T), got {time_mask.shape}")

    B, T, P = logits_tp.shape
    if time_mask.shape[0] != B or time_mask.shape[1] != T:
        raise ValueError(f"time_mask must have shape (B,T)=({B},{T}), got {time_mask.shape}")

    pooled = logits_tp.new_empty((B,))
    for i in range(B):
        valid_t = time_mask[i]  # (T,)
        len_i = int(valid_t.long().sum().item())
        if len_i <= 0:
            # An all-padding sample contributes no usable supervision.
            pooled[i] = 0.0
            continue

        tp_i = len_i * P
        k_i = _compute_topk_k(tp_i, cfg)

        # Exclude padding so its fill values cannot enter the Top-k set.
        flat_i = logits_tp[i, valid_t, :].reshape(tp_i)
        topk_vals, _ = torch.topk(flat_i, k=k_i, dim=-1)
        pooled[i] = topk_vals.mean()

    return pooled

def temporal_smoothness_loss_masked(
    probs: torch.Tensor,
    time_mask: torch.Tensor,
    beta: float = 0.02,
) -> torch.Tensor:
    """Penalize frame-to-frame probability changes on valid frame pairs.

    Args:
        probs: Floating-point probabilities of shape ``[B, T, P]``.
        time_mask: Boolean-compatible valid-frame mask of shape ``[B, T]``;
            ``True`` denotes a real frame.
        beta: Smooth-L1 transition width in probability units. The default
            ``0.02`` is the training configuration's localization smoothness
            scale, not an evaluator threshold.

    Returns:
        Scalar Smooth-L1 loss averaged over valid adjacent pairs and parts.

    Raises:
        ValueError: If tensor ranks or batch/time dimensions are inconsistent.
    """
    if probs.dim() != 3:
        raise ValueError(f"Expected probs of shape (B,T,P), got {probs.shape}")
    if time_mask.dim() != 2:
        raise ValueError(f"Expected time_mask of shape (B,T), got {time_mask.shape}")

    B, T, P = probs.shape
    if time_mask.shape != (B, T):
        raise ValueError(f"time_mask must have shape (B,T)=({B},{T}), got {time_mask.shape}")

    diff = probs[:, 1:, :] - probs[:, :-1, :]
    valid_pairs = (time_mask[:, 1:] & time_mask[:, :-1]).unsqueeze(-1)  # (B,T-1,1)

    # Spell out Smooth-L1 so only valid adjacent pairs enter the reduction.
    abs_diff = diff.abs()
    loss_elem = torch.where(
        abs_diff < beta,
        0.5 * (abs_diff ** 2) / beta,
        abs_diff - 0.5 * beta,
    )

    # Include P in the denominator to keep the scale independent of part count.
    loss_sum = (loss_elem * valid_pairs).sum()
    denom = (valid_pairs.sum() * P).clamp_min(1.0)
    return loss_sum / denom

def part_sparsity_loss_masked(probs: torch.Tensor, time_mask: torch.Tensor) -> torch.Tensor:
    """Penalize the mean number of active body parts per sample.

    Args:
        probs: Floating-point part probabilities of shape ``[B, T, P]``.
        time_mask: Boolean-compatible valid-frame mask of shape ``[B, T]``.

    Returns:
        Scalar sum-over-parts penalty, averaged over valid time within each
        sample and then over the batch.

    Raises:
        ValueError: If tensor ranks or batch/time dimensions are inconsistent.
    """

    if probs.dim() != 3:
        raise ValueError(f"Expected probs of shape (B,T,P), got {probs.shape}")
    if time_mask.dim() != 2:
        raise ValueError(f"Expected time_mask of shape (B,T), got {time_mask.shape}")

    B, T, P = probs.shape
    if time_mask.shape != (B, T):
        raise ValueError(f"time_mask must have shape (B,T)=({B},{T}), got {time_mask.shape}")

    m = time_mask.unsqueeze(-1).to(probs.dtype)  # (B,T,1)
    len_b = m.sum(dim=1).clamp_min(1.0)         # (B,1)
    a = (probs * m).sum(dim=1) / len_b          # (B,P)
    return a.sum(dim=-1).mean()

def time_sparsity_loss_masked(probs: torch.Tensor, time_mask: torch.Tensor) -> torch.Tensor:
    """Penalize average temporal activation without length-dependent scaling.

    Args:
        probs: Floating-point part probabilities of shape ``[B, T, P]``.
        time_mask: Boolean-compatible valid-frame mask of shape ``[B, T]``.

    Returns:
        Scalar probability penalty averaged across parts, valid frames, and
        samples.

    Raises:
        ValueError: If tensor ranks or batch/time dimensions are inconsistent.
    """

    if probs.dim() != 3:
        raise ValueError(f"Expected probs of shape (B,T,P), got {probs.shape}")
    if time_mask.dim() != 2:
        raise ValueError(f"Expected time_mask of shape (B,T), got {time_mask.shape}")

    B, T, P = probs.shape
    if time_mask.shape != (B, T):
        raise ValueError(f"time_mask must have shape (B,T)=({B},{T}), got {time_mask.shape}")

    # Average parts before time so the loss is invariant to part count.
    b = probs.mean(dim=2)
    m = time_mask.to(b.dtype)

    # Average rather than sum over valid time to avoid a sequence-length bias.
    len_b = m.sum(dim=1).clamp_min(1.0)  # (B,)
    per_sample = (b * m).sum(dim=1) / len_b
    return per_sample.mean()


# -------------------------
# Backbone components
# -------------------------
class DepthwiseTemporalBlock(nn.Module):

    def __init__(
        self,
        dim: int,
        num_parts: int,
        kernel_size: int = 5,
        dropout: float = 0.1,
        partwise_kernels: bool = True,
        share_lr_kernels: bool = True,
        g_idx: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.dim = dim
        self.num_parts = num_parts
        self.partwise_kernels = partwise_kernels
        self.share_lr_kernels = share_lr_kernels

        padding = kernel_size // 2

        if partwise_kernels:
            if share_lr_kernels:
                if num_parts != 6:
                    raise ValueError(f"share_lr_kernels=True currently supports num_parts=6 only, got {num_parts}")
                # Share hand/leg kernels across sides; keep spine and root distinct.
                self.conv_trunk = nn.Conv1d(dim, dim, kernel_size, padding=padding, groups=1)
                self.conv_hand = nn.Conv1d(dim, dim, kernel_size, padding=padding, groups=1)
                self.conv_leg = nn.Conv1d(dim, dim, kernel_size, padding=padding, groups=1)
                self.conv_root = nn.Conv1d(dim, dim, kernel_size, padding=padding, groups=1)
            else:
                # Give each part its own grouped Conv1d parameters.
                self.dwconv = nn.Conv1d(
                    in_channels=num_parts * dim,
                    out_channels=num_parts * dim,
                    kernel_size=kernel_size,
                    padding=padding,
                    groups=num_parts,
                )
        else:
            # Share one depthwise temporal kernel bank across every part.
            self.dwconv = nn.Conv1d(dim, dim, kernel_size, padding=padding, groups=dim)
        idx = torch.arange(num_parts)
        self.pw1 = GroupwiseLinear(dim, 4 * dim, g_idx=g_idx)
        self.pw2 = GroupwiseLinear(4 * dim, dim, g_idx=g_idx)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B,T,P,H)"""
        B, T, P, H = x.shape
        assert P == self.num_parts, f"Expected P={self.num_parts}, got {P}"
        assert H == self.dim, f"Expected H={self.dim}, got {H}"

        # Temporal convolution is evaluated independently along each part stream.
        y = self.norm1(x)

        if self.partwise_kernels:
            y = y.permute(0, 2, 3, 1).contiguous()      # (B,P,H,T)
            if self.share_lr_kernels:
                trunk = self.conv_trunk(y[:, 0])  # (B,H,T)
                hands = self.conv_hand(y[:, 1:3].reshape(B * 2, H, T)).reshape(B, 2, H, T)
                legs = self.conv_leg(y[:, 3:5].reshape(B * 2, H, T)).reshape(B, 2, H, T)
                root = self.conv_root(y[:, 5])    # (B,H,T)
                y = torch.cat(
                    [trunk.unsqueeze(1), hands, legs, root.unsqueeze(1)],
                    dim=1,
                )  # (B,P,H,T)
                y = y.permute(0, 3, 1, 2).contiguous()  # (B,T,P,H)
            else:
                # (B,P,H,T) -> (B,P*H,T)
                y = y.view(B, P * H, T)                     # (B,P*H,T)
                y = self.dwconv(y)                          # (B,P*H,T)
                y = y.view(B, P, H, T).permute(0, 3, 1, 2).contiguous()  # (B,T,P,H)
        else:
            # (B,T,P,H) -> (B,P,H,T) -> (B*P,H,T)
            y = y.permute(0, 2, 3, 1).contiguous()      # (B,P,H,T)
            y = y.view(B * P, H, T)                     # (B*P,H,T)
            y = self.dwconv(y)                          # (B*P,H,T)
            y = y.view(B, P, H, T).permute(0, 3, 1, 2).contiguous()  # (B,T,P,H)

        x = x + self.drop(y)

        # The pointwise MLP mixes channels independently at each frame and part.
        y2 = self.norm2(x)
        y2 = self.pw2(self.drop(F.gelu(self.pw1(y2))))
        x = x + self.drop(y2)
        return x
    
class CrossPartAttention(nn.Module):
    """Apply self-attention across the six body parts at each frame."""

    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Attend over the part axis of features shaped ``[B, T, P, H]``."""
        B, T, P, H = x.shape
        y = self.norm(x)
        y = y.view(B * T, P, H)   # (B*T,P,H)
        y_attn, _ = self.attn(y, y, y, need_weights=False)
        y = y + self.drop(y_attn)
        y = y.view(B, T, P, H)
        return y

class SharedBackbone(nn.Module):
    """Extract frame-part features shared by all verb-specific heads."""

    def __init__(self, cfg,idx: Optional[torch.Tensor] = None):
        super().__init__()
        self.cfg = cfg
        if idx is None:
            idx = torch.tensor([0,1,1,2,2,3])  # Group spine/hands/legs/root.
        self.in_proj = GroupwiseLinear(cfg.in_dim, cfg.hidden_dim,g_idx=idx)
        self.drop = nn.Dropout(cfg.dropout)

        blocks = []
        for _ in range(cfg.depth):
            blocks.append(
                DepthwiseTemporalBlock(
                    dim=cfg.hidden_dim,
                    num_parts=cfg.num_parts,
                    kernel_size=cfg.kernel_size,
                    dropout=cfg.dropout,
                    partwise_kernels=cfg.backbone_partwise_kernels,
                    share_lr_kernels=getattr(cfg, "backbone_share_lr_kernels", True),
                    g_idx=idx
                )
            )
            if cfg.use_cross_part_attn:
                blocks.append(CrossPartAttention(cfg.hidden_dim, heads=cfg.cross_part_heads, dropout=cfg.dropout))
        self.blocks = nn.ModuleList(blocks)
        self.out_norm = nn.LayerNorm(cfg.hidden_dim)

    def forward(self, x: torch.Tensor, time_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Map ``[B,T,P,D]`` inputs to ``[B,T,P,H]`` shared features.

        When ``time_mask [B,T]`` is supplied, ``True`` marks valid frames and
        padded frames are re-zeroed after every residual block to prevent
        padding information from leaking through normalization.
        """
        x = self.in_proj(x)
        x = self.drop(x)

        if time_mask is not None:
            if time_mask.dim() != 2 or time_mask.shape[0] != x.shape[0] or time_mask.shape[1] != x.shape[1]:
                raise ValueError(f"time_mask must have shape (B,T)=({x.shape[0]},{x.shape[1]}), got {time_mask.shape}")
            m = time_mask.unsqueeze(-1).unsqueeze(-1).to(x.dtype)  # (B,T,1,1)
            x = x * m
        else:
            m = None

        for blk in self.blocks:
            x = blk(x)
            if m is not None:
                x = x * m

        x = self.out_norm(x)
        if m is not None:
            x = x * m
        return x


class RawMotionPartEncoder(nn.Module):
    """Encode raw joint motion into the judge's six ordered part features.

    The output part order is ``[spine, lhand, rhand, lleg, rleg, root]``.
    Left limbs are mirrored into the corresponding right-limb convention so
    the left/right projections can share weights.
    """

    def __init__(self, out_dim: int, norm_dataset: str = "human3d"):
        super().__init__()
        self.normalizer = MotionNormalizer(norm_dataset)
        self.trunk_ids = [3, 6, 9, 12, 15]
        self.lhand_ids = [14, 17, 19, 21]
        self.rhand_ids = [13, 16, 18, 20]
        self.lleg_ids = [2, 5, 8, 11]
        self.rleg_ids = [1, 4, 7, 10]
        self.root_ids = [0]

        # Side-normalized hands and legs share their respective projections.
        self.trunk_proj = nn.Linear(len(self.trunk_ids) * 6, out_dim)
        self.hand_proj = nn.Linear(len(self.lhand_ids) * 6, out_dim)
        self.leg_proj = nn.Linear(len(self.lleg_ids) * 6, out_dim)
        self.root_proj = nn.Linear(len(self.root_ids) * 6, out_dim)

        # Reflect the x coordinate to exchange left and right conventions.
        mirror = torch.diag(torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float32))
        self.register_buffer("mirror_mat", mirror)
        # Right multiplication in R'=MRM changes signs of the stored columns.
        self.register_buffer("mirror_col_sign", torch.tensor([-1.0, 1.0], dtype=torch.float32))

    def _mirror_rot6d(self, rot6d: torch.Tensor) -> torch.Tensor:
        """Mirror rot6d values left-to-right, preserving shape ``[..., 6]``."""
        c = rot6d.reshape(*rot6d.shape[:-1], 3, 2)
        m = self.mirror_mat.to(device=rot6d.device, dtype=rot6d.dtype)
        c = torch.einsum("ij,...jk->...ik", m, c)  # Apply the left M factor.
        sign = self.mirror_col_sign.to(device=rot6d.device, dtype=rot6d.dtype).view(
            *([1] * (c.dim() - 1)), 2
        )
        c = c * sign  # Apply the right M factor to the two stored columns.
        return c.reshape(*rot6d.shape[:-1], 6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize and project a batch of raw motion.

        Args:
            x: Floating-point motion of shape ``[B, T, J, C]`` with at least
                22 joints and 12 channels. Channels ``6:12`` are joint rot6d;
                dtype and device are preserved through the projections.

        Returns:
            Part features of shape ``[B, T, 6, out_dim]`` ordered as
            ``[spine, lhand, rhand, lleg, rleg, root]``.

        Raises:
            ValueError: If ``x`` is not rank four or lacks the required joints
                or channels.
        """
        if x.dim() != 4:
            raise ValueError(f"Expected raw motion x of shape (B,T,J,C), got {x.shape}")
        if x.shape[2] < 22 or x.shape[3] < 12:
            raise ValueError(f"Raw motion needs at least 22 joints and 12 channels, got {x.shape}")

        x = x[:, :, :22, :12]
        mean = self.normalizer.motion_mean.to(device=x.device, dtype=x.dtype)
        std = self.normalizer.motion_std.to(device=x.device, dtype=x.dtype).clamp_min(1e-8)
        if mean.shape[-1] != x.shape[-1]:
            mean = mean[:, : x.shape[-1]]
            std = std[:, : x.shape[-1]]
        x = (x - mean) / std
        rot6d = x[..., 6:12]

        trunk = rot6d[:, :, self.trunk_ids, :].reshape(rot6d.shape[0], rot6d.shape[1], -1)
        lhand = rot6d[:, :, self.lhand_ids, :]
        rhand = rot6d[:, :, self.rhand_ids, :]
        lleg = rot6d[:, :, self.lleg_ids, :]
        rleg = rot6d[:, :, self.rleg_ids, :]
        root = rot6d[:, :, self.root_ids, :].reshape(rot6d.shape[0], rot6d.shape[1], -1)

        # Mirror left limbs before using the projection shared with the right.
        lhand = self._mirror_rot6d(lhand).reshape(rot6d.shape[0], rot6d.shape[1], -1)
        rhand = rhand.reshape(rot6d.shape[0], rot6d.shape[1], -1)
        lleg = self._mirror_rot6d(lleg).reshape(rot6d.shape[0], rot6d.shape[1], -1)
        rleg = rleg.reshape(rot6d.shape[0], rot6d.shape[1], -1)

        parts = [
            self.trunk_proj(trunk),
            self.hand_proj(lhand),
            self.hand_proj(rhand),
            self.leg_proj(lleg),
            self.leg_proj(rleg),
            self.root_proj(root),
        ]
        return torch.stack(parts, dim=2)  # (B,T,6,D)


# -------------------------
# Verb-specific head
# -------------------------

class VerbHead(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_parts: int,   # The judge protocol uses six ordered parts.
        act: str,
        head_dim: int = 128,
        head_dropout: float = 0.10,
        head_kernel: int = 5,
        logit_fill: float = -1e4,  # Keep unfocused parts out of Top-k pooling.
        share_lr_head: bool = True,
    ):
        super().__init__()
        assert num_parts == 6, "The gpmask construction assumes P=6 (trunk / both hands / both legs / root)"

        self.act = act
        self.P_full = num_parts
        self.logit_fill = float(logit_fill)
        self.share_lr_head = share_lr_head

        # Expand the coarse external mapping into the six-part judge order.

        partmask = verb2parts[act][:4] if act in verb2parts else [True, True, True, True]  # spine/hands/legs/root
        gpmask = [0] * 6
        gpmask[0] = 1 if partmask[0] else 0
        gpmask[1:3] = [1, 1] if partmask[1] else [0, 0]
        gpmask[3:5] = [1, 1] if partmask[2] else [0, 0]
        gpmask[5] = 1 if partmask[3] else 0

        # A buffer follows device moves and preserves the verb mask in checkpoints.
        self.register_buffer("gpmask", torch.tensor(gpmask, dtype=torch.bool))  # (6,)

        # K is the number of focused parts for this verb.
        self.K = int(self.gpmask.sum().item())
        if self.K <= 0:
            raise ValueError(f"gpmask for verb {act} is empty (K=0); check the verb2parts mapping.")
        self.selected_part_ids = torch.where(self.gpmask)[0].tolist()
        # 0:trunk, 1:hand, 2:hand, 3:leg, 4:leg, 5:root
        self.part_type_full = [0, 1, 1, 2, 2, 3]
        self.selected_types = [self.part_type_full[p] for p in self.selected_part_ids]

        pad = head_kernel // 2
        if share_lr_head:
            # Share parameters across hands and legs, but not spine/root.
            # type_id: 0=trunk, 1=hand, 2=leg, 3=root
            self.temporal_by_type = nn.ModuleList(
                [nn.Conv1d(hidden_dim, hidden_dim, kernel_size=head_kernel, padding=pad) for _ in range(4)]
            )
            self.out_by_type = nn.ModuleList(
                [nn.Conv1d(hidden_dim, 1, kernel_size=head_kernel, padding=pad) for _ in range(4)]
            )
            self.type_to_kidx = [[] for _ in range(4)]
            for k_i, t in enumerate(self.selected_types):
                self.type_to_kidx[t].append(k_i)
        else:
            # Otherwise allocate an independent hidden channel group per part.
            self.temporal_dw = nn.Conv1d(
                in_channels=hidden_dim * self.K,
                out_channels=hidden_dim * self.K,
                kernel_size=head_kernel,
                padding=pad,
                groups=self.K,
            )
            self.out = nn.Conv1d(
                in_channels=hidden_dim * self.K,
                out_channels=self.K,
                kernel_size=head_kernel,
                padding=pad,
                groups=self.K,
            )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:

        B, T, P, H = feat.shape
        assert P == self.P_full, f"Expected P={self.P_full}, got {P}"

        # Run temporal heads only for the K parts relevant to this verb.
        x = feat[:, :, self.gpmask, :]
        K = x.shape[2]
        assert K == self.K, f"Expected K={self.K}, got {K}"

        if self.share_lr_head:
            z = x.permute(0, 2, 3, 1).contiguous()  # (B,K,H,T)
            logits_sel = feat.new_empty((B, T, K))
            for type_id in range(4):
                idxs = self.type_to_kidx[type_id]
                if not idxs:
                    continue
                z_type = z[:, idxs, :, :].reshape(B * len(idxs), H, T)
                z_type = self.temporal_by_type[type_id](z_type)
                l_type = self.out_by_type[type_id](z_type)  # (B*n,1,T)
                l_type = l_type.reshape(B, len(idxs), T).permute(0, 2, 1).contiguous()  # (B,T,n)
                logits_sel[:, :, idxs] = l_type
        else:
            z = x.permute(0, 2, 3, 1).contiguous()      # (B,K,H,T)
            z = z.view(B, K * H, T)                     # (B,K*H,T)
            z = self.temporal_dw(z)                     # (B,K*H,T)
            logits_sel = self.out(z)                    # (B,K,T)
            logits_sel = logits_sel.permute(0, 2, 1).contiguous()  # (B,T,K)

        # Scatter selected logits back into the fixed six-part output.
        logits_full = feat.new_full((B, T, self.P_full), self.logit_fill)
        logits_full[:, :, self.gpmask] = logits_sel
        return logits_full
# -------------------------
# Model: shared backbone plus a ModuleDict of verb-specific heads
# -------------------------

class PartWiseWTALSingleVerb(nn.Module):
    """Score one requested verb per motion with part-wise WTAL heads.

    This is the action component of the paper's judge mechanism. A shared raw
    motion encoder and backbone produce six-part features, while each sample's
    verb selects a dedicated head. MIL Top-k pooling turns the saliency map
    into one action-presence score per sample.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        idx = torch.tensor([0,1,1,2,2,3])
        self.raw_part_encoder = RawMotionPartEncoder(
            out_dim=cfg.in_dim,
            norm_dataset=getattr(cfg, "motion_norm_dataset", "human3d"),
        )
        self.backbone = SharedBackbone(cfg,idx=idx)

        # Only action-dictionary keys are needed to initialize verb heads.
        with open(f'HumanML3D/action_dic.pkl','rb') as f:
            self.actdic = pickle.load(f)
        self.heads = nn.ModuleDict()
        for v in self.actdic:
            if v in ['float','type']:
                continue
            if v in self.heads:
                continue
            if v not in verb2parts or verb2parts[v] == [0,0,0,0,1]:
                continue
            self.heads[v] = VerbHead(
                hidden_dim=self.cfg.hidden_dim,
                num_parts=self.cfg.num_parts,
                act=v,
                head_kernel=self.cfg.kernel_size,
            )
            print(f"Initialized head for verb '{v}'.")
    def _prepare_input(self, x: torch.Tensor) -> torch.Tensor:
        return self.raw_part_encoder(x)

    def forward(self, x: torch.Tensor, act: List[str], time_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Compute frame-part saliency and pooled action-presence scores.

        Args:
            x: Floating-point raw motion of shape ``[B, T, J, C]`` accepted by
                :class:`RawMotionPartEncoder`; expected channels are positions,
                velocities, and rot6d in ``0:3``, ``3:6``, and ``6:12``.
            act: Sequence of ``B`` verb strings, each present in ``self.heads``.
            time_mask: Boolean-compatible tensor of shape ``[B, T]`` where
                ``True`` marks valid frames.

        Returns:
            Dictionary containing ``logits_map`` and ``probs_map`` with shape
            ``[B, T, 6]``, plus ``pooled_logits`` and ``pooled_probs`` with
            shape ``[B]``. Padded map entries are zeroed. Part order is
            ``[spine, lhand, rhand, lleg, rleg, root]``.

        Raises:
            ValueError: If the mask is missing or has the wrong shape.
            KeyError: If a requested verb has no registered head.
        """
        x = self._prepare_input(x)
        B, T, P, D = x.shape
        assert P == self.cfg.num_parts
        assert len(act) == B
        if time_mask is None:
            raise ValueError("time_mask is required; it must be (B,T) with True marking valid time steps.")
        if time_mask.dim() != 2 or time_mask.shape != (B, T):
            raise ValueError(f"time_mask must have shape (B,T)=({B},{T}), got {time_mask.shape}")
        if time_mask.dtype != torch.bool:
            time_mask = time_mask.bool()
        feat = self.backbone(x, time_mask=time_mask)  # (B,T,P,H)

        # Group equal verbs to avoid dispatching a head once per sample.
        logits_map = torch.empty((B, T, P), device=x.device, dtype=feat.dtype)

        # Map each verb to its batch indices for grouped head evaluation.
        verb_to_idx: Dict[str, List[int]] = {}
        for i, v in enumerate(act):
            if v not in self.heads:
                raise KeyError(f"Verb '{v}' is not in heads. Add it to actdic first, or call add_verbs(['{v}']).")
            verb_to_idx.setdefault(v, []).append(i)

        for v, idxs in verb_to_idx.items():
            idx = torch.tensor(idxs, device=x.device, dtype=torch.long)
            logits_map[idx] = self.heads[v](feat.index_select(0, idx))  # (len,T,P)

        pooled_logits = mil_topk_pool_2d_masked(logits_map, time_mask=time_mask, cfg=self.cfg)  # (B,)
        pooled_probs = torch.sigmoid(pooled_logits)
        probs_map = torch.sigmoid(logits_map)

        m = time_mask.unsqueeze(-1).to(probs_map.dtype)  # (B,T,1)
        probs_map = probs_map * m
        logits_map = logits_map * m

        return {
            "logits_map": logits_map,
            "probs_map": probs_map,
            "pooled_logits": pooled_logits,
            "pooled_probs": pooled_probs,
        }

    
    def compute_losses(
        self,
        x,
        act,
        y: torch.Tensor,
        time_mask: torch.Tensor,
        pos_weight: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute the action judge's weakly supervised classification loss.

        Args:
            x: Raw floating-point motion accepted by :meth:`forward`.
            act: Sequence of ``B`` requested verb strings.
            y: Binary action-presence targets of shape ``[B]``.
            time_mask: Boolean-compatible valid-frame mask of shape ``[B, T]``.
            pos_weight: Optional positive-class weight. If omitted,
                ``cfg.pos_weight`` is used.

        Returns:
            A pair ``(total_loss, logs)``. ``total_loss`` is a scalar tensor;
            ``logs`` maps loss names to detached Python floats. The current
            objective uses classification loss only, while still reporting
            the smoothness and sparsity diagnostics.

        Raises:
            ValueError: If ``time_mask`` is missing or ``y`` is not ``[B]``.
        """
        if time_mask is None:
            raise ValueError("compute_losses requires time_mask:(B,T) with True marking valid steps.")
        out = self.forward(x, act, time_mask)
        pooled_logits = out["pooled_logits"]  # (B,)
        probs_map = out["probs_map"]          # (B,T,P)

        if y.dim() != 1:
            raise ValueError(f"Expected y of shape (B,), got {y.shape}")

        if pos_weight is None:
            pos_weight = torch.tensor(float(self.cfg.pos_weight), device=y.device)

        cls = F.binary_cross_entropy_with_logits(pooled_logits, y.float(), pos_weight=pos_weight)

        smoothT = temporal_smoothness_loss_masked(probs_map, time_mask=time_mask, beta=self.cfg.smooth_l1_beta)
        sparseP = part_sparsity_loss_masked(probs_map, time_mask=time_mask)
        sparseT = time_sparsity_loss_masked(probs_map, time_mask=time_mask)

        total = (
            cls
            # + self.cfg.lambda_smooth_time * smoothT
            # + self.cfg.lambda_sparse_parts * sparseP
            # + self.cfg.lambda_sparse_time * sparseT
        )

        logs = {
            "loss_total": float(total.detach().cpu()),
            "loss_cls": float(cls.detach().cpu()),
            "loss_smoothT": float(smoothT.detach().cpu()),
            "loss_sparseP": float(sparseP.detach().cpu()),
            "loss_sparseT": float(sparseT.detach().cpu()),
        }
        return total, logs
    def get_logit(self, x: torch.Tensor, act: List[str], time_mask: torch.Tensor) -> torch.Tensor:
        """Return frame-part logits for evaluation.

        Args:
            x: Raw motion accepted by :meth:`forward`.
            act: Sequence of ``B`` requested verb strings.
            time_mask: Valid-frame mask of shape ``[B, T]``.

        Returns:
            Logits of shape ``[B, T, 6]`` in
            ``[spine, lhand, rhand, lleg, rleg, root]`` order.
        """
        out = self.forward(x, act, time_mask)
        return out["logits_map"]  # (B,T,P)
# -------------------------
# Optional post-processing from saliency maps to temporal part segments
# -------------------------

@torch.no_grad()
def decode_saliency_to_segments(
    probs_map: torch.Tensor,
    thr: float = 0.55,
    min_len: int = 6,
    gap_merge: int = 3,
) -> Dict[int, Dict[str, list]]:
    """Decode frame-part saliency into inclusive temporal segments.

    Args:
        probs_map: Floating-point probabilities of shape ``[B, T, P]``.
        thr: Strict activation threshold. ``0.55`` is this legacy decoder's
            default and is not the fixed event-evaluation part threshold.
        min_len: Minimum retained segment length in frames, inclusive.
        gap_merge: Maximum number of inactive frames between merged segments.

    Returns:
        Mapping from batch index to ``{"parts": {part: [(start, end), ...]},
        "active_parts": [(start, end, [part, ...]), ...]}``. All endpoints are
        inclusive frame indices.

    Notes:
        Global activity is derived from the mean over all ``P`` parts. New
        evaluation code should prefer :func:`decode_saliency_to_segments2`,
        which restricts aggregation to explicitly focused parts.
    """
    B, T, P = probs_map.shape
    results: Dict[int, Dict[str, list]] = {}

    def _segments(mask_1d: torch.Tensor) -> list:
        segs = []
        in_seg = False
        s = 0
        for t in range(T):
            if mask_1d[t] and not in_seg:
                in_seg = True
                s = t
            if in_seg and (t == T - 1 or not mask_1d[t + 1]):
                e = t
                segs.append((s, e))
                in_seg = False
        # Merge segments separated by no more than the configured gap.
        merged = []
        for seg in segs:
            if not merged:
                merged.append(seg)
                continue
            ps, pe = merged[-1]
            cs, ce = seg
            if cs - pe - 1 <= gap_merge:
                merged[-1] = (ps, ce)
            else:
                merged.append(seg)
        # Discard segments shorter than the inclusive minimum length.
        merged = [(s, e) for (s, e) in merged if (e - s + 1) >= min_len]
        return merged

    for b in range(B):
        per_part = {}
        for p in range(P):
            mask = probs_map[b, :, p] > thr
            per_part[p] = _segments(mask)

        mean_over_parts = probs_map[b].mean(dim=-1)  # (T,)
        glob_mask = mean_over_parts > thr
        glob_segs = _segments(glob_mask)
        active_parts = []
        for (s, e) in glob_segs:
            part_scores = probs_map[b, s : e + 1].mean(dim=0)  # (P,)
            parts = (part_scores > thr).nonzero(as_tuple=False).view(-1).tolist()
            active_parts.append((s, e, parts))

        results[b] = {"parts": per_part, "active_parts": active_parts}

    return results
def decode_saliency_to_segments2(
    probs_map: torch.Tensor,
    parts_focus: torch.Tensor,
    thr_part: float = 0.55,
    thr_global: Optional[float] = None,
    global_mode: str = "any",  # "any" | "max" | "mean"
    min_len: int = 6,
    gap_merge: int = 3,
) -> Dict[int, Dict[str, list]]:
    """Decode focused part saliency and its temporal union into segments.

    Args:
        probs_map: Floating-point saliency probabilities of shape ``[B, T, P]``.
        parts_focus: Boolean or 0/1 tensor of shape ``[B, P]`` selecting parts
            relevant to each requested verb. For the six-part judge, the order
            is ``[spine, lhand, rhand, lleg, rleg, root]``.
        thr_part: Strict per-part activation threshold. ``0.55`` is this
            decoder's default, not the fixed part-match evaluation threshold.
        thr_global: Threshold for ``"max"`` and ``"mean"`` aggregation; when
            ``None``, use ``thr_part``.
        global_mode: Focused-part aggregation rule: ``"any"`` thresholds each
            part before union, while ``"max"`` and ``"mean"`` threshold the
            corresponding aggregate.
        min_len: Minimum retained segment length in frames, inclusive.
        gap_merge: Maximum number of inactive frames between merged segments.

    Returns:
        Mapping from batch index to ``{"parts": {part: [(start, end), ...]},
        "global_segs": [(start, end), ...]}``. Only focused parts appear and
        all endpoints are inclusive frame indices.

    Raises:
        ValueError: If tensor shapes mismatch or ``global_mode`` is unsupported.

    Notes:
        Part indices are categorical; no spatial adjacency is implied. Segment
        extraction and gap merging operate only along time. The defaults are
        legacy model-decoder settings, so evaluation callers must pass any
        protocol-specific thresholds explicitly.
    """
    if probs_map.dim() != 3:
        raise ValueError(f"Expected probs_map of shape (B,T,P), got {probs_map.shape}")
    if parts_focus.dim() != 2:
        raise ValueError(f"Expected parts_focus of shape (B,P), got {parts_focus.shape}")

    B, T, P = probs_map.shape
    if parts_focus.shape != (B, P):
        raise ValueError(f"parts_focus must have shape (B,P)=({B},{P}), got {parts_focus.shape}")

    if thr_global is None:
        thr_global = thr_part

    # Accept boolean masks and numeric 0/1 masks from serialized metadata.
    focus = parts_focus.to(device=probs_map.device)
    if focus.dtype != torch.bool:
        focus = focus != 0

    results: Dict[int, Dict[str, list]] = {}

    def _segments(mask_1d: torch.Tensor) -> list:
        segs = []
        in_seg = False
        s = 0
        for t in range(T):
            if bool(mask_1d[t]) and not in_seg:
                in_seg = True
                s = t
            if in_seg and (t == T - 1 or not bool(mask_1d[t + 1])):
                e = t
                segs.append((s, e))
                in_seg = False

        # Merge segments separated by no more than the configured gap.
        merged = []
        for seg in segs:
            if not merged:
                merged.append(seg)
                continue
            ps, pe = merged[-1]
            cs, ce = seg
            if cs - pe - 1 <= gap_merge:
                merged[-1] = (ps, ce)
            else:
                merged.append(seg)

        # Discard segments shorter than the inclusive minimum length.
        merged = [(s, e) for (s, e) in merged if (e - s + 1) >= min_len]
        return merged

    for b in range(B):
        focus_b = focus[b]  # (P,) bool
        idx_parts = torch.where(focus_b)[0].tolist()

        # Emit per-part segments only for explicitly focused parts.
        per_part: Dict[int, list] = {}
        for p in idx_parts:
            mask_p = probs_map[b, :, p] > thr_part
            per_part[int(p)] = _segments(mask_p)

        # Derive global segments from the union/aggregate of focused parts only.
        if len(idx_parts) == 0:
            glob_segs = []
        else:
            sub = probs_map[b, :, idx_parts]  # (T, P_focus)

            if global_mode == "any":
                glob_mask = (sub > thr_part).any(dim=-1)  # (T,)
            elif global_mode == "max":
                glob_mask = sub.max(dim=-1).values > thr_global
            elif global_mode == "mean":
                glob_mask = sub.mean(dim=-1) > thr_global
            else:
                raise ValueError(f"global_mode must be 'any', 'max', or 'mean', got {global_mode}")

            glob_segs = _segments(glob_mask)

        results[b] = {"parts": per_part, "global_segs": glob_segs}

    return results
