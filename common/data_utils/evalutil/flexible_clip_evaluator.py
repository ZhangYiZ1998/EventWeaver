"""Configurable CLIP-style text-motion evaluator architectures.

The public evaluator supports direct CLIP, trainable CLIP-token transformers,
or event-slot text encoders and flat or six-body-part motion encoders. Public
encoding methods return L2-normalized embeddings on the model device.
"""

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.utils import GroupwiseLinear


def cfg_get(cfg: Any, key: str, default: Any) -> Any:
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def set_requires_grad(module: nn.Module, requires_grad: bool) -> None:
    for param in module.parameters():
        param.requires_grad = requires_grad


def lengths_to_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    """Convert valid-frame counts ``(B,)`` to a boolean ``(B, max_len)`` mask."""
    lengths = lengths.long()
    idx = torch.arange(max_len, device=lengths.device)[None, :]
    return idx < lengths[:, None]


def get_module_device(module: nn.Module) -> torch.device:
    try:
        return next(module.parameters()).device
    except StopIteration:
        return torch.device("cpu")


@dataclass
class FlexibleEvaluatorConfig:
    INPUT_DIM: Optional[int] = None
    LATENT_DIM: int = 512
    EMBED_DIM: int = 512
    FF_SIZE: int = 1024
    NUM_LAYERS: int = 4
    NUM_HEADS: int = 8
    DROPOUT: float = 0.1
    ACTIVATION: str = "gelu"
    TEXT_ENCODER_TYPE: str = "clip"
    CLIP_BACKEND: str = "auto"
    CLIP_MODEL_NAME: str = "ViT-L/14@336px"
    CLIP_PRETRAINED: str = "openai/clip-vit-large-patch14"
    FREEZE_TEXT_ENCODER: bool = True
    FREEZE_TOKEN_EMBEDDING: bool = True
    TEXT_NUM_LAYERS: int = 8
    TEXT_NUM_HEADS: int = 8
    TEXT_FF_SIZE: int = 2048
    TEXT_DROPOUT: float = 0.1
    MAX_TEXT_LENGTH: int = 77
    INIT_LOGIT_SCALE: float = math.log(1 / 0.07)
    MOTION_ENCODER_TYPE: str = "flat"
    MOTION_PART_CONV_KERNEL_SIZE: int = 3
    TEXT_CONDITIONED_PART_MASK: bool = False
    TEXT_PART_MASK_HIDDEN_DIM: int = 256
    TEMPORAL_DOWNSAMPLE_STRIDE: int = 1
    MOTION_PART_BACKBONE_DEPTH: int = 0
    MOTION_PART_BACKBONE_KERNEL_SIZE: int = 5
    MOTION_PART_BACKBONE_PARTWISE_KERNELS: bool = True
    MOTION_PART_BACKBONE_SHARE_LR_KERNELS: bool = False
    MOTION_PART_BACKBONE_USE_CROSS_PART_ATTN: bool = False
    MOTION_PART_BACKBONE_CROSS_PART_HEADS: int = 4
    PART_SEQUENCE_NUM_LAYERS: Optional[int] = None
    PART_MASK_TEMPERATURE: float = 1.0
    PART_MASK_ENTROPY_REG_WEIGHT: float = 0.0
    QUERY_CONDITIONED_LOSS: bool = False
    QUERY_CONDITIONED_LOSS_QUERY_CHUNK: int = 1
    EVENTCOND: Optional[Any] = None


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.0, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[: x.shape[1], :].unsqueeze(0)
        return self.dropout(x)


class DepthwiseTemporalBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_parts: int,
        kernel_size: int = 5,
        dropout: float = 0.1,
        partwise_kernels: bool = True,
        share_lr_kernels: bool = False,
        g_idx: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.dim = dim
        self.num_parts = num_parts
        self.partwise_kernels = partwise_kernels
        self.share_lr_kernels = share_lr_kernels

        padding = kernel_size // 2
        if g_idx is None:
            g_idx = torch.arange(num_parts)
        self.register_buffer("group_idx", torch.as_tensor(g_idx, dtype=torch.long))

        if partwise_kernels:
            if share_lr_kernels:
                if num_parts != 6:
                    raise ValueError(
                        f"share_lr_kernels=True currently requires num_parts=6, got {num_parts}"
                    )
                self.conv_trunk = nn.Conv1d(dim, dim, kernel_size, padding=padding)
                self.conv_hand = nn.Conv1d(dim, dim, kernel_size, padding=padding)
                self.conv_leg = nn.Conv1d(dim, dim, kernel_size, padding=padding)
                self.conv_root = nn.Conv1d(dim, dim, kernel_size, padding=padding)
                self.dwconv = None
            else:
                self.dwconv = nn.Conv1d(
                    in_channels=num_parts * dim,
                    out_channels=num_parts * dim,
                    kernel_size=kernel_size,
                    padding=padding,
                    groups=num_parts,
                )
        else:
            self.dwconv = nn.Conv1d(
                in_channels=dim,
                out_channels=dim,
                kernel_size=kernel_size,
                padding=padding,
                groups=dim,
            )

        self.pw1 = GroupwiseLinear(dim, 4 * dim, g_idx=self.group_idx)
        self.pw2 = GroupwiseLinear(4 * dim, dim, g_idx=self.group_idx)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, time, num_parts, dim = x.shape
        if num_parts != self.num_parts:
            raise ValueError(f"Expected {self.num_parts} parts, got {num_parts}")
        if dim != self.dim:
            raise ValueError(f"Expected hidden dim {self.dim}, got {dim}")

        y = self.norm1(x)
        if self.partwise_kernels:
            y = y.permute(0, 2, 3, 1).contiguous()
            if self.share_lr_kernels:
                trunk = self.conv_trunk(y[:, 0])
                hands = self.conv_hand(y[:, 1:3].reshape(bsz * 2, dim, time)).reshape(bsz, 2, dim, time)
                legs = self.conv_leg(y[:, 3:5].reshape(bsz * 2, dim, time)).reshape(bsz, 2, dim, time)
                root = self.conv_root(y[:, 5])
                y = torch.cat([trunk.unsqueeze(1), hands, legs, root.unsqueeze(1)], dim=1)
                y = y.permute(0, 3, 1, 2).contiguous()
            else:
                y = y.view(bsz, num_parts * dim, time)
                y = self.dwconv(y)
                y = y.view(bsz, num_parts, dim, time).permute(0, 3, 1, 2).contiguous()
        else:
            y = y.permute(0, 2, 3, 1).contiguous().view(bsz * num_parts, dim, time)
            y = self.dwconv(y)
            y = y.view(bsz, num_parts, dim, time).permute(0, 3, 1, 2).contiguous()

        x = x + self.drop(y)
        y2 = self.norm2(x)
        y2 = self.pw2(self.drop(F.gelu(self.pw1(y2))))
        return x + self.drop(y2)


class CrossPartAttention(nn.Module):
    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, time, num_parts, dim = x.shape
        y = self.norm(x).view(bsz * time, num_parts, dim)
        y_attn, _ = self.attn(y, y, y, need_weights=False)
        y = y + self.drop(y_attn)
        return y.view(bsz, time, num_parts, dim)


class PartwiseMotionBackbone(nn.Module):
    def __init__(
        self,
        dim: int,
        num_parts: int,
        depth: int,
        kernel_size: int,
        dropout: float,
        partwise_kernels: bool = True,
        share_lr_kernels: bool = False,
        use_cross_part_attn: bool = False,
        cross_part_heads: int = 4,
    ):
        super().__init__()
        self.depth = depth
        if depth <= 0:
            self.blocks = nn.ModuleList()
            self.out_norm = nn.Identity()
            return

        group_idx = torch.tensor([0, 1, 1, 2, 2, 3], dtype=torch.long)
        blocks = []
        for _ in range(depth):
            blocks.append(
                DepthwiseTemporalBlock(
                    dim=dim,
                    num_parts=num_parts,
                    kernel_size=kernel_size,
                    dropout=dropout,
                    partwise_kernels=partwise_kernels,
                    share_lr_kernels=share_lr_kernels,
                    g_idx=group_idx,
                )
            )
            if use_cross_part_attn:
                blocks.append(CrossPartAttention(dim, heads=cross_part_heads, dropout=dropout))
        self.blocks = nn.ModuleList(blocks)
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if not self.blocks:
            return x * mask.unsqueeze(-1).unsqueeze(-1).to(dtype=x.dtype)

        valid = mask.unsqueeze(-1).unsqueeze(-1).to(dtype=x.dtype)
        x = x * valid
        for block in self.blocks:
            x = block(x)
            x = x * valid
        x = self.out_norm(x)
        return x * valid


class ResidualPartTemporalConv(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        padding = kernel_size // 2
        self.norm = nn.LayerNorm(dim)
        self.conv1 = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=padding)
        self.conv2 = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=padding)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, time, num_parts, dim = x.shape
        y = self.norm(x)
        y = y.permute(0, 2, 3, 1).reshape(bsz * num_parts, dim, time)
        y = F.gelu(self.conv1(y))
        y = self.dropout(y)
        y = self.conv2(y)
        y = y.reshape(bsz, num_parts, dim, time).permute(0, 3, 1, 2).contiguous()
        return x + self.dropout(y)


class SixPartMotionStem(nn.Module):
    """Project the fixed six-part CUSTOM242 joint layout into part tokens.

    Inputs contain 22 joints with 11 features each, either as ``(B,T,22,11)``
    or flattened ``(B,T,242)``. Part order is
    ``[spine, lhand, rhand, lleg, rleg, root]`` with the joint IDs stored in
    :attr:`PART_JOINT_IDS`.
    """
    PART_JOINT_IDS: Tuple[Tuple[int, ...], ...] = (
        (3, 6, 9, 12, 15),
        (14, 17, 19, 21),
        (13, 16, 18, 20),
        (2, 5, 8, 11),
        (1, 4, 7, 10),
        (0,),
    )

    def __init__(
        self,
        latent_dim: int,
        dropout: float = 0.1,
        kernel_size: int = 3,
        use_temporal_fuse: bool = True,
    ):
        super().__init__()
        self.use_temporal_fuse = use_temporal_fuse
        self.part_projs = nn.ModuleList(
            [nn.Linear(len(joint_ids) * 11, latent_dim) for joint_ids in self.PART_JOINT_IDS]
        )
        self.dropout = nn.Dropout(dropout)
        if self.use_temporal_fuse:
            self.temporal_conv = ResidualPartTemporalConv(latent_dim, kernel_size=kernel_size, dropout=dropout)
            self.fuse = nn.Linear(len(self.PART_JOINT_IDS) * latent_dim, latent_dim)
            self.out_norm = nn.LayerNorm(latent_dim)
        else:
            self.temporal_conv = None
            self.fuse = None
            self.out_norm = None

    def _reshape_input(self, motions: torch.Tensor) -> torch.Tensor:
        if motions.ndim == 4:
            if motions.shape[2] < 22 or motions.shape[3] != 11:
                raise ValueError(f"Expected structured motion shape (B,T,>=22,11), got {tuple(motions.shape)}")
            return motions[:, :, :22, :]
        if motions.ndim != 3:
            raise ValueError(f"Expected motion shape (B,T,D) or (B,T,J,D), got {tuple(motions.shape)}")
        if motions.shape[-1] != 22 * 11:
            raise ValueError(
                "SixPartMotionStem expects 242D features laid out as 22 joints * 11 dims, "
                f"got last dim {motions.shape[-1]}"
            )
        return motions.reshape(motions.shape[0], motions.shape[1], 22, 11)

    def extract_part_features(
        self,
        motions: torch.Tensor,
        mask: torch.Tensor,
        part_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Project masked CUSTOM242 frames to six latent part streams.

        Args:
            motions: Float tensor with shape ``(B,T,242)`` or
                ``(B,T,>=22,11)`` on the model device.
            mask: Boolean valid-frame mask with shape ``(B,T)``.
            part_weights: Optional per-sample weights with shape ``(B,6)`` in
                ``[spine,lhand,rhand,lleg,rleg,root]`` order.

        Returns:
            Tensor with shape ``(B,T,6,latent_dim)``; padded frames are zero.
        """
        motion22 = self._reshape_input(motions)
        part_feats = []
        for joint_ids, proj in zip(self.PART_JOINT_IDS, self.part_projs):
            part_motion = motion22[:, :, joint_ids, :].reshape(motion22.shape[0], motion22.shape[1], -1)
            part_feats.append(proj(part_motion))
        x = torch.stack(part_feats, dim=2)
        x = self.dropout(x)
        if part_weights is not None:
            x = x * part_weights[:, None, :, None].to(dtype=x.dtype)
        valid = mask.unsqueeze(-1).unsqueeze(-1).to(dtype=x.dtype)
        return x * valid

    def forward(
        self,
        motions: torch.Tensor,
        mask: torch.Tensor,
        part_weights: Optional[torch.Tensor] = None,
        return_part_features: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Fuse six part streams or return their unfused latent features.

        Returns:
            By default, a fused tensor with shape ``(B,T,latent_dim)``. If
            ``return_part_features`` is true, returns ``(fused, parts)`` with
            parts shaped ``(B,T,6,latent_dim)``. When temporal fusion is
            disabled, that mode returns ``(None, parts)``.

        Raises:
            RuntimeError: If fused output is requested from a stem configured
                without the temporal-fusion path.
            ValueError: If the motion layout is not CUSTOM242-compatible.
        """
        x = self.extract_part_features(motions, mask, part_weights=part_weights)
        if return_part_features and not self.use_temporal_fuse:
            return None, x
        if not self.use_temporal_fuse:
            raise RuntimeError("SixPartMotionStem fused output requested but temporal fuse path is disabled")

        valid = mask.unsqueeze(-1).unsqueeze(-1).to(dtype=x.dtype)
        x = self.temporal_conv(x)
        if part_weights is not None:
            x = x * part_weights[:, None, :, None].to(dtype=x.dtype)
        x = x * valid
        fused = self.fuse(x.reshape(x.shape[0], x.shape[1], -1))
        fused = self.out_norm(fused)
        fused = fused * mask.unsqueeze(-1).to(dtype=fused.dtype)
        if return_part_features:
            return fused, x
        return fused


class MotionEncoder(nn.Module):
    """Encode padded motion sequences into normalized evaluator embeddings.

    ``MOTION_ENCODER_TYPE`` selects ``flat`` features or one of the CUSTOM242
    six-part modes (``part6_conv``, ``part6_tokens``, ``part6_pool``, or
    ``part6_pool_transformer``). Valid lengths always denote original frame
    counts; optional temporal downsampling averages valid frames in each
    stride-sized block and uses ceiling-divided lengths.
    """
    def __init__(self, cfg: Any):
        super().__init__()
        self.input_dim = cfg_get(cfg, "INPUT_DIM", None)
        self.latent_dim = cfg_get(cfg, "LATENT_DIM", 512)
        self.embed_dim = cfg_get(cfg, "EMBED_DIM", 512)
        self.ff_size = cfg_get(cfg, "FF_SIZE", 1024)
        self.num_layers = cfg_get(cfg, "NUM_LAYERS", 4)
        self.num_heads = cfg_get(cfg, "NUM_HEADS", 8)
        self.dropout = cfg_get(cfg, "DROPOUT", 0.1)
        self.activation = cfg_get(cfg, "ACTIVATION", "gelu")
        self.motion_encoder_type = cfg_get(cfg, "MOTION_ENCODER_TYPE", "flat")
        self.text_conditioned_part_mask = bool(cfg_get(cfg, "TEXT_CONDITIONED_PART_MASK", False))
        self.temporal_downsample_stride = int(cfg_get(cfg, "TEMPORAL_DOWNSAMPLE_STRIDE", 1))
        self.part_backbone_depth = int(cfg_get(cfg, "MOTION_PART_BACKBONE_DEPTH", 0))
        self.part_backbone_partwise_kernels = bool(cfg_get(cfg, "MOTION_PART_BACKBONE_PARTWISE_KERNELS", True))
        self.part_backbone_share_lr_kernels = bool(
            cfg_get(cfg, "MOTION_PART_BACKBONE_SHARE_LR_KERNELS", False)
        )
        self.part_backbone_use_cross_part_attn = bool(
            cfg_get(cfg, "MOTION_PART_BACKBONE_USE_CROSS_PART_ATTN", False)
        )
        self.part_backbone_cross_part_heads = int(cfg_get(cfg, "MOTION_PART_BACKBONE_CROSS_PART_HEADS", 4))
        self.part_transformer_layers = int(cfg_get(cfg, "PART_SEQUENCE_NUM_LAYERS", self.num_layers))
        self.part_mask_temperature = max(float(cfg_get(cfg, "PART_MASK_TEMPERATURE", 1.0)), 1e-4)
        if self.temporal_downsample_stride < 1:
            raise ValueError(
                f"TEMPORAL_DOWNSAMPLE_STRIDE must be >= 1, got {self.temporal_downsample_stride}"
            )

        self.query_token = nn.Parameter(torch.randn(1, self.latent_dim))
        if self.motion_encoder_type in ("part6_conv", "part6_tokens", "part6_pool", "part6_pool_transformer"):
            self.part_motion_stem = SixPartMotionStem(
                latent_dim=self.latent_dim,
                dropout=self.dropout,
                kernel_size=int(cfg_get(cfg, "MOTION_PART_CONV_KERNEL_SIZE", 3)),
                use_temporal_fuse=self.motion_encoder_type == "part6_conv",
            )
            self.num_parts = len(SixPartMotionStem.PART_JOINT_IDS)
            self.part_motion_backbone = PartwiseMotionBackbone(
                dim=self.latent_dim,
                num_parts=self.num_parts,
                depth=self.part_backbone_depth,
                kernel_size=int(cfg_get(cfg, "MOTION_PART_BACKBONE_KERNEL_SIZE", 5)),
                dropout=self.dropout,
                partwise_kernels=self.part_backbone_partwise_kernels,
                share_lr_kernels=self.part_backbone_share_lr_kernels,
                use_cross_part_attn=self.part_backbone_use_cross_part_attn,
                cross_part_heads=self.part_backbone_cross_part_heads,
            )
            if self.text_conditioned_part_mask:
                part_hidden_dim = int(cfg_get(cfg, "TEXT_PART_MASK_HIDDEN_DIM", 256))
                self.text_to_part_logits = nn.Sequential(
                    nn.LayerNorm(self.embed_dim),
                    nn.Linear(self.embed_dim, part_hidden_dim),
                    nn.GELU(),
                    nn.Linear(part_hidden_dim, self.num_parts),
                )
            else:
                self.text_to_part_logits = None
            if self.motion_encoder_type in ("part6_tokens", "part6_pool_transformer"):
                self.part_token_embedding = nn.Embedding(self.num_parts, self.latent_dim)
            else:
                self.part_token_embedding = None
            self.embed_motion = None
        elif self.input_dim is None:
            self.embed_motion = nn.LazyLinear(self.latent_dim)
            self.part_motion_stem = None
            self.text_to_part_logits = None
            self.part_token_embedding = None
        else:
            self.embed_motion = nn.Linear(self.input_dim, self.latent_dim)
            self.part_motion_stem = None
            self.text_to_part_logits = None
            self.part_token_embedding = None
            self.part_motion_backbone = None
        if self.motion_encoder_type in ("flat", "part6_conv", "part6_tokens"):
            self.sequence_pos_encoder = PositionalEncoding(self.latent_dim, self.dropout, max_len=2000)
        else:
            self.sequence_pos_encoder = None
        if self.motion_encoder_type == "part6_pool_transformer":
            self.part_sequence_pos_encoder = PositionalEncoding(self.latent_dim, self.dropout, max_len=2000)
            self.part_context_norm = nn.LayerNorm(self.latent_dim)
            part_encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.latent_dim,
                nhead=self.num_heads,
                dim_feedforward=self.ff_size,
                dropout=self.dropout,
                activation=self.activation,
                batch_first=True,
            )
            self.part_sequence_transformer = nn.TransformerEncoder(
                part_encoder_layer,
                num_layers=self.part_transformer_layers,
            )
        else:
            self.part_sequence_pos_encoder = None
            self.part_context_norm = None
            self.part_sequence_transformer = None

        if self.motion_encoder_type in ("flat", "part6_conv", "part6_tokens"):
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.latent_dim,
                nhead=self.num_heads,
                dim_feedforward=self.ff_size,
                dropout=self.dropout,
                activation=self.activation,
                batch_first=True,
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=self.num_layers)
        else:
            self.transformer = None
        self.out_ln = nn.LayerNorm(self.latent_dim)
        self.out = nn.Linear(self.latent_dim, self.embed_dim)

    def _maybe_downsample_sequence(
        self,
        x_emb: torch.Tensor,
        motion_lens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.temporal_downsample_stride == 1:
            time = x_emb.shape[1]
            mask = lengths_to_mask(motion_lens.to(x_emb.device), time)
            return x_emb, motion_lens.to(x_emb.device), mask

        stride = self.temporal_downsample_stride
        bsz, time, dim = x_emb.shape
        mask = lengths_to_mask(motion_lens.to(x_emb.device), time)
        valid = mask.unsqueeze(-1).to(dtype=x_emb.dtype)
        x_masked = x_emb * valid

        pad_len = (-time) % stride
        if pad_len > 0:
            x_masked = F.pad(x_masked.transpose(1, 2), (0, pad_len)).transpose(1, 2)
            valid = F.pad(valid.transpose(1, 2), (0, pad_len)).transpose(1, 2)

        new_time = x_masked.shape[1] // stride
        x_blocks = x_masked.reshape(bsz, new_time, stride, dim)
        valid_blocks = valid.reshape(bsz, new_time, stride, 1)
        denom = valid_blocks.sum(dim=2).clamp_min(1.0)
        x_down = x_blocks.sum(dim=2) / denom
        motion_lens_down = ((motion_lens.to(x_emb.device) + stride - 1) // stride).long()
        mask_down = lengths_to_mask(motion_lens_down, new_time)
        x_down = x_down * mask_down.unsqueeze(-1).to(dtype=x_down.dtype)
        return x_down, motion_lens_down, mask_down

    def _maybe_downsample_part_sequence(
        self,
        part_x: torch.Tensor,
        motion_lens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.temporal_downsample_stride == 1:
            time = part_x.shape[1]
            mask = lengths_to_mask(motion_lens.to(part_x.device), time)
            return part_x, motion_lens.to(part_x.device), mask

        stride = self.temporal_downsample_stride
        bsz, time, num_parts, dim = part_x.shape
        mask = lengths_to_mask(motion_lens.to(part_x.device), time)
        valid = mask.unsqueeze(-1).unsqueeze(-1).to(dtype=part_x.dtype)
        part_x_masked = part_x * valid

        pad_len = (-time) % stride
        if pad_len > 0:
            part_x_masked = F.pad(part_x_masked.permute(0, 2, 3, 1), (0, pad_len)).permute(0, 3, 1, 2)
            valid = F.pad(valid.permute(0, 2, 3, 1), (0, pad_len)).permute(0, 3, 1, 2)

        new_time = part_x_masked.shape[1] // stride
        part_blocks = part_x_masked.reshape(bsz, new_time, stride, num_parts, dim)
        valid_blocks = valid.reshape(bsz, new_time, stride, 1, 1)
        denom = valid_blocks.sum(dim=2).clamp_min(1.0)
        part_down = part_blocks.sum(dim=2) / denom
        motion_lens_down = ((motion_lens.to(part_x.device) + stride - 1) // stride).long()
        mask_down = lengths_to_mask(motion_lens_down, new_time)
        part_down = part_down * mask_down.unsqueeze(-1).unsqueeze(-1).to(dtype=part_down.dtype)
        return part_down, motion_lens_down, mask_down

    def _flatten_part_tokens(
        self,
        part_x: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, time, num_parts, dim = part_x.shape
        part_ids = torch.arange(num_parts, device=part_x.device)
        part_token_bias = self.part_token_embedding(part_ids)[None, None, :, :]
        tokens = part_x + part_token_bias
        tokens = tokens.reshape(bsz, time * num_parts, dim)
        token_mask = mask.unsqueeze(-1).expand(bsz, time, num_parts).reshape(bsz, time * num_parts)
        token_part_ids = part_ids[None, None, :].expand(bsz, time, num_parts).reshape(bsz, time * num_parts)
        return tokens, token_mask, token_part_ids

    def _pool_part_features(
        self,
        part_x: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        valid = mask.unsqueeze(-1).unsqueeze(-1).to(dtype=part_x.dtype)
        part_sum = (part_x * valid).sum(dim=1)
        denom = valid.sum(dim=1).clamp_min(1.0)
        return part_sum / denom

    def _compute_part6_pool_features(
        self,
        motions: torch.Tensor,
        motion_lens: torch.Tensor,
    ) -> torch.Tensor:
        if motions.ndim > 3:
            bsz, time = motions.shape[:2]
            motions = motions.reshape(bsz, time, -1)
        mask = lengths_to_mask(motion_lens.to(motions.device), motions.shape[1])
        part_x = self.part_motion_stem.extract_part_features(motions, mask)
        if self.part_motion_backbone is not None:
            part_x = self.part_motion_backbone(part_x, mask)
        part_x, _, mask = self._maybe_downsample_part_sequence(part_x, motion_lens)
        return self._pool_part_features(part_x, mask)

    def _summarize_part_temporal_sequences(
        self,
        part_x: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        if (
            self.part_token_embedding is None
            or self.part_sequence_pos_encoder is None
            or self.part_context_norm is None
            or self.part_sequence_transformer is None
        ):
            raise RuntimeError("part6_pool_transformer requires part token embedding and token context modules")
        bsz, time, num_parts, dim = part_x.shape
        part_ids = torch.arange(num_parts, device=part_x.device)
        part_token_bias = self.part_token_embedding(part_ids)[None, None, :, :]
        tokens = part_x + part_token_bias
        summaries = []
        token_mask = mask.to(device=part_x.device)
        for part_idx in range(num_parts):
            part_tokens = tokens[:, :, part_idx, :]
            part_tokens = self.part_sequence_pos_encoder(part_tokens)
            part_tokens = self.part_sequence_transformer(part_tokens, src_key_padding_mask=~token_mask)
            part_tokens = self.part_context_norm(part_tokens)
            valid = token_mask.unsqueeze(-1).to(dtype=part_tokens.dtype)
            token_sum = (part_tokens * valid).sum(dim=1)
            denom = valid.sum(dim=1).clamp_min(1.0)
            summaries.append(token_sum / denom)
        return torch.stack(summaries, dim=1)

    def _compute_part6_temporal_summaries(
        self,
        motions: torch.Tensor,
        motion_lens: torch.Tensor,
    ) -> torch.Tensor:
        if motions.ndim > 3:
            bsz, time = motions.shape[:2]
            motions = motions.reshape(bsz, time, -1)
        mask = lengths_to_mask(motion_lens.to(motions.device), motions.shape[1])
        part_x = self.part_motion_stem.extract_part_features(motions, mask)
        if self.part_motion_backbone is not None:
            part_x = self.part_motion_backbone(part_x, mask)
        part_x, _, mask = self._maybe_downsample_part_sequence(part_x, motion_lens)
        return self._summarize_part_temporal_sequences(part_x, mask)

    def _compute_cached_part_features(
        self,
        motions: torch.Tensor,
        motion_lens: torch.Tensor,
    ) -> torch.Tensor:
        if self.motion_encoder_type == "part6_pool_transformer":
            return self._compute_part6_temporal_summaries(motions, motion_lens)
        return self._compute_part6_pool_features(motions, motion_lens)

    def _aggregate_part6_pool_features(
        self,
        pooled_parts: torch.Tensor,
        text_emb: Optional[torch.Tensor],
    ) -> torch.Tensor:
        bsz = pooled_parts.shape[0]
        part_weights = self._compute_part_weights(text_emb)
        if part_weights is None:
            part_weights = torch.full(
                (bsz, pooled_parts.shape[1]),
                1.0 / float(pooled_parts.shape[1]),
                device=pooled_parts.device,
                dtype=pooled_parts.dtype,
            )
        else:
            part_weights = part_weights.to(dtype=pooled_parts.dtype)
        pooled = (pooled_parts * part_weights.unsqueeze(-1)).sum(dim=1)
        pooled = self.out_ln(pooled)
        motion_emb = self.out(pooled)
        return F.normalize(motion_emb, dim=-1)

    def _summary_attention_pool(
        self,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        token_part_ids: torch.Tensor,
        text_emb: Optional[torch.Tensor],
    ) -> torch.Tensor:
        query = self.query_token[torch.zeros(tokens.shape[0], dtype=torch.long, device=tokens.device)]
        logits = (tokens * query[:, None, :]).sum(dim=-1) / math.sqrt(tokens.shape[-1])
        logits = logits.masked_fill(~token_mask, torch.finfo(logits.dtype).min)

        part_weights = self._compute_part_weights(text_emb)
        if part_weights is not None:
            token_part_weights = torch.gather(part_weights, 1, token_part_ids)
            logits = logits + torch.log(token_part_weights.clamp_min(1e-6))

        alpha = F.softmax(logits, dim=-1)
        alpha = alpha * token_mask.to(dtype=alpha.dtype)
        alpha = alpha / alpha.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return (tokens * alpha.unsqueeze(-1)).sum(dim=1)

    def _compute_part_weights(self, text_emb: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if self.text_to_part_logits is None or text_emb is None:
            return None
        part_logits = self.text_to_part_logits(text_emb) / self.part_mask_temperature
        if self.motion_encoder_type in ("part6_tokens", "part6_pool", "part6_pool_transformer"):
            return F.softmax(part_logits, dim=-1)
        # Keep the average weight near 1.0 so feature gating changes emphasis without collapsing scale.
        return F.softmax(part_logits, dim=-1) * float(self.num_parts)

    def forward(
        self,
        motions: torch.Tensor,
        motion_lens: torch.Tensor,
        text_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode a padded batch of motion features.

        Args:
            motions: Float tensor on the model device with shape ``(B,T,D)``.
                Six-part modes accept CUSTOM242 ``D=242``; structured
                ``(B,T,>=22,11)`` inputs are also accepted where their branch
                permits it. Flat mode expects the configured ``INPUT_DIM``.
            motion_lens: Integer valid-frame counts with shape ``(B,)``.
            text_emb: Optional normalized text embeddings with shape
                ``(B,EMBED_DIM)`` used by text-conditioned part weighting.

        Returns:
            L2-normalized motion embeddings with shape ``(B,EMBED_DIM)`` on
            the motion/model device.

        Raises:
            ValueError: If a six-part input has an incompatible shape.
            RuntimeError: If the configured encoder branch lacks required
                part-token or fusion modules.
        """
        if self.motion_encoder_type not in ("part6_conv", "part6_tokens") and motions.ndim > 3:
            bsz, time = motions.shape[:2]
            motions = motions.reshape(bsz, time, -1)

        bsz, time, _ = motions.shape
        mask = lengths_to_mask(motion_lens.to(motions.device), time)

        if self.motion_encoder_type == "part6_conv":
            part_weights = self._compute_part_weights(text_emb)
            x_emb = self.part_motion_stem(motions, mask, part_weights=part_weights)
            query_bias = None
        elif self.motion_encoder_type == "part6_pool":
            pooled_parts = self._compute_cached_part_features(motions, motion_lens)
            return self._aggregate_part6_pool_features(pooled_parts, text_emb)
        elif self.motion_encoder_type == "part6_pool_transformer":
            pooled_parts = self._compute_cached_part_features(motions, motion_lens)
            return self._aggregate_part6_pool_features(pooled_parts, text_emb)
        elif self.motion_encoder_type == "part6_tokens":
            part_x = self.part_motion_stem.extract_part_features(motions, mask)
            part_x, motion_lens, mask = self._maybe_downsample_part_sequence(part_x, motion_lens)
            token_x, token_mask, token_part_ids = self._flatten_part_tokens(part_x, mask)
            h = self.sequence_pos_encoder(token_x)
            h = self.transformer(h, src_key_padding_mask=~token_mask)
            h = self.out_ln(h)
            pooled = self._summary_attention_pool(h, token_mask, token_part_ids, text_emb)
            motion_emb = self.out(pooled)
            return F.normalize(motion_emb, dim=-1)
        else:
            x_emb = self.embed_motion(motions)
            x_emb = x_emb * mask.unsqueeze(-1).to(dtype=x_emb.dtype)
            query_bias = None

        x_emb, motion_lens, mask = self._maybe_downsample_sequence(x_emb, motion_lens)
        query = self.query_token[torch.zeros(bsz, dtype=torch.long, device=motions.device)][:, None]
        if query_bias is not None:
            query = query + query_bias.to(dtype=query.dtype)
        emb = torch.cat([query, x_emb], dim=1)

        valid_mask = torch.cat(
            [torch.ones((bsz, 1), dtype=torch.bool, device=motions.device), mask], dim=1
        )
        h = self.sequence_pos_encoder(emb)
        h = self.transformer(h, src_key_padding_mask=~valid_mask)
        h = self.out_ln(h)
        motion_emb = self.out(h[:, 0])
        return F.normalize(motion_emb, dim=-1)


class OpenAIClipAdapter(nn.Module):
    def __init__(self, model_name: str):
        super().__init__()
        try:
            import clip
        except ImportError as exc:
            raise ImportError("OpenAI clip package is not available.") from exc

        model, _ = clip.load(model_name, device="cpu", jit=False)
        self.model = model
        self.tokenize_fn = clip.tokenize
        self.hidden_size = model.token_embedding.weight.shape[1]
        self.output_dim = model.text_projection.shape[1]
        self.dtype = model.dtype

    def tokenize(self, texts: Sequence[str], device: torch.device):
        tokens = self.tokenize_fn(list(texts), truncate=True).to(device)
        attention_mask = tokens.ne(0)
        pool_indices = tokens.argmax(dim=-1)
        return tokens, attention_mask, pool_indices

    def embed_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        pos = self.model.positional_embedding[: tokens.shape[1]].type(self.dtype)
        return self.model.token_embedding(tokens).type(self.dtype) + pos

    def encode_text(self, texts: Sequence[str], device: torch.device) -> torch.Tensor:
        tokens, _, _ = self.tokenize(texts, device)
        return self.model.encode_text(tokens).float()


class HFClipAdapter(nn.Module):
    def __init__(self, pretrained: str, max_text_length: int = 77):
        super().__init__()
        try:
            from transformers import AutoTokenizer, CLIPModel
        except ImportError as exc:
            raise ImportError("transformers is not available for the HF CLIP backend.") from exc

        self.tokenizer = AutoTokenizer.from_pretrained(pretrained)
        self.model = CLIPModel.from_pretrained(pretrained)
        self.hidden_size = self.model.config.text_config.hidden_size
        self.output_dim = self.model.config.projection_dim
        self.max_text_length = max_text_length
        self.dtype = self.model.text_model.embeddings.token_embedding.weight.dtype

    def tokenize(self, texts: Sequence[str], device: torch.device):
        tokenized = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_text_length,
            return_tensors="pt",
        )
        input_ids = tokenized["input_ids"].to(device)
        attention_mask = tokenized["attention_mask"].to(device).bool()
        pool_indices = attention_mask.long().sum(dim=-1) - 1
        return input_ids, attention_mask, pool_indices

    def embed_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        pos_ids = torch.arange(tokens.shape[1], device=tokens.device).unsqueeze(0)
        tok = self.model.text_model.embeddings.token_embedding(tokens)
        pos = self.model.text_model.embeddings.position_embedding(pos_ids)
        return (tok + pos).to(self.dtype)

    def encode_text(self, texts: Sequence[str], device: torch.device) -> torch.Tensor:
        input_ids, attention_mask, _ = self.tokenize(texts, device)
        return self.model.get_text_features(
            input_ids=input_ids, attention_mask=attention_mask.long()
        ).float()


def build_clip_adapter(cfg: Any) -> nn.Module:
    """Construct the configured CLIP backend, with optional OpenAI-to-HF fallback.

    ``CLIP_BACKEND='auto'`` first tries the OpenAI CLIP model named by
    ``CLIP_MODEL_NAME`` and catches any construction error before loading the
    Hugging Face model in ``CLIP_PRETRAINED``. Explicit ``openai`` errors are
    re-raised; unsupported backend names raise ``ValueError``.
    """
    backend = cfg_get(cfg, "CLIP_BACKEND", "auto")
    if backend in ("auto", "openai"):
        try:
            return OpenAIClipAdapter(cfg_get(cfg, "CLIP_MODEL_NAME", "ViT-L/14@336px"))
        except Exception:
            if backend == "openai":
                raise
    if backend in ("auto", "hf"):
        return HFClipAdapter(
            cfg_get(cfg, "CLIP_PRETRAINED", "openai/clip-vit-large-patch14"),
            max_text_length=cfg_get(cfg, "MAX_TEXT_LENGTH", 77),
        )
    raise ValueError(f"Unsupported CLIP_BACKEND: {backend}")


class DirectCLIPTextEncoder(nn.Module):
    """Project direct CLIP text features to normalized evaluator embeddings."""
    def __init__(self, cfg: Any, adapter: nn.Module):
        super().__init__()
        self.uses_event_batch = False
        self.adapter = adapter
        self.freeze_text_encoder = cfg_get(cfg, "FREEZE_TEXT_ENCODER", True)
        self.embed_dim = cfg_get(cfg, "EMBED_DIM", 512)
        if self.freeze_text_encoder:
            set_requires_grad(self.adapter, False)

        if getattr(self.adapter, "output_dim", self.embed_dim) == self.embed_dim:
            self.project = nn.Identity()
        else:
            self.project = nn.Linear(self.adapter.output_dim, self.embed_dim)

    def forward(self, texts: Sequence[str]) -> torch.Tensor:
        device = get_module_device(self)
        if self.freeze_text_encoder:
            with torch.no_grad():
                text_emb = self.adapter.encode_text(texts, device)
        else:
            text_emb = self.adapter.encode_text(texts, device)
        text_emb = self.project(text_emb.float())
        return F.normalize(text_emb, dim=-1)


class TransformerCLIPTextEncoder(nn.Module):
    """Encode frozen CLIP token embeddings with a trainable transformer tower."""
    def __init__(self, cfg: Any, adapter: nn.Module):
        super().__init__()
        self.uses_event_batch = False
        self.adapter = adapter
        self.freeze_token_embedding = cfg_get(cfg, "FREEZE_TOKEN_EMBEDDING", True)
        set_requires_grad(self.adapter, False)

        d_model = getattr(self.adapter, "hidden_size", 768)
        self.embed_dim = cfg_get(cfg, "EMBED_DIM", 512)
        self.text_num_layers = cfg_get(cfg, "TEXT_NUM_LAYERS", 8)
        self.text_num_heads = cfg_get(cfg, "TEXT_NUM_HEADS", 8)
        self.text_ff_size = cfg_get(cfg, "TEXT_FF_SIZE", 2048)
        self.text_dropout = cfg_get(cfg, "TEXT_DROPOUT", 0.1)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=self.text_num_heads,
            dim_feedforward=self.text_ff_size,
            dropout=self.text_dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=self.text_num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, self.embed_dim)

    def forward(self, texts: Sequence[str]) -> torch.Tensor:
        device = get_module_device(self)
        tokens, attention_mask, pool_indices = self.adapter.tokenize(texts, device)
        if self.freeze_token_embedding:
            with torch.no_grad():
                x = self.adapter.embed_tokens(tokens)
        else:
            x = self.adapter.embed_tokens(tokens)
        x = x.float()
        out = self.transformer(x, src_key_padding_mask=~attention_mask)
        out = self.norm(out)
        pooled = out[torch.arange(out.shape[0], device=out.device), pool_indices]
        pooled = self.out(pooled)
        return F.normalize(pooled, dim=-1)


class EventSlotTextEncoder(nn.Module):
    """Encode event text and structured slots with the event-condition model.

    Inputs may be strings, event mappings, or an already-collated event batch.
    String payloads become events with ``local_text`` and empty ``slots``.
    Output embeddings are L2-normalized and have shape ``(B, EMBED_DIM)``.
    """
    def __init__(self, cfg: Any):
        super().__init__()
        from newproj.event_condition import EventConditionConfig, EventEncoder

        raw_event_cfg = cfg_get(cfg, "EVENTCOND", None)
        self.event_cfg = EventConditionConfig.from_obj(raw_event_cfg)
        self.event_cfg.enabled = True
        self.uses_event_batch = True
        self.encoder = EventEncoder(self.event_cfg)
        self.embed_dim = cfg_get(cfg, "EMBED_DIM", 512)
        if int(self.event_cfg.event_dim) == int(self.embed_dim):
            self.project = nn.Identity()
        else:
            self.project = nn.Linear(int(self.event_cfg.event_dim), self.embed_dim)

    def _collate_event_payloads(
        self,
        payloads: Sequence[Union[str, Mapping[str, Any]]],
    ) -> Dict[str, Any]:
        from newproj.event_condition import collate_motion_events, prepare_event_condition_item

        events: List[Dict[str, Any]] = []
        for payload in payloads:
            if isinstance(payload, str):
                event = {"local_text": str(payload), "slots": {}}
            elif isinstance(payload, Mapping):
                event = dict(payload)
            else:
                raise TypeError(
                    "EventSlotTextEncoder expects payloads to be strings or mappings, "
                    f"got {type(payload).__name__}"
                )
            events.append(
                prepare_event_condition_item(
                    event,
                    text_embed_cache_path=str(self.event_cfg.text_embed_cache_path or ""),
                    slot_hash_size=int(self.event_cfg.slot_hash_size),
                    slot_max_tokens=int(self.event_cfg.slot_max_tokens),
                )
            )
        return collate_motion_events(
            events,
            text_hash_size=int(self.event_cfg.text_hash_size),
            slot_hash_size=int(self.event_cfg.slot_hash_size),
            text_max_tokens=int(self.event_cfg.text_max_tokens),
            slot_max_tokens=int(self.event_cfg.slot_max_tokens),
        )

    def forward(
        self,
        batch_or_payloads: Union[Dict[str, Any], Sequence[Union[str, Mapping[str, Any]]]],
    ) -> torch.Tensor:
        """Collate or consume an event batch and return normalized embeddings.

        Raises:
            TypeError: If a payload is neither a string nor a mapping.
            KeyError: If an explicitly collated event batch lacks fields
                required by the configured event encoder.
        """
        from newproj.event_condition import event_batch_to_device

        if isinstance(batch_or_payloads, dict):
            if "modifier_texts" in batch_or_payloads and "slot_ids" in batch_or_payloads:
                event_batch = batch_or_payloads
            elif "event_batch" in batch_or_payloads:
                event_batch = batch_or_payloads["event_batch"]
            else:
                event_batch = self._collate_event_payloads([batch_or_payloads])
        else:
            event_batch = self._collate_event_payloads(batch_or_payloads)

        device = get_module_device(self)
        event_batch = event_batch_to_device(event_batch, device=device)
        event_feat = self.encoder(event_batch).float()
        text_emb = self.project(event_feat)
        return F.normalize(text_emb, dim=-1)


class FlexibleTextMotionEvaluator(nn.Module):
    """Standalone configurable text-motion contrastive evaluator.

    Text encoders are selected by ``TEXT_ENCODER_TYPE``: ``clip`` uses direct
    CLIP features, ``clip_transformer`` applies a trainable transformer to CLIP
    tokens, and ``event_slot`` fuses ``local_text`` with structured slots.
    ``CLIP_BACKEND`` may be ``openai``, ``hf``, or ``auto`` (OpenAI first,
    Hugging Face fallback). Motion layout and encoder behavior are controlled
    by :class:`MotionEncoder`; all public embeddings are L2-normalized.

    Raises:
        ValueError: If a text or motion encoder selection is unsupported.
        ImportError: If the selected text backend dependency is unavailable.
    """

    def __init__(self, cfg: Any):
        super().__init__()
        self.cfg = cfg
        self.motion_encoder = MotionEncoder(cfg)
        self.logit_scale = nn.Parameter(torch.ones([]) * cfg_get(cfg, "INIT_LOGIT_SCALE", math.log(1 / 0.07)))
        self.query_conditioned_loss = bool(cfg_get(cfg, "QUERY_CONDITIONED_LOSS", False))
        self.query_conditioned_loss_query_chunk = max(1, int(cfg_get(cfg, "QUERY_CONDITIONED_LOSS_QUERY_CHUNK", 1)))
        self.part_mask_entropy_reg_weight = float(cfg_get(cfg, "PART_MASK_ENTROPY_REG_WEIGHT", 0.0))

        text_encoder_type = cfg_get(cfg, "TEXT_ENCODER_TYPE", "clip")
        if text_encoder_type == "clip":
            self.clip_adapter = build_clip_adapter(cfg)
            self.text_encoder = DirectCLIPTextEncoder(cfg, self.clip_adapter)
        elif text_encoder_type == "clip_transformer":
            self.clip_adapter = build_clip_adapter(cfg)
            self.text_encoder = TransformerCLIPTextEncoder(cfg, self.clip_adapter)
        elif text_encoder_type == "event_slot":
            self.clip_adapter = None
            self.text_encoder = EventSlotTextEncoder(cfg)
        else:
            raise ValueError(f"Unsupported TEXT_ENCODER_TYPE: {text_encoder_type}")

    def encode_text(
        self,
        batch_or_text: Union[Dict[str, Any], Sequence[Union[str, Mapping[str, Any]]]],
    ) -> Union[Dict[str, Any], torch.Tensor]:
        """Encode raw text/event inputs or mutate an evaluator batch.

        Args:
            batch_or_text: Either a batch mapping containing ``text`` and
                optionally a pre-collated ``event_batch``, or a sequence of
                strings/event mappings.

        Returns:
            For a mapping, the same object with normalized ``text_emb`` of
            shape ``(B,EMBED_DIM)``; otherwise that embedding tensor directly.
            Results reside on the model device.
        """
        if isinstance(batch_or_text, dict):
            batch = batch_or_text
            text_input: Union[Dict[str, Any], Sequence[Union[str, Mapping[str, Any]]]]
            if getattr(self.text_encoder, "uses_event_batch", False) and "event_batch" in batch:
                text_input = batch["event_batch"]
            else:
                text_input = batch["text"]
            batch["text_emb"] = self.text_encoder(text_input)
            return batch
        return self.text_encoder(batch_or_text)

    def encode_motion(
        self,
        batch_or_motion: Union[Dict[str, Any], torch.Tensor],
        motion_lens: Optional[torch.Tensor] = None,
        text_emb: Optional[torch.Tensor] = None,
    ) -> Union[Dict[str, Any], torch.Tensor]:
        """Encode a padded motion tensor or mutate an evaluator batch.

        Args:
            batch_or_motion: Batch mapping with ``motions`` and
                ``motion_lens``, or a float motion tensor accepted by
                :class:`MotionEncoder`.
            motion_lens: Valid-frame counts ``(B,)`` for tensor input.
            text_emb: Optional ``(B,EMBED_DIM)`` conditioning for part-aware
                motion modes. A mapping call uses its existing ``text_emb``.

        Returns:
            The input mapping with ``motion_emb`` added, or an L2-normalized
            tensor with shape ``(B,EMBED_DIM)`` on the model device.

        Raises:
            ValueError: If tensor input is provided without ``motion_lens``.
        """
        if isinstance(batch_or_motion, dict):
            batch = batch_or_motion
            batch["motion_emb"] = self.motion_encoder(
                batch["motions"],
                batch["motion_lens"],
                text_emb=batch.get("text_emb"),
            )
            return batch
        if motion_lens is None:
            raise ValueError("motion_lens is required when calling encode_motion with a tensor.")
        return self.motion_encoder(batch_or_motion, motion_lens, text_emb=text_emb)

    def compute_contrastive_loss(self, text_emb: torch.Tensor, motion_emb: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute symmetric diagonal-pair CLIP loss for one unique-pair batch.

        Both inputs have shape ``(B,EMBED_DIM)`` and row ``i`` is treated as
        the only positive text-motion pair. Callers are responsible for batch
        uniqueness when duplicate texts or identities would create additional
        valid positives. Returns the scalar loss and detached scalar stats.
        """
        logit_scale = self.logit_scale.exp()
        logits_per_motion = logit_scale * motion_emb @ text_emb.t()
        logits_per_text = logits_per_motion.t()

        batch_size = motion_emb.shape[0]
        labels = torch.arange(batch_size, dtype=torch.long, device=motion_emb.device)
        motion_loss = F.cross_entropy(logits_per_motion, labels)
        text_loss = F.cross_entropy(logits_per_text, labels)
        loss = 0.5 * (motion_loss + text_loss)
        stats = {
            "motion_ce": float(motion_loss.item()),
            "text_ce": float(text_loss.item()),
            "clip_loss": float(loss.item()),
            "logit_scale": float(logit_scale.item()),
        }
        return loss, stats

    def compute_query_conditioned_loss(
        self,
        text_emb: torch.Tensor,
        motions: torch.Tensor,
        motion_lens: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Rank every motion under each text-conditioned part mask.

        Args:
            text_emb: Normalized text queries with shape ``(B,EMBED_DIM)``.
            motions: Padded motion features with shape ``(B,T,D)``.
            motion_lens: Valid-frame counts with shape ``(B,)``.

        Returns:
            Mean text-to-motion cross-entropy and detached scalar statistics.
            Motion features may be cached before query-specific aggregation in
            the part-pooling modes.

        Raises:
            ValueError: If the batch is empty.
        """
        batch_size = int(text_emb.shape[0])
        if batch_size <= 0:
            raise ValueError("Batch size must be positive for query-conditioned loss.")

        logit_scale = self.logit_scale.exp()
        labels = torch.arange(batch_size, dtype=torch.long, device=text_emb.device)
        loss_sum = torch.zeros((), device=text_emb.device, dtype=text_emb.dtype)

        if self.motion_encoder.motion_encoder_type in ("part6_pool", "part6_pool_transformer"):
            pooled_parts = self.motion_encoder._compute_cached_part_features(motions, motion_lens)
            for query_idx in range(batch_size):
                query_text = text_emb[query_idx : query_idx + 1]
                query_text_expanded = query_text.expand(batch_size, -1)
                motion_emb = self.motion_encoder._aggregate_part6_pool_features(
                    pooled_parts,
                    text_emb=query_text_expanded,
                )
                row_logits = logit_scale * (motion_emb * query_text_expanded).sum(dim=-1, keepdim=False)
                row_logits = row_logits.unsqueeze(0)
                loss_sum = loss_sum + F.cross_entropy(row_logits, labels[query_idx : query_idx + 1], reduction="sum")

            text_loss = loss_sum / float(batch_size)
            stats = {
                "query_ce": float(text_loss.item()),
                "clip_loss": float(text_loss.item()),
                "logit_scale": float(logit_scale.item()),
            }
            return text_loss, stats

        for start in range(0, batch_size, self.query_conditioned_loss_query_chunk):
            end = min(start + self.query_conditioned_loss_query_chunk, batch_size)
            query_text_chunk = text_emb[start:end]
            query_count = int(query_text_chunk.shape[0])

            expanded_motions = motions.unsqueeze(0).expand(query_count, *motions.shape).reshape(
                query_count * batch_size, motions.shape[1], motions.shape[2]
            )
            expanded_motion_lens = motion_lens.unsqueeze(0).expand(query_count, batch_size).reshape(query_count * batch_size)
            expanded_text_emb = query_text_chunk.unsqueeze(1).expand(query_count, batch_size, text_emb.shape[-1]).reshape(
                query_count * batch_size, text_emb.shape[-1]
            )

            motion_emb = self.motion_encoder(
                expanded_motions,
                expanded_motion_lens,
                text_emb=expanded_text_emb,
            ).reshape(query_count, batch_size, -1)
            row_logits = logit_scale * (motion_emb * query_text_chunk.unsqueeze(1)).sum(dim=-1)
            loss_sum = loss_sum + F.cross_entropy(row_logits, labels[start:end], reduction="sum")

        text_loss = loss_sum / float(batch_size)
        stats = {
            "query_ce": float(text_loss.item()),
            "clip_loss": float(text_loss.item()),
            "logit_scale": float(logit_scale.item()),
        }
        return text_loss, stats

    def compute_loss(self, batch: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute configured contrastive loss and optional part-mask regularization.

        ``batch`` must provide text/event inputs, padded ``motions``, and
        ``motion_lens``. Returned statistics include base contrastive terms and,
        when applicable, part-mask entropy and regularization values.
        """
        batch = self.encode_text(batch)
        part_mask_stats: Dict[str, float] = {}
        part_weights = self.motion_encoder._compute_part_weights(batch.get("text_emb"))
        part_mask_reg = torch.zeros((), device=batch["text_emb"].device, dtype=batch["text_emb"].dtype)
        if part_weights is not None:
            part_weights_fp32 = part_weights.float()
            part_entropy = -(part_weights_fp32 * (part_weights_fp32.clamp_min(1e-8)).log()).sum(dim=-1).mean()
            part_max_weight = part_weights_fp32.max(dim=-1).values.mean()
            part_mask_stats = {
                "part_mask_entropy": float(part_entropy.item()),
                "part_mask_max_weight": float(part_max_weight.item()),
                "part_mask_temperature": float(self.motion_encoder.part_mask_temperature),
            }
            if self.part_mask_entropy_reg_weight > 0.0:
                part_mask_reg = part_entropy.to(dtype=batch["text_emb"].dtype) * self.part_mask_entropy_reg_weight
                part_mask_stats["part_mask_entropy_reg"] = float(part_mask_reg.item())
        if self.query_conditioned_loss:
            loss, stats = self.compute_query_conditioned_loss(
                batch["text_emb"],
                batch["motions"],
                batch["motion_lens"],
            )
        else:
            batch = self.encode_motion(batch)
            loss, stats = self.compute_contrastive_loss(batch["text_emb"], batch["motion_emb"])
        if self.part_mask_entropy_reg_weight > 0.0 and part_weights is not None:
            loss = loss + part_mask_reg
        stats.update(part_mask_stats)
        if self.part_mask_entropy_reg_weight > 0.0 and part_weights is not None:
            stats["clip_loss_base"] = float(stats["clip_loss"])
            stats["clip_loss"] = float(loss.item())
        return loss, stats

    def forward(self, batch: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, float]]:
        return self.compute_loss(batch)


class FlexibleEvaluatorWrapper:
    """Inference-only adapter for dict or tuple evaluator batches."""
    def __init__(self, model: FlexibleTextMotionEvaluator, device: Union[str, torch.device]):
        self.model = model.to(device)
        self.device = torch.device(device)
        self.model.eval()

    def get_co_embeddings(self, batch_data):
        """Return paired normalized text and motion embeddings on ``device``.

        A dict supplies ``motions``, ``motion_lens``, and text/event fields.
        Tuple input must be ``(name, text, motions, motion_lens)``. Unlike the
        legacy wrapper, row order is preserved.
        """
        with torch.no_grad():
            if isinstance(batch_data, dict):
                text_batch = batch_data
                motions = batch_data["motions"].to(self.device).float()
                motion_lens = batch_data["motion_lens"].to(self.device)
            else:
                _, text, motions, motion_lens = batch_data
                text_batch = list(text)
                motions = motions.to(self.device).float()
                motion_lens = motion_lens.to(self.device)

            text_out = self.model.encode_text(text_batch)
            text_emb = text_out["text_emb"] if isinstance(text_out, dict) else text_out
            motion_emb = self.model.encode_motion(motions, motion_lens, text_emb=text_emb)
            return text_emb, motion_emb

    def get_motion_embeddings(self, batch_data):
        """Return normalized motion embeddings in input row order on ``device``."""
        with torch.no_grad():
            if isinstance(batch_data, dict):
                motions = batch_data["motions"].to(self.device).float()
                motion_lens = batch_data["motion_lens"].to(self.device)
            else:
                _, _, motions, motion_lens = batch_data
                motions = motions.to(self.device).float()
                motion_lens = motion_lens.to(self.device)
            return self.model.encode_motion(motions, motion_lens)
