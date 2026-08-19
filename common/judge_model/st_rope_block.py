import math
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from models.gaussian_diffusion import (
        GaussianDiffusion,
        space_timesteps,
        get_named_beta_schedule,
        create_named_schedule_sampler,
        ModelMeanType,
        ModelVarType,
        LossType,
        _WrappedModel,
    )
except ImportError:
    from datasets.models.gaussian_diffusion import (
        GaussianDiffusion,
        space_timesteps,
        get_named_beta_schedule,
        create_named_schedule_sampler,
        ModelMeanType,
        ModelVarType,
        LossType,
        _WrappedModel,
    )

try:
    from .utils import RoPETransformerEncoder, NormDict, AdaNorm
except ImportError:
    from models.utils import RoPETransformerEncoder, NormDict, AdaNorm

try:
    from data.datasetutil import MotionNormalizer
except ImportError:
    try:
        from datasets.data.datasetutil import MotionNormalizer
    except ImportError:
        MotionNormalizer = None


SMPL22_PART_GROUPS_4 = [
    [3, 6, 9, 12, 15],                # spin
    [14, 17, 19, 21],                 # left hand
    [13, 16, 18, 20],                 # right hand
    [2, 5, 8, 11, 1, 4, 7, 10, 0],    # legs + root joint
]


CONTACT_JOINT_IDS = [7, 8, 10, 11]
CONTACT_POINTS = len(CONTACT_JOINT_IDS)
CONTACT_CLASSES = 4
CONTACT_MASK_ID = 3


def get_smpl22_part_dims_4(rot_dim_per_joint: int = 6, append_root_xyz_to_last: bool = False) -> List[int]:
    dims = [len(g) * int(rot_dim_per_joint) for g in SMPL22_PART_GROUPS_4]
    if append_root_xyz_to_last:
        dims[-1] += 3
    return dims


class TimeEmbedding(nn.Module):
    """Sinusoidal diffusion timestep embedding + MLP."""

    def __init__(self, d_model: int, mlp_mult: int = 4):
        super().__init__()
        self.d_model = int(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * mlp_mult),
            nn.SiLU(),
            nn.Linear(self.d_model * mlp_mult, self.d_model),
        )

    @staticmethod
    def sinusoidal(t: torch.Tensor, dim: int) -> torch.Tensor:
        if t.dim() != 1:
            t = t.view(-1)
        half = dim // 2
        device = t.device
        dtype = torch.float32 if t.dtype in (torch.int32, torch.int64) else t.dtype
        t_ = t.to(dtype=dtype)
        freqs = torch.exp(-math.log(10000.0) * torch.arange(0, half, device=device, dtype=dtype) / half)
        args = t_[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.sinusoidal(t, self.d_model))


class TemporalSpatialRoPEBlock(nn.Module):
    """
    One spatio-temporal block for input x:[B,T,P,D]:
    1) Temporal: each part p uses its own RoPE Transformer along T.
    2) Spatial : for each timestep, run cross-part Transformer along P.
    """

    def __init__(
        self,
        num_parts: int,
        d_model: int,
        n_heads: int,
        temporal_layers: int = 1,
        spatial_layers: int = 1,
        d_ff: Optional[int] = None,
        ffn_mult: int = 4,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        rotary_frac: float = 1.0,
        rope_base: float = 10000.0,
        norm: str = "ln",
        act: str = "gelu",
        bias: bool = True,
        use_part_embedding: bool = True,
        adanorm_kind: str = "rms",
        adanorm_scale: float = 0.1,
    ):
        super().__init__()
        if num_parts <= 0:
            raise ValueError("num_parts must be positive")
        if norm not in NormDict:
            raise ValueError(f"norm must be one of {list(NormDict.keys())}, got {norm}")

        self.num_parts = int(num_parts)
        self.d_model = int(d_model)
        self.use_part_embedding = bool(use_part_embedding)
        self.temporal_adanorm = nn.ModuleList(
            [AdaNorm(d_model=d_model, kind=adanorm_kind, scale=adanorm_scale) for _ in range(self.num_parts)]
        )
        self.spatial_adanorm = AdaNorm(d_model=d_model, kind=adanorm_kind, scale=adanorm_scale)

        self.temporal_by_part = nn.ModuleList(
            [
                RoPETransformerEncoder(
                    n_layers=temporal_layers,
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    ffn_mult=ffn_mult,
                    dropout=dropout,
                    attn_dropout=attn_dropout,
                    rotary_frac=rotary_frac,
                    rope_base=rope_base,
                    norm=norm,
                    act=act,
                    bias=bias,
                )
                for _ in range(self.num_parts)
            ]
        )

        spatial_dim_ff = int(d_ff) if d_ff is not None else int(d_model * ffn_mult)
        spatial_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=spatial_dim_ff,
            dropout=dropout,
            activation=act if act in ("relu", "gelu") else F.silu,
            batch_first=True,
            norm_first=True,
            bias=bias,
        )
        self.spatial_encoder = nn.TransformerEncoder(spatial_layer, num_layers=spatial_layers)
        self.spatial_norm = NormDict[norm](d_model)

        if self.use_part_embedding:
            self.part_embed = nn.Embedding(self.num_parts, d_model)
            nn.init.normal_(self.part_embed.weight, mean=0.0, std=0.02)
        else:
            self.part_embed = None

    def forward(
        self,
        x: torch.Tensor,
        pos_abs: Optional[torch.Tensor] = None,
        time_padding_mask: Optional[torch.Tensor] = None,
        part_padding_mask: Optional[torch.Tensor] = None,
        temporal_attn_mask: Optional[torch.Tensor] = None,
        spatial_attn_mask: Optional[torch.Tensor] = None,
        cond: Optional[torch.Tensor] = None,
        causal_temporal: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            x: [B,T,P,D]
            pos_abs: optional [B,T], absolute frame index for RoPE.
            time_padding_mask: optional [B,T], True means padding.
            part_padding_mask: optional [B,P], True means padding.
            temporal_attn_mask: optional attention mask for temporal encoder.
            spatial_attn_mask: optional attention mask for spatial encoder (shape [P,P] or compatible).
            causal_temporal: whether temporal attention is causal.
        """
        if x.dim() != 4:
            raise ValueError(f"Expected x with shape [B,T,P,D], got {tuple(x.shape)}")
        B, T, P, D = x.shape
        if P != self.num_parts:
            raise ValueError(f"num_parts mismatch: expected {self.num_parts}, got {P}")
        if D != self.d_model:
            raise ValueError(f"d_model mismatch: expected {self.d_model}, got {D}")

        if pos_abs is None:
            pos_abs = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        elif pos_abs.shape != (B, T):
            raise ValueError(f"Expected pos_abs {(B, T)}, got {tuple(pos_abs.shape)}")

        if time_padding_mask is not None:
            if time_padding_mask.shape != (B, T):
                raise ValueError(
                    f"Expected time_padding_mask {(B, T)}, got {tuple(time_padding_mask.shape)}"
                )
            time_padding_mask = time_padding_mask.to(device=x.device, dtype=torch.bool)

        if part_padding_mask is not None:
            if part_padding_mask.shape != (B, P):
                raise ValueError(
                    f"Expected part_padding_mask {(B, P)}, got {tuple(part_padding_mask.shape)}"
                )
            part_padding_mask = part_padding_mask.to(device=x.device, dtype=torch.bool)

        cond_temporal = None
        cond_spatial = None
        if cond is not None:
            if cond.dim() == 1:
                cond = cond.unsqueeze(0)
            if cond.dim() == 2:
                if cond.shape[0] == 1 and B > 1:
                    cond = cond.expand(B, -1)
                if cond.shape != (B, D):
                    raise ValueError(f"Expected cond shape {(B, D)}, got {tuple(cond.shape)}")
                cond_temporal = cond.to(device=x.device, dtype=x.dtype)
                cond_spatial = cond_temporal[:, None, :].expand(B, T, D).reshape(B * T, D)
            elif cond.dim() == 3:
                if cond.shape[0] == 1 and B > 1:
                    cond = cond.expand(B, -1, -1)
                if cond.shape != (B, T, D):
                    raise ValueError(f"Expected cond shape {(B, T, D)}, got {tuple(cond.shape)}")
                cond_temporal = cond.to(device=x.device, dtype=x.dtype)
                cond_spatial = cond_temporal.reshape(B * T, D)
            else:
                raise ValueError(f"Expected cond with shape [B,D] or [B,T,D], got {tuple(cond.shape)}")

        temporal_out = []
        for p, temporal_encoder in enumerate(self.temporal_by_part):
            xp = x[:, :, p, :]  # [B,T,D]
            xp = self.temporal_adanorm[p](xp, cond_temporal)
            yp = temporal_encoder(
                xp,
                pos_abs=pos_abs,
                key_padding_mask=time_padding_mask,
                attn_mask=temporal_attn_mask,
                causal=causal_temporal,
            )
            temporal_out.append(yp)
        h = torch.stack(temporal_out, dim=2)  # [B,T,P,D]

        if self.part_embed is not None:
            part_ids = torch.arange(P, device=x.device)
            h = h + self.part_embed(part_ids).unsqueeze(0).unsqueeze(0)

        h_spatial = h.reshape(B * T, P, D)
        if cond_spatial is not None:
            h_spatial = self.spatial_adanorm(h_spatial, cond_spatial)
        else:
            h_spatial = self.spatial_adanorm(h_spatial, None)
        spatial_kpm = None
        if part_padding_mask is not None:
            spatial_kpm = part_padding_mask.unsqueeze(1).expand(B, T, P).reshape(B * T, P)

        h_spatial = self.spatial_encoder(
            h_spatial,
            mask=spatial_attn_mask,
            src_key_padding_mask=spatial_kpm,
        )
        h_spatial = self.spatial_norm(h_spatial)
        y = h_spatial.view(B, T, P, D)

        if time_padding_mask is not None:
            y = y.masked_fill(time_padding_mask[:, :, None, None], 0.0)
        if part_padding_mask is not None:
            y = y.masked_fill(part_padding_mask[:, None, :, None], 0.0)
        return y


class TemporalSpatialRoPEStack(nn.Module):
    """Stack multiple TemporalSpatialRoPEBlock blocks."""

    def __init__(
        self,
        num_blocks: int,
        num_parts: Optional[int],
        d_model: int,
        n_heads: int,
        part_dims: Optional[Sequence[int]] = None,
        temporal_layers: int = 1,
        spatial_layers: int = 1,
        d_ff: Optional[int] = None,
        ffn_mult: int = 4,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        rotary_frac: float = 1.0,
        rope_base: float = 10000.0,
        norm: str = "ln",
        act: str = "gelu",
        bias: bool = True,
        use_part_embedding: bool = True,
        adanorm_kind: str = "rms",
        adanorm_scale: float = 0.1,
    ):
        super().__init__()
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")
        if part_dims is not None and len(part_dims) == 0:
            raise ValueError("part_dims cannot be empty")

        self.part_dims = None if part_dims is None else [int(v) for v in part_dims]
        if self.part_dims is not None:
            if any(v <= 0 for v in self.part_dims):
                raise ValueError(f"part_dims must be positive, got {self.part_dims}")
            inferred_parts = len(self.part_dims)
            if num_parts is None:
                num_parts = inferred_parts
            elif int(num_parts) != inferred_parts:
                raise ValueError(
                    f"num_parts ({num_parts}) must equal len(part_dims) ({inferred_parts})"
                )
        elif num_parts is None:
            raise ValueError("num_parts is required when part_dims is None")

        self.num_parts = int(num_parts)
        self.d_model = int(d_model)

        if self.part_dims is not None:
            self.part_in_proj = nn.ModuleList(
                [nn.Linear(in_dim, self.d_model) for in_dim in self.part_dims]
            )
            self.part_out_proj = nn.ModuleList(
                [nn.Linear(self.d_model, out_dim) for out_dim in self.part_dims]
            )
        else:
            self.part_in_proj = None
            self.part_out_proj = None

        self.blocks = nn.ModuleList(
            [
                TemporalSpatialRoPEBlock(
                    num_parts=self.num_parts,
                    d_model=d_model,
                    n_heads=n_heads,
                    temporal_layers=temporal_layers,
                    spatial_layers=spatial_layers,
                    d_ff=d_ff,
                    ffn_mult=ffn_mult,
                    dropout=dropout,
                    attn_dropout=attn_dropout,
                    rotary_frac=rotary_frac,
                    rope_base=rope_base,
                    norm=norm,
                    act=act,
                    bias=bias,
                    use_part_embedding=use_part_embedding,
                    adanorm_kind=adanorm_kind,
                    adanorm_scale=adanorm_scale,
                )
                for _ in range(num_blocks)
            ]
        )

    @staticmethod
    def _split_tensor_by_dims(x: torch.Tensor, dims: List[int]) -> List[torch.Tensor]:
        chunks = []
        start = 0
        for d in dims:
            end = start + d
            chunks.append(x[..., start:end])
            start = end
        return chunks

    def _pack_part_inputs(
        self, x: Union[torch.Tensor, Sequence[torch.Tensor]]
    ) -> Tuple[torch.Tensor, str]:
        """
        Returns:
            packed_x: [B,T,P,D]
            input_mode: "uniform_tensor" | "part_list" | "concat_tensor"
        """
        if isinstance(x, (list, tuple)):
            if self.part_in_proj is None:
                raise ValueError("List/Tuple input requires part_dims to be set in __init__")
            if len(x) != self.num_parts:
                raise ValueError(f"Expected {self.num_parts} part tensors, got {len(x)}")

            B, T = x[0].shape[:2]
            part_feats = []
            for i, xi in enumerate(x):
                if xi.dim() != 3:
                    raise ValueError(f"Expected x[{i}] shape [B,T,Ci], got {tuple(xi.shape)}")
                if xi.shape[0] != B or xi.shape[1] != T:
                    raise ValueError(f"All part tensors must share [B,T], got x[{i}]={tuple(xi.shape)}")
                exp_dim = self.part_dims[i]
                if xi.shape[-1] != exp_dim:
                    raise ValueError(f"Expected x[{i}] last dim {exp_dim}, got {xi.shape[-1]}")
                part_feats.append(self.part_in_proj[i](xi))
            return torch.stack(part_feats, dim=2), "part_list"

        if not torch.is_tensor(x):
            raise TypeError(f"x must be Tensor or list/tuple of Tensors, got {type(x)}")
        if x.dim() != 4 and x.dim() != 3:
            raise ValueError(f"Expected x as [B,T,P,D] or [B,T,sum(part_dims)], got {tuple(x.shape)}")

        if x.dim() == 4:
            B, T, P, D = x.shape
            if P != self.num_parts:
                raise ValueError(f"Expected x.shape[2]={self.num_parts}, got {P}")
            if D != self.d_model:
                raise ValueError(f"Expected x.shape[3]={self.d_model}, got {D}")
            return x, "uniform_tensor"

        if self.part_in_proj is None:
            raise ValueError(
                "x with shape [B,T,sum(part_dims)] requires part_dims to be set in __init__"
            )
        if x.shape[-1] != sum(self.part_dims):
            raise ValueError(
                f"Expected x.shape[-1]={sum(self.part_dims)} from part_dims, got {x.shape[-1]}"
            )
        chunks = self._split_tensor_by_dims(x, self.part_dims)
        part_feats = [self.part_in_proj[i](chunks[i]) for i in range(self.num_parts)]
        return torch.stack(part_feats, dim=2), "concat_tensor"

    def _unpack_part_outputs(self, h: torch.Tensor, input_mode: str):
        if input_mode == "uniform_tensor":
            return h
        if self.part_out_proj is None:
            raise RuntimeError("part_out_proj is not initialized")

        parts = [self.part_out_proj[i](h[:, :, i, :]) for i in range(self.num_parts)]
        if input_mode == "part_list":
            return parts
        if input_mode == "concat_tensor":
            return torch.cat(parts, dim=-1)
        raise RuntimeError(f"Unknown input_mode: {input_mode}")

    def forward(
        self,
        x: Union[torch.Tensor, Sequence[torch.Tensor]],
        pos_abs: Optional[torch.Tensor] = None,
        time_padding_mask: Optional[torch.Tensor] = None,
        part_padding_mask: Optional[torch.Tensor] = None,
        temporal_attn_mask: Optional[torch.Tensor] = None,
        spatial_attn_mask: Optional[torch.Tensor] = None,
        cond: Optional[torch.Tensor] = None,
        causal_temporal: bool = False,
        return_hidden: bool = False,
    ):
        h, input_mode = self._pack_part_inputs(x)
        for block in self.blocks:
            h = block(
                h,
                pos_abs=pos_abs,
                time_padding_mask=time_padding_mask,
                part_padding_mask=part_padding_mask,
                temporal_attn_mask=temporal_attn_mask,
                spatial_attn_mask=spatial_attn_mask,
                cond=cond,
                causal_temporal=causal_temporal,
            )
        out = self._unpack_part_outputs(h, input_mode)
        if return_hidden:
            return out, h
        return out


class JointSTPartDenoiser(nn.Module):
    """
    Joint diffusion denoiser across all part groups.
    Keeps part.py style interface: forward(xt, t, key_padding_mask, ...).

    Input xt can be:
    - [B,T,sum(part_dims)] (recommended for diffusion state)
    - list of 4 tensors [B,T,Ci]
    - [B,T,P,D] (internal unified representation)
    """

    def __init__(
        self,
        opt,
        part_dims: Optional[Sequence[int]] = None,
        d_model: Optional[int] = None,
        num_blocks: Optional[int] = None,
        temporal_layers: int = 1,
        spatial_layers: int = 1,
        rotary_frac: float = 1.0,
        rope_base: float = 10000.0,
        use_part_embedding: bool = True,
        adanorm_kind: str = "rms",
        adanorm_scale: float = 0.1,
        contact_points: int = CONTACT_POINTS,
        contact_classes: int = CONTACT_CLASSES,
        contact_mask_id: int = CONTACT_MASK_ID,
        contact_emb_dim: int = 16,
    ):
        super().__init__()
        self.part_dims = list(part_dims) if part_dims is not None else get_smpl22_part_dims_4()
        self.num_parts = len(self.part_dims)
        self.d_in = sum(self.part_dims)
        self.d_model = int(d_model if d_model is not None else getattr(opt, "d_model", 128))
        n_heads = int(getattr(opt, "n_heads", 4))
        dropout = float(getattr(opt, "dropout", 0.0))
        attn_dropout = float(getattr(opt, "attn_dropout", 0.0))
        ff_mult = int(getattr(opt, "d_ff", 4))
        d_ff = ff_mult * self.d_model
        n_blocks = int(num_blocks if num_blocks is not None else getattr(opt, "n_layers", 4))
        act = getattr(opt, "act", "gelu")
        self.legs_part_idx = self.num_parts - 1

        self.contact_points = int(contact_points)
        self.contact_classes = int(contact_classes)
        self.contact_mask_id = int(contact_mask_id)
        self.contact_emb_dim = int(contact_emb_dim)

        self.time_emb = TimeEmbedding(self.d_model)
        self.stack = TemporalSpatialRoPEStack(
            num_blocks=n_blocks,
            num_parts=self.num_parts,
            part_dims=self.part_dims,
            d_model=self.d_model,
            n_heads=n_heads,
            temporal_layers=temporal_layers,
            spatial_layers=spatial_layers,
            d_ff=d_ff,
            ffn_mult=ff_mult,
            dropout=dropout,
            attn_dropout=attn_dropout,
            rotary_frac=rotary_frac,
            rope_base=rope_base,
            norm="ln",
            act=act,
            bias=True,
            use_part_embedding=use_part_embedding,
            adanorm_kind=adanorm_kind,
            adanorm_scale=adanorm_scale,
        )
        self.contact_emb = nn.Embedding(self.contact_classes, self.contact_emb_dim)
        self.contact_proj = nn.Sequential(
            nn.Linear(self.contact_points * self.contact_emb_dim, self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.contact_head_norm = nn.LayerNorm(self.d_model)
        self.contact_head = nn.Linear(
            self.d_model, self.contact_points * self.contact_classes
        )
        self.inpaint_proj = nn.Sequential(
            nn.Linear(self.d_in * 2, self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.use_inpaint_mask_tp_embed = bool(getattr(opt, "use_inpaint_mask_tp_embed", True))
        self.inpaint_mask_emb = nn.Embedding(16, self.d_model)
        self.inpaint_mask_emb_proj = nn.Identity()
        self._inpaint_tp_embed_warned = False
        self.last_contact_logits: Optional[torch.Tensor] = None

    def _build_cond(self, t: torch.Tensor, batch_size: Optional[int] = None, gcond=None, z_gate=None) -> torch.Tensor:
        cond = self.time_emb(t)
        if batch_size is not None and cond.shape[0] == 1 and batch_size > 1:
            cond = cond.expand(batch_size, -1)
        if gcond is not None:
            if gcond.dim() == 1:
                gcond = gcond.unsqueeze(0)
            gcond = gcond.to(device=cond.device, dtype=cond.dtype)
            if gcond.shape[0] == 1 and cond.shape[0] > 1:
                gcond = gcond.expand(cond.shape[0], -1)
            elif gcond.shape[0] != cond.shape[0]:
                raise ValueError(
                    f"gcond batch mismatch: gcond={tuple(gcond.shape)}, cond={tuple(cond.shape)}"
                )
            if gcond.shape[1] < self.d_model:
                if gcond.shape[1] * 2 != self.d_model:
                    raise ValueError(
                        f"gcond dim {gcond.shape[1]} incompatible with d_model {self.d_model}"
                    )
                gcond = torch.cat([gcond, gcond], dim=-1)
            elif gcond.shape[1] != self.d_model:
                raise ValueError(
                    f"gcond dim {gcond.shape[1]} incompatible with d_model {self.d_model}"
                )
            g_emb = gcond
            if z_gate is not None:
                gate = z_gate.to(device=g_emb.device, dtype=g_emb.dtype)
                if gate.dim() == 0:
                    gate = gate.view(1, 1)
                if gate.dim() == 1:
                    gate = gate.unsqueeze(0)
                if gate.shape[-1] < self.d_model:
                    if gate.shape[-1] * 2 != self.d_model:
                        raise ValueError(
                            f"z_gate dim {gate.shape[-1]} incompatible with d_model {self.d_model}"
                        )
                    gate = torch.cat([gate, gate], dim=-1)
                elif gate.shape[-1] != self.d_model:
                    raise ValueError(
                        f"z_gate dim {gate.shape[-1]} incompatible with d_model {self.d_model}"
                    )
                if gate.shape[0] == 1 and g_emb.shape[0] > 1:
                    gate = gate.expand(g_emb.shape[0], -1)
                elif gate.shape[0] != g_emb.shape[0]:
                    raise ValueError(
                        f"z_gate batch mismatch: gate={tuple(gate.shape)}, gcond={tuple(g_emb.shape)}"
                    )
                g_emb = g_emb * gate
            cond = cond + g_emb
        return cond

    def _build_contact_cond(
        self,
        B: int,
        T: int,
        device: torch.device,
        dtype: torch.dtype,
        c_input: Optional[torch.Tensor] = None,
        c_prob: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if c_prob is not None:
            if c_prob.shape != (B, T, self.contact_points, self.contact_classes):
                raise ValueError(
                    f"Expected c_prob shape {(B, T, self.contact_points, self.contact_classes)}, "
                    f"got {tuple(c_prob.shape)}"
                )
            prob = c_prob.to(device=device, dtype=dtype)
            emb_weight = self.contact_emb.weight.to(device=device, dtype=dtype)  # [C,E]
            c_emb = torch.einsum("btpc,ce->btpe", prob, emb_weight)
        else:
            if c_input is None:
                c_ids = torch.full(
                    (B, T, self.contact_points),
                    self.contact_mask_id,
                    device=device,
                    dtype=torch.long,
                )
            else:
                if c_input.shape != (B, T, self.contact_points):
                    raise ValueError(
                        f"Expected c_input shape {(B, T, self.contact_points)}, got {tuple(c_input.shape)}"
                    )
                c_ids = c_input.to(device=device, dtype=torch.long).clamp(0, self.contact_classes - 1)
            c_emb = self.contact_emb(c_ids).to(dtype=dtype)
        c_flat = c_emb.reshape(B, T, self.contact_points * self.contact_emb_dim)
        return self.contact_proj(c_flat)

    def _build_inpaint_cond(
        self,
        B: int,
        T: int,
        device: torch.device,
        dtype: torch.dtype,
        inpaint_known_mask: Optional[torch.Tensor] = None,
        inpaint_known_value: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        if inpaint_known_mask is None and inpaint_known_value is None:
            return None
        if inpaint_known_mask is None or inpaint_known_value is None:
            raise ValueError("inpaint_known_mask and inpaint_known_value must be provided together")
        if inpaint_known_mask.shape != (B, T, self.d_in):
            raise ValueError(
                f"Expected inpaint_known_mask shape {(B, T, self.d_in)}, got {tuple(inpaint_known_mask.shape)}"
            )
        if inpaint_known_value.shape != (B, T, self.d_in):
            raise ValueError(
                f"Expected inpaint_known_value shape {(B, T, self.d_in)}, got {tuple(inpaint_known_value.shape)}"
            )
        known_mask = inpaint_known_mask.to(device=device, dtype=torch.bool)
        known_value = inpaint_known_value.to(device=device, dtype=dtype)
        known_mask_f = known_mask.to(dtype=dtype)
        inp = torch.cat([known_value * known_mask_f, known_mask_f], dim=-1)
        return self.inpaint_proj(inp)

    def _build_inpaint_mask_tp_cond(
        self,
        B: int,
        T: int,
        device: torch.device,
        dtype: torch.dtype,
        inpaint_known_mask_tp: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        if inpaint_known_mask_tp is None:
            return None
        if inpaint_known_mask_tp.shape != (B, T, self.num_parts):
            raise ValueError(
                f"Expected inpaint_known_mask_tp shape {(B, T, self.num_parts)}, "
                f"got {tuple(inpaint_known_mask_tp.shape)}"
            )
        if self.num_parts != 4:
            raise ValueError(
                f"inpaint_known_mask_tp embedding currently expects num_parts=4, got {self.num_parts}"
            )
        mask_tp = inpaint_known_mask_tp.to(device=device, dtype=torch.bool)
        # Encode each [p0,p1,p2,p3] known pattern into id in [0,15].
        bit_w = torch.tensor([1, 2, 4, 8], device=device, dtype=torch.long)
        mask_id = (mask_tp.to(dtype=torch.long) * bit_w.view(1, 1, self.num_parts)).sum(dim=-1)
        cond = self.inpaint_mask_emb(mask_id.clamp(min=0, max=15))
        cond = self.inpaint_mask_emb_proj(cond)
        return cond.to(dtype=dtype)

    def _build_extra_cond(
        self,
        B: int,
        T: int,
        device: torch.device,
        dtype: torch.dtype,
        key_padding_mask: Optional[torch.Tensor] = None,
        gcond=None,
        z_gate=None,
        c_input: Optional[torch.Tensor] = None,
        c_prob: Optional[torch.Tensor] = None,
        inpaint_known_mask: Optional[torch.Tensor] = None,
        inpaint_known_value: Optional[torch.Tensor] = None,
        inpaint_known_mask_tp: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Optional[torch.Tensor]:
        del (
            B,
            T,
            device,
            dtype,
            key_padding_mask,
            gcond,
            z_gate,
            c_input,
            c_prob,
            inpaint_known_mask,
            inpaint_known_value,
            inpaint_known_mask_tp,
            kwargs,
        )
        return None

    def forward(
        self,
        xt,
        t: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        gcond=None,
        z_gate=None,
        pos_abs: Optional[torch.Tensor] = None,
        part_padding_mask: Optional[torch.Tensor] = None,
        temporal_attn_mask: Optional[torch.Tensor] = None,
        spatial_attn_mask: Optional[torch.Tensor] = None,
        causal_temporal: bool = False,
        c_input: Optional[torch.Tensor] = None,
        c_prob: Optional[torch.Tensor] = None,
        inpaint_known_mask: Optional[torch.Tensor] = None,
        inpaint_known_value: Optional[torch.Tensor] = None,
        inpaint_known_mask_tp: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        _ = kwargs

        if isinstance(xt, (list, tuple)):
            B, T = xt[0].shape[:2]
        elif torch.is_tensor(xt):
            B, T = xt.shape[0], xt.shape[1]
        else:
            raise TypeError(f"xt must be Tensor or list/tuple of Tensors, got {type(xt)}")

        cond = self._build_cond(t, batch_size=B, gcond=gcond, z_gate=z_gate)
        cond = cond.unsqueeze(1).expand(B, T, -1).contiguous()
        cond = cond + self._build_contact_cond(
            B=B,
            T=T,
            device=cond.device,
            dtype=cond.dtype,
            c_input=c_input,
            c_prob=c_prob,
        )
        inpaint_cond = self._build_inpaint_cond(
            B=B,
            T=T,
            device=cond.device,
            dtype=cond.dtype,
            inpaint_known_mask=inpaint_known_mask,
            inpaint_known_value=inpaint_known_value,
        )
        if inpaint_cond is not None:
            cond = cond + inpaint_cond
        if self.use_inpaint_mask_tp_embed:
            inpaint_tp_cond = self._build_inpaint_mask_tp_cond(
                B=B,
                T=T,
                device=cond.device,
                dtype=cond.dtype,
                inpaint_known_mask_tp=inpaint_known_mask_tp,
            )
            if inpaint_tp_cond is not None:
                cond = cond + inpaint_tp_cond
        elif inpaint_known_mask_tp is not None and not self._inpaint_tp_embed_warned:
            print("[JointSTPartDenoiser] inpaint_known_mask_tp was provided but TP-mask embedding is disabled; ignoring it.")
            self._inpaint_tp_embed_warned = True

        extra_cond = self._build_extra_cond(
            B=B,
            T=T,
            device=cond.device,
            dtype=cond.dtype,
            key_padding_mask=key_padding_mask,
            gcond=gcond,
            z_gate=z_gate,
            c_input=c_input,
            c_prob=c_prob,
            inpaint_known_mask=inpaint_known_mask,
            inpaint_known_value=inpaint_known_value,
            inpaint_known_mask_tp=inpaint_known_mask_tp,
            **kwargs,
        )
        if extra_cond is not None:
            if extra_cond.dim() == 2:
                if extra_cond.shape != (B, self.d_model):
                    raise ValueError(
                        f"Expected extra_cond [B,{self.d_model}], got {tuple(extra_cond.shape)}"
                    )
                extra_cond = extra_cond.unsqueeze(1).expand(B, T, -1)
            elif extra_cond.dim() == 3:
                if extra_cond.shape != (B, T, self.d_model):
                    raise ValueError(
                        f"Expected extra_cond [B,T,{self.d_model}], got {tuple(extra_cond.shape)}"
                    )
            else:
                raise ValueError(
                    f"extra_cond must have shape [B,{self.d_model}] or [B,T,{self.d_model}], "
                    f"got {tuple(extra_cond.shape)}"
                )
            cond = cond + extra_cond.to(device=cond.device, dtype=cond.dtype)

        time_padding_mask = None
        if key_padding_mask is not None:
            if key_padding_mask.shape != (B, T):
                raise ValueError(
                    f"Expected key_padding_mask {(B, T)}, got {tuple(key_padding_mask.shape)}"
                )
            valid = key_padding_mask.to(dtype=torch.bool, device=cond.device)
            # Keep compatibility with part.py: key_padding_mask True means valid.
            time_padding_mask = ~valid

        out, h = self.stack(
            xt,
            pos_abs=pos_abs,
            time_padding_mask=time_padding_mask,
            part_padding_mask=part_padding_mask,
            temporal_attn_mask=temporal_attn_mask,
            spatial_attn_mask=spatial_attn_mask,
            cond=cond,
            causal_temporal=causal_temporal,
            return_hidden=True,
        )
        legs_h = h[:, :, self.legs_part_idx, :]
        contact_logits = self.contact_head(self.contact_head_norm(legs_h))
        self.last_contact_logits = contact_logits.view(B, T, self.contact_points, self.contact_classes)
        return out


def compute_mse_loss(pred, target, timepad_mask, group_mask=None, weight=1.0):
    """
    Compatible local copy of datasets/common/datautil.py::compute_mse_loss.
    timepad_mask: True means invalid/padding.
    """
    diff = (pred - target) ** 2
    diff = diff.mean(dim=-1)
    if group_mask is not None:
        assert diff.dim() == 3
        mask = torch.zeros_like(group_mask, dtype=torch.float32, device=pred.device)
        mask[group_mask] = weight
        diff = diff * mask.unsqueeze(1)
        diff = diff.sum(dim=-1) / mask.sum(dim=-1).clamp_min(1e-8).unsqueeze(-1)
    else:
        diff = diff.mean(dim=-1) if diff.dim() == 3 else diff
    mask = timepad_mask == False
    if mask.sum() == 0:
        return torch.tensor(0.0, device=pred.device), torch.zeros(pred.shape[0], device=pred.device)
    diff = diff * mask
    loss = diff.sum() / mask.sum()
    loss_batch = diff.sum(dim=-1) / mask.sum(dim=-1).clamp_min(1)
    return loss, loss_batch


class MotionDiffusion(GaussianDiffusion):
    """Wrapper that supports timestep respacing while keeping wrapped model behavior."""

    def __init__(self, use_timesteps, **kwargs):
        self.use_timesteps = set(use_timesteps)
        self.timestep_map = []
        self.original_num_steps = len(kwargs["betas"])

        base_diffusion = GaussianDiffusion(**kwargs)
        last_alpha_cumprod = 1.0
        new_betas = []
        for i, alpha_cumprod in enumerate(base_diffusion.alphas_cumprod):
            if i in self.use_timesteps:
                new_betas.append(1 - alpha_cumprod / last_alpha_cumprod)
                last_alpha_cumprod = alpha_cumprod
                self.timestep_map.append(i)
        kwargs["betas"] = np.array(new_betas)
        super().__init__(**kwargs)

    def p_mean_variance(self, model, *args, **kwargs):  # pylint: disable=signature-differs
        return super().p_mean_variance(self._wrap_model(model), *args, **kwargs)

    def condition_mean(self, cond_fn, *args, **kwargs):
        return super().condition_mean(self._wrap_model(cond_fn), *args, **kwargs)

    def condition_score(self, cond_fn, *args, **kwargs):
        return super().condition_score(self._wrap_model(cond_fn), *args, **kwargs)

    def _wrap_model(self, model):
        if isinstance(model, _WrappedModel):
            return model
        return _WrappedModel(model, self.timestep_map, self.rescale_timesteps, self.original_num_steps)

    def _scale_timesteps(self, t):
        return t

    def ddim_tsample(
        self,
        x_start,
        model,
        start_step,
        K=1,
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        device=None,
        eta=0.0,
        cond_fn_with_grad=False,
    ):
        if device is None:
            device = next(model.parameters()).device
        if noise is None:
            noise = torch.randn_like(x_start)
        x_t = self.q_sample(x_start, start_step, noise=noise)
        if model_kwargs is None:
            model_kwargs = {}

        sample_fn = self.ddim_sample_with_grad if cond_fn_with_grad else self.ddim_sample
        for i in range(K):
            t = start_step - i
            if cond_fn_with_grad:
                out = sample_fn(
                    model,
                    x_t,
                    t,
                    clip_denoised=clip_denoised,
                    denoised_fn=denoised_fn,
                    cond_fn=cond_fn,
                    model_kwargs=model_kwargs,
                    eta=eta,
                )
            else:
                with torch.no_grad():
                    out = sample_fn(
                        model,
                        x_t,
                        t,
                        clip_denoised=clip_denoised,
                        denoised_fn=denoised_fn,
                        cond_fn=cond_fn,
                        model_kwargs=model_kwargs,
                        eta=eta,
                    )
            x_t = out["sample"]
        model_output = self._wrap_model(model)(x_t, t - 1, **model_kwargs)
        return model_output


class JointSTDiffusion(nn.Module):
    """
    Joint diffusion wrapper for JointSTPartDenoiser.
    Keeps MotionDiffusion/STDiffusion style while centralizing loss_rollout in this file.
    """

    def __init__(self, diff_cfg, model_opt, part_dims: Optional[Sequence[int]] = None):
        super().__init__()
        self.part_dims = list(part_dims) if part_dims is not None else get_smpl22_part_dims_4()
        self.num_parts = len(self.part_dims)
        self.D = int(sum(self.part_dims))
        self.legs_start = int(sum(self.part_dims[:-1]))
        self.legs_dim = int(self.part_dims[-1])
        if self.legs_dim < 6:
            raise ValueError(
                f"Expected last part dim >= 6 with root6d in legs group, got {self.legs_dim}."
            )
        self.diffusion_steps = int(diff_cfg.DIFFUSION_STEPS)
        self.beta_scheduler = diff_cfg.BETA_SCHEDULER
        self.sampler_name = diff_cfg.SAMPLER

        self.net = JointSTPartDenoiser(
            model_opt,
            part_dims=self.part_dims,
            d_model=model_opt.d_model,
            contact_points=CONTACT_POINTS,
            contact_classes=CONTACT_CLASSES,
            contact_mask_id=CONTACT_MASK_ID,
        )

        self.betas = get_named_beta_schedule(self.beta_scheduler, self.diffusion_steps)
        timestep_respacing = [self.diffusion_steps]
        self.diffusion = MotionDiffusion(
            use_timesteps=space_timesteps(self.diffusion_steps, timestep_respacing),
            betas=self.betas,
            model_mean_type=ModelMeanType.START_X,
            model_var_type=ModelVarType.FIXED_SMALL,
            loss_type=LossType.MSE,
            rescale_timesteps=False,
        )
        self.sampler = create_named_schedule_sampler(self.sampler_name, self.diffusion)

        self.diffusion_test = MotionDiffusion(
            use_timesteps=space_timesteps(self.diffusion_steps, diff_cfg.STRATEGY),
            betas=self.betas,
            model_mean_type=ModelMeanType.START_X,
            model_var_type=ModelVarType.FIXED_SMALL,
            loss_type=LossType.MSE,
            rescale_timesteps=False,
        )

        offsets = [0]
        for d in self.part_dims:
            offsets.append(offsets[-1] + d)
        self.part_offsets = offsets
        self._motion_mean = None
        self._motion_std = None
        self.contact_y_th = 0.2
        self.contact_v_th = 0.05
        self.contact_beta = 0.05
        self.contact_lambda = 0.4
        self.contact_corrupt_window = 5
        self.p_min = 0.05
        self.p_max = 1.0
        self.p_gamma = 2.0
        self.uncertainty_window = 5
        self.lambda_u = 0.2
        self.regret_eta = 0.1
        self.inpaint_known_weight = 0.1

    @staticmethod
    def _select_scalar(x, idx=0):
        if isinstance(x, (list, tuple)):
            if len(x) == 0:
                raise ValueError("Empty list/tuple parameter")
            if len(x) == 1:
                return x[0]
            first = x[0]
            all_same = all(v == first for v in x)
            if not all_same:
                raise ValueError(
                    "JointSTDiffusion expects scalar P/K/t (or an all-equal list/tuple) in joint mode."
                )
            return first
        return x

    def _ensure_motion_normalizer(self):
        if self._motion_mean is not None and self._motion_std is not None:
            return self._motion_mean, self._motion_std

        if MotionNormalizer is not None:
            try:
                normalizer = MotionNormalizer("human3d")
                self._motion_mean = normalizer.motion_mean.float()
                self._motion_std = normalizer.motion_std.float()
                return self._motion_mean, self._motion_std
            except Exception:
                pass

        dataset_root = Path(__file__).resolve().parents[1]
        repo_root = dataset_root.parent
        candidates = [
            (dataset_root / "HumanML3D" / "mean_new.npy", dataset_root / "HumanML3D" / "std_new.npy"),
            (repo_root / "HumanML3D" / "mean_new.npy", repo_root / "HumanML3D" / "std_new.npy"),
            (Path.cwd() / "HumanML3D" / "mean_new.npy", Path.cwd() / "HumanML3D" / "std_new.npy"),
        ]
        for mean_path, std_path in candidates:
            if mean_path.exists() and std_path.exists():
                mean = torch.from_numpy(np.load(str(mean_path))).float()
                std = torch.from_numpy(np.load(str(std_path))).float()
                self._motion_mean = mean
                self._motion_std = std
                return self._motion_mean, self._motion_std

        raise RuntimeError(
            "Cannot load human3d motion normalization stats. "
            "Please provide x_start with shape [B,T,sum(part_dims)] directly."
        )

    def _normalize_motion(self, motion: torch.Tensor) -> torch.Tensor:
        if motion.dim() != 4:
            raise ValueError(f"Expected raw motion [B,T,J,C], got {tuple(motion.shape)}")
        if motion.shape[2] < 22 or motion.shape[3] < 12:
            raise ValueError(
                f"Raw motion must contain at least [22,12] channels, got {tuple(motion.shape[2:])}"
            )
        mean_all, std_all = self._ensure_motion_normalizer()
        if mean_all.dim() != 2 or std_all.dim() != 2:
            raise RuntimeError(
                f"Unexpected motion stats shape mean={tuple(mean_all.shape)}, std={tuple(std_all.shape)}"
            )
        if mean_all.shape[0] < 22 or mean_all.shape[1] < 12:
            raise RuntimeError(
                f"Motion stats too small: mean={tuple(mean_all.shape)}, std={tuple(std_all.shape)}"
            )
        motion = motion[:, :, :22, :12]
        mean = mean_all[:22, :12].to(device=motion.device, dtype=motion.dtype)
        std = std_all[:22, :12].to(device=motion.device, dtype=motion.dtype).clamp_min(1e-8)
        return (motion - mean) / std

    def _motion_to_joint_feature(self, motion: torch.Tensor) -> torch.Tensor:
        x = self._normalize_motion(motion)
        B, T = x.shape[:2]
        chunks = []
        for ids in SMPL22_PART_GROUPS_4:
            rot = x[:, :, ids, 6:12].reshape(B, T, -1)
            chunks.append(rot)
        x_start = torch.cat(chunks, dim=-1)
        if x_start.shape[-1] != self.D:
            raise RuntimeError(f"Packed joint feature dim mismatch: expected {self.D}, got {x_start.shape[-1]}")
        return x_start

    def _parse_rollout_inputs(self, x_start, key_padding_mask, P, K, model_kwargs_extra):
        motion_raw = None
        if isinstance(x_start, dict):
            batch = x_start
            if K is None:
                K = P
                P = key_padding_mask
            if P is None or K is None:
                raise ValueError("For batch input, expected call style loss_rollout(batch, P, K, ...).")
            if "motions" not in batch or "kwargs" not in batch:
                raise ValueError("batch input must contain keys: 'motions' and 'kwargs'")
            motion = batch["motions"]
            if not torch.is_tensor(motion):
                raise TypeError(f"batch['motions'] must be Tensor, got {type(motion)}")
            if motion.dim() == 3:
                if motion.shape[-1] != self.D:
                    raise ValueError(
                        f"batch['motions'] with dim=3 must be [B,T,{self.D}], got {tuple(motion.shape)}"
                    )
                x_start = motion
            elif motion.dim() == 4:
                motion_raw = motion[:, :, :22, :12]
                x_start = self._motion_to_joint_feature(motion)
            else:
                raise ValueError(
                    f"Unsupported batch['motions'] shape {tuple(motion.shape)}; "
                    "expected [B,T,D] or [B,T,22,12+]."
                )

            batch_kwargs = dict(batch["kwargs"])
            if "key_padding_mask" not in batch_kwargs:
                raise ValueError("batch['kwargs'] must contain key_padding_mask")
            key_padding_mask = batch_kwargs.pop("key_padding_mask")
            merged_kwargs = batch_kwargs
            if model_kwargs_extra is not None:
                merged_kwargs.update(model_kwargs_extra)
            model_kwargs_extra = merged_kwargs
        if P is None or K is None:
            raise ValueError("P and K must be provided.")
        if key_padding_mask is None:
            raise ValueError("key_padding_mask is required.")
        return x_start, key_padding_mask, P, K, model_kwargs_extra, motion_raw

    @staticmethod
    def _validate_roll_params(p_val: float, k_val: int, tmax: int):
        if p_val < 0.0 or p_val > 1.0:
            raise ValueError(f"P must be in [0,1], got {p_val}")
        if k_val < 1:
            raise ValueError(f"K must be >= 1, got {k_val}")
        if k_val >= tmax:
            raise ValueError(f"K must be < diffusion_test.num_timesteps ({tmax}), got {k_val}")

    def _build_kwargs(self, key_padding_mask: torch.Tensor, extra_kwargs: Optional[dict] = None):
        if key_padding_mask.dim() != 2:
            raise ValueError(f"Expected key_padding_mask [B,T], got {tuple(key_padding_mask.shape)}")
        kwargs = {"key_padding_mask": key_padding_mask}
        if extra_kwargs is not None:
            kwargs.update(extra_kwargs)
        return kwargs

    def _to_joint_inpaint_value(self, value: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(value):
            raise TypeError(f"inpaint_known_value must be Tensor, got {type(value)}")
        if value.dim() == 3 and value.shape[-1] == self.D:
            return value
        if value.dim() == 4 and value.shape[2] >= 22 and value.shape[3] >= 12:
            return self._motion_to_joint_feature(value)
        raise ValueError(
            f"Unsupported inpaint_known_value shape {tuple(value.shape)}; "
            f"expected [B,T,{self.D}] or [B,T,22,12+]."
        )

    def _to_joint_inpaint_mask(self, mask: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(mask):
            raise TypeError(f"inpaint_known_mask must be Tensor, got {type(mask)}")
        if mask.dim() == 3 and mask.shape[-1] == self.D:
            return mask.to(dtype=torch.bool)
        if mask.dim() == 4 and mask.shape[2] >= 22 and mask.shape[3] >= 12:
            m = mask.to(dtype=torch.bool)[:, :, :22, 6:12]
            chunks = []
            for ids in SMPL22_PART_GROUPS_4:
                chunks.append(m[:, :, ids, :].reshape(m.shape[0], m.shape[1], -1))
            return torch.cat(chunks, dim=-1)
        raise ValueError(
            f"Unsupported inpaint_known_mask shape {tuple(mask.shape)}; "
            f"expected [B,T,{self.D}] or [B,T,22,12+]."
        )

    def _to_joint_inpaint_mask_tp(self, mask_tp: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(mask_tp):
            raise TypeError(f"inpaint_known_mask_tp must be Tensor, got {type(mask_tp)}")
        if mask_tp.dim() != 3:
            raise ValueError(
                f"Unsupported inpaint_known_mask_tp shape {tuple(mask_tp.shape)}; "
                f"expected [B,T,{self.num_parts}]."
            )
        if mask_tp.shape[-1] != self.num_parts:
            raise ValueError(
                f"Unsupported inpaint_known_mask_tp shape {tuple(mask_tp.shape)}; "
                f"expected last dim {self.num_parts}."
            )
        return mask_tp.to(dtype=torch.bool)

    def _tp_mask_to_joint_inpaint_mask(self, mask_tp: torch.Tensor) -> torch.Tensor:
        if mask_tp.dim() != 3 or mask_tp.shape[-1] != self.num_parts:
            raise ValueError(
                f"Expected inpaint_known_mask_tp [B,T,{self.num_parts}], got {tuple(mask_tp.shape)}"
            )
        B, T, _ = mask_tp.shape
        mask_d = torch.zeros(B, T, self.D, device=mask_tp.device, dtype=torch.bool)
        for i in range(self.num_parts):
            s, e = self.part_offsets[i], self.part_offsets[i + 1]
            mask_d[:, :, s:e] = mask_tp[:, :, i : i + 1]
        return mask_d

    def _joint_inpaint_mask_to_tp_mask(self, mask_d: torch.Tensor) -> torch.Tensor:
        if mask_d.dim() != 3 or mask_d.shape[-1] != self.D:
            raise ValueError(f"Expected inpaint_known_mask [B,T,{self.D}], got {tuple(mask_d.shape)}")
        parts = []
        for i in range(self.num_parts):
            s, e = self.part_offsets[i], self.part_offsets[i + 1]
            parts.append(mask_d[:, :, s:e].all(dim=-1, keepdim=True))
        return torch.cat(parts, dim=-1)

    def _extract_inpaint_inputs(
        self,
        model_kwargs: dict,
        x_ref: Optional[torch.Tensor] = None,
    ):
        known_mask = model_kwargs.get("inpaint_known_mask", None)
        known_mask_tp = model_kwargs.get("inpaint_known_mask_tp", None)
        known_value = model_kwargs.get("inpaint_known_value", None)
        if known_mask is None and known_mask_tp is None and known_value is None:
            return None, None, None
        if known_value is None:
            raise ValueError("inpaint_known_value is required when inpainting is enabled.")

        known_value = self._to_joint_inpaint_value(known_value)
        known_mask_d = None
        known_mask_tp_t = None
        if known_mask is not None:
            known_mask_d = self._to_joint_inpaint_mask(known_mask)
        if known_mask_tp is not None:
            known_mask_tp_t = self._to_joint_inpaint_mask_tp(known_mask_tp)
            known_mask_from_tp = self._tp_mask_to_joint_inpaint_mask(known_mask_tp_t)
            if known_mask_d is None:
                known_mask_d = known_mask_from_tp
            else:
                known_mask_from_tp = known_mask_from_tp.to(device=known_mask_d.device)
                if torch.equal(known_mask_d, known_mask_from_tp):
                    pass
                else:
                    raise ValueError(
                        "inpaint_known_mask_tp is inconsistent with inpaint_known_mask after tp->d expansion."
                    )
        if known_mask_d is None:
            raise ValueError("At least one of inpaint_known_mask or inpaint_known_mask_tp must be provided.")
        if known_mask_tp_t is None:
            known_mask_tp_t = self._joint_inpaint_mask_to_tp_mask(known_mask_d)

        if known_mask_d.shape != known_value.shape:
            raise ValueError(
                f"inpaint mask/value shape mismatch: mask={tuple(known_mask_d.shape)}, value={tuple(known_value.shape)}"
            )
        if x_ref is not None and known_mask_d.shape != x_ref.shape:
            raise ValueError(
                f"inpaint mask/value shape {tuple(known_mask_d.shape)} must match x_ref {tuple(x_ref.shape)}"
            )
        if x_ref is not None:
            known_mask_d = known_mask_d.to(device=x_ref.device, dtype=torch.bool)
            known_value = known_value.to(device=x_ref.device, dtype=x_ref.dtype)
            known_mask_tp_t = known_mask_tp_t.to(device=x_ref.device, dtype=torch.bool)
        return known_mask_d, known_value, known_mask_tp_t

    def _derive_contact_known_mask(
        self,
        inpaint_known_mask: Optional[torch.Tensor],
        key_padding_mask: Optional[torch.Tensor],
        inpaint_known_mask_tp: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        if inpaint_known_mask_tp is not None:
            if inpaint_known_mask_tp.dim() != 3 or inpaint_known_mask_tp.shape[-1] != self.num_parts:
                raise ValueError(
                    f"Expected inpaint_known_mask_tp [B,T,{self.num_parts}], got {tuple(inpaint_known_mask_tp.shape)}"
                )
            leg_known = inpaint_known_mask_tp[:, :, self.num_parts - 1 : self.num_parts]
        else:
            if inpaint_known_mask is None:
                return None
            if inpaint_known_mask.dim() != 3 or inpaint_known_mask.shape[-1] != self.D:
                raise ValueError(
                    f"Expected inpaint_known_mask [B,T,{self.D}], got {tuple(inpaint_known_mask.shape)}"
                )
            leg_mask = inpaint_known_mask[:, :, self.legs_start : self.legs_start + self.legs_dim]
            leg_known = leg_mask.all(dim=-1, keepdim=True)
        contact_known = leg_known.expand(-1, -1, CONTACT_POINTS)
        if key_padding_mask is not None:
            contact_known = contact_known & key_padding_mask.to(dtype=torch.bool, device=contact_known.device).unsqueeze(-1)
        return contact_known

    def _apply_contact_inpaint_mask(
        self,
        c_input: torch.Tensor,
        c_prob: Optional[torch.Tensor],
        contact_known_mask: Optional[torch.Tensor],
    ):
        if contact_known_mask is None:
            return c_input, c_prob
        if c_input.shape != contact_known_mask.shape:
            raise ValueError(
                f"contact_known_mask shape {tuple(contact_known_mask.shape)} incompatible with c_input {tuple(c_input.shape)}"
            )
        c_input = c_input.clone()
        c_input[~contact_known_mask] = CONTACT_MASK_ID
        if c_prob is None:
            return c_input, None
        if c_prob.shape[:3] != contact_known_mask.shape:
            raise ValueError(
                f"contact_known_mask shape {tuple(contact_known_mask.shape)} incompatible with c_prob {tuple(c_prob.shape)}"
            )
        c_prob = c_prob.clone()
        mask_vec = torch.zeros(c_prob.shape[-1], device=c_prob.device, dtype=c_prob.dtype)
        mask_vec[CONTACT_MASK_ID] = 1.0
        c_prob[~contact_known_mask] = mask_vec
        return c_input, c_prob

    @staticmethod
    def _slice_lora_per_layer(lora_per_layer, batch_mask: torch.Tensor):
        if lora_per_layer is None:
            return None
        sliced = []
        for layer in lora_per_layer:
            if layer is None:
                sliced.append(None)
                continue
            layer_out = {}
            for key, pair in layer.items():
                if pair is None:
                    continue
                A, B = pair
                layer_out[key] = (A[batch_mask], B[batch_mask])
            sliced.append(layer_out)
        return sliced

    @staticmethod
    def _slice_text_batch(text_batch, batch_mask: Optional[torch.Tensor], full_B: int):
        if batch_mask is None or text_batch is None or not isinstance(text_batch, dict):
            return text_batch
        idx = batch_mask.nonzero(as_tuple=False).flatten().tolist()
        out = {}
        for key, value in text_batch.items():
            if torch.is_tensor(value) and value.dim() > 0 and int(value.shape[0]) == full_B:
                out[key] = value[batch_mask]
            elif isinstance(value, list) and len(value) == full_B:
                out[key] = [value[i] for i in idx]
            elif isinstance(value, tuple) and len(value) == full_B:
                out[key] = tuple(value[i] for i in idx)
            else:
                out[key] = value
        return out

    @staticmethod
    def _slice_boundary_windows(boundary_windows, batch_mask: Optional[torch.Tensor], full_B: int):
        if batch_mask is None or boundary_windows is None:
            return boundary_windows
        if not isinstance(boundary_windows, (list, tuple)):
            return boundary_windows
        out = []
        for value in boundary_windows:
            if torch.is_tensor(value) and value.dim() > 0 and int(value.shape[0]) == full_B:
                out.append(value[batch_mask])
            else:
                out.append(value)
        return type(boundary_windows)(out)

    def _build_part_kwargs(
        self,
        model_kwargs: dict,
        c_input: Optional[torch.Tensor] = None,
        c_prob: Optional[torch.Tensor] = None,
        batch_mask: Optional[torch.Tensor] = None,
    ):
        base_mask = model_kwargs["key_padding_mask"]
        full_B = int(base_mask.shape[0])
        timemask = base_mask if batch_mask is None else base_mask[batch_mask]
        part_kwargs = {"key_padding_mask": timemask}

        lora_per_layer = model_kwargs.get("lora_per_layer", None)
        if lora_per_layer is not None:
            if batch_mask is None:
                part_kwargs["lora_per_layer"] = lora_per_layer
            else:
                part_kwargs["lora_per_layer"] = self._slice_lora_per_layer(lora_per_layer, batch_mask)

        gcond = model_kwargs.get("gcond", None)
        if gcond is not None:
            if batch_mask is not None and gcond.dim() > 0 and gcond.shape[0] == full_B:
                gcond = gcond[batch_mask]
            part_kwargs["gcond"] = gcond

        z_gate = model_kwargs.get("z_gate", None)
        if z_gate is not None:
            if (
                batch_mask is not None
                and torch.is_tensor(z_gate)
                and z_gate.dim() > 1
                and z_gate.shape[0] == full_B
            ):
                z_gate = z_gate[batch_mask]
            part_kwargs["z_gate"] = z_gate

        for key in (
            "pos_abs",
            "part_padding_mask",
            "temporal_attn_mask",
            "spatial_attn_mask",
            "causal_temporal",
        ):
            if key not in model_kwargs:
                continue
            value = model_kwargs[key]
            if (
                batch_mask is not None
                and torch.is_tensor(value)
                and value.dim() > 0
                and value.shape[0] == full_B
            ):
                value = value[batch_mask]
            part_kwargs[key] = value

        if c_input is not None:
            if batch_mask is not None and c_input.shape[0] == full_B:
                c_input = c_input[batch_mask]
            part_kwargs["c_input"] = c_input
        if c_prob is not None:
            if batch_mask is not None and c_prob.shape[0] == full_B:
                c_prob = c_prob[batch_mask]
            part_kwargs["c_prob"] = c_prob
        for key in ("inpaint_known_mask", "inpaint_known_mask_tp", "inpaint_known_value", "contact_known_mask"):
            if key not in model_kwargs:
                continue
            value = model_kwargs[key]
            if (
                batch_mask is not None
                and torch.is_tensor(value)
                and value.dim() > 0
                and value.shape[0] == full_B
            ):
                value = value[batch_mask]
            part_kwargs[key] = value
        if "text_batch" in model_kwargs:
            part_kwargs["text_batch"] = self._slice_text_batch(
                model_kwargs["text_batch"],
                batch_mask,
                full_B,
            )
        if "boundary_windows" in model_kwargs:
            part_kwargs["boundary_windows"] = self._slice_boundary_windows(
                model_kwargs["boundary_windows"],
                batch_mask,
                full_B,
            )
        for key in ("cond_drop_enable", "boundary_force_null"):
            if key in model_kwargs:
                part_kwargs[key] = model_kwargs[key]
        return part_kwargs

    @staticmethod
    def _normalize_t_input(t: Optional[torch.Tensor], B: int, device: torch.device, tmax: int):
        if t is None:
            return None
        t_tensor = torch.as_tensor(t, device=device)
        if t_tensor.ndim == 0:
            t_tensor = t_tensor.repeat(B)
        if t_tensor.numel() != B:
            raise ValueError(f"Expected t with {B} elements, got shape {tuple(t_tensor.shape)}")
        return t_tensor.reshape(B).long().clamp(min=0, max=tmax - 1)

    def _to_diffusion_timestep(self, t: Optional[torch.Tensor], B: int, device: torch.device):
        if t is None:
            return None
        t_tensor = torch.as_tensor(t, device=device)
        if t_tensor.ndim == 0:
            t_tensor = t_tensor.repeat(B)
        if t_tensor.numel() != B:
            raise ValueError(f"Expected t with {B} elements, got shape {tuple(t_tensor.shape)}")
        t_tensor = t_tensor.reshape(B).float()

        if self.diffusion.num_timesteps != 1000:
            tmax = float(t_tensor.detach().max()) if t_tensor.numel() > 0 else 0.0
            if tmax <= 1000.0 + 1e-4:
                # loss_rollout forwards sample_steps in [0,1000] scale from forward_test.
                t_tensor = t_tensor * (float(self.diffusion.num_timesteps) / 1000.0)
        return t_tensor.round().long().clamp(min=0, max=self.diffusion.num_timesteps - 1)

    def _diff_t_to_rollout_scale(self, t_diff: torch.Tensor):
        return t_diff.float() * (1000.0 / float(self.diffusion.num_timesteps))

    def compute_logit(self, x_start: torch.Tensor, model_kwargs: dict, t=None):
        if x_start.dim() != 3:
            raise ValueError(f"Expected x_start [B,T,D], got {tuple(x_start.shape)}")
        if x_start.shape[-1] != self.D:
            raise ValueError(f"Expected x_start.shape[-1]={self.D}, got {x_start.shape[-1]}")
        B = x_start.shape[0]
        key_padding_mask = model_kwargs.get("key_padding_mask", None)
        if key_padding_mask is None:
            raise ValueError("model_kwargs must contain key_padding_mask")
        if key_padding_mask.shape != x_start.shape[:2]:
            raise ValueError(
                f"key_padding_mask shape {tuple(key_padding_mask.shape)} must match x_start[:2]={tuple(x_start.shape[:2])}"
            )
        timesteps = self._normalize_t_input(t, B, x_start.device, self.diffusion.num_timesteps)
        if timesteps is None:
            timesteps, _ = self.sampler.sample(B, x_start.device)
        terms = self.diffusion.denoise_forward(
            model=self.diffusion._wrap_model(self.net),
            x_start=x_start,
            t=timesteps,
            model_kwargs=model_kwargs,
        )
        return terms, timesteps

    def compute_logit_with_contact(self, x_start: torch.Tensor, model_kwargs: dict, t=None):
        terms, timesteps = self.compute_logit(x_start=x_start, model_kwargs=model_kwargs, t=t)
        contact_logits = self.net.last_contact_logits
        if contact_logits is None:
            raise RuntimeError("JointSTPartDenoiser did not produce contact logits.")
        return terms, timesteps, contact_logits

    def _schedule_p(self, t: torch.Tensor, num_steps: int) -> torch.Tensor:
        den = max(num_steps - 1, 1)
        u = (t.float() / float(den)).clamp(0.0, 1.0)
        return self.p_min + (self.p_max - self.p_min) * (u**self.p_gamma)

    def _build_contact_gt(self, motion_raw: torch.Tensor, timemask: torch.Tensor) -> torch.Tensor:
        pos = motion_raw[:, :, :22, 0:3]
        vel = motion_raw[:, :, :22, 3:6]
        y0 = pos[:, :, :, 1].min(dim=2).values

        foot_y = pos[:, :, CONTACT_JOINT_IDS, 1]
        foot_speed = torch.linalg.norm(vel[:, :, CONTACT_JOINT_IDS, :], dim=-1)

        contact = (foot_y - y0.unsqueeze(-1)) < self.contact_y_th
        support = contact & (foot_speed < self.contact_v_th)

        c_gt = torch.zeros_like(foot_speed, dtype=torch.long)
        c_gt[contact] = 1
        c_gt[support] = 2
        c_gt = c_gt.masked_fill(~timemask.unsqueeze(-1), 0)
        return c_gt

    def _build_contact_corruption(
        self, c_gt: torch.Tensor, timesteps: torch.Tensor, timemask: torch.Tensor
    ):
        B = c_gt.shape[0]
        p = self._schedule_p(timesteps, num_steps=self.diffusion.num_timesteps)
        valid = timemask.unsqueeze(-1).expand_as(c_gt)

        window = int(self.contact_corrupt_window)
        if window <= 1:
            smooth_scores = torch.rand_like(c_gt.float())
        else:
            if window % 2 == 0:
                window += 1
            pad = window // 2
            B_, T, P = c_gt.shape
            rand = torch.rand(B_, T, P, device=c_gt.device, dtype=torch.float32)
            r = rand.permute(0, 2, 1).reshape(B_ * P, 1, T)
            v = valid.float().permute(0, 2, 1).reshape(B_ * P, 1, T)
            k = torch.ones(1, 1, window, device=c_gt.device, dtype=torch.float32)
            num = F.conv1d(r * v, k, padding=pad)
            den = F.conv1d(v, k, padding=pad).clamp_min(1e-6)
            smooth_scores = (num / den).reshape(B_, P, T).permute(0, 2, 1).contiguous()

        c_mask = torch.zeros_like(c_gt, dtype=torch.bool)
        for b in range(B):
            valid_b = valid[b].reshape(-1)
            n_valid = int(valid_b.sum().item())
            if n_valid <= 0:
                continue
            m_target = int(math.floor(float(p[b].item()) * n_valid))
            m_target = max(0, min(m_target, n_valid))
            if m_target <= 0:
                continue

            flat = smooth_scores[b].reshape(-1)
            flat = flat.masked_fill(~valid_b, float("-inf"))
            top_idx = torch.topk(flat, k=m_target, dim=0).indices
            c_mask[b].view(-1)[top_idx] = True

        c_in = c_gt.clone()
        c_in[c_mask] = CONTACT_MASK_ID
        c_in[~valid] = CONTACT_MASK_ID
        return c_in, c_mask, p.view(B)

    def _contact_losses(
        self,
        c_logits: torch.Tensor,
        c_gt: torch.Tensor,
        c_mask: torch.Tensor,
        timemask: torch.Tensor,
        beta: float,
        w_t: torch.Tensor,
    ):
        B, T, P, C = c_logits.shape
        if C != CONTACT_CLASSES:
            raise ValueError(f"Expected contact classes={CONTACT_CLASSES}, got {C}")

        valid = timemask.unsqueeze(-1).expand(B, T, P)
        ce = F.cross_entropy(
            c_logits.reshape(B * T * P, C),
            c_gt.reshape(B * T * P),
            reduction="none",
        ).reshape(B, T, P)

        mask_pos = c_mask & valid
        unmask_pos = (~c_mask) & valid

        mask_den = mask_pos.sum(dim=(1, 2)).clamp_min(1)
        unmask_den = unmask_pos.sum(dim=(1, 2)).clamp_min(1)

        mask_ce_b = (ce * mask_pos.float()).sum(dim=(1, 2)) / mask_den
        unmask_ce_b = (ce * unmask_pos.float()).sum(dim=(1, 2)) / unmask_den

        total_b = w_t * (mask_ce_b + beta * unmask_ce_b)
        return total_b.mean(), mask_ce_b.mean(), unmask_ce_b.mean()

    def _smooth_entropy(self, entropy: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        window = int(self.uncertainty_window)
        if window <= 1:
            return entropy
        if window % 2 == 0:
            window += 1
        pad = window // 2
        B, T, P = entropy.shape
        ent = entropy.permute(0, 2, 1).reshape(B * P, 1, T)
        v = valid_mask.float().permute(0, 2, 1).reshape(B * P, 1, T)
        k = torch.ones(1, 1, window, device=entropy.device, dtype=entropy.dtype)
        num = F.conv1d(ent * v, k, padding=pad)
        den = F.conv1d(v, k, padding=pad).clamp_min(1e-6)
        smoothed = num / den
        return smoothed.reshape(B, P, T).permute(0, 2, 1).contiguous()

    def _build_next_contact_inputs(
        self,
        probs: torch.Tensor,
        cur_c_input: torch.Tensor,
        valid_mask: torch.Tensor,
        t: torch.Tensor,
        step_idx: int,
        total_steps: int,
    ):
        B, T, P, C = probs.shape
        entropy = -(probs.clamp_min(1e-8).log() * probs).sum(dim=-1)
        entropy = self._smooth_entropy(entropy, valid_mask)

        cur_mask = cur_c_input.eq(CONTACT_MASK_ID)
        u_eff = torch.where(cur_mask, entropy, entropy * self.lambda_u)
        u_eff = u_eff.masked_fill(~valid_mask, float("-inf"))

        p_mask = self._schedule_p(t=t, num_steps=self.diffusion_test.num_timesteps)
        next_mask = torch.zeros((B, T, P), device=probs.device, dtype=torch.bool)

        for b in range(B):
            valid_b = valid_mask[b].reshape(-1)
            n_valid = int(valid_b.sum().item())
            if n_valid == 0:
                continue
            m_target = int(math.floor(float(p_mask[b].item()) * n_valid))
            m_target = max(0, min(m_target, n_valid))
            if m_target == 0:
                continue

            flat = u_eff[b].reshape(-1)
            top_idx = torch.topk(flat, k=m_target, dim=0).indices
            mask_flat = torch.zeros_like(flat, dtype=torch.bool)
            mask_flat[top_idx] = True

            k_swap = int(round(self.regret_eta * m_target))
            if k_swap > 0:
                masked_idx = torch.where(mask_flat & valid_b)[0]
                unmasked_idx = torch.where((~mask_flat) & valid_b)[0]
                if masked_idx.numel() > 0 and unmasked_idx.numel() > 0:
                    k_swap = min(k_swap, masked_idx.numel(), unmasked_idx.numel())
                    drop = masked_idx[torch.randperm(masked_idx.numel(), device=flat.device)[:k_swap]]
                    add = unmasked_idx[torch.randperm(unmasked_idx.numel(), device=flat.device)[:k_swap]]
                    mask_flat[drop] = False
                    mask_flat[add] = True

            next_mask[b] = mask_flat.view(T, P)

        hard_ids = probs[..., :CONTACT_MASK_ID].argmax(dim=-1)
        half = total_steps // 2
        use_soft = step_idx < half

        c_input_next = hard_ids.clone()
        c_input_next[next_mask] = CONTACT_MASK_ID
        c_input_next[~valid_mask] = CONTACT_MASK_ID

        if not use_soft:
            return c_input_next, None, next_mask

        c_prob_next = probs.clone()
        mask_vec = torch.zeros(C, device=probs.device, dtype=probs.dtype)
        mask_vec[CONTACT_MASK_ID] = 1.0
        c_prob_next[next_mask] = mask_vec
        c_prob_next[~valid_mask] = mask_vec
        return c_input_next, c_prob_next, next_mask

    def _ddim_sample_loop_inpaint(
        self,
        model_kwargs: dict,
        known_mask: torch.Tensor,
        known_value: torch.Tensor,
        known_mask_tp: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, D = known_value.shape
        x = torch.randn(B, T, D, device=known_value.device, dtype=known_value.dtype)
        known_noise = torch.randn_like(known_value)
        final_pred = None
        for i in range(self.diffusion_test.num_timesteps - 1, -1, -1):
            t = torch.full((B,), i, device=known_value.device, dtype=torch.long)
            known_t = self.diffusion_test.q_sample(known_value, t, noise=known_noise)
            x = torch.where(known_mask, known_t, x)

            step_kwargs = dict(model_kwargs)
            step_kwargs["inpaint_known_mask"] = known_mask
            step_kwargs["inpaint_known_value"] = known_value
            if known_mask_tp is not None:
                step_kwargs["inpaint_known_mask_tp"] = known_mask_tp
            out = self.diffusion_test.ddim_sample(
                self.net,
                x,
                t,
                clip_denoised=False,
                model_kwargs=step_kwargs,
                eta=0.0,
            )
            t_next = (t - 1).clamp(min=0)
            known_next = self.diffusion_test.q_sample(known_value, t_next, noise=known_noise)
            x = torch.where(known_mask, known_next, out["sample"])
            final_pred = out["pred_xstart"]

        if final_pred is None:
            raise RuntimeError("Inpainting DDIM loop produced no final prediction.")
        return torch.where(known_mask, known_value, final_pred)

    def forward(self, model_kwargs_or_mask, model_kwargs_extra: Optional[dict] = None):
        """
        Compatible with STDiffusion-style call:
          - forward(model_kwargs: dict)
          - forward(key_padding_mask: Tensor, model_kwargs_extra: dict|None)
        """
        if isinstance(model_kwargs_or_mask, dict):
            model_kwargs = dict(model_kwargs_or_mask)
            if "key_padding_mask" not in model_kwargs:
                raise ValueError("model_kwargs must contain key_padding_mask")
            if model_kwargs_extra is not None:
                model_kwargs.update(model_kwargs_extra)
            key_padding_mask = model_kwargs["key_padding_mask"]
        else:
            key_padding_mask = model_kwargs_or_mask
            model_kwargs = self._build_kwargs(key_padding_mask, model_kwargs_extra)
        B, T = key_padding_mask.shape[:2]
        known_mask, known_value, known_mask_tp = self._extract_inpaint_inputs(model_kwargs)
        if known_mask is None:
            output = self.diffusion_test.ddim_sample_loop(
                self.net,
                (B, T, self.D),
                clip_denoised=False,
                progress=True,
                model_kwargs=model_kwargs,
                x_start=None,
            )
        else:
            model_dtype = next(self.net.parameters()).dtype
            model_device = key_padding_mask.device
            known_mask = known_mask.to(device=model_device, dtype=torch.bool)
            known_value = known_value.to(device=model_device, dtype=model_dtype)
            if known_mask.shape != (B, T, self.D):
                raise ValueError(
                    f"inpaint known shape {tuple(known_mask.shape)} must match sample shape {(B, T, self.D)}"
                )
            model_kwargs = dict(model_kwargs)
            model_kwargs["inpaint_known_mask"] = known_mask
            model_kwargs["inpaint_known_value"] = known_value
            if known_mask_tp is not None:
                model_kwargs["inpaint_known_mask_tp"] = known_mask_tp.to(
                    device=model_device,
                    dtype=torch.bool,
                )
                known_mask_tp = model_kwargs["inpaint_known_mask_tp"]
            output = self._ddim_sample_loop_inpaint(
                model_kwargs=model_kwargs,
                known_mask=known_mask,
                known_value=known_value,
                known_mask_tp=known_mask_tp,
            )
        return output

    def forward_test(self, x_start: torch.Tensor, K: int, model_kwargs: dict, t=None):
        if x_start.dim() != 3:
            raise ValueError(f"Expected x_start [B,T,D], got {tuple(x_start.shape)}")
        if x_start.shape[-1] != self.D:
            raise ValueError(f"Expected x_start.shape[-1]={self.D}, got {x_start.shape[-1]}")
        B = x_start.shape[0]
        tmax = self.diffusion_test.num_timesteps
        k_val = int(K)
        self._validate_roll_params(0.0, k_val, tmax)
        step = 1000.0 / tmax
        if t is not None:
            timesteps = (torch.as_tensor(t, device=x_start.device) / step) + k_val
            if timesteps.ndim == 0:
                timesteps = timesteps.repeat(B)
            timesteps = timesteps.round().reshape(B).long().clamp(min=k_val, max=tmax - 1)
        else:
            timesteps = torch.randint(k_val, tmax, (B,), device=x_start.device)
        x_t_k = self.diffusion_test.ddim_tsample(
            x_start, self.net, timesteps, K=k_val, model_kwargs=model_kwargs
        )
        timesteps -= k_val
        return x_t_k, timesteps * step

    def forward_test_with_contact(self, x_start: torch.Tensor, K: int, model_kwargs: dict, t=None):
        if x_start.dim() != 3:
            raise ValueError(f"Expected x_start [B,T,D], got {tuple(x_start.shape)}")
        if x_start.shape[-1] != self.D:
            raise ValueError(f"Expected x_start.shape[-1]={self.D}, got {x_start.shape[-1]}")
        key_padding_mask = model_kwargs.get("key_padding_mask", None)
        if key_padding_mask is None:
            raise ValueError("model_kwargs must contain key_padding_mask")
        if key_padding_mask.shape != x_start.shape[:2]:
            raise ValueError(
                f"key_padding_mask shape {tuple(key_padding_mask.shape)} must match x_start[:2]={tuple(x_start.shape[:2])}"
            )

        B, T = x_start.shape[0], x_start.shape[1]
        tmax = self.diffusion_test.num_timesteps
        k_val = int(K)
        self._validate_roll_params(0.0, k_val, tmax)
        step = 1000.0 / tmax
        if t is not None:
            timesteps = (torch.as_tensor(t, device=x_start.device) / step) + k_val
            if timesteps.ndim == 0:
                timesteps = timesteps.repeat(B)
            timesteps = timesteps.round().reshape(B).long().clamp(min=k_val, max=tmax - 1)
        else:
            timesteps = torch.randint(k_val, tmax, (B,), device=x_start.device)

        timemask = key_padding_mask.bool()
        valid_mask = timemask.unsqueeze(-1).expand(B, timemask.shape[1], CONTACT_POINTS)
        c_input = model_kwargs.get(
            "c_input",
            torch.full((B, T, CONTACT_POINTS), CONTACT_MASK_ID, device=x_start.device, dtype=torch.long),
        )
        c_prob = model_kwargs.get("c_prob", None)
        known_mask, known_value, known_mask_tp = self._extract_inpaint_inputs(model_kwargs, x_ref=x_start)
        if known_mask is not None:
            model_kwargs = dict(model_kwargs)
            model_kwargs["inpaint_known_mask"] = known_mask
            model_kwargs["inpaint_known_value"] = known_value
            if known_mask_tp is not None:
                model_kwargs["inpaint_known_mask_tp"] = known_mask_tp

        contact_known_mask = model_kwargs.get("contact_known_mask", None)
        if contact_known_mask is None:
            contact_known_mask = self._derive_contact_known_mask(
                known_mask,
                timemask,
                inpaint_known_mask_tp=known_mask_tp,
            )
        if contact_known_mask is not None:
            contact_known_mask = contact_known_mask.to(device=x_start.device, dtype=torch.bool)
            if contact_known_mask.shape != (B, T, CONTACT_POINTS):
                raise ValueError(
                    f"Expected contact_known_mask {(B, T, CONTACT_POINTS)}, got {tuple(contact_known_mask.shape)}"
                )
            model_kwargs["contact_known_mask"] = contact_known_mask
            c_input, c_prob = self._apply_contact_inpaint_mask(c_input, c_prob, contact_known_mask)

        x_t = self.diffusion_test.q_sample(x_start, timesteps, noise=torch.randn_like(x_start))
        known_noise = None
        if known_mask is not None:
            known_noise = torch.randn_like(known_value)
            known_t = self.diffusion_test.q_sample(known_value, timesteps, noise=known_noise)
            x_t = torch.where(known_mask, known_t, x_t)
        with torch.no_grad():
            for i in range(k_val):
                t_i = (timesteps - i).clamp(min=0)
                if known_mask is not None:
                    known_ti = self.diffusion_test.q_sample(known_value, t_i, noise=known_noise)
                    x_t = torch.where(known_mask, known_ti, x_t)
                step_kwargs = dict(model_kwargs)
                step_kwargs["key_padding_mask"] = timemask
                step_kwargs["c_input"] = c_input
                if c_prob is not None:
                    step_kwargs["c_prob"] = c_prob
                elif "c_prob" in step_kwargs:
                    step_kwargs.pop("c_prob", None)
                out = self.diffusion_test.ddim_sample(
                    self.net,
                    x_t,
                    t_i,
                    clip_denoised=False,
                    model_kwargs=step_kwargs,
                    eta=0.0,
                )
                x_t = out["sample"]
                if known_mask is not None:
                    t_next = (t_i - 1).clamp(min=0)
                    known_next = self.diffusion_test.q_sample(known_value, t_next, noise=known_noise)
                    x_t = torch.where(known_mask, known_next, x_t)
                logits_i = self.net.last_contact_logits
                if logits_i is None:
                    raise RuntimeError("Missing contact logits during rollout remask update.")
                probs_i = torch.softmax(logits_i, dim=-1)
                c_input, c_prob, _ = self._build_next_contact_inputs(
                    probs=probs_i,
                    cur_c_input=c_input,
                    valid_mask=valid_mask,
                    t=t_i,
                    step_idx=i,
                    total_steps=max(k_val, 1),
                )
                c_input, c_prob = self._apply_contact_inpaint_mask(c_input, c_prob, contact_known_mask)

        t_final = (timesteps - k_val).clamp(min=0)
        final_kwargs = dict(model_kwargs)
        final_kwargs["key_padding_mask"] = timemask
        final_kwargs["c_input"] = c_input
        if c_prob is not None:
            final_kwargs["c_prob"] = c_prob
        elif "c_prob" in final_kwargs:
            final_kwargs.pop("c_prob", None)
        pred = self.diffusion_test._wrap_model(self.net)(x_t, t_final, **final_kwargs)
        if known_mask is not None:
            pred = torch.where(known_mask, known_value, pred)
        contact_logits = self.net.last_contact_logits
        if contact_logits is None:
            raise RuntimeError("JointSTPartDenoiser did not produce contact logits in final rollout forward.")
        final_mask = c_input.eq(CONTACT_MASK_ID) & valid_mask
        return pred, t_final.float() * step, contact_logits, final_mask

    def _compute_part_diff_loss(
        self,
        pred_part: torch.Tensor,
        target_part: torch.Tensor,
        valid_tmask: torch.Tensor,
        known_part_mask: Optional[torch.Tensor] = None,
    ):
        if known_part_mask is None:
            base = compute_mse_loss(pred_part, target_part, ~valid_tmask)[0]
            return base, None, None

        if known_part_mask.shape != pred_part.shape:
            raise ValueError(
                f"known_part_mask shape {tuple(known_part_mask.shape)} must match part shape {tuple(pred_part.shape)}"
            )
        known_part_mask = known_part_mask.to(device=pred_part.device, dtype=torch.bool)
        valid_feat = valid_tmask.to(device=pred_part.device, dtype=torch.bool).unsqueeze(-1).expand_as(known_part_mask)
        known_feat = known_part_mask & valid_feat
        hole_feat = (~known_part_mask) & valid_feat
        err = (pred_part - target_part).pow(2)

        if hole_feat.any():
            hole_loss = (err * hole_feat.float()).sum() / hole_feat.float().sum().clamp_min(1.0)
        else:
            hole_loss = err.new_zeros(())
        if known_feat.any():
            known_loss = (err * known_feat.float()).sum() / known_feat.float().sum().clamp_min(1.0)
        else:
            known_loss = err.new_zeros(())
        total = hole_loss + float(self.inpaint_known_weight) * known_loss
        return total, hole_loss, known_loss

    def loss_rollout(
        self,
        x_start,
        key_padding_mask=None,
        P=None,
        K=None,
        t=None,
        model_kwargs_extra: Optional[dict] = None,
        spike_checker=None,
    ):
        """
        Stage-1 style rollout loss for joint denoiser.
        x_start: normalized joint feature [B,T,sum(part_dims)], key_padding_mask True means valid.
        """
        x_start, key_padding_mask, P, K, model_kwargs_extra, motion_raw = self._parse_rollout_inputs(
            x_start, key_padding_mask, P, K, model_kwargs_extra
        )
        if x_start.dim() != 3:
            raise ValueError(f"Expected x_start [B,T,D], got {tuple(x_start.shape)}")
        if x_start.shape[-1] != self.D:
            raise ValueError(f"Expected x_start.shape[-1]={self.D}, got {x_start.shape[-1]}")
        if key_padding_mask.shape != x_start.shape[:2]:
            raise ValueError(
                f"Expected key_padding_mask shape {tuple(x_start.shape[:2])}, got {tuple(key_padding_mask.shape)}"
            )
        B = x_start.shape[0]
        p_val = float(self._select_scalar(P))
        k_val = int(self._select_scalar(K))
        self._validate_roll_params(p_val, k_val, self.diffusion_test.num_timesteps)
        t_val = self._select_scalar(t) if isinstance(t, (list, tuple)) else t
        model_kwargs = self._build_kwargs(key_padding_mask, model_kwargs_extra)
        known_mask, known_value, known_mask_tp = self._extract_inpaint_inputs(model_kwargs, x_ref=x_start)
        if known_mask is not None:
            model_kwargs = dict(model_kwargs)
            model_kwargs["inpaint_known_mask"] = known_mask
            model_kwargs["inpaint_known_value"] = known_value
            if known_mask_tp is not None:
                model_kwargs["inpaint_known_mask_tp"] = known_mask_tp
        contact_known_mask = self._derive_contact_known_mask(
            known_mask,
            key_padding_mask.bool(),
            inpaint_known_mask_tp=known_mask_tp,
        )
        if contact_known_mask is not None:
            model_kwargs["contact_known_mask"] = contact_known_mask
        t_for_diff = self._to_diffusion_timestep(t_val, B, x_start.device)
        t_for_roll = None if t_for_diff is None else self._diff_t_to_rollout_scale(t_for_diff)

        roll_mask = torch.bernoulli(
            torch.full((B,), p_val, device=x_start.device, dtype=torch.float32)
        ).bool()
        pred = torch.zeros_like(x_start)
        sample_steps = [None]
        c_logits_pred = torch.zeros(
            B,
            x_start.shape[1],
            CONTACT_POINTS,
            CONTACT_CLASSES,
            device=x_start.device,
            dtype=x_start.dtype,
        )

        valid = key_padding_mask.bool()
        t_for_x = self._to_diffusion_timestep(t_val, B, x_start.device)
        if t_for_x is None:
            t_for_x = torch.randint(0, self.diffusion.num_timesteps, (B,), device=x_start.device)

        if motion_raw is not None:
            c_gt = self._build_contact_gt(motion_raw=motion_raw, timemask=valid)
            c_in_x, c_mask_x, _ = self._build_contact_corruption(
                c_gt=c_gt,
                timesteps=t_for_x,
                timemask=valid,
            )
            c_in_x, _ = self._apply_contact_inpaint_mask(c_in_x, None, contact_known_mask)
            if contact_known_mask is not None:
                forced_mask = (~contact_known_mask) & valid.unsqueeze(-1)
                c_mask_x = c_mask_x | forced_mask
        else:
            c_gt = None
            c_in_x = torch.full(
                (B, x_start.shape[1], CONTACT_POINTS),
                CONTACT_MASK_ID,
                device=x_start.device,
                dtype=torch.long,
            )
            c_mask_x = torch.zeros_like(c_in_x, dtype=torch.bool)

        c_mask_used = c_mask_x.clone()
        if roll_mask.any():
            kwargs_roll = self._build_part_kwargs(
                model_kwargs,
                c_input=c_in_x,
                batch_mask=roll_mask,
            )
            rollout, samplestep, c_roll, c_roll_mask = self.forward_test_with_contact(
                x_start[roll_mask],
                k_val,
                kwargs_roll,
                t=self._diff_t_to_rollout_scale(t_for_x[roll_mask]),
            )
            sample_steps[0] = samplestep
            pred[roll_mask] = rollout.to(dtype=pred.dtype)
            c_logits_pred[roll_mask] = c_roll.to(dtype=c_logits_pred.dtype)
            c_mask_used[roll_mask] = c_roll_mask
        if (~roll_mask).any():
            kwargs_noroll = self._build_part_kwargs(
                model_kwargs,
                c_input=c_in_x,
                batch_mask=~roll_mask,
            )
            terms, _, c_noroll = self.compute_logit_with_contact(
                x_start[~roll_mask],
                kwargs_noroll,
                t=t_for_x[~roll_mask],
            )
            pred[~roll_mask] = terms["pred"].to(dtype=pred.dtype)
            c_logits_pred[~roll_mask] = c_noroll.to(dtype=c_logits_pred.dtype)

        losses = {}
        total = pred.new_zeros(())

        for i in range(len(self.part_dims)):
            s, e = self.part_offsets[i], self.part_offsets[i + 1]
            known_part = None if known_mask is None else known_mask[:, :, s:e]
            part_loss, part_hole, part_known = self._compute_part_diff_loss(
                pred_part=pred[:, :, s:e],
                target_part=x_start[:, :, s:e],
                valid_tmask=valid,
                known_part_mask=known_part,
            )
            losses[f"{i}_diff"] = part_loss
            if part_hole is not None and part_known is not None:
                losses[f"{i}_diff_hole"] = part_hole
                losses[f"{i}_diff_known"] = part_known
            total = total + part_loss

        if known_mask is not None:
            known_ratio = (known_mask.float() * valid.unsqueeze(-1).float()).sum() / valid.float().sum().clamp_min(1.0) / float(self.D)
            losses["inpaint_known_ratio"] = known_ratio

        if motion_raw is not None:
            if c_logits_pred is None or c_gt is None:
                raise RuntimeError("Missing contact logits or contact targets in contact-aware rollout loss.")
            p_t = self._schedule_p(t_for_x, num_steps=self.diffusion.num_timesteps)
            w_t = 1.0 - p_t
            contact_total, contact_mask_ce, contact_unmask_ce = self._contact_losses(
                c_logits=c_logits_pred,
                c_gt=c_gt,
                c_mask=c_mask_used,
                timemask=valid,
                beta=self.contact_beta,
                w_t=w_t,
            )
            losses["contact_mask_ce"] = contact_mask_ce
            losses["contact_unmask_ce"] = contact_unmask_ce
            losses["contact_total"] = contact_total
            total = total + self.contact_lambda * contact_total

        if spike_checker is not None:
            if isinstance(spike_checker, (list, tuple)):
                for i, checker in enumerate(spike_checker):
                    if checker is None or i >= len(self.part_dims):
                        continue
                    s, e = self.part_offsets[i], self.part_offsets[i + 1]
                    noroll_loss = compute_mse_loss(
                        pred[~roll_mask, :, s:e], x_start[~roll_mask, :, s:e], ~(valid[~roll_mask])
                    )[0]
                    checker.update(noroll_loss.detach().cpu())
            else:
                noroll_loss = compute_mse_loss(pred[~roll_mask], x_start[~roll_mask], ~(valid[~roll_mask]))[0]
                spike_checker.update(noroll_loss.detach().cpu())
        return total, losses, sample_steps

    def loss_rollout_stage2(
        self,
        x_start,
        key_padding_mask=None,
        P=None,
        K=None,
        t=None,
        model_kwargs_extra: Optional[dict] = None,
        active_parts: Optional[Sequence[bool]] = None,
        part_valid_mask: Optional[torch.Tensor] = None,
    ):
        """
        Stage-2 style rollout loss with per-part diff on a joint denoiser.
        """
        x_start, key_padding_mask, P, K, model_kwargs_extra, _ = self._parse_rollout_inputs(
            x_start, key_padding_mask, P, K, model_kwargs_extra
        )
        if x_start.dim() != 3:
            raise ValueError(f"Expected x_start [B,T,D], got {tuple(x_start.shape)}")
        if x_start.shape[-1] != self.D:
            raise ValueError(f"Expected x_start.shape[-1]={self.D}, got {x_start.shape[-1]}")
        if key_padding_mask.shape != x_start.shape[:2]:
            raise ValueError(
                f"Expected key_padding_mask shape {tuple(x_start.shape[:2])}, got {tuple(key_padding_mask.shape)}"
            )
        B = x_start.shape[0]
        p_val = float(self._select_scalar(P))
        k_val = int(self._select_scalar(K))
        self._validate_roll_params(p_val, k_val, self.diffusion_test.num_timesteps)
        t_val = self._select_scalar(t) if isinstance(t, (list, tuple)) else t
        model_kwargs = self._build_kwargs(key_padding_mask, model_kwargs_extra)
        t_for_diff = self._to_diffusion_timestep(t_val, B, x_start.device)
        t_for_roll = None if t_for_diff is None else self._diff_t_to_rollout_scale(t_for_diff)

        if active_parts is None and model_kwargs_extra is not None and "active_parts" in model_kwargs_extra:
            active_parts = model_kwargs_extra["active_parts"]
        if part_valid_mask is None and model_kwargs_extra is not None and "part_valid_mask" in model_kwargs_extra:
            part_valid_mask = model_kwargs_extra["part_valid_mask"]

        if active_parts is None:
            active_parts = [True] * len(self.part_dims)
        active_parts = [bool(v) for v in active_parts]
        if len(active_parts) != len(self.part_dims):
            raise ValueError(
                f"Expected active_parts length {len(self.part_dims)}, got {len(active_parts)}"
            )

        valid = key_padding_mask.bool()
        if part_valid_mask is not None:
            if part_valid_mask.shape != (B, len(self.part_dims)):
                raise ValueError(
                    f"Expected part_valid_mask {(B, len(self.part_dims))}, got {tuple(part_valid_mask.shape)}"
                )
            part_valid_mask = part_valid_mask.to(device=x_start.device, dtype=torch.bool)

        roll_mask = torch.bernoulli(
            torch.full((B,), p_val, device=x_start.device, dtype=torch.float32)
        ).bool()
        pred = torch.zeros_like(x_start)
        sample_steps = [None]

        if roll_mask.any():
            rollout, samplestep = self.forward_test(x_start, k_val, model_kwargs, t=t_for_roll)
            sample_steps[0] = samplestep
            pred[roll_mask] = rollout[roll_mask].to(dtype=pred.dtype)
        if (~roll_mask).any():
            terms, _ = self.compute_logit(x_start, model_kwargs, t=t_for_diff)
            pred[~roll_mask] = terms["pred"][~roll_mask].to(dtype=pred.dtype)

        losses = {}
        total = pred.new_zeros(())
        for i in range(len(self.part_dims)):
            if not active_parts[i]:
                continue
            s, e = self.part_offsets[i], self.part_offsets[i + 1]
            part_mask = valid
            if part_valid_mask is not None:
                part_mask = part_mask & part_valid_mask[:, i : i + 1]
            part_pred = pred[:, :, s:e]
            part_target = x_start[:, :, s:e]
            losses[f"{i}_diff"] = compute_mse_loss(part_pred, part_target, ~part_mask)[0]
            total = total + losses[f"{i}_diff"]
        return total, losses, sample_steps


__all__ = [
    "SMPL22_PART_GROUPS_4",
    "get_smpl22_part_dims_4",
    "TimeEmbedding",
    "TemporalSpatialRoPEBlock",
    "TemporalSpatialRoPEStack",
    "JointSTPartDenoiser",
    "MotionDiffusion",
    "JointSTDiffusion",
]
