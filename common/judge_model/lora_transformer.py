"""Part-routed transformer denoisers with external per-verb LoRA factors.

The base transformer owns no LoRA factor parameters. ``ActKnowledge`` stores
per-verb factors and routes them as batched ``(A, B)`` tensors to four motion
branches: spine, left hand, right hand, and combined legs. Optional event
conditioning produces per-part latent tensors for the same routing contract.
"""

import math
from typing import Optional, Dict, Tuple, List, Any
from common.part_assign import verb2parts
from newproj.verb_parts import get_mask5_for_verb
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.utils import AdaNorm
from models.action_judge import PartWiseWTALSingleVerb as Judge
from models.motionAE import ROOTCAL
from newproj.event_condition import (
    EventConditionConfig,
    EventEncoder,
    apply_null_event_dropout,
    event_batch_to_device,
)
# ==============================================================
# Time embedding
# ==============================================================
class TimeEmbedding(nn.Module):
    """Sinusoidal timestep embedding + MLP."""

    def __init__(self, d_model: int, mlp_mult: int = 4):
        super().__init__()
        self.d_model = d_model
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * mlp_mult),
            nn.SiLU(),
            nn.Linear(d_model * mlp_mult, d_model),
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


# ==============================================================
# LoRA functional linear (no internal A/B parameters)
# ==============================================================
class LoRALinear(nn.Module):
    """Linear layer receiving optional external, per-sample LoRA factors.

    The module stores only the base ``Linear(W, b)``. With factors present it
    computes ``base(x) + (alpha / r) * (dropout(x) @ A.T) @ B.T``. Stage-one
    calls omit either factor and therefore use only the base projection.

    Args:
        d_in: Input feature dimension.
        d_out: Output feature dimension.
        r: LoRA rank. Rank zero disables the residual scale.
        alpha: LoRA scale numerator.
        lora_dropout: Dropout probability applied only to the LoRA input path.
        bias: Whether the base linear projection has a bias.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        r: int = 4,
        alpha: float = 4.0,
        lora_dropout: float = 0.0,
        bias: bool = True,
    ):
        super().__init__()
        self.base = nn.Linear(d_in, d_out, bias=bias)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = (self.alpha / self.r) if self.r > 0 else 0.0
        self.dropout = nn.Dropout(lora_dropout) if lora_dropout and lora_dropout > 0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        A: Optional[torch.Tensor] = None,
        B: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply the base projection and an optional LoRA residual.

        Args:
            x: Floating-point input tensor of shape ``[B, T, d_in]``. The
                implementation's batched einsum requires this three-axis form.
            A: Optional per-sample factor of shape ``[B, r, d_in]`` on a device
                compatible with ``x``.
            B: Optional per-sample factor of shape ``[B, d_out, r]``. If either
                factor is ``None``, both factors are ignored.

        Returns:
            Tensor of shape ``[B, T, d_out]`` with ``x``'s floating dtype/device.
        """
        y = self.base(x)
        if A is None or B is None:
            return y

        x_ = self.dropout(x)  # [B,T,d_in]
        tmp = torch.einsum("btd,brd->btr", x_, A)       # [B,T,r]
        delta = torch.einsum("btr,bor->bto", tmp, B)    # [B,T,d_out]
        return y + self.scaling * delta


# ==============================================================
# Multi-Head Self-Attention (B,T,D)
# LoRA placement (quality-first default): Q + V
# K and O are plain Linear.
# ==============================================================
class MHSA(nn.Module):
    """Multi-head self-attention with LoRA on query and value projections.

    Key and output projections remain ordinary linear layers. The padding mask
    uses ``True`` for valid tokens and ``False`` for padding, matching the
    denoiser's public mask contract.
    """
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        r: int = 4,
        alpha: float = 4.0,
        lora_dropout: float = 0.0,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.0,
        use_bias: bool = True,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # LoRA on Q and V
        self.to_q = LoRALinear(d_model, d_model, r=r, alpha=alpha, lora_dropout=lora_dropout, bias=use_bias)
        self.to_v = LoRALinear(d_model, d_model, r=r, alpha=alpha, lora_dropout=lora_dropout, bias=use_bias)

        # Plain linears
        self.to_k = nn.Linear(d_model, d_model, bias=use_bias)
        self.to_out = nn.Linear(d_model, d_model, bias=use_bias)

        self.attn_dropout = nn.Dropout(attn_dropout) if attn_dropout > 0 else nn.Identity()
        self.proj_dropout = nn.Dropout(proj_dropout) if proj_dropout > 0 else nn.Identity()

    def _shape(self, x: torch.Tensor) -> torch.Tensor:
        # [B,T,D] -> [B,H,T,hd]
        B, T, _ = x.shape
        return x.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        lora: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> torch.Tensor:
        """Apply masked self-attention with optional Q/V LoRA factors.

        Args:
            x: Floating-point tensor of shape ``[B, T, D]``.
            key_padding_mask: Optional boolean tensor ``[B, T]``; ``True`` is a
                valid key and ``False`` is padding.
            lora: Optional mapping whose ``q`` and ``v`` values are ``(A, B)``
                factors with shapes ``[B, r, D]`` and ``[B, D, r]``.

        Returns:
            Attention output of shape ``[B, T, D]``.
        """
        lq = lora.get("q") if lora is not None else None
        lv = lora.get("v") if lora is not None else None

        q = self._shape(self.to_q(x, *(lq or (None, None))))
        k = self._shape(self.to_k(x))
        v = self._shape(self.to_v(x, *(lv or (None, None))))

        scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))  # [B,H,T,T]

        if key_padding_mask is not None:
            if key_padding_mask.dtype != torch.bool:
                key_padding_mask = key_padding_mask.bool()
            pad = ~key_padding_mask
            scores = scores.masked_fill(pad[:, None, None, :], torch.finfo(scores.dtype).min)

        attn = F.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)

        y = attn @ v  # [B,H,T,hd]
        y = y.transpose(1, 2).contiguous().view(x.shape[0], x.shape[1], self.d_model)
        y = self.to_out(y)
        y = self.proj_dropout(y)
        return y


# ==============================================================
# Feed-Forward Network
# LoRA placement (quality-first default): FFN1 only
# ==============================================================
class FFN(nn.Module):
    """Transformer feed-forward block with LoRA only on its first projection."""
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        r: int = 4,
        alpha: float = 4.0,
        lora_dropout: float = 0.0,
        dropout: float = 0.0,
        act: str = "gelu",
        use_bias: bool = True,
    ):
        super().__init__()
        self.fc1 = LoRALinear(d_model, d_ff, r=r, alpha=alpha, lora_dropout=lora_dropout, bias=use_bias)
        self.fc2 = nn.Linear(d_ff, d_model, bias=use_bias)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        if act == "gelu":
            self.act = nn.GELU()
        elif act == "silu":
            self.act = nn.SiLU()
        else:
            raise ValueError("act must be gelu or silu")

    def forward(
        self,
        x: torch.Tensor,
        lora: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> torch.Tensor:
        """Apply FFN1 LoRA, activation, dropout, and the base FFN2 projection.

        Args:
            x: Tensor of shape ``[B, T, d_model]``.
            lora: Optional mapping with ``ff1: (A, B)`` factors shaped
                ``[B, r, d_model]`` and ``[B, d_ff, r]``.

        Returns:
            Tensor of shape ``[B, T, d_model]``.
        """
        l1 = lora.get("ff1") if lora is not None else None
        x = self.fc1(x, *(l1 or (None, None)))
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


# ==============================================================
# Encoder Layer (PreNorm)
# ==============================================================
class EncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 512,
        r: int = 4,
        alpha: float = 4.0,
        lora_dropout: float = 0.0,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        act: str = "gelu",
        use_bias: bool = True,
    ):
        super().__init__()
        self.self_attn = MHSA(
            d_model=d_model,
            n_heads=n_heads,
            r=r,
            alpha=alpha,
            lora_dropout=lora_dropout,
            attn_dropout=attn_dropout,
            proj_dropout=dropout,
            use_bias=use_bias,
        )
        self.ffn = FFN(
            d_model=d_model,
            d_ff=d_ff,
            r=r,
            alpha=alpha,
            lora_dropout=lora_dropout,
            dropout=dropout,
            act=act,
            use_bias=use_bias,
        )
        self.adannorm = AdaNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
    def forward(
        self,
        x: torch.Tensor,
        cond = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        lora: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> torch.Tensor:

        h = self.adannorm(x, cond)
        x = x + self.dropout(self.self_attn(h, key_padding_mask=key_padding_mask, lora=lora))
        h = self.norm2(x)
        x = x + self.dropout(self.ffn(h, lora=lora))
        return x


# ==============================================================
# Encoder Stack
# lora_per_layer[i] keys: "q", "v", "ff1"
# ==============================================================
class TransformerEncoder(nn.Module):
    """Pre-normalized transformer stack with layer-aligned external LoRA."""
    def __init__(
        self,
        n_layers: int,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 512,
        r: int = 4,
        alpha: float = 4.0,
        lora_dropout: float = 0.0,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        act: str = "gelu",
        use_bias: bool = True,
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            EncoderLayer(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                r=r,
                alpha=alpha,
                lora_dropout=lora_dropout,
                dropout=dropout,
                attn_dropout=attn_dropout,
                act=act,
                use_bias=use_bias,
            )
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        cond = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        lora_per_layer: Optional[List[Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]]]] = None,
    ) -> torch.Tensor:
        """Route one LoRA dictionary to each encoder layer.

        Args:
            x: Tensor of shape ``[B, T, d_model]``.
            cond: Optional AdaNorm conditioning tensor, either ``[B, d_model]``
                or time-aligned according to ``AdaNorm``'s contract.
            key_padding_mask: Optional ``[B, T]`` mask with ``True`` for valid
                tokens.
            lora_per_layer: Optional list of length ``n_layers``. Each entry is
                ``None`` or a ``q``/``v``/``ff1`` factor mapping.

        Returns:
            Final-normalized tensor of shape ``[B, T, d_model]``.

        Raises:
            ValueError: If the LoRA list length differs from the layer count.
        """
        if lora_per_layer is not None and len(lora_per_layer) != len(self.layers):
            raise ValueError("lora_per_layer length must equal number of layers")

        for i, layer in enumerate(self.layers):
            lora_i = None if lora_per_layer is None else lora_per_layer[i]
            x = layer(x,cond=cond, key_padding_mask=key_padding_mask, lora=lora_i)
        return self.final_norm(x)


# ==============================================================
# Minimal per-verb LoRA containers (external parameters)
# ==============================================================
class AB(nn.Module):
    """Holds one pair (A,B) as parameters.

    A: [r, d_in]
    B: [d_out, r]
    """

    def __init__(self, r: int, d_in: int, d_out: int, init_scale: float = 0.0):
        super().__init__()
        self.A = nn.Parameter(torch.zeros(r, d_in))
        self.B = nn.Parameter(torch.zeros(d_out, r))
        if init_scale > 0:
            nn.init.normal_(self.A, std=init_scale)
            nn.init.zeros_(self.B)


class VerbLoRAModule(nn.Module):
    """Per-verb LoRA parameters for all layers.

    Stores factors only for keys ``q``, ``v``, and ``ff1``.

    Branch availability comes from the five-part verb mask but is routed as
    four denoiser branches ``[spine, lhand, rhand, legs]``. Hands share one
    activation flag while legs combine all leg/root-related mask entries. Each
    active branch owns ``n_layers`` dictionaries with Q, V, and FFN1 factors.
    """

    def __init__(
        self,
        act,
        n_layers: int,
        d_model: int,
        d_ff: int,
        r: int,
        init_scale: float = 0.02,
        event_cfg: Optional[EventConditionConfig] = None,
    ):
        super().__init__()
        
        self.act = act
        if act not in verb2parts:
            raise KeyError(f"Unknown verb '{act}' in verb2parts")
        mask5 = get_mask5_for_verb(act)
        if len(mask5) < 5:
            raise ValueError(f"verb2parts['{act}'] must have at least 5 entries, got {len(mask5)}")
        self.use_spin = bool(mask5[0])
        self.use_hands = bool(mask5[1])
        self.use_legs_branch = bool(mask5[2] or mask5[3] or mask5[4])
        self.d = d_model
        self.r = r
        self.d_ff = d_ff
        self.n_layers = n_layers
        self.init_scale = init_scale
        self.g_dim = 128
        self.event_cfg = EventConditionConfig.from_obj(event_cfg)
        self.mu = nn.Parameter(torch.zeros(self.g_dim))
        self.sigma = nn.Parameter(torch.zeros(self.g_dim))
        # Per-verb gate: avoid cross-verb shared conditioning strength.
        self.z_gate = nn.Parameter(torch.ones(self.g_dim))
        # Learnable per-part fallback conditioning used when boundary-aware
        # generation has no usable boundary prefix for this verb.
        self.null_boundary_gcond = nn.Parameter(torch.zeros(4, self.g_dim))
        # Per-part gcond adapters (0:spine, 1:lhand, 2:rhand, 3:legs).
        # Use residual form g_part = g_base + head(g_base) to preserve old behavior at init.
        self.part_gcond_heads = nn.ModuleList()
        for _ in range(4):
            head = nn.Sequential(
                nn.Linear(self.g_dim, self.g_dim),
                nn.SiLU(),
                nn.Linear(self.g_dim, self.g_dim),
            )
            # Start near identity mapping (head output ~ 0).
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
            self.part_gcond_heads.append(head)
        if self.event_cfg.enabled:
            self.event_mu_head = nn.Sequential(
                nn.Linear(self.event_cfg.event_dim, self.g_dim),
                nn.SiLU(),
                nn.Linear(self.g_dim, self.g_dim),
            )
            self.event_logsigma_head = nn.Sequential(
                nn.Linear(self.event_cfg.event_dim, self.g_dim),
                nn.SiLU(),
                nn.Linear(self.g_dim, self.g_dim),
            )
        else:
            self.event_mu_head = None
            self.event_logsigma_head = None
        if self.use_spin:
            self.spin_params = nn.ModuleList()
            for _ in range(n_layers):
                self.spin_params.append(nn.ModuleDict({
                    "q": AB(r=r, d_in=d_model, d_out=d_model, init_scale=init_scale),
                    "v": AB(r=r, d_in=d_model, d_out=d_model, init_scale=init_scale),
                    "ff1": AB(r=r, d_in=d_model, d_out=d_ff, init_scale=init_scale),
                }))
        if self.use_hands:
            self.lhand_params = nn.ModuleList()
            for _ in range(n_layers):
                self.lhand_params.append(nn.ModuleDict({
                    "q": AB(r=r, d_in=d_model, d_out=d_model, init_scale=init_scale),
                    "v": AB(r=r, d_in=d_model, d_out=d_model, init_scale=init_scale),
                    "ff1": AB(r=r, d_in=d_model, d_out=d_ff, init_scale=init_scale),
                }))
            self.rhand_params = nn.ModuleList()
            for _ in range(n_layers):
                self.rhand_params.append(nn.ModuleDict({
                    "q": AB(r=r, d_in=d_model, d_out=d_model, init_scale=init_scale),
                    "v": AB(r=r, d_in=d_model, d_out=d_model, init_scale=init_scale),
                    "ff1": AB(r=r, d_in=d_model, d_out=d_ff, init_scale=init_scale),
                }))
        if self.use_legs_branch:
            self.legs_params = nn.ModuleList()
            for _ in range(n_layers):
                self.legs_params.append(nn.ModuleDict({
                    "q": AB(r=r, d_in=d_model, d_out=d_model, init_scale=init_scale),
                    "v": AB(r=r, d_in=d_model, d_out=d_model, init_scale=init_scale),
                    "ff1": AB(r=r, d_in=d_model, d_out=d_ff, init_scale=init_scale),
                }))
    def get_lora_per_layer(self,i) :
        """Return one branch's layer factors or ``None`` when inactive.

        Args:
            i: Branch index: 0 spine, 1 left hand, 2 right hand, and any other
                value combined legs.

        Returns:
            ``ModuleList`` of per-layer Q/V/FFN1 factors, or ``None``.
        """
        if i ==0:
            lst = self.spin_params if self.use_spin else None
        elif i==1:
            lst = self.lhand_params if self.use_hands else None
        elif i==2:
            lst = self.rhand_params if self.use_hands else None
        else:
            lst = self.legs_params if self.use_legs_branch else None
        return lst

        
    def sample_gcond(self, B, mode: str = "stochastic") :
        """Sample the verb-level Gaussian condition.

        Args:
            B: Batch size.
            mode: ``"mean"`` returns repeated ``mu``; ``"stochastic"`` samples
                with log standard deviation clamped to ``[-6, 2]``.

        Returns:
            Float tensor of shape ``[B, 128]`` on the parameter device.
        """
        mu = self.mu.unsqueeze(0).expand(B, -1)
        if mode == "mean":
            return mu
        if mode != "stochastic":
            raise ValueError(f"Unsupported gcond mode: {mode}")
        eps = torch.randn(B, self.g_dim, device=self.mu.device, dtype=torch.float32)
        std = torch.exp(self.sigma.clamp(min=-6.0, max=2.0)).unsqueeze(0)
        return mu + std * eps

    def has_event_conditioning(self) -> bool:
        return bool(self.event_cfg.enabled and self.event_mu_head is not None and self.event_logsigma_head is not None)

    def _build_logsigma_from_raw(self, raw: torch.Tensor) -> torch.Tensor:
        lo, hi = -6.0, 2.0
        return lo + (hi - lo) * torch.sigmoid(raw)

    def sample_gcond_from_event(
        self,
        h_event: torch.Tensor,
        mode: str = "stochastic",
        eps: Optional[torch.Tensor] = None,
    ):
        """Sample the event-conditioned posterior for this verb.

        Args:
            h_event: Event latent tensor of shape ``[B, event_dim]``.
            mode: ``"mean"`` or ``"stochastic"``.
            eps: Optional standard-normal tensor matching the returned mean.

        Returns:
            Tuple ``(g, mu, log_sigma)`` of shape ``[B, 128]``. ``log_sigma``
            is bounded to ``[-6, 2]`` by a sigmoid transform.

        Raises:
            RuntimeError: If event-conditioned heads are disabled.
            ValueError: If ``mode`` is unsupported.
        """
        if not self.has_event_conditioning():
            raise RuntimeError(f"Verb '{self.act}' has no event-conditioned posterior heads.")
        mu = self.event_mu_head(h_event)
        log_sigma = self._build_logsigma_from_raw(self.event_logsigma_head(h_event))
        if mode == "mean":
            g = mu
        elif mode == "stochastic":
            if eps is None:
                eps = torch.randn_like(mu)
            g = mu + torch.exp(log_sigma) * eps
        else:
            raise ValueError(f"Unsupported event gcond mode: {mode}")
        return g, mu, log_sigma

    def build_gcond_per_part_from_base(self, base: torch.Tensor, active_parts=None):
        """Route a base condition to the four denoiser branches.

        Args:
            base: Condition tensor of shape ``[B, 128]``.
            active_parts: Optional four-entry mask ordered as spine, left hand,
                right hand, and legs. Truthy entries are active; omitted entries
                use the verb's learned branch availability.

        Returns:
            Four-entry list of ``[B, 128]`` tensors or ``None``. Pure spine-only
            and legs-only verbs reuse ``base`` directly; other active branches
            add their residual adapter.
        """
        if active_parts is None:
            active = [self.use_spin, self.use_hands, self.use_hands, self.use_legs_branch]
        elif torch.is_tensor(active_parts):
            active = active_parts.detach().cpu().view(-1).tolist()
        else:
            active = list(active_parts)
        if len(active) != 4:
            raise ValueError(f"active_parts must have length 4, got {len(active)}")
        active_count = sum(1 for a in active if bool(a))
        spine_only = active_count == 1 and bool(active[0])
        legs_only = active_count == 1 and bool(active[3])

        out = []
        for i in range(4):
            if not bool(active[i]):
                out.append(None)
                continue
            if (i == 0 and spine_only) or (i == 3 and legs_only):
                out.append(base)
                continue
            out.append(base + self.part_gcond_heads[i](base))
        return out

    def sample_gcond_per_part(self, B, mode: str = "stochastic", active_parts=None):
        """Sample and route per-part conditioning.

        Returns:
            Four entries ``[g_spine, g_lhand, g_rhand, g_legs]``, each a tensor
            of shape ``[B, 128]`` or ``None``. Per-hand residual adapters break
            left/right symmetry; pure spine/legs verbs reuse the base sample.
        """
        base = self.sample_gcond(B, mode=mode)
        return self.build_gcond_per_part_from_base(base, active_parts=active_parts)

    def build_null_boundary_gcond_per_part(self, B, active_parts=None):
        """Expand learned fallback conditions for active motion branches.

        Returns:
            Four-entry branch list containing expanded ``[B, 128]`` parameter
            views for active parts and ``None`` for inactive parts. These learned
            fallbacks are used when boundary-aware generation has no usable
            prefix condition.
        """
        if active_parts is None:
            active = [self.use_spin, self.use_hands, self.use_hands, self.use_legs_branch]
        elif torch.is_tensor(active_parts):
            active = active_parts.detach().cpu().view(-1).tolist()
        else:
            active = list(active_parts)
        if len(active) != 4:
            raise ValueError(f"active_parts must have length 4, got {len(active)}")

        out = []
        for i in range(4):
            if not bool(active[i]):
                out.append(None)
                continue
            part = self.null_boundary_gcond[i].unsqueeze(0).expand(int(B), -1)
            out.append(part)
        return out

# ==============================================================
# Two-stage denoiser (loss lives inside; act is string; Judge has no timestep)
# ==============================================================
class MotionDenoiser(nn.Module):
    """Sequence denoiser with integrated stage-1 and stage-2 losses.

    Stage-1: unconditional
      pred_x0 = forward(..., lora_per_layer=None)
      loss_stage1 = masked_mse(pred_x0, x0)

    Stage-2: conditional via per-verb LoRA + Judge
      - populate moduleDic[verb] = VerbLoRAModule(...)
      - register judge via register_judge(judge)
      - loss_stage2 computes diffusion loss + Judge distillation losses

    Efficiency trick: Judge is called once on concat([pred_x0, x0]) (2B batch).
    """

    def __init__(
        self,opt,
        d_in: int,
        d_model: int = 128,
        mean = None,
        std = None,
        d6pro = False,
    ):
        super().__init__()
        self.d_in = d_in
        self.d_model = d_model
        self.d_ff = opt.d_ff*d_model
        self.n_layers = opt.n_layers
        self.r = opt.r
   
        self.d6pro = d6pro
        self.mean = mean
        self.std = std
        self.verbdic = verb2parts  # act is string; this is kept for your bookkeeping
          # verb_name -> VerbLoRAModule

        self.in_proj = nn.Linear(d_in, d_model)
        self.time_emb = TimeEmbedding(d_model)
        self.encoder = TransformerEncoder(
            n_layers=opt.n_layers,
            d_model=d_model,
            n_heads=opt.n_heads,
            d_ff=opt.d_ff*d_model,
            r=opt.r,
            alpha=opt.alpha,
            lora_dropout=opt.lora_dropout,
            dropout=opt.dropout,
            attn_dropout=opt.attn_dropout,
        )
        self.out_proj = nn.Linear(d_model, d_in)

    # ------------------
    # Core forward
    # ------------------
    def forward(
        self,
        xt: torch.Tensor,
        t: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        lora_per_layer: Optional[List[Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]]]] = None,
        gcond = None,
        z_gate = None,
    ) -> torch.Tensor:
        """Denoise a sequence with timestep, LoRA, and optional event condition.

        Args:
            xt: Noisy floating-point sequence of shape ``[B, T, d_in]``.
            t: Diffusion timesteps with one value per batch item.
            key_padding_mask: Optional boolean tensor ``[B, T]`` with ``True``
                for valid frames and ``False`` for padding.
            lora_per_layer: Optional length-``n_layers`` list of Q/V/FFN1 factor
                dictionaries. Factors are batched on axis 0 and routed to the
                corresponding encoder layer.
            gcond: Optional global condition ``[B, G]`` or time-aligned condition
                ``[B, T, G]``. ``G`` must equal ``d_model`` or half of it; a
                half-width condition is duplicated along the feature axis.
            z_gate: Optional scalar, feature vector, or batched gate. It is cast
                to the condition dtype/device, expanded across the batch and
                time axes as needed, and multiplied into ``gcond``.

        Returns:
            Denoised tensor of shape ``[B, T, d_in]`` on ``xt``'s device. When
            ``d6pro`` is enabled, rotation blocks are projected back to valid
            normalized 6D representations before return.

        Raises:
            ValueError: If condition rank, time shape, or gate batch size is
                incompatible with the input.
        """
        # print('time step in denoiser',t)
        h = self.in_proj(xt)
        # h: [B, T, d_model]
        B, T, d_model = h.shape
        device = h.device
        # Standard sinusoidal positional encoding
        position = torch.arange(T, device=device).unsqueeze(0)  # [1, T]
        div_term = torch.exp(torch.arange(0, d_model, 2, device=device, dtype=h.dtype) * -(math.log(10000.0) / d_model))
        pe = torch.zeros(1, T, d_model, device=device, dtype=h.dtype)
        pe[0, :, 0::2] = torch.sin(position.unsqueeze(-1) * div_term)
        pe[0, :, 1::2] = torch.cos(position.unsqueeze(-1) * div_term)
        h = h + pe  # broadcast to [B, T, d_model]
        cond = self.time_emb(t)
        if gcond is not None:
            if gcond.dim() == 2:
                if gcond.shape[1] < self.d_model:
                    assert gcond.shape[1] * 2 == self.d_model, f"gcond dim {gcond.shape[1]} incompatible with d_model {self.d_model}"
                    gcond = torch.cat([gcond, gcond], dim=-1)
                else:
                    assert gcond.shape[1] == self.d_model, f"gcond dim {gcond.shape[1]} incompatible with d_model {self.d_model}"
                g_emb = gcond  # [B,d_model]
            elif gcond.dim() == 3:
                if gcond.shape[0] != B or gcond.shape[1] != T:
                    raise ValueError(f"gcond shape {tuple(gcond.shape)} incompatible with (B,T)=({B},{T})")
                if gcond.shape[2] < self.d_model:
                    assert gcond.shape[2] * 2 == self.d_model, f"gcond dim {gcond.shape[2]} incompatible with d_model {self.d_model}"
                    gcond = torch.cat([gcond, gcond], dim=-1)
                else:
                    assert gcond.shape[2] == self.d_model, f"gcond dim {gcond.shape[2]} incompatible with d_model {self.d_model}"
                g_emb = gcond  # [B,T,d_model]
            else:
                raise ValueError(f"Unsupported gcond dim={gcond.dim()}, expected 2 or 3.")
            if z_gate is not None:
                gate = z_gate.to(device=g_emb.device, dtype=g_emb.dtype)
                if gate.dim() == 0:
                    gate = gate.view(1, 1)
                if gate.dim() == 1:
                    gate = gate.unsqueeze(0)
                if gate.shape[-1] < self.d_model:
                    assert gate.shape[-1] * 2 == self.d_model, f"z_gate dim {gate.shape[-1]} incompatible with d_model {self.d_model}"
                    gate = torch.cat([gate, gate], dim=-1)
                else:
                    assert gate.shape[-1] == self.d_model, f"z_gate dim {gate.shape[-1]} incompatible with d_model {self.d_model}"
                if gate.shape[0] == 1 and g_emb.shape[0] > 1:
                    gate = gate.expand(g_emb.shape[0], -1)
                elif gate.shape[0] != g_emb.shape[0]:
                    raise ValueError(f"z_gate batch mismatch: gate={tuple(gate.shape)}, gcond={tuple(g_emb.shape)}")
                if g_emb.dim() == 3:
                    gate = gate.unsqueeze(1)
                g_emb = g_emb * gate
            if g_emb.dim() == 3:
                cond = cond.unsqueeze(1).expand(B, T, -1) + g_emb
            else:
                cond = cond + g_emb
        h = self.encoder(h, key_padding_mask=key_padding_mask, lora_per_layer=lora_per_layer, cond=cond)
        out =  self.out_proj(h)
        if self.d6pro:
            out = nachpro(out,self.mean,self.std)
        return out

def nachpro(x,mean,std):
    """Project normalized 6D rotation blocks back onto orthonormal axes.

    Args:
        x: Normalized tensor of shape ``[B, T, J*6]`` or ``[B, T, J, 6]``.
        mean: Broadcastable normalization mean on the same device.
        std: Broadcastable normalization standard deviation.

    Returns:
        Tensor with the original shape. Values are denormalized, Gram--Schmidt
        projected using epsilon ``1e-8``, and normalized again.

    Raises:
        ValueError: If ``x`` is neither rank 3 nor rank 4.
    """
    x = x * std + mean
    orig_shape = x.shape
    if x.dim() == 3:
        B, T, D = x.shape
        assert D % 6 == 0
        J = D // 6
        x = x.view(B, T, J, 6)
    elif x.dim() == 4:
        B, T, J, _ = x.shape
    else:
        raise ValueError("x must be (B,T,J*6) or (B,T,J,6)")

    a1 = x[..., 0:3]
    a2 = x[..., 3:6]
    b1 = F.normalize(a1, dim=-1, eps=1e-8)
    a2_ortho = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(a2_ortho, dim=-1, eps=1e-8)
    # (optional) b3 = torch.cross(b1, b2, dim=-1)
    x_proj = torch.cat([b1, b2], dim=-1).reshape(orig_shape)  # (...,6)
    x_proj =( x_proj -mean)/std
    return x_proj
class Full(nn.Module):
    """Route seven motion slots through four part-specific denoisers.

    Slots 0, 1, and 2 are spine, left hand, and right hand. Slots 3:5 are the
    two leg outputs, while slots 5 and 6 receive root rotation and trajectory
    reconstructed from the combined legs branch. ``gpmask`` is a four-branch
    activity mask, not the six-part judge mask.
    """
    def __init__(self,opt):
        super().__init__()
        d_in = opt.motion_dim
        d_model = opt.d_model
        self.spin = MotionDenoiser(opt,d_in,d_model)
        self.lhand = MotionDenoiser(opt,d_in,d_model)
        self.rhand = MotionDenoiser(opt,d_in,d_model)
        self.legs = MotionDenoiser(opt,d_in*2,d_model*2)
        self.legs_inproj = nn.Sequential(nn.Linear(d_in*4,d_in*2),nn.ReLU(),nn.Linear(d_in*2,d_in*2))
        self.root_outproj = ROOTCAL(d_in,numj=2)
    def forward(self,x, timestep,time_pad_mask,lora_per_layer = None,gcond=None,gpmask=None):
        """Denoise active body branches and assemble the seven-slot output.

        Args:
            x: Tensor of shape ``[B, T, 7, d_in]``.
            timestep: Diffusion timestep tensor with batch axis ``B``.
            time_pad_mask: Boolean tensor ``[B, T]`` with ``True`` for valid
                frames, passed to each active branch.
            lora_per_layer: Optional four-entry list ordered as spine, left hand,
                right hand, and legs; each entry follows ``MotionDenoiser``'s
                layer-factor contract.
            gcond: Optional global condition forwarded to all active branches.
            gpmask: Optional branch activity tensor ``[B, 4]``. A branch is
                skipped only when its column sums to zero across the batch.

        Returns:
            Tensor shaped like ``x``. Skipped branches remain zero; the legs
            branch jointly reconstructs leg, root, and trajectory slots.
        """
        spin_x = x[:,:,0]
        lhand_x = x[:,:,1]
        rhand_x = x[:,:,2]
        legs_x = torch.cat([x[:,:,3],x[:,:,4],x[:,:,5],x[:,:,6]],dim=-1)
        output = torch.zeros_like(x).to(x.device)
        if gpmask is not None and gpmask[:,0].sum()==0:
            pass
        else:
            output[:,:,0] = self.spin(spin_x,timestep,time_pad_mask,lora_per_layer=lora_per_layer[0] if lora_per_layer is not None else None,gcond=gcond)
        if gpmask is not None and gpmask[:,1].sum()==0:
            pass
        else:
            output[:,:,1] = self.lhand(lhand_x, timestep,time_pad_mask,lora_per_layer=lora_per_layer[1] if lora_per_layer is not None else None,gcond=gcond)
        if gpmask is not None and gpmask[:,2].sum()==0:
            pass
        else:
            output[:,:,2] = self.rhand(rhand_x, timestep,time_pad_mask,lora_per_layer=lora_per_layer[2] if lora_per_layer is not None else None,gcond=gcond)
        if gpmask is not None and gpmask[:,3].sum()==0:
            pass
        else:
            legs_in = self.legs_inproj(legs_x)
            legs_out = self.legs(legs_in, timestep,time_pad_mask,lora_per_layer=lora_per_layer[3] if lora_per_layer is not None else None,gcond=gcond)
            legs_out = legs_out.view(legs_out.shape[0],legs_out.shape[1],2,-1)
            root,traj = self.root_outproj(legs_out)
            output[:,:,3:5] = legs_out
            output[:,:,5] = root
            output[:,:,6] = traj
        return output
    
class Legspart(nn.Module):
    """Denoise packed leg features and append reconstructed root information."""
    def __init__(self,opt,       
                mean = None,
                std = None,
                d6pro = False,
        ):
        super().__init__()
        self.mean = mean
        self.std = std
        self.d6pro = d6pro

        self.legs_inproj = nn.Sequential(nn.Linear(57,64),nn.ReLU(),nn.Linear(64,64))
        self.legs = MotionDenoiser(opt,64,128)
        self.legsoutproj = nn.Linear(64,48)

        self.root_outproj = ROOTCAL(24,numj=2)
        self.rootproj = nn.Linear(24,6)
        self.trajproj = nn.Linear(24,3)
        
    def forward(self,x,t, **kwargs):
        """Run the legs denoiser and return leg, root-rotation, and trajectory.

        Args:
            x: Floating-point tensor of shape ``[B, T, 57]``.
            t: Diffusion timesteps with batch axis ``B``.
            **kwargs: Forwarded to ``MotionDenoiser``, including its mask, LoRA,
                and conditioning arguments.

        Returns:
            Tensor of shape ``[B, T, 57]``: 48 leg features, 6 root-rotation
            features, and 3 trajectory features. When enabled, only the first
            54 features pass through the 6D projection.
        """
        legs_in = self.legs_inproj(x)
        legs_out = self.legs(legs_in, t, **kwargs)
        legs = self.legsoutproj(legs_out)
        
        root,traj = self.root_outproj(legs)
        root = self.rootproj(root)
        traj = self.trajproj(traj)
        
        output = torch.cat([legs, root], dim=-1)
        if self.d6pro:
            output = nachpro(output,self.mean,self.std)
        output = torch.cat([output,traj],dim=-1)
        return output
class ActKnowledge(nn.Module):
    """Own and route per-verb LoRA and event-conditioning parameters.

    ``moduleDic`` maps each known verb to ``VerbLoRAModule``. Public builders
    return four branch entries ordered as spine, left hand, right hand, and
    combined legs. Batch builders stack one row per verb and use zero LoRA or
    conditioning rows where a sample's branch is inactive, preserving the
    denoiser's fixed batched tensor shapes.
    """
    def __init__(self, opt, actdic, event_cfg: Optional[Any] = None, build_event_encoder: bool = True):
        super().__init__()
        self.moduleDic = nn.ModuleDict()
        self.d_model = opt.d_model
        self.d_ff = opt.d_ff
        self.n_layers = opt.n_layers
        self.r = opt.r
        raw_event_cfg = event_cfg
        if raw_event_cfg is None and hasattr(opt, "EVENTCOND"):
            raw_event_cfg = getattr(opt, "EVENTCOND")
        self.event_cfg = EventConditionConfig.from_obj(raw_event_cfg)
        self.event_encoder = (
            EventEncoder(self.event_cfg)
            if (self.event_cfg.enabled and build_event_encoder)
            else None
        )
        for vname in actdic:
            if vname not in self.moduleDic:
                self.moduleDic[vname] = VerbLoRAModule(
                    act=vname,
                    n_layers=opt.n_layers,
                    d_model=opt.d_model,
                    d_ff=opt.d_ff*opt.d_model,
                    r=opt.r,
                    init_scale=0.02,
                    event_cfg=self.event_cfg,
                )
    def build_lora_per_layer(
        self,
        act: str,
        B
    ) -> List[Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]]]:
        """Expand one verb's LoRA parameters across a homogeneous batch.

        Args:
            act: Verb name. Every sample in this builder's batch uses this verb.
            B: Batch size.

        Returns:
            Four branch entries. An inactive branch is ``None``; an active
            branch is a length-``n_layers`` list whose ``q``, ``v``, and ``ff1``
            values are ``(A_batch, B_batch)``. Shapes are ``[B, r, d_in]`` and
            ``[B, d_out, r]``. Expanded rows share the underlying parameter
            storage, and factors are cast to float32 without changing device.

        Raises:
            ValueError: If ``act`` is absent from the knowledge base.

        Notes:
            Sets ``self.vmod`` and ``self.lora_lst`` as compatibility caches.
        """
        if act not in self.moduleDic:
            raise ValueError(f"act {act} not in knowledge base.")
        dtype = torch.float32
        alllst = []
        self.vmod = self.moduleDic[act]
        for i in range(4):
            lora_per_layer: List[Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]]] = []
            lst = self.vmod.get_lora_per_layer(i)
            if lst is None:
                alllst.append(None)
                continue
            for li in range(self.n_layers):
                layer_dict: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}      
                for key in ("q", "v", "ff1"):
                    ab = lst[li][key]
                    A_b = ab.A.to(dtype=dtype).unsqueeze(0).expand(B, -1, -1)
                    B_b = ab.B.to(dtype=dtype).unsqueeze(0).expand(B, -1, -1)
                    layer_dict[key] = (A_b, B_b)
                lora_per_layer.append(layer_dict)
            alllst.append(lora_per_layer)
        self.lora_lst = alllst
        return alllst

    def build_lora_per_layer_batch(
        self,
        acts: List[str],
    ) -> List[Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]]]:
        """Build per-sample LoRA tensors for a mixed-verb batch.

        Args:
            acts: Non-empty list of ``B`` verb names. Output row ``i`` is drawn
                from the module for ``acts[i]``.

        Returns:
            Four branch entries using the same per-layer schema as
            :meth:`build_lora_per_layer`. A branch absent from every verb is
            ``None``. Otherwise, inactive samples receive zero factor rows while
            active samples retain gradient-connected parameter rows.

        Raises:
            ValueError: If ``acts`` is empty or contains an unknown verb.

        Notes:
            Sample-level branch and time masks still determine whether zero-row
            branches contribute to downstream loss.
        """
        acts = [str(a) for a in acts]
        if not acts:
            raise ValueError("acts must be a non-empty list.")
        for act in acts:
            if act not in self.moduleDic:
                raise ValueError(f"act {act} not in knowledge base.")

        alllst = []
        for branch_id in range(4):
            template_lst = None
            for act in acts:
                cur = self.moduleDic[act].get_lora_per_layer(branch_id)
                if cur is not None:
                    template_lst = cur
                    break
            if template_lst is None:
                alllst.append(None)
                continue

            lora_per_layer: List[Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]]] = []
            for li in range(self.n_layers):
                layer_dict: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
                for key in ("q", "v", "ff1"):
                    template_ab = template_lst[li][key]
                    a_rows = []
                    b_rows = []
                    for act in acts:
                        cur = self.moduleDic[act].get_lora_per_layer(branch_id)
                        if cur is None:
                            a_rows.append(torch.zeros_like(template_ab.A))
                            b_rows.append(torch.zeros_like(template_ab.B))
                        else:
                            ab = cur[li][key]
                            a_rows.append(ab.A)
                            b_rows.append(ab.B)
                    layer_dict[key] = (torch.stack(a_rows, dim=0), torch.stack(b_rows, dim=0))
                lora_per_layer.append(layer_dict)
            alllst.append(lora_per_layer)
        return alllst

    def add_act(self,act):
        if act not in self.moduleDic:
            self.moduleDic[act] = VerbLoRAModule(
                act=act,
                n_layers=self.n_layers,
                d_model=self.d_model,
                d_ff=self.d_ff*self.d_model,
                r=self.r,
                init_scale=0.02,
                event_cfg=self.event_cfg,
            )
        else:
            print(f"act {act} already in knowledge base.")

    def build_gcond_per_part(self, act: str, B, mode: str = "stochastic", active_parts=None):
        """Sample and route one verb's condition to four motion branches.

        Args:
            act: Known verb name.
            B: Batch size.
            mode: ``"mean"`` or ``"stochastic"`` sampling mode.
            active_parts: Optional four-entry truth mask overriding branch use.

        Returns:
            Four tensors of shape ``[B, 128]`` or ``None`` for inactive parts.
        """
        if act not in self.moduleDic:
            raise ValueError(f"act {act} not in knowledge base.")
        vmod = self.moduleDic[act]
        return vmod.sample_gcond_per_part(B=B, mode=mode, active_parts=active_parts)

    def build_null_boundary_gcond_per_part(
        self,
        act: str,
        B,
        *,
        active_parts=None,
        dtype: torch.dtype = torch.float32,
        device: Optional[torch.device] = None,
    ):
        """Build one verb's learned no-boundary fallback conditions.

        Args:
            act: Known verb name.
            B: Batch size.
            active_parts: Optional four-entry branch activity mask.
            dtype: Output floating dtype.
            device: Output device; defaults to the verb parameter device.

        Returns:
            Four-entry branch list of ``[B, 128]`` tensors or ``None``.
        """
        if act not in self.moduleDic:
            raise ValueError(f"act {act} not in knowledge base.")
        vmod = self.moduleDic[act]
        if device is None:
            device = vmod.null_boundary_gcond.device
        out = vmod.build_null_boundary_gcond_per_part(B=B, active_parts=active_parts)
        casted = []
        for part in out:
            if part is None:
                casted.append(None)
            else:
                casted.append(part.to(device=device, dtype=dtype))
        return casted

    @staticmethod
    def _active_parts_rows(active_parts_batch, batch_size: int):
        if active_parts_batch is None:
            return None
        if torch.is_tensor(active_parts_batch):
            rows = active_parts_batch.detach().cpu().bool().tolist()
        else:
            rows = [[bool(x) for x in row] for row in active_parts_batch]
        if len(rows) != int(batch_size):
            raise ValueError(f"active_parts_batch size mismatch: {len(rows)} vs batch={batch_size}")
        for row in rows:
            if len(row) != 4:
                raise ValueError(f"active_parts row must have length 4, got {len(row)}")
        return rows

    def build_null_boundary_gcond_per_part_batch(
        self,
        acts: List[str],
        *,
        active_parts_batch=None,
        dtype: torch.dtype = torch.float32,
        device: Optional[torch.device] = None,
    ):
        """Stack learned no-boundary conditions for a mixed-verb batch.

        Args:
            acts: Non-empty list of ``B`` verb names.
            active_parts_batch: Optional ``[B, 4]`` truth mask ordered as spine,
                left hand, right hand, and legs.
            dtype: Output floating dtype.
            device: Shared output device. If omitted, it is inferred from the
                first processed verb and reused for every row.

        Returns:
            Four entries. A branch inactive for the entire batch is ``None``;
            otherwise it is ``[B, 128]`` with zero rows for inactive samples.

        Raises:
            ValueError: If the verb list is empty, a verb is unknown, or the
                activity mask does not have shape ``[B, 4]``.
        """
        acts = [str(a) for a in acts]
        if not acts:
            raise ValueError("acts must be a non-empty list.")
        rows = self._active_parts_rows(active_parts_batch, len(acts))
        per_part_rows = [[] for _ in range(4)]
        per_part_any = [False] * 4
        for i, act in enumerate(acts):
            if act not in self.moduleDic:
                raise ValueError(f"act {act} not in knowledge base.")
            vmod = self.moduleDic[act]
            if device is None:
                device = vmod.null_boundary_gcond.device
            active = rows[i] if rows is not None else None
            parts = vmod.build_null_boundary_gcond_per_part(B=1, active_parts=active)
            zero = torch.zeros(1, vmod.g_dim, device=device, dtype=dtype)
            for part_idx, part in enumerate(parts):
                if part is None:
                    per_part_rows[part_idx].append(zero)
                else:
                    per_part_any[part_idx] = True
                    per_part_rows[part_idx].append(part.to(device=device, dtype=dtype))
        out = []
        for part_idx in range(4):
            out.append(torch.cat(per_part_rows[part_idx], dim=0) if per_part_any[part_idx] else None)
        return out

    def has_event_conditioning(self) -> bool:
        return bool(self.event_cfg.enabled and self.event_encoder is not None)

    def build_condition_pack_from_modifier_latent(
        self,
        act: str,
        modifier_latent: torch.Tensor,
        *,
        active_parts=None,
        mode: str = "stochastic",
        dtype: torch.dtype = torch.float32,
        device: Optional[torch.device] = None,
    ) -> Dict[str, Any]:
        """Create one verb's condition pack from a precomputed event latent.

        Args:
            act: Known verb name with event-conditioned posterior heads.
            modifier_latent: Tensor of shape ``[B, event_dim]``.
            active_parts: Optional four-entry branch activity mask.
            mode: ``"mean"`` or ``"stochastic"`` posterior sampling.
            dtype: Output floating dtype.
            device: Output device; defaults to the verb parameter device.

        Returns:
            Mapping with ``gcond [B,128]``, four-entry ``gcond_per_part``, the
            cast ``modifier_latent``, and posterior ``event_mu`` and
            ``event_logsigma`` tensors of shape ``[B,128]``.

        Raises:
            ValueError: If the verb is unknown or sampling mode is unsupported.
            RuntimeError: If event-conditioned heads are disabled for the verb.
        """
        if act not in self.moduleDic:
            raise ValueError(f"act {act} not in knowledge base.")
        vmod = self.moduleDic[act]
        if not vmod.has_event_conditioning():
            raise RuntimeError(f"Verb '{act}' does not have event-conditioned heads.")
        if device is None:
            device = vmod.mu.device
        modifier_latent = modifier_latent.to(device=device, dtype=dtype)
        g_cond, mu, log_sigma = vmod.sample_gcond_from_event(modifier_latent, mode=mode)
        g_cond = g_cond.to(device=device, dtype=dtype)
        mu = mu.to(device=device, dtype=dtype)
        log_sigma = log_sigma.to(device=device, dtype=dtype)
        g_cond_per_part = vmod.build_gcond_per_part_from_base(g_cond, active_parts=active_parts)
        return {
            "gcond": g_cond,
            "gcond_per_part": g_cond_per_part,
            "modifier_latent": modifier_latent,
            "event_mu": mu,
            "event_logsigma": log_sigma,
        }

    def build_condition_pack_from_modifier_latent_batch(
        self,
        acts: List[str],
        modifier_latent: torch.Tensor,
        *,
        active_parts_batch=None,
        mode: str = "stochastic",
        dtype: torch.dtype = torch.float32,
        device: Optional[torch.device] = None,
    ) -> Dict[str, Any]:
        """Create row-routed condition tensors for a mixed-verb latent batch.

        Args:
            acts: Non-empty list of ``B`` verb names.
            modifier_latent: Tensor of shape ``[B, event_dim]``; row ``i`` is
                processed by ``acts[i]``.
            active_parts_batch: Optional ``[B, 4]`` truth mask.
            mode: ``"mean"`` or ``"stochastic"`` posterior sampling.
            dtype: Output floating dtype.
            device: Shared output device, inferred from the first verb if absent.

        Returns:
            Mapping with batched ``gcond``, four-entry ``gcond_per_part``, cast
            ``modifier_latent``, ``event_mu``, ``event_logsigma``, and ``z_gate``.
            All dense returned tensors have batch axis ``B``; inactive per-part
            rows are zero and an all-inactive branch is ``None``.

        Raises:
            ValueError: If inputs are empty, batch sizes differ, activity-mask
                shape is invalid, or a verb is unknown.
            RuntimeError: If any verb lacks event-conditioned heads.
        """
        acts = [str(a) for a in acts]
        if not acts:
            raise ValueError("acts must be a non-empty list.")
        if int(modifier_latent.shape[0]) != len(acts):
            raise ValueError(
                f"modifier_latent batch mismatch: latent={tuple(modifier_latent.shape)} acts={len(acts)}"
            )
        if device is None:
            first = self.moduleDic[acts[0]]
            device = first.mu.device
        modifier_latent = modifier_latent.to(device=device, dtype=dtype)
        rows = self._active_parts_rows(active_parts_batch, len(acts))

        g_rows = []
        mu_rows = []
        log_rows = []
        z_rows = []
        per_part_rows = [[] for _ in range(4)]
        per_part_any = [False] * 4
        for i, act in enumerate(acts):
            if act not in self.moduleDic:
                raise ValueError(f"act {act} not in knowledge base.")
            vmod = self.moduleDic[act]
            if not vmod.has_event_conditioning():
                raise RuntimeError(f"Verb '{act}' does not have event-conditioned heads.")
            g_cond, mu, log_sigma = vmod.sample_gcond_from_event(
                modifier_latent[i : i + 1],
                mode=mode,
            )
            g_cond = g_cond.to(device=device, dtype=dtype)
            mu = mu.to(device=device, dtype=dtype)
            log_sigma = log_sigma.to(device=device, dtype=dtype)
            g_rows.append(g_cond)
            mu_rows.append(mu)
            log_rows.append(log_sigma)
            z_rows.append(vmod.z_gate.to(device=device, dtype=dtype).view(1, -1))
            active = rows[i] if rows is not None else None
            parts = vmod.build_gcond_per_part_from_base(g_cond, active_parts=active)
            zero = torch.zeros_like(g_cond)
            for part_idx, part in enumerate(parts):
                if part is None:
                    per_part_rows[part_idx].append(zero)
                else:
                    per_part_any[part_idx] = True
                    per_part_rows[part_idx].append(part.to(device=device, dtype=dtype))

        g_cond = torch.cat(g_rows, dim=0)
        g_cond_per_part = [
            torch.cat(per_part_rows[i], dim=0) if per_part_any[i] else None
            for i in range(4)
        ]
        return {
            "gcond": g_cond,
            "gcond_per_part": g_cond_per_part,
            "modifier_latent": modifier_latent,
            "event_mu": torch.cat(mu_rows, dim=0),
            "event_logsigma": torch.cat(log_rows, dim=0),
            "z_gate": torch.cat(z_rows, dim=0),
        }

    def build_event_condition_pack(
        self,
        act: str,
        event_batch: Dict[str, torch.Tensor],
        *,
        active_parts=None,
        mode: str = "stochastic",
        dtype: torch.dtype = torch.float32,
        device: Optional[torch.device] = None,
        training: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Encode an event batch and build one verb's routed condition pack.

        Args:
            act: Known verb name with event-conditioned posterior heads.
            event_batch: Event-encoder tensor mapping. It is moved to ``device``
                and may receive null-event dropout according to configuration.
            active_parts: Optional four-entry branch activity mask.
            mode: ``"mean"`` or ``"stochastic"`` posterior sampling.
            dtype: Output floating dtype.
            device: Output and encoder device; defaults to the verb parameters.
            training: Whether to apply configured null-event dropout. ``None``
                follows ``self.training``.

        Returns:
            Mapping with ``gcond [B,128]``, four-entry ``gcond_per_part``,
            ``event_latent``, posterior ``event_mu``/``event_logsigma``, and the
            device-moved, possibly dropout-modified ``event_batch``.

        Raises:
            ValueError: If the verb is unknown or sampling mode is unsupported.
            RuntimeError: If the shared encoder or verb posterior heads are
                disabled.

        Notes:
            Stochastic sampling and training-time null-event dropout consume
            PyTorch RNG state.
        """
        if not self.has_event_conditioning():
            raise RuntimeError("Event conditioning requested but ActKnowledge was built without EVENTCOND enabled.")
        if act not in self.moduleDic:
            raise ValueError(f"act {act} not in knowledge base.")
        vmod = self.moduleDic[act]
        if not vmod.has_event_conditioning():
            raise RuntimeError(f"Verb '{act}' does not have event-conditioned heads.")
        if device is None:
            device = vmod.mu.device
        event_batch = event_batch_to_device(event_batch, device=device)
        apply_dropout = self.training if training is None else bool(training)
        event_batch = apply_null_event_dropout(
            event_batch,
            drop_prob=float(self.event_cfg.null_event_prob),
            training=apply_dropout,
        )
        h_event = self.event_encoder(event_batch)
        g_cond, mu, log_sigma = vmod.sample_gcond_from_event(h_event, mode=mode)
        g_cond = g_cond.to(device=device, dtype=dtype)
        mu = mu.to(device=device, dtype=dtype)
        log_sigma = log_sigma.to(device=device, dtype=dtype)
        g_cond_per_part = vmod.build_gcond_per_part_from_base(g_cond, active_parts=active_parts)
        return {
            "gcond": g_cond,
            "gcond_per_part": g_cond_per_part,
            "event_latent": h_event.to(device=device, dtype=dtype),
            "event_mu": mu,
            "event_logsigma": log_sigma,
            "event_batch": event_batch,
        }
