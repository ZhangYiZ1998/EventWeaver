import torch
import torch.nn as nn
import math
from typing import Optional, Tuple
import torch.nn.functional as F


def set_requires_grad(nets, requires_grad=False):
    """Enable or disable gradients for every parameter in one or more modules.

    Args:
        nets: An ``nn.Module``, a list of modules, or ``None`` entries.
        requires_grad: Value assigned to each parameter's ``requires_grad``.
    """
    if not isinstance(nets, list):
        nets = [nets]
    for net in nets:
        if net is not None:
            for param in net.parameters():
                param.requires_grad = requires_grad
                
class TransSequential(nn.Module):
    def __init__(self, blocks):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x, *args, **kwargs):
        for block in self.blocks:
            x = block(x, *args, **kwargs)
        return x

class _RMSNorm(nn.Module):
    def __init__(self, dim, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    def forward(self, x):
        # x: [..., dim]
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight

RMSNorm = getattr(nn, "RMSNorm", _RMSNorm)  # Prefer the native implementation when available.
NormDict = {
    'rms': RMSNorm,
    'ln': nn.LayerNorm,
    'None': nn.Identity,
    None: nn.Identity,  # Accept null normalization in older configurations.
}

class AdaNorm(nn.Module):
    """Apply zero-initialized conditional modulation after LN or RMSNorm.

    Args:
        d_model: Feature width.
        kind: Base normalization, ``"ln"`` or ``"rms"``.
        scale: Fixed multiplier on learned scale/shift residuals. The default
            ``0.1`` keeps conditioning initially close to the base norm.
    """
    def __init__(self, d_model, kind='rms', scale=0.1):
        super().__init__()
        assert kind in ('ln','rms')
        self.d = d_model
        self.kind, self.scale = kind, scale
        self.norm = NormDict[kind](d_model,) 
        self.mlp = nn.Sequential( 
            nn.Linear(d_model, 4*d_model), nn.SiLU(), nn.Linear(4*d_model, 2*d_model)
        )
        nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x, cond):
        """Normalize features and optionally modulate them by a batch condition.

        Args:
            x: Floating-point features of shape ``[B, ..., d_model]``.
            cond: Optional conditioning features ``[B, d_model]`` or a shape
                broadcastable to ``x`` after inserting singleton dimensions.

        Returns:
            Tensor matching ``x`` in shape, dtype, and device.
        """
        y = self.norm(x)
        if cond is None:
            return y

        while cond.dim() < y.dim(): 
            cond = cond.unsqueeze(1) 
        dgamma, beta = self.mlp(cond).chunk(2, dim=-1) 
        return (1.0 + self.scale*dgamma) * y + self.scale*beta
    
class AdaNorm_cond(nn.Module):
    def __init__(self, d_model,conddim=512,P=7, kind='rms', scale=0.1):
        super().__init__()
        assert kind in ('ln','rms')
        self.d = d_model
        self.kind, self.scale = kind, scale
        self.norm = NormDict[kind](d_model*P,) 
        self.mlp = nn.Sequential( 
            nn.Linear(d_model, P*d_model), nn.SiLU(), nn.Linear(P*d_model, 2*d_model*P)
        )
        nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)
        self.condmlp = nn.Sequential(
            nn.Linear(d_model*(P-1), d_model*(P-1)), nn.SiLU(), nn.Linear(d_model*(P-1), d_model*(P-1)*2)
        )
        nn.init.zeros_(self.condmlp[-1].weight); nn.init.zeros_(self.condmlp[-1].bias)
    def forward(self, x, cond,delta_cond=None):
        B, T, P, d = x.shape
        x = x.reshape(B, T, P*d)
        y = self.norm(x)
        if cond is None:
            return y
        while cond.dim() < y.dim():  # Insert singleton axes for broadcasting.
            cond = cond.unsqueeze(1)
        dgamma, beta = self.mlp(cond).repeat(1,T,1).chunk(2, dim=-1)  # [B,T,d]
        if delta_cond is not None: #(B,T,d*P-1)
            cond = cond.repeat(1,T,1)
            #dgamma_d, beta_d = self.condmlp(torch.cat([cond, delta_cond], dim=-1)).chunk(2, dim=-1)  # [B,T,(P-1)*d]
            dgamma_d, beta_d = self.condmlp(delta_cond).chunk(2, dim=-1)
            dgamma_d = F.pad(dgamma_d, (0,d))  # Pad the condition to P*d.
            beta_d = F.pad(beta_d, (0,d))
            dgamma = dgamma + dgamma_d
            beta = beta + beta_d
        z=(1.0+self.scale*dgamma) * y + self.scale*beta
        z = z.reshape(B, T, P, d)
        return z

    

class SwiGLU(nn.Module):
    def __init__(self, d, mult=4, dropout=0.0, scale=None, zero_init=False):
        super().__init__()
        inner = int(mult * d * 2 / 3)
        self.scale = scale  
        self.w12 = nn.Linear(d, inner * 2)
        self.proj = nn.Linear(inner, d)
        self.drop = nn.Dropout(dropout)
        if zero_init:
            nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.proj.bias)
    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        out = self.proj(F.silu(a) * b) if self.scale is None else self.scale * self.proj(F.silu(a) * b)
        return self.drop(out)

class FFN(nn.Module):
    def __init__(self, d, mult=4, dropout=0.0, scale=None, zero_init=False,d_out=None):
        super().__init__()
        self.scale = scale
        d_out = d if d_out is None else d_out
        self.net = nn.Sequential(
            nn.Linear(d, mult*d_out), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(mult*d_out, d_out), nn.Dropout(dropout),
        )
        if zero_init:
            nn.init.zeros_(self.net[-2].weight); nn.init.zeros_(self.net[-2].bias)
    def forward(self, x):
        return self.net(x) if self.scale is None else self.scale * self.net(x)


FF_dict = {
    'swiglu': SwiGLU,
    'ffn': FFN,
    'None': nn.Identity,
    None: nn.Identity, 
}

class FiLM(nn.Module):

    def __init__(self, d_cond, d_model):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_cond, 2 * d_model),
            nn.SiLU(),
            nn.Linear(2 * d_model, 2 * d_model),
        )
        nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)
    def forward(self, x, cond) :
        # x: [B, T, P, d], cond: [B, T, d_cond]
        B, T, P, d = x.shape
        s, b = self.mlp(cond).chunk(2, dim=-1)   # [B, T, d]
        s = s.unsqueeze(2)                        # [B, T, 1, d]
        b = b.unsqueeze(2)                        # [B, T, 1, d]
        return x * (1 + s) + b


class FFNFiLM(nn.Module):
    """Apply group-specific AdaRMS-Zero gates before a shared FFN.

    Computes ``x_n=RMSNorm(z)``, then
    ``z'=(1+eps*delta_gamma[g])*x_n + eps*beta[g]`` before the shared FFN.
    """
    def __init__(self, d, g_idx, dropout=0.0, mult=4, ff_type='swiglu', eps=0.1):
        super().__init__()
        self.register_buffer("g_idx", torch.as_tensor(g_idx, dtype=torch.long))  # [P]
        self.eps = eps
        self.rms = NormDict['rms'](d) 
        G = g_idx.max().item() + 1
        # Zero initialization makes every group begin at the shared baseline.
        self.dgamma = nn.Parameter(torch.zeros(G, d))
        self.beta   = nn.Parameter(torch.zeros(G, d))
        nn.init.zeros_(self.dgamma); nn.init.zeros_(self.beta)
        # A shared FFN follows the group-specific affine modulation.
        self.ffn = FF_dict[ff_type](d, mult=mult, dropout=dropout)

    def forward(self, z):   # z:[B,T,P,d]

        x_n = self.rms(z)                                   # [B,T,P,d]
        g = self.g_idx                                      # [P]
        gamma = self.dgamma[g][None, None, :, :]               # [1,1,P,d]
        beta  = self.beta[g][None, None, :, :]                 # [1,1,P,d]
        z_mod = (1 + self.eps * gamma) * x_n + self.eps * beta
        return self.ffn(z_mod)


class GroupwiseLinear(nn.Module):
    """Apply linear maps shared according to each part's group index.

    Computes ``y[b,t,p,o] = x[b,t,p,i] @ W[g[p],i,o] + b[g[p],o]``.
    This lets symmetric judge parts share parameters while retaining the fixed
    part axis ``[spine, lhand, rhand, lleg, rleg, root]``.
    """
    def __init__(self, in_dim, out_dim,  g_idx, bias=True):
        super().__init__()
        G = g_idx.max().item() + 1
        self.register_buffer("g_idx", torch.as_tensor(g_idx, dtype=torch.long))  # [P]
        self.W = nn.Parameter(torch.empty(G, in_dim, out_dim)); nn.init.xavier_uniform_(self.W)
        self.b = nn.Parameter(torch.zeros(G, out_dim)) if bias else None
    def forward(self, x,use_idx=None):  # x:[B,T,P,in_dim]
        if use_idx is not None:
            to_use = self.g_idx[use_idx[0]:use_idx[1]]
        else:
            to_use = self.g_idx
        Wp = self.W[to_use]                           # [P,in,out]
        y  = torch.einsum('btpi,pio->btpo', x, Wp)      # [B,T,P,out]
        if self.b is not None:
            y = y + self.b[to_use].unsqueeze(0).unsqueeze(0)
        return y
    
class GroupwiseFFN(nn.Module):
    """y[b,t,p,o] = x[b,t,p,i] @ W[g[p],i,o] + b[g[p],o]"""
    def __init__(self, in_dim, out_dim,  g_idx, mult=4):
        super().__init__()
        self.net = nn.Sequential(
            GroupwiseLinear(in_dim, mult*out_dim, g_idx), nn.GELU(),
            GroupwiseLinear(mult*out_dim, out_dim, g_idx),
        )
    def forward(self, x):  # x:[B,T,P,in_dim]
        y = self.net(x)
        return y

def make_ffn(d, mode, g_idx, dropout=0.0, mult=4, ff_type = 'swiglu'):
    if mode == "shared":     return FF_dict[ff_type](d, mult=mult, dropout=dropout)
    if mode == "film":       return FFNFiLM(d, g_idx, dropout, mult, ff_type)
    if mode == "per_group": return GroupwiseLinear(d, d, g_idx)
    raise ValueError("ffn mode ∈ {'shared','film','per_group'}")


class FourierFeatures(nn.Module):
    """Fourier features for scalar progress in [0,1]."""
    def __init__(self, n_freq= 16):
        super().__init__()
        self.register_buffer("freqs", 2 * math.pi * torch.arange(1, n_freq + 1).float())

    def forward(self, x) :
        # x: [B, T, 1] in [0,1]
        # return: [B, T, 2*n_freq]
        angles = x * self.freqs.view(1, 1, -1)  # [B, T, n]
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class TimestepEmbedding(nn.Module):
    """DDPM-style timestep embedding → project to d."""
    def __init__(self, d_model: int, d_hidden: Optional[int] = None, max_period: int = 10000):
        super().__init__()
        d_hidden = d_hidden or d_model * 4
        self.max_period = max_period
        self.proj = nn.Sequential(
            nn.Linear(d_model, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, d_model),
        )

    def forward(self, t_cont, d_model):
        # t_cont: [B] in [0,1]
        device = t_cont.device
        half = d_model // 2
        freqs = torch.exp(-math.log(self.max_period) * torch.arange(0, half, device=device).float() / half)
        args = t_cont[:, None] * freqs[None, :] * 2 * math.pi
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)  # [B, d_model]
        if d_model % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.proj(emb)

class RotaryEmbedding(nn.Module):
    """Generate rotary position embeddings for absolute frame indices."""
    def __init__(self, rotary_dim, base = 10000):
        super().__init__()
        self.rotary_dim = rotary_dim
        self.base = base

    def get_cos_sin(self, pos_abs) :
        """Build RoPE factors for a batch of absolute positions.

        Args:
            pos_abs: Numeric absolute frame indices of shape ``[B, T]``. Values
                are dimensionless and may extend beyond the current window.

        Returns:
            Tensor of shape ``[2, B, T, rotary_dim]`` containing cosine then
            sine factors, on ``pos_abs``'s device in default floating precision.
        """
        # pos_abs: [B, T] absolute frame indices (can be large ints)
        device = pos_abs.device
        dim = self.rotary_dim
        inv_freq = 1.0 / (self.base ** (torch.arange(0, dim, 2, device=device).float() / dim))
        angles = pos_abs.unsqueeze(-1) * inv_freq  # [B, T, dim/2]
        cos = torch.cos(angles).repeat_interleave(2, dim=-1)  # [B, T, dim]
        sin = torch.sin(angles).repeat_interleave(2, dim=-1)  # [B, T, dim]
        cos_sin = torch.stack([cos, sin], dim=0)  # [2, B, T, dim]
        return cos_sin

    @staticmethod
    def _apply_rotary(x, cos, sin):
        # x: [B*P, n_heads, T, head_dim]; cos/sin: [B, T, rotary_dim]

        rotary_dim = cos.shape[-1]
        xr, xnr = x[..., :rotary_dim], x[..., rotary_dim:]
        cos = cos.unsqueeze(1)  # [B*P, 1, T, rotary_dim] after tile
        sin = sin.unsqueeze(1)
        xr_1, xr_2 = xr[..., ::2], xr[..., 1::2]
        x_rot = torch.stack([-xr_2, xr_1], dim=-1).reshape_as(xr)
        xr = xr * cos + x_rot * sin
        return torch.cat([xr, xnr], dim=-1)
    
    def forward(self, x, pos_abs):
        # x: [B*N, T, d], pos_abs: [B, T] (can be tiled across B*N)
        cos, sin = self.get_cos_sin(pos_abs)
        return self._apply_rotary(x, cos, sin)


class RoPEMultiHeadSelfAttention(nn.Module):
    """Apply multi-head self-attention with RoPE on query and key channels."""
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rotary_frac: float = 1.0,
        rope_base: float = 10000.0,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.0,
        bias: bool = True,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads

        rotary_frac = max(0.0, min(1.0, float(rotary_frac)))
        rotary_dim = int(self.head_dim * rotary_frac)
        rotary_dim = rotary_dim - (rotary_dim % 2)
        self.rotary_dim = max(0, min(self.head_dim, rotary_dim))
        self.rope = RotaryEmbedding(self.rotary_dim, base=rope_base) if self.rotary_dim > 0 else None

        self.qkv = nn.Linear(self.d_model, self.d_model * 3, bias=bias)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=bias)
        self.attn_drop = nn.Dropout(attn_dropout)
        self.proj_drop = nn.Dropout(proj_dropout)
        self.scale = self.head_dim ** -0.5

    @staticmethod
    def _rotate_half(x):
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)

    def _apply_rope(self, x, cos, sin):
        if self.rotary_dim <= 0:
            return x
        x_rot, x_pass = x[..., :self.rotary_dim], x[..., self.rotary_dim:]
        cos = cos[:, None, :, :]
        sin = sin[:, None, :, :]
        x_rot = x_rot * cos + self._rotate_half(x_rot) * sin
        return torch.cat([x_rot, x_pass], dim=-1)

    def _to_attn_bias(self, attn_mask, B, T, dtype, device):
        if attn_mask is None:
            return None

        if attn_mask.dtype == torch.bool:
            bias = torch.zeros_like(attn_mask, dtype=dtype, device=device)
            bias = bias.masked_fill(attn_mask, torch.finfo(dtype).min)
        else:
            bias = attn_mask.to(device=device, dtype=dtype)

        if bias.dim() == 2:
            if bias.shape != (T, T):
                raise ValueError(f"Expected attn_mask [T,T], got {tuple(bias.shape)}")
            bias = bias[None, None, :, :]
        elif bias.dim() == 3:
            if bias.shape != (B, T, T):
                raise ValueError(f"Expected attn_mask [B,T,T], got {tuple(bias.shape)}")
            bias = bias[:, None, :, :]
        elif bias.dim() == 4:
            if bias.shape[-2:] != (T, T):
                raise ValueError(f"Expected attn_mask [...,T,T], got {tuple(bias.shape)}")
        else:
            raise ValueError(f"Unsupported attn_mask shape: {tuple(bias.shape)}")
        return bias

    def forward(
        self,
        x,
        pos_abs=None,
        key_padding_mask=None,
        attn_mask=None,
        causal: bool = False,
    ):
        """Attend over a padded sequence with optional absolute positions.

        Args:
            x: Floating-point features of shape ``[B, T, d_model]``.
            pos_abs: Optional absolute frame indices ``[B, T]``; defaults to
                ``0..T-1`` independently for each sample.
            key_padding_mask: Optional boolean mask ``[B, T]`` where ``True``
                denotes padding.
            attn_mask: Optional boolean (``True`` blocks) or additive mask with
                shape ``[T,T]``, ``[B,T,T]``, or ``[B,H,T,T]``.
            causal: Also mask keys strictly after each query position.

        Returns:
            Features of shape ``[B, T, d_model]``; padded query rows are zero.

        Raises:
            ValueError: If position or mask dimensions do not match the input.
        """
        B, T, _ = x.shape
        if key_padding_mask is not None:
            if key_padding_mask.shape != (B, T):
                raise ValueError(f"Expected key_padding_mask {(B, T)}, got {tuple(key_padding_mask.shape)}")
            key_padding_mask = key_padding_mask.to(device=x.device, dtype=torch.bool)

        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        if self.rotary_dim > 0:
            if pos_abs is None:
                pos_abs = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
            if pos_abs.shape != (B, T):
                raise ValueError(f"Expected pos_abs {(B, T)}, got {tuple(pos_abs.shape)}")
            cos_sin = self.rope.get_cos_sin(pos_abs.to(device=x.device))
            cos = cos_sin[0].to(dtype=q.dtype)
            sin = cos_sin[1].to(dtype=q.dtype)
            q = self._apply_rope(q, cos, sin)
            k = self._apply_rope(k, cos, sin)

        scores = (q @ k.transpose(-2, -1)) * self.scale
        attn_bias = self._to_attn_bias(attn_mask, B, T, scores.dtype, scores.device)
        if attn_bias is not None:
            scores = scores + attn_bias
        if causal:
            causal_mask = torch.ones((T, T), dtype=torch.bool, device=x.device).triu(1)
            scores = scores.masked_fill(causal_mask[None, None, :, :], torch.finfo(scores.dtype).min)
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], torch.finfo(scores.dtype).min)

        attn = F.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)
        y = (attn @ v).transpose(1, 2).contiguous().reshape(B, T, self.d_model)
        y = self.out_proj(y)
        y = self.proj_drop(y)
        if key_padding_mask is not None:
            y = y.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)
        return y


class RoPETransformerEncoderLayer(nn.Module):
    """Pre-norm Transformer encoder layer with RoPE self-attention."""
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: Optional[int] = None,
        ffn_mult: int = 4,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        rotary_frac: float = 1.0,
        rope_base: float = 10000.0,
        norm: str = "ln",
        act: str = "gelu",
        bias: bool = True,
    ):
        super().__init__()
        if norm not in NormDict:
            raise ValueError(f"norm must be one of {list(NormDict.keys())}, got {norm}")
        if act == "gelu":
            self.act = nn.GELU()
        elif act == "silu":
            self.act = nn.SiLU()
        else:
            raise ValueError("act must be gelu or silu")

        hidden_dim = int(d_ff) if d_ff is not None else int(d_model * ffn_mult)
        self.norm1 = NormDict[norm](d_model)
        self.norm2 = NormDict[norm](d_model)
        self.self_attn = RoPEMultiHeadSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            rotary_frac=rotary_frac,
            rope_base=rope_base,
            attn_dropout=attn_dropout,
            proj_dropout=dropout,
            bias=bias,
        )
        self.fc1 = nn.Linear(d_model, hidden_dim, bias=bias)
        self.fc2 = nn.Linear(hidden_dim, d_model, bias=bias)
        self.drop = nn.Dropout(dropout)

    def _ffn(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

    def forward(
        self,
        x,
        pos_abs=None,
        key_padding_mask=None,
        attn_mask=None,
        causal: bool = False,
    ):
        h = self.norm1(x)
        x = x + self.drop(
            self.self_attn(
                h,
                pos_abs=pos_abs,
                key_padding_mask=key_padding_mask,
                attn_mask=attn_mask,
                causal=causal,
            )
        )
        h = self.norm2(x)
        x = x + self._ffn(h)
        if key_padding_mask is not None:
            x = x.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)
        return x


class RoPETransformerEncoder(nn.Module):
    """Transformer encoder stack with RoPE-based self-attention."""
    def __init__(
        self,
        n_layers: int,
        d_model: int,
        n_heads: int,
        d_ff: Optional[int] = None,
        ffn_mult: int = 4,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        rotary_frac: float = 1.0,
        rope_base: float = 10000.0,
        norm: str = "ln",
        act: str = "gelu",
        bias: bool = True,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                RoPETransformerEncoderLayer(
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
                for _ in range(n_layers)
            ]
        )
        self.final_norm = NormDict[norm](d_model)

    def forward(
        self,
        x,
        pos_abs=None,
        key_padding_mask=None,
        attn_mask=None,
        causal: bool = False,
    ):
        for layer in self.layers:
            x = layer(
                x,
                pos_abs=pos_abs,
                key_padding_mask=key_padding_mask,
                attn_mask=attn_mask,
                causal=causal,
            )
        x = self.final_norm(x)
        if key_padding_mask is not None:
            x = x.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)
        return x


class JointEmbeddingPE(nn.Module):
    """Add a learned embedding along a fixed joint/part axis."""

    def __init__(self, jnum: int, d: int, init_std: float = 0.02):
        super().__init__()
        self.jnum = jnum
        self.embed_dim = d
        self.emb = nn.Embedding(jnum, d)
        nn.init.trunc_normal_(self.emb.weight, std=init_std)  # Stabilize early training.

    def forward(self, x) :
        """Add joint identities to batched joint features.

        Args:
            x: Floating-point features of shape ``[B, T, J, C]`` or
                ``[B, J, C]``, with ``J=jnum`` and ``C=embed_dim``.

        Returns:
            Tensor matching ``x`` with a learned ``[J, C]`` embedding broadcast
            over batch and optional time dimensions.
        """
        assert x.size(-1) == self.embed_dim, \
            f'embed_dim mismatch: x.size(-1)={x.size(-1)} vs {self.embed_dim}'
        J = x.size(-2)
        assert J == self.jnum, \
            f'num_joints mismatch: x.size(-2)={J} vs {self.jnum}'

        # Lift [J,C] to the input rank for broadcasting.
        e = self.emb(torch.arange(J, device=x.device))  # [J, C]
        while e.dim() < x.dim():
            e = e.unsqueeze(0)
        return x + e
    
def build_band_mask(T, W, device):
    """Build an additive local-attention mask around the temporal diagonal.

    Args:
        T: Sequence length in frames/tokens.
        W: Inclusive half-width of the visible band; query i can attend to keys
            j satisfying ``abs(i - j) <= W``.
        device: Device for the mask.

    Returns:
        Float tensor ``[T, T]`` containing zero inside and ``-inf`` outside.
    """
    idx = torch.arange(T, device=device)
    dist = (idx[None, :] - idx[:, None]).abs()
    mask = (dist > W)
    # float additive mask: 0 for keep, -inf for mask
    return torch.where(mask, torch.tensor(float("-inf"), device=device), torch.tensor(0.0, device=device))

def snr_gate(t_cont, a: float = -1.0, b: float = 3.0):
    """Compute the diffusion-time logistic gate ``sigmoid(a+b*(1-t))``.

    Args:
        t_cont: Floating-point normalized diffusion time, usually shape ``[B]``
            with values in ``[0, 1]``.
        a: Logistic intercept.
        b: Slope on ``1-t``. With defaults, the gate decreases from about 0.88
            at ``t=0`` to about 0.27 at ``t=1``.

    Returns:
        Gate tensor matching ``t_cont`` in shape/device with values in ``(0,1)``.
    """
    # This is a schedule-independent approximation rather than an exact SNR map.
    return torch.sigmoid(a + b * (1.0 - t_cont))  # [B]

class TextSummary(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.proj = nn.Linear(d_model, d_model)
        nn.init.xavier_uniform_(self.proj.weight); nn.init.zeros_(self.proj.bias)
    def forward(self, H_txt, txt_pad_mask):
        # H_txt:[B,L,d] or None
        if (H_txt is None) or (H_txt.numel() == 0):
            return None
        if txt_pad_mask is None:
            m = H_txt.mean(dim=1)                    # [B,d]
        else:
            valid = (~txt_pad_mask).float()          # [B,L]
            denom = valid.sum(dim=1, keepdim=True).clamp(min=1.0)
            m = (H_txt * valid[..., None]).sum(dim=1) / denom
        return self.proj(m)                          # [B,d]


class HistoryPoolAndGRU(nn.Module):
    """Pool a window tail into recurrent state and a queueable memory token.

    ``h_w`` is the GRU continuity state and is not enqueued. ``m_w`` represents
    only the current window's selected tail and is suitable for the memory queue.
    """
    def __init__(self, d_model: int, mem_res_scale: float = 0.1):
        super().__init__()
        self.part_score = nn.Linear(d_model, 1)        # Pool parts into frame features.
        self.gru = nn.GRUCell(d_model, d_model)        # Maintain continuity state.
        # Zero initialization lets the memory token start as the window summary.
        self.mem_res = nn.Sequential(
            nn.Linear(d_model, 4*d_model), nn.SiLU(), nn.Linear(4*d_model, d_model)
        )
        nn.init.zeros_(self.mem_res[-1].weight); nn.init.zeros_(self.mem_res[-1].bias)
        self.mem_res_scale = mem_res_scale

    def forward(self, Z, time_pad_mask=None, h_prev=None,
                K: int = 0, Wm: int | None = None):
        """Summarize the selected valid tail of a latent motion window.

        Args:
            Z: Floating-point latent features ``[B, T, P, d_model]``.
            time_pad_mask: Optional padding mask ``[B, T]`` where ``True`` is
                padding.
            h_prev: Optional previous GRU state ``[B, d_model]``.
            K: Overlap length excluded indirectly by using a default tail width
                ``T-K``.
            Wm: Explicit number of most-recent latent frames to pool; capped at T.

        Returns:
            Pair ``(h_w, m_w)`` of shape ``[B, d_model]``. ``h_w`` carries
            recurrent continuity; ``m_w`` encodes only this window's summary.
        """
        B,T,P,d = Z.shape
        # Part attention produces one feature per frame.
        logits = self.part_score(Z).squeeze(-1)          # [B,T,P]
        w = logits.softmax(dim=-1)
        f = (w[..., None] * Z).sum(dim=2)                # [B,T,d]

        # Pool only the configured tail width.
        S = T - K
        Wm = S if Wm is None else min(Wm, T)
        keep = Z.new_zeros(B, T)
        keep[:, T-Wm:] = 1.0
        if time_pad_mask is not None:
            keep = keep * (~time_pad_mask).float()
        denom = keep.sum(dim=1, keepdim=True).clamp(min=1.0)
        s_w = (f * keep[..., None]).sum(dim=1) / denom    # Current-window summary only.

        # Recurrent state provides continuity but is not enqueued.
        if h_prev is None:
            h_prev = Z.new_zeros(B, d)
        h_w = self.gru(s_w, h_prev)                      # [B,d]

        # The queueable memory token encodes only this window.
        m_w = s_w + self.mem_res_scale * self.mem_res(s_w)  # [B,d]

        return h_w, m_w

class TemporalAttnLayer(nn.Module):
    """Apply one per-part temporal-attention layer with optional history."""
    def __init__(self, opt,trajcond_mode=None):
        super().__init__()
        self.P, self.d, self.h = opt.P, opt.d_model, opt.n_heads
        d,ffn_mult,dropout,g_idx = opt.d_model, opt.ffn_mult, opt.dropout, opt.g_idx
        ffn_mode = opt.ffn_mode
        ff_type = opt.ff_type
        norm = opt.norm
        self.dh = opt.d_model // opt.n_heads
        self.use_group = opt.use_group
        self.trajcond_mode = trajcond_mode
        if self.use_group:
            if trajcond_mode == 'exgroup':
                self.P +=1  # Reserve an additional trajectory group.
                if g_idx is not None:
                    G = max(g_idx) + 1
                    g_idx = torch.cat([g_idx, torch.tensor([G], device=g_idx.device)])  # Keep trajectory parameters separate.
            self.g_idx = torch.arange(0, self.P) if g_idx is None else g_idx
            self.qkv = GroupwiseLinear( d, 3*d, g_idx=self.g_idx, bias=True)
            self.out = GroupwiseLinear( d, d, g_idx=self.g_idx, bias=True)
        else:
            self.qkv = nn.Linear(d, 3*d, bias=True)
            self.out = nn.Linear(d, d, bias=True)
            ffn_mode = "shared"
            self.g_idx = None
        # Norm / FFN
        self.norm1 = NormDict[norm](d)
        self.norm2 = NormDict[norm](d)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)
        self.ffn = make_ffn(d, mode=ffn_mode, g_idx=self.g_idx,
                            dropout=dropout, mult=ffn_mult, ff_type=ff_type)

        self.hisproj_all = nn.Linear(d, d)
        self.hisproj_near = nn.Linear(d, d)  

        

    def _apply_rotary(self, x, cos, sin):
        # x: [B*P, n_heads, T, head_dim]; cos/sin: [B, T, rotary_dim]

        rotary_dim = cos.shape[-1]
        xr, xnr = x[..., :rotary_dim], x[..., rotary_dim:]
        cos = cos.unsqueeze(1)  # [B*P, 1, T, rotary_dim] after tile
        sin = sin.unsqueeze(1)
        xr_1, xr_2 = xr[..., ::2], xr[..., 1::2]
        x_rot = torch.stack([-xr_2, xr_1], dim=-1).reshape_as(xr)
        xr = xr * cos + x_rot * sin
        return torch.cat([xr, xnr], dim=-1)
    
    def forward(self, z, cos_sin, attn_bias=None, time_pad_mask=None, history=None):
        """Attend from current frames to current plus two history tokens.

        Args:
            z: Floating-point current features ``[B, T, P, d_model]``.
            cos_sin: Precomputed RoPE factors ``[2, B, T, rotary_dim]``.
            attn_bias: Optional boolean-compatible key mask ``[B, T, P]``.
            time_pad_mask: Optional padding mask ``[B, T]``; ``True`` is padding.
            history: Optional far/near history ``[B, 2, P, d_model]``.

        Returns:
            Updated current-frame features ``[B, T, P, d_model]``. History is
            available as keys/values but is not returned as a query output.
        """
        # External-group mode requires history to carry the extra trajectory part.
        B, T, P, d = z.shape

        if history is not None:
            history[0] = self.hisproj_all(history[0])    # Far-memory token.
            history[1] = self.hisproj_near(history[1])   # Near-memory token.
            x = torch.cat([z,history], dim=1)          # [B,T+2,P,d]
            R = T + 2
            if time_pad_mask is not None:
                hpm = torch.zeros(B, 2, dtype=torch.bool, device=x.device)  # History is always valid.
                time_pad_mask = torch.cat([hpm, time_pad_mask], dim=1)      # [B,T+2]
        else:
            R = T
            x = z
        h = self.norm1(x)  # [B,T+2,P,d]
        # QKV
        qkv = self.qkv(h).reshape(B, R, P, 3, d)
        q, k, v = qkv[..., 0, :], qkv[..., 1, :], qkv[..., 2, :]

        # -> [B*P,h,T,dh]
        def split(t): return t.view(B, R, P, self.h, self.dh).permute(0, 2, 3, 1, 4).reshape(B*P, self.h, R, self.dh)
        qh, kh, vh = map(split, (q, k, v))

        # RoPE
        cos, sin = cos_sin[0], cos_sin[1]  # [B, T, rotary_dim]
        cos = cos.repeat_interleave(P, dim=0)  # [B*P, T, rotary_dim]
        sin = sin.repeat_interleave(P, dim=0)  # [B*P, T, rotary_dim]
        qh = self._apply_rotary(qh[...,:T,:], cos, sin)
        kh[...,:T,:] = self._apply_rotary(kh[...,:T,:], cos, sin)

        scores = (qh @ kh.transpose(-2, -1)) / math.sqrt(self.dh)  # [B*P,h,T,R]
        mask = torch.zeros(B, P, R, device=x.device).bool()  # Start with no blocked keys.
        if time_pad_mask is not None:
            kpm = time_pad_mask.unsqueeze(1).repeat(1, P, 1)  # [B,P,R]
            mask = mask | kpm  # [B,P,R]
        if self.trajcond_mode == 'exgroup':
            if R != T:
                mask[:, -1, :-2] = True  # The trajectory group cannot read history.
        if attn_bias is not None:
            attn_bias = torch.cat([attn_bias, torch.zeros(B,2,P, device=x.device)], dim=1) if R!=T else attn_bias  # [B,P,R]
            kbias = attn_bias.permute(0, 2, 1).bool()     # [B,P,R]
            mask = mask | kbias
        mask = mask.reshape(B*P, R)  # [B*P,R]
        scores = scores.masked_fill(mask[:, None, None, :],torch.finfo(scores.dtype).min)    
        attn = scores.softmax(-1)
        y = (attn @ vh).transpose(1, 2).contiguous().view(B, T, P, d)  # [B,R,P,d]
        if time_pad_mask is not None:
            qpm = time_pad_mask[:,:T].repeat_interleave(P, dim=0).view(B, P, T)  # [B,P,R]
            y = y.masked_fill(qpm.permute(0, 2, 1).unsqueeze(-1), 0.0)

        # Output projection and residual path.
        z = z + self.drop1(self.out(y))
        z = z + self.drop2(self.ffn(self.norm2(z)))

        return z.view(B, T, P, d)

class TemporalAttn(nn.Module):
    """Stack temporal-attention layers that reuse the same RoPE factors."""
    def __init__(self, opt,trajcond_mode=None, layernum=1):
        super().__init__()
        self.layernum = layernum
        self.layers = nn.ModuleList([
            TemporalAttnLayer(opt,trajcond_mode=trajcond_mode)
            for _ in range(layernum)
        ])

    def forward(self, x, cos_sin, time_pad_mask=None, history=None, attn_bias=None):

        # Every layer reuses the same positions, masks, and history.
        for layer in self.layers:
            x = layer(x, cos_sin=cos_sin, attn_bias=attn_bias, time_pad_mask=time_pad_mask, history=history)

        return x

# Apply temporal attention per part, then spatial attention per frame.
class STSelfAtten(nn.Module):
    def __init__(self, opt,trajcond_mode=None):  # exgroup adds one trajectory part.
        super().__init__()
        dropout,ffn_mult,n_heads,d = opt.dropout, opt.ffn_mult, opt.n_heads, opt.d_model
        self.trajcond_mode,self.P = trajcond_mode, opt.P
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=n_heads,
            dim_feedforward=ffn_mult*d,
            dropout=dropout,
            activation="gelu",
            batch_first=True
        )

        self.temporal_attn = TemporalAttn(opt,trajcond_mode=trajcond_mode, layernum=opt.temporal_layernum)
        self.spatial_attn = nn.TransformerEncoder(decoder_layer, opt.spatial_layernum)

        #self.adanorm = AdaNorm(d_model=d*self.P, kind=opt.normkind, scale=opt.normscale)
        self.adanorm = AdaNorm_cond(d_model=d,P=self.P, kind=opt.normkind, scale=opt.normscale)
        if self.trajcond_mode == 'exgroup':
            self.spa_pe = JointEmbeddingPE(jnum = self.P+1, d=d)
        else:
            self.spa_pe = JointEmbeddingPE(jnum = self.P, d=d)
            if self.trajcond_mode == 'rootfuse':
                self.rootfuse = nn.Linear(2*d, d)

        self.his_pe = nn.Parameter(torch.zeros(2,self.P,d))  # Far/near memory identity.
        


    def forward(self, xin, timecond, cos_sin, g_traj=None, history=None,
                 attn_bias=None, time_pad_mask=None,h_cond=None,traj_repl_mask=None):
        """Fuse diffusion, trajectory, and history in space and time.

        Args:
            xin: Part features ``[B, T, P, d_model]``.
            timecond: Diffusion-timestep embedding ``[B, d_model]``.
            cos_sin: RoPE factors ``[2, B, T, rotary_dim]``.
            g_traj: Optional trajectory features ``[B, T, d_model]``.
            history: Optional far/near memory ``[B, 2, P, d_model]``.
            attn_bias: Optional temporal key mask ``[B, T, P]``.
            time_pad_mask: Optional padding mask ``[B, T]``.
            h_cond: Optional per-part adaptive-normalization condition.
            traj_repl_mask: Optional sample mask hiding the external trajectory
                token from itself in ``"exgroup"`` mode.

        Returns:
            Updated features ``[B, T, P, d_model]``; any temporary trajectory
            group is removed before return.
        """
        B,T,P,d = xin.shape
        x = xin
        x = self.adanorm(x, timecond,h_cond)
        if history is not None:
            assert history.shape == (B,2, P, d)
            history = history + self.his_pe.unsqueeze(0).expand(B, -1, -1, -1)  # [B,2,P,d]
        # Fuse trajectory features into root or expose them as a separate group.
        G = P
        if self.trajcond_mode != None:
            if g_traj is None:
                zero_traj = torch.zeros(B*T, 1, d, device=x.device)  # Neutral absent trajectory.
                g_traj = zero_traj           
            if self.trajcond_mode == 'exgroup':
                g_traj_exp = g_traj.view(B,T,1,-1)              # [B,T,1,D]
                x = torch.cat([x,g_traj_exp], dim=2)  # [B,T, P+1, d]
                # Add a zero history slot for the temporary trajectory group.
                if history is not None :
                    history = torch.cat([history, torch.zeros(B,2,1,d, device=x.device)], dim=2) if history is not None else None
                G = P + 1
                spmask = torch.zeros(B,T, G,device=x.device).bool()  # No spatial key blocked by default.
                if traj_repl_mask is not None:
                    spmask[traj_repl_mask,:,-1] = True  # Replaced samples hide the trajectory key.
                spmask = spmask.reshape(B*T, G)  # [B*G,G]
            elif self.trajcond_mode == 'rootfuse':
                g_traj_exp = g_traj.view(B,T,-1)              # [B,T,1,D]
                x[:,:,-1,:] = self.rootfuse(torch.cat([x[:,:,-1,:], g_traj_exp], dim=-1)) # [B,T,P, d]
        x = self.temporal_attn(x, cos_sin=cos_sin, history=history, time_pad_mask=time_pad_mask, attn_bias=attn_bias)
        x = x.view(B*T, G, d)
        x = self.spa_pe(x)
        x = self.spatial_attn(x, src_key_padding_mask=spmask if self.trajcond_mode=='exgroup' else None)
        x = x[:,:P,:].view(B, T, P, d)
        return x
    

class MHACrossAtten(nn.Module):
    """Cross-attend motion-part queries to text or aligned condition tokens."""

    def __init__(self, opt,cond_dim, residual = True, winmode = False, winsize = 4):
        super().__init__()
        dropout,ffn_mult,n_heads,self.d = opt.dropout, opt.ffn_mult, opt.n_heads, opt.d_model
        self.residual = residual
        self.winmode = winmode
        self.winsize = winsize
        self.textproj = nn.Linear(cond_dim, self.d)
        self.partin_proj = GroupwiseLinear(self.d, self.d, g_idx=opt.g_idx)
        self.mha = nn.MultiheadAttention(self.d, n_heads, dropout=dropout, batch_first=True)
        self.partout_proj = GroupwiseLinear(self.d, self.d, g_idx=opt.g_idx)
        self.ln1 = nn.LayerNorm(self.d)
        self.ln2 = nn.LayerNorm(self.d)
        self.drop = nn.Dropout(dropout)
        self.ffn  = FF_dict['ffn'](self.d, ffn_mult, dropout)
        self.t_adanorm = AdaNorm(d_model=self.d, kind='rms', scale=0.1)
        self.attn_gate = nn.Parameter(torch.zeros(self.d))  # per-channel
    def cross_attention(self, x, H_cond, key_padding=None):
        B, T, P, D = x.shape
        assert D == self.d and H_cond.size(-1) == D
        q = self.partin_proj(x,[0,P])  # [B, T,P, D]
        q = q.reshape(B, T*P, D)  # [B, T*P, D]
        k = H_cond                   # [B, L, D]
        # Pre-normalized cross-attention residual.
        qn = self.ln1(q)
        attn_out, _ = self.mha(qn, k, k, key_padding_mask=key_padding, need_weights=False)
        attn_out = self.partout_proj(attn_out.reshape(B, T, P, D), [0, P])  # [B,T,P,D]
        scale = 1.0 + 0.5 * torch.tanh(self.attn_gate)  # ∈ (0.5, 1.5)
        x = x + self.drop(attn_out)*scale.reshape(1,1, 1, -1)
        # Pre-normalized feed-forward residual.
        fn = self.ln2(x)
        x = x + self.ffn(fn)
        y = x.contiguous()   # [B,T,P,D]
        return y
    def forward(self, x, H_cond, t_cond=None, time_pad_mask = None,key_padding = None) :
        """Condition motion-part features with global or windowed attention.

        Args:
            x: Floating-point motion features ``[B, T, P, d_model]``.
            H_cond: Condition features ``[B, L, cond_dim]``; in window mode the
                implementation expects ``[B, T, P, d_model]`` after projection.
            t_cond: Optional diffusion condition ``[B, d_model]``.
            time_pad_mask: Optional motion padding mask ``[B, T]``.
            key_padding: Optional condition padding mask ``[B, L]`` where
                ``True`` denotes padding.

        Returns:
            Conditioned motion features ``[B, T, P, d_model]`` with padded
            motion frames zeroed when ``time_pad_mask`` is supplied.
        """
        B, T, P, D = x.shape
        x = self.t_adanorm(x, t_cond) 
        H_cond = self.textproj(H_cond)  # [B, L, d]
        if self.winmode:
            assert H_cond.shape == (B, T, P, D)
            for t in range(T):
                start = max(0, t - self.winsize)
                end = min(T, t + self.winsize + 1)
                win_key_mask = key_padding[:, start:end] if key_padding is not None else None
                win_key_mask = win_key_mask.repeat_interleave(P, dim=1) if win_key_mask is not None else None # [B, (end-start)*P]
                x[:, t:t+1, :, :] = self.cross_attention(x[:, t:t+1, :, :], H_cond[:, start:end, :, :].reshape(B, (end-start)*P, D), key_padding=win_key_mask)
            y = x
        else:
            y = self.cross_attention(x, H_cond, key_padding=key_padding)

        if time_pad_mask is not None:
            y = y.masked_fill(time_pad_mask[:, :, None, None], 0.0)
        return y
# Grouped features are flattened for temporal attention with 2-D positions.
