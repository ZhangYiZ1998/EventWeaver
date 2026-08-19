"""
Masked-Autoregressive generation branch from MARDM (Meng et al., CVPR 2025,
arXiv:2411.16575). Ported from
https://github.com/neu-vi/MARDM/blob/main/models/MARDM.py.

Deviation from upstream: the original ``MARDM`` class owns a frozen OpenAI
CLIP model internally (``load_and_freeze_clip`` / ``encode_text``) and
branches on ``cond_mode in {text, action, uncond}``. We drop all of that:
this project already has a shared, HuggingFace-based text encoder
(``rfmotion.models.architectures.rfmotion_clip.RFMotionTextEncoder``, CLIP
ViT-L/14, 768-dim pooled output) used by the ①event-baseline/③fullseq models,
and the convention for adding a model here is that it consumes our batch dict
directly. So ``MARDMGenerator`` here always
expects a precomputed pooled text-condition tensor ``cond: (B, text_dim)``
supplied by the caller (the Lightning modeltype class), not raw text and not
an internal CLIP. This also means the null/unconditional branch used by
classifier-free guidance is just ``mask_cond`` zeroing that same tensor, same
as upstream.

Everything else (masked autoregressive training schedule, MAR transformer
block, forward_with_CFG, generate/edit sampling loops) is functionally
identical to upstream.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .diffmlps import DiffMLPs_models
from .mar_utils import lengths_to_mask, uniform, get_mask_subset_prob, cosine_schedule, eval_decorator


def modulate_here(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class InputProcess(nn.Module):
    def __init__(self, input_feats, latent_dim):
        super().__init__()
        self.input_feats = input_feats
        self.latent_dim = latent_dim
        self.poseEmbedding = nn.Linear(self.input_feats, self.latent_dim)

    def forward(self, x):
        x = x.permute((1, 0, 2))
        x = self.poseEmbedding(x)
        return x


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)  # (max_len, 1, d_model)

        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.shape[0], :]
        return self.dropout(x)


class Attention(nn.Module):
    def __init__(self, embed_dim=512, n_head=8, drop_out_rate=0.2):
        super().__init__()
        assert embed_dim % 8 == 0
        self.key = nn.Linear(embed_dim, embed_dim)
        self.query = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)

        self.attn_drop = nn.Dropout(drop_out_rate)
        self.resid_drop = nn.Dropout(drop_out_rate)

        self.proj = nn.Linear(embed_dim, embed_dim)
        self.n_head = n_head

    def forward(self, x, mask):
        B, T, C = x.size()

        k = self.key(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = self.query(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = self.value(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        if mask is not None:
            mask = mask[:, None, None, :]
            att = att.masked_fill(mask != 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        y = self.resid_drop(self.proj(y))
        return y


class MARTransBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_size=1024, drop_out=0.2):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads, drop_out_rate=drop_out)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_size),
            approx_gelu(),
            nn.Dropout(0),
            nn.Linear(mlp_size, hidden_size),
            nn.Dropout(0),
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c, padding_mask=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate_here(self.norm1(x), shift_msa, scale_msa), mask=padding_mask)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate_here(self.norm2(x), shift_mlp, scale_mlp))
        return x


class MARDMGenerator(nn.Module):
    """Masked-autoregressive transformer + per-token diffusion heads.

    Operates purely on AE latents (ae_dim-channel tokens); knows nothing
    about the raw 138D motion representation or how text is encoded.
    """

    def __init__(self, ae_dim, text_dim=768, latent_dim=256, ff_size=1024, num_layers=8,
                 num_heads=4, dropout=0.2, diffmlps_batch_mul=4, diffmlps_model='SiT-M',
                 cond_drop_prob=0.1):
        super().__init__()

        self.ae_dim = ae_dim
        self.latent_dim = latent_dim
        self.text_dim = text_dim
        self.dropout = dropout
        self.cond_drop_prob = cond_drop_prob

        self.input_process = InputProcess(self.ae_dim, self.latent_dim)
        self.position_enc = PositionalEncoding(self.latent_dim, self.dropout)

        self.MARTransformer = nn.ModuleList([
            MARTransBlock(self.latent_dim, num_heads, mlp_size=ff_size, drop_out=self.dropout)
            for _ in range(num_layers)
        ])

        self.cond_emb = nn.Linear(self.text_dim, self.latent_dim)
        self.mask_latent = nn.Parameter(torch.zeros(1, 1, self.ae_dim))

        self.apply(self.__init_weights)
        for block in self.MARTransformer:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        self.DiffMLPs = DiffMLPs_models[diffmlps_model](target_channels=self.ae_dim, z_channels=self.latent_dim)
        self.diffmlps_batch_mul = diffmlps_batch_mul

    def __init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            if module.bias is not None:
                nn.init.zeros_(module.bias)
            if module.weight is not None:
                nn.init.ones_(module.weight)

    def mask_cond(self, cond, force_mask=False):
        bs, d = cond.shape
        if force_mask:
            return torch.zeros_like(cond)
        elif self.training and self.cond_drop_prob > 0.:
            mask = torch.bernoulli(torch.ones(bs, device=cond.device) * self.cond_drop_prob).view(bs, 1)
            return cond * (1. - mask)
        else:
            return cond

    def forward(self, latents, cond, padding_mask, force_mask=False, mask=None):
        cond = self.mask_cond(cond, force_mask=force_mask)
        x = self.input_process(latents)
        cond = self.cond_emb(cond)
        x = self.position_enc(x)
        x = x.permute(1, 0, 2)
        if mask is not None:
            # hard pseudo reorder; with bidirectional attention this is a
            # no-op on the result, kept for parity with upstream.
            sort_indices = torch.argsort(mask.to(torch.float), dim=1)
            x = torch.gather(x, dim=1, index=sort_indices.unsqueeze(-1).expand(-1, -1, x.size(-1)))
            inverse_indices = torch.argsort(sort_indices, dim=1)
            padding_mask = torch.gather(padding_mask, dim=1, index=sort_indices)

        for block in self.MARTransformer:
            x = block(x, cond, padding_mask)
        if mask is not None:
            x = torch.gather(x, dim=1, index=inverse_indices.unsqueeze(-1).expand(-1, -1, x.size(-1)))
        return x

    def forward_loss(self, latents, cond_vector, m_lens):
        """latents: (B, ae_dim, L) as returned by AE.encode(); cond_vector: (B, text_dim)."""
        latents = latents.permute(0, 2, 1)
        b, l, d = latents.shape
        device = latents.device

        non_pad_mask = lengths_to_mask(m_lens, l)
        latents = torch.where(non_pad_mask.unsqueeze(-1), latents, torch.zeros_like(latents))

        target = latents.clone().detach()
        input = latents.clone()

        rand_time = uniform((b,), device=device)
        rand_mask_probs = cosine_schedule(rand_time)
        num_masked = (l * rand_mask_probs).round().clamp(min=1)
        batch_randperm = torch.rand((b, l), device=device).argsort(dim=-1)
        mask = batch_randperm < num_masked.unsqueeze(-1)
        mask &= non_pad_mask
        mask_rlatents = get_mask_subset_prob(mask, 0.1)
        rand_latents = torch.randn_like(input)
        input = torch.where(mask_rlatents.unsqueeze(-1), rand_latents, input)
        mask_mlatents = get_mask_subset_prob(mask & ~mask_rlatents, 0.88)
        input = torch.where(mask_mlatents.unsqueeze(-1), self.mask_latent.repeat(b, l, 1), input)

        z = self.forward(input, cond_vector, ~non_pad_mask, force_mask=False)
        target = target.reshape(b * l, -1).repeat(self.diffmlps_batch_mul, 1)
        z = z.reshape(b * l, -1).repeat(self.diffmlps_batch_mul, 1)
        mask_flat = mask.reshape(b * l).repeat(self.diffmlps_batch_mul)
        target = target[mask_flat]
        z = z[mask_flat]
        loss = self.DiffMLPs(z=z, target=target)

        return loss

    def forward_with_CFG(self, latents, cond_vector, padding_mask, cfg=3, mask=None, force_mask=False,
                          hard_pseudo_reorder=False):
        reorder_mask = mask.clone() if hard_pseudo_reorder else None
        if force_mask:
            return self.forward(latents, cond_vector, padding_mask, force_mask=True, mask=reorder_mask)

        logits = self.forward(latents, cond_vector, padding_mask, mask=reorder_mask)
        if cfg != 1:
            aux_logits = self.forward(latents, cond_vector, padding_mask, force_mask=True, mask=reorder_mask)
            mixed_logits = torch.cat([logits, aux_logits], dim=0)
        else:
            mixed_logits = logits
        b, l, d = mixed_logits.size()
        if mask is not None:
            mask2 = torch.cat([mask, mask], dim=0).reshape(b * l)
            mixed_logits = (mixed_logits.reshape(b * l, d))[mask2]
        else:
            mixed_logits = mixed_logits.reshape(b * l, d)
        output = self.DiffMLPs.sample(mixed_logits, 1, cfg)
        if cfg != 1:
            scaled_logits, _ = output.chunk(2, dim=0)
        else:
            scaled_logits = output
        if mask is not None:
            latents = latents.reshape(b // 2 * l, self.ae_dim)
            latents[mask.reshape(b // 2 * l)] = scaled_logits
            scaled_logits = latents.reshape(b // 2, l, self.ae_dim)

        return scaled_logits

    @torch.no_grad()
    @eval_decorator
    def generate(self, cond_vector, m_lens, timesteps: int, cond_scale: float, force_mask=False,
                 hard_pseudo_reorder=False, given_latents=None, given_mask=None):
        """cond_vector: (B, text_dim), NOT pre-doubled -- forward_with_CFG
        internally runs one conditional and one force_mask=True
        (unconditional) pass over the same batch and concatenates them along
        dim 0 for CFG mixing.

        given_latents/given_mask: optional inpainting-clamp for edit experiments
        (EXP4), ported from MoLingo's sample_tokens_with_clamping (same overall
        masked-generation paradigm, see project memory
        project_mardm_migration_status.md 2026-07-27 EXP4 design note).
          given_mask:    (B, l) bool, True = clamp this token position to
                          given_latents (GT context), False = free generation.
          given_latents: (B, l, ae_dim) float, the GT latent value at clamped
                          positions (ignored elsewhere).
        Given positions are seeded with given_latents instead of mask_latent,
        ranked last in masked_rand_schedule so they are never selected for
        masking, explicitly excluded from is_mask every step as a second
        safeguard, and clamped back to given_latents after every step (belt
        and suspenders against any drift/leakage into the free-generation
        region -- matches MoLingo's own implementation exactly)."""
        device = next(self.parameters()).device
        l = int(max(m_lens).item()) if torch.is_tensor(m_lens) else int(max(m_lens))
        b = len(m_lens)

        padding_mask = ~lengths_to_mask(m_lens, l)

        latents = torch.where(padding_mask.unsqueeze(-1), torch.zeros(b, l, self.ae_dim, device=device),
                               self.mask_latent.repeat(b, l, 1))
        masked_rand_schedule = torch.where(padding_mask, 1e5, torch.rand_like(padding_mask, dtype=torch.float))

        gm = gt = None
        if given_mask is not None and given_latents is not None:
            gm = given_mask.to(device=device, dtype=torch.bool)
            gt = given_latents.to(device=device, dtype=latents.dtype)
            latents = torch.where(gm.unsqueeze(-1), gt, latents)
            masked_rand_schedule = masked_rand_schedule.masked_fill(gm, 1e5)

        for timestep, steps_until_x0 in zip(torch.linspace(0, 1, timesteps, device=device), reversed(range(timesteps))):
            rand_mask_prob = cosine_schedule(timestep)
            num_masked = torch.round(rand_mask_prob * m_lens).clamp(min=1)
            sorted_indices = masked_rand_schedule.argsort(dim=1)
            ranks = sorted_indices.argsort(dim=1)
            is_mask = (ranks < num_masked.unsqueeze(-1))
            if gm is not None:
                is_mask = is_mask & ~gm

            latents = torch.where(is_mask.unsqueeze(-1), self.mask_latent.repeat(b, l, 1), latents)
            logits = self.forward_with_CFG(latents, cond_vector=cond_vector, padding_mask=padding_mask,
                                            cfg=cond_scale, mask=is_mask, force_mask=force_mask,
                                            hard_pseudo_reorder=hard_pseudo_reorder)
            latents = torch.where(is_mask.unsqueeze(-1), logits, latents)

            if gm is not None:
                latents = torch.where(gm.unsqueeze(-1), gt, latents)

            masked_rand_schedule = masked_rand_schedule.masked_fill(~is_mask, 1e5)

        latents = torch.where(padding_mask.unsqueeze(-1), torch.zeros_like(latents), latents)
        return latents.permute(0, 2, 1)
