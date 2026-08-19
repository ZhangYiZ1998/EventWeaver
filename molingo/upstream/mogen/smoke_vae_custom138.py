"""Shape/logic smoke for the custom138 universal VAE (136D, feat-only).
Run from repo root:  python mogen/smoke_vae_custom138.py
No wandb / no T5 / no DDP. Validates dims + data path + loss finiteness.
"""
import sys
sys.path.append('.')
from types import SimpleNamespace

import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from mogen.models.vae.vae import VAE
from mogen.data.custom138_dataset import (
    Custom138VAEDataset, eval_vae_feat_recon, motion16_to_136,
    load_custom138_mean_std_136, KEEP_IDX, DIM_136, MOTION16_DIR,
)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"device={device}  DIM_136={DIM_136}  KEEP_IDX[:5]={KEEP_IDX[:5]} ... tail={KEEP_IDX[-4:]}")

# --- 1. VAE shape contract: (B,300,136) -> latent (B,150,32) -> (B,300,136) ----
down_t, ds, latent = 1, 2, 32
vae = VAE(input_width=DIM_136, output_emb_width=latent, down_t=down_t, stride_t=2,
          width=1024, depth=3, dilation_growth_rate=3, activation='silu', norm=None,
          pad_mode='zero', ae=False).to(device)
x = torch.randn(2, 300, DIM_136, device=device)
feats_rst, z, dist = vae(x)
print(f"[VAE] in {tuple(x.shape)} -> latent {tuple(z.shape)} -> recon {tuple(feats_rst.shape)}")
assert z.shape == (2, 300 // ds, latent), z.shape
assert feats_rst.shape == x.shape, feats_rst.shape

# feat-only loss = smooth_l1 feat recon + KL (matches sae_trainer with ratios=0)
import torch.nn.functional as F
rec = F.smooth_l1_loss(feats_rst, x)
dist_ref = torch.distributions.Normal(torch.zeros_like(dist.loc), torch.ones_like(dist.scale))
kl = torch.distributions.kl_divergence(dist, dist_ref).mean()
loss = rec + 1e-5 * kl
print(f"[loss] feat_recon={rec.item():.4f}  kl={kl.item():.4f}  total={loss.item():.4f}  finite={torch.isfinite(loss).item()}")
assert torch.isfinite(loss)

# --- 2. Mean/Std slice + motion16->136 on a real file ---------------------------
mean, std = load_custom138_mean_std_136()
print(f"[stats] mean136 {mean.shape}  std136 {std.shape}  std_min={std.min():.4g}")
assert mean.shape == (136,) and std.shape == (136,)
m16 = np.load(os.path.join(MOTION16_DIR, '000273.npy'))
f136 = motion16_to_136(m16)
print(f"[feat] motion16 {m16.shape} -> 136D {f136.shape}")
assert f136.shape == (m16.shape[0], 136)

# --- 3. Real dataset + collate + eval_vae_feat_recon ----------------------------
opt = SimpleNamespace(max_motion_length=300, unit_length=ds)
ds_val = Custom138VAEDataset(opt, split='val')
print(f"[dataset] val size={len(ds_val)}")
caption, motion, t5, has_babel, mlen = ds_val[0]
print(f"[item] motion {tuple(motion.shape)}  t5 {tuple(t5.shape)}  has_babel={has_babel}  mlen={mlen}  cap='{caption[:40]}'")
assert motion.shape == (300, 136)

loader = DataLoader(ds_val, batch_size=4, shuffle=False, drop_last=True, num_workers=0)
batch = next(iter(loader))
cap_b, mot_b, t5_b, hb_b, ml_b = batch
print(f"[batch] motion {tuple(mot_b.shape)}  has_babel.any={bool(hb_b.any())}  lengths={ml_b.tolist()}")
assert mot_b.shape == (4, 300, 136)
assert not bool(hb_b.any()), "has_babel must be all-False for VAE feat-only"

m, fdummy = eval_vae_feat_recon(loader, vae, ae=False, device=device)
print(f"[eval_vae_feat_recon] recon-metric={m:.4f} (finite={np.isfinite(m)})")
assert np.isfinite(m)

print("\nSMOKE OK ✅  VAE(136) + custom138 data + feat-only loss + eval all consistent.")
