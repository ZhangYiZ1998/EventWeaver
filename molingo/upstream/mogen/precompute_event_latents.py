"""Precompute VAE latents for clean event clips (raw30_v3 cache).

For each event entry in the clean event cache:
  1. Load full motion from single_motionnew/<name>.npy  (T, 52, 16)
  2. Crop the event segment [seg_start : seg_end]
  3. align_start: yaw-align the crop so frame-0 faces +Z, XZ origin zeroed
  4. motion16_to_136 -> (T_event, 136) feature
  5. normalise with 136-D mean/std
  6. Pad / trim to TOKEN_SIZE * DS_RATE frames
  7. VAE encode -> (mu, std)  shape (TOKEN_SIZE, LATENT_DIM)

Output per split:
  latent_cache_event_raw30_v3/{split}_latents.npy   (N, TOKEN_SIZE, 2*LATENT_DIM)
  latent_cache_event_raw30_v3/{split}_meta.json
    keys   : list[str]   -- event key  "verb|name|start|end"
    captions: list[str]  -- event.local_text  (condition text for generation)
    lengths : list[int]  -- actual event frame count (before padding)
    token_size, ds_rate, latent_dim, max_len
"""

import sys
import os
import json
import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# ── workspace paths ──────────────────────────────────────────────────────────
REPO_DIR      = Path(__file__).resolve().parent.parent   # molingo/upstream/
# The WS default is anchored dynamically two levels above REPO_DIR (the repository
# root) rather than hardcoding an absolute path from the machine it was developed on.
WS            = os.environ.get("CUSTOM138_WS", str(REPO_DIR.parent.parent))
MOTIONLAB_DIR = Path(WS) / "motionlab"
DATASETS_DIR  = Path(WS) / "datasets"

for p in [str(REPO_DIR), str(MOTIONLAB_DIR), str(DATASETS_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from mogen.models.vae.vae import VAE                                   # noqa
from mogen.data.custom138_dataset import (                             # noqa
    motion16_to_136, load_custom138_mean_std_136, KEEP_IDX,
)

# align_start lives in MotionLab's rfmotion; import after sys.path setup
from rfmotion.data.Custom138 import _maybe_align_motion_crop           # noqa

# ── constants ────────────────────────────────────────────────────────────────
EVENT_CACHE_DIR = DATASETS_DIR / "animation/newproj/motion_event_cache_raw30_v3"
MOTION16_DIR    = DATASETS_DIR / "HumanML3D/single_motionnew"
VAE_CKPT        = (REPO_DIR / "mogen/checkpoints/ms"
                   / "vae_custom138_l2_2_32_1024_d3_kl_1e-05_cos_0.0/model/net_best_fid.ckpt")

TOKEN_SIZE  = 150   # max tokens per clip (same as fullseq)
DS_RATE     = 2     # VAE temporal down-sample (down_t=1 -> stride 2)
LATENT_DIM  = 32    # vae output_emb_width
MAX_FRAMES  = TOKEN_SIZE * DS_RATE   # 300
STD_FACTOR  = 1.0


# ── dataset ──────────────────────────────────────────────────────────────────

class EventClipDataset(Dataset):
    """Loads event clips from the clean cache, align_start, returns normalised 136D."""

    def __init__(self, split: str, mean136: np.ndarray, std136: np.ndarray,
                 min_frames: int = 4):
        cache_path = EVENT_CACHE_DIR / f"motion_event_cache_{split}.json"
        with open(cache_path) as f:
            raw = json.load(f)
        items = raw["items"]

        self.mean = mean136.astype(np.float32)  # (136,)
        self.std  = std136.astype(np.float32)

        self.keys     = []
        self.captions = []
        self.frames   = []   # actual event length in frames
        self.motions  = []   # normalised (TOKEN_SIZE*DS_RATE, 136) float32

        skipped = 0
        for ekey, entry in tqdm(items.items(), desc=f"event-preprocess[{split}]"):
            name       = entry["name"]
            seg_start, seg_end = entry["seg"]
            local_text = entry["event"].get("local_text", entry.get("caption", ""))

            mpath = MOTION16_DIR / f"{name}.npy"
            if not mpath.exists():
                skipped += 1
                continue

            m16 = np.load(str(mpath))           # (T_full, 52, 16)
            T_full = m16.shape[0]
            s = max(0, int(seg_start))
            e = min(T_full, int(seg_end))
            if e - s < min_frames:
                skipped += 1
                continue

            crop = m16[s:e, :22, :16].copy()    # (T_event, 22, 16)

            # align_start: yaw-align frame-0, zero XZ origin
            crop = _maybe_align_motion_crop(crop, align_start_enabled=True)

            feat = motion16_to_136(crop)         # (T_event, 136)
            T_event = feat.shape[0]

            feat_norm = (feat - self.mean) / self.std  # z-normalise

            # pad to MAX_FRAMES (trim if somehow > MAX_FRAMES)
            T_clip = min(T_event, MAX_FRAMES)
            feat_norm = feat_norm[:T_clip]
            if T_clip < MAX_FRAMES:
                pad = np.zeros((MAX_FRAMES - T_clip, 136), dtype=np.float32)
                feat_norm = np.concatenate([feat_norm, pad], axis=0)

            self.keys.append(ekey)
            self.captions.append(local_text)
            self.frames.append(T_clip)
            self.motions.append(feat_norm.astype(np.float32))

        print(f"[EventClipDataset:{split}] loaded={len(self.keys)} skipped={skipped}")

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        return torch.from_numpy(self.motions[i])   # (MAX_FRAMES, 136)


# ── VAE encode ───────────────────────────────────────────────────────────────

def load_vae(device):
    vae = VAE(input_width=136, output_emb_width=LATENT_DIM, down_t=1, stride_t=2,
              width=1024, depth=3, dilation_growth_rate=3, activation="silu",
              norm=None, pad_mode="zero", ae=False).to(device).eval()
    ckpt = torch.load(str(VAE_CKPT), map_location="cpu")
    vae.load_state_dict(ckpt["state_dict"])
    print(f"[vae] loaded from {VAE_CKPT}")
    return vae


@torch.no_grad()
def encode_split(ds: EventClipDataset, vae, device, batch_size: int = 64):
    """Encode all clips -> (N, TOKEN_SIZE, 2*LATENT_DIM) float32."""
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=4, pin_memory=True, drop_last=False)
    all_latents = []
    for batch in tqdm(loader, desc="encode"):
        feats = batch.to(device)              # (B, MAX_FRAMES, 136)
        # VAE encode: returns (z_sample, Normal(mu, std))
        _, dist = vae.encode(feats)           # dist.loc=mu, dist.scale=std
        mu  = dist.loc                        # (B, TOKEN_SIZE, LATENT_DIM)
        std = dist.scale
        lat = torch.cat([mu, std], dim=-1)    # (B, TOKEN_SIZE, 2*LATENT_DIM)
        all_latents.append(lat.cpu().float().numpy())
    return np.concatenate(all_latents, axis=0)   # (N, TOKEN_SIZE, 2*LATENT_DIM)


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--out_dir",
                    default=str(REPO_DIR / "mogen/checkpoints/ms/latent_cache_event_raw30_v3"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[precompute_event_latents] device={device} out_dir={out_dir}")

    mean136, std136 = load_custom138_mean_std_136()
    vae = load_vae(device)

    for split in args.splits.split(","):
        split = split.strip()
        print(f"\n=== split: {split} ===")

        ds = EventClipDataset(split, mean136, std136)
        if len(ds) == 0:
            print(f"[warn] split={split} has 0 events, skip")
            continue

        latents = encode_split(ds, vae, device, batch_size=args.batch_size)
        assert latents.shape == (len(ds), TOKEN_SIZE, 2 * LATENT_DIM), latents.shape

        lat_path  = out_dir / f"{split}_latents.npy"
        meta_path = out_dir / f"{split}_meta.json"

        np.save(str(lat_path), latents)

        meta = {
            "keys":       ds.keys,
            "captions":   ds.captions,
            "lengths":    ds.frames,
            "token_size": TOKEN_SIZE,
            "ds_rate":    DS_RATE,
            "latent_dim": LATENT_DIM,
            "max_len":    MAX_FRAMES,
            "std_factor": STD_FACTOR,
        }
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

        print(f"[{split}] saved {len(ds)} events -> {lat_path}")
        print(f"  latents shape: {latents.shape}")
        print(f"  mu mean={latents[:,:,:LATENT_DIM].mean():.4f}  "
              f"std mean={latents[:,:,LATENT_DIM:].mean():.4f}")
        print(f"  frame lengths: min={min(ds.frames)} max={max(ds.frames)} "
              f"mean={np.mean(ds.frames):.1f}")

    print("\n[done]")


if __name__ == "__main__":
    main()
