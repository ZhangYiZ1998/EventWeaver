"""MoLingo fullseq generation -> joints -> npz.

Usage:
  python mogen/generate_molingo.py \
      --texts "a person walks forward#4" "a person sits down#3" \
      --out /path/to/out.npz \
      [--cfg 4.0] [--steps 32] [--repeat 3] [--acc 1]

Text format:  "<description>#<seconds>"  (seconds optional, default=5s)
Each text is sampled --repeat times; keys in npz = "<text_idx>_r<repeat>".
"""
import sys
import copy
import argparse
import math
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent          # MoLingo_repo/
MOTIONLAB = REPO.parent.parent / "motionlab"
MOTIONLAB_ADAPTERS = REPO.parent.parent / "molingo/motionlab_adapters"  # molingo_decode_pipeline.py (this paper's own code, kept separate from upstream)

for p in (str(REPO), str(MOTIONLAB), str(MOTIONLAB_ADAPTERS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import mogen.models.molingo.molingo as molingo_models
from mogen.utils.fixseed import fixseed
from molingo_decode_pipeline import MolingoDecodePipeline, save_joints_npz

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


# ── paths ──────────────────────────────────────────────────────────────────
CKPT_DIR     = REPO / "mogen/checkpoints/ms"
GEN_CKPT     = CKPT_DIR / "molingo_fullseq_large_vae_custom138_136d/model/best.pth"
VAE_CKPT     = CKPT_DIR / "vae_custom138_l2_2_32_1024_d3_kl_1e-05_cos_0.0/model/net_best_fid.ckpt"
MEAN136_PATH = REPO.parent.parent / "motionlab/datasets/custom138/Mean136.npy"
STD136_PATH  = REPO.parent.parent / "motionlab/datasets/custom138/Std136.npy"

# generation hyper-params (match training)
MODEL_SIZE   = "large"
VAE_EMBED    = 32
TOKEN_SIZE   = 150   # max tokens per sequence
DS_RATE      = 2     # VAE temporal down-sample
STD_FACTOR   = 1.0
MAX_FRAMES   = TOKEN_SIZE * DS_RATE   # 300 frames = 10 s @ 30 fps
FPS          = 30


def load_gen_model(device):
    partial_molingo = getattr(molingo_models, f"molingo_{MODEL_SIZE}")()
    model = partial_molingo(
        vae_embed_dim=VAE_EMBED,
        token_size=TOKEN_SIZE,
        unit_length=DS_RATE,
        sample_steps=32,
        t5_max_len=64,
        adapter_layers=6,
        label_drop_prob=0.0,   # eval: no drop
        ae=False,
    )
    model.to(device)

    ckpt = torch.load(GEN_CKPT, map_location="cpu")
    # best.pth = save_model_simplified: keys = model, model_ema, epoch
    # model/model_ema have t5_model.* stripped; reload with strict=False
    # (T5 is rebuilt by __init__ from pretrained)
    model.load_state_dict(ckpt["model"], strict=False)

    # overwrite with EMA weights for best quality
    ema_sd = ckpt["model_ema"]
    cur_sd = model.state_dict()
    for name in cur_sd:
        if name in ema_sd:
            cur_sd[name] = ema_sd[name]
    model.load_state_dict(cur_sd, strict=False)
    model.eval()
    print(f"[gen] loaded from epoch {ckpt['epoch']}, EMA weights active")
    return model


def parse_texts(raw):
    """'text#seconds' -> (text, n_frames).  seconds defaults to 5."""
    texts, frames = [], []
    for t in raw:
        parts = t.rsplit("#", 1)
        desc = parts[0].strip()
        secs = float(parts[1].strip()) if len(parts) == 2 else 5.0
        n = int(min(round(secs * FPS), MAX_FRAMES))
        n = (n // DS_RATE) * DS_RATE   # must be multiple of ds_rate
        n = max(n, DS_RATE * 4)        # at least 4 tokens
        texts.append(desc)
        frames.append(n)
    return texts, frames


@torch.no_grad()
def generate(model, pipeline, texts, frames, cfg, steps, acc, repeat, device):
    results = {}
    bsz = len(texts)
    m_lens = torch.tensor(frames, device=device)

    for r in range(repeat):
        print(f"  repeat {r+1}/{repeat} ...")
        tokens = model.sample_tokens(
            bsz=bsz, m_lens=m_lens,
            cfg=cfg, cfg_schedule="constant",
            labels=texts, temperature=1.0,
            device=device, acc_ratio=acc,
        )
        # tokens: (B, TOKEN_SIZE, VAE_EMBED)
        for i, (text, nf) in enumerate(zip(texts, frames)):
            tok_i = tokens[i:i+1]                          # (1, 150, 32)
            joints = pipeline.latents_to_joints(tok_i)    # (T, 22, 3)  (T <= 300)
            joints = joints[:nf]                           # trim to requested length
            key = f"{i:02d}_r{r}__{text[:40].replace(' ','_')}"
            results[key] = joints
            print(f"    [{key}] joints {joints.shape}, root drift "
                  f"{np.linalg.norm(joints[-1,0]-joints[0,0]):.3f}m")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", nargs="+",
                    default=["a person walks forward slowly#4",
                             "a person raises both arms#3",
                             "a person sits down#3",
                             "a person jumps in place#2",
                             "a person waves with the right hand#3"])
    ap.add_argument("--out", default=str(REPO.parent.parent / "motionlab/vis/molingo_gen.npz"))
    ap.add_argument("--cfg",    type=float, default=4.0)
    ap.add_argument("--steps",  type=int,   default=32)
    ap.add_argument("--acc",    type=int,   default=1)
    ap.add_argument("--repeat", type=int,   default=2)
    ap.add_argument("--seed",   type=int,   default=42)
    ap.add_argument("--cpu",    action="store_true")
    args = ap.parse_args()

    fixseed(args.seed)
    device = "cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[generate_molingo] device={device}")

    # VAE via decode pipeline (loads VAE weights)
    pipeline = MolingoDecodePipeline(
        device=device,
        vae_ckpt=str(VAE_CKPT),
        latent=VAE_EMBED, down_t=1, width=1024,
        std_factor=STD_FACTOR,
    )

    model = load_gen_model(device)

    texts, frames = parse_texts(args.texts)
    print(f"[generate_molingo] {len(texts)} prompts, {args.repeat} repeats each")
    for t, f in zip(texts, frames):
        print(f"  '{t}'  ->  {f} frames ({f/FPS:.1f}s)")

    results = generate(model, pipeline, texts, frames,
                       cfg=args.cfg, steps=args.steps,
                       acc=args.acc, repeat=args.repeat, device=device)

    out = save_joints_npz(results, args.out)
    print(f"[done] saved {len(results)} clips -> {out}")
    print(f"  keys: {list(results.keys())}")


if __name__ == "__main__":
    main()
