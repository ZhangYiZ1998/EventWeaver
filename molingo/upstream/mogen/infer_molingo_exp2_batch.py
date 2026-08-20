"""Batch inference: MoLingo fullseq model -> test-split direct generation (exp2).

Exp2 = direct long-text generation: given the full-sequence text of each test motion,
generate the corresponding motion sequence with the fullseq MoLingo model.
Exactly mirrors fullseq training condition (zero-span captions, full length).

Each repeat produces one NPZ + one sidecar JSON (same name, .json extension)
so eval_judge_longseq_randomtext_test20.py can glob them:
  {out_dir}/mol_fullseq_exp2_seed{seed}_run{NN}.npz
  {out_dir}/mol_fullseq_exp2_seed{seed}_run{NN}.json

NPZ key   = "{name}::txt00"   e.g. "000002::txt00"
NPZ value = float32 (T, 135) rotroot135

Usage:
  python mogen/infer_molingo_exp2_batch.py [--repeat 3] [--batch_size 32]
"""
import sys
import argparse
import json
import random
import codecs as cs
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

# ── path setup ────────────────────────────────────────────────────────────────
REPO      = Path(__file__).resolve().parent.parent
MOTIONLAB = REPO.parent.parent / "motionlab"
MOTIONLAB_ADAPTERS = REPO.parent.parent / "molingo/motionlab_adapters"  # molingo_decode_pipeline.py (this paper's own code, kept separate from upstream)
DATASETS  = REPO.parent.parent / "datasets"

for p in (str(REPO), str(MOTIONLAB), str(MOTIONLAB_ADAPTERS), str(DATASETS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import mogen.models.molingo.molingo as molingo_models
from mogen.utils.fixseed import fixseed
from molingo_decode_pipeline import MolingoDecodePipeline

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# ── fixed constants ────────────────────────────────────────────────────────────
CKPT_DIR      = REPO / "mogen/checkpoints/ms"
GEN_CKPT      = CKPT_DIR / "molingo_fullseq_large_vae_custom138_136d/model/best.pth"
VAE_CKPT      = CKPT_DIR / "vae_custom138_l2_2_32_1024_d3_kl_1e-05_cos_0.0/model/net_best_fid.ckpt"
SPLIT_DIR     = DATASETS / "HumanML3D/split"
MOTION_DIR    = DATASETS / "HumanML3D/single_motionnew"
TEXT_DIR      = DATASETS / "HumanML3D/texts"
OUT_DIR       = MOTIONLAB / "vis/molingo_exp2"

MODEL_SIZE    = "large"
VAE_EMBED     = 32
TOKEN_SIZE    = 150
DS_RATE       = 2
MAX_FRAMES    = TOKEN_SIZE * DS_RATE   # 300
STD_FACTOR    = 1.0


def _load_zero_span_captions(name: str):
    """Load HumanML3D zero-span captions (f_tag==to_tag==0) for a motion."""
    path = TEXT_DIR / f"{name}.txt"
    caps_zero, caps_all = [], []
    if not path.exists():
        return []
    with cs.open(str(path), "r") as f:
        for line in f.readlines():
            parts = line.strip().split("#")
            if len(parts) < 4:
                continue
            cap = parts[0].strip()
            if not cap:
                continue
            caps_all.append(cap)
            try:
                f_tag = float(parts[2]); to_tag = float(parts[3])
            except ValueError:
                f_tag = to_tag = 0.0
            if (f_tag == 0.0 or np.isnan(f_tag)) and (to_tag == 0.0 or np.isnan(to_tag)):
                caps_zero.append(cap)
    return caps_zero if caps_zero else caps_all


def load_test_split(split: str = "test", min_len: int = 8, rng_seed: int = 42):
    """Load test split: [(name, text, n_frames), ...]."""
    split_path = SPLIT_DIR / f"{split}.txt"
    with open(split_path) as f:
        names = [l.strip() for l in f if l.strip()]

    rng = random.Random(rng_seed)
    items = []
    skipped = 0
    for name in names:
        mpath = MOTION_DIR / f"{name}.npy"
        if not mpath.exists():
            skipped += 1
            continue
        T = int(np.load(mpath, mmap_mode="r").shape[0])
        if T < min_len:
            skipped += 1
            continue
        caps = _load_zero_span_captions(name)
        if not caps:
            caps = ["a person moves."]
        text = rng.choice(caps)
        items.append((name, text, T))

    print(f"[exp2] {split} split: {len(items)} motions loaded, {skipped} skipped")
    return items


def load_gen_model(device: torch.device):
    if not GEN_CKPT.exists():
        raise FileNotFoundError(f"Gen ckpt not found: {GEN_CKPT}")
    partial_molingo = getattr(molingo_models, f"molingo_{MODEL_SIZE}")()
    model = partial_molingo(
        vae_embed_dim=VAE_EMBED,
        token_size=TOKEN_SIZE,
        unit_length=DS_RATE,
        sample_steps=32,
        t5_max_len=64,
        adapter_layers=6,
        label_drop_prob=0.0,
        ae=False,
    )
    model.to(device)
    ckpt = torch.load(GEN_CKPT, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=False)
    ema_sd = ckpt["model_ema"]
    cur_sd = model.state_dict()
    for name in cur_sd:
        if name in ema_sd:
            cur_sd[name] = ema_sd[name]
    model.load_state_dict(cur_sd, strict=False)
    model.eval()
    print(f"[exp2] gen model loaded from epoch {ckpt['epoch']}, EMA active")
    return model


@torch.no_grad()
def run_one_pass(model, pipeline, items, batch_size, cfg, device, run_id, seed):
    """Generate rotroot135 for all test items. Returns {npz_key: (T,135)}, meta_samples."""
    results = {}
    meta_samples = {}
    N = len(items)

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        batch = items[start:end]
        batch_names = [x[0] for x in batch]
        batch_texts = [x[1] for x in batch]
        batch_lengths = [x[2] for x in batch]

        m_lens_list = []
        for L in batch_lengths:
            L = (L // DS_RATE) * DS_RATE
            L = max(L, DS_RATE * 4)
            L = min(L, MAX_FRAMES)
            m_lens_list.append(L)

        m_lens = torch.tensor(m_lens_list, device=device)
        tokens = model.sample_tokens(
            bsz=len(batch),
            m_lens=m_lens,
            cfg=cfg,
            cfg_schedule="constant",
            labels=batch_texts,
            temperature=1.0,
            device=device,
            acc_ratio=1,
        )  # (B, TOKEN_SIZE, VAE_EMBED)

        # batch VAE decode, then serial root predictor
        with torch.no_grad():
            feat136_batch = pipeline.vae.decode(
                tokens.to(pipeline.device) / pipeline.std_factor
            )  # (B, T_dec, 136)

        for i, (name, text, orig_len) in enumerate(batch):
            nf = m_lens_list[i]
            arr = pipeline.features136_to_rotroot135(feat136_batch[i], m_length=nf)
            npz_key = f"{name}::txt00"
            results[npz_key] = arr
            meta_samples[npz_key] = {
                "name": name,
                "text": text,
                "length": int(arr.shape[0]),
                "orig_length": int(orig_len),
                "run_id": run_id,
                "seed": seed,
            }

        done = end
        if done % (batch_size * 10) == 0 or done == N:
            print(f"  {done}/{N} motions done")

    return results, meta_samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split",      default="test")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--cfg",        type=float, default=4.0)
    ap.add_argument("--steps",      type=int,   default=32)
    ap.add_argument("--repeat",     type=int,   default=3)
    ap.add_argument("--start_run",  type=int,   default=0)
    ap.add_argument("--seed",       type=int,   default=42)
    ap.add_argument("--out_dir",    default="",
                    help="output directory; default: MotionLab/vis/molingo_exp2")
    ap.add_argument("--cpu",        action="store_true")
    args = ap.parse_args()

    fixseed(args.seed)
    device = torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[exp2_batch] split={args.split} repeat={args.repeat} device={device}")

    # ── load test data ─────────────────────────────────────────────────────────
    # Use fixed seed for text selection so all runs pick the same text per motion
    items = load_test_split(args.split, rng_seed=args.seed)

    # ── load models ────────────────────────────────────────────────────────────
    pipeline = MolingoDecodePipeline(
        device=str(device),
        vae_ckpt=str(VAE_CKPT),
        latent=VAE_EMBED, down_t=1, width=1024,
        std_factor=STD_FACTOR,
    )
    model = load_gen_model(device)

    # ── output dir ─────────────────────────────────────────────────────────────
    out_dir = Path(args.out_dir) if args.out_dir else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    stem_prefix = f"mol_fullseq_exp2_seed{args.seed}"
    print(f"[exp2_batch] outputs -> {out_dir}/{stem_prefix}_run*.{{npz,json}}")

    # ── generate repeat runs ───────────────────────────────────────────────────
    for r in range(args.start_run, args.repeat):
        seed_r = args.seed + r * 1000
        fixseed(seed_r)
        print(f"\n[exp2_batch] === run {r:02d}/{args.repeat-1} (seed={seed_r}) ===")
        results, meta_samples = run_one_pass(
            model, pipeline, items,
            batch_size=args.batch_size, cfg=args.cfg, device=device,
            run_id=r, seed=seed_r,
        )

        stem = f"{stem_prefix}_run{r:02d}"
        out_npz = out_dir / f"{stem}.npz"
        out_json = out_dir / f"{stem}.json"

        np.savez(out_npz, **{k: v.astype(np.float32) for k, v in results.items()})

        sidecar = {
            "metadata": {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "model": "molingo_fullseq_large",
                "checkpoint": str(GEN_CKPT),
                "num_samples": len(results),
                "run_id": r,
                "seed": seed_r,
            },
            "samples": meta_samples,
        }
        out_json.write_text(json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8")

        print(f"[exp2_batch] run {r:02d}: {len(results)} motions -> {out_npz}")

    print(f"\n[exp2_batch] done. {args.repeat} runs saved under {out_dir}")


if __name__ == "__main__":
    main()
