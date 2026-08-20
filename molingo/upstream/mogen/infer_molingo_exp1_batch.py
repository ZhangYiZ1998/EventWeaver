"""Batch inference: MoLingo gen model -> event test-set rotroot135 NPZ (exp1).

Reads event test split meta (keys, captions, lengths) from the event latent
cache and generates rotroot135 sequences for each event.  Each repeat becomes
a separate run_XX/results_rotroot135.npz so the eval script (_iter_run_npzs)
can average over runs.

Usage:
  # fullseq model on event test set (3 runs):
  python mogen/infer_molingo_exp1_batch.py --model fullseq --repeat 3

  # event model (no subject prepend, use event-trained ckpt):
  python mogen/infer_molingo_exp1_batch.py --model event --repeat 3

NPZ key  = event cache key  (verb|name|start|end)
NPZ val  = float32 (T, 135) rotroot135

Output tree:
  {out_root}/{model}_exp1_seed{seed}/run_00/results_rotroot135.npz
  {out_root}/{model}_exp1_seed{seed}/run_01/results_rotroot135.npz
  ...
"""
import sys
import argparse
import json
from pathlib import Path

import numpy as np
import torch

# ── path setup ────────────────────────────────────────────────────────────────
REPO      = Path(__file__).resolve().parent.parent          # MoLingo_repo/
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
CKPT_DIR   = REPO / "mogen/checkpoints/ms"
VAE_CKPT   = CKPT_DIR / "vae_custom138_l2_2_32_1024_d3_kl_1e-05_cos_0.0/model/net_best_fid.ckpt"
GEN_CKPTS  = {
    "fullseq": CKPT_DIR / "molingo_fullseq_large_vae_custom138_136d/model/best.pth",
    "event":   CKPT_DIR / "molingo_event_large_vae_custom138_136d/model/best.pth",
}
EVENT_CACHE_DIR = DATASETS / "animation/newproj/motion_event_cache_raw30_v3"
LATENT_CACHE_DIR = CKPT_DIR / "latent_cache_event_raw30_v3"
OUT_ROOT    = REPO.parent.parent / "motionlab/vis/molingo_exp1"

MODEL_SIZE  = "large"
VAE_EMBED   = 32
TOKEN_SIZE  = 150
DS_RATE     = 2
MAX_FRAMES  = TOKEN_SIZE * DS_RATE   # 300
STD_FACTOR  = 1.0

# Subject noun-phrases that count as "already has a subject" (anywhere in text)
_SUBJECT_CONTAINS = (
    "a person", "the person", "a man", "the man", "a woman", "the woman",
    "a human", "the human", "a figure", "the figure", "someone", "somebody",
)
# Pronoun subjects that only count when text STARTS with them
_SUBJECT_STARTS = ("he ", "she ", "they ", "it ", "this person", "person ")


def _maybe_prepend_subject(text: str, subject: str) -> str:
    """Prepend subject to bare verb-phrase event text (e.g. 'punches with right fist')."""
    t = str(text).strip()
    if not t:
        return t
    low = t.lower()
    if any(s in low for s in _SUBJECT_CONTAINS):
        return t
    if any(low.startswith(s) for s in _SUBJECT_STARTS):
        return t
    return f"{subject} {t}"


def load_gen_model(model_type: str, device: torch.device):
    ckpt_path = GEN_CKPTS[model_type]
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Gen ckpt not found: {ckpt_path}")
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
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=False)
    ema_sd = ckpt["model_ema"]
    cur_sd = model.state_dict()
    for name in cur_sd:
        if name in ema_sd:
            cur_sd[name] = ema_sd[name]
    model.load_state_dict(cur_sd, strict=False)
    model.eval()
    print(f"[gen] {model_type} model loaded from epoch {ckpt['epoch']}, EMA active")
    return model


def load_test_meta(split: str = "test"):
    """Load event keys, captions, lengths from latent cache meta."""
    meta_path = LATENT_CACHE_DIR / f"{split}_meta.json"
    with open(meta_path) as f:
        meta = json.load(f)
    # event meta uses "keys" field (fullseq meta uses "names")
    keys = meta.get("keys") or meta.get("names")
    captions = meta["captions"]    # list of local_text strings
    lengths = meta["lengths"]      # list of int (frame counts)
    assert len(keys) == len(captions) == len(lengths), "meta length mismatch"
    return keys, captions, lengths


@torch.no_grad()
def run_one_pass(model, pipeline, keys, texts, lengths, batch_size, cfg, steps, device):
    """Generate rotroot135 for all events in one pass. Returns {key: (T,135)}."""
    results = {}
    N = len(keys)
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        batch_keys = keys[start:end]
        batch_texts = texts[start:end]
        batch_lengths = lengths[start:end]

        # align each length to ds_rate multiple, clamp to [ds_rate*4, MAX_FRAMES]
        m_lens_list = []
        for L in batch_lengths:
            L = int(L)
            L = (L // DS_RATE) * DS_RATE
            L = max(L, DS_RATE * 4)
            L = min(L, MAX_FRAMES)
            m_lens_list.append(L)

        m_lens = torch.tensor(m_lens_list, device=device)
        tokens = model.sample_tokens(
            bsz=len(batch_keys),
            m_lens=m_lens,
            cfg=cfg,
            cfg_schedule="constant",
            labels=batch_texts,
            temperature=1.0,
            device=device,
            acc_ratio=1,
        )  # (B, TOKEN_SIZE, VAE_EMBED)

        # batch VAE decode in one call, then serial root predictor (unbatched interface)
        with torch.no_grad():
            feat136_batch = pipeline.vae.decode(
                tokens.to(pipeline.device) / pipeline.std_factor
            )  # (B, T_dec, 136)

        for i, (key, nf) in enumerate(zip(batch_keys, m_lens_list)):
            arr = pipeline.features136_to_rotroot135(feat136_batch[i], m_length=nf)
            results[key] = arr

        done = end
        if done % (batch_size * 10) == 0 or done == N:
            print(f"  {done}/{N} events done")

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",      choices=["fullseq", "event"], default="fullseq",
                    help="which gen model to use")
    ap.add_argument("--split",      default="test")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--cfg",        type=float, default=4.0)
    ap.add_argument("--steps",      type=int,   default=32)
    ap.add_argument("--repeat",     type=int,   default=3,
                    help="number of independent runs (each -> run_XX/results_rotroot135.npz)")
    ap.add_argument("--start_run",  type=int,   default=0,
                    help="first run index (skip already-generated run_00..start_run-1)")
    ap.add_argument("--seed",       type=int,   default=42)
    ap.add_argument("--out_root",   default="",
                    help="output root dir; default: MotionLab/vis/molingo_exp1")
    ap.add_argument("--prepend_subject", default="a person",
                    help="subject to prepend to bare verb-phrase captions; "
                         "pass '' to disable (for event model)")
    ap.add_argument("--cpu",        action="store_true")
    args = ap.parse_args()

    # event model was trained on bare verb-phrase local_text -> no subject prepend by default
    if args.model == "event" and args.prepend_subject == "a person":
        args.prepend_subject = ""   # override default for event model

    fixseed(args.seed)
    device = torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[exp1_batch] model={args.model} split={args.split} repeat={args.repeat} device={device}")

    # ── load meta ─────────────────────────────────────────────────────────────
    keys, captions, lengths = load_test_meta(args.split)
    print(f"[exp1_batch] {len(keys)} events from {args.split} split")

    # apply subject prepend (fullseq: yes, event: no)
    if args.prepend_subject:
        texts = [_maybe_prepend_subject(c, args.prepend_subject) for c in captions]
        n_prepended = sum(1 for c, t in zip(captions, texts) if t != c)
        print(f"[exp1_batch] subject prepended to {n_prepended}/{len(texts)} texts")
    else:
        texts = list(captions)
        print("[exp1_batch] no subject prepend (event model mode)")

    # ── load models ───────────────────────────────────────────────────────────
    pipeline = MolingoDecodePipeline(
        device=str(device),
        vae_ckpt=str(VAE_CKPT),
        latent=VAE_EMBED, down_t=1, width=1024,
        std_factor=STD_FACTOR,
    )
    model = load_gen_model(args.model, device)

    # ── output dir ────────────────────────────────────────────────────────────
    out_root = Path(args.out_root) if args.out_root else OUT_ROOT
    tag = f"{args.model}_exp1_seed{args.seed}"
    run_root = out_root / tag
    run_root.mkdir(parents=True, exist_ok=True)
    print(f"[exp1_batch] outputs -> {run_root}/run_XX/results_rotroot135.npz")

    # ── generate repeat runs ──────────────────────────────────────────────────
    for r in range(args.start_run, args.repeat):
        seed_r = args.seed + r * 1000
        fixseed(seed_r)
        print(f"\n[exp1_batch] === run {r:02d}/{args.repeat-1} (seed={seed_r}) ===")
        results = run_one_pass(
            model, pipeline, keys, texts, lengths,
            batch_size=args.batch_size, cfg=args.cfg, steps=args.steps, device=device,
        )
        run_dir = run_root / f"run_{r:02d}"
        run_dir.mkdir(exist_ok=True)
        out_npz = run_dir / "results_rotroot135.npz"
        np.savez(out_npz, **{k: v.astype(np.float32) for k, v in results.items()})
        # event138_eval_pkg/scripts/eval_runs.py requires a summary.json (with a split field) in every run_dir
        (run_dir / "summary.json").write_text(json.dumps({"split": args.split}))
        print(f"[exp1_batch] run {r:02d}: {len(results)} events -> {out_npz}")

    print(f"\n[exp1_batch] done. {args.repeat} runs saved under {run_root}")


if __name__ == "__main__":
    main()
