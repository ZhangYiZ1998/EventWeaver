"""Batch inference: MoLingo fullseq model -> exp3 parallel event generation.

Exp3 produces two sets:
  A. The 18 official pairs (15 from val, plus test entries with source_line_idx == 0, x3)
       text  = parallel_caption; length = the GT motion's frame count
       output NPZ key = "{motion_id}::txt00"  val = (T, 135) rotroot135
       -> mol_fs_exp3_18pairs_seed300_run{NN}.npz

  B. 20 hand-picked demo pairs (the same data as gen_custom_parallel_demo.py)
       text  = fullseq_text (the combined parallel text); length = 150 frames (fixed)
       output NPZ key = "{pair_id}::txt00"   val = (150, 135) rotroot135
       -> mol_fs_exp3_demo20_seed300_run{NN}.npz

Both NPZs are generated in one run from the same seed, so the two are directly comparable.
"""
import sys
import argparse
import json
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

# ── constants ─────────────────────────────────────────────────────────────────
CKPT_DIR   = REPO / "mogen/checkpoints/ms"
GEN_CKPT   = CKPT_DIR / "molingo_fullseq_large_vae_custom138_136d/model/best.pth"
VAE_CKPT   = CKPT_DIR / "vae_custom138_l2_2_32_1024_d3_kl_1e-05_cos_0.0/model/net_best_fid.ckpt"
MOTION_DIR = DATASETS / "HumanML3D/single_motionnew"
SUBLIB     = DATASETS / "thesis/parallel_eval_sublibrary_raw30v3.json"
OUT_DIR    = MOTIONLAB / "vis/molingo_exp3"

MODEL_SIZE = "large"
VAE_EMBED  = 32
TOKEN_SIZE = 150
DS_RATE    = 2
MAX_FRAMES = TOKEN_SIZE * DS_RATE   # 300
STD_FACTOR = 1.0

# -- the 20 hand-picked demo pairs (same source as gen_custom_parallel_demo.py) ----
# (pair_id, lower_verb, lower_text, upper_verb, upper_text, fullseq_text, num_frames)
CUSTOM_PAIRS = [
    ("01_walk_wave",    "walk",    "a person walks forward",
     "wave",    "a person waves their right hand",
     "a person walks forward while waving their right hand",                        150),
    ("02_run_raise",    "run",     "a person runs forward",
     "raise",   "a person raises both arms",
     "a person runs forward while raising both arms",                               150),
    ("03_jog_swing",    "jog",     "a person jogs",
     "swing",   "a person swings their arms",
     "a person jogs while swinging their arms",                                     150),
    ("04_walk_throw",   "walk",    "a person walks forward",
     "throw",   "a person throws something with their right hand",
     "a person walks forward while throwing something with their right hand",        150),
    ("05_squat_raise",  "squat",   "a person squats down",
     "raise",   "a person raises both hands above their head",
     "a person squats down while raising both hands above their head",              150),
    ("06_kick_raise",   "kick",    "a person kicks with their right leg",
     "raise",   "a person raises their left arm",
     "a person kicks with their right leg while raising their left arm",            150),
    ("07_walk_clap",    "walk",    "a person walks forward",
     "clap",    "a person claps their hands",
     "a person walks forward while clapping their hands",                           150),
    ("08_walk_punch",   "walk",    "a person walks forward",
     "punch",   "a person punches with their right hand",
     "a person walks forward while punching with their right hand",                 150),
    ("09_stand_wave",   "stand",   "a person stands",
     "wave",    "a person waves their right arm",
     "a person stands while waving their right arm",                               150),
    ("10_walk_lift",    "walk",    "a person walks forward",
     "lift",    "a person lifts their right arm",
     "a person walks forward while lifting their right arm",                        150),
    ("11_hop_wave",     "hop",     "a person hops",
     "wave",    "a person waves their right hand",
     "a person hops while waving their right hand",                                150),
    ("12_walk_reach",   "walk",    "a person walks forward",
     "reach",   "a person reaches forward with their right hand",
     "a person walks forward while reaching forward with their right hand",         150),
    ("13_stand_point",  "stand",   "a person stands still",
     "point",   "a person points with their right hand",
     "a person stands still while pointing with their right hand",                 150),
    ("14_shuffle_raise","shuffle", "a person shuffles forward",
     "raise",   "a person raises their right arm",
     "a person shuffles forward while raising their right arm",                    150),
    ("15_squat_reach",  "squat",   "a person squats down",
     "reach",   "a person reaches out with both hands",
     "a person squats down while reaching out with both hands",                    150),
    ("16_walk_stretch", "walk",    "a person walks forward",
     "stretch", "a person stretches their left arm",
     "a person walks forward while stretching their left arm",                     150),
    ("17_step_wave",    "step",    "a person steps forward",
     "wave",    "a person waves their left hand",
     "a person steps forward while waving their left hand",                        150),
    ("18_crouch_reach", "crouch",  "a person crouches down",
     "reach",   "a person reaches out with their right hand",
     "a person crouches down while reaching out with their right hand",            150),
    ("19_run_wave",     "run",     "a person runs forward",
     "wave",    "a person waves their right arm",
     "a person runs forward while waving their right arm",                         150),
    ("20_stand_grab",   "stand",   "a person stands",
     "grab",    "a person grabs something with their right hand",
     "a person stands while grabbing something with their right hand",             150),
]


def load_formal_18pairs() -> list[dict]:
    data = json.loads(SUBLIB.read_text())
    pairs = [
        p for p in data["pairs"]
        if p["split"] == "val"
        or (p["split"] == "test" and p.get("source_line_idx", 999) == 0)
    ]
    assert len(pairs) == 18, f"Expected 18 formal pairs, got {len(pairs)}"
    return pairs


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
    print(f"[exp3] gen model loaded from epoch {ckpt['epoch']}, EMA active")
    return model


@torch.no_grad()
def generate_batch(model, pipeline, texts: list[str], lengths: list[int],
                   cfg: float, device: torch.device) -> list[np.ndarray]:
    """Generate one batch, return list of (T, 135) rotroot135 arrays."""
    m_lens_list = []
    for T in lengths:
        L = (T // DS_RATE) * DS_RATE
        L = max(L, DS_RATE * 4)
        L = min(L, MAX_FRAMES)
        m_lens_list.append(L)

    m_lens = torch.tensor(m_lens_list, device=device)
    tokens = model.sample_tokens(
        bsz=len(texts),
        m_lens=m_lens,
        cfg=cfg,
        cfg_schedule="constant",
        labels=texts,
        temperature=1.0,
        device=device,
        acc_ratio=1,
    )
    feat136_batch = pipeline.vae.decode(
        tokens.to(pipeline.device) / pipeline.std_factor
    )
    results = []
    for i in range(len(texts)):
        arr = pipeline.features136_to_rotroot135(feat136_batch[i], m_length=m_lens_list[i])
        results.append(arr)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch_size", type=int, default=20,
                    help="batch size (20 = process all 20 custom pairs at once)")
    ap.add_argument("--cfg",        type=float, default=4.0)
    ap.add_argument("--steps",      type=int, default=32)
    ap.add_argument("--repeat",     type=int, default=20)
    ap.add_argument("--start_run",  type=int, default=0)
    ap.add_argument("--seed",       type=int, default=300)
    ap.add_argument("--out_dir",    default="")
    ap.add_argument("--cpu",        action="store_true")
    args = ap.parse_args()

    fixseed(args.seed)
    device = torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[exp3_parallel] repeat={args.repeat} start_run={args.start_run} device={device}")

    formal_pairs = load_formal_18pairs()
    print(f"[exp3_parallel] 18 formal pairs loaded")
    print(f"[exp3_parallel] 20 custom demo pairs loaded from CUSTOM_PAIRS")

    pipeline = MolingoDecodePipeline(
        device=str(device),
        vae_ckpt=str(VAE_CKPT),
        latent=VAE_EMBED, down_t=1, width=1024,
        std_factor=STD_FACTOR,
    )
    model = load_gen_model(device)

    out_dir = Path(args.out_dir) if args.out_dir else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    for r in range(args.start_run, args.repeat):
        seed_r = args.seed + r * 1000
        fixseed(seed_r)
        print(f"\n[exp3_parallel] === run {r:02d} (seed={seed_r}) ===")

        # ── Part A: 18 formal pairs ───────────────────────────────────────────
        texts_18    = [p["parallel_caption"] for p in formal_pairs]
        lengths_18  = []
        for p in formal_pairs:
            mpath = MOTION_DIR / f"{p['motion_id']}.npy"
            T = int(np.load(mpath, mmap_mode="r").shape[0]) if mpath.exists() else MAX_FRAMES
            lengths_18.append(T)

        results_18 = {}
        for start in range(0, len(texts_18), args.batch_size):
            end = min(start + args.batch_size, len(texts_18))
            arrs = generate_batch(model, pipeline,
                                  texts_18[start:end], lengths_18[start:end],
                                  args.cfg, device)
            for i, p in enumerate(formal_pairs[start:end]):
                results_18[f"{p['motion_id']}::txt00"] = arrs[i].astype(np.float32)

        out_18 = out_dir / f"mol_fs_exp3_18pairs_seed{args.seed}_run{r:02d}.npz"
        np.savez(out_18, **results_18)
        print(f"  18-pairs -> {out_18.name}  ({len(results_18)} motions)")

        # ── Part B: 20 custom demo pairs ──────────────────────────────────────
        texts_20   = [cp[5] for cp in CUSTOM_PAIRS]   # fullseq_text
        lengths_20 = [cp[6] for cp in CUSTOM_PAIRS]   # num_frames (all 150)

        results_20 = {}
        for start in range(0, len(texts_20), args.batch_size):
            end = min(start + args.batch_size, len(texts_20))
            arrs = generate_batch(model, pipeline,
                                  texts_20[start:end], lengths_20[start:end],
                                  args.cfg, device)
            for i, cp in enumerate(CUSTOM_PAIRS[start:end]):
                results_20[f"{cp[0]}::txt00"] = arrs[i].astype(np.float32)

        out_20 = out_dir / f"mol_fs_exp3_demo20_seed{args.seed}_run{r:02d}.npz"
        np.savez(out_20, **results_20)
        print(f"  demo20   -> {out_20.name}  ({len(results_20)} motions)")

    print(f"\n[exp3_parallel] done. {args.repeat - args.start_run} runs saved to {out_dir}")


if __name__ == "__main__":
    main()
