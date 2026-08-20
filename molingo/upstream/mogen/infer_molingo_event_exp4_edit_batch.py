"""Batch inference: MoLingo EVENT model -> edit experiment (exp4) rotroot135 NPZ.

Edit task: replace event-A (verb_a, seg_a) in a GT sequence with a new event-B
(verb_b, seg_b) by inpainting the B slot while clamping short GT boundary
context on the side(s) that exist.

Background
----------
MoLingo fullseq exp4 (infer_molingo_exp4_edit_batch.py) clamps the *entire*
pre/post GT span in one 150-token window and conditions on the full
reconstructed caption -- valid there because fullseq was trained on long
sequences with long captions.

The EVENT model was only ever trained on short verb-phrase local_text clips
(same constraint documented for exp2's chain script,
infer_molingo_event_exp2_chain_batch.py), so long incidental context is out
of its training distribution. This script reuses exp2's validated adaptation
instead: short local_text conditioning + a short OVERLAP_TOK-token boundary
clamp (~0.13s) on whichever side(s) actually have context (per-pair
has_pre/has_post from edit_pairs_v5.json), rather than clamping the whole
GT pre/post span.

Inpainting mechanism (token-space clamping, same primitive as fullseq exp4
and exp2's chain, molingo.py:sample_tokens_with_clamping):
  - short GT boundary clip (near seg_a) -> VAE encode -> boundary tokens
  - given_token_mask: True=short pre/post boundary tokens, False=edit-B slot
  - sample_tokens_with_clamping enforces GT tokens at given positions every step

Output: {out_dir}/edit_ec_event_run{NN}.npz
NPZ key = "{src_motion_id}|{slot_idx}|{verb_a}|{verb_b}"   (matches eval_edit_results.py)
NPZ val = float32 (B_len, 135) rotroot135 of the generated B region

Usage:
  python mogen/infer_molingo_event_exp4_edit_batch.py --repeat 10
"""
from __future__ import annotations

import argparse
import json
import sys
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
from mogen.data.custom138_dataset import KEEP_IDX          # 138D -> 136D index map
from molingo_decode_pipeline import MolingoDecodePipeline

# GT motion loading (same helper used by infer_molingo_exp4_edit_batch.py)
from rfmotion.data.Custom138 import _motion16_to_138        # (T,22,16) -> (T,138)

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# ── constants ─────────────────────────────────────────────────────────────────
CKPT_DIR   = REPO / "mogen/checkpoints/ms"
VAE_CKPT   = CKPT_DIR / "vae_custom138_l2_2_32_1024_d3_kl_1e-05_cos_0.0/model/net_best_fid.ckpt"
GEN_CKPT   = CKPT_DIR / "molingo_event_large_vae_custom138_136d/model/best.pth"
MOTION_DIR = DATASETS / "HumanML3D/single_motionnew"
PAIRS_JSON = DATASETS / "thesis/edit_workspace/edit_pairs_v5.json"
OUT_DIR    = DATASETS / "thesis/edit_workspace/edit_results/molingo_event"

MODEL_SIZE  = "large"
VAE_EMBED   = 32
TOKEN_SIZE  = 150
DS_RATE     = 2
MAX_FRAMES  = TOKEN_SIZE * DS_RATE   # 300
STD_FACTOR  = 1.0
OVERLAP_TOK = 2                       # same boundary-clamp width validated by exp2's chain
CTX_FRAMES  = max(OVERLAP_TOK, 2) * DS_RATE   # raw frames encoded around the boundary


# ── model loading ─────────────────────────────────────────────────────────────

def load_gen_model(device: torch.device):
    if not GEN_CKPT.exists():
        raise FileNotFoundError(f"Gen ckpt not found: {GEN_CKPT}")
    partial = getattr(molingo_models, f"molingo_{MODEL_SIZE}")()
    model = partial(
        vae_embed_dim=VAE_EMBED, token_size=TOKEN_SIZE, unit_length=DS_RATE,
        sample_steps=32, t5_max_len=64, adapter_layers=6,
        label_drop_prob=0.0, ae=False,
    )
    model.to(device)
    ckpt = torch.load(GEN_CKPT, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=False)
    # activate EMA weights
    ema_sd = ckpt["model_ema"]
    cur_sd = model.state_dict()
    for name in cur_sd:
        if name in ema_sd:
            cur_sd[name] = ema_sd[name]
    model.load_state_dict(cur_sd, strict=False)
    model.eval()
    print(f"[exp4_event] event model loaded from epoch {ckpt['epoch']}, EMA active")
    return model


# ── GT motion -> normalized 136D features ────────────────────────────────────

def load_gt_feat136_norm(motion_id: str, mean138_cpu: np.ndarray,
                          std138_cpu: np.ndarray) -> np.ndarray:
    """GT motion -> normalised 136D features (T, 136)."""
    path = MOTION_DIR / f"{motion_id}.npy"
    motion16 = np.load(str(path)).astype(np.float32)     # (T, 22, 16)
    feat138  = _motion16_to_138(motion16)                 # (T, 138)
    feat138_norm = (feat138 - mean138_cpu) / std138_cpu   # (T, 138) normalised
    feat136_norm = feat138_norm[:, KEEP_IDX]              # (T, 136) drop X_abs/Z_abs
    return feat136_norm


# ── short boundary clip -> VAE tokens ────────────────────────────────────────

def _encode_clip_tokens(feat136_norm: np.ndarray, start: int, length: int,
                         pipeline: MolingoDecodePipeline, device: torch.device):
    """VAE-encode feat136_norm[start:start+length] -> (n_tok, VAE_EMBED) tokens.

    Returns None if the requested clip is empty (start out of range).
    """
    start = max(0, start)
    clip = feat136_norm[start:start + length]
    T = clip.shape[0]
    if T <= 0:
        return None
    T_pad = ((T + DS_RATE - 1) // DS_RATE) * DS_RATE
    if T_pad > T:
        clip = np.concatenate([clip, np.zeros((T_pad - T, 136), dtype=np.float32)], axis=0)
    feat_t = torch.from_numpy(clip).unsqueeze(0).to(device)  # (1, T_pad, 136)
    with torch.no_grad():
        tok, _ = pipeline.vae.encode(feat_t)                  # (1, T_pad//2, 32)
    return tok.squeeze(0) * pipeline.std_factor                # (T_pad//2, 32)


# ── per-pair batch data preparation ──────────────────────────────────────────

def prepare_batch(pairs: list[dict], pipeline: MolingoDecodePipeline,
                  device: torch.device):
    """
    For each pair, VAE-encode short GT boundary clip(s) around the edit slot
    and build a short bilateral given_token_mask (event-model adaptation of
    fullseq exp4's prepare_batch: whole-window GT clamp -> short boundary clamp).

    Returns dict with tensors ready for sample_tokens_with_clamping:
      given_tokens_batch  (B, TOKEN_SIZE, VAE_EMBED)  float32
      given_mask_batch    (B, TOKEN_SIZE)              bool
      m_lens              (B,)  int  total frames of the generated window
      texts_new           list[str]  local_text_b (short verb phrase)
      npz_keys            list[str]
      A_starts_t          list[int]  edit slot start in token space (within window)
      B_lens_t             list[int]  edit slot length in token space
      B_lens_frame         list[int]  edit slot length in frame space (for extraction)
    """
    mean138_cpu = pipeline.mean138.cpu().numpy()
    std138_cpu  = pipeline.std138.cpu().numpy()

    given_tokens_list = []
    given_mask_list   = []
    m_lens_list       = []
    texts_new         = []
    npz_keys          = []
    A_starts_t        = []
    B_lens_t_list     = []
    B_lens_frame      = []

    for pair in pairs:
        seg_a   = pair["seg_a"]        # [A_start, A_end] frames (exclusive end)
        seg_b   = pair["seg_b"]        # [B_start, B_end] frames
        A_start = seg_a[0]
        A_end   = seg_a[1]
        src_T   = pair["src_n_frames"]
        B_len_t = max((seg_b[1] - seg_b[0]) // DS_RATE, 1)

        feat136_norm = load_gt_feat136_norm(pair["src_motion_id"], mean138_cpu, std138_cpu)
        feat136_norm = feat136_norm[:src_T]

        pre_tok = post_tok = None
        if pair.get("has_pre"):
            pre_start = max(0, A_start - CTX_FRAMES)
            pre_tok = _encode_clip_tokens(feat136_norm, pre_start, A_start - pre_start,
                                          pipeline, device)
        if pair.get("has_post"):
            post_len = min(CTX_FRAMES, max(0, src_T - A_end))
            post_tok = _encode_clip_tokens(feat136_norm, A_end, post_len, pipeline, device)

        k_pre  = min(OVERLAP_TOK, pre_tok.shape[0])  if pre_tok  is not None else 0
        k_post = min(OVERLAP_TOK, post_tok.shape[0]) if post_tok is not None else 0

        total_t = k_pre + B_len_t + k_post   # always << TOKEN_SIZE for these edit clips

        gt_given = torch.zeros(TOKEN_SIZE, VAE_EMBED, device=device)
        gm       = torch.zeros(TOKEN_SIZE, dtype=torch.bool, device=device)

        if k_pre > 0:
            gt_given[:k_pre] = pre_tok[-k_pre:]
            gm[:k_pre] = True
        post_start_t = k_pre + B_len_t
        if k_post > 0:
            gt_given[post_start_t:post_start_t + k_post] = post_tok[:k_post]
            gm[post_start_t:post_start_t + k_post] = True

        given_tokens_list.append(gt_given)
        given_mask_list.append(gm)
        m_lens_list.append(total_t * DS_RATE)
        texts_new.append(pair["local_text_b"])
        npz_keys.append(f"{pair['src_motion_id']}|{pair['slot_idx']}|{pair['verb_a']}|{pair['verb_b']}")
        A_starts_t.append(k_pre)
        B_lens_t_list.append(B_len_t)
        B_lens_frame.append(B_len_t * DS_RATE)

    given_tokens_batch = torch.stack(given_tokens_list, dim=0)   # (B, TOKEN_SIZE, 32)
    given_mask_batch   = torch.stack(given_mask_list,   dim=0)   # (B, TOKEN_SIZE)
    m_lens_tensor      = torch.tensor(m_lens_list, device=device)

    return dict(
        given_tokens_batch = given_tokens_batch,
        given_mask_batch   = given_mask_batch,
        m_lens              = m_lens_tensor,
        texts_new           = texts_new,
        npz_keys            = npz_keys,
        A_starts_t          = A_starts_t,
        B_lens_t            = B_lens_t_list,
        B_lens_frame        = B_lens_frame,
    )


# ── single run ────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_one_pass(model, pipeline, batch: dict, cfg: float, device: torch.device,
                 seed: int) -> dict[str, np.ndarray]:
    fixseed(seed)
    B = len(batch["npz_keys"])

    tokens = model.sample_tokens_with_clamping(
        bsz             = B,
        m_lens          = batch["m_lens"],
        cfg             = cfg,
        cfg_schedule    = "constant",
        labels          = batch["texts_new"],
        temperature     = 1.0,
        device          = device,
        given_token_mask= batch["given_mask_batch"],
        given_tokens    = batch["given_tokens_batch"],
    )  # (B, TOKEN_SIZE, VAE_EMBED)

    # batch VAE decode
    feat136_batch = pipeline.vae.decode(
        tokens.to(pipeline.device) / pipeline.std_factor
    )  # (B, T_dec, 136)

    results = {}
    for i, key in enumerate(batch["npz_keys"]):
        A_s = batch["A_starts_t"][i]
        B_f = batch["B_lens_frame"][i]
        frame_start = A_s * DS_RATE
        feat_b = feat136_batch[i, frame_start : frame_start + B_f]  # (B_f, 136)
        arr = pipeline.features136_to_rotroot135(feat_b, m_length=B_f)
        results[key] = arr.astype(np.float32)

    return results


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="MoLingo EVENT exp4 edit batch inference")
    ap.add_argument("--pairs_json", default=str(PAIRS_JSON))
    ap.add_argument("--out_dir",    default=str(OUT_DIR))
    ap.add_argument("--n_pairs",    type=int, default=0, help="0 = all pairs; else first N (debug)")
    ap.add_argument("--repeat",     type=int,   default=10)
    ap.add_argument("--start_run",  type=int,   default=0)
    ap.add_argument("--cfg",        type=float, default=4.0)
    ap.add_argument("--seed",       type=int,   default=42)
    ap.add_argument("--cpu",        action="store_true")
    args = ap.parse_args()

    fixseed(args.seed)
    device = torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[exp4_event] device={device}  repeat={args.repeat}  cfg={args.cfg}")

    # ── load models ───────────────────────────────────────────────────────────
    pipeline = MolingoDecodePipeline(
        device=str(device), vae_ckpt=str(VAE_CKPT),
        latent=VAE_EMBED, down_t=1, width=1024, std_factor=STD_FACTOR,
    )
    model = load_gen_model(device)

    # ── load pairs and pre-compute GT boundary tokens (shared across runs) ────
    with open(args.pairs_json) as f:
        pairs = json.load(f)
    if args.n_pairs > 0:
        pairs = pairs[:args.n_pairs]
    print(f"[exp4_event] {len(pairs)} edit pairs from {args.pairs_json}")

    print("[exp4_event] VAE-encoding GT boundary clips ...")
    batch = prepare_batch(pairs, pipeline, device)
    print(f"[exp4_event] batch ready: B={len(pairs)}, "
          f"m_lens range [{batch['m_lens'].min().item()}, {batch['m_lens'].max().item()}]")

    # ── generate runs ─────────────────────────────────────────────────────────
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for r in range(args.start_run, args.repeat):
        seed_r = args.seed + r * 1000
        print(f"\n[exp4_event] === run {r:02d}/{args.repeat - 1} (seed={seed_r}) ===")

        results = run_one_pass(model, pipeline, batch, cfg=args.cfg,
                               device=device, seed=seed_r)

        out_npz = out_dir / f"edit_ec_event_run{r:02d}.npz"
        np.savez_compressed(str(out_npz), **results)
        print(f"[exp4_event] run {r:02d}: {len(results)} pairs -> {out_npz.name}")

    print(f"\n[exp4_event] done. {args.repeat - args.start_run} runs saved to {out_dir}")


if __name__ == "__main__":
    main()
