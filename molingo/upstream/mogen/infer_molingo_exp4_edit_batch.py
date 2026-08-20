"""Batch inference: MoLingo fullseq -> edit experiment (exp4) rotroot135 NPZ.

Edit task: replace event-A (verb_a, seg_a) in a GT sequence with a new event-B
(verb_b, seg_b) by inpainting the B slot while clamping all other frames to GT.

Inpainting mechanism (token-space clamping):
  - GT src motion -> VAE encode -> gt_all_tokens  (T_src//2, 32)
  - given_token_mask: True=pre/post GT context, False=edit-B slot (free generation)
  - sample_tokens_with_clamping enforces GT tokens at given positions every step

Output: {out_dir}/edit_fs_run{NN}.npz   (same prefix as old fullseq for eval compat)
NPZ key = "{src_motion_id}|{slot_idx}|{verb_a}|{verb_b}"   (matches eval_edit_results.py)
NPZ val = float32 (B_len, 135) rotroot135 of the generated B region

Usage:
  python mogen/infer_molingo_exp4_edit_batch.py --repeat 20
"""
from __future__ import annotations

import argparse
import json
import re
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

# GT motion loading (same helper used by infer_edit_eventchain / infer_edit_fullseq)
from rfmotion.data.Custom138 import _motion16_to_138        # (T,22,16) -> (T,138)

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# ── constants ─────────────────────────────────────────────────────────────────
CKPT_DIR   = REPO / "mogen/checkpoints/ms"
VAE_CKPT   = CKPT_DIR / "vae_custom138_l2_2_32_1024_d3_kl_1e-05_cos_0.0/model/net_best_fid.ckpt"
GEN_CKPT   = CKPT_DIR / "molingo_fullseq_large_vae_custom138_136d/model/best.pth"
MOTION_DIR = DATASETS / "HumanML3D/single_motionnew"
PAIRS_JSON = DATASETS / "thesis/edit_workspace/edit_pairs_v5.json"
OUT_DIR    = DATASETS / "thesis/edit_workspace/edit_results/molingo_fullseq"

MODEL_SIZE = "large"
VAE_EMBED  = 32
TOKEN_SIZE = 150
DS_RATE    = 2
MAX_FRAMES = TOKEN_SIZE * DS_RATE   # 300
STD_FACTOR = 1.0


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
    print(f"[exp4] fullseq model loaded from epoch {ckpt['epoch']}, EMA active")
    return model


# ── text reconstruction (same logic as infer_edit_fullseq.py) ─────────────────

def reconstruct_caption(caption: str, word_start_a, word_end_a, local_text_b: str) -> str:
    words  = re.findall(r"[A-Za-z0-9\-']+", caption)
    b_toks = re.findall(r"[A-Za-z0-9\-']+", local_text_b)
    if word_start_a is None or word_end_a is None:
        return caption.rstrip(".") + ", " + local_text_b + "."
    return " ".join(words[:word_start_a] + b_toks + words[word_end_a + 1:])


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


# ── per-pair batch data preparation ──────────────────────────────────────────

def prepare_batch(pairs: list[dict], pipeline: MolingoDecodePipeline,
                  device: torch.device):
    """
    For each pair, VAE-encode the GT src motion and build given_token_mask.

    Returns dict with tensors ready for sample_tokens_with_clamping:
      given_tokens_batch  (B, TOKEN_SIZE, VAE_EMBED)  float32
      given_mask_batch    (B, TOKEN_SIZE)              bool
      m_lens              (B,)  int  total frames of edited sequence
      texts_new           list[str]  reconstructed captions
      npz_keys            list[str]
      A_starts_t          list[int]  edit slot start in token space
      B_lens_t            list[int]  edit slot length in token space
      B_lens_frame        list[int]  edit slot length in frame space (for extraction)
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
        seg_a     = pair["seg_a"]       # [A_start, A_end] frames (exclusive end)
        seg_b     = pair["seg_b"]       # [B_start, B_end] frames
        A_start   = seg_a[0]
        A_end     = seg_a[1]
        src_T     = pair["src_n_frames"]
        B_len_raw = seg_b[1] - seg_b[0]
        post_len  = src_T - A_end

        # ── align all boundaries to token grid (floor to DS_RATE multiple) ──
        A_start_t_orig = A_start  // DS_RATE          # original (may be large)
        A_end_t        = A_end    // DS_RATE
        B_len_t        = max(B_len_raw // DS_RATE, 1)
        post_t_orig    = (src_T - A_end) // DS_RATE

        # fit everything in TOKEN_SIZE: shrink post then pre if needed
        available      = TOKEN_SIZE - B_len_t         # budget for pre + post
        if available < 0:
            B_len_t, available = TOKEN_SIZE, 0        # extreme: B fills window
        post_t    = min(post_t_orig, available)
        A_start_t = min(A_start_t_orig, available - post_t)
        A_start_t = max(A_start_t, 0)
        total_t   = A_start_t + B_len_t + post_t     # guaranteed <= TOKEN_SIZE

        # how many pre tokens we skipped (kept the tail closest to B slot)
        pre_skip  = A_start_t_orig - A_start_t        # 0 when no truncation needed

        # re-derive frame counts from aligned token counts
        B_len_frame_aligned = B_len_t * DS_RATE
        total_frames = total_t * DS_RATE

        # ── VAE encode GT src motion (pre + A + post) ─────────────────────
        feat136_norm = load_gt_feat136_norm(pair["src_motion_id"], mean138_cpu, std138_cpu)
        # trim to src_T, pad to DS_RATE multiple for VAE
        feat136_norm = feat136_norm[:src_T]
        T_src = feat136_norm.shape[0]
        T_pad = ((T_src + DS_RATE - 1) // DS_RATE) * DS_RATE
        if T_pad > T_src:
            feat136_norm = np.concatenate(
                [feat136_norm, np.zeros((T_pad - T_src, 136), dtype=np.float32)], axis=0
            )

        feat_t = torch.from_numpy(feat136_norm).unsqueeze(0).to(device)  # (1, T_pad, 136)
        with torch.no_grad():
            gt_tokens_src, _ = pipeline.vae.encode(feat_t)    # (1, T_pad//2, 32)
        gt_tokens_src = gt_tokens_src.squeeze(0) * pipeline.std_factor  # (T_pad//2, 32)

        # ── build given_tokens_full (TOKEN_SIZE, 32): pre + zeros + post ──
        gt_given = torch.zeros(TOKEN_SIZE, VAE_EMBED, device=device)
        # pre region in gt_given : [0 : A_start_t]
        # pre region in gt_tokens_src: [pre_skip : pre_skip + A_start_t]
        if A_start_t > 0:
            src_pre_end = min(pre_skip + A_start_t, gt_tokens_src.shape[0])
            copy_len    = src_pre_end - pre_skip
            if copy_len > 0:
                gt_given[:copy_len] = gt_tokens_src[pre_skip : pre_skip + copy_len]
        # post region [A_start_t + B_len_t : total_t]
        post_start_t = A_start_t + B_len_t
        if post_t > 0 and A_end_t <= gt_tokens_src.shape[0]:
            post_tokens = gt_tokens_src[A_end_t : A_end_t + post_t]
            copy_len = min(post_tokens.shape[0], TOKEN_SIZE - post_start_t)
            if copy_len > 0:
                gt_given[post_start_t : post_start_t + copy_len] = post_tokens[:copy_len]

        # ── given_token_mask: True everywhere EXCEPT the edit-B slot ──────
        gm = torch.ones(TOKEN_SIZE, dtype=torch.bool, device=device)
        gm[A_start_t : A_start_t + B_len_t] = False   # edit slot -> free generation

        # ── new caption ───────────────────────────────────────────────────
        text_new = reconstruct_caption(
            pair["src_caption"],
            pair.get("word_start_a"),
            pair.get("word_end_a"),
            pair["local_text_b"],
        )

        given_tokens_list.append(gt_given)
        given_mask_list.append(gm)
        m_lens_list.append(total_frames)
        texts_new.append(text_new)
        npz_keys.append(f"{pair['src_motion_id']}|{pair['slot_idx']}|{pair['verb_a']}|{pair['verb_b']}")
        A_starts_t.append(A_start_t)
        B_lens_t_list.append(B_len_t)
        B_lens_frame.append(B_len_frame_aligned)

    given_tokens_batch = torch.stack(given_tokens_list, dim=0)   # (B, TOKEN_SIZE, 32)
    given_mask_batch   = torch.stack(given_mask_list,   dim=0)   # (B, TOKEN_SIZE)
    m_lens_tensor      = torch.tensor(m_lens_list, device=device)

    return dict(
        given_tokens_batch = given_tokens_batch,
        given_mask_batch   = given_mask_batch,
        m_lens             = m_lens_tensor,
        texts_new          = texts_new,
        npz_keys           = npz_keys,
        A_starts_t         = A_starts_t,
        B_lens_t           = B_lens_t_list,
        B_lens_frame       = B_lens_frame,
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
        B_t = batch["B_lens_t"][i]
        B_f = batch["B_lens_frame"][i]
        # B region in frame space: [A_s*DS_RATE : A_s*DS_RATE + B_f]
        frame_start = A_s * DS_RATE
        feat_b = feat136_batch[i, frame_start : frame_start + B_f]  # (B_f, 136)
        arr = pipeline.features136_to_rotroot135(feat_b, m_length=B_f)
        results[key] = arr.astype(np.float32)

    return results


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="MoLingo fullseq exp4 edit batch inference")
    ap.add_argument("--pairs_json", default=str(PAIRS_JSON))
    ap.add_argument("--out_dir",    default=str(OUT_DIR))
    ap.add_argument("--repeat",     type=int,   default=20)
    ap.add_argument("--start_run",  type=int,   default=0)
    ap.add_argument("--cfg",        type=float, default=4.0)
    ap.add_argument("--seed",       type=int,   default=42)
    ap.add_argument("--cpu",        action="store_true")
    args = ap.parse_args()

    fixseed(args.seed)
    device = torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[exp4] device={device}  repeat={args.repeat}  cfg={args.cfg}")

    # ── load models ───────────────────────────────────────────────────────────
    pipeline = MolingoDecodePipeline(
        device=str(device), vae_ckpt=str(VAE_CKPT),
        latent=VAE_EMBED, down_t=1, width=1024, std_factor=STD_FACTOR,
    )
    model = load_gen_model(device)

    # ── load pairs and pre-compute GT tokens (done once, shared across runs) ──
    with open(args.pairs_json) as f:
        pairs = json.load(f)
    print(f"[exp4] {len(pairs)} edit pairs from {args.pairs_json}")

    print("[exp4] VAE-encoding GT src motions ...")
    batch = prepare_batch(pairs, pipeline, device)
    print(f"[exp4] batch ready: B={len(pairs)}, "
          f"m_lens range [{batch['m_lens'].min().item()}, {batch['m_lens'].max().item()}]")

    # ── generate runs ─────────────────────────────────────────────────────────
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for r in range(args.start_run, args.repeat):
        seed_r = args.seed + r * 1000
        print(f"\n[exp4] === run {r:02d}/{args.repeat - 1} (seed={seed_r}) ===")

        results = run_one_pass(model, pipeline, batch, cfg=args.cfg,
                               device=device, seed=seed_r)

        out_npz = out_dir / f"edit_fs_run{r:02d}.npz"
        np.savez_compressed(str(out_npz), **results)
        print(f"[exp4] run {r:02d}: {len(results)} pairs -> {out_npz.name}")

    print(f"\n[exp4] done. {args.repeat - args.start_run} runs saved to {out_dir}")


if __name__ == "__main__":
    main()
