#!/usr/bin/env python3
"""Export MARDM full-sequence edits for EXP4.

This is the MARDM analogue of ``motionlab/infer_edit_fullseq.py``. It performs
whole-window ground-truth clamping and exports
``{edit_key: float32[B, 135]}``, with 132 rot6d values plus generated root
position relative to the first edit frame.

Strategy: encode the WHOLE GT src motion (pre + A + post) once, clamp ALL of
pre+post as "given" within a downsample_rate-token budget window sized to
MARDM's own MAX_MOTION_LENGTH=196 frames (49 tokens at rate=4 -- MoLingo's
fullseq used 300 frames/150 tokens; MARDM's fullseq was trained on shorter
sequences so the window budget is correspondingly smaller), free-generate
only the edit-B slot -- whose length REPLACES seg_a's original length (uses
seg_b's own length, not seg_a's; the total window is pre + B(new length) +
post, not the original A-length slot), conditioned on the full reconstructed
caption (src_caption with the seg_a span's words swapped for local_text_b).

Shared, model-agnostic data reused unchanged: edit_pairs_v5.json (97 pairs),
single_motionnew/{motion_id}.npy GT motion (T,22,16) + rfmotion.data.Custom138
._motion16_to_138 conversion (same utility MoLingo's own script uses).

Output: {out_dir}/edit_fs_run{NN}.npz (prefix hardcoded by
eval_edit_results.py's collect_model_runs, matches unmodified)
  key = "{src_motion_id}|{slot_idx}|{verb_a}|{verb_b}" -> (B_len,135) rotroot135

Unlike MotionLab's frame-space diffusion clamp, MARDM encodes pre/post context
to AE tokens and uses its masked-autoregressive clamping API. The 196-frame
window is therefore budgeted on MARDM's token grid, retaining the post prefix
first and then the pre tail closest to the edit. Replacement intervals are
treated as half-open. Their length is floored to the AE token grid, so output
can be ``0..downsample_rate-1`` frames shorter than the requested ``seg_b``;
the evaluator does not resample it. Root position comes directly from generated
features because the exported edit window is evaluated for joint rotations.

Example:
    python mardm/motionlab_adapters/export_mardm_edit_fs_npz.py \
        --mardm-cfg motionlab/configs/config_mardm_custom138_text_baseline_2gpu.yaml \
        --mardm-ckpt motionlab/experiments/mardm/debug--mardm_custom138_text_baseline_2gpu/checkpoints/epoch=234.ckpt \
        --output-npz /path/to/mardm_edit_fs.npz
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent  # Repository root.
MOTIONLAB_ROOT = WORKSPACE_ROOT / "motionlab"
DATASETS_ROOT = WORKSPACE_ROOT / "datasets"
for _p in (str(DATASETS_ROOT), str(MOTIONLAB_ROOT)):
    if _p in sys.path:
        sys.path.remove(_p)
sys.path.insert(0, str(MOTIONLAB_ROOT))
sys.path.insert(0, str(DATASETS_ROOT))

from mardm_decode_pipeline import MARDMDecodePipeline  # noqa: E402
from rfmotion.data.Custom138 import _motion16_to_138  # noqa: E402  (T,22,16) -> (T,138), shared/model-agnostic

DEFAULT_PAIRS_JSON = DATASETS_ROOT / "thesis" / "edit_workspace" / "edit_pairs_v5.json"
MOTION_DIR = DATASETS_ROOT / "HumanML3D" / "single_motionnew"


def reconstruct_caption(caption: str, word_start_a, word_end_a, local_text_b: str) -> str:
    """Replace the source event's inclusive word span in a full caption.

    Args:
        caption: Original full-sequence caption.
        word_start_a: Zero-based first word index of event A, or ``None``.
        word_end_a: Zero-based inclusive last word index of event A, or ``None``.
        local_text_b: Replacement event phrase.

    Returns:
        str: Caption with the indexed word span replaced. If either endpoint is
        unavailable, the replacement phrase is appended as a trailing clause.

    Notes:
        This is the same punctuation-dropping token substitution used by
        ``motionlab/infer_edit_fullseq.py``.
    """
    words = re.findall(r"[A-Za-z0-9\-']+", caption)
    b_toks = re.findall(r"[A-Za-z0-9\-']+", local_text_b)
    if word_start_a is None or word_end_a is None:
        return caption.rstrip(".") + ", " + local_text_b + "."
    return " ".join(words[:word_start_a] + b_toks + words[word_end_a + 1:])


def load_gt_feat138_norm(motion_id: str, pipe: MARDMDecodePipeline) -> np.ndarray:
    """Load and normalize one ground-truth motion in CUSTOM138 format.

    Args:
        motion_id: Bare id of ``single_motionnew/{motion_id}.npy``.
        pipe: Pipeline providing CUSTOM138 normalization statistics.

    Returns:
        np.ndarray: Normalized ``float32[T, 138]`` features converted from the
        source ``float[T, 22, 16]`` motion.

    Raises:
        FileNotFoundError: If the source motion does not exist.
    """
    path = MOTION_DIR / f"{motion_id}.npy"
    motion16 = np.load(str(path)).astype(np.float32)  # (T,22,16)
    feat138 = _motion16_to_138(motion16)  # (T,138)
    mean_np = pipe.mean138.cpu().numpy()
    std_np = pipe.std138.cpu().numpy()
    return (feat138 - mean_np) / std_np  # (T,138) normalised


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mardm-cfg", required=True)
    ap.add_argument("--mardm-ckpt", required=True)
    ap.add_argument("--output-npz", required=True)
    ap.add_argument("--pairs-json", default=str(DEFAULT_PAIRS_JSON))
    ap.add_argument("--max-window-frames", type=int, default=196,
                     help="Total pre+B+post window budget, matches MARDM fullseq's MAX_MOTION_LENGTH.")
    ap.add_argument("--cfg-scale", type=float, default=None)
    ap.add_argument("--timesteps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=-1)
    ap.add_argument("--device", default="cuda")
    return ap.parse_args()


def main() -> int:
    """Assemble clamped windows, generate replacements, and export edit NPZ.

    Returns:
        int: Zero on successful export.

    Outputs:
        ``--output-npz`` maps
        ``"{src_motion_id}|{slot_idx}|{verb_a}|{verb_b}"`` to
        ``float32[B, 135]`` edit-only motion arrays.

    Notes:
        Frame intervals are consumed as half-open. The replacement is
        ``floor(len(seg_b) / downsample_rate)`` tokens, subject to a minimum of
        one token and the total token budget. Context is truncated to keep the
        post prefix first, then the pre tail nearest the replacement.
    """
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    pairs = json.loads(Path(args.pairs_json).read_text(encoding="utf-8"))
    if args.limit > 0:
        pairs = pairs[: args.limit]
    print(f"[mardm_edit_fs] {len(pairs)} pairs from {args.pairs_json}")

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    pipe = MARDMDecodePipeline(cfg_path=args.mardm_cfg, ckpt_path=args.mardm_ckpt, device=str(device))
    model = pipe.model
    rate = model.downsample_rate
    token_budget = max(args.max_window_frames // rate, 1)
    print(f"[mardm_edit_fs] MARDM pipeline ready (device={pipe.device}, downsample_rate={rate}, "
          f"token_budget={token_budget})")

    # ── per-pair: build the given_latents/given_mask window ────────────────
    items = []
    for pair in pairs:
        seg_a = pair["seg_a"]
        seg_b = pair["seg_b"]
        A_start, A_end = int(seg_a[0]), int(seg_a[1])
        src_T = int(pair["src_n_frames"])
        B_len_raw = int(seg_b[1]) - int(seg_b[0])
        if B_len_raw <= 0:
            print(f"[mardm_edit_fs] SKIP {pair.get('src_motion_id')}: empty seg_b {seg_b}")
            continue

        A_start_t_orig = A_start // rate
        A_end_t = A_end // rate
        B_len_t = max(B_len_raw // rate, 1)
        post_t_orig = (src_T - A_end) // rate

        available = token_budget - B_len_t
        if available < 0:
            B_len_t, available = token_budget, 0
        post_t = min(post_t_orig, available)
        A_start_t = min(A_start_t_orig, available - post_t)
        A_start_t = max(A_start_t, 0)
        total_t = A_start_t + B_len_t + post_t
        pre_skip = A_start_t_orig - A_start_t  # kept the pre tail closest to B

        feat138_norm = load_gt_feat138_norm(pair["src_motion_id"], pipe)
        feat138_norm = feat138_norm[:src_T]

        pre_tok = post_tok = None
        if A_start_t > 0:
            pre_start_frame = (pre_skip) * rate
            pre_len_frame = A_start_t * rate
            pre_clip = feat138_norm[pre_start_frame: pre_start_frame + pre_len_frame]
            if pre_clip.shape[0] > 0:
                pre_tok = model.encode_motion_to_tokens(
                    torch.from_numpy(pre_clip).unsqueeze(0).to(device)
                )[0]  # (n_tok, ae_dim)
        if post_t > 0:
            post_start_frame = A_end
            post_len_frame = post_t * rate
            post_clip = feat138_norm[post_start_frame: post_start_frame + post_len_frame]
            if post_clip.shape[0] > 0:
                post_tok = model.encode_motion_to_tokens(
                    torch.from_numpy(post_clip).unsqueeze(0).to(device)
                )[0]  # (n_tok, ae_dim)

        ae_dim = model.vae.output_emb_width
        given_latents = torch.zeros(total_t, ae_dim, device=device)
        given_mask = torch.zeros(total_t, dtype=torch.bool, device=device)
        if pre_tok is not None:
            k = min(pre_tok.shape[0], A_start_t)
            given_latents[A_start_t - k: A_start_t] = pre_tok[-k:]
            given_mask[A_start_t - k: A_start_t] = True
        post_start_t = A_start_t + B_len_t
        if post_tok is not None:
            k = min(post_tok.shape[0], post_t)
            given_latents[post_start_t: post_start_t + k] = post_tok[:k]
            given_mask[post_start_t: post_start_t + k] = True

        text_new = reconstruct_caption(
            pair["src_caption"], pair.get("word_start_a"), pair.get("word_end_a"), pair["local_text_b"]
        )
        key = f"{pair['src_motion_id']}|{pair['slot_idx']}|{pair['verb_a']}|{pair['verb_b']}"

        items.append({
            "key": key, "text": text_new,
            "given_latents": given_latents, "given_mask": given_mask,
            "total_t": total_t, "A_start_t": A_start_t, "B_len_t": B_len_t,
            "B_len_frame": B_len_t * rate,
        })
    print(f"[mardm_edit_fs] {len(items)}/{len(pairs)} pairs prepared")

    # ── generate one pair at a time (window sizes vary a lot, batching would
    #    need heavy padding bookkeeping; correctness-first for this new
    #    capability, revisit batching once validated) ──────────────────────
    npz_data: dict[str, np.ndarray] = {}
    for idx, it in enumerate(items):
        m_lens_tokens = torch.tensor([it["total_t"]], dtype=torch.long, device=device)
        decoded = model.generate_motion_with_clamping(
            texts=[it["text"]], m_lens_tokens=m_lens_tokens,
            given_latents_tokens=it["given_latents"].unsqueeze(0),
            given_mask_tokens=it["given_mask"].unsqueeze(0),
            timesteps=args.timesteps, cfg_scale=args.cfg_scale,
        )  # (1, total_t*rate, 138)

        frame_start = it["A_start_t"] * rate
        feat_b = decoded[0, frame_start: frame_start + it["B_len_frame"]]  # (B_len,138) normalised

        # Denormalise + convert to rotroot135 the same way generate_rotroot135
        # does internally (root_pos relative to this clip's own first frame;
        # root trajectory taken from feature space directly here, not the
        # shared root-predictor-v3 -- the B clip is too short/out-of-context
        # for that model to add value, and eval_edit_results.py only scores
        # rot6d-driven joint angles via rotroot135_to_motion12 anyway).
        feat_denorm = feat_b.detach().cpu().numpy() * pipe.std138.cpu().numpy() + pipe.mean138.cpu().numpy()
        rot6d = feat_denorm[:, :132]
        root_pos = feat_denorm[:, 132:135]
        root_rel = root_pos - root_pos[:1]
        motion135 = np.concatenate([rot6d, root_rel], axis=1).astype(np.float32)
        npz_data[it["key"]] = motion135

        if idx % 10 == 0 or idx == len(items) - 1:
            print(f"[mardm_edit_fs] generated {idx + 1}/{len(items)}: {it['key']} | B_len={it['B_len_frame']} "
                  f"| text='{it['text'][:60]}'", flush=True)

    out_path = Path(args.output_npz).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **npz_data)
    print(f"[mardm_edit_fs] done. {len(npz_data)} pairs -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
