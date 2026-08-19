#!/usr/bin/env python3
"""Export MARDM event-baseline edits for EXP4.

This is the MARDM analogue of ``motionlab/infer_edit_eventchain.py``. It
replaces an event slot using short boundary-token clamps and exports
``{edit_key: float32[B, 135]}``, where columns ``0:132`` are rot6d and
``132:135`` are generated root positions relative to the first edit frame.

Why not the fullseq strategy (export_mardm_edit_fs_npz.py, whole-window
clamp + reconstructed full caption): ①-MARDM was only ever trained on short
verb-phrase local_text event clips (same constraint already documented for
EXP2①'s chain design), so a long incidental pre/post context and a long
reconstructed sentence are both out of its training distribution. This
mirrors exp2's own event-model adaptation: short local_text_b conditioning +
a short OVERLAP_TOK-token boundary clamp (~8 frames at MARDM's downsample_rate
=4) on whichever side(s) actually have context (per-pair has_pre/has_post
from edit_pairs_v5.json), not the whole GT pre/post span.

Unlike MotionLab's frame-space diffusion inpainting, MARDM clamps encoded AE
tokens through ``encode_motion_to_tokens`` and
``generate_motion_with_clamping``. Only up to ``overlap_tok`` tokens on each
available side are fixed because the event checkpoint was trained on local
event phrases rather than full incidental context. Root position is taken from
MARDM feature space for this short edit-only output.

Replacement intervals are treated as half-open frame ranges. Their requested
length is floored to the MARDM AE token grid, so the exported ``B`` can be
``0..downsample_rate-1`` frames shorter than ``seg_b[1] - seg_b[0]``. This is
the current latent-token constraint; the evaluator does not resample it.

Output: {out_dir}/edit_ec_run{NN}.npz (prefix hardcoded by
eval_edit_results.py's collect_model_runs, matches unmodified)
  key = "{src_motion_id}|{slot_idx}|{verb_a}|{verb_b}" -> (B_len,135) rotroot135

Example:
    python mardm/motionlab_adapters/export_mardm_edit_ec_npz.py \
        --mardm-cfg motionlab/configs/config_mardm_custom138_text_baseline_2gpu.yaml \
        --mardm-ckpt motionlab/experiments/mardm/debug--mardm_custom138_text_baseline_2gpu/checkpoints/epoch=234.ckpt \
        --output-npz /path/to/mardm_edit_ec.npz
"""
from __future__ import annotations

import argparse
import json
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
OVERLAP_TOK = 2  # same boundary-clamp width MoLingo validated for its own event model


def load_gt_feat138_norm(motion_id: str, pipe: MARDMDecodePipeline) -> np.ndarray:
    """Load and normalize one ground-truth motion in CUSTOM138 format.

    Args:
        motion_id: Bare id of ``single_motionnew/{motion_id}.npy``.
        pipe: Pipeline providing the CUSTOM138 mean and standard deviation.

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
    ap.add_argument("--overlap-tok", type=int, default=OVERLAP_TOK)
    ap.add_argument("--cfg-scale", type=float, default=None)
    ap.add_argument("--timesteps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=-1)
    ap.add_argument("--device", default="cuda")
    return ap.parse_args()


def main() -> int:
    """Build boundary clamps, generate edit regions, and write the EXP4 NPZ.

    Returns:
        int: Zero on successful export.

    Outputs:
        ``--output-npz`` maps
        ``"{src_motion_id}|{slot_idx}|{verb_a}|{verb_b}"`` to
        ``float32[B, 135]`` edit-only motion arrays.

    Notes:
        ``seg_a`` and ``seg_b`` are consumed as half-open frame intervals.
        ``B`` is ``max(floor(len(seg_b) / downsample_rate), 1)`` tokens times
        ``downsample_rate`` frames. At least two raw-token widths are encoded
        around an available boundary, while at most ``--overlap-tok`` tokens
        from each side are actually clamped.
    """
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    pairs = json.loads(Path(args.pairs_json).read_text(encoding="utf-8"))
    if args.limit > 0:
        pairs = pairs[: args.limit]
    print(f"[mardm_edit_ec] {len(pairs)} pairs from {args.pairs_json}")

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    pipe = MARDMDecodePipeline(cfg_path=args.mardm_cfg, ckpt_path=args.mardm_ckpt, device=str(device))
    model = pipe.model
    rate = model.downsample_rate
    ctx_frames = max(args.overlap_tok, 2) * rate  # raw frames encoded around each boundary
    print(f"[mardm_edit_ec] MARDM pipeline ready (device={pipe.device}, downsample_rate={rate}, "
          f"overlap_tok={args.overlap_tok}, ctx_frames={ctx_frames})")

    items = []
    for pair in pairs:
        seg_a = pair["seg_a"]
        seg_b = pair["seg_b"]
        A_start, A_end = int(seg_a[0]), int(seg_a[1])
        src_T = int(pair["src_n_frames"])
        B_len_t = max((int(seg_b[1]) - int(seg_b[0])) // rate, 1)

        feat138_norm = load_gt_feat138_norm(pair["src_motion_id"], pipe)
        feat138_norm = feat138_norm[:src_T]

        pre_tok = post_tok = None
        if pair.get("has_pre"):
            pre_start = max(0, A_start - ctx_frames)
            pre_clip = feat138_norm[pre_start:A_start]
            if pre_clip.shape[0] > 0:
                pre_tok = model.encode_motion_to_tokens(
                    torch.from_numpy(pre_clip).unsqueeze(0).to(device)
                )[0]
        if pair.get("has_post"):
            post_len = min(ctx_frames, max(0, src_T - A_end))
            post_clip = feat138_norm[A_end:A_end + post_len]
            if post_clip.shape[0] > 0:
                post_tok = model.encode_motion_to_tokens(
                    torch.from_numpy(post_clip).unsqueeze(0).to(device)
                )[0]

        k_pre = min(args.overlap_tok, pre_tok.shape[0]) if pre_tok is not None else 0
        k_post = min(args.overlap_tok, post_tok.shape[0]) if post_tok is not None else 0
        total_t = k_pre + B_len_t + k_post

        ae_dim = model.vae.output_emb_width
        given_latents = torch.zeros(total_t, ae_dim, device=device)
        given_mask = torch.zeros(total_t, dtype=torch.bool, device=device)
        if k_pre > 0:
            given_latents[:k_pre] = pre_tok[-k_pre:]
            given_mask[:k_pre] = True
        post_start_t = k_pre + B_len_t
        if k_post > 0:
            given_latents[post_start_t:post_start_t + k_post] = post_tok[:k_post]
            given_mask[post_start_t:post_start_t + k_post] = True

        text = str(pair.get("local_text_b", "")).strip() or "a person moves"
        key = f"{pair['src_motion_id']}|{pair['slot_idx']}|{pair['verb_a']}|{pair['verb_b']}"

        items.append({
            "key": key, "text": text,
            "given_latents": given_latents, "given_mask": given_mask,
            "total_t": total_t, "A_start_t": k_pre, "B_len_frame": B_len_t * rate,
        })
    print(f"[mardm_edit_ec] {len(items)}/{len(pairs)} pairs prepared")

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

        feat_denorm = feat_b.detach().cpu().numpy() * pipe.std138.cpu().numpy() + pipe.mean138.cpu().numpy()
        rot6d = feat_denorm[:, :132]
        root_pos = feat_denorm[:, 132:135]
        root_rel = root_pos - root_pos[:1]
        motion135 = np.concatenate([rot6d, root_rel], axis=1).astype(np.float32)
        npz_data[it["key"]] = motion135

        if idx % 10 == 0 or idx == len(items) - 1:
            print(f"[mardm_edit_ec] generated {idx + 1}/{len(items)}: {it['key']} | B_len={it['B_len_frame']} "
                  f"| text='{it['text'][:60]}'", flush=True)

    out_path = Path(args.output_npz).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **npz_data)
    print(f"[mardm_edit_ec] done. {len(npz_data)} pairs -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
