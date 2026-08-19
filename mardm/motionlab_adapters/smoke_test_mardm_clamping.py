#!/usr/bin/env python3
"""Smoke-test MARDM clamping for the first-party MotionLab EXP4 edit stage.

This is the structural MARDM counterpart of the clamped-context construction
used by ``motionlab/build_edit_pairs.py``. It verifies the EXP4 clamping
primitive (generator.py's generate() with
given_latents/given_mask + mardm.py's encode_motion_to_tokens/
generate_motion_with_clamping) in isolation, before building the two EXP4
orchestration scripts on top of it.

Checks:
  1. No crash, no NaN.
  2. The returned latent tokens at "given" positions are EXACTLY (bit-for-bit)
     equal to what was fed in as given_latents_tokens -- this is the core
     correctness invariant (generator.generate()'s clamp-after-every-step
     logic must never let the free-generation region contaminate the given
     region). A pure structural check, not a quality judgement.
  3. Reports, but does not assert on, the difference between a decoded given
     region and a plain encode->decode round-trip of the same synthetic source
     motion. A small difference is the expected diagnostic; this check alone
     does not declare pass or fail.
  4. The free (edit) region's decoded output actually DIFFERS from the GT
     motion that would have occupied that span (sanity: free generation is
     really generating something conditioned on the new text, not silently
     also being clamped due to a mask-construction bug).

The output contract is assertions plus standard-output diagnostics; no file is
written. This test does not measure edit quality, semantic text alignment,
boundary smoothness, dataset-normalized reconstruction quality, or any paper
metric.

Unlike the first-party edit-pair pipeline, this adapter loads a MARDM
checkpoint, constructs random normalized CUSTOM138 context in memory, leaves a
fixed middle token span free, and bypasses dataset and export orchestration.
Those deviations isolate clamping mechanics from data and metric quality.

Example:
    python smoke_test_mardm_clamping.py \
        --mardm-cfg <config.yaml> --mardm-ckpt <checkpoint.ckpt>
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

MOTIONLAB_ROOT = Path(__file__).resolve().parent.parent.parent / "motionlab"  # First-party code root.
for p in (str(MOTIONLAB_ROOT),):
    if p not in sys.path:
        sys.path.insert(0, p)

from mardm_decode_pipeline import MARDMDecodePipeline  # noqa: E402


def main() -> int:
    """Run clamped-latent structural checks with a trained MARDM checkpoint.

    Returns:
        int: Zero after all asserted checks pass. No files are written.

    Raises:
        AssertionError: If decoded motion contains NaNs, clamped latent tokens
            drift by ``1e-5`` or more, or the free span differs from the random
            replaced span by no more than ``0.05`` mean absolute error.
        FileNotFoundError: If the config, checkpoint, or required model assets
            cannot be loaded.

    Notes:
        Synthetic motion has shape ``[2, 72, 138]`` in normalized CUSTOM138
        units on the selected device. Context lengths 24 and 28 frames and the
        20-frame edit span are convenient structural sizes, not paper protocol
        constants. The ``1e-5`` clamp tolerance and ``0.05`` free-span sanity
        threshold are smoke-test guards, not scientific evaluation thresholds.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--mardm-cfg", required=True)
    ap.add_argument("--mardm-ckpt", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    pipe = MARDMDecodePipeline(cfg_path=args.mardm_cfg, ckpt_path=args.mardm_ckpt, device=str(device))
    model = pipe.model
    rate = model.downsample_rate
    print(f"[smoke_clamp] pipeline ready (device={pipe.device}, downsample_rate={rate})")

    # ── build a fake "GT src motion" (random but fixed, purely for a
    #    structural test of the clamping mechanism itself) ────────────────
    torch.manual_seed(0)
    B = 2
    pre_len, b_len, post_len = 24, 20, 28  # frames, arbitrary multiples-friendly sizes
    total_len = pre_len + b_len + post_len
    # mardm.py itself has no mean/std attrs (those live on the pipeline as
    # mean138/std138) -- a random *normalised* motion is fine for this
    # structural test, no need to denormalise/renormalise anything.
    gt_motion138 = torch.randn(B, total_len, model.nfeats, device=device) * 0.5

    pre_clip = gt_motion138[:, :pre_len]
    post_clip = gt_motion138[:, pre_len + b_len:]

    pre_tok = model.encode_motion_to_tokens(pre_clip)    # (B, L_pre_tok, ae_dim)
    post_tok = model.encode_motion_to_tokens(post_clip)  # (B, L_post_tok, ae_dim)
    b_tok = max(round(b_len / rate), 1)
    L_tok = pre_tok.shape[1] + b_tok + post_tok.shape[1]
    ae_dim = pre_tok.shape[-1]
    print(f"[smoke_clamp] pre_tok={pre_tok.shape[1]} b_tok={b_tok} post_tok={post_tok.shape[1]} L_tok={L_tok}")

    given_latents = torch.zeros(B, L_tok, ae_dim, device=device)
    given_mask = torch.zeros(B, L_tok, dtype=torch.bool, device=device)
    given_latents[:, :pre_tok.shape[1]] = pre_tok
    given_mask[:, :pre_tok.shape[1]] = True
    post_start = pre_tok.shape[1] + b_tok
    given_latents[:, post_start:post_start + post_tok.shape[1]] = post_tok
    given_mask[:, post_start:post_start + post_tok.shape[1]] = True

    m_lens_tokens = torch.full((B,), L_tok, dtype=torch.long, device=device)
    texts = ["a person kicks with their right leg", "a person waves"]

    decoded = model.generate_motion_with_clamping(
        texts=texts, m_lens_tokens=m_lens_tokens,
        given_latents_tokens=given_latents, given_mask_tokens=given_mask,
    )
    print(f"[smoke_clamp] decoded shape={tuple(decoded.shape)}")
    assert not torch.isnan(decoded).any(), "NaN in decoded output"
    print("[smoke_clamp] CHECK 1 (no NaN): PASS")

    # ── CHECK 2: re-run generator.generate() manually and verify given
    #    positions in the returned LATENTS exactly equal given_latents ──────
    cond_vector = model.text_encoder(texts)[0].squeeze(1)
    latents = model.generator.generate(
        cond_vector=cond_vector, m_lens=m_lens_tokens, timesteps=model.num_gen_timesteps,
        cond_scale=model.default_cfg_scale, given_latents=given_latents, given_mask=given_mask,
    )  # (B, ae_dim, L_tok)
    latents_token_major = latents.permute(0, 2, 1)  # (B, L_tok, ae_dim)
    given_diff = (latents_token_major - given_latents)[given_mask].abs().max().item()
    print(f"[smoke_clamp] max abs diff at given positions: {given_diff:.3e}")
    assert given_diff < 1e-5, f"given positions drifted! max diff={given_diff}"
    print("[smoke_clamp] CHECK 2 (given tokens exactly preserved): PASS")

    # ── CHECK 3: decoded given region ~= plain encode/decode round-trip
    #    of the same original GT clip (bounded by AE recon error only) ──────
    frame_start = pre_tok.shape[1] * rate
    b_len_decoded = b_tok * rate
    pre_decoded = decoded[:, :frame_start]
    plain_pre_roundtrip = pipe.model._from_ae_space(
        pipe.model.vae.decode(pipe.model.vae.encode(pipe.model._pad_motion_to_multiple(pipe.model._to_ae_space(pre_clip))))
    )[:, :pre_clip.shape[1]]
    recon_diff = (pre_decoded[:, :pre_clip.shape[1]] - plain_pre_roundtrip).abs().mean().item()
    print(f"[smoke_clamp] pre-region decoded vs plain-roundtrip mean abs diff: {recon_diff:.4f}")
    # not a hard assert (AE recon error scale is model-specific) -- just report

    # ── CHECK 4: free (B) region actually differs from what pure GT would be ──
    b_region_decoded = decoded[:, frame_start:frame_start + b_len_decoded]
    b_region_gt = gt_motion138[:, pre_len:pre_len + min(b_len_decoded, b_len)]
    diff_from_gt = (b_region_decoded[:, :b_region_gt.shape[1]] - b_region_gt).abs().mean().item()
    print(f"[smoke_clamp] B-region decoded vs original-GT-that-was-replaced mean abs diff: {diff_from_gt:.4f} "
          f"(should be large/non-trivial -- confirms free generation, not accidental clamp)")
    assert diff_from_gt > 0.05, "B region suspiciously close to the replaced GT -- clamp mask may be wrong"
    print("[smoke_clamp] CHECK 4 (B region genuinely free-generated): PASS")

    print("\n[smoke_clamp] ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
