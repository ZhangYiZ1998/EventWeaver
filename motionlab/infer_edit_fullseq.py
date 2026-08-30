#!/usr/bin/env python3
"""
infer_edit_fullseq.py

EXP4 mid-sequence motion editing — Fullseq baseline batched inference.

Inputs are an experiment config/checkpoint, a JSON list of edit-pair records, and
ground-truth motion16 ``.npy`` files. Pair ``seg_a``/``seg_b`` values are
zero-based, half-open ``[start, end)`` intervals in frames. The model works on
normalized CUSTOM138 ``float32[T, 138]`` features (22 joints x 6D rotation, root
position xyz, root velocity xyz).

All N edit pairs are generated together in a single batch (bs=N), repeated n_runs
times. Per run:
  1. one text-encoding pass (2N sequences: unconditional + conditional)
  2. one denoising loop (batch = 2N for classifier-free guidance), restoring the
     ground-truth frames in the given region at every step
  3. extraction of each pair's newly generated B region in rotroot135 format

Because the fullseq model has no boundary-conditioning task, editing is expressed
as RePaint-style inpainting: everything outside the replaced region is clamped to
ground truth throughout denoising.

Output files are ``edit_fs_run<NN>.npz`` with schema
``{"{motion_id}|{slot_idx}|{verb_a}|{verb_b}": float32[B_len, 135]}``. Each value
contains only the generated replacement region in denormalized rotroot135 format
(132 rotation channels plus root position xyz), with root position relative to the
region's first frame. The script creates the output directory and prints progress.

Usage:
  python infer_edit_fullseq.py \\
    --experiment-dir experiments/rfmotion_seperate/debug--custom138_text_fullseq_randsample_2gpu \\
    --pairs-json datasets/custom138/edit_pairs_v5.json \\
    --out-dir datasets/thesis/edit_workspace/edit_results/fullseq \\
    --n-runs 20 --device cuda
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

# ── Paths ─────────────────────────────────────────────────────────────────────
MOTIONLAB_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = MOTIONLAB_ROOT.parent
DATASETS_ROOT  = WORKSPACE_ROOT / "datasets"
sys.path.insert(0, str(DATASETS_ROOT))
sys.path.insert(0, str(MOTIONLAB_ROOT))

from infer_custom138_examples import (   # noqa: E402
    load_model_and_dataset,
    resolve_best_checkpoint,
    resolve_latest_config,
    resolve_runtime_device,
    load_runtime_config,
)
from infer_edit_eventchain import (      # noqa: E402
    load_gt_motion_norm,
    feat138_norm_to_rotroot135,
    DEFAULT_MOTION_DIR,
)

# ── Caption reconstruction ────────────────────────────────────────────────────

def reconstruct_caption(caption: str, word_start_a, word_end_a, local_text_b: str) -> str:
    """Rewrite a full-sequence caption so it describes the replacement event.

    The word span that described the replaced event is substituted with the
    replacement event's phrase. When the span is unknown the replacement phrase is
    appended as a trailing clause instead. Tokenization keeps letters, digits,
    hyphens and apostrophes, so punctuation is dropped from the rebuilt sentence.

    Args:
        caption (str): Original full-sequence caption.
        word_start_a (int, optional): Zero-based index of the first word describing
            the replaced event. None (together with ``word_end_a``) triggers the
            append fallback.
        word_end_a (int, optional): Index of the last word describing the replaced
            event, inclusive.
        local_text_b (str): Phrase describing the replacement event.

    Returns:
        str: Rewritten caption.
    """
    words   = re.findall(r"[A-Za-z0-9\-']+", caption)
    b_toks  = re.findall(r"[A-Za-z0-9\-']+", local_text_b)
    if word_start_a is None or word_end_a is None:
        return caption.rstrip(".") + ", " + local_text_b + "."
    return " ".join(words[:word_start_a] + b_toks + words[word_end_a + 1:])


# ── One-time batch preparation ────────────────────────────────────────────────

def prepare_batch(pairs: list[dict], motion_dir: Path,
                  feature_mean: torch.Tensor, feature_std: torch.Tensor):
    """Assemble all edit pairs into one padded batch of inpainting canvases.

    For each pair the edited sequence is the original motion with the replaced
    event's frames swapped for the replacement event's duration, so its total length
    is ``T_orig - len(A) + len(B)``. Ground-truth frames are copied into the region
    before the edit and the region after it, the replacement window is left zero, and
    the caption is rewritten to describe the replacement. Rows are padded to the
    longest sequence, with padding marked as given so it stays clamped during
    denoising.

    Args:
        pairs (list[dict]): Edit pair records as produced by
            ``infer_edit_eventchain.build_edit_pairs``. ``seg_a`` and ``seg_b`` are
            zero-based, half-open frame intervals; ``word_end_a`` is an inclusive
            caption-token endpoint.
        motion_dir (Path): Directory holding the ground-truth motion16 ``.npy`` files.
        feature_mean (torch.Tensor): Dataset mean, used to normalize the loaded
            motions and broadcastable to 138 channels.
        feature_std (torch.Tensor): Dataset standard deviation, broadcastable to
            138 channels.

    Returns:
        dict: All CPU-resident, moved to the device at generation time.
            ``given_feat_pad`` ``(B, T_max, 138)`` float32 CUSTOM138 holds the
            clamped ground truth with zeros in the replacement window;
            ``given_mask_3d``
            ``(B, T_max, 138)`` bool is True where a frame is given and False where it
            must be generated; ``total_lengths``, ``texts_new``, ``A_starts``,
            ``B_lens`` and ``npz_keys`` are per-pair lists; lengths, starts and
            ``T_max`` are measured in frames. Keys follow
            ``"<motion_id>|<slot_idx>|<verb_a>|<verb_b>"``.

    Raises:
        FileNotFoundError: If a pair references a motion file that is missing.
    """
    given_feats   = []
    given_masks   = []
    total_lengths = []
    texts_new     = []
    A_starts      = []
    B_lens        = []
    npz_keys      = []

    for pair in pairs:
        seg_a   = pair["seg_a"]
        seg_b   = pair["seg_b"]
        A_start = seg_a[0]
        A_end   = seg_a[1]
        A_len   = A_end - A_start
        B_len   = seg_b[1] - seg_b[0]
        src_mid = pair["src_motion_id"]

        text_new  = reconstruct_caption(pair["src_caption"],
                                        pair.get("word_start_a"),
                                        pair.get("word_end_a"),
                                        pair["local_text_b"])
        gt_feat   = load_gt_motion_norm(src_mid, feature_mean, feature_std,
                                        motion_dir)          # (T_orig, 138) CPU
        T_orig    = gt_feat.shape[0]
        total_len = T_orig - A_len + B_len
        A_end_new = A_start + B_len
        post_len  = T_orig - A_end

        # Copy ground truth on both sides, leaving the replacement window empty.
        gf = torch.zeros((total_len, 138), dtype=torch.float32)
        if A_start > 0:
            gf[:A_start] = gt_feat[:A_start]
        if post_len > 0:
            gf[A_end_new : A_end_new + post_len] = gt_feat[A_end : A_end + post_len]

        # True marks clamped ground truth; False marks region B for generation.
        gm = torch.ones((total_len,), dtype=torch.bool)
        gm[A_start : A_start + B_len] = False

        given_feats.append(gf)
        given_masks.append(gm)
        total_lengths.append(total_len)
        texts_new.append(text_new)
        A_starts.append(A_start)
        B_lens.append(B_len)
        npz_keys.append(f"{src_mid}|{pair['slot_idx']}|{pair['verb_a']}|{pair['verb_b']}")

    # Pad every sequence to T_max; padding is clamped as given below.
    T_max = max(total_lengths)
    B     = len(pairs)
    given_feat_pad = torch.zeros((B, T_max, 138), dtype=torch.float32)
    given_mask_pad = torch.ones((B, T_max),        dtype=torch.bool)   # padding = given

    for i, (gf, gm, tl) in enumerate(zip(given_feats, given_masks, total_lengths)):
        given_feat_pad[i, :tl] = gf
        given_mask_pad[i, :tl] = gm

    given_mask_3d = given_mask_pad.unsqueeze(-1).expand(-1, -1, 138)   # (B, T_max, 138)

    return dict(
        given_feat_pad = given_feat_pad,   # (B, T_max, 138)
        given_mask_3d  = given_mask_3d,    # (B, T_max, 138)
        total_lengths  = total_lengths,
        texts_new      = texts_new,
        A_starts       = A_starts,
        B_lens         = B_lens,
        npz_keys       = npz_keys,
        T_max          = T_max,
    )


# ── One batched denoising pass ────────────────────────────────────────────────

def run_one_batch(model, data: dict, enc_hidden: tuple, text_lengths: list[int],
                  device: torch.device, seed: int) -> dict[str, np.ndarray]:
    """Run one full denoising pass over the whole edit batch.

    At every scheduler step the given region is forced back onto the noise level the
    step expects, ``sigma * noise + (1 - sigma) * ground_truth``, using the same noise
    tensor the trajectory started from. This is RePaint-style inpainting and is what
    makes the fullseq baseline usable for editing at all.

    Args:
        model: rfmotion model exposing ``denoiser``, ``scheduler`` and
            ``decode_latent_into_motion``.
        data (dict): Batch built by :func:`prepare_batch`, additionally expected to
            carry ``feature_mean_cpu`` and ``feature_std_cpu`` for the final
            rotroot135 conversion.
        enc_hidden (tuple): Pre-encoded text representations for the ``2N``
            unconditional-then-conditional prompt batch. Shared across runs since the
            prompts never change.
        text_lengths (list[int]): Per-row text token counts matching ``enc_hidden``.
        device (torch.device): Device the denoising runs on.
        seed (int): Seeds the global torch RNG, which selects this run's initial noise.

    Returns:
        dict[str, np.ndarray]: Maps
            ``"<motion_id>|<slot_idx>|<verb_a>|<verb_b>"`` to its newly generated
            region as a ``(B_len, 135)`` float32 rotroot135 array. ``B_len`` is a
            frame count, and root position is relative to the first output frame.
    """
    torch.manual_seed(seed)
    B     = len(data["total_lengths"])
    T_max = data["T_max"]
    tls   = data["total_lengths"]

    given_feat = data["given_feat_pad"].to(device=device, dtype=torch.float32)  # (B, T_max, 138)
    given_mask = data["given_mask_3d"].to(device=device)                         # (B, T_max, 138)

    # Retain the initial noise for every step's given-region mixture.
    noise         = torch.randn((B, T_max, 138), device=device)
    noisy_latents = noise.clone()

    n_steps = model.cfg.model.scheduler.num_demo_steps
    model.scheduler.set_timesteps(num_inference_steps=n_steps, device=device)

    tls_2x = tls + tls   # for CFG batch

    with torch.no_grad():
        for t in model.scheduler.timesteps:
            if t == 0:
                continue

            # CFG: cat [noisy] * 2 → (2B, T_max, 138)
            latent2x = torch.cat([noisy_latents] * 2)

            v_pred = model.denoiser(
                instructions       = None,
                hidden_states      = latent2x,
                timestep           = t,
                text               = enc_hidden,
                text_lengths       = text_lengths,
                hint               = None,
                hint_lengths       = None,
                style              = None,
                style_lengths      = None,
                content            = None,
                content_lengths    = None,
                source_motion      = None,
                source_lengths     = None,
                source_lengths_z   = None,
                target_lengths     = tls_2x,
                target_lengths_z   = tls_2x,
                verb_labels        = None,
                return_dict        = False,
            )[0]                               # (2B, T_max, 138)

            v_uncond, v_cond = v_pred.chunk(2)
            v_pred = v_uncond + model.text_guidance_scale * (v_cond - v_uncond)

            # scheduler step
            noisy_latents = model.scheduler.step(v_pred, t, noisy_latents,
                                                  return_dict=False)[0]

            # Restore the given region to its RePaint mixture at the current sigma.
            sigma_next = model.scheduler.sigmas[model.scheduler.step_index].to(
                device=device, dtype=noisy_latents.dtype
            )
            while sigma_next.ndim < noisy_latents.ndim:
                sigma_next = sigma_next.unsqueeze(-1)

            # The given state is sigma * noise + (1 - sigma) * clean ground truth.
            given_state = sigma_next * noise + (1.0 - sigma_next) * given_feat
            noisy_latents = torch.where(given_mask, given_state, noisy_latents)

    # Decode; vae_type="no" makes this a pass-through operation.
    out = model.decode_latent_into_motion(noisy_latents, tls, tls)  # (B, T_max, 138)

    # Extract each pair's replacement region and convert it to rotroot135.
    results = {}
    mean_cpu = data.get("feature_mean_cpu")
    std_cpu  = data.get("feature_std_cpu")
    for i, key in enumerate(data["npz_keys"]):
        A_s  = data["A_starts"][i]
        B_l  = data["B_lens"][i]
        feat = out[i, A_s : A_s + B_l].cpu()          # (B_len, 138)
        rot135 = feat138_norm_to_rotroot135(feat, mean_cpu, std_cpu)
        results[key] = rot135
    return results


# ── Main workflow ─────────────────────────────────────────────────────────────

def run_inference(args):
    """Run the fullseq edit experiment and write one NPZ per repetition.

    Loads the model, prepares the whole pair set as one padded batch, encodes the
    prompts once (they are identical across repetitions), then repeatedly denoises the
    batch with a different seed per run. Boundary conditioning is explicitly disabled
    in the config, since the fullseq baseline was trained as plain text-to-motion.

    Side effects: creates ``--out-dir`` and writes ``edit_fs_run<NN>.npz`` for each
    run in ``[start_run, n_runs)``, keyed by
    ``"<motion_id>|<slot_idx>|<verb_a>|<verb_b>"``. Prints progress to stdout.

    Each value is a ``float32[B_len, 135]`` rotroot135 array for only the generated
    replacement frames. Pair segments use half-open endpoints in frame units.

    Args:
        args (argparse.Namespace): Parsed options from :func:`parse_args`.
    """
    device, accelerator, cfg_devices = resolve_runtime_device(args.device)

    exp_dir     = Path(args.experiment_dir).resolve()
    config_path = resolve_latest_config(exp_dir)
    ckpt_path   = (Path(args.checkpoint).resolve() if args.checkpoint
                   else resolve_best_checkpoint(exp_dir))

    cfg = load_runtime_config(config_path, Path(args.config_assets).resolve())
    cfg.DEBUG           = False
    cfg.DEVICE          = cfg_devices
    cfg.ACCELERATOR     = accelerator
    cfg.FOLDER_EXP      = str(exp_dir)
    cfg.TRAIN.RESUME    = None
    cfg.TRAIN.PRETRAINED = str(ckpt_path)
    cfg.TEST.CHECKPOINTS = str(ckpt_path)
    cfg.DEMO.CHECKPOINTS = str(ckpt_path)
    cfg.DATASET.CUSTOM138.USE_BOUNDARY_CONDITION = False

    model, datamodule, _, _ = load_model_and_dataset(cfg, ckpt_path, "val", device)
    feature_mean = datamodule.mean.cpu().float()
    feature_std  = datamodule.std.cpu().float()
    print(f"[edit_fs] Model loaded: {ckpt_path.name}")

    # ── Load edit pairs ────────────────────────────────────────────────────────
    with open(args.pairs_json) as f:
        pairs = json.load(f)
    motion_dir = Path(args.motion_dir).resolve()
    print(f"[edit_fs] {len(pairs)} pairs, preparing batch data ...")

    data = prepare_batch(pairs, motion_dir, feature_mean, feature_std)
    data["feature_mean_cpu"] = feature_mean
    data["feature_std_cpu"]  = feature_std
    B     = len(pairs)
    T_max = data["T_max"]
    print(f"[edit_fs] batch B={B}  T_max={T_max}")

    # ── Encode text once and reuse it across all runs ──────────────────────────
    texts_cfg = [""] * B + data["texts_new"]   # uncond + cond
    with torch.no_grad():
        enc_hidden = model.text_encoder(texts_cfg)   # tuple of (2B, 77, D) tensors
    text_lengths = [77] * (2 * B)
    print(f"[edit_fs] Text encoded: {enc_hidden[0].shape}")

    # ── Generate all requested runs ────────────────────────────────────────────
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    for run_id in range(args.start_run, args.n_runs):
        seed = args.seed + run_id * 1000
        results = run_one_batch(model, data, enc_hidden, text_lengths, device, seed)

        npz_path = out_dir / f"edit_fs_run{run_id:02d}.npz"
        np.savez_compressed(str(npz_path), **results)
        print(f"  [run {run_id:02d}] {len(results)} pairs → {npz_path.name}")

    print(f"\n[edit_fs] Done. {args.n_runs} runs × {B} pairs → {out_dir}")


def parse_args():
    """Parse command-line options for the fullseq edit experiment.

    Returns:
        argparse.Namespace: Parsed options.
    """
    p = argparse.ArgumentParser(description="Edit experiment — Fullseq batched inpainting")
    p.add_argument("--experiment-dir",  required=True)
    p.add_argument("--checkpoint",      default=None)
    p.add_argument("--config-assets",   default=str(MOTIONLAB_ROOT / "configs/assets.yaml"))
    p.add_argument("--pairs-json",      required=True)
    p.add_argument("--motion-dir",      default=str(DEFAULT_MOTION_DIR))
    p.add_argument("--n-runs",          type=int, default=20)
    p.add_argument("--start-run",       type=int, default=0,
                   help="First run index to generate; use it to resume an interrupted sweep.")
    p.add_argument("--seed",            type=int, default=42)
    p.add_argument("--out-dir",         required=True)
    p.add_argument("--device",          default="auto")
    return p.parse_args()


if __name__ == "__main__":
    run_inference(parse_args())
