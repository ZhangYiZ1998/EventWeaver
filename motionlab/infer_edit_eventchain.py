#!/usr/bin/env python3
"""
infer_edit_eventchain.py

EXP4 mid-sequence motion editing — Event Chain baseline inference.

Inputs are an experiment config/checkpoint, an event document, ground-truth
motion16 ``.npy`` files, and either sampled or pre-built edit pairs. The event
document is currently read even when ``--pairs-json`` is supplied. Pair
``seg_a``/``seg_b`` values are zero-based, half-open ``[start, end)`` frame
intervals; their differences determine replacement lengths in frames.

For each edit pair (source motion, slot holding event A, replacement event B):
  1. load the ground-truth long motion sequence
  2. reserve event B's duration in place of event A's region
  3. generate that region with two-sided boundary inpainting, conditioned on the
     tail frames of the preceding ground truth and the head frames of the
     following ground truth
  4. the result is meant to be recomposed as pre_A_GT + generated_B + post_A_GT

The model operates on normalized CUSTOM138 ``float32[T, 138]`` features
(22 joints x 6D rotation, root position xyz, root velocity xyz). Output is one
NPZ per run with schema
``{"{motion_id}|{slot_idx}|{verb_a}|{verb_b}": float32[B_len, 135]}``. Values
contain only the newly generated B region in denormalized rotroot135 format
(132 rotation channels plus root position xyz); the root position is relative to
the first generated frame. Failed pairs are warned about and omitted from that
run. If pairs are sampled, ``edit_pairs.json`` is also written.

Typical usage:
  python infer_edit_eventchain.py \\
    --experiment-dir experiments/rfmotion_seperate/custom138_text_baseline_2gpu \\
    --event-doc /path/to/edit_experiment_event_doc.json \\
    --out-dir /path/to/edit_results/eventchain \\
    --n-pairs 50 --n-runs 20 --device cuda
"""
from __future__ import annotations

import argparse
import json
import random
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

from infer_custom138_examples import (  # noqa: E402
    _align_custom138_feature_clip_start,
    _normalize_lengths,
    load_model_and_dataset,
    load_root_predictor_v3,
    resolve_best_checkpoint,
    resolve_inference_mode,
    resolve_latest_config,
    resolve_runtime_device,
    resolve_smpl_model_path,
    ROOT_PREDICTOR_V1_CFG,
    ROOT_PREDICTOR_V3_CKPT,
    ROOT_PREDICTOR_HUMAN3D_MEAN,
    ROOT_PREDICTOR_HUMAN3D_STD,
)
from rfmotion.data.Custom138 import _motion16_to_138

# ── Default paths ─────────────────────────────────────────────────────────────
DEFAULT_EVENT_DOC = DATASETS_ROOT / "thesis/edit_workspace/edit_experiment_event_doc.json"
DEFAULT_MOTION_DIR = DATASETS_ROOT / "HumanML3D/single_motionnew"

# Match chain generation's number of context frames on either side.
BOUNDARY_FRAMES = 8

# Restrict replacement-to-source duration ratios when sampling event B.
DURATION_RATIO_MIN = 0.5
DURATION_RATIO_MAX = 2.5

# Coarse lower- and upper-body vocabularies used for compatibility filtering.
_LOWER_PARTS = {"lleg", "rleg", "lfoot", "rfoot", "pelvis", "leg"}
_UPPER_PARTS = {"lhand", "rhand", "larm", "rarm", "hand", "arm"}


def _body_part_category(parts_hint: list[str]) -> str:
    """Classify an event's body-part hints into a coarse category.

    Args:
        parts_hint (list[str]): Part tags attached to an event slot, e.g.
            ``["lleg", "rfoot"]``.

    Returns:
        str: ``"lower"`` when only lower-body tags are present, ``"upper"`` when only
            upper-body tags are, and ``"whole"`` when both or neither are.
    """
    tags = {p.lower() for p in parts_hint}
    has_lower = bool(tags & _LOWER_PARTS)
    has_upper = bool(tags & _UPPER_PARTS)
    if has_lower and not has_upper:
        return "lower"
    if has_upper and not has_lower:
        return "upper"
    return "whole"


def _parts_compatible(cat_a: str, cat_b: str) -> bool:
    """Reject edit pairs that swap a purely lower-body event for a purely upper-body one.

    Such swaps would leave the surrounding locomotion unexplained, so they are
    excluded from the edit benchmark.

    Args:
        cat_a (str): Category of the event being replaced.
        cat_b (str): Category of the replacement event.

    Returns:
        bool: False only for the two pure lower/upper cross-swaps, True otherwise.
    """
    if cat_a == "lower" and cat_b == "upper":
        return False
    if cat_a == "upper" and cat_b == "lower":
        return False
    return True


# ── Data-loading helpers ──────────────────────────────────────────────────────

def load_gt_motion_norm(motion_id: str, mean: torch.Tensor, std: torch.Tensor,
                        motion_dir: Path) -> torch.Tensor:
    """Load a ground-truth motion from disk as normalized 138D features.

    Args:
        motion_id (str): Motion file stem, e.g. ``"000635"``.
        mean (torch.Tensor): Dataset mean, broadcastable to ``(138,)``.
        std (torch.Tensor): Dataset std.
        motion_dir (Path): Directory holding ``<motion_id>.npy`` motion16 arrays
            with shape ``(T, >=22, >=16)``. ``T`` is measured in frames.

    Returns:
        torch.Tensor: Shape ``(T, 138)`` float32 CPU tensor of normalized CUSTOM138
            features: 132 joint rot6d channels, root position xyz, and root velocity
            xyz.

    Raises:
        FileNotFoundError: If the motion file does not exist.
    """
    path = motion_dir / f"{motion_id}.npy"
    motion16 = np.load(str(path)).astype(np.float32)  # (T, >=22, >=16)
    feat138 = _motion16_to_138(motion16)               # (T, 138)
    mean_np = mean.view(-1).cpu().numpy()
    std_np  = std.view(-1).cpu().numpy()
    feat_norm = (feat138 - mean_np) / std_np
    return torch.from_numpy(feat_norm).float()         # (T, 138)


def feat138_norm_to_rotroot135(feat_norm: torch.Tensor,
                                mean: torch.Tensor, std: torch.Tensor) -> np.ndarray:
    """Convert normalized 138D features into the rotroot135 evaluation format.

    Args:
        feat_norm (torch.Tensor): Shape ``(T, 138)`` normalized CUSTOM138 tensor;
            ``T`` is a frame count and channels are 132 joint rot6d values, root
            position xyz, and root velocity xyz.
        mean (torch.Tensor): Dataset mean, broadcastable to 138 channels.
        std (torch.Tensor): Dataset standard deviation, broadcastable to 138 channels.

    Returns:
        np.ndarray: Shape ``(T, 135)`` float32, denormalized: 132 rot6d channels
            followed by a root position made relative to the first frame. The root
            velocity channels are dropped.
    """
    m = mean.view(-1)[:138]
    s = std.view(-1)[:138]
    feat_denorm = (feat_norm.float().cpu() * s.cpu() + m.cpu())  # (T, 138)
    rot6d    = feat_denorm[:, :132].numpy().astype(np.float32)
    root_pos = feat_denorm[:, 132:135].numpy().astype(np.float32)
    root_rel = root_pos - root_pos[:1]
    return np.concatenate([rot6d, root_rel], axis=1)  # (T, 135)


# ── Edit-pair construction ────────────────────────────────────────────────────

def build_edit_pairs(doc: dict, n_pairs: int, seed: int = 42) -> list[dict]:
    """Sample edit pairs (an event slot to replace, and the event to put in it).

    Source slots are traversed in a seeded random order. The implementation first
    performs a stable context-based sort, but then shuffles the entire pool, so that
    sort does not preserve a bilateral-context priority. A replacement candidate
    must come from a different motion, use a different verb,
    have a compatible body-part category, and have a duration within
    ``[DURATION_RATIO_MIN, DURATION_RATIO_MAX]`` times the replaced event's. Each
    (source slot, donor slot) combination is used at most once, and the loop stops
    early if the pool runs out before ``n_pairs`` pairs are collected.

    Args:
        doc (dict): Event document with a ``samples`` list, each sample carrying
            ``motion_id``, ``line_idx``, ``caption``, ``n_frames`` and ``slots``.
            Each slot supplies ``seg=[start, end)`` in zero-based frame units,
            ``slot_idx``, ``verb``, ``local_text``, ``parts_hint``, ``word_start``,
            ``word_end``, ``has_pre`` and ``has_post``. Word endpoints are inclusive.
        n_pairs (int): Maximum number of pairs to build.
        seed (int): Seed for the local RNG driving shuffling and candidate choice.
            Defaults to 42.

    Returns:
        list[dict]: Pair records, each holding the source event
            (``src_motion_id``, ``slot_idx``, ``verb_a``, ``seg_a``, ``local_text_a``,
            surrounding-context flags) and the donor event (``dst_motion_id``,
            ``verb_b``, ``seg_b``, ``local_text_b``). For example::

                {
                    "src_motion_id": "000635",   # motion containing event A
                    "src_line_idx": "line0",
                    "src_caption": "...",
                    "src_n_frames": 80,
                    "slot_idx": 0,               # slot being replaced, in time order
                    "verb_a": "bend",
                    "seg_a": [24, 54],           # [start, end) frame range of event A
                    "local_text_a": "...",
                    "word_start_a": 3,
                    "word_end_a": 6,             # inclusive caption-token endpoint
                    "dst_motion_id": "001267",   # motion event B is taken from
                    "dst_line_idx": "line0",
                    "dst_slot_idx": 1,
                    "verb_b": "walk",
                    "seg_b": [0, 100],
                    "local_text_b": "...",
                }
    """
    rng = random.Random(seed)
    samples = doc["samples"]

    # Build a pool of (sample, slot) candidates from every motion.
    all_slots = []
    for s in samples:
        for slot in s["slots"]:
            all_slots.append((s, slot))

    pairs = []
    attempts = 0
    tried_pairs: set[tuple] = set()

    # A full-pool shuffle follows, so this initial context ordering does not survive.
    def priority(x):
        _, slot = x
        return (0 if (slot["has_pre"] and slot["has_post"]) else 1)

    all_slots_sorted = sorted(all_slots, key=priority)
    slot_pool = all_slots_sorted.copy()
    rng.shuffle(slot_pool)

    for src_sample, src_slot in slot_pool:
        if len(pairs) >= n_pairs:
            break

        src_mid  = src_sample["motion_id"]
        verb_a   = src_slot["verb"]
        seg_a    = src_slot["seg"]
        len_a    = seg_a[1] - seg_a[0]
        cat_a    = _body_part_category(src_slot["parts_hint"])

        # Event B must differ in motion/verb and satisfy part and duration filters.
        candidates = []
        for dst_sample, dst_slot in all_slots:
            if dst_sample["motion_id"] == src_mid:
                continue
            verb_b = dst_slot["verb"]
            if verb_b == verb_a:
                continue
            seg_b = dst_slot["seg"]
            len_b = seg_b[1] - seg_b[0]
            if len_a == 0:
                continue
            ratio = len_b / len_a
            if not (DURATION_RATIO_MIN <= ratio <= DURATION_RATIO_MAX):
                continue
            cat_b = _body_part_category(dst_slot["parts_hint"])
            if not _parts_compatible(cat_a, cat_b):
                continue
            pair_key = (src_mid, src_slot["slot_idx"], dst_sample["motion_id"], dst_slot["slot_idx"])
            if pair_key in tried_pairs:
                continue
            candidates.append((dst_sample, dst_slot, pair_key))

        if not candidates:
            continue

        dst_sample, dst_slot, pair_key = rng.choice(candidates)
        tried_pairs.add(pair_key)

        pairs.append({
            "src_motion_id":  src_mid,
            "src_line_idx":   src_sample["line_idx"],
            "src_caption":    src_sample["caption"],
            "src_n_frames":   src_sample["n_frames"],
            "slot_idx":       src_slot["slot_idx"],
            "verb_a":         verb_a,
            "seg_a":          seg_a,
            "local_text_a":   src_slot["local_text"],
            "word_start_a":   src_slot["word_start"],
            "word_end_a":     src_slot["word_end"],
            "has_pre":        src_slot["has_pre"],
            "has_post":       src_slot["has_post"],
            "cat_a":          cat_a,
            "dst_motion_id":  dst_sample["motion_id"],
            "dst_line_idx":   dst_sample["line_idx"],
            "dst_slot_idx":   dst_slot["slot_idx"],
            "verb_b":         dst_slot["verb"],
            "seg_b":          dst_slot["seg"],
            "local_text_b":   dst_slot["local_text"],
            "cat_b":          _body_part_category(dst_slot["parts_hint"]),
        })

    print(f"[build_pairs] Generated {len(pairs)} / {n_pairs} requested pairs")
    return pairs


# ── Aligned inpainting generation ─────────────────────────────────────────────

def generate_aligned_inpaint(
    model,
    text_b: str,
    verb_b: str,
    B_length: int,
    prefix_feat_norm: torch.Tensor | None,  # (Lp, 138) normalized, world coords
    suffix_feat_norm: torch.Tensor | None,  # (Ls, 138) normalized, world coords
    feature_mean: torch.Tensor,
    feature_std: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Generate a replacement event constrained by both its preceding and following context.

    A canvas of ``Lp + B_length + Ls`` frames is denoised with RePaint-style clamping
    applied per channel at every step:

    * the prefix is clamped on all 138 channels, after being re-anchored with
      ``align_start`` so it matches the training-time start convention and the model
      can continue the body pose correctly;
    * the replacement region is left completely free;
    * the suffix is clamped only on the non-root joint angles (channels 6:132). Its
      root rotation and root position/velocity are left free, because where the
      suffix ends up depends on the trajectory the replacement actually generates and
      cannot be known in advance.

    Classifier-free guidance is applied manually with an empty prompt paired against
    ``text_b``. Verb-LoRA labels are attached opportunistically: if the model does not
    expose the label helpers, or they fail, generation proceeds unconditioned on verb.

    Args:
        model: rfmotion model exposing ``denoiser``, ``scheduler`` and ``text_encoder``.
        text_b (str): Prompt describing the replacement event.
        verb_b (str): Verb label of the replacement event, for LoRA selection.
        B_length (int): Number of frames to generate for the replacement.
        prefix_feat_norm (torch.Tensor, optional): Shape ``(Lp, 138)`` float32.
            Normalized CUSTOM138
            ground-truth frames immediately before the replaced region, in world
            coordinates. None when the replaced event starts the sequence.
        suffix_feat_norm (torch.Tensor, optional): Shape ``(Ls, 138)`` float32.
            Normalized CUSTOM138
            ground-truth frames immediately after the replaced region. None when the
            replaced event ends the sequence.
        feature_mean (torch.Tensor): Dataset mean.
        feature_std (torch.Tensor): Dataset std.
        device (torch.device): Device the denoising runs on.

    Returns:
        torch.Tensor: Shape ``(B_length, 138)`` float32 CPU tensor of normalized
            CUSTOM138 features for the replacement region only, expressed in the
            re-anchored coordinate frame in which frame 0 continues directly from
            the aligned prefix. ``B_length``, ``Lp`` and ``Ls`` are frame counts.
    """
    Lp = prefix_feat_norm.shape[0] if prefix_feat_norm is not None else 0
    Ls = suffix_feat_norm.shape[0] if suffix_feat_norm is not None else 0
    total_len = Lp + B_length + Ls
    feat_dim = 138

    # ── 1. align_start prefix ────────────────────────────────────────────────
    if prefix_feat_norm is not None and Lp > 0:
        prefix_aligned = _align_custom138_feature_clip_start(
            prefix_feat_norm.to(device=feature_mean.device, dtype=feature_mean.dtype),
            feature_mean, feature_std,
        ).to(device=device, dtype=torch.float32)
    else:
        prefix_aligned = None

    # ── 2. given_feat + per-channel mask ────────────────────────────────────
    given_feat = torch.zeros((1, total_len, feat_dim), dtype=torch.float32, device=device)
    given_mask = torch.zeros((1, total_len, feat_dim), dtype=torch.bool, device=device)

    # Clamp every CUSTOM138 channel in the prefix.
    if prefix_aligned is not None:
        given_feat[0, :Lp] = prefix_aligned
        given_mask[0, :Lp, :] = True

    # Leave every channel in region B free for the model to generate.

    # Clamp only the suffix's 21 non-root joint rotations in channels [6:132].
    if suffix_feat_norm is not None and Ls > 0:
        sf = suffix_feat_norm.to(device=device, dtype=torch.float32)
        s_start = Lp + B_length
        given_feat[0, s_start:s_start + Ls] = sf
        given_mask[0, s_start:s_start + Ls, 6:132] = True

    # ── 3. Encode text ────────────────────────────────────────────────────────
    encoder_hidden_states = model.text_encoder(["", text_b])
    text_lengths = [77, 77]

    # ── 4. verb labels ───────────────────────────────────────────────────────
    verb_labels_2x = None
    if hasattr(model, "_normalize_batch_verb_labels"):
        try:
            vl = model._normalize_batch_verb_labels([[verb_b]], expected_batch_size=1)
            if hasattr(model, "_repeat_verb_labels"):
                verb_labels_2x = model._repeat_verb_labels(vl, 2)
        except Exception:
            pass

    # ── 5. Denoise with RePaint-style per-channel clamping ────────────────────
    noise = torch.randn((1, total_len, feat_dim), dtype=torch.float32, device=device)
    noisy_latents = noise.clone()
    n_steps = model.cfg.model.scheduler.num_demo_steps
    model.scheduler.set_timesteps(num_inference_steps=n_steps, device=device)
    tls = [total_len]
    tls_2x = tls + tls

    with torch.no_grad():
        for t in model.scheduler.timesteps:
            if t == 0:
                continue
            latent2x = torch.cat([noisy_latents] * 2)
            v_pred = model.denoiser(
                instructions=None,
                hidden_states=latent2x,
                timestep=t,
                text=encoder_hidden_states,
                text_lengths=text_lengths,
                hint=None, hint_lengths=None,
                style=None, style_lengths=None,
                content=None, content_lengths=None,
                source_motion=None, source_lengths=None, source_lengths_z=None,
                target_lengths=tls_2x,
                target_lengths_z=tls_2x,
                verb_labels=verb_labels_2x,
                return_dict=False,
            )[0]
            v_uncond, v_cond = v_pred.chunk(2)
            v_pred = v_uncond + model.text_guidance_scale * (v_cond - v_uncond)
            noisy_latents = model.scheduler.step(v_pred, t, noisy_latents, return_dict=False)[0]
            # per-channel RePaint clamping
            sigma_next = model.scheduler.sigmas[model.scheduler.step_index].to(
                device=device, dtype=noisy_latents.dtype,
            )
            while sigma_next.ndim < noisy_latents.ndim:
                sigma_next = sigma_next.unsqueeze(-1)
            given_state = sigma_next * noise + (1.0 - sigma_next) * given_feat
            noisy_latents = torch.where(given_mask, given_state, noisy_latents)

    # ── 6. Decode and extract region B ────────────────────────────────────────
    out = model.decode_latent_into_motion(noisy_latents, tls, tls)
    return out[0, Lp:Lp + B_length].cpu()  # (B_length, 138)


# ── Main inference loop ───────────────────────────────────────────────────────

def run_inference(args):
    """Run the event-chain edit experiment and write one NPZ per repetition.

    Loads the model and unconditionally reads ``--event-doc`` before building or
    loading the edit pairs. Supplying ``--pairs-json`` therefore does not remove the
    event-document input requirement. For each of ``n_runs``
    repetitions regenerates every pair's replacement event with two-sided boundary
    inpainting and stores it in rotroot135 form. Each repetition reseeds the global
    torch/numpy RNGs so the runs differ but stay reproducible.

    Only the newly generated region is stored; re-attaching it to the surrounding
    ground-truth context is left to the evaluation stage, which applies the rigid
    transform. A pair that raises during generation is reported as a warning and left
    out of that run's NPZ, so run files may contain fewer entries than there are pairs.

    Side effects: creates ``--out-dir``, writes ``edit_pairs.json`` when pairs were
    built rather than loaded, and writes ``edit_ec_run<NN>.npz`` per repetition, keyed
    by ``"<motion_id>|<slot_idx>|<verb_a>|<verb_b>"``. Prints progress to stdout.

    Each NPZ value is a ``float32[B_len, 135]`` rotroot135 array. The pair key is
    ``"<motion_id>|<slot_idx>|<verb_a>|<verb_b>"``; segment endpoints in pair
    records are half-open frame indices. Generation exceptions are caught per pair,
    printed, and omitted rather than aborting the run.

    Args:
        args (argparse.Namespace): Parsed options from :func:`parse_args`.
    """
    device, accelerator, cfg_devices = resolve_runtime_device(args.device)

    exp_dir      = Path(args.experiment_dir).resolve()
    config_path  = resolve_latest_config(exp_dir)
    ckpt_path    = Path(args.checkpoint).resolve() if args.checkpoint else resolve_best_checkpoint(exp_dir)

    # ── load model ────────────────────────────────────────────────────────────
    from infer_custom138_examples import load_runtime_config
    from omegaconf import OmegaConf
    cfg = load_runtime_config(config_path, Path(args.config_assets).resolve())
    cfg.DEBUG = False
    cfg.DEVICE = cfg_devices
    cfg.ACCELERATOR = accelerator
    cfg.FOLDER_EXP = str(exp_dir)
    cfg.TRAIN.RESUME = None
    cfg.TRAIN.PRETRAINED = str(ckpt_path)
    cfg.TEST.CHECKPOINTS = str(ckpt_path)
    cfg.DEMO.CHECKPOINTS = str(ckpt_path)
    cfg.DATASET.CUSTOM138.USE_BOUNDARY_CONDITION = True

    model, datamodule, dataset, checkpoint_meta = load_model_and_dataset(
        cfg, ckpt_path, "val", device
    )
    feature_mean = datamodule.mean.to(device=device, dtype=torch.float32)
    feature_std  = datamodule.std.to(device=device, dtype=torch.float32)
    print(f"[edit_ec] Model loaded from {ckpt_path.name}")

    # ── load event doc ────────────────────────────────────────────────────────
    event_doc_path = Path(args.event_doc).resolve()
    with event_doc_path.open() as f:
        doc = json.load(f)

    # ── build / load pairs ────────────────────────────────────────────────────
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs_path = out_dir / "edit_pairs.json"

    if args.pairs_json:
        with open(args.pairs_json) as f:
            pairs = json.load(f)
        print(f"[edit_ec] Loaded {len(pairs)} pairs from {args.pairs_json}")
    else:
        pairs = build_edit_pairs(doc, args.n_pairs, seed=args.seed)
        pairs_path.write_text(json.dumps(pairs, indent=2, ensure_ascii=False))
        print(f"[edit_ec] Saved pairs → {pairs_path}")

    motion_dir = Path(args.motion_dir).resolve()

    # ── inference: N_RUNS × len(pairs) ───────────────────────────────────────
    for run_id in range(args.n_runs):
        torch.manual_seed(args.seed + run_id * 1000)
        np.random.seed(args.seed + run_id * 1000)
        run_results = {}   # key → (B_len, 135) float32

        for pair in pairs:
            src_mid  = pair["src_motion_id"]
            seg_a    = pair["seg_a"]        # Half-open [A_start, A_end) frame range.
            seg_b    = pair["seg_b"]
            verb_b   = pair["verb_b"]
            text_b   = pair["local_text_b"]
            A_start, A_end = seg_a[0], seg_a[1]
            B_length = seg_b[1] - seg_b[0]

            npz_key = f"{src_mid}|{pair['slot_idx']}|{pair['verb_a']}|{verb_b}"

            try:
                # Load the ground-truth motion as normalized CUSTOM138 features.
                gt_feat = load_gt_motion_norm(src_mid, feature_mean, feature_std, motion_dir)
                T_gt = gt_feat.shape[0]

                # Extract up to BOUNDARY_FRAMES of context on each available side.
                prefix_start = max(0, A_start - BOUNDARY_FRAMES)
                prefix_feat  = gt_feat[prefix_start:A_start] if A_start > 0 else None

                suffix_end   = min(T_gt, A_end + BOUNDARY_FRAMES)
                suffix_feat  = gt_feat[A_end:suffix_end] if A_end < T_gt else None

                # Generate B using an aligned prefix and body-pose-only suffix context.
                B_feat = generate_aligned_inpaint(
                    model=model,
                    text_b=text_b,
                    verb_b=verb_b,
                    B_length=B_length,
                    prefix_feat_norm=prefix_feat,
                    suffix_feat_norm=suffix_feat,
                    feature_mean=feature_mean,
                    feature_std=feature_std,
                    device=device,
                )

                # Convert to rotroot135 with B[0]'s root position as the local origin.
                # Evaluation rigidly stitches this local segment back into world space.
                rot135 = feat138_norm_to_rotroot135(B_feat, feature_mean, feature_std)
                run_results[npz_key] = rot135

            except Exception as e:
                print(f"  [WARN] {npz_key}: {e}")

        # Persist this run even if per-pair failures left it incomplete.
        npz_path = out_dir / f"edit_ec_run{run_id:02d}.npz"
        np.savez_compressed(str(npz_path), **{k: v for k, v in run_results.items()})
        print(f"  [run {run_id:02d}] {len(run_results)} pairs → {npz_path.name}")

    print(f"\n[edit_ec] Done. {args.n_runs} runs × {len(pairs)} pairs → {out_dir}")


def parse_args():
    """Parse command-line options for the event-chain edit experiment.

    Returns:
        argparse.Namespace: Parsed options.
    """
    p = argparse.ArgumentParser(description="Edit experiment — Event Chain bilateral inpainting")
    p.add_argument("--experiment-dir", required=True)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--config-assets", default=str(MOTIONLAB_ROOT / "configs/assets.yaml"))
    p.add_argument("--event-doc", default=str(DEFAULT_EVENT_DOC))
    p.add_argument("--motion-dir", default=str(DEFAULT_MOTION_DIR))
    p.add_argument("--pairs-json", default=None,
                   help="Pre-built edit pairs JSON. When omitted, pairs are sampled from the event doc.")
    p.add_argument("--n-pairs",  type=int, default=50)
    p.add_argument("--n-runs",   type=int, default=20)
    p.add_argument("--seed",     type=int, default=42)
    p.add_argument("--out-dir",  required=True)
    p.add_argument("--device",   default="auto")
    return p.parse_args()


if __name__ == "__main__":
    run_inference(parse_args())
