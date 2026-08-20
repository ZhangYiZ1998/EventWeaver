"""Batch inference: MoLingo EVENT model -> exp3 parallel event generation.

Task: 18 formal pairs (val15+test3, thesis/parallel_eval_sublibrary_raw30v3.json)
+ 20 custom demo pairs each describe TWO simultaneous actions (a lower-body verb
and an upper-body verb happening at once, e.g. "walk" + "wave"). MoLingo fullseq
exp3 (infer_molingo_exp3_parallel_batch.py) handles this by feeding one combined
"X while Y" sentence in a single shot -- valid there because fullseq was trained
on full captions.

The EVENT model was only ever trained on short verb-phrase local_text clips (see
exp2/exp4's docstrings for the same constraint), so it cannot parse a combined
"while" sentence either. Unlike exp2/exp4, this does NOT need any new clamp/mask
mechanism: MotionLab's own event baseline already solved exactly this problem in
MotionLab/export_parallel_eventchain_npz.py with a "generate twice, blend by body
part" strategy that is completely model-agnostic (it only touches 138D feature
tensors + active_parts labels). This script reuses that pipeline verbatim:

  1. sample_tokens(lower_text) -> full-body motion A (plain generation, no clamp)
  2. sample_tokens(upper_text) -> full-body motion B (plain generation, no clamp)
  3. decode both -> 136D -> reassemble_138 -> smooth -> root predictor (each independently)
  4. _blend_parallel_features (MotionLab/infer_custom138_freetext_chain.py): A
     contributes lower/root channels, B contributes only its active_parts (hands)
  5. root predictor AGAIN on the blended result (blending changes the pose, so the
     trajectory must be recomputed) -> _feats_to_rotroot135

All of steps 3-5's helper functions (smooth_temporal_features,
reconstruct_root_predictor_trajectory_joints, _replace_custom138_feature_root_positions,
_blend_parallel_features, _feats_to_rotroot135) are imported directly from
MotionLab -- not reimplemented. MolingoDecodePipeline's mean138/std138/smpl_model/
root_runtime already use MotionLab's exact custom138 Mean.npy/Std.npy and root
predictor v3 config, so these functions are drop-in compatible with MoLingo's
reassembled 138D features.

Output:
  A. 18 formal pairs (GT length): {out_dir}/mol_event_exp3_18pairs_seed{seed}_run{NN}.npz
     key = "{motion_id}::txt00"  val = (T,135) rotroot135  (T = GT motion length)
  B. 20 custom demo pairs (150 frames fixed, lower_text/upper_text columns reused
     from infer_molingo_exp3_parallel_batch.py::CUSTOM_PAIRS):
     {out_dir}/mol_event_exp3_demo20_seed{seed}_run{NN}.npz
     key = "{pair_id}::txt00"  val = (150,135) rotroot135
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
from molingo_decode_pipeline import MolingoDecodePipeline

# MotionLab body-part blend + root predictor helpers (reused, not reimplemented)
from infer_custom138_examples import (
    smooth_temporal_features,
    reconstruct_root_predictor_trajectory_joints,
    _replace_custom138_feature_root_positions,
)
from infer_custom138_freetext_chain import _blend_parallel_features
from export_custom138_testset_eval_npz import _feats_to_rotroot135

# reuse the fullseq exp3 script's already-authored 20-pair demo table
# (pair_id, lower_verb, lower_text, upper_verb, upper_text, fullseq_text, num_frames)
from infer_molingo_exp3_parallel_batch import CUSTOM_PAIRS

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# ── constants ─────────────────────────────────────────────────────────────────
CKPT_DIR   = REPO / "mogen/checkpoints/ms"
VAE_CKPT   = CKPT_DIR / "vae_custom138_l2_2_32_1024_d3_kl_1e-05_cos_0.0/model/net_best_fid.ckpt"
GEN_CKPT   = CKPT_DIR / "molingo_event_large_vae_custom138_136d/model/best.pth"
MOTION_DIR = DATASETS / "HumanML3D/single_motionnew"
SUBLIB     = DATASETS / "thesis/parallel_eval_sublibrary_raw30v3.json"
VAL_CACHE  = DATASETS / "animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_val.json"
TEST_CACHE = DATASETS / "animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_test.json"
OUT_DIR    = MOTIONLAB / "vis/molingo_exp3_event"

MODEL_SIZE    = "large"
VAE_EMBED     = 32
TOKEN_SIZE    = 150
DS_RATE       = 2
MAX_FRAMES    = TOKEN_SIZE * DS_RATE   # 300
STD_FACTOR    = 1.0
SMOOTH_WINDOW = 9
SMOOTH_PASSES = 1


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
    ema_sd = ckpt["model_ema"]
    cur_sd = model.state_dict()
    for name in cur_sd:
        if name in ema_sd:
            cur_sd[name] = ema_sd[name]
    model.load_state_dict(cur_sd, strict=False)
    model.eval()
    print(f"[exp3_event] event model loaded from epoch {ckpt['epoch']}, EMA active")
    return model


# ── pair / event-info construction (mirrors export_parallel_eventchain_npz.py) ──

def load_formal_18pairs() -> list[dict]:
    data = json.loads(SUBLIB.read_text())
    pairs = [
        p for p in data["pairs"]
        if p["split"] == "val"
        or (p["split"] == "test" and p.get("source_line_idx", 999) == 0)
    ]
    assert len(pairs) == 18, f"Expected 18 formal pairs, got {len(pairs)}"
    return pairs


def build_18pair_items() -> list[dict]:
    pairs = load_formal_18pairs()
    val_cache  = json.loads(VAL_CACHE.read_text())["items"]
    test_cache = json.loads(TEST_CACHE.read_text())["items"]
    all_cache  = {**val_cache, **test_cache}

    items = []
    for p in pairs:
        mid = p["motion_id"]
        lce = all_cache.get(p["lower"]["cache_key"], {})
        uce = all_cache.get(p["upper"]["cache_key"], {})
        mpath = MOTION_DIR / f"{mid}.npy"
        T = int(np.load(mpath, mmap_mode="r").shape[0])
        items.append(dict(
            key=f"{mid}::txt00",
            lower_text=p["lower"]["local_text"],
            upper_text=p["upper"]["local_text"],
            lower_parts=lce.get("event", {}).get("parts_hint", ["lower"]),
            upper_parts=uce.get("event", {}).get("parts_hint", ["lhand", "rhand"]),
            length=T,
        ))
    return items


def build_demo20_items() -> list[dict]:
    items = []
    for pair_id, _lv, lower_text, _uv, upper_text, _fs_text, num_frames in CUSTOM_PAIRS:
        items.append(dict(
            key=f"{pair_id}::txt00",
            lower_text=lower_text,
            upper_text=upper_text,
            lower_parts=["lower"],
            upper_parts=["lhand", "rhand"],
            length=int(num_frames),
        ))
    return items


# ── plain text-to-motion generation (no clamping) -> feat136 per item ──────────

@torch.no_grad()
def generate_feat136_batch(model, pipeline: MolingoDecodePipeline, texts: list[str],
                           lengths: list[int], cfg: float, device: torch.device) -> list[torch.Tensor]:
    """Generate len(texts) motions, return list of (T_i, 136) feat136 tensors
    trimmed to each item's own (DS_RATE-aligned) target length."""
    m_lens_list = []
    for T in lengths:
        L = (T // DS_RATE) * DS_RATE
        L = max(L, DS_RATE * 4)
        L = min(L, MAX_FRAMES)
        m_lens_list.append(L)

    m_lens = torch.tensor(m_lens_list, device=device)
    tokens = model.sample_tokens(
        bsz=len(texts), m_lens=m_lens, cfg=cfg, cfg_schedule="constant",
        labels=texts, temperature=1.0, device=device, acc_ratio=1,
    )
    feat136_batch = pipeline.vae.decode(tokens.to(pipeline.device) / pipeline.std_factor)  # (B, T_dec, 136)
    return [feat136_batch[i, :m_lens_list[i]] for i in range(len(texts))]


# ── per-pair blend (mirrors export_parallel_eventchain_npz.py's per-item body) ──

def apply_root(feat138_sm: torch.Tensor, pipeline: MolingoDecodePipeline) -> torch.Tensor:
    _, root_traj, _ = reconstruct_root_predictor_trajectory_joints(
        feat138_sm, pipeline.mean138, pipeline.std138, pipeline.smpl_model, pipeline.root_runtime
    )
    return _replace_custom138_feature_root_positions(
        feat138_sm, root_traj, pipeline.mean138, pipeline.std138
    )


def blend_one_pair(lower_feat136: torch.Tensor, upper_feat136: torch.Tensor,
                   lower_parts: list[str], upper_parts: list[str],
                   pipeline: MolingoDecodePipeline) -> np.ndarray:
    lower_138 = pipeline.reassemble_138(lower_feat136)
    upper_138 = pipeline.reassemble_138(upper_feat136)

    lower_sm, _ = smooth_temporal_features(lower_138, SMOOTH_WINDOW, SMOOTH_PASSES)
    upper_sm, _ = smooth_temporal_features(upper_138, SMOOTH_WINDOW, SMOOTH_PASSES)

    lower_final = apply_root(lower_sm, pipeline)
    upper_final = apply_root(upper_sm, pipeline)

    blended = _blend_parallel_features([
        ({"active_parts": lower_parts}, lower_final),
        ({"active_parts": upper_parts}, upper_final),
    ])

    _, root_traj_b, _ = reconstruct_root_predictor_trajectory_joints(
        blended, pipeline.mean138, pipeline.std138, pipeline.smpl_model, pipeline.root_runtime
    )
    rotroot135 = _feats_to_rotroot135(blended, pipeline.mean138, pipeline.std138, root_traj_b)
    return rotroot135.astype(np.float32)


@torch.no_grad()
def run_one_group(model, pipeline: MolingoDecodePipeline, items: list[dict],
                  cfg: float, batch_size: int, device: torch.device) -> dict[str, np.ndarray]:
    results: dict[str, np.ndarray] = {}
    for start in range(0, len(items), batch_size):
        batch = items[start:start + batch_size]
        lower_texts = [it["lower_text"] for it in batch]
        upper_texts = [it["upper_text"] for it in batch]
        lengths     = [it["length"] for it in batch]

        lower_feats = generate_feat136_batch(model, pipeline, lower_texts, lengths, cfg, device)
        upper_feats = generate_feat136_batch(model, pipeline, upper_texts, lengths, cfg, device)

        for it, lf, uf in zip(batch, lower_feats, upper_feats):
            rotroot135 = blend_one_pair(lf, uf, it["lower_parts"], it["upper_parts"], pipeline)
            results[it["key"]] = rotroot135
    return results


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="MoLingo EVENT exp3 parallel batch inference")
    ap.add_argument("--batch_size", type=int, default=18)
    ap.add_argument("--cfg",        type=float, default=4.0)
    ap.add_argument("--repeat",     type=int,   default=10)
    ap.add_argument("--start_run",  type=int,   default=0)
    ap.add_argument("--seed",       type=int,   default=300)
    ap.add_argument("--n_18pairs",  type=int,   default=0, help="0 = all 18; else first N (debug)")
    ap.add_argument("--n_demo",     type=int,   default=0, help="0 = all 20; else first N (debug)")
    ap.add_argument("--out_dir",    default="")
    ap.add_argument("--cpu",        action="store_true")
    args = ap.parse_args()

    fixseed(args.seed)
    device = torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[exp3_event] repeat={args.repeat} start_run={args.start_run} device={device}")

    items_18 = build_18pair_items()
    items_20 = build_demo20_items()
    if args.n_18pairs > 0:
        items_18 = items_18[:args.n_18pairs]
    if args.n_demo > 0:
        items_20 = items_20[:args.n_demo]
    print(f"[exp3_event] {len(items_18)} formal 18-pairs, {len(items_20)} demo pairs")

    pipeline = MolingoDecodePipeline(
        device=str(device), vae_ckpt=str(VAE_CKPT),
        latent=VAE_EMBED, down_t=1, width=1024, std_factor=STD_FACTOR,
        smooth_window=SMOOTH_WINDOW, smooth_passes=SMOOTH_PASSES,
    )
    model = load_gen_model(device)

    out_dir = Path(args.out_dir) if args.out_dir else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    for r in range(args.start_run, args.repeat):
        seed_r = args.seed + r * 1000
        fixseed(seed_r)
        print(f"\n[exp3_event] === run {r:02d} (seed={seed_r}) ===")

        results_18 = run_one_group(model, pipeline, items_18, args.cfg, args.batch_size, device)
        out_18 = out_dir / f"mol_event_exp3_18pairs_seed{args.seed}_run{r:02d}.npz"
        np.savez(str(out_18), **results_18)
        print(f"  18-pairs -> {out_18.name}  ({len(results_18)} motions)")

        results_20 = run_one_group(model, pipeline, items_20, args.cfg, args.batch_size, device)
        out_20 = out_dir / f"mol_event_exp3_demo20_seed{args.seed}_run{r:02d}.npz"
        np.savez(str(out_20), **results_20)
        print(f"  demo20   -> {out_20.name}  ({len(results_20)} motions)")

    print(f"\n[exp3_event] done. {args.repeat - args.start_run} runs saved to {out_dir}")


if __name__ == "__main__":
    main()
