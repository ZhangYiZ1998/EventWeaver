"""Batch inference: MoLingo EVENT model -> long-text CHAIN generation (exp2, event version).

Background
----------
fullseq exp2 feeds the whole zero-span caption to the fullseq model in one shot
(it was trained that way). The event model was only ever trained on short
verb-phrase local_text, so it cannot do that -- long text must first be split
into a sequence of events (semantic parse + duration allocation, reusing
datasets/newproj/event_sequence_plan.py), then generated one event at a time
and stitched together.

Stitching mechanism: token-level inpainting-clamp (MoLingo.sample_tokens_with_clamping,
already implemented in mogen/models/molingo/molingo.py but never wired up
anywhere). For event i>0, the last OVERLAP_TOK tokens of event i-1's own
generated latents are clamped as "given" context tokens for event i's window;
after generation the reproduced prefix tokens are discarded and only the
genuinely-new tokens are kept, mirroring MotionLab custom138's frame-level
inpainting chain (prefix frames are context only, never double-counted in
T_total).

Real-data smoke test (60 random HumanML3D test captions) showed:
  - 55/60 captions parse to >=1 event; 5/60 yield none (pure OOV phrasing,
    e.g. "walks in a circle") -> fallback: whole caption as a single event.
  - Of chunks in successfully-parsed plans, ~99% are sequential, only ~1%
    are "parallel" (simultaneous, e.g. "waves while walking"). Parallel
    chunks are rare enough here to fold into a single merged-caption event
    for this script (proper body-part blending is exp3's job).

Output tree (mirrors fullseq exp2 sidecar convention):
  {out_dir}/mol_event_exp2_seed{seed}_run{NN}.npz   (key -> (T,135) rotroot135)
  {out_dir}/mol_event_exp2_seed{seed}_run{NN}.json  (per-item event_plan + meta)
"""
import sys
import argparse
import json
import random
import codecs as cs
import contextlib
from datetime import datetime, timezone
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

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

from newproj.data.motion_event_parser import parse_motion_text_events        # noqa: E402
from newproj.event_sequence_plan import (                                    # noqa: E402
    build_event_sequence_plans_batched,
    load_planning_models,
)

# ── fixed constants ────────────────────────────────────────────────────────────
CKPT_DIR   = REPO / "mogen/checkpoints/ms"
VAE_CKPT   = CKPT_DIR / "vae_custom138_l2_2_32_1024_d3_kl_1e-05_cos_0.0/model/net_best_fid.ckpt"
GEN_CKPT   = CKPT_DIR / "molingo_event_large_vae_custom138_136d/model/best.pth"
SPLIT_DIR  = DATASETS / "HumanML3D/split"
MOTION_DIR = DATASETS / "HumanML3D/single_motionnew"
TEXT_DIR   = DATASETS / "HumanML3D/texts"
OUT_DIR    = MOTIONLAB / "vis/molingo_exp2"

MODEL_SIZE  = "large"
VAE_EMBED   = 32
TOKEN_SIZE  = 150
DS_RATE     = 2
MAX_FRAMES  = TOKEN_SIZE * DS_RATE   # 300
STD_FACTOR  = 1.0
OVERLAP_TOK = 2          # tokens of previous event clamped as context (~0.13s)
MIN_CHUNK_FRAMES = DS_RATE * 4       # same floor as exp1/exp2 single-shot scripts

PLANNER_TOTAL_CFG  = DATASETS / "newproj/configs/archive_20260506/text_total_dura_raw30.yaml"
PLANNER_EVENT_CFG  = DATASETS / "newproj/configs/archive_20260506/event_dura_v2_raw30.yaml"
PLANNER_TOTAL_CKPT = DATASETS / "checkpoints/newproj/text_total_dura_predictor_raw30/total_best.ckpt"
PLANNER_EVENT_CKPT = DATASETS / "checkpoints/newproj/event_dura_v2_predictor_raw30/event_best.ckpt"


@contextlib.contextmanager
def _chdir_datasets():
    """event_dura_v2_raw30.yaml has a TRAIN_JSONL relative path that must be
    resolved from DATASETS_ROOT (same pitfall documented for the MotionLab
    freetext-chain bridge script)."""
    prev = os.getcwd()
    os.chdir(str(DATASETS))
    try:
        yield
    finally:
        os.chdir(prev)


# ── test-set loading (identical source/selection to fullseq exp2) ────────────
def _load_zero_span_captions(name: str):
    path = TEXT_DIR / f"{name}.txt"
    caps_zero, caps_all = [], []
    if not path.exists():
        return []
    with cs.open(str(path), "r") as f:
        for line in f.readlines():
            parts = line.strip().split("#")
            if len(parts) < 4:
                continue
            cap = parts[0].strip()
            if not cap:
                continue
            caps_all.append(cap)
            try:
                f_tag = float(parts[2]); to_tag = float(parts[3])
            except ValueError:
                f_tag = to_tag = 0.0
            if (f_tag == 0.0 or np.isnan(f_tag)) and (to_tag == 0.0 or np.isnan(to_tag)):
                caps_zero.append(cap)
    return caps_zero if caps_zero else caps_all


def load_test_split(split: str = "test", min_len: int = 8, rng_seed: int = 42):
    split_path = SPLIT_DIR / f"{split}.txt"
    with open(split_path) as f:
        names = [l.strip() for l in f if l.strip()]

    rng = random.Random(rng_seed)
    items = []
    skipped = 0
    for name in names:
        mpath = MOTION_DIR / f"{name}.npy"
        if not mpath.exists():
            skipped += 1
            continue
        T = int(np.load(mpath, mmap_mode="r").shape[0])
        if T < min_len:
            skipped += 1
            continue
        caps = _load_zero_span_captions(name)
        if not caps:
            caps = ["a person moves."]
        text = rng.choice(caps)
        items.append((name, text, T))

    print(f"[exp2_event] {split} split: {len(items)} motions loaded, {skipped} skipped")
    return items


# ── event-plan -> ordered chunk-round list -------------------------------------
@dataclass
class RoundSpec:
    local_text: str
    num_frames: int          # already DS_RATE-aligned, >= MIN_CHUNK_FRAMES


@dataclass
class ItemPlan:
    name: str
    text: str
    orig_len: int
    clamp_len: int            # GT length clamped to [MIN_CHUNK_FRAMES, MAX_FRAMES], DS_RATE-aligned
    rounds: List[RoundSpec]
    plan_source: str          # "planned" | "fallback_no_event" | "fallback_error"
    raw_plan: Optional[Dict[str, Any]] = None


def _align_len(L: int) -> int:
    L = (int(L) // DS_RATE) * DS_RATE
    L = max(L, MIN_CHUNK_FRAMES)
    L = min(L, MAX_FRAMES)
    return L


def _rounds_from_chunks(chunks: List[Dict[str, Any]], events_by_id: Dict[int, Dict[str, Any]],
                         target_total: int) -> List[RoundSpec]:
    """chunks are time-ordered. parallel chunks -> merge local_text of member events."""
    rounds = []
    raw_lens = []
    texts = []
    for ch in chunks:
        ev_ids = ch.get("events", [])
        evs = [events_by_id[i] for i in ev_ids if i in events_by_id]
        if not evs:
            continue
        if ch.get("mode") == "parallel" and len(evs) > 1:
            text = " while ".join(e["local_text"] for e in evs)
        else:
            text = evs[0]["local_text"]
        texts.append(text)
        raw_lens.append(max(1, int(ch.get("num_frames", 0))))

    if not raw_lens:
        return []

    # rescale so the sum matches target_total exactly (planner's own total_base
    # should already equal target_total since we pass given_total_dura=target_total,
    # but per-chunk DS_RATE alignment below can drift the sum by a few frames).
    scale = target_total / float(sum(raw_lens))
    lens = [max(1, int(round(l * scale))) for l in raw_lens]
    drift = target_total - sum(lens)
    lens[-1] += drift  # absorb rounding drift into the last chunk

    for text, L in zip(texts, lens):
        L = max(L, 1)
        rounds.append(RoundSpec(local_text=text, num_frames=L))

    # DS_RATE-align each round's frame budget; push any remainder forward so the
    # running total stays exact, floor each round at MIN_CHUNK_FRAMES//len...
    aligned = []
    carry = 0
    for i, r in enumerate(rounds):
        L = r.num_frames + carry
        if i < len(rounds) - 1:
            L_aligned = (L // DS_RATE) * DS_RATE
            L_aligned = max(L_aligned, DS_RATE)  # at least 1 token
            carry = L - L_aligned
        else:
            L_aligned = max(L, DS_RATE)
            L_aligned = (L_aligned // DS_RATE) * DS_RATE
            carry = 0
        aligned.append(RoundSpec(local_text=r.local_text, num_frames=L_aligned))
    return aligned


def build_item_plans(items, planning_models, seed: int) -> List[ItemPlan]:
    """items: [(name, text, orig_len), ...] -> [ItemPlan, ...] (order preserved)."""
    clamp_lens = [_align_len(L) for (_, _, L) in items]

    # pre-check which texts actually parse to >=1 event; batched planner raises
    # on the FIRST zero-event text otherwise.
    plannable_idx = []
    for i, (name, text, _) in enumerate(items):
        try:
            _, motion_events = parse_motion_text_events(text)
        except Exception:
            motion_events = []
        if motion_events:
            plannable_idx.append(i)

    plans: List[Optional[ItemPlan]] = [None] * len(items)

    if plannable_idx:
        records = [{"text": items[i][1], "given_total_dura": clamp_lens[i], "name": items[i][0]}
                   for i in plannable_idx]
        with _chdir_datasets():
            raw_plans = build_event_sequence_plans_batched(
                records,
                total_cfg_path=str(PLANNER_TOTAL_CFG), event_cfg_path=str(PLANNER_EVENT_CFG),
                total_ckpt_path=str(PLANNER_TOTAL_CKPT), event_ckpt_path=str(PLANNER_EVENT_CKPT),
                _preloaded_models=planning_models, seed=seed,
                device=str(planning_models.dev),
            )
        for local_idx, global_idx in enumerate(plannable_idx):
            name, text, orig_len = items[global_idx]
            clamp_len = clamp_lens[global_idx]
            plan = raw_plans[local_idx]
            events_by_id = {int(e["event_id"]): e for e in plan["event_plan"]}
            rounds = _rounds_from_chunks(plan["chunks"], events_by_id, clamp_len)
            if not rounds:
                rounds = [RoundSpec(local_text=text, num_frames=clamp_len)]
                src = "fallback_error"
            else:
                src = "planned"
            plans[global_idx] = ItemPlan(name=name, text=text, orig_len=orig_len, clamp_len=clamp_len,
                                          rounds=rounds, plan_source=src, raw_plan=plan)

    for i, (name, text, orig_len) in enumerate(items):
        if plans[i] is None:
            clamp_len = clamp_lens[i]
            plans[i] = ItemPlan(name=name, text=text, orig_len=orig_len, clamp_len=clamp_len,
                                 rounds=[RoundSpec(local_text=text, num_frames=clamp_len)],
                                 plan_source="fallback_no_event", raw_plan=None)
    return plans  # type: ignore


# ── model loading ──────────────────────────────────────────────────────────────
def load_gen_model(device: torch.device):
    if not GEN_CKPT.exists():
        raise FileNotFoundError(f"Gen ckpt not found: {GEN_CKPT}")
    partial_molingo = getattr(molingo_models, f"molingo_{MODEL_SIZE}")()
    model = partial_molingo(
        vae_embed_dim=VAE_EMBED, token_size=TOKEN_SIZE, unit_length=DS_RATE,
        sample_steps=32, t5_max_len=64, adapter_layers=6, label_drop_prob=0.0, ae=False,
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
    print(f"[exp2_event] gen model loaded from epoch {ckpt['epoch']}, EMA active")
    return model


# ── round-based cross-item chain generation ───────────────────────────────────
@dataclass
class _ChainState:
    plan: ItemPlan
    chain_tokens: List[torch.Tensor] = field(default_factory=list)
    prefix_tokens: Optional[torch.Tensor] = None   # (OVERLAP_TOK, VAE_EMBED) or None


@torch.no_grad()
def run_chain_pass(model, pipeline, item_plans: List[ItemPlan], batch_size: int, cfg: float,
                    device: torch.device) -> Dict[str, np.ndarray]:
    states = [_ChainState(plan=p) for p in item_plans]
    max_rounds = max(len(s.plan.rounds) for s in states)

    for r in range(max_rounds):
        active = [s for s in states if r < len(s.plan.rounds)]
        for start in range(0, len(active), batch_size):
            batch = active[start:start + batch_size]
            B = len(batch)

            m_lens_tok = []
            texts = []
            given_mask = torch.zeros(B, TOKEN_SIZE, dtype=torch.bool, device=device)
            given_tok = torch.zeros(B, TOKEN_SIZE, VAE_EMBED, device=device)

            for bi, s in enumerate(batch):
                rspec = s.plan.rounds[r]
                n_tok = max(1, rspec.num_frames // DS_RATE)
                has_prefix = r > 0 and s.prefix_tokens is not None
                window_tok = n_tok + (OVERLAP_TOK if has_prefix else 0)
                window_tok = min(window_tok, TOKEN_SIZE)
                m_lens_tok.append(window_tok)
                texts.append(rspec.local_text)
                if has_prefix:
                    k = min(OVERLAP_TOK, window_tok)
                    given_mask[bi, :k] = True
                    given_tok[bi, :k] = s.prefix_tokens[-k:]

            m_lens = torch.tensor([wt * DS_RATE for wt in m_lens_tok], device=device)

            tokens = model.sample_tokens_with_clamping(
                bsz=B, m_lens=m_lens, cfg=cfg, cfg_schedule="linear",
                labels=texts, temperature=1.0, device=device,
                given_token_mask=given_mask, given_tokens=given_tok,
            )  # (B, TOKEN_SIZE, VAE_EMBED)

            for bi, s in enumerate(batch):
                wt = m_lens_tok[bi]
                out = tokens[bi, :wt]
                has_prefix = r > 0 and s.prefix_tokens is not None
                if has_prefix:
                    k = min(OVERLAP_TOK, wt)
                    new_part = out[k:]
                else:
                    new_part = out
                if new_part.shape[0] > 0:
                    s.chain_tokens.append(new_part)
                tail_k = min(OVERLAP_TOK, out.shape[0])
                s.prefix_tokens = out[-tail_k:].clone() if tail_k > 0 else s.prefix_tokens

        done = min(start + batch_size, len(active)) if active else 0
        print(f"  round {r+1}/{max_rounds}: {len(active)} items generated")

    results = {}
    for s in states:
        full = torch.cat(s.chain_tokens, dim=0) if s.chain_tokens else torch.zeros(1, VAE_EMBED, device=device)
        arr = pipeline.latents_to_rotroot135(full.unsqueeze(0), m_length=full.shape[0])
        npz_key = f"{s.plan.name}::txt00"
        results[npz_key] = arr
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split",      default="test")
    ap.add_argument("--n_items",    type=int, default=0, help="0 = full split; else first N (debug)")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--cfg",        type=float, default=4.0)
    ap.add_argument("--repeat",     type=int,   default=3)
    ap.add_argument("--start_run",  type=int,   default=0)
    ap.add_argument("--seed",       type=int,   default=42)
    ap.add_argument("--out_dir",    default="")
    ap.add_argument("--cpu",        action="store_true")
    args = ap.parse_args()

    fixseed(args.seed)
    device = torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[exp2_event] split={args.split} repeat={args.repeat} device={device}")

    items = load_test_split(args.split, rng_seed=args.seed)
    if args.n_items > 0:
        items = items[:args.n_items]

    print("[exp2_event] loading planning models (duration predictors) ...")
    with _chdir_datasets():
        planning_models = load_planning_models(
            total_cfg_path=str(PLANNER_TOTAL_CFG), event_cfg_path=str(PLANNER_EVENT_CFG),
            total_ckpt_path=str(PLANNER_TOTAL_CKPT), event_ckpt_path=str(PLANNER_EVENT_CKPT),
            device=str(device),
        )
    print("[exp2_event] building event plans for all items ...")
    item_plans = build_item_plans(items, planning_models, seed=args.seed)
    n_planned = sum(1 for p in item_plans if p.plan_source == "planned")
    n_fb_noev = sum(1 for p in item_plans if p.plan_source == "fallback_no_event")
    n_fb_err  = sum(1 for p in item_plans if p.plan_source == "fallback_error")
    n_multi   = sum(1 for p in item_plans if len(p.rounds) >= 2)
    print(f"[exp2_event] plans: planned={n_planned} fallback_no_event={n_fb_noev} "
          f"fallback_error={n_fb_err} multi_round={n_multi}/{len(item_plans)}")

    pipeline = MolingoDecodePipeline(
        device=str(device), vae_ckpt=str(VAE_CKPT),
        latent=VAE_EMBED, down_t=1, width=1024, std_factor=STD_FACTOR,
    )
    model = load_gen_model(device)

    out_dir = Path(args.out_dir) if args.out_dir else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    stem_prefix = f"mol_event_exp2_seed{args.seed}"
    print(f"[exp2_event] outputs -> {out_dir}/{stem_prefix}_run*.{{npz,json}}")

    for r in range(args.start_run, args.repeat):
        seed_r = args.seed + r * 1000
        fixseed(seed_r)
        print(f"\n[exp2_event] === run {r:02d}/{args.repeat-1} (seed={seed_r}) ===")
        results = run_chain_pass(model, pipeline, item_plans, batch_size=args.batch_size,
                                  cfg=args.cfg, device=device)

        stem = f"{stem_prefix}_run{r:02d}"
        out_npz = out_dir / f"{stem}.npz"
        out_json = out_dir / f"{stem}.json"

        np.savez(out_npz, **{k: v.astype(np.float32) for k, v in results.items()})

        sidecar = {
            "metadata": {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "model": "molingo_event_large_chain",
                "run_id": r,
                "seed": seed_r,
                "cfg": args.cfg,
                "overlap_tok": OVERLAP_TOK,
            },
            "samples": {
                f"{p.name}::txt00": {
                    "name": p.name,
                    "text": p.text,
                    "orig_length": p.orig_len,
                    "clamp_length": p.clamp_len,
                    "plan_source": p.plan_source,
                    "n_rounds": len(p.rounds),
                    "rounds": [{"local_text": rs.local_text, "num_frames": rs.num_frames} for rs in p.rounds],
                }
                for p in item_plans
            },
        }
        with open(out_json, "w") as f:
            json.dump(sidecar, f, indent=2)

        print(f"[exp2_event] run {r:02d} done -> {out_npz.name}")

    print("\n[exp2_event] all runs done.")


if __name__ == "__main__":
    main()
