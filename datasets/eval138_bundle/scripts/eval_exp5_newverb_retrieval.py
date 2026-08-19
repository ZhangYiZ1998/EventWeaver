"""Evaluate EXP5 new-verb motions with legacy per-sample retrieval.

For target sample ``i``, the pool is its generated motion plus up to
``pool_size-1`` sampled GT motions, excluding rows with the same motion name or
caption. The target text ranks that pool; R@1/2/3 records the generated
candidate's rank and MMDist is its paired Euclidean distance. This differs from
the bundle's EXP1/2 batch retrieval and the current package's retrieval APIs.

Inputs: A checkpoint-bound GT embedding-cache NPZ and generation roots with
    ``run_*/results_rotroot135.npz`` mappings. Values are float ``(T,135)``
    with rot6d in ``0:132`` and root position in ``132:135``.
Outputs: ``--output_json`` stores config, a GT upper bound, and per-model run
    metrics plus mean/std summaries. Optional ``--output_md`` mirrors the scalar
    comparison as a Markdown table.

Example:
    python datasets/eval138_bundle/scripts/eval_exp5_newverb_retrieval.py \
        --gen_roots outputs/model_a outputs/model_b \
        --output_json exp5_retrieval.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

# ── paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR   = Path(__file__).resolve().parent
BUNDLE_DIR   = SCRIPT_DIR.parent
DATASETS_ROOT = BUNDLE_DIR.parent

def _setup_paths() -> None:
    for p in [str(DATASETS_ROOT), str(BUNDLE_DIR / "scripts")]:
        if p not in sys.path:
            sys.path.insert(0, p)

_setup_paths()

DEFAULT_GT_NPZ  = DATASETS_ROOT / "checkpoints/newproj/analysis/standard138_cache/motion_event_cache_raw30_v3_test/gt_test_embed.npz"
_CKPT_EVENT138  = BUNDLE_DIR / "checkpoints/event138_singleevent/eventpair_eval.ckpt"
_CKPT_LONGPAIR  = BUNDLE_DIR / "checkpoints/longpair138_norm/longpair_eval.ckpt"
DEFAULT_CKPT    = _CKPT_EVENT138 if _CKPT_EVENT138.is_file() else _CKPT_LONGPAIR
_CFG_EVENT138   = BUNDLE_DIR / "configs/flexible_eval_singleevent138_norm_flat_textdedup.yaml"
_CFG_LONGPAIR   = BUNDLE_DIR / "configs/flexible_eval_longpair138_norm.yaml"
DEFAULT_CFG     = _CFG_EVENT138 if _CKPT_EVENT138.is_file() else _CFG_LONGPAIR
DEFAULT_MEAN    = "HumanML3D/split_eventcache_raw30_v3/event_alignstart_train_mean.npy"
DEFAULT_STD     = "HumanML3D/split_eventcache_raw30_v3/event_alignstart_train_std.npy"


# ── model helpers (reuse eval_ab_chain_event138 patterns) ────────────────────

def _load_model(ckpt: Path, cfg: Path, device: str):
    """Load the configured evaluator checkpoint in inference mode."""
    from evalutil.extract_chain_embeddings import build_model
    model, _ = build_model(cfg, ckpt, device)
    return model


def _build_normalizer(mean_rel: str, std_rel: str):
    """Build a 22-joint normalizer from datasets-root-relative statistics."""
    import os
    from data.datasetutil import MotionNormalizer
    old_cwd = os.getcwd()
    os.chdir(str(DATASETS_ROOT))
    n = MotionNormalizer("human3d")
    os.chdir(old_cwd)
    mean = np.load(DATASETS_ROOT / mean_rel).astype(np.float32)[:22]
    std  = np.load(DATASETS_ROOT / std_rel ).astype(np.float32)[:22]
    std  = np.where(np.abs(std) < 1e-8, 1.0, std)
    n.motion_mean = torch.from_numpy(mean).float()
    n.motion_std  = torch.from_numpy(std).float()
    return n


def _encode_motions(model, feats: List[np.ndarray], batch_size: int, device: str) -> np.ndarray:
    """Pad ``(T,138)`` features and return float32 ``(N,512)`` embeddings."""
    out = []
    for s in range(0, len(feats), batch_size):
        batch = feats[s:s + batch_size]
        with torch.no_grad():
            tensors = [torch.from_numpy(f).float() for f in batch]
            padded  = pad_sequence(tensors, batch_first=True).to(device)
            lengths = torch.tensor([f.shape[0] for f in tensors], dtype=torch.long).to(device)
            out.append(model.encode_motion(padded, lengths).cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0) if out else np.empty((0, 512), dtype=np.float32)


def _apply_align_start(motion16: np.ndarray) -> np.ndarray:
    """Apply root-only first-frame alignment to motion16 ``(T,J,D)`` data."""
    from common.datautil import align_start as align_start_fn
    t = torch.from_numpy(motion16).float().unsqueeze(0)
    r, p = align_start_fn(t[..., 6:12], t[..., 0, 0:3])
    t[..., 6:12] = r; t[..., 0, 0:3] = p
    return t.squeeze(0).cpu().numpy().astype(np.float32)


def _motion16_to_feat138(motion16: np.ndarray, normalizer) -> np.ndarray:
    """Normalize motion16 and extract float32 ``(T,138)`` CUSTOM138 features.

    Layout is ``[22x6 rot6d,root_pos(3),root_vel(3)]`` from normalized joint-0
    channels; root velocity uses the statistics' per-frame units.
    """
    t  = torch.from_numpy(np.asarray(motion16[:, :22], dtype=np.float32)).float()
    tn = normalizer.forward(t)
    rot6d = tn[:, :, 6:12].reshape(tn.shape[0], 22 * 6)
    root  = tn[:, 0, :]
    return torch.cat([rot6d, root[:, 0:3], root[:, 3:6]], dim=-1).cpu().numpy().astype(np.float32)


def _rotroot135_to_feat138(arr: np.ndarray, normalizer) -> np.ndarray:
    """Convert float ``(T,135)`` rotroot135 to aligned normalized 138D features."""
    from evalutil.event_embedding_dataset import motion135_to_motion16
    m16 = motion135_to_motion16(np.asarray(arr, dtype=np.float32))
    return _motion16_to_feat138(_apply_align_start(m16), normalizer)


# ── GT bundle ─────────────────────────────────────────────────────────────────

def _load_gt_bundle(gt_npz: Path) -> Dict[str, Any]:
    """Load a checkpoint-bound event embedding cache and key index.

    Returns:
        Mapping with rows, float32 ``text_emb``/``motion_emb`` shaped
        ``(N,512)``, ``key_to_idx``, and ``N``. The cache uses scalar
        ``metadata_json``/``rows_json`` arrays plus the embedding arrays.
    """
    from evalutil.event_embedding_dataset import load_embedding_dataset
    meta, rows_raw, text_emb_raw, motion_emb_raw = load_embedding_dataset(str(gt_npz))
    rows     = list(rows_raw)
    text_emb = np.array(text_emb_raw,   dtype=np.float32)
    mot_emb  = np.array(motion_emb_raw, dtype=np.float32)
    key_to_idx = {str(r["key"]): i for i, r in enumerate(rows)}
    return {
        "rows":        rows,
        "text_emb":    text_emb,   # (N, 512)
        "motion_emb":  mot_emb,    # (N, 512)
        "key_to_idx":  key_to_idx,
        "N":           len(rows),
    }


# ── per-sample retrieval ──────────────────────────────────────────────────────

def _per_sample_retrieval(
    *,
    gen_text_emb:   np.ndarray,   # (M, 512)  text embedding for target events
    gen_motion_emb: np.ndarray,   # (M, 512)  motion embedding for generated
    gt_bundle:      Dict[str, Any],
    target_names:   List[str],    # motion name of each target event (for dedup)
    target_captions: List[str],   # caption of each target event (for dedup)
    pool_size:      int,
    seed:           int,
) -> Dict[str, np.ndarray]:
    """Evaluate generated candidates against independently sampled GT pools.

    Args:
        gen_text_emb: Float target-text embeddings shaped ``(M,512)``.
        gen_motion_emb: Float generated-motion embeddings shaped ``(M,512)``.
        gt_bundle: Output of :func:`_load_gt_bundle`.
        target_names: Length-``M`` identities used to exclude GT rows.
        target_captions: Length-``M`` captions used to exclude GT rows.
        pool_size: Requested candidates per sample, including the generated
            motion. The actual pool is smaller if too few GT rows are eligible.
        seed: Seed for the local Python sampling RNG.

    Returns:
        Float64 arrays ``mm_dist``, ``r1``, ``r2``, and ``r3``, each shaped
        ``(M,)``. Ties do not outrank the generated candidate because rank
        counts only strictly smaller distances.
    """
    rng = random.Random(seed)
    gt_rows    = gt_bundle["rows"]
    gt_mot_emb = gt_bundle["motion_emb"]   # (N, 512)
    n_gt       = gt_bundle["N"]
    M          = len(gen_text_emb)
    n_draw     = pool_size - 1

    mm_dist = np.zeros(M, dtype=np.float64)
    r1      = np.zeros(M, dtype=np.float64)
    r2      = np.zeros(M, dtype=np.float64)
    r3      = np.zeros(M, dtype=np.float64)

    for i in range(M):
        t_name    = target_names[i]
        t_caption = target_captions[i]

        # Exclude either shared identity or caption to preserve a single intended positive.
        eligible = [
            j for j in range(n_gt)
            if gt_rows[j]["name"] != t_name and gt_rows[j]["caption"] != t_caption
        ]
        if len(eligible) < n_draw:
            # A smaller pool retains all eligible negatives when the request cannot be met.
            sampled = eligible
        else:
            sampled = rng.sample(eligible, n_draw)

        # Candidate zero is generated; later candidates are sampled GT negatives.
        pool_mot = np.vstack([
            gen_motion_emb[i:i+1],          # (1, 512)
            gt_mot_emb[sampled],             # (n_draw, 512)
        ])  # (pool_size, 512)

        # Rank in the evaluator's normalized embedding space.
        diffs = pool_mot - gen_text_emb[i]  # (pool_size, 512)
        dists = np.linalg.norm(diffs, axis=1)  # (pool_size,)

        mm_dist[i] = float(dists[0])  # Paired generated-motion/text distance.

        # Count candidates strictly closer than generated candidate zero.
        rank = int(np.sum(dists < dists[0]))
        r1[i] = 1.0 if rank < 1 else 0.0
        r2[i] = 1.0 if rank < 2 else 0.0
        r3[i] = 1.0 if rank < 3 else 0.0

    return {"mm_dist": mm_dist, "r1": r1, "r2": r2, "r3": r3}


# ── encode gen NPZ ────────────────────────────────────────────────────────────

def _encode_gen_npz(
    npz_path: Path,
    target_keys: List[str],
    model,
    normalizer,
    device: str,
    encode_batch: int,
) -> np.ndarray:
    """Load selected rotroot135 keys and return float32 ``(M,512)`` embeddings.

    Raises:
        KeyError: If any target key is absent from the generated NPZ.
        ValueError: If a selected value is not convertible from ``(T,135)``.
    """
    with np.load(npz_path, allow_pickle=False) as bank:
        feats = []
        for key in target_keys:
            arr = np.asarray(bank[key], dtype=np.float32)
            feat = _rotroot135_to_feat138(arr, normalizer)
            feats.append(feat)
    return _encode_motions(model, feats, encode_batch, device)


# ── per-run eval ──────────────────────────────────────────────────────────────

def _eval_run(
    *,
    npz_path: Path,
    target_keys:    List[str],
    target_names:   List[str],
    target_captions: List[str],
    gt_text_emb:    np.ndarray,
    gt_bundle:      Dict[str, Any],
    model,
    normalizer,
    device: str,
    encode_batch: int,
    pool_size: int,
    seed: int,
) -> Dict[str, float]:
    """Encode and aggregate one generated run over the fixed target key set.

    Returns:
        Mapping ``{mm_dist,r1,r2,r3,n}``, where metrics are sample means and
        ``n`` is the target count.
    """
    gen_mot_emb = _encode_gen_npz(npz_path, target_keys, model, normalizer, device, encode_batch)
    # Reuse checkpoint-matched GT text embeddings because generation uses the same prompts.
    gt_key_to_idx = gt_bundle["key_to_idx"]
    target_idx    = [gt_key_to_idx[k] for k in target_keys]
    t_text_emb    = gt_text_emb[target_idx]  # (M, 512)

    res = _per_sample_retrieval(
        gen_text_emb=t_text_emb,
        gen_motion_emb=gen_mot_emb,
        gt_bundle=gt_bundle,
        target_names=target_names,
        target_captions=target_captions,
        pool_size=pool_size,
        seed=seed,
    )
    return {
        "mm_dist": float(res["mm_dist"].mean()),
        "r1":      float(res["r1"].mean()),
        "r2":      float(res["r2"].mean()),
        "r3":      float(res["r3"].mean()),
        "n":       len(target_keys),
    }


# ── per-verb breakdown ────────────────────────────────────────────────────────

def _per_verb_summary(
    run_results: List[Dict[str, Any]],
    target_keys: List[str],
    gt_bundle: Dict[str, Any],
) -> Dict[str, Any]:
    gt_key_to_idx = gt_bundle["key_to_idx"]
    gt_rows       = gt_bundle["rows"]
    verb_groups: Dict[str, List[int]] = {}
    for i, k in enumerate(target_keys):
        verb = gt_rows[gt_key_to_idx[k]]["verb"]
        verb_groups.setdefault(verb, []).append(i)

    # Run results retain only aggregates, so this helper can report counts but not verb metrics.
    return {v: {"count": len(idx)} for v, idx in sorted(verb_groups.items())}


# ── aggregate runs ────────────────────────────────────────────────────────────

def _aggregate(runs: List[Dict[str, float]]) -> Dict[str, Any]:
    """Compute population mean/std for MMDist and R@1/2/3 across runs."""
    keys = ["mm_dist", "r1", "r2", "r3"]
    out: Dict[str, Any] = {"num_runs": len(runs)}
    for k in keys:
        vals = [r[k] for r in runs]
        out[f"{k}_mean"] = float(np.mean(vals))
        out[f"{k}_std"]  = float(np.std(vals))
    return out


# ── run dirs ──────────────────────────────────────────────────────────────────

def _find_run_npzs(root: Path) -> List[Tuple[str, Path]]:
    """Return sorted ``(run_name,results_rotroot135.npz)`` pairs that exist."""
    npzs = []
    for run_dir in sorted(root.glob("run_*")):
        npz = run_dir / "results_rotroot135.npz"
        if npz.exists():
            npzs.append((run_dir.name, npz))
    return npzs


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    """Evaluate the GT upper bound and all discovered model runs, then serialize results."""
    p = argparse.ArgumentParser(description="EXP5 per-sample retrieval eval: MMDist + R@1/2/3")
    p.add_argument("--gen_roots", nargs="+", required=True,
                   help="Root directories of generated results; each holds run_*/results_rotroot135.npz")
    p.add_argument("--gt_embed_npz", default=str(DEFAULT_GT_NPZ))
    p.add_argument("--ckpt",   default=str(DEFAULT_CKPT))
    p.add_argument("--cfg",    default=str(DEFAULT_CFG))
    p.add_argument("--mean",   default=DEFAULT_MEAN)
    p.add_argument("--std",    default=DEFAULT_STD)
    p.add_argument("--pool_size",     type=int, default=64)
    p.add_argument("--encode_batch",  type=int, default=128)
    p.add_argument("--seed",          type=int, default=42,
                   help="Base seed for GT sampling; each run adds its own offset")
    p.add_argument("--output_json", required=True)
    p.add_argument("--output_md",   default="")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    print(f"[exp5-retrieval] device: {device}", flush=True)

    print("[exp5-retrieval] loading GT bundle ...", flush=True)
    gt_bundle = _load_gt_bundle(Path(args.gt_embed_npz))
    gt_rows   = gt_bundle["rows"]
    gt_text_emb = gt_bundle["text_emb"]
    print(f"[exp5-retrieval] GT events: {gt_bundle['N']}", flush=True)

    print("[exp5-retrieval] loading model ...", flush=True)
    model      = _load_model(Path(args.ckpt), Path(args.cfg), device)
    normalizer = _build_normalizer(args.mean, args.std)
    model.eval()

    # Freeze one sorted key set so every model and run is evaluated on the same targets.
    target_keys: List[str] = []
    for root in args.gen_roots:
        runs = _find_run_npzs(Path(root))
        if runs:
            _, npz0 = runs[0]
            with np.load(npz0, allow_pickle=False) as bank:
                target_keys = sorted(bank.files)
            break
    if not target_keys:
        raise RuntimeError("No gen NPZ found in any gen_root")

    # Text embeddings and dedup identities must exist for every generated key.
    missing = [k for k in target_keys if k not in gt_bundle["key_to_idx"]]
    if missing:
        raise ValueError(f"{len(missing)} keys not in GT bundle: {missing[:5]}")

    gt_key_to_idx = gt_bundle["key_to_idx"]
    target_names    = [gt_rows[gt_key_to_idx[k]]["name"]    for k in target_keys]
    target_captions = [gt_rows[gt_key_to_idx[k]]["caption"] for k in target_keys]

    print(f"[exp5-retrieval] target events: {len(target_keys)}", flush=True)

    results: Dict[str, Any] = {
        "config": {
            "gt_embed_npz": str(args.gt_embed_npz),
            "pool_size":    args.pool_size,
            "seed":         args.seed,
            "num_target_events": len(target_keys),
        },
        "gt": None,
        "models": {},
    }

    # ── GT upper bound ────────────────────────────────────────────────────────
    print("[exp5-retrieval] evaluating GT upper bound ...", flush=True)
    target_idx    = [gt_key_to_idx[k] for k in target_keys]
    gt_mot_target = gt_bundle["motion_emb"][target_idx]   # (474, 512)
    gt_txt_target = gt_text_emb[target_idx]               # (474, 512)
    gt_res = _per_sample_retrieval(
        gen_text_emb=gt_txt_target,
        gen_motion_emb=gt_mot_target,
        gt_bundle=gt_bundle,
        target_names=target_names,
        target_captions=target_captions,
        pool_size=args.pool_size,
        seed=args.seed,
    )
    results["gt"] = {
        "mm_dist": float(gt_res["mm_dist"].mean()),
        "r1":      float(gt_res["r1"].mean()),
        "r2":      float(gt_res["r2"].mean()),
        "r3":      float(gt_res["r3"].mean()),
        "n":       len(target_keys),
    }
    g = results["gt"]
    print(f"[exp5-retrieval] GT: mm={g['mm_dist']:.4f}  R@1={g['r1']:.4f}  R@2={g['r2']:.4f}  R@3={g['r3']:.4f}", flush=True)

    for root_str in args.gen_roots:
        root  = Path(root_str).resolve()
        label = root.name
        runs  = _find_run_npzs(root)
        if not runs:
            print(f"[exp5-retrieval] {label}: no run NPZs found, skip", flush=True)
            continue

        print(f"[exp5-retrieval] {label}: {len(runs)} runs", flush=True)
        run_results = []
        for run_idx, (run_name, npz_path) in enumerate(runs):
            seed_i = args.seed + run_idx
            print(f"  [{run_name}] encoding + retrieval (seed={seed_i}) ...", flush=True)
            r = _eval_run(
                npz_path=npz_path,
                target_keys=target_keys,
                target_names=target_names,
                target_captions=target_captions,
                gt_text_emb=gt_text_emb,
                gt_bundle=gt_bundle,
                model=model,
                normalizer=normalizer,
                device=device,
                encode_batch=args.encode_batch,
                pool_size=args.pool_size,
                seed=seed_i,
            )
            run_results.append({"run": run_name, **r})
            print(f"  [{run_name}] mm={r['mm_dist']:.4f}  R@1={r['r1']:.4f}  R@2={r['r2']:.4f}  R@3={r['r3']:.4f}", flush=True)

        agg = _aggregate(run_results)
        results["models"][label] = {"runs": run_results, "summary": agg}
        print(f"[exp5-retrieval] {label} summary: "
              f"mm={agg['mm_dist_mean']:.4f}±{agg['mm_dist_std']:.4f}  "
              f"R@1={agg['r1_mean']:.4f}±{agg['r1_std']:.4f}  "
              f"R@2={agg['r2_mean']:.4f}±{agg['r2_std']:.4f}  "
              f"R@3={agg['r3_mean']:.4f}±{agg['r3_std']:.4f}", flush=True)

    # JSON is the machine-readable result used by downstream reporting.
    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[exp5-retrieval] wrote {out_json}", flush=True)

    # Markdown is an optional human-readable mirror of the scalar results.
    if args.output_md:
        lines = [
            "# EXP5 new-verb per-sample retrieval evaluation: MMDist + R@1/2/3\n",
            f"- GT pool: {gt_bundle['N']} events  |  pool_size: {args.pool_size}  |  seed: {args.seed}\n",
            f"- target events: {len(target_keys)}\n",
            "\n## Main Metrics\n",
            "| model | runs | MMDist↓ | R@1↑ | R@2↑ | R@3↑ |",
            "|---|---|---|---|---|---|",
        ]
        # GT row
        g = results["gt"]
        lines.append(
            f"| GT (10 new verbs) | - "
            f"| {g['mm_dist']:.4f} "
            f"| {g['r1']:.4f} "
            f"| {g['r2']:.4f} "
            f"| {g['r3']:.4f} |"
        )
        for label, info in results["models"].items():
            s = info["summary"]
            n = s["num_runs"]
            lines.append(
                f"| {label} | {n} "
                f"| {s['mm_dist_mean']:.4f}±{s['mm_dist_std']:.4f} "
                f"| {s['r1_mean']:.4f}±{s['r1_std']:.4f} "
                f"| {s['r2_mean']:.4f}±{s['r2_std']:.4f} "
                f"| {s['r3_mean']:.4f}±{s['r3_std']:.4f} |"
            )
        md_path = Path(args.output_md)
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[exp5-retrieval] wrote {md_path}", flush=True)


if __name__ == "__main__":
    main()
