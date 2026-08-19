"""Evaluate small EXP3/EXP4 result sets with sampled per-example pools.

This entry point is intended for result sets too small for a meaningful FID.
For each generated sample ``i``, it constructs a pool containing that sample and
up to ``pool_size - 1`` motions sampled without replacement from a full GT cache.
The paired text ranks the generated sample within only that pool. MMDist is the
direct Euclidean distance between the paired 512D text and motion embeddings;
lower is better. R@1/2/3 are hit rates in ``[0, 1]``; higher is better.

Inputs:
    ``--npz_files`` map EXP3 keys ``<motion_id>::txt00`` or EXP4 keys
    ``<src_motion_id>|<slot_idx>|<verb_a>|<verb_b>`` to float-like ``[T, 135]``
    rotroot135 or ``[T, J>=22, D>=12]`` joint motion. ``--meta_json`` supplies
    the matching parallel text or edit-B text. ``--gt_embed_npz`` supplies the
    float32 ``[N, 512]`` GT motion distractor pool written by
    ``build_gt_cache.py``. Generated motion is converted to normalized
    ALIGN_START CUSTOM138 before evaluator encoding.

Outputs:
    One JSON with ``mode``, evaluator/cache paths, pool size, seed,
    ``aggregate`` run statistics, and ``runs``. Each run records its NPZ path,
    valid keys, sample count, and scalar MMDist/R@K; per-sample rows are computed
    but intentionally omitted from the persisted run object.

Example:
    python event138_eval_pkg/scripts/eval_per_sample_retrieval.py \\
        --mode exp3_parallel --npz_files results/run00.npz \\
        --meta_json metadata/exp3_pairs.json \\
        --gt_embed_npz checkpoints/event138_cache/gt_test_embed.npz \\
        --out_json results/exp3_retrieval.json

Notes:
    The local RNG is reset to ``--seed`` for every run, so identical sample order
    yields identical distractor draws across runs. If fewer distractors exist
    than requested, the actual pool shrinks; unlike the package's batchwise
    evaluator, this implementation tests ranks directly and does not zero-pad
    unavailable R@K columns. The GT cache must use the same evaluator checkpoint
    and configuration as generated-motion encoding; this is not validated.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

# ── path setup ────────────────────────────────────────────────────────────────
PKG_DIR      = Path(__file__).resolve().parent.parent   # event138_eval_pkg/
DATASETS_ROOT = PKG_DIR.parent                           # datasets/

def _setup_paths(datasets_root: Path) -> None:
    for p in [str(PKG_DIR / "lib"), str(datasets_root), str(datasets_root / "evalutil")]:
        if p not in sys.path:
            sys.path.insert(0, p)

_setup_paths(DATASETS_ROOT)

_CKPT_EVENT138 = PKG_DIR / "checkpoints" / "event138_singleevent" / "eventpair_eval.ckpt"
_CKPT_LONGPAIR = PKG_DIR / "checkpoints" / "longpair138_norm"     / "longpair_eval.ckpt"
_CFG_EVENT138  = PKG_DIR / "configs" / "flexible_eval_singleevent138_norm_flat_textdedup.yaml"
_CFG_LONGPAIR  = PKG_DIR / "configs" / "flexible_eval_longpair138_norm.yaml"

def _default_ckpt() -> Path:
    return _CKPT_EVENT138 if _CKPT_EVENT138.is_file() else _CKPT_LONGPAIR

def _default_cfg() -> Path:
    return _CFG_EVENT138 if _CKPT_EVENT138.is_file() else _CFG_LONGPAIR


# ── metadata loaders: key → text ──────────────────────────────────────────────

def load_key_to_text_exp3(meta_json: Path) -> Dict[str, str]:
    """Load EXP3 parallel-event retrieval text by generated-motion key.

    Args:
        meta_json: JSON list, or mapping with a ``pairs`` list. Each pair requires
            ``motion_id`` and may provide ``parallel_local_text`` or fallback
            ``parallel_caption``.

    Returns:
        Mapping ``<motion_id>::txt00`` to its selected parallel-event text.
    """
    lib = json.loads(meta_json.read_text(encoding="utf-8"))
    pairs = lib.get("pairs", lib) if isinstance(lib, dict) else lib
    mapping: Dict[str, str] = {}
    for pair in pairs:
        mid  = str(pair["motion_id"])
        text = str(pair.get("parallel_local_text") or pair.get("parallel_caption", ""))
        mapping[f"{mid}::txt00"] = text
    return mapping


def load_key_to_text_exp4(meta_json: Path) -> Dict[str, str]:
    """Load EXP4 edited-segment retrieval text by composite result key.

    Args:
        meta_json: JSON list whose records require ``src_motion_id``,
            ``slot_idx``, ``verb_a``, and ``verb_b`` and may provide
            ``local_text_b``.

    Returns:
        Mapping ``src_motion_id|slot_idx|verb_a|verb_b`` to ``local_text_b``,
        falling back to ``verb_b``.
    """
    pairs = json.loads(meta_json.read_text(encoding="utf-8"))
    mapping: Dict[str, str] = {}
    for p in pairs:
        key  = f"{p['src_motion_id']}|{p['slot_idx']}|{p['verb_a']}|{p['verb_b']}"
        text = str(p.get("local_text_b") or p.get("verb_b", ""))
        mapping[key] = text
    return mapping


# ── model / normalizer helpers ────────────────────────────────────────────────

def load_model(ckpt: Path, cfg: Path, device: str):
    """Load an evaluator checkpoint/config pair and switch it to inference mode.

    Args:
        ckpt: Evaluator checkpoint path.
        cfg: Matching evaluator YAML configuration.
        device: Torch device on which to build the model.

    Returns:
        ``(model, load_report)`` from ``build_model``; the model is in eval mode.
    """
    from extract_chain_embeddings import build_model
    model, report = build_model(cfg, ckpt, device)
    model.eval()
    return model, report


def load_normalizer(datasets_root: Path,
                    mean_rel="HumanML3D/split_eventcache_raw30_v3/event_alignstart_train_mean.npy",
                    std_rel ="HumanML3D/split_eventcache_raw30_v3/event_alignstart_train_std.npy"):
    """Load the motion16 normalization statistics used by the evaluator.

    Args:
        datasets_root: Base directory for relative statistics paths.
        mean_rel: Motion16 training-mean path relative to ``datasets_root``.
        std_rel: Motion16 training-standard-deviation path relative to
            ``datasets_root``.

    Returns:
        Configured ``MotionNormalizer`` used before CUSTOM138 packing.
    """
    from event_data_utils import build_normalizer
    return build_normalizer(datasets_root / mean_rel, datasets_root / std_rel)


# ── feature conversion ────────────────────────────────────────────────────────

def arr_to_feat138(arr: np.ndarray, key: str, datasets_root: Path, normalizer) -> np.ndarray:
    """Convert generated motion to normalized ALIGN_START CUSTOM138 features.

    Args:
        arr: Float-like ``[T, 135]`` rotroot135, ``[T, J>=22, D>=18]``
            motion18, or ``[T, J>=22, D>=12]`` motion16-like array.
        key: Sample key included in errors.
        datasets_root: Accepted for interface compatibility; current conversion
            does not read it directly.
        normalizer: Motion16 evaluator normalizer.

    Returns:
        Float32 ``[T, 138]`` array containing normalized joint rot6d (132), root
        XYZ position (3), and root XYZ velocity (3).

    Raises:
        ValueError: If ``arr`` has none of the supported shapes.
    """
    from event_data_utils import (
        motion135_to_motion16, motion18_to_motion16,
        apply_align_start, motion16_to_feat138,
    )
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[1] == 135:
        m16 = motion135_to_motion16(arr)
    elif arr.ndim == 3 and arr.shape[1] >= 22 and arr.shape[2] >= 18:
        m16 = motion18_to_motion16(
            torch.from_numpy(arr[:, :22].astype(np.float32))
        ).cpu().numpy()[:, :22, :16]
    elif arr.ndim == 3 and arr.shape[1] >= 22 and arr.shape[2] >= 12:
        m16 = arr[:, :22, :16].copy()
    else:
        raise ValueError(f"Unsupported shape for key {key!r}: {arr.shape}")
    m16 = apply_align_start(m16)
    return motion16_to_feat138(m16, normalizer)


def encode_motions(model, feats: List[np.ndarray], batch_size: int, device: str) -> np.ndarray:
    """Encode variable-length CUSTOM138 sequences into 512D motion embeddings.

    Args:
        model: Evaluator exposing ``encode_motion``.
        feats: Float-like arrays of shape ``[T_i, 138]``.
        batch_size: Maximum sequences per padded forward pass.
        device: Torch device for padded tensors and lengths.

    Returns:
        Float32 array of shape ``[N, 512]``; empty input returns ``[0, 512]``.
    """
    out = []
    for i in range(0, len(feats), batch_size):
        batch = feats[i:i + batch_size]
        with torch.no_grad():
            tensors = [torch.from_numpy(f).float() for f in batch]
            padded  = pad_sequence(tensors, batch_first=True).to(device)
            lengths = torch.tensor([f.shape[0] for f in tensors], dtype=torch.long).to(device)
            out.append(model.encode_motion(padded, lengths).cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0) if out else np.empty((0, 512), dtype=np.float32)


def encode_texts(model, texts: List[str], device: str) -> np.ndarray:
    """Encode text strings into evaluator embeddings.

    Args:
        model: Evaluator exposing ``encode_text``.
        texts: Text strings in result-key order.
        device: Accepted for symmetry with motion encoding; unused directly.

    Returns:
        Float32 text embeddings of shape ``[N, 512]``.
    """
    with torch.no_grad():
        return model.encode_text(texts).cpu().numpy().astype(np.float32)


# ── GT pool ───────────────────────────────────────────────────────────────────

def load_gt_pool(gt_embed_npz: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load the text and motion arrays from an evaluator embedding cache.

    Args:
        gt_embed_npz: NPZ written by ``build_gt_cache.py``.

    Returns:
        Float32 ``(gt_text_emb, gt_motion_emb)``, each of shape ``[N, 512]``.

    Notes:
        Cache metadata and rows are discarded, so checkpoint/config compatibility
        cannot be verified here.
    """
    from event_data_utils import load_embedding_dataset
    _, rows, text_emb, motion_emb = load_embedding_dataset(gt_embed_npz)
    return np.array(text_emb, dtype=np.float32), np.array(motion_emb, dtype=np.float32)


# ── per-sample retrieval core ─────────────────────────────────────────────────

def per_sample_retrieval(
    *,
    gen_text_emb:   np.ndarray,   # (M, 512)
    gen_motion_emb: np.ndarray,   # (M, 512)
    gt_motion_emb:  np.ndarray,   # (N, 512)
    pool_size:      int = 64,
    seed:           int = 42,
) -> Dict[str, Any]:
    """Compute retrieval against an independently sampled GT pool per sample.

    Args:
        gen_text_emb: Paired text embeddings of shape ``[M, 512]``.
        gen_motion_emb: Generated motion embeddings of shape ``[M, 512]`` in the
            same row order.
        gt_motion_emb: Distractor motion embeddings of shape ``[N, 512]``.
        pool_size: Requested candidate count: one generated target and up to
            ``pool_size - 1`` GT distractors. Defaults to 64.
        seed: Local Python RNG seed. Defaults to 42.

    Returns:
        Mapping with mean ``mm_dist`` (lower is better), mean ``R1/R2/R3`` hit
        rates (higher is better), sample count ``n``, and ``per_sample`` records
        containing distance and binary hits.

    Notes:
        Distractors are sampled without replacement separately for each sample;
        the generated target is always pool index zero. Ranking counts only
        strictly smaller distances, so exact ties favor the target. When
        ``N < pool_size - 1``, all ``N`` distractors are used. This direct-rank
        implementation does not zero-pad R@K for pools smaller than K.
    """
    rng = random.Random(seed)
    M   = gen_motion_emb.shape[0]
    N   = gt_motion_emb.shape[0]
    n_draw = pool_size - 1

    mm_dists = []
    r1_hits, r2_hits, r3_hits = [], [], []

    for i in range(M):
        # MMDist
        diff     = gen_motion_emb[i] - gen_text_emb[i]
        mm_dists.append(float(np.linalg.norm(diff)))

        # Generated outputs have no pool index to exclude from the GT distractors.
        draw_idx = rng.sample(range(N), min(n_draw, N))
        pool = np.vstack([gen_motion_emb[i:i+1],
                          gt_motion_emb[draw_idx]])   # (pool_size, 512)

        dists = np.linalg.norm(pool - gen_text_emb[i], axis=1)  # (pool_size,)
        rank  = int(np.sum(dists < dists[0]))   # The generated target is pool index zero.

        r1_hits.append(1.0 if rank < 1 else 0.0)
        r2_hits.append(1.0 if rank < 2 else 0.0)
        r3_hits.append(1.0 if rank < 3 else 0.0)

    return {
        "mm_dist": float(np.mean(mm_dists)),
        "R1":      float(np.mean(r1_hits)),
        "R2":      float(np.mean(r2_hits)),
        "R3":      float(np.mean(r3_hits)),
        "n":       M,
        "per_sample": [
            {"mm_dist": float(mm_dists[i]),
             "r1": float(r1_hits[i]),
             "r2": float(r2_hits[i]),
             "r3": float(r3_hits[i])}
            for i in range(M)
        ],
    }


# ── multi-run evaluation ──────────────────────────────────────────────────────

def eval_npz(
    npz_path: Path,
    key_to_text: Dict[str, str],
    model,
    normalizer,
    gt_motion_emb: np.ndarray,
    datasets_root: Path,
    pool_size: int,
    seed: int,
    device: str,
    batch_size: int,
) -> Dict[str, Any]:
    """Encode and evaluate every metadata-matched sample in one result NPZ.

    Args:
        npz_path: NPZ mapping sample keys to generated motion arrays.
        key_to_text: Retrieval text by expected NPZ key.
        model: Evaluator used for text and motion encoding.
        normalizer: Motion16 normalization statistics.
        gt_motion_emb: Float32 GT distractor embeddings of shape ``[N, 512]``.
        datasets_root: Dataset base passed to feature conversion.
        pool_size: Requested per-sample candidate count.
        seed: Distractor-sampling seed, reset for this NPZ.
        device: Torch device.
        batch_size: Motion-encoding batch size.

    Returns:
        :func:`per_sample_retrieval` output plus ``keys`` in NPZ member order;
        keys absent from metadata are warned about and skipped.

    Raises:
        ValueError: If no NPZ key has a text mapping or a motion shape is invalid.
    """
    payload = np.load(npz_path, allow_pickle=False)
    keys    = list(payload.files)

    missing_text = [k for k in keys if k not in key_to_text]
    if missing_text:
        print(f"  [WARN] {len(missing_text)} keys have no text mapping: {missing_text[:3]}")

    valid_keys = [k for k in keys if k in key_to_text]
    if not valid_keys:
        raise ValueError(f"No valid keys in {npz_path}")

    texts     = [key_to_text[k] for k in valid_keys]
    feats     = [arr_to_feat138(payload[k], k, datasets_root, normalizer) for k in valid_keys]
    gen_motion_emb = encode_motions(model, feats, batch_size, device)
    gen_text_emb   = encode_texts(model, texts, device)

    result = per_sample_retrieval(
        gen_text_emb=gen_text_emb,
        gen_motion_emb=gen_motion_emb,
        gt_motion_emb=gt_motion_emb,
        pool_size=pool_size,
        seed=seed,
    )
    result["keys"] = valid_keys
    return result


def aggregate_runs(run_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize scalar retrieval metrics across repeated runs.

    Args:
        run_results: Per-run mappings containing ``n``, ``mm_dist``, and
            ``R1/R2/R3``.

    Returns:
        Run count, the first run's sample count, and population
        mean/std/min/max for each metric. All runs receive equal weight.

    Raises:
        ValueError: If ``run_results`` is empty, because NumPy reductions receive
            empty metric lists.
    """
    def _s(vals):
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals)),
                "min": float(np.min(vals)),   "max": float(np.max(vals))}
    return {
        "num_runs": len(run_results),
        "n_samples": run_results[0]["n"] if run_results else 0,
        "mm_dist": _s([r["mm_dist"] for r in run_results]),
        "R1":      _s([r["R1"]      for r in run_results]),
        "R2":      _s([r["R2"]      for r in run_results]),
        "R3":      _s([r["R3"]      for r in run_results]),
    }


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", required=True, choices=["exp3_parallel", "exp4_edit"],
                   help="Experiment type; determines how metadata is read")
    p.add_argument("--npz_files", nargs="+", required=True,
                   help="List of generated-result NPZ files (multiple runs supported)")
    p.add_argument("--meta_json", required=True,
                   help="EXP3: parallel_eval_sublibrary_raw30v3.json; EXP4: edit_pairs_v5.json")
    p.add_argument("--gt_embed_npz", required=True,
                   help="Prebuilt GT embedding NPZ produced by build_gt_cache.py")
    p.add_argument("--out_json", required=True,
                   help="Output JSON path")
    p.add_argument("--datasets_root", default=str(DATASETS_ROOT))
    p.add_argument("--pool_size", type=int, default=64,
                   help="Retrieval pool size per sample (1 generated + pool_size-1 GT)")
    p.add_argument("--seed", type=int, default=42,
                   help="Seed for random GT sampling")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--evaluator_ckpt", default=str(_default_ckpt()))
    p.add_argument("--evaluator_cfg",  default=str(_default_cfg()))
    return p.parse_args()


def main():
    """Load metadata/model/cache, evaluate each NPZ, and write aggregate JSON.

    Raises:
        FileNotFoundError: If metadata, result, evaluator, statistics, or GT-cache
            files are unavailable.
        ValueError: If a run has no metadata-matched keys, a motion shape is
            unsupported, or no runs are supplied to aggregation.
    """
    args = parse_args()
    datasets_root = Path(args.datasets_root).resolve()
    _setup_paths(datasets_root)

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    # Metadata selects the text paired with each generated-motion key.
    meta_json = Path(args.meta_json).expanduser().resolve()
    if args.mode == "exp3_parallel":
        key_to_text = load_key_to_text_exp3(meta_json)
    else:
        key_to_text = load_key_to_text_exp4(meta_json)
    print(f"[meta] {len(key_to_text)} key→text mappings loaded ({args.mode})")

    # Generated and cached embeddings must share this evaluator space.
    ckpt = Path(args.evaluator_ckpt).resolve()
    cfg  = Path(args.evaluator_cfg).resolve()
    print(f"[model] loading {ckpt.name} on {device}")
    model, report = load_model(ckpt, cfg, device)
    print(f"[model] unexpected keys: {report.get('unexpected_keys', [])}")

    normalizer = load_normalizer(datasets_root)

    # Only cached motion embeddings participate as sampled distractors.
    gt_embed_npz = Path(args.gt_embed_npz).expanduser().resolve()
    _, gt_motion_emb = load_gt_pool(gt_embed_npz)
    print(f"[gt] pool size: {gt_motion_emb.shape[0]}")

    # Sorting paths makes run aggregation deterministic for a fixed input set.
    npz_paths = sorted(Path(f).expanduser().resolve() for f in args.npz_files)
    run_results = []
    for npz_path in npz_paths:
        print(f"[eval] {npz_path.name}")
        res = eval_npz(
            npz_path=npz_path, key_to_text=key_to_text,
            model=model, normalizer=normalizer,
            gt_motion_emb=gt_motion_emb,
            datasets_root=datasets_root,
            pool_size=args.pool_size, seed=args.seed,
            device=device, batch_size=args.batch_size,
        )
        print(f"  MM={res['mm_dist']:.4f}  R@1={res['R1']:.4f}  R@2={res['R2']:.4f}  R@3={res['R3']:.4f}  n={res['n']}")
        run_results.append({
            "npz": str(npz_path),
            **{k: v for k, v in res.items() if k != "per_sample"},
        })

    agg = aggregate_runs(run_results)
    print()
    print(f"[agg] {agg['num_runs']} runs, n={agg['n_samples']}")
    print(f"  MM  = {agg['mm_dist']['mean']:.4f} ± {agg['mm_dist']['std']:.4f}")
    print(f"  R@1 = {agg['R1']['mean']:.4f} ± {agg['R1']['std']:.4f}")
    print(f"  R@2 = {agg['R2']['mean']:.4f} ± {agg['R2']['std']:.4f}")
    print(f"  R@3 = {agg['R3']['mean']:.4f} ± {agg['R3']['std']:.4f}")

    out = {
        "mode": args.mode,
        "evaluator_ckpt": str(ckpt),
        "gt_embed_npz": str(gt_embed_npz),
        "pool_size": args.pool_size,
        "seed": args.seed,
        "aggregate": agg,
        "runs": run_results,
    }
    out_path = Path(args.out_json).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
