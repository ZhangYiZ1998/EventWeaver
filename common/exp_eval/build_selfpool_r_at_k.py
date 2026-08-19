#!/usr/bin/env python3
"""Recompute demo20 R@1/2/3 with model-generated candidate pools.

This EXP3 diagnostic replaces real ground-truth distractors with each model's
own EXP1 event generations, controlling for a possible generated-versus-real
embedding-domain gap. MMDist is unchanged because it depends only on the query's
paired motion and text, so this script reports retrieval recall only.

EventChain's ten demo runs cycle over nine pool runs; FullSeq maps ten demo runs
one-to-one to ten pool runs. Each pool is encoded once and cached.

Inputs: Packed demo20 NPZ files keyed like the metadata's ``motion_id::txt00``;
    EXP1 pool NPZ files containing supported motion arrays; demo20 metadata JSON;
    evaluator config/checkpoint; and normalization statistics.
Outputs: Two JSON reports, each with per-run ``R1``/``R2``/``R3`` fractions and
    aggregate population mean/std, plus NPZ caches containing object ``keys``
    and ``float32[N, 512]`` ``motion_emb`` arrays.

Example:
    python common/exp_eval/build_selfpool_r_at_k.py --device cuda --seed 42
"""
import sys, json, argparse
from pathlib import Path
from collections import defaultdict
import numpy as np, torch, random

ROOT = Path(__file__).resolve().parent.parent.parent  # Repository root.
sys.path.insert(0, str(ROOT / "datasets/event138_eval_pkg/scripts"))
sys.path.insert(0, str(ROOT / "datasets/event138_eval_pkg/lib"))
from eval_per_sample_retrieval import (load_model, load_normalizer, arr_to_feat138,
                                        encode_motions, encode_texts, _default_ckpt, _default_cfg)

DATASETS_ROOT = ROOT / "datasets"
CACHE_DIR = DATASETS_ROOT / "thesis/exp_retrieval_results/selfpool_cache"  # Optional workspace cache.
EC_DIR = ROOT / "motionlab/experiments/rfmotion_seperate/custom138_text_baseline_2gpu/exports/mb_s1"
FS_DIR = ROOT / "motionlab/experiments/rfmotion_seperate/debug--custom138_text_fullseq_randsample_2gpu/exports/fs_on_events"
DEMO20_PACKED = DATASETS_ROOT / "thesis/exp_retrieval_results/demo20_packed"
DEMO20_META = DATASETS_ROOT / "thesis/experiments/demo20_meta_for_retrieval.json"


def build_or_load_pool(model, normalizer, device, npz_path, cache_path, batch_size):
    """Load cached pool embeddings or build them from an NPZ motion pool.

    Args:
        model: Retrieval evaluator exposing ``encode_motion``.
        normalizer: Feature normalizer consumed by ``arr_to_feat138``.
        device: Torch device string for evaluator inference.
        npz_path: Pool NPZ whose keys identify motions and whose arrays are any
            shape supported by ``arr_to_feat138`` (including ``[T, 135]``).
        cache_path: Compressed NPZ cache destination.
        batch_size: Positive number of variable-length motions encoded per batch.

    Returns:
        Tuple ``(keys, motion_emb)``. ``keys`` is an ordered Python list and
        ``motion_emb`` is ``float32[N, 512]``. Cache files store object array
        ``keys`` and numeric array ``motion_emb``; loading therefore enables
        pickle only for the key array.

    Raises:
        OSError: If an input/cache cannot be read or the cache cannot be written.
        ValueError: If a source motion shape is unsupported.
    """
    if cache_path.exists():
        d = np.load(cache_path, allow_pickle=True)
        return d["keys"].tolist(), d["motion_emb"]
    d = np.load(npz_path, allow_pickle=False)
    keys = list(d.files)
    feats = [arr_to_feat138(d[k], k, DATASETS_ROOT, normalizer) for k in keys]
    motion_emb = encode_motions(model, feats, batch_size, device)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, keys=np.array(keys, dtype=object), motion_emb=motion_emb)
    return keys, motion_emb


def eval_demo20_selfpool(model, normalizer, device, batch_size, gen_prefix, gen_dir,
                          pool_paths, pool_cache_tpl, n_runs, pool_cycle, seed, out_json):
    """Evaluate repeated demo20 generations against generated distractor pools.

    Args:
        model: Retrieval evaluator used for motion and text embeddings.
        normalizer: Feature normalizer for motion conversion.
        device: Torch device string.
        batch_size: Positive motion-encoding batch size.
        gen_prefix: Prefix of ``{gen_prefix}_runXX.npz`` demo files.
        gen_dir: Directory containing those files.
        pool_paths: Ordered EXP1 candidate-pool NPZ paths.
        pool_cache_tpl: Percent-format filename template for embedding caches.
        n_runs: Number of zero-indexed demo runs to evaluate.
        pool_cycle: Modulus assigning run ``i`` to pool ``i % pool_cycle``.
        seed: Seed reinitialized for each run's distractor sampling.
        out_json: Destination for aggregate and per-run results.

    Returns:
        None. Writes JSON with ``aggregate`` and ``runs``. Each run reports
        zero-based ``run``, one-based ``pool_run``, sample count, and unitless
        R@1/R@2/R@3 fractions; aggregate metrics use population standard
        deviation (NumPy ``ddof=0``).

    Notes:
        For each query, the paired generated motion is compared with up to 63
        sampled pool motions, producing a nominal pool of at most 64. Rank is the
        number of distractors with strictly smaller Euclidean distance; ties do
        not outrank the paired sample. Sampling applies no exclusions and resets
        to the same seed for each run, matching the frozen diagnostic protocol.
    """
    meta = json.loads(DEMO20_META.read_text())
    key_text = {p["motion_id"] + "::txt00": p["parallel_local_text"] for p in meta["pairs"]}

    run_results = []
    for run_id in range(n_runs):
        gen_npz = gen_dir / f"{gen_prefix}_run{run_id:02d}.npz"
        d = np.load(gen_npz, allow_pickle=False)
        keys = list(d.files)
        feats = [arr_to_feat138(d[k], k, DATASETS_ROOT, normalizer) for k in keys]
        texts = [key_text[k] for k in keys]
        gen_m = encode_motions(model, feats, batch_size, device)
        gen_t = encode_texts(model, texts, device)

        pool_idx = run_id % pool_cycle
        pool_npz = pool_paths[pool_idx]
        pool_cache = CACHE_DIR / (pool_cache_tpl % (pool_idx + 1))
        _, pool_m = build_or_load_pool(model, normalizer, device, pool_npz, pool_cache, batch_size)
        n_pool = pool_m.shape[0]

        rng = random.Random(seed)
        r1_hits, r2_hits, r3_hits = [], [], []
        for i in range(len(keys)):
            self_dist = float(np.linalg.norm(gen_m[i] - gen_t[i]))
            draw = rng.sample(range(n_pool), min(63, n_pool))
            pool_dists = np.linalg.norm(pool_m[draw] - gen_t[i], axis=1)
            rank = int(np.sum(pool_dists < self_dist))
            r1_hits.append(1.0 if rank < 1 else 0.0)
            r2_hits.append(1.0 if rank < 2 else 0.0)
            r3_hits.append(1.0 if rank < 3 else 0.0)
        run_res = {"run": run_id, "pool_run": pool_idx + 1, "R1": float(np.mean(r1_hits)),
                   "R2": float(np.mean(r2_hits)), "R3": float(np.mean(r3_hits)), "n": len(keys)}
        run_results.append(run_res)
        print(f"[{gen_prefix}] run{run_id:02d} pool_run={pool_idx+1:02d} "
              f"R1={run_res['R1']:.4f} R2={run_res['R2']:.4f} R3={run_res['R3']:.4f}", flush=True)

    R1s = [r["R1"] for r in run_results]; R2s = [r["R2"] for r in run_results]; R3s = [r["R3"] for r in run_results]
    agg = {"num_runs": n_runs, "n_samples": run_results[0]["n"],
           "R1": {"mean": float(np.mean(R1s)), "std": float(np.std(R1s))},
           "R2": {"mean": float(np.mean(R2s)), "std": float(np.std(R2s))},
           "R3": {"mean": float(np.mean(R3s)), "std": float(np.std(R3s))}}
    Path(out_json).write_text(json.dumps({"aggregate": agg, "runs": run_results}, ensure_ascii=False, indent=2))
    print(f"[{gen_prefix}] AGG R1={agg['R1']['mean']:.4f}±{agg['R1']['std']:.4f} "
          f"R2={agg['R2']['mean']:.4f}±{agg['R2']['std']:.4f} R3={agg['R3']['mean']:.4f}±{agg['R3']['std']:.4f} "
          f"-> {out_json}", flush=True)


def main():
    """Load evaluator assets and write EventChain and FullSeq self-pool reports."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"[selfpool] device={device}", flush=True)

    model, rep = load_model(_default_ckpt(), _default_cfg(), device)
    normalizer = load_normalizer(DATASETS_ROOT)
    print("[selfpool] model+normalizer loaded", flush=True)

    ec_pool_paths = [EC_DIR / f"run_{i:02d}" / "results_rotroot135.npz" for i in range(1, 10)]
    fs_pool_paths = [FS_DIR / f"run_{i:02d}" / "results_rotroot135.npz" for i in range(1, 11)]
    for p in ec_pool_paths + fs_pool_paths:
        assert p.exists(), f"missing pool npz: {p}"
    print(f"[selfpool] EC pools={len(ec_pool_paths)} FS pools={len(fs_pool_paths)} all exist", flush=True)

    eval_demo20_selfpool(model, normalizer, device, args.batch_size,
                         "demo20_eb", DEMO20_PACKED, ec_pool_paths,
                         "ec_mb_s1_run%02d_emb.npz", 10, 9, args.seed,
                         DATASETS_ROOT / "thesis/exp_retrieval_results/exp3_demo20_eb_selfpool_retrieval.json")

    eval_demo20_selfpool(model, normalizer, device, args.batch_size,
                         "demo20_fs", DEMO20_PACKED, fs_pool_paths,
                         "fs_events_run%02d_emb.npz", 10, 10, args.seed,
                         DATASETS_ROOT / "thesis/exp_retrieval_results/exp3_demo20_fs_selfpool_retrieval.json")

    print("[selfpool] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
