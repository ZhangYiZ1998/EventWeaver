#!/usr/bin/env python3
"""Evaluate EXP3/EXP4 motion with deterministic closed candidate sets.

Unlike ``eval_per_sample_retrieval.py``, this entry point draws no external GT
distractors: every text ranks its paired motion against the other motions in the
same closed batch. ``exp3_merged`` concatenates an 18-pair sublibrary and a
20-pair demo set into one nominal 38-candidate pool for each matched run.
``exp4_split48`` sorts edit keys, evaluates the first two 48-candidate pools, and
drops the first remaining key (nominally the 97th).

Inputs:
    EXP3 metadata maps ``<motion_id>::txt00`` to parallel-event text; EXP4
    metadata maps ``<src_motion_id>|<slot_idx>|<verb_a>|<verb_b>`` to edit-B
    text. Generated NPZ values are float-like ``[T, 135]`` rotroot135 or
    ``[T, J>=22, D>=12]`` joint motion. GT modes instead crop motion16
    ``[T, >=22, >=16]`` files for the sublibrary/edit pairs, while the demo20 GT
    is read from a generated-format NPZ. All motions become normalized
    ALIGN_START CUSTOM138 and then 512D evaluator embeddings.

Metrics:
    MMDist is paired Euclidean embedding distance (lower is better). R@1/2/3 are
    closed-pool hit rates (higher is better); strictly closer candidates define
    rank, so exact distance ties favor the paired target. There is no random
    seed because pool membership is deterministic.

Outputs:
    ``--out_json`` records ``mode`` and ``target`` plus raw per-run results and
    population mean/std aggregates. EXP3 generated targets include paired NPZ
    paths and one aggregate; EXP4 includes batch-A, batch-B, their unweighted
    combined metrics, the reported dropped key, and three aggregates. GT targets
    contain one deterministic result and no across-run variance.

Example:
    python event138_eval_pkg/scripts/eval_closedset_batch_retrieval.py \
        --mode exp3_merged --target ec --out_json results/exp3_closed.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "lib"))
ROOT = HERE.parent.parent.parent  # paper_code_release/ (HERE = datasets/event138_eval_pkg/scripts/)
sys.path.insert(0, str(ROOT / "datasets"))

from eval_per_sample_retrieval import (  # noqa: E402
    load_model, load_normalizer, encode_motions, encode_texts,
    arr_to_feat138, load_key_to_text_exp3, load_key_to_text_exp4,
    _default_ckpt, _default_cfg,
)
from eval_gt_retrieval import gt_specs_exp4, gt_specs_exp3val  # noqa: E402
from event_data_utils import load_motion_crop  # noqa: E402

SM_ROOT = ROOT / "datasets/HumanML3D/single_motion"
DATASETS_ROOT = ROOT / "datasets"


# Closed-set retrieval core.

def closed_batch_retrieval(text_emb: np.ndarray, motion_emb: np.ndarray) -> Dict[str, Any]:
    """Rank each paired motion against every motion in the same batch.

    Args:
        text_emb: Text embeddings of shape ``[M, D]``.
        motion_emb: Paired motion embeddings of shape ``[M, D]``.

    Returns:
        Mean paired ``mm_dist`` (lower is better), ``R1/R2/R3`` hit rates
        (higher is better), and sample count ``n=M``.

    Notes:
        Rank is the number of candidates with strictly smaller Euclidean
        distance than the paired motion, so exact ties favor the target.
    """
    M = text_emb.shape[0]
    mm_dists, r1, r2, r3 = [], 0, 0, 0
    for i in range(M):
        mm_dists.append(float(np.linalg.norm(motion_emb[i] - text_emb[i])))
        dists = np.linalg.norm(motion_emb - text_emb[i], axis=1)
        rank = int(np.sum(dists < dists[i]))
        r1 += rank < 1
        r2 += rank < 2
        r3 += rank < 3
    return {"mm_dist": float(np.mean(mm_dists)), "R1": r1 / M, "R2": r2 / M, "R3": r3 / M, "n": M}


def aggregate(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute equal-run population statistics for closed-set metrics.

    Args:
        results: Per-run mappings with ``n``, ``mm_dist``, and ``R1/R2/R3``.

    Returns:
        ``num_runs``, the first result's ``n_samples``, and mean/population-std
        mappings for each metric.

    Notes:
        Empty input reports zero runs but NumPy metric reductions become NaN.
    """
    def _s(vals):
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    return {
        "num_runs": len(results),
        "n_samples": results[0]["n"] if results else 0,
        "mm_dist": _s([r["mm_dist"] for r in results]),
        "R1": _s([r["R1"] for r in results]),
        "R2": _s([r["R2"] for r in results]),
        "R3": _s([r["R3"] for r in results]),
    }


# Generated NPZ to evaluator embeddings.

def encode_npz(npz_path: Path, key_to_text: Dict[str, str], model, normalizer,
                device: str, batch_size: int, keys_filter: List[str] = None
                ) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Encode metadata-matched motions and text from one generated NPZ.

    Args:
        npz_path: NPZ mapping result keys to supported generated-motion arrays.
        key_to_text: Text mapping for eligible keys.
        model: Evaluator used for 512D text and motion embeddings.
        normalizer: Motion16 statistics used to produce normalized CUSTOM138.
        device: Torch device for motion encoding.
        batch_size: Maximum sequences per motion forward pass.
        keys_filter: Optional requested key order. Missing or unmapped keys are
            silently excluded by current behavior.

    Returns:
        ``(keys, text_emb, motion_emb)`` with aligned keys and float32 embedding
        arrays of shape ``[M, 512]``.
    """
    payload = np.load(npz_path, allow_pickle=False)
    keys = keys_filter if keys_filter is not None else list(payload.files)
    keys = [k for k in keys if k in key_to_text and k in payload.files]
    texts = [key_to_text[k] for k in keys]
    feats = [arr_to_feat138(payload[k], k, DATASETS_ROOT, normalizer) for k in keys]
    motion_emb = encode_motions(model, feats, batch_size, device)
    text_emb = encode_texts(model, texts, device)
    return keys, text_emb, motion_emb


# ── EXP3 merge 18+20=38 ───────────────────────────────────────────────────────

def run_exp3_merged(model, normalizer, device, batch_size,
                     sublib_json: Path, demo20_json: Path,
                     sublib_dir: Path, demo20_dir: Path,
                     sublib_glob: str, demo20_glob: str,
                     n_runs: int) -> Dict[str, Any]:
    """Evaluate paired EXP3 sublibrary/demo NPZ runs in merged closed pools.

    Args:
        model: Event evaluator.
        normalizer: Motion16-to-CUSTOM138 normalizer.
        device: Torch device.
        batch_size: Motion encoding batch size.
        sublib_json: Metadata for the nominal 18-pair sublibrary.
        demo20_json: Metadata for the nominal 20-pair demo set.
        sublib_dir: Directory containing sublibrary run NPZs.
        demo20_dir: Directory containing demo run NPZs.
        sublib_glob: Sublibrary run filename pattern.
        demo20_glob: Demo run filename pattern.
        n_runs: Required number of lexically sorted runs from each directory.

    Returns:
        Per-run metrics and their mean/population-std aggregate. Runs are paired
        positionally after independent lexical sorting; actual pool size equals
        the number of keys retained by :func:`encode_npz`.

    Raises:
        AssertionError: If either directory supplies fewer than ``n_runs`` files.
    """
    k2t_sub = load_key_to_text_exp3(sublib_json)
    k2t_demo = load_key_to_text_exp3(demo20_json)

    sublib_runs = sorted(sublib_dir.glob(sublib_glob))[:n_runs]
    demo20_runs = sorted(demo20_dir.glob(demo20_glob))[:n_runs]
    assert len(sublib_runs) == len(demo20_runs) == n_runs, \
        f"run count mismatch: sublib={len(sublib_runs)} demo20={len(demo20_runs)}, expected {n_runs}"

    run_results = []
    for sp, dp in zip(sublib_runs, demo20_runs):
        _, te1, me1 = encode_npz(sp, k2t_sub, model, normalizer, device, batch_size)
        _, te2, me2 = encode_npz(dp, k2t_demo, model, normalizer, device, batch_size)
        text_emb = np.concatenate([te1, te2], axis=0)
        motion_emb = np.concatenate([me1, me2], axis=0)
        res = closed_batch_retrieval(text_emb, motion_emb)
        res["sublib_npz"] = str(sp)
        res["demo20_npz"] = str(dp)
        run_results.append(res)
        print(f"  [run] {sp.name}+{dp.name}: MM={res['mm_dist']:.4f} "
              f"R@1={res['R1']:.4f} R@2={res['R2']:.4f} R@3={res['R3']:.4f} n={res['n']}")

    return {"runs": run_results, "aggregate": aggregate(run_results)}


def run_exp3_merged_gt(model, normalizer, device, batch_size,
                        sublib_json: Path, demo20_json: Path,
                        sublib_ref_npz: Path, demo20_gt_npz: Path) -> Dict[str, Any]:
    """Evaluate the deterministic EXP3 GT upper bound in one merged pool.

    Args:
        model: Event evaluator.
        normalizer: Motion16-to-CUSTOM138 normalizer.
        device: Torch device.
        batch_size: Motion encoding batch size.
        sublib_json: Parallel-event metadata for source-motion GT crops.
        demo20_json: Text metadata for demo20 GT keys.
        sublib_ref_npz: NPZ whose key set filters the sublibrary metadata.
        demo20_gt_npz: NPZ of demo20 GT motion in generated-motion format.

    Returns:
        One closed-pool metric mapping with MMDist, R@1/2/3, and ``n``.

    Notes:
        Source-motion segments use the package's current exclusive-end crop
        behavior, despite inclusive ends in cache-producing conventions.
    """
    # The 18-pair GT subset is cropped from source motion16 sequences.
    specs18 = gt_specs_exp3val(str(sublib_json), str(sublib_ref_npz))
    feats18, texts18 = [], []
    for s in specs18:
        m16 = load_motion_crop(s["name"], s["seg"], SM_ROOT)
        feats18.append(arr_to_feat138(np.asarray(m16), s["name"], DATASETS_ROOT, normalizer))
        texts18.append(s["text"])
    me18 = encode_motions(model, feats18, batch_size, device)
    te18 = encode_texts(model, texts18, device)

    # The assembled demo20 GT is read directly from a rotroot135 NPZ.
    k2t_demo = load_key_to_text_exp3(demo20_json)
    _, te20, me20 = encode_npz(demo20_gt_npz, k2t_demo, model, normalizer, device, batch_size)

    text_emb = np.concatenate([te18, te20], axis=0)
    motion_emb = np.concatenate([me18, me20], axis=0)
    res = closed_batch_retrieval(text_emb, motion_emb)
    print(f"  [GT merged n={res['n']}] MM={res['mm_dist']:.4f} R@1={res['R1']:.4f} "
          f"R@2={res['R2']:.4f} R@3={res['R3']:.4f}")
    return res


# ── EXP4 split 97 -> 2x48 ─────────────────────────────────────────────────────

def _split_keys_48(keys: List[str]) -> Tuple[List[str], List[str], str]:
    """Sort keys into two 48-item batches and report one remaining key.

    Args:
        keys: Result keys; at least 96 are required.

    Returns:
        First 48 sorted keys, next 48 sorted keys, and the first remaining key or
        ``None``. If more than 97 keys exist, later remainder keys are not
        reported, though all are excluded from evaluation.

    Raises:
        AssertionError: If fewer than 96 keys are provided.
    """
    sk = sorted(keys)
    assert len(sk) >= 96, f"need at least 96 keys, got {len(sk)}"
    batch_a, batch_b, dropped = sk[:48], sk[48:96], sk[96:]
    return batch_a, batch_b, (dropped[0] if dropped else None)


def run_exp4_split48(model, normalizer, device, batch_size,
                      edit_json: Path, edit_dir: Path, glob_pat: str,
                      n_runs: int) -> Dict[str, Any]:
    """Evaluate generated EXP4 runs as two deterministic 48-item pools.

    Args:
        model: Event evaluator.
        normalizer: Motion16-to-CUSTOM138 normalizer.
        device: Torch device.
        batch_size: Motion encoding batch size.
        edit_json: EXP4 key/text metadata.
        edit_dir: Directory containing generated edit NPZs.
        glob_pat: Run filename pattern.
        n_runs: Required count after lexical sorting and truncation.

    Returns:
        Per-run batch-A, batch-B, combined, and NPZ records; the last run's
        reported dropped key; and separate mean/population-std aggregates. The
        two equal nominal batches are combined by an unweighted metric mean.

    Raises:
        AssertionError: If the selected run count differs from ``n_runs`` or a
            run contains fewer than 96 NPZ keys.
    """
    k2t = load_key_to_text_exp4(edit_json)
    runs = sorted(edit_dir.glob(glob_pat))[:n_runs]
    assert len(runs) == n_runs, f"run count mismatch: {len(runs)}, expected {n_runs}"

    run_results = []
    dropped_key = None
    for rp in runs:
        payload = np.load(rp, allow_pickle=False)
        batch_a, batch_b, dropped_key = _split_keys_48(list(payload.files))
        _, teA, meA = encode_npz(rp, k2t, model, normalizer, device, batch_size, keys_filter=batch_a)
        _, teB, meB = encode_npz(rp, k2t, model, normalizer, device, batch_size, keys_filter=batch_b)
        resA = closed_batch_retrieval(teA, meA)
        resB = closed_batch_retrieval(teB, meB)
        combined = {
            "mm_dist": float(np.mean([resA["mm_dist"], resB["mm_dist"]])),
            "R1": float(np.mean([resA["R1"], resB["R1"]])),
            "R2": float(np.mean([resA["R2"], resB["R2"]])),
            "R3": float(np.mean([resA["R3"], resB["R3"]])),
            "n": resA["n"] + resB["n"],
        }
        run_results.append({"batchA": resA, "batchB": resB, "combined": combined, "npz": str(rp)})
        print(f"  [run] {rp.name}: A(n={resA['n']}) R@1={resA['R1']:.4f} | "
              f"B(n={resB['n']}) R@1={resB['R1']:.4f} | combined R@1={combined['R1']:.4f}")

    combined_agg = aggregate([r["combined"] for r in run_results])
    batchA_agg = aggregate([r["batchA"] for r in run_results])
    batchB_agg = aggregate([r["batchB"] for r in run_results])
    return {
        "runs": run_results,
        "dropped_key": dropped_key,
        "aggregate_combined": combined_agg,
        "aggregate_batchA": batchA_agg,
        "aggregate_batchB": batchB_agg,
    }


def run_exp4_split48_gt(model, normalizer, device, batch_size, edit_json: Path) -> Dict[str, Any]:
    """Evaluate EXP4 source-derived GT clips in two closed 48-item pools.

    Args:
        model: Event evaluator.
        normalizer: Motion16-to-CUSTOM138 normalizer.
        device: Torch device.
        batch_size: Motion encoding batch size.
        edit_json: Ordered edit-pair list defining destination motion, segment,
            text, and composite retrieval key.

    Returns:
        ``batchA``, ``batchB``, their unweighted ``combined`` metrics, and the
        reported ``dropped_key``.

    Raises:
        AssertionError: If spec and key counts differ or fewer than 96 keys exist.

    Notes:
        GT segment ends use the current Python-exclusive crop behavior even
        though cache-producing conventions describe stored ends as inclusive.
    """
    specs = gt_specs_exp4(str(edit_json))
    key_order = [f"{p['src_motion_id']}|{p['slot_idx']}|{p['verb_a']}|{p['verb_b']}"
                 for p in json.loads(Path(edit_json).read_text())]
    assert len(key_order) == len(specs)
    feats, texts = [], []
    for s in specs:
        m16 = load_motion_crop(s["name"], s["seg"], SM_ROOT)
        feats.append(arr_to_feat138(np.asarray(m16), s["name"], DATASETS_ROOT, normalizer))
        texts.append(s["text"])
    motion_emb_all = encode_motions(model, feats, batch_size, device)
    text_emb_all = encode_texts(model, texts, device)

    order = np.argsort(key_order)
    sorted_keys = [key_order[i] for i in order]
    batch_a_keys, batch_b_keys, dropped_key = _split_keys_48(sorted_keys)
    idx_map = {k: i for i, k in enumerate(key_order)}

    def _sub(keys):
        idx = [idx_map[k] for k in keys]
        return closed_batch_retrieval(text_emb_all[idx], motion_emb_all[idx])

    resA, resB = _sub(batch_a_keys), _sub(batch_b_keys)
    combined = {
        "mm_dist": float(np.mean([resA["mm_dist"], resB["mm_dist"]])),
        "R1": float(np.mean([resA["R1"], resB["R1"]])),
        "R2": float(np.mean([resA["R2"], resB["R2"]])),
        "R3": float(np.mean([resA["R3"], resB["R3"]])),
        "n": resA["n"] + resB["n"],
    }
    print(f"  [GT split48] A R@1={resA['R1']:.4f} | B R@1={resB['R1']:.4f} | "
          f"combined R@1={combined['R1']:.4f} (dropped={dropped_key})")
    return {"batchA": resA, "batchB": resB, "combined": combined, "dropped_key": dropped_key}


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    """Dispatch one closed-set mode/target and write its nested JSON result.

    Raises:
        FileNotFoundError: If required metadata, NPZ, source-motion, evaluator,
            or normalization files are unavailable.
        AssertionError: If requested run counts, EXP4 pool sizes, or GT metadata
            alignment do not meet the fixed protocol.
        ValueError: If a motion shape is unsupported.
        ZeroDivisionError: If metadata filtering leaves an empty closed pool.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["exp3_merged", "exp4_split48"])
    ap.add_argument("--target", required=True, choices=["gt", "ec", "fs"])
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--n_runs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    # These defaults are conventional intermediate paths and may be overridden.
    ap.add_argument("--sublib_json", default=str(ROOT / "datasets/thesis/parallel_eval_sublibrary_raw30v3.json"))
    ap.add_argument("--demo20_json", default=str(ROOT / "datasets/thesis/experiments/demo20_meta_for_retrieval.json"))
    ap.add_argument("--edit_json", default=str(ROOT / "datasets/thesis/edit_workspace/edit_pairs_v5.json"))
    ap.add_argument("--exp3_root", default=str(ROOT / "motionlab/experiments/mardm/exp3_production"))
    ap.add_argument("--exp4_ec_dir", default=str(ROOT / "datasets/thesis/edit_workspace/edit_results/mardm_eventbaseline"))
    ap.add_argument("--exp4_fs_dir", default=str(ROOT / "datasets/thesis/edit_workspace/edit_results/mardm_fullseq"))
    ap.add_argument("--demo20_gt_npz", default=str(ROOT / "datasets/thesis/experiments/demo20_gt_blended_rotroot135.npz"))
    ap.add_argument("--sublib_ref_npz", default=None,
                    help="For the exp3 GT row: which run NPZ to use when selecting the 18 key pairs (default: ec_sublib18/run00.npz)")
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    print(f"[model] loading on {device}")
    model, report = load_model(Path(str(_default_ckpt())), Path(str(_default_cfg())), device)
    print(f"[model] unexpected keys: {report.get('unexpected_keys', [])}")
    normalizer = load_normalizer(DATASETS_ROOT)

    exp3_root = Path(args.exp3_root)
    result: Dict[str, Any]

    if args.mode == "exp3_merged":
        if args.target == "gt":
            ref_npz = Path(args.sublib_ref_npz) if args.sublib_ref_npz else exp3_root / "ec_sublib18/run00.npz"
            res = run_exp3_merged_gt(model, normalizer, device, args.batch_size,
                                      Path(args.sublib_json), Path(args.demo20_json),
                                      ref_npz, Path(args.demo20_gt_npz))
            result = {"mode": "exp3_merged", "target": "gt", "n_samples": res["n"], **res}
        else:
            sub_dir, sub_glob = exp3_root / f"{args.target}_sublib18", "run*.npz"
            demo_dir, demo_glob = exp3_root / f"{args.target}_demo20", "demo_run*.npz"
            res = run_exp3_merged(model, normalizer, device, args.batch_size,
                                   Path(args.sublib_json), Path(args.demo20_json),
                                   sub_dir, demo_dir, sub_glob, demo_glob, args.n_runs)
            result = {"mode": "exp3_merged", "target": args.target, **res}
    else:  # exp4_split48
        if args.target == "gt":
            res = run_exp4_split48_gt(model, normalizer, device, args.batch_size, Path(args.edit_json))
            result = {"mode": "exp4_split48", "target": "gt", **res}
        else:
            edit_dir = Path(args.exp4_ec_dir if args.target == "ec" else args.exp4_fs_dir)
            glob_pat = f"edit_{args.target}_run*.npz"
            res = run_exp4_split48(model, normalizer, device, args.batch_size,
                                    Path(args.edit_json), edit_dir, glob_pat, args.n_runs)
            result = {"mode": "exp4_split48", "target": args.target, **res}

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] -> {out_path}")


if __name__ == "__main__":
    main()
