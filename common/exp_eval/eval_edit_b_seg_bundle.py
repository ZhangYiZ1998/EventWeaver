"""Evaluate generated edit B segments with the legacy 138D embedding bundle.

This edit-experiment evaluator uses the `longpair138_norm` model and metric
formulas from `eval_longpair138_from_npz.py`. For every edit pair, it compares
the generated replacement segment with the destination ground-truth segment:

`Motion16 -> align start -> normalized feat138 -> text/motion embeddings`.

Inputs:
    A pair-list JSON array. Each record must provide `src_motion_id`,
    `dst_motion_id`, `slot_idx`, `verb_a`, `verb_b`, `local_text_b`,
    and `seg_b=[start, end]`. This script passes `seg_b` directly to a Python
    half-open slice in the 30-fps motion timeline, even though the upstream raw
    event-cache schema stores inclusive ends. Each run is an NPZ mapping the key
    `src_motion_id|slot_idx|verb_a|verb_b` to a float array of shape
    `[T, 135]` with rot6d in columns `0:132` and root position in `132:135`.
    The evaluator checkpoint/config and 138D normalization mean/std are also read.
Outputs:
    A JSON object with `meta`, a `runs` mapping, and, when any run succeeds,
    `aggregate`. Each run records `fid`, `n_pairs`, and `gen`/`gt`
    retrieval mappings containing `mm_dist` and `R1`--`R3`. Aggregate keys
    end in `_mean` or `_std`. Missing run NPZs and runs with fewer than four
    usable pairs are omitted.

Notes:
    Metrics are computed independently per run. With the default `--device auto`,
    the current implementation selects CUDA only when it is available; otherwise
    the literal device `auto` reaches PyTorch and fails. On CPU-only systems,
    pass `--device cpu` explicitly.

Example:
    python common/exp_eval/eval_edit_b_seg_bundle.py \\
        --pairs_json datasets/thesis/edit_workspace/edit_pairs_v5.json \\
        --fs_dir datasets/thesis/edit_workspace/edit_results/molingo_fullseq \\
        --prefix edit_fs --n_runs 5 \\
        --out_json datasets/thesis/eval_edit_molingo_fs_b_seg_bundle.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent  # paper_code_release/
DATASETS_ROOT  = WORKSPACE_ROOT / "datasets"
BUNDLE_DIR     = DATASETS_ROOT  / "eval138_bundle"
BUNDLE_SCRIPTS = BUNDLE_DIR     / "scripts"
BUNDLE_LIB     = BUNDLE_DIR     / "lib"

for _p in [
    str(DATASETS_ROOT),
    str(DATASETS_ROOT / "evalutil"),
    str(BUNDLE_SCRIPTS),
    str(BUNDLE_LIB),
]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Reuse the reference long-pair preprocessing to preserve metric comparability.
import eval_longpair138_from_npz as _eval_script   # noqa: E402
from eval_longpair138_from_npz import (             # noqa: E402
    apply_align_start_motion16,
    motion16_to_feat138,
    build_motion_normalizer,
    gen_npz_to_motion16,
)
# eval138_bundle model loader
from extract_chain_embeddings import build_model    # noqa: E402
# metric functions (identical formula used by all longpair138 evals)
from evalutil.metrics import (                      # noqa: E402
    calculate_activation_statistics,
    calculate_frechet_distance,
    calculate_R_precision,
    calculate_matching_score,
)

# ── defaults ───────────────────────────────────────────────────────────────

DEFAULT_CKPT = BUNDLE_DIR / "checkpoints/longpair138_norm/longpair_eval.ckpt"
DEFAULT_CFG  = BUNDLE_DIR / "configs/flexible_eval_longpair138_norm.yaml"
DEFAULT_STATS_MEAN = DATASETS_ROOT / "HumanML3D/split_eventcache_raw30_v3/event_alignstart_train_mean.npy"
DEFAULT_STATS_STD  = DATASETS_ROOT / "HumanML3D/split_eventcache_raw30_v3/event_alignstart_train_std.npy"
DEFAULT_MOTION_ROOT = DATASETS_ROOT / "HumanML3D/single_motion"


# ── data loaders ───────────────────────────────────────────────────────────

def load_gt_b_feat138(pair: dict, motion_root: Path, normalizer) -> np.ndarray | None:
    """Load and preprocess one destination ground-truth B segment.

    Args:
        pair: Edit-pair mapping containing `dst_motion_id` and
            `seg_b=[start, end]`. Endpoints are interpreted directly as a
            Python half-open interval in the 30-fps frame timeline; no conversion
            from the raw event cache's inclusive-end convention is performed.
        motion_root: Directory containing `<dst_motion_id>.npy` Motion16 arrays
            of shape `[T, >=22, >=16]`.
        normalizer: Motion normalizer accepted by `motion16_to_feat138`.

    Returns:
        A normalized float array of shape `[T_segment, 138]` after start-frame
        alignment, or `None` when the source file is missing or the clamped
        segment has fewer than two frames. The 138D layout is 22-joint rot6d,
        root position, and root velocity.

    Raises:
        KeyError: If required pair fields are absent.
        ValueError: If the loaded array cannot be converted as Motion16.
    """
    path = motion_root / f"{pair['dst_motion_id']}.npy"
    if not path.exists():
        return None
    motion = np.load(str(path)).astype(np.float32)   # (T, 52, 16)
    s, e = pair["seg_b"][0], pair["seg_b"][1]
    e = min(e, motion.shape[0])
    if e - s < 2:
        return None
    motion16 = motion[s:e, :22, :16]
    motion16 = apply_align_start_motion16(motion16)
    return motion16_to_feat138(motion16, normalizer)


def load_gen_b_feat138(motion_arr: np.ndarray, key: str, normalizer) -> np.ndarray | None:
    """Convert one generated rotroot135 B segment to evaluator features.

    Args:
        motion_arr: Generated motion array of shape `[T, 135]`; columns
            `0:132` are 22-joint rot6d and `132:135` are root position.
        key: Sample key used only to identify conversion warnings.
        normalizer: Motion normalizer accepted by `motion16_to_feat138`.

    Returns:
        A normalized, start-aligned float array of shape `[T, 138]` with
        rot6d, root position, and derived root velocity, or `None` if any
        conversion step raises. Conversion failures are logged and skipped.
    """
    try:
        motion16 = gen_npz_to_motion16(motion_arr, key)
        motion16 = apply_align_start_motion16(motion16)
        return motion16_to_feat138(motion16, normalizer)
    except Exception as e:
        print(f"  [WARN] gen feat138 for {key}: {e}")
        return None


# ── encode ─────────────────────────────────────────────────────────────────

def encode_batch(model, device: str, texts: list[str], feats: list[np.ndarray],
                 batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Encode matched text and variable-length motion-feature batches.

    Args:
        model: Evaluator exposing `encode_text` and `encode_motion`.
        device: PyTorch device string on which motion inference runs.
        texts: Sequence of `N` text descriptions.
        feats: Sequence of `N` float arrays shaped `[T_i, 138]`.
        batch_size: Maximum number of matched samples encoded at once.

    Returns:
        `(text_embeddings, motion_embeddings)` as float32 arrays of shape
        `[N, D]`. The current evaluator uses `D=512`; empty inputs return two
        arrays of shape `[0, 512]`.
    """
    text_embs, motion_embs = [], []
    for start in range(0, len(texts), batch_size):
        t_chunk = texts[start:start + batch_size]
        f_chunk = [torch.from_numpy(f.astype(np.float32)).float()
                   for f in feats[start:start + batch_size]]
        lens = torch.tensor([f.shape[0] for f in f_chunk], dtype=torch.long, device=device)
        padded = pad_sequence(f_chunk, batch_first=True).to(device)
        with torch.no_grad():
            te = model.encode_text(t_chunk).cpu().numpy().astype(np.float32)
            me = model.encode_motion(padded, lens).cpu().numpy().astype(np.float32)
        text_embs.append(te)
        motion_embs.append(me)
    t = np.concatenate(text_embs, 0) if text_embs else np.zeros((0, 512), np.float32)
    m = np.concatenate(motion_embs, 0) if motion_embs else np.zeros((0, 512), np.float32)
    return t, m


# ── metrics ────────────────────────────────────────────────────────────────

def compute_fid(gen_emb: np.ndarray, gt_emb: np.ndarray) -> float:
    """Compute nonnegative Fréchet distance between generated and GT embeddings.

    Args:
        gen_emb: Generated-motion embeddings of shape `[N, D]`.
        gt_emb: Ground-truth-motion embeddings of shape `[N, D]`.

    Returns:
        Scalar FID, clamped to zero to suppress negative numerical roundoff.
    """
    mu_gen, cov_gen = calculate_activation_statistics(gen_emb)
    mu_gt,  cov_gt  = calculate_activation_statistics(gt_emb)
    return float(max(calculate_frechet_distance(mu_gen, cov_gen, mu_gt, cov_gt), 0.0))


def compute_rprec_and_mm(text_emb: np.ndarray, motion_emb: np.ndarray) -> dict:
    """Compute matched distance and batch-local text-to-motion retrieval.

    Args:
        text_emb: Text embeddings of shape `[N, D]`.
        motion_emb: Matched motion embeddings of shape `[N, D]`.

    Returns:
        Mapping with scalar `mm_dist` and cumulative `R1`, `R2`, `R3`.
        For pools smaller than three, ranks unavailable in the pool are reported
        as `0.0` rather than extrapolated.
    """
    mm_dist = float(np.mean(calculate_matching_score(text_emb, motion_emb, sum_all=False)))
    n = len(text_emb)
    top_k = max(1, min(3, n))
    top_k_mat = calculate_R_precision(text_emb, motion_emb, top_k=top_k, sum_all=False)
    r1 = float(top_k_mat[:, 0].mean()) if top_k >= 1 else 0.0
    r2 = float(top_k_mat[:, 1].mean()) if top_k >= 2 else 0.0
    r3 = float(top_k_mat[:, 2].mean()) if top_k >= 3 else 0.0
    return {"mm_dist": mm_dist, "R1": r1, "R2": r2, "R3": r3}


# ── main ───────────────────────────────────────────────────────────────────

def parse_args():
    """Parse command-line paths, evaluator settings, and run-selection options."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs_json",  default=str(DATASETS_ROOT / "thesis/edit_workspace/edit_pairs_v5.json"))
    ap.add_argument("--motion_root", default=str(DEFAULT_MOTION_ROOT))
    ap.add_argument("--fs_dir",      required=True)
    ap.add_argument("--prefix",      default="edit_fs")
    ap.add_argument("--n_runs",      type=int, default=20)
    ap.add_argument("--ckpt",        default=str(DEFAULT_CKPT))
    ap.add_argument("--config",      default=str(DEFAULT_CFG))
    ap.add_argument("--stats_mean",  default=str(DEFAULT_STATS_MEAN))
    ap.add_argument("--stats_std",   default=str(DEFAULT_STATS_STD))
    ap.add_argument("--device",      default="auto")
    ap.add_argument("--batch_size",  type=int, default=64)
    ap.add_argument("--out_json",    required=True)
    return ap.parse_args()


def main():
    """Evaluate all available run archives and write the per-run JSON report."""
    args = parse_args()
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if args.device != "auto":
        device = args.device

    import os
    # resolve all file paths to absolute BEFORE chdir
    args.pairs_json  = str(Path(args.pairs_json).expanduser().resolve())
    args.motion_root = str(Path(args.motion_root).expanduser().resolve())
    args.fs_dir      = str(Path(args.fs_dir).expanduser().resolve())
    args.ckpt        = str(Path(args.ckpt).expanduser().resolve())
    args.config      = str(Path(args.config).expanduser().resolve())
    args.stats_mean  = str(Path(args.stats_mean).expanduser().resolve())
    args.stats_std   = str(Path(args.stats_std).expanduser().resolve())
    args.out_json    = str(Path(args.out_json).expanduser().resolve())
    os.chdir(str(DATASETS_ROOT))   # MotionNormalizer constructor resolves ./HumanML3D/mean_new.npy relative to cwd

    print(f"[edit_b_seg_bundle] device={device}")
    model, load_report = build_model(Path(args.config), Path(args.ckpt), device)
    model.eval()
    print(f"[edit_b_seg_bundle] model loaded  missing={len(load_report['missing_keys'])} unexpected={len(load_report['unexpected_keys'])}")

    normalizer = build_motion_normalizer(Path(args.stats_mean), Path(args.stats_std))
    motion_root = Path(args.motion_root)

    with open(args.pairs_json, encoding="utf-8") as f:
        pairs = json.load(f)
    print(f"[edit_b_seg_bundle] {len(pairs)} edit pairs loaded")

    # build GT B-segment features once (shared across all runs)
    key_to_pair = {
        f"{p['src_motion_id']}|{p['slot_idx']}|{p['verb_a']}|{p['verb_b']}": p
        for p in pairs
    }
    gt_feats_by_key: dict[str, np.ndarray] = {}
    for key, p in key_to_pair.items():
        feat = load_gt_b_feat138(p, motion_root, normalizer)
        if feat is not None:
            gt_feats_by_key[key] = feat
    print(f"[edit_b_seg_bundle] GT B-segments loaded: {len(gt_feats_by_key)} / {len(pairs)}")

    fs_dir = Path(args.fs_dir)
    results: dict = {"runs": {}, "meta": {
        "ckpt": args.ckpt, "pairs_json": args.pairs_json, "fs_dir": args.fs_dir,
        "n_pairs": len(pairs), "gt_pairs_ok": len(gt_feats_by_key),
    }}

    found = 0
    for i in range(args.n_runs):
        npz_path = fs_dir / f"{args.prefix}_run{i:02d}.npz"
        if not npz_path.exists():
            continue
        found += 1
        npz_data = np.load(str(npz_path))

        gen_feats, gt_feats_matched, texts, keys_ok = [], [], [], []
        for key in sorted(npz_data.files):
            p = key_to_pair.get(key)
            if p is None or key not in gt_feats_by_key:
                continue
            gen_feat = load_gen_b_feat138(npz_data[key], key, normalizer)
            if gen_feat is None:
                continue
            gen_feats.append(gen_feat)
            gt_feats_matched.append(gt_feats_by_key[key])
            texts.append(str(p["local_text_b"]))
            keys_ok.append(key)

        n = len(keys_ok)
        print(f"[edit_b_seg_bundle] run{i:02d}: {n} usable pairs")
        if n < 4:
            print(f"  [SKIP] too few pairs for FID")
            continue

        text_emb, gen_motion_emb = encode_batch(model, device, texts, gen_feats, args.batch_size)
        _,        gt_motion_emb  = encode_batch(model, device, texts, gt_feats_matched, args.batch_size)

        fid = compute_fid(gen_motion_emb, gt_motion_emb)
        retr = compute_rprec_and_mm(text_emb, gen_motion_emb)
        gt_retr = compute_rprec_and_mm(text_emb, gt_motion_emb)

        run_metrics = {"fid": fid, "n_pairs": n, "gen": retr, "gt": gt_retr}
        results["runs"][f"run{i:02d}"] = run_metrics
        print(f"  FID={fid:.4f}  R1={retr['R1']:.4f}  MM={retr['mm_dist']:.4f}  "
              f"(GT R1={gt_retr['R1']:.4f}  GT MM={gt_retr['mm_dist']:.4f})")

    print(f"[edit_b_seg_bundle] FS runs found: {found} / {args.n_runs}")

    # aggregate across runs
    if results["runs"]:
        for metric in ["fid", "gen/R1", "gen/R2", "gen/R3", "gen/mm_dist",
                        "gt/R1", "gt/mm_dist"]:
            parts = metric.split("/")
            vals = []
            for rm in results["runs"].values():
                try:
                    v = rm
                    for p in parts: v = v[p]
                    vals.append(float(v))
                except (KeyError, TypeError):
                    pass
            if vals:
                results.setdefault("aggregate", {})[f"{metric.replace('/', '_')}_mean"] = float(np.mean(vals))
                results.setdefault("aggregate", {})[f"{metric.replace('/', '_')}_std"]  = float(np.std(vals))
        print(f"[edit_b_seg_bundle] aggregate: {json.dumps(results['aggregate'], ensure_ascii=False)}")

    out_json = Path(args.out_json).expanduser().resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"[edit_b_seg_bundle] saved → {out_json}")


if __name__ == "__main__":
    main()
