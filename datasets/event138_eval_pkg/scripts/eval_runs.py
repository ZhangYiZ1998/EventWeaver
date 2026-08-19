"""Evaluate generated event motions and aggregate repeated runs.

This Step 2 entry point discovers ``run_*`` directories below each positional
run root, resolves an event cache by exact NPZ-key equality, obtains a GT
embedding cache, converts every generated motion to normalized ALIGN_START
CUSTOM138, and computes matching distance, R@1/2/3, and FID.

Inputs:
    Each run directory contains ``summary.json`` with ``split`` or
    ``event_split`` and an optional ``event_cache`` path, plus a generated NPZ
    mapping every event ``key`` to float-like ``[T, 135]`` rotroot135 or
    ``[T, J>=22, D>=12]`` joint motion. The GT NPZ follows the cache contract
    from ``build_gt_cache.py`` with aligned ``uid``/``key`` rows and float32
    ``[N, 512]`` text and motion embeddings.

Metrics:
    Matching distance and FID are distances, so lower is better; R@K is a hit
    rate in ``[0, 1]``, so higher is better. ``retrieval_scope=batch`` builds
    seeded pools that prohibit duplicate ``verb+name`` and ``local_text``
    identities; ``global`` ranks against all events. FID always compares all
    generated and GT motion embeddings. In batch mode, a final pool smaller than
    three candidates is retained, and the metric implementation zero-pads its
    unavailable cumulative R@K columns; for example a correct one-item tail is
    reported as R@1=1, R@2=0, R@3=0.

Outputs:
    Per run, ``event_eval_event138_norm.json`` contains protocol metadata,
    ``gt_summary``, ``gen_summary``, per-verb summaries, backend paths, and
    ``event_rows``; the companion CSV writes one event row with GT/generated
    distances and hit indicators. Per root, ``run_metrics_20runs.csv`` and
    ``per_verb_summary_20runs.csv`` contain run/verb summaries, while
    ``run_metric_stats_20runs.json`` stores population mean/std/min/max and the
    source run rows. Filenames retain ``20runs`` even when the run count differs.

Example:
    python event138_eval_pkg/scripts/eval_runs.py animation/model_A \\
        --npz_name results_rotroot135.npz --skip_existing

Notes:
    Existing caches are reused without verifying their metadata against the
    selected evaluator. Rebuild the GT cache after any checkpoint or evaluator
    configuration change. Output ``evaluator_kind`` is inferred from availability
    of the package's default event checkpoint, not validated against effective
    ``--evaluator_ckpt`` and ``--evaluator_cfg`` override paths.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

# ── path setup ────────────────────────────────────────────────────────────────
PKG_DIR     = Path(__file__).resolve().parent.parent   # event138_eval_pkg/
_AUTO_DROOT = PKG_DIR.parent                           # datasets/ (auto)

def _setup_paths(datasets_root: Path) -> None:
    for p in [str(PKG_DIR / "lib"), str(datasets_root), str(datasets_root / "evalutil")]:
        if p not in sys.path:
            sys.path.insert(0, p)

# ── defaults ──────────────────────────────────────────────────────────────────
_CKPT_EVENT138 = PKG_DIR / "checkpoints" / "event138_singleevent" / "eventpair_eval.ckpt"
_CKPT_LONGPAIR = PKG_DIR / "checkpoints" / "longpair138_norm"     / "longpair_eval.ckpt"
_CFG_EVENT138  = PKG_DIR / "configs" / "flexible_eval_singleevent138_norm_flat_textdedup.yaml"
_CFG_LONGPAIR  = PKG_DIR / "configs" / "flexible_eval_longpair138_norm.yaml"
_BUILD_GT_SCRIPT = PKG_DIR / "scripts" / "build_gt_cache.py"

def _use_event138() -> bool:
    return _CKPT_EVENT138.is_file()

def _default_ckpt() -> Path:
    return _CKPT_EVENT138 if _use_event138() else _CKPT_LONGPAIR

def _default_cfg() -> Path:
    return _CFG_EVENT138 if _use_event138() else _CFG_LONGPAIR

EVALUATOR_KIND = "event138_singleevent" if _use_event138() else "longpair138_norm"
OUT_JSON_NAME  = "event_eval_event138_norm.json"
OUT_CSV_NAME   = "event_eval_event138_norm.csv"


# ── CLI ───────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate event-level generated motion directories (138D protocol).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("run_roots", nargs="+",
                   help="One or more run_root directories, each containing run_01..run_N subdirectories.")
    p.add_argument("--datasets_root", default=str(_AUTO_DROOT),
                   help="Datasets root directory (holds HumanML3D/, animation/, models/, etc.). "
                        "Defaults to the parent directory of event138_eval_pkg.")
    p.add_argument("--npz_name", default="results_rotroot135.npz",
                   help="File name of the generated-results NPZ inside each run_* subdirectory (default: results_rotroot135.npz).")
    p.add_argument("--out_subdir", default="event138_eval",
                   help="Name of the output directory created under each run_root (default: event138_eval).")
    p.add_argument("--gt_embed_npz", default="",
                   help="Path to a prebuilt GT embedding NPZ. Leave empty to build it automatically via build_gt_cache.py.")
    p.add_argument("--gt_cache_root", default="",
                   help="GT cache root directory (default: <datasets_root>/checkpoints/newproj/analysis/event138_cache).")
    p.add_argument("--event_cache_override", default="",
                   help="Explicit event cache JSON path, used when summary.json has no event_cache field.")
    p.add_argument("--evaluator_ckpt", default=str(_default_ckpt()),
                   help="Eval model checkpoint (defaults to event138_singleevent or longpair138_norm, chosen automatically).")
    p.add_argument("--evaluator_cfg", default=str(_default_cfg()),
                   help="YAML config of the eval model.")
    p.add_argument("--stats_mean", default="HumanML3D/split_eventcache_raw30_v3/event_alignstart_train_mean.npy",
                   help="Normalization mean .npy, relative to datasets_root.")
    p.add_argument("--stats_std",  default="HumanML3D/split_eventcache_raw30_v3/event_alignstart_train_std.npy",
                   help="Normalization std .npy, relative to datasets_root.")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--eval_batch_size", type=int, default=60,
                   help="Evaluation batch size, used for both feature encoding and R@k retrieval (default: 60).")
    p.add_argument("--eval_seed", type=int, default=3407,
                   help="Seed for batch shuffling (default: 3407; must match the seed used to build the GT cache).")
    p.add_argument("--retrieval_scope", default="batch", choices=["batch", "global"],
                   help="R@k retrieval scope: batch (default, with dedup) or global (rank over the full set).")
    p.add_argument("--skip_existing", action="store_true",
                   help="Skip run directories that already have both JSON and CSV outputs.")
    return p.parse_args()


# ── helpers ───────────────────────────────────────────────────────────────────
def resolve_device(arg: str) -> str:
    return ("cuda" if torch.cuda.is_available() else "cpu") if arg == "auto" else arg

def iter_unique_paths(paths: Iterable[str]) -> List[Path]:
    seen, out = set(), []
    for raw in paths:
        p = Path(raw).expanduser().resolve()
        if p not in seen:
            seen.add(p); out.append(p)
    return out

def list_run_dirs(run_root: Path) -> List[Path]:
    dirs = [p for p in run_root.iterdir() if p.is_dir() and p.name.startswith("run_")]
    dirs.sort(key=lambda p: p.name)
    return dirs

def load_summary(run_dir: Path) -> Dict[str, Any]:
    sp = run_dir / "summary.json"
    if not sp.is_file():
        raise FileNotFoundError(f"Missing summary.json: {sp}")
    return json.loads(sp.read_text(encoding="utf-8"))

def load_event_keys_from_cache(cache_path: Path) -> set:
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    items = payload.get("items", payload)
    if isinstance(items, dict):
        return set(items.keys())
    if isinstance(items, list):
        return {str(i.get("event_key") or i.get("key")) for i in items
                if isinstance(i, dict) and (i.get("event_key") or i.get("key"))}
    raise ValueError(f"Unsupported event cache structure: {cache_path}")

def load_generated_npz_keys(npz_path: Path) -> set:
    with np.load(npz_path, allow_pickle=False) as p:
        return set(p.files)


def resolve_event_cache(
    run_dir: Path,
    npz_name: str,
    datasets_root: Path,
    event_cache_override: str = "",
) -> Tuple[Path, str]:
    """Resolve the event cache whose identity set exactly matches a run NPZ.

    Args:
        run_dir: Directory containing ``summary.json`` and ``npz_name``.
        npz_name: Generated NPZ filename. Its member names are event keys.
        datasets_root: Base for relative event-cache paths and the conventional
            split-specific fallback.
        event_cache_override: Optional first-priority event-cache path.

    Returns:
        ``(cache_path, split)``. The split comes from ``event_split``, then
        ``split``, and defaults to ``"test"``. Candidate order is the override
        or summary path followed by the conventional split cache.

    Raises:
        FileNotFoundError: If ``summary.json`` is absent.
        ValueError: If no existing candidate has exactly the generated NPZ's key
            set, or a candidate cache has an unsupported top-level structure.
    """
    summary = load_summary(run_dir)
    split   = str(summary.get("event_split") or summary.get("split") or "test")
    raw_ec  = event_cache_override or str(summary.get("event_cache") or "")
    npz_keys = load_generated_npz_keys(run_dir / npz_name)

    candidates: List[Path] = []
    if raw_ec:
        rp = Path(raw_ec).expanduser()
        candidates.append(rp if rp.is_absolute() else (datasets_root / rp).resolve())
    candidates.append(
        datasets_root / "animation" / "newproj" / "motion_event_cache_raw30_v3" / f"motion_event_cache_{split}.json"
    )

    for c in candidates:
        if c.is_file() and load_event_keys_from_cache(c) == npz_keys:
            return c, split

    raise ValueError(
        f"Cannot find event cache matching NPZ keys in {run_dir / npz_name}.\n"
        f"  split={split!r}, event_cache={raw_ec!r}\n"
        f"  Tried: {[str(c) for c in candidates]}\n"
        f"  Hint: use --event_cache_override to specify the correct path."
    )


def ensure_gt_cache(
    *,
    args: argparse.Namespace,
    datasets_root: Path,
    event_cache_path: Path,
    event_split: str,
) -> Path:
    """Return a requested GT cache or build the conventional cache on demand.

    Args:
        args: CLI namespace containing cache, evaluator, normalization, device,
            and batch-size settings.
        datasets_root: Datasets directory used as the builder working directory.
        event_cache_path: Resolved event-cache JSON within ``datasets_root``.
        event_split: Split label included in the derived cache path.

    Returns:
        Absolute path to an existing or newly written embedding-cache NPZ.

    Raises:
        FileNotFoundError: If an explicit ``--gt_embed_npz`` does not exist.
        ValueError: If ``event_cache_path`` is outside ``datasets_root`` when a
            cache must be built.
        subprocess.CalledProcessError: If ``build_gt_cache.py`` fails.

    Notes:
        Existing files are returned without comparing stored evaluator metadata
        to the selected checkpoint/configuration; callers must maintain that
        coupling by rebuilding stale caches.
    """
    if str(args.gt_embed_npz).strip():
        gt = Path(args.gt_embed_npz).expanduser().resolve()
        if not gt.is_file():
            raise FileNotFoundError(f"--gt_embed_npz not found: {gt}")
        return gt

    cache_root = Path(args.gt_cache_root).expanduser().resolve() if args.gt_cache_root else \
        datasets_root / "checkpoints" / "newproj" / "analysis" / "event138_cache"
    gt = cache_root / f"{event_cache_path.parent.name}_{event_split}" / f"gt_{event_split}_embed.npz"
    if gt.is_file():
        return gt

    gt.parent.mkdir(parents=True, exist_ok=True)
    print(f"[build-gt] GT cache not found, building -> {gt}")
    subprocess.run([
        sys.executable, str(_BUILD_GT_SCRIPT),
        "--datasets_root",  str(datasets_root),
        "--event_cache",    str(event_cache_path.relative_to(datasets_root)),
        "--event_split",    str(event_split),
        "--device",         str(args.device),
        "--batch_size",     str(args.eval_batch_size),
        "--ckpt",           str(Path(args.evaluator_ckpt).resolve()),
        "--config",         str(Path(args.evaluator_cfg).resolve()),
        "--stats_mean",     str((datasets_root / args.stats_mean).resolve()),
        "--stats_std",      str((datasets_root / args.stats_std).resolve()),
        "--out_embed_npz",  str(gt),
    ], check=True, cwd=str(datasets_root))
    return gt


def load_gt_bundle(gt_embed_npz: Path, load_embedding_dataset_fn: Any) -> Dict[str, Any]:
    """Load and reorder a GT cache by event UID for deterministic evaluation.

    Args:
        gt_embed_npz: Cache following the ``build_gt_cache.py`` NPZ contract.
        load_embedding_dataset_fn: Loader returning metadata, row records, and
            aligned text/motion embedding arrays.

    Returns:
        Mapping with original metadata/rows, ``rows_by_uid``, sorted ``uids``,
        float32 ``gt_text_emb`` and ``gt_motion_emb`` arrays of shape ``[N, D]``
        in UID order, and the set of generated-file ``gt_keys``.

    Raises:
        ValueError: If no rows can be stacked. Duplicate UIDs are silently
            collapsed to their last row and embedding by current behavior.
    """
    meta, rows_raw, text_emb_raw, motion_emb_raw = load_embedding_dataset_fn(gt_embed_npz)
    by_uid = {str(r.get("uid", "")): r for r in rows_raw}
    uids   = sorted(by_uid.keys())
    t_by_uid = {str(r.get("uid", "")): v for r, v in zip(rows_raw, text_emb_raw)}
    m_by_uid = {str(r.get("uid", "")): v for r, v in zip(rows_raw, motion_emb_raw)}
    return {
        "meta":          meta,
        "rows_raw":      rows_raw,
        "rows_by_uid":   by_uid,
        "uids":          uids,
        "gt_text_emb":   np.stack([t_by_uid[u] for u in uids]).astype(np.float32),
        "gt_motion_emb": np.stack([m_by_uid[u] for u in uids]).astype(np.float32),
        "gt_keys":       {str(r.get("key", "")) for r in rows_raw},
    }


# ── feature conversion ────────────────────────────────────────────────────────
def gen_arr_to_feat138(
    arr: np.ndarray,
    key: str,
    motion135_to_motion16_fn: Any,
    motion18_to_motion16_fn: Any,
    apply_align_start_fn: Any,
    motion16_to_feat138_fn: Any,
    normalizer: Any,
) -> np.ndarray:
    """Convert a generated motion to normalized ALIGN_START CUSTOM138.

    Args:
        arr: Float-like ``[T, 135]`` rotroot135, ``[T, J>=22, D>=18]``
            motion18, or ``[T, J>=22, D>=12]`` motion16-like input. Rotroot135
            uses SMPL forward kinematics; motion18 recomputes the evaluator's
            16-channel layout; motion16-like inputs are sliced to 22 joints and
            16 channels.
        key: Event key included in shape errors.
        motion135_to_motion16_fn: Rotroot135 conversion callable.
        motion18_to_motion16_fn: Joint-feature conversion callable.
        apply_align_start_fn: Callable that re-anchors the clip start.
        motion16_to_feat138_fn: Callable that normalizes and packs features.
        normalizer: Motion16 normalizer carrying evaluator training statistics.

    Returns:
        Float32 array of shape ``[T, 138]``: normalized joint rot6d in
        columns 0:132, root XYZ position in 132:135, and root XYZ velocity in
        135:138.

    Raises:
        ValueError: If ``arr`` has none of the supported shapes.
    """
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[1] == 135:
        motion16 = motion135_to_motion16_fn(arr)
    elif arr.ndim == 3 and arr.shape[1] >= 22 and arr.shape[2] >= 18:
        motion16 = motion18_to_motion16_fn(
            torch.from_numpy(arr[:, :22].astype(np.float32)).float()
        ).cpu().numpy()[:, :22, :16]
    elif arr.ndim == 3 and arr.shape[1] >= 22 and arr.shape[2] >= 12:
        motion16 = arr[:, :22, :16].copy()
    else:
        raise ValueError(
            f"Unsupported motion shape for key {key!r}: {arr.shape}. "
            "Expected (T,135) or (T,J>=22,D>=12)."
        )
    motion16 = apply_align_start_fn(motion16)
    return motion16_to_feat138_fn(motion16, normalizer)


def encode_motion_batch(model: Any, feats: List[np.ndarray], batch_size: int, device: str) -> np.ndarray:
    """Encode variable-length CUSTOM138 sequences without changing row order.

    Args:
        model: Evaluator exposing ``encode_motion(padded, lengths)``.
        feats: Float-like arrays of shape ``[T_i, 138]``.
        batch_size: Maximum sequences per encoding batch.
        device: Torch device for padded tensors and length vectors.

    Returns:
        Float32 motion embeddings of shape ``[N, 512]``.

    Raises:
        ValueError: If ``feats`` is empty, because concatenation has no input.
    """
    results = []
    for i in range(0, len(feats), batch_size):
        batch = feats[i:i + batch_size]
        with torch.no_grad():
            tensors = [torch.from_numpy(f).float() for f in batch]
            padded  = pad_sequence(tensors, batch_first=True).to(device)
            lengths = torch.tensor([f.shape[0] for f in tensors], dtype=torch.long).to(device)
            results.append(model.encode_motion(padded, lengths).cpu().numpy().astype(np.float32))
    return np.concatenate(results, axis=0)


# ── per-run eval ──────────────────────────────────────────────────────────────
def summarize_subset(rows: List[Any], metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Average per-event retrieval metrics over a row subset.

    Args:
        rows: Event records used only to report ``num_events``.
        metrics: ``mm_dist`` with shape ``[N]`` and cumulative ``top_k_mat``
            with shape ``[N, 3]``.

    Returns:
        JSON-ready ``num_events``, mean ``weighted_mm_dist`` (lower is better),
        and mean ``weighted_R1/R2/R3`` hit rates (higher is better). Empty inputs
        produce zeros. Despite the field names, all rows receive equal weight.
    """
    mm     = np.asarray(metrics["mm_dist"],    dtype=np.float64)
    top_k  = np.asarray(metrics["top_k_mat"],  dtype=np.float64)
    return {
        "num_events":     int(len(rows)),
        "weighted_mm_dist": float(mm.mean())         if len(mm)     else 0.0,
        "weighted_R1":      float(top_k[:, 0].mean()) if len(top_k) else 0.0,
        "weighted_R2":      float(top_k[:, 1].mean()) if len(top_k) else 0.0,
        "weighted_R3":      float(top_k[:, 2].mean()) if len(top_k) else 0.0,
    }


def run_eval_for_npz(
    *,
    npz_path: Path,
    gt_embed_npz: Path,
    out_json: Path,
    out_csv: Path,
    args: argparse.Namespace,
    gt_bundle: Dict[str, Any],
    model: Any,
    normalizer: Any,
    device: str,
    ckpt_path: Path,
    cfg_path: Path,
    # injected functions (avoid re-import)
    motion135_to_motion16_fn: Any,
    motion18_to_motion16_fn: Any,
    apply_align_start_fn: Any,
    motion16_to_feat138_fn: Any,
    evaluate_split_fn: Any,
    compute_fid_fn: Any,
    make_json_serializable_fn: Any,
) -> None:
    """Evaluate one generated NPZ and write its event-level JSON and CSV.

    Args:
        npz_path: NPZ mapping every GT row's ``key`` to one generated motion.
        gt_embed_npz: Source GT cache path recorded in the output.
        out_json: Destination for protocol, summaries, backend, and event rows.
        out_csv: Destination for the flat per-event table.
        args: CLI namespace supplying retrieval scope, seed, and batch size.
        gt_bundle: UID-indexed GT rows and float32 ``[N, D]`` embeddings from
            :func:`load_gt_bundle`.
        model: Evaluator used to encode generated CUSTOM138 motion.
        normalizer: Evaluator motion16 normalization statistics.
        device: Torch encoding device.
        ckpt_path: Evaluator checkpoint path recorded in output metadata.
        cfg_path: Evaluator YAML path recorded in output metadata.
        motion135_to_motion16_fn: Injected rotroot135 converter.
        motion18_to_motion16_fn: Injected joint-feature converter.
        apply_align_start_fn: Injected clip alignment function.
        motion16_to_feat138_fn: Injected CUSTOM138 packing function.
        evaluate_split_fn: Retrieval evaluator returning per-row distances and
            cumulative top-k hits.
        compute_fid_fn: Full-set generated-versus-GT motion FID callable.
        make_json_serializable_fn: Converter for NumPy-bearing output objects.

    Raises:
        ValueError: If generated NPZ keys do not exactly match GT keys, a motion
            shape is unsupported, or an encoding/evaluation input is empty.

    Notes:
        Batch retrieval uses the same seeded pool construction independently for
        GT and generated motions. A tail pool with fewer than three candidates
        inherits the evaluator's zero-padding of unavailable R@K columns.
    """
    payload        = np.load(npz_path, allow_pickle=False)
    rows_raw       = gt_bundle["rows_raw"]
    rows_by_uid    = gt_bundle["rows_by_uid"]
    uids           = gt_bundle["uids"]
    gt_text_emb    = gt_bundle["gt_text_emb"]
    gt_motion_emb  = gt_bundle["gt_motion_emb"]
    gt_keys        = gt_bundle["gt_keys"]

    missing = [str(r.get("key", "")) for r in rows_raw if str(r.get("key", "")) not in payload.files]
    extra   = [k for k in payload.files if k not in gt_keys]
    if missing:
        raise ValueError(f"NPZ missing {len(missing)} GT keys: {missing[:5]}...")
    if extra:
        raise ValueError(f"NPZ has {len(extra)} unexpected keys: {extra[:5]}...")

    gen_feats: List[np.ndarray] = []
    gen_uid_order: List[str] = []
    for row in rows_raw:
        key = str(row.get("key", ""))
        uid = str(row.get("uid", ""))
        arr = np.asarray(payload[key], dtype=np.float32)
        feat = gen_arr_to_feat138(
            arr, key,
            motion135_to_motion16_fn, motion18_to_motion16_fn,
            apply_align_start_fn, motion16_to_feat138_fn, normalizer,
        )
        gen_feats.append(feat)
        gen_uid_order.append(uid)

    gen_motion_emb_raw = encode_motion_batch(model, gen_feats, int(args.eval_batch_size), device)
    gen_motion_by_uid  = {uid: v for uid, v in zip(gen_uid_order, gen_motion_emb_raw)}

    rows          = [rows_by_uid[uid] for uid in uids]
    gen_motion_emb = np.stack([gen_motion_by_uid[uid] for uid in uids]).astype(np.float32)

    eval_kw = dict(
        batch_size=int(args.eval_batch_size),
        retrieval_scope=str(args.retrieval_scope),
        batch_seed=int(args.eval_seed),
    )
    gt_metrics  = evaluate_split_fn(rows, gt_text_emb, gt_motion_emb,  **eval_kw)
    gen_metrics = evaluate_split_fn(rows, gt_text_emb, gen_motion_emb, **eval_kw)
    fid = compute_fid_fn(gen_motion_emb, gt_motion_emb)

    per_verb: Dict[str, Any] = {}
    for verb in sorted({str(r.get("verb", "")) for r in rows}):
        idx = [i for i, r in enumerate(rows) if str(r.get("verb", "")) == verb]
        vrows = [rows[i] for i in idx]
        per_verb[verb] = {
            "verb": verb,
            "gt_summary":  summarize_subset(vrows, {"mm_dist": gt_metrics["mm_dist"][idx],  "top_k_mat": gt_metrics["top_k_mat"][idx]}),
            "gen_summary": summarize_subset(vrows, {"mm_dist": gen_metrics["mm_dist"][idx], "top_k_mat": gen_metrics["top_k_mat"][idx]}),
        }

    event_rows = []
    for i, row in enumerate(rows):
        seg = list(row.get("seg", [0, 0]))
        event_rows.append({
            "uid": str(row.get("uid", "")),           "verb": str(row.get("verb", "")),
            "key": str(row.get("key", "")),           "name": str(row.get("name", "")),
            "source_line_idx": int(row.get("source_line_idx", -1)),
            "seg_start": int(seg[0]) if len(seg) > 0 else 0,
            "seg_end":   int(seg[1]) if len(seg) > 1 else 0,
            "event_length_frames": int(row.get("event_length_frames", 0)),
            "caption":    str(row.get("caption", "")),
            "event_text": str(row.get("event_text", "")),
            "gt_mm_dist":  float(gt_metrics["mm_dist"][i]),
            "gt_r1_hit":   float(gt_metrics["top_k_mat"][i, 0]),
            "gt_r2_hit":   float(gt_metrics["top_k_mat"][i, 1]),
            "gt_r3_hit":   float(gt_metrics["top_k_mat"][i, 2]),
            "gen_mm_dist": float(gen_metrics["mm_dist"][i]),
            "gen_r1_hit":  float(gen_metrics["top_k_mat"][i, 0]),
            "gen_r2_hit":  float(gen_metrics["top_k_mat"][i, 1]),
            "gen_r3_hit":  float(gen_metrics["top_k_mat"][i, 2]),
        })

    payload_out = {
        "eval_mode":       "online_encode_138d",
        "evaluator_kind":  EVALUATOR_KIND,
        "feature_dim":     138,
        "align_start":     True,
        "retrieval_scope": str(args.retrieval_scope),
        "eval_seed":       int(args.eval_seed),
        "eval_batch_size": int(args.eval_batch_size),
        "dedup_constraints": ["verb+name", "local_text"],
        "gt_embed_npz":    str(gt_embed_npz),
        "generated_npz":   str(npz_path.resolve()),
        "num_events_total":int(len(rows)),
        "gt_summary":      summarize_subset(rows, gt_metrics),
        "gen_summary":     {**summarize_subset(rows, gen_metrics), "weighted_fid": float(fid)},
        "per_verb":        per_verb,
        "backend":         {"ckpt": str(ckpt_path), "cfg": str(cfg_path)},
        "event_rows":      event_rows,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(make_json_serializable_fn(payload_out), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    fieldnames = ["uid","verb","key","name","source_line_idx","seg_start","seg_end",
                  "event_length_frames","caption","event_text",
                  "gt_mm_dist","gt_r1_hit","gt_r2_hit","gt_r3_hit",
                  "gen_mm_dist","gen_r1_hit","gen_r2_hit","gen_r3_hit"]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader(); w.writerows(event_rows)
    print(json.dumps({
        "evaluator_kind":  EVALUATOR_KIND,
        "num_events_total":payload_out["num_events_total"],
        "gt_summary":      payload_out["gt_summary"],
        "gen_summary":     payload_out["gen_summary"],
        "output_json":     str(out_json),
    }, indent=2, ensure_ascii=False))


# ── multi-run summary ─────────────────────────────────────────────────────────
def metric_stats(values: List[float]) -> Dict[str, float]:
    """Compute population statistics for one metric across runs.

    Args:
        values: Scalar metric values, one per run.

    Returns:
        ``mean``, population ``std``, ``min``, and ``max``. Empty input maps all
        fields to zero; a singleton has zero standard deviation.
    """
    if not values:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    if len(values) == 1:
        v = float(values[0])
        return {"mean": v, "std": 0.0, "min": v, "max": v}
    return {
        "mean": float(statistics.mean(values)),
        "std":  float(statistics.pstdev(values)),
        "min":  float(min(values)),
        "max":  float(max(values)),
    }


def summarize_root(run_root: Path, out_dir: Path) -> Dict[str, Any]:
    """Aggregate all completed per-run JSON files beneath one output root.

    Args:
        run_root: Evaluated generation root recorded in the JSON summary.
        out_dir: Directory containing ``run_*/event_eval_event138_norm.json``.

    Returns:
        JSON-ready mapping with ``num_runs``, per-metric population statistics,
        source run rows, and per-verb statistics. Matching distance and FID are
        lower-is-better; R@K fields are higher-is-better rates.

    Raises:
        ValueError: If no per-run JSON is present.

    Notes:
        Writes ``run_metrics_20runs.csv``, ``per_verb_summary_20runs.csv``, and
        ``run_metric_stats_20runs.json``. CSV run rows contain weighted metrics,
        event count, and absolute source JSON path. Per-verb CSV rows contain
        means and population standard deviations; the JSON additionally retains
        min/max and per-run records.
    """
    run_jsons = sorted(out_dir.glob(f"run_*/{OUT_JSON_NAME}"))
    if not run_jsons:
        raise ValueError(f"No per-run JSON found under {out_dir}")

    run_rows: List[Dict[str, Any]] = []
    per_verb_vals: Dict[str, Dict[str, List[float]]] = {}

    for jp in run_jsons:
        d = json.loads(jp.read_text(encoding="utf-8"))
        gs = d.get("gen_summary", {})
        run_rows.append({
            "run":              jp.parent.name,
            "weighted_mm_dist": float(gs.get("weighted_mm_dist", 0)),
            "weighted_R1":      float(gs.get("weighted_R1", 0)),
            "weighted_R2":      float(gs.get("weighted_R2", 0)),
            "weighted_R3":      float(gs.get("weighted_R3", 0)),
            "weighted_fid":     float(gs.get("weighted_fid", 0)),
            "num_events":       int(gs.get("num_events", d.get("num_events_total", 0))),
            "json_path":        str(jp.resolve()),
        })
        for verb, vd in d.get("per_verb", {}).items():
            gv = vd.get("gen_summary", {})
            b  = per_verb_vals.setdefault(verb, {k: [] for k in
                 ["weighted_mm_dist","weighted_R1","weighted_R2","weighted_R3","num_events"]})
            b["weighted_mm_dist"].append(float(gv.get("weighted_mm_dist", 0)))
            b["weighted_R1"].append(float(gv.get("weighted_R1", 0)))
            b["weighted_R2"].append(float(gv.get("weighted_R2", 0)))
            b["weighted_R3"].append(float(gv.get("weighted_R3", 0)))
            b["num_events"].append(float(gv.get("num_events", 0)))

    summary = {
        "run_root":      str(run_root.resolve()),
        "evaluator_kind":EVALUATOR_KIND,
        "num_runs":      len(run_rows),
        "metrics": {k: metric_stats([r[k] for r in run_rows])
                    for k in ["weighted_mm_dist","weighted_R1","weighted_R2","weighted_R3","weighted_fid"]},
        "runs":     run_rows,
        "per_verb": {
            verb: {k: metric_stats(vals) for k, vals in b.items()}
            for verb, b in sorted(per_verb_vals.items())
        },
    }

    fn_run = ["run","weighted_mm_dist","weighted_R1","weighted_R2","weighted_R3","weighted_fid","num_events","json_path"]
    with (out_dir / "run_metrics_20runs.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fn_run); w.writeheader(); w.writerows(run_rows)

    fn_verb = ["verb","mm_dist_mean","mm_dist_std","R1_mean","R1_std","R2_mean","R2_std","R3_mean","R3_std","num_events_mean"]
    with (out_dir / "per_verb_summary_20runs.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fn_verb); w.writeheader()
        for verb, vp in sorted(summary["per_verb"].items()):
            w.writerow({"verb": verb,
                        "mm_dist_mean": vp["weighted_mm_dist"]["mean"], "mm_dist_std": vp["weighted_mm_dist"]["std"],
                        "R1_mean": vp["weighted_R1"]["mean"],           "R1_std": vp["weighted_R1"]["std"],
                        "R2_mean": vp["weighted_R2"]["mean"],           "R2_std": vp["weighted_R2"]["std"],
                        "R3_mean": vp["weighted_R3"]["mean"],           "R3_std": vp["weighted_R3"]["std"],
                        "num_events_mean": vp["num_events"]["mean"]})

    (out_dir / "run_metric_stats_20runs.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


# ── main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    """Evaluate every discovered run and write per-run and cross-run artifacts.

    Raises:
        FileNotFoundError: If a run root, summary, generated NPZ, explicit cache,
            evaluator asset, or normalization file is missing.
        ValueError: If run discovery, cache-key matching, motion conversion, or
            generated-versus-GT key validation fails.
        subprocess.CalledProcessError: If automatic GT-cache construction fails.
    """
    args = parse_args()
    datasets_root = Path(args.datasets_root).resolve()
    _setup_paths(datasets_root)

    from event_data_utils import (
        apply_align_start, build_normalizer, motion16_to_feat138,
        motion135_to_motion16, motion18_to_motion16, load_embedding_dataset,
    )
    from eval_event_metrics import compute_fid, evaluate_split, make_json_serializable
    from extract_chain_embeddings import build_model

    device    = resolve_device(str(args.device))
    ckpt_path = Path(args.evaluator_ckpt).resolve()
    cfg_path  = Path(args.evaluator_cfg).resolve()
    normalizer = build_normalizer(
        datasets_root / args.stats_mean,
        datasets_root / args.stats_std,
    )

    print(f"[eval] loading evaluator: {ckpt_path.name}  device={device}")
    model, report = build_model(cfg_path, ckpt_path, device)
    model.eval()
    print(f"[eval] unexpected keys: {report['unexpected_keys']}")

    gt_cache_by_spec: Dict[Tuple[Path, str], Path] = {}
    gt_bundle_by_embed: Dict[Path, Dict[str, Any]] = {}

    for run_root in iter_unique_paths(args.run_roots):
        if not run_root.is_dir():
            raise FileNotFoundError(f"run_root not found: {run_root}")
        out_dir  = run_root / str(args.out_subdir)
        out_dir.mkdir(parents=True, exist_ok=True)
        run_dirs = list_run_dirs(run_root)
        if not run_dirs:
            raise ValueError(f"No run_* dirs under {run_root}")

        cache_path, split = resolve_event_cache(
            run_dirs[0], str(args.npz_name), datasets_root,
            event_cache_override=str(args.event_cache_override),
        )
        cache_key = (cache_path, split)
        gt_npz = gt_cache_by_spec.get(cache_key)
        if gt_npz is None:
            gt_npz = ensure_gt_cache(
                args=args, datasets_root=datasets_root,
                event_cache_path=cache_path, event_split=split,
            )
            gt_cache_by_spec[cache_key] = gt_npz
        print(f"[gt] {run_root.name} -> {gt_npz}")

        gt_bundle = gt_bundle_by_embed.get(gt_npz)
        if gt_bundle is None:
            gt_bundle = load_gt_bundle(gt_npz, load_embedding_dataset)
            gt_bundle_by_embed[gt_npz] = gt_bundle

        for run_dir in run_dirs:
            npz_path  = run_dir / str(args.npz_name)
            if not npz_path.is_file():
                raise FileNotFoundError(f"Missing NPZ: {npz_path}")
            per_out = out_dir / run_dir.name
            per_out.mkdir(parents=True, exist_ok=True)
            out_json = per_out / OUT_JSON_NAME
            out_csv  = per_out / OUT_CSV_NAME
            if args.skip_existing and out_json.is_file() and out_csv.is_file():
                print(f"[skip] {run_root.name}/{run_dir.name}")
                continue
            print(f"[eval] {run_root.name}/{run_dir.name}")
            run_eval_for_npz(
                npz_path=npz_path, gt_embed_npz=gt_npz,
                out_json=out_json, out_csv=out_csv,
                args=args, gt_bundle=gt_bundle,
                model=model, normalizer=normalizer,
                device=device, ckpt_path=ckpt_path, cfg_path=cfg_path,
                motion135_to_motion16_fn=motion135_to_motion16,
                motion18_to_motion16_fn=motion18_to_motion16,
                apply_align_start_fn=apply_align_start,
                motion16_to_feat138_fn=motion16_to_feat138,
                evaluate_split_fn=evaluate_split,
                compute_fid_fn=compute_fid,
                make_json_serializable_fn=make_json_serializable,
            )

        summary = summarize_root(run_root, out_dir)
        print(f"[done] {run_root.name} ({summary['num_runs']} runs) -> {out_dir / 'run_metric_stats_20runs.json'}")


if __name__ == "__main__":
    main()
