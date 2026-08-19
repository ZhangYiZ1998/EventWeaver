"""Evaluate legacy ab-chain event NPZs with a 138D text-motion evaluator.

For every ``run_*`` directory, this command validates generated event keys
against an event cache, reuses or builds a checkpoint-bound GT embedding cache,
encodes generated motions, and reports MMDist, R@1/2/3, and evaluator-space
FID. Its historical batch retrieval drops tails that cannot form a full unique
batch; it is not the current ``event138_eval_pkg`` closed-set/per-sample
protocol. The parsed ``--retrieval_scope`` value is recorded in output but the
implementation always executes that batch-deduplicated protocol.

Inputs: One or more roots containing ``run_*/summary.json`` and a generated
    event NPZ. Each NPZ maps an event key to float motion shaped ``(T,135)``
    (rot6d ``0:132`` plus root position ``132:135``) or
    ``(T,J>=22,D>=12)`` motion16/18 data. Also reads an event cache,
    normalization statistics, and evaluator checkpoint/config.
Outputs: Per run, a JSON containing evaluator/input metadata, GT/generated
    summaries, per-verb summaries, and ``event_rows``; a CSV with one event per
    row; and root-level JSON/CSV aggregates. For two or more roots, also writes
    a combined comparison JSON under the datasets analysis directory.

Example:
    cd <datasets_root>
    python eval138_bundle/scripts/eval_ab_chain_event138.py \
        animation/ab_chain/noroll animation/ab_chain/rollout \
        --npz_name results_b_rollout_rotroot135.npz
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

# ── path setup ──────────────────────────────────────────────────────────────
BUNDLE_DIR = Path(__file__).resolve().parent.parent
_AUTO_DATASETS_ROOT = BUNDLE_DIR.parent

def _setup_paths(datasets_root: Path) -> None:
    for p in [str(datasets_root), str(datasets_root / "evalutil")]:
        if p not in sys.path:
            sys.path.insert(0, p)

# ── defaults ─────────────────────────────────────────────────────────────────
_DEFAULT_CKPT_EVENT138 = BUNDLE_DIR / "checkpoints" / "event138_singleevent" / "best.ckpt"
_DEFAULT_CKPT_LONGPAIR = BUNDLE_DIR / "checkpoints" / "longpair138_norm" / "longpair_eval.ckpt"
_DEFAULT_CFG_EVENT138  = BUNDLE_DIR / "configs" / "flexible_eval_singleevent138_norm_flat_textdedup.yaml"
_DEFAULT_CFG_LONGPAIR  = BUNDLE_DIR / "configs" / "flexible_eval_longpair138_norm.yaml"
_GT_CACHE_SCRIPT       = BUNDLE_DIR / "scripts" / "build_event138_gt_cache.py"
_DEFAULT_STATS_MEAN    = "HumanML3D/split_eventcache_raw30_v3/event_alignstart_train_mean.npy"
_DEFAULT_STATS_STD     = "HumanML3D/split_eventcache_raw30_v3/event_alignstart_train_std.npy"
_DEFAULT_EVENT_BANK    = "animation/newproj/motion_event_cache_new"
EVALUATOR_KIND         = "longpair138_norm"
OUT_JSON_NAME          = "event_eval_longpair138_norm.json"
OUT_CSV_NAME           = "event_eval_longpair138_norm.csv"


def _default_ckpt() -> Path:
    return _DEFAULT_CKPT_EVENT138 if _DEFAULT_CKPT_EVENT138.is_file() else _DEFAULT_CKPT_LONGPAIR

def _default_cfg() -> Path:
    return _DEFAULT_CFG_EVENT138 if _DEFAULT_CKPT_EVENT138.is_file() else _DEFAULT_CFG_LONGPAIR


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    """Parse run discovery, evaluator, cache, metric, and output arguments."""
    p = argparse.ArgumentParser()
    p.add_argument("run_roots", nargs="+")
    p.add_argument("--datasets_root", default=str(_AUTO_DATASETS_ROOT))
    p.add_argument("--npz_name", default="results_b_rollout_rotroot135.npz")
    p.add_argument("--out_subdir", default="longpair138_eval")
    p.add_argument("--gt_embed_npz", default="",
                   help="Path to a prebuilt GT NPZ. Leave empty to build it automatically under standard138_cache/.")
    p.add_argument("--gt_cache_root", default="checkpoints/newproj/analysis/standard138_cache",
                   help="GT cache root directory, relative to datasets_root.")
    p.add_argument("--evaluator_ckpt", default=str(_default_ckpt()))
    p.add_argument("--evaluator_cfg",  default=str(_default_cfg()))
    p.add_argument("--stats_mean", default=_DEFAULT_STATS_MEAN)
    p.add_argument("--stats_std",  default=_DEFAULT_STATS_STD)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--eval_batch_size", type=int, default=64)
    p.add_argument("--eval_seed",       type=int, default=3407)
    p.add_argument("--retrieval_scope", default="batch", choices=["batch", "global"])
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--only_run", default="",
                   help="Process only the run subdirectory with this name (e.g. run_01) and skip the rest. Empty means process all.")
    p.add_argument("--event_cache", default="",
                   help="Explicit event cache JSON path, skipping auto-discovery. Use it when the NPZ keys do not match the default cache.")
    return p.parse_args()


# ── helpers ──────────────────────────────────────────────────────────────────

def resolve_device(d: str) -> str:
    return ("cuda" if torch.cuda.is_available() else "cpu") if d == "auto" else d


def iter_unique_paths(paths: Iterable[str]) -> List[Path]:
    ordered, seen = [], set()
    for raw in paths:
        p = Path(raw).expanduser().resolve()
        if p not in seen:
            seen.add(p); ordered.append(p)
    return ordered


def list_run_dirs(run_root: Path) -> List[Path]:
    dirs = [p for p in run_root.iterdir() if p.is_dir() and p.name.startswith("run_")]
    dirs.sort(key=lambda p: p.name)
    return dirs


def load_summary(run_dir: Path) -> Dict[str, Any]:
    """Load a run's ``summary.json`` mapping or raise if it is absent."""
    sp = run_dir / "summary.json"
    if not sp.is_file():
        raise FileNotFoundError(f"Missing summary.json: {run_dir}")
    return json.loads(sp.read_text(encoding="utf-8"))


def load_event_keys_from_cache(cache_path: Path) -> set:
    """Load event identities from either mapping- or list-style cache JSON."""
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    items = payload.get("items", payload)
    if isinstance(items, dict):
        return set(items.keys())
    if isinstance(items, list):
        return {str(i.get("event_key") or i.get("key")) for i in items
                if isinstance(i, dict) and (i.get("event_key") or i.get("key"))}
    raise ValueError(f"Unsupported cache structure: {cache_path}")


def load_generated_npz_keys(npz_path: Path) -> set:
    with np.load(npz_path, allow_pickle=False) as p:
        return set(p.files)


def resolve_event_cache_for_run(run_dir: Path, npz_name: str, datasets_root: Path) -> Tuple[Path, str]:
    """Find the event cache whose complete key set matches a generated NPZ.

    The run summary's absolute/relative ``event_cache`` is tried before the
    legacy default bank. Equality is exact, so missing or extra generated keys
    prevent a candidate from matching.
    """
    summary     = load_summary(run_dir)
    event_split = str(summary.get("event_split") or "test")
    raw_cache   = str(summary.get("event_cache") or "")
    npz_keys    = load_generated_npz_keys(run_dir / npz_name)

    candidates: List[Path] = []
    rp = Path(raw_cache).expanduser()
    if rp.is_absolute():
        candidates.append(rp)
    else:
        candidates += [
            (datasets_root / rp).resolve(),
            rp.resolve(),
        ]
    norm_split = event_split.strip() or "test"
    candidates.append(datasets_root / _DEFAULT_EVENT_BANK / f"motion_event_cache_{norm_split}.json")

    for c in candidates:
        if c.is_file() and load_event_keys_from_cache(c) == npz_keys:
            return c, event_split

    raise ValueError(
        f"No event cache matching {run_dir / npz_name}. "
        f"summary event_cache={raw_cache!r}, event_split={event_split!r}"
    )


def ensure_gt_cache(*, args: argparse.Namespace, datasets_root: Path,
                    event_cache_path: Path, event_split: str) -> Path:
    """Resolve an existing GT cache or invoke the bundle cache builder.

    Returns:
        Absolute NPZ path. An explicit ``--gt_embed_npz`` is accepted as-is
        after existence validation; an implicit cache is keyed only by event
        cache directory name and split, so callers must manually rebuild it
        after changing evaluator checkpoint/config or normalization statistics.

    Raises:
        FileNotFoundError: If an explicit cache path does not exist.
        subprocess.CalledProcessError: If cache construction fails.
    """
    if str(args.gt_embed_npz).strip():
        gt = Path(args.gt_embed_npz).expanduser().resolve()
        if not gt.is_file():
            raise FileNotFoundError(f"--gt_embed_npz not found: {gt}")
        return gt

    cache_root    = datasets_root / args.gt_cache_root
    cache_dir     = cache_root / f"{event_cache_path.parent.name}_{event_split}"
    gt_embed_path = cache_dir / f"gt_{event_split}_embed.npz"
    if gt_embed_path.is_file():
        return gt_embed_path

    cache_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(_GT_CACHE_SCRIPT),
        "--datasets_root",    str(datasets_root),
        "--event_cache",      str(event_cache_path),
        "--event_split",      event_split,
        "--device",           str(args.device),
        "--eval_batch_size",  str(args.eval_batch_size),
        "--ckpt",             str(Path(args.evaluator_ckpt).expanduser().resolve()),
        "--config",           str(Path(args.evaluator_cfg).expanduser().resolve()),
        "--stats_mean",       args.stats_mean,
        "--stats_std",        args.stats_std,
        "--out_embed_npz",    str(gt_embed_path),
    ]
    print(f"[build-gt] {event_cache_path} ({event_split}) -> {gt_embed_path}")
    subprocess.run(cmd, check=True, cwd=str(datasets_root))
    return gt_embed_path


def load_gt_bundle(gt_embed_npz: Path, datasets_root: Path) -> Dict[str, Any]:
    """Load a legacy embedding cache and index rows and 512D embeddings by UID.

    Returns:
        Mapping with decoded ``gt_metadata``/``gt_rows_raw``, UID lookup maps,
        sorted ``gt_uids``, float32 ``gt_text_emb`` and ``gt_motion_emb`` arrays
        shaped ``(N,512)``, and the stored event ``gt_keys`` set.
    """
    from evalutil.event_embedding_dataset import load_embedding_dataset
    meta, rows_raw, text_emb_raw, motion_emb_raw = load_embedding_dataset(gt_embed_npz)
    by_uid       = {str(r.get("uid", "")): dict(r) for r in rows_raw}
    text_by_uid  = {str(r.get("uid", "")): np.asarray(v, dtype=np.float32) for r, v in zip(rows_raw, text_emb_raw)}
    motion_by_uid= {str(r.get("uid", "")): np.asarray(v, dtype=np.float32) for r, v in zip(rows_raw, motion_emb_raw)}
    uids = sorted(by_uid.keys())
    return {
        "gt_metadata":   meta,
        "gt_rows_raw":   rows_raw,
        "gt_rows_by_uid":by_uid,
        "gt_uids":       uids,
        "gt_text_emb":   np.stack([text_by_uid[u]   for u in uids]).astype(np.float32),
        "gt_motion_emb": np.stack([motion_by_uid[u] for u in uids]).astype(np.float32),
        "gt_keys":       {str(r.get("key", "")) for r in rows_raw},
    }


# ── feature conversion ────────────────────────────────────────────────────────

def build_normalizer(datasets_root: Path, mean_rel: str, std_rel: str):
    """Build a 22-joint normalizer from dataset-relative mean/std arrays."""
    from data.datasetutil import MotionNormalizer
    n = MotionNormalizer("human3d")
    mean = np.load(datasets_root / mean_rel).astype(np.float32)[:22]
    std  = np.load(datasets_root / std_rel ).astype(np.float32)[:22]
    std  = np.where(np.abs(std) < 1e-8, 1.0, std)
    n.motion_mean = torch.from_numpy(mean).float()
    n.motion_std  = torch.from_numpy(std).float()
    return n


def apply_align_start(motion16: np.ndarray) -> np.ndarray:
    """Apply root-only start alignment to float motion16 ``(T,J,D)`` data."""
    from common.datautil import align_start as align_start_fn
    t = torch.from_numpy(motion16).float().unsqueeze(0)
    r, p = align_start_fn(t[..., 6:12], t[..., 0, 0:3])
    t[..., 6:12] = r; t[..., 0, 0:3] = p
    return t.squeeze(0).cpu().numpy().astype(np.float32)


def motion16_to_feat138(motion16: np.ndarray, normalizer) -> np.ndarray:
    """Normalize motion16 and return float32 ``(T,138)`` evaluator features.

    Layout is ``[22x6 rot6d,root_pos(3),root_vel(3)]`` using normalized joint-0
    channels ``0:6``; velocities retain the statistics' per-frame units.
    """
    t   = torch.from_numpy(np.asarray(motion16[:, :22], dtype=np.float32)).float()
    tn  = normalizer.forward(t)
    rot6d = tn[:, :, 6:12].reshape(tn.shape[0], 22 * 6)
    root  = tn[:, 0, :]
    return torch.cat([rot6d, root[:, 0:3], root[:, 3:6]], dim=-1).cpu().numpy().astype(np.float32)


def gen_arr_to_feat138(arr: np.ndarray, key: str, normalizer) -> np.ndarray:
    """Convert a generated array to aligned, normalized 138D features.

    Args:
        arr: Float-compatible ``(T,135)`` rotroot135, ``(T,J>=22,12:17)``
            motion16-like, or ``(T,J>=22,D>=18)`` motion18-like data.
        key: Event identity used in shape errors.
        normalizer: Configured HumanML3D motion normalizer.

    Returns:
        CPU float32 features shaped ``(T,138)``.

    Raises:
        ValueError: If the generated layout is unsupported.
    """
    from evalutil.event_embedding_dataset import motion135_to_motion16, motion18_to_motion16
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[1] == 135:
        m16 = motion135_to_motion16(arr)
    elif arr.ndim == 3 and arr.shape[1] >= 22 and arr.shape[2] >= 12:
        if arr.shape[2] >= 18:
            m16 = motion18_to_motion16(
                torch.from_numpy(arr[:, :22].astype(np.float32)).float()
            ).cpu().numpy()[:, :22, :16]
        else:
            m16 = arr[:, :22, :16].copy()
    else:
        raise ValueError(f"Unsupported gen motion shape for {key!r}: {arr.shape}")
    return motion16_to_feat138(apply_align_start(m16), normalizer)


def encode_motion_batch(model, feats: List[np.ndarray], batch_size: int, device: str) -> np.ndarray:
    """Pad variable-length ``(T,138)`` arrays and return float32 ``(N,512)`` embeddings."""
    results = []
    for start in range(0, len(feats), batch_size):
        batch = feats[start:start + batch_size]
        with torch.no_grad():
            tensors = [torch.from_numpy(f).float() for f in batch]
            padded  = pad_sequence(tensors, batch_first=True).to(device)
            lengths = torch.tensor([f.shape[0] for f in tensors], dtype=torch.long).to(device)
            results.append(model.encode_motion(padded, lengths).cpu().numpy().astype(np.float32))
    return np.concatenate(results, axis=0)


# ── per-run evaluation ────────────────────────────────────────────────────────

def summarize_subset(rows, metrics) -> Dict[str, Any]:
    """Average MMDist and available batch-retrieval hits for a row subset.

    ``top_k_mat`` rows excluded from a complete deduplicated batch contain NaN
    and are omitted from R@K, while MMDist always includes every row.
    """
    mm   = np.asarray(metrics["mm_dist"],   dtype=np.float64)
    topk = np.asarray(metrics["top_k_mat"], dtype=np.float64)
    # NaNs mark events excluded from full retrieval batches, so R@K averages only participants.
    n_participated = int(np.sum(~np.isnan(topk[:, 0]))) if len(topk) else 0
    return {
        "num_events":       int(len(rows)),
        "num_participated": n_participated,
        "weighted_mm_dist": float(mm.mean())                    if len(mm)   else 0.0,
        "weighted_R1":      float(np.nanmean(topk[:, 0]))       if len(topk) else 0.0,
        "weighted_R2":      float(np.nanmean(topk[:, 1]))       if len(topk) else 0.0,
        "weighted_R3":      float(np.nanmean(topk[:, 2]))       if len(topk) else 0.0,
    }


def write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    """Write fixed-schema per-event GT/generated metric rows to CSV."""
    fields = ["uid","verb","key","name","source_line_idx","seg_start","seg_end",
              "event_length_frames","caption","event_text",
              "gt_mm_dist","gt_r1_hit","gt_r2_hit","gt_r3_hit",
              "gen_mm_dist","gen_r1_hit","gen_r2_hit","gen_r3_hit"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def run_eval_for_npz(*, npz_path, gt_embed_npz, out_json, out_csv,
                     args, gt_bundle, model, normalizer, device,
                     ckpt_path, cfg_path, datasets_root) -> None:
    """Evaluate one generated event bank and write detailed JSON and CSV.

    Generated and cached GT event-key sets must match exactly. MMDist is a
    paired-row Euclidean distance; R@K uses seeded full batches unique by
    motion name and caption, with incomplete tails represented as NaN; FID is
    computed globally between generated and GT motion embeddings. Despite the
    recorded ``retrieval_scope``, this historical function does not branch on
    it.

    Outputs include cache/backend paths, protocol parameters, GT/generated
    summaries, per-verb summaries, and one ``event_rows`` record per cache row.
    The CSV contains the same row-level identities and hit/distance columns.
    """
    from evalutil.eval_event_metrics_standardized import compute_fid, make_json_serializable
    from evalutil.metrics import calculate_matching_score, calculate_R_precision
    import random as _random

    def _build_batches_with_replacement(identity_keys_, caption_keys_, batch_size_, seed_):
        """Build seeded full batches unique by identity and caption.

        Conflicting candidates are returned to the pool after eligible
        replacements are removed. Construction stops when a replacement set or
        another complete batch cannot be formed, so some events may never be
        evaluated for R@K.
        """
        rng = _random.Random(seed_)
        pool = list(range(len(identity_keys_)))
        rng.shuffle(pool)
        batches = []

        while len(pool) >= batch_size_:
            # Sampling local positions allows selected elements to be removed without reordering the pool.
            chosen_local = rng.sample(range(len(pool)), batch_size_)
            chosen_set = set(chosen_local)
            batch_candidates = [pool[i] for i in chosen_local]
            remaining_pool = [pool[i] for i in range(len(pool)) if i not in chosen_set]

            # A diagonal-positive retrieval batch cannot contain duplicate identities or captions.
            clean_batch, to_return = [], []
            seen_motion, seen_caption = set(), set()
            for idx in batch_candidates:
                mn, cap = identity_keys_[idx], caption_keys_[idx]
                if mn in seen_motion or cap in seen_caption:
                    to_return.append(idx)
                else:
                    clean_batch.append(idx)
                    seen_motion.add(mn)
                    seen_caption.add(cap)

            # Replace conflicts only with rows that preserve both uniqueness constraints.
            if to_return:
                return_mn  = {identity_keys_[i] for i in to_return}
                return_cap = {caption_keys_[i]  for i in to_return}
                eligible = [i for i in remaining_pool
                            if identity_keys_[i] not in seen_motion
                            and caption_keys_[i]  not in seen_caption
                            and identity_keys_[i] not in return_mn
                            and caption_keys_[i]  not in return_cap]
                n_needed = len(to_return)
                if len(eligible) < n_needed:
                    # An incomplete replacement would invalidate diagonal-only retrieval.
                    break
                rng.shuffle(eligible)
                replacements = eligible[:n_needed]
                replacements_set = set(replacements)
                remaining_pool = [i for i in remaining_pool if i not in replacements_set]
                clean_batch.extend(replacements)
                remaining_pool.extend(to_return)  # Conflicts may participate in a later compatible batch.

            batches.append(clean_batch)
            pool = remaining_pool

        return batches

    def _eval_with_dedup(rows_, text_emb_, motion_emb_, batch_size_, seed_):
        """Compute all-row MMDist and full-batch deduplicated R@1/2/3.

        Rows that cannot join a complete unique batch retain NaN retrieval hits
        and are omitted by :func:`summarize_subset`.
        """
        mm = np.asarray(calculate_matching_score(text_emb_, motion_emb_, sum_all=False), dtype=np.float64)
        n = len(rows_)
        identity_keys_ = [str(r.get("name", "")) for r in rows_]
        caption_keys_  = [str(r.get("caption", "")) for r in rows_]
        batches = _build_batches_with_replacement(
            identity_keys_, caption_keys_, batch_size_, seed_
        )
        # Preserve exclusion explicitly instead of silently treating tail events as misses.
        tkm = np.full((n, 3), np.nan, dtype=np.float64)
        for idx_list in batches:
            tc = text_emb_[idx_list]; mc = motion_emb_[idx_list]
            k = max(1, min(3, len(idx_list)))
            b = np.asarray(calculate_R_precision(tc, mc, top_k=k, sum_all=False), dtype=np.float64)
            if k < 3:
                b = np.concatenate([b, np.zeros((len(idx_list), 3 - k))], axis=1)
            tkm[np.asarray(idx_list, dtype=np.int64)] = b
        return {"mm_dist": mm, "top_k_mat": tkm}

    payload = np.load(npz_path, allow_pickle=False)
    gt_rows_raw   = gt_bundle["gt_rows_raw"]
    gt_rows_by_uid= gt_bundle["gt_rows_by_uid"]
    gt_uids       = gt_bundle["gt_uids"]
    gt_text_emb   = gt_bundle["gt_text_emb"]
    gt_motion_emb = gt_bundle["gt_motion_emb"]
    gt_keys       = gt_bundle["gt_keys"]

    missing = [str(r.get("key","")) for r in gt_rows_raw if str(r.get("key","")) not in payload.files]
    extra   = [k for k in payload.files if k not in gt_keys]
    if missing: raise ValueError(f"NPZ missing {len(missing)} GT keys; first: {missing[:5]}")
    if extra:   raise ValueError(f"NPZ has {len(extra)} extra keys; first: {extra[:5]}")

    gen_feats, gen_uid_order = [], []
    for row in gt_rows_raw:
        key = str(row.get("key", ""))
        uid = str(row.get("uid", ""))
        feat = gen_arr_to_feat138(np.asarray(payload[key], dtype=np.float32), key, normalizer)
        gen_feats.append(feat); gen_uid_order.append(uid)

    gen_emb_raw = encode_motion_batch(model, gen_feats, int(args.eval_batch_size), device)
    gen_by_uid  = {uid: vec for uid, vec in zip(gen_uid_order, gen_emb_raw)}

    rows         = [gt_rows_by_uid[uid] for uid in gt_uids]
    gen_motion_emb = np.stack([gen_by_uid[uid] for uid in gt_uids]).astype(np.float32)

    gt_metrics  = _eval_with_dedup(rows, gt_text_emb, gt_motion_emb,
                                   int(args.eval_batch_size), int(args.eval_seed))
    gen_metrics = _eval_with_dedup(rows, gt_text_emb, gen_motion_emb,
                                   int(args.eval_batch_size), int(args.eval_seed))
    fid = compute_fid(gen_motion_emb, gt_motion_emb)

    per_verb: Dict[str, Any] = {}
    for verb in sorted({str(r.get("verb","")) for r in rows}):
        vi = [i for i,r in enumerate(rows) if str(r.get("verb",""))==verb]
        per_verb[verb] = {
            "verb": verb,
            "gt_summary":  summarize_subset([rows[i] for i in vi], {"mm_dist": gt_metrics["mm_dist"][vi],  "top_k_mat": gt_metrics["top_k_mat"][vi]}),
            "gen_summary": summarize_subset([rows[i] for i in vi], {"mm_dist": gen_metrics["mm_dist"][vi], "top_k_mat": gen_metrics["top_k_mat"][vi]}),
        }

    event_rows = []
    for idx, row in enumerate(rows):
        seg = list(row.get("seg", [0,0]))
        event_rows.append({
            "uid": str(row.get("uid","")), "verb": str(row.get("verb","")),
            "key": str(row.get("key","")), "name": str(row.get("name","")),
            "source_line_idx": int(row.get("source_line_idx",-1)),
            "seg_start": int(seg[0]) if seg else 0, "seg_end": int(seg[1]) if len(seg)>1 else 0,
            "event_length_frames": int(row.get("event_length_frames",0)),
            "caption": str(row.get("caption","")), "event_text": str(row.get("event_text","")),
            "gt_mm_dist":  float(gt_metrics["mm_dist"][idx]),
            "gt_r1_hit":   float(gt_metrics["top_k_mat"][idx,0]),
            "gt_r2_hit":   float(gt_metrics["top_k_mat"][idx,1]),
            "gt_r3_hit":   float(gt_metrics["top_k_mat"][idx,2]),
            "gen_mm_dist": float(gen_metrics["mm_dist"][idx]),
            "gen_r1_hit":  float(gen_metrics["top_k_mat"][idx,0]),
            "gen_r2_hit":  float(gen_metrics["top_k_mat"][idx,1]),
            "gen_r3_hit":  float(gen_metrics["top_k_mat"][idx,2]),
        })

    payload_out = {
        "eval_mode": "online_encode_138d", "evaluator_kind": EVALUATOR_KIND,
        "feature_dim": 138, "align_start": True,
        "gt_embed_npz": str(gt_embed_npz),
        "generated_event_npz": str(npz_path.resolve()),
        "eval_batch_size": int(args.eval_batch_size),
        "retrieval_scope": str(args.retrieval_scope),
        "eval_seed": int(args.eval_seed),
        "num_events_total": int(len(rows)),
        "gt_summary": summarize_subset(rows, gt_metrics),
        "gen_summary": {**summarize_subset(rows, gen_metrics), "weighted_fid": float(fid)},
        "per_verb": per_verb,
        "backend": {"ckpt_path": str(ckpt_path), "cfg_path": str(cfg_path)},
        "event_rows": event_rows,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(make_json_serializable(payload_out), indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    write_csv(event_rows, out_csv)
    print(json.dumps({"num_events_total": payload_out["num_events_total"],
                      "gen_summary": payload_out["gen_summary"],
                      "output_json": str(out_json)}, indent=2, ensure_ascii=False))


# ── multi-run summary ─────────────────────────────────────────────────────────

def mms(values: List[float]) -> Dict[str, float]:
    """Return population mean/std/min/max, with deterministic empty defaults."""
    if not values: return {"mean":0.,"std":0.,"min":0.,"max":0.}
    if len(values)==1: v=float(values[0]); return {"mean":v,"std":0.,"min":v,"max":v}
    return {"mean": float(statistics.mean(values)), "std": float(statistics.pstdev(values)),
            "min": float(min(values)), "max": float(max(values))}


def summarize_root(run_root: Path, out_dir: Path) -> Dict[str, Any]:
    """Aggregate per-run JSON files and write run- and verb-level summaries.

    Returns:
        JSON-compatible mapping with root provenance, run count, population
        statistics for five metrics, per-run records, and per-verb statistics.
        Side effects are ``run_metrics_20runs.csv``,
        ``per_verb_summary_20runs.csv``, and ``run_metric_stats_20runs.json``.
    """
    run_jsons = sorted(out_dir.glob(f"run_*/{OUT_JSON_NAME}"))
    if not run_jsons: raise ValueError(f"No per-run json found under {out_dir}")

    run_rows: List[Dict[str,Any]] = []
    pv: Dict[str, Dict[str, List[float]]] = {}
    for jp in run_jsons:
        pl = json.loads(jp.read_text(encoding="utf-8"))
        gs = dict(pl.get("gen_summary", {}))
        run_rows.append({"run": jp.parent.name,
            "weighted_mm_dist": float(gs.get("weighted_mm_dist",0.)),
            "weighted_R1": float(gs.get("weighted_R1",0.)),
            "weighted_R2": float(gs.get("weighted_R2",0.)),
            "weighted_R3": float(gs.get("weighted_R3",0.)),
            "weighted_fid": float(gs.get("weighted_fid",0.)),
            "num_events": int(gs.get("num_events", pl.get("num_events_total",0))),
            "json_path": str(jp.resolve())})
        for verb, vp in dict(pl.get("per_verb",{})).items():
            gv = dict(vp.get("gen_summary",{}))
            b  = pv.setdefault(verb, {"weighted_mm_dist":[],"weighted_R1":[],"weighted_R2":[],"weighted_R3":[],"num_events":[]})
            for k in ["weighted_mm_dist","weighted_R1","weighted_R2","weighted_R3","num_events"]:
                b[k].append(float(gv.get(k, 0.)))

    summary = {"run_root": str(run_root.resolve()), "evaluator_kind": EVALUATOR_KIND,
                "num_runs": len(run_rows),
                "metrics": {k: mms([r[k] for r in run_rows]) for k in
                            ["weighted_mm_dist","weighted_R1","weighted_R2","weighted_R3","weighted_fid"]},
                "runs": run_rows, "per_verb": {}}
    for verb, b in sorted(pv.items()):
        summary["per_verb"][verb] = {k: mms(b[k]) for k in b}

    csv_path = out_dir / "run_metrics_20runs.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run","weighted_mm_dist","weighted_R1","weighted_R2","weighted_R3","weighted_fid","num_events","json_path"])
        w.writeheader(); w.writerows(run_rows)

    verb_csv = out_dir / "per_verb_summary_20runs.csv"
    with verb_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["verb","mm_dist_mean","mm_dist_std","R1_mean","R1_std","R2_mean","R2_std","R3_mean","R3_std","num_events_mean"])
        w.writeheader()
        for verb, vp in sorted(summary["per_verb"].items()):
            w.writerow({"verb":verb,
                        "mm_dist_mean":vp["weighted_mm_dist"]["mean"], "mm_dist_std":vp["weighted_mm_dist"]["std"],
                        "R1_mean":vp["weighted_R1"]["mean"], "R1_std":vp["weighted_R1"]["std"],
                        "R2_mean":vp["weighted_R2"]["mean"], "R2_std":vp["weighted_R2"]["std"],
                        "R3_mean":vp["weighted_R3"]["mean"], "R3_std":vp["weighted_R3"]["std"],
                        "num_events_mean":vp["num_events"]["mean"]})

    (out_dir / "run_metric_stats_20runs.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    """Load one evaluator, evaluate all selected runs, and aggregate each root."""
    args = parse_args()
    datasets_root = Path(args.datasets_root).resolve()
    _setup_paths(datasets_root)

    from evalutil.extract_chain_embeddings import build_model

    device     = resolve_device(str(args.device))
    ckpt_path  = Path(args.evaluator_ckpt).expanduser().resolve()
    cfg_path   = Path(args.evaluator_cfg ).expanduser().resolve()
    normalizer = build_normalizer(datasets_root, args.stats_mean, args.stats_std)

    print(f"[eval] datasets_root : {datasets_root}")
    print(f"[eval] evaluator ckpt: {ckpt_path}")
    print(f"[eval] loading model on {device} ...")
    model, load_report = build_model(cfg_path, ckpt_path, device)
    model.eval()
    print(f"[eval] ok (missing={load_report['missing_keys']})")

    run_roots = iter_unique_paths(args.run_roots)
    gt_cache_by_spec:  Dict[Tuple[Path,str], Path]         = {}
    gt_bundle_by_embed:Dict[Path, Dict[str, Any]]           = {}
    combined: Dict[str, Any] = {"roots": []}

    for run_root in run_roots:
        if not run_root.is_dir():
            raise FileNotFoundError(f"run_root not found: {run_root}")
        out_dir  = run_root / str(args.out_subdir)
        out_dir.mkdir(parents=True, exist_ok=True)
        run_dirs = list_run_dirs(run_root)
        if not run_dirs:
            raise ValueError(f"No run_* dirs under {run_root}")

        if args.event_cache:
            event_cache_path = Path(args.event_cache).expanduser().resolve()
            event_split = str(load_summary(run_dirs[0]).get("event_split") or "test")
        else:
            event_cache_path, event_split = resolve_event_cache_for_run(run_dirs[0], str(args.npz_name), datasets_root)
        cache_key   = (event_cache_path, event_split)
        gt_embed_npz = gt_cache_by_spec.get(cache_key)
        if gt_embed_npz is None:
            gt_embed_npz = ensure_gt_cache(args=args, datasets_root=datasets_root,
                                           event_cache_path=event_cache_path, event_split=event_split)
            gt_cache_by_spec[cache_key] = gt_embed_npz
        print(f"[gt] {run_root.name} -> {gt_embed_npz}")

        gt_bundle = gt_bundle_by_embed.get(gt_embed_npz)
        if gt_bundle is None:
            gt_bundle = load_gt_bundle(gt_embed_npz, datasets_root)
            gt_bundle_by_embed[gt_embed_npz] = gt_bundle

        for run_dir in run_dirs:
            if args.only_run and run_dir.name != args.only_run:
                continue
            npz_path = run_dir / str(args.npz_name)
            if not npz_path.is_file():
                raise FileNotFoundError(f"Missing NPZ: {npz_path}")
            per_run_out = out_dir / run_dir.name
            per_run_out.mkdir(parents=True, exist_ok=True)
            out_json = per_run_out / OUT_JSON_NAME
            out_csv  = per_run_out / OUT_CSV_NAME
            if args.skip_existing and out_json.is_file() and out_csv.is_file():
                print(f"[skip] {run_root.name}/{run_dir.name}"); continue
            print(f"[eval] {run_root.name}/{run_dir.name}")
            run_eval_for_npz(npz_path=npz_path, gt_embed_npz=gt_embed_npz,
                             out_json=out_json, out_csv=out_csv, args=args,
                             gt_bundle=gt_bundle, model=model, normalizer=normalizer,
                             device=device, ckpt_path=ckpt_path, cfg_path=cfg_path,
                             datasets_root=datasets_root)

        root_summary = summarize_root(run_root, out_dir)
        combined["roots"].append(root_summary)
        print(f"[done] {run_root} -> {out_dir / 'run_metric_stats_20runs.json'}")

    if len(combined["roots"]) >= 2:
        cp = datasets_root / "checkpoints" / "newproj" / "analysis" / "ab_chain_longpair138_eval_comparison.json"
        cp.write_text(json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[done] combined -> {cp}")


if __name__ == "__main__":
    main()
