"""Evaluate generated full sequences with the legacy longpair138 evaluator.

GT items are full HumanML3D motions paired with full captions, with test motion
names derived from an event-cache split. Both GT and generated motions receive
root-only start alignment, event-training normalization, and the 138D layout
``[22x6 rot6d,root_pos(3),root_vel(3)]``. Retrieval may be global or randomized
batch-local with identity/caption deduplication. This full-sequence protocol is
not interchangeable with current event-package cache or retrieval APIs.

Inputs: A generated NPZ keyed by motion name (or ``name::txt00``) whose values
    are float ``(T,135)`` rotroot135, ``(T,J>=22,12:17)`` motion16-like, or
    ``(T,J>=22,D>=18)`` motion18-like arrays; HumanML3D motions/texts, an event
    cache, normalization statistics, and a longpair evaluator checkpoint/config.
Outputs: ``eval_longpair138.json`` with provenance, protocol parameters,
    GT/generated summaries, per-motion summaries, and ``event_rows``; and
    ``eval_longpair138.csv`` with one row per motion-caption pair.

Example:
    python datasets/eval138_bundle/scripts/eval_longpair138_from_npz.py \
        --npz generated.npz --out_dir fullseq_eval
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

THIS_DIR = Path(__file__).resolve().parent
BUNDLE_DIR = THIS_DIR.parent                    # eval138_bundle/
DATASETS_ROOT = BUNDLE_DIR.parent               # datasets/ (auto-detected; override via --datasets_root)

for _p in [str(DATASETS_ROOT), str(DATASETS_ROOT / "evalutil")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common.datautil import align_start as align_start_fn, get_config
from data.datasetutil import MotionNormalizer
from evalutil.event_embedding_dataset import motion135_to_motion16, motion18_to_motion16
from evalutil.extract_chain_embeddings import build_model
from evalutil.metrics import (
    calculate_R_precision,
    calculate_activation_statistics,
    calculate_frechet_distance,
    calculate_matching_score,
)
from evalutil.eval_event_cache_mm_dist_textcond_batch import build_randomized_identity_batches
from newproj.data.motion_event_cache import load_motion_event_cache


# ---------------------------------------------------------------------------
# Defaults  (checkpoint → bundle-local; data paths → relative to DATASETS_ROOT)
# ---------------------------------------------------------------------------
DEFAULT_CKPT = BUNDLE_DIR / 'checkpoints' / 'longpair138_norm' / 'longpair_eval.ckpt'
DEFAULT_CFG  = BUNDLE_DIR / 'configs' / 'flexible_eval_longpair138_norm.yaml'
DEFAULT_EVENT_CACHE = DATASETS_ROOT / 'animation' / 'newproj' / 'motion_event_cache_raw30_v3' / 'motion_event_cache_test.json'
DEFAULT_MOTION_ROOT = DATASETS_ROOT / 'HumanML3D' / 'single_motion'
DEFAULT_TEXT_ROOT   = DATASETS_ROOT / 'HumanML3D' / 'texts'
DEFAULT_STATS_MEAN  = DATASETS_ROOT / 'HumanML3D' / 'split_eventcache_raw30_v3' / 'event_alignstart_train_mean.npy'
DEFAULT_STATS_STD   = DATASETS_ROOT / 'HumanML3D' / 'split_eventcache_raw30_v3' / 'event_alignstart_train_std.npy'


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse generated data, GT corpus, evaluator, metric, and output arguments."""
    parser = argparse.ArgumentParser(
        description='Evaluate generated full-motion NPZ with the longpair138_norm evaluator.'
    )
    parser.add_argument('--npz', required=True, help='Generated motions NPZ (keys = motion names).')
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--ckpt', default=str(DEFAULT_CKPT))
    parser.add_argument('--config', default=str(DEFAULT_CFG))
    parser.add_argument('--event_cache', default=str(DEFAULT_EVENT_CACHE), help='Test event cache JSON to derive test motion names.')
    parser.add_argument('--event_split', default='test')
    parser.add_argument('--motion_root', default=str(DEFAULT_MOTION_ROOT))
    parser.add_argument('--text_root', default=str(DEFAULT_TEXT_ROOT))
    parser.add_argument('--stats_mean', default=str(DEFAULT_STATS_MEAN))
    parser.add_argument('--stats_std', default=str(DEFAULT_STATS_STD))
    parser.add_argument('--require_full_caption', action=argparse.BooleanOptionalAction, default=True,
                        help='Only use captions where f_tag=0, to_tag=0 (matches training).')
    parser.add_argument('--skip_missing', action='store_true',
                        help='Skip motions whose key is absent from the generated NPZ instead of raising an error.')
    parser.add_argument('--max_texts_per_motion', type=int, default=0,
                        help='Cap captions per motion (0 = unlimited, matches training).')
    parser.add_argument('--source_text_jsonl', type=str, default='',
                        help='JSONL file with per-motion generation texts (each line: {"name":"...","text":"..."}).'
                             ' When provided, overrides text_root: each motion gets exactly one text '
                             '(the one used at generation time), matching input.jsonl format.')
    parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'])
    parser.add_argument('--eval_batch_size', type=int, default=60)
    parser.add_argument('--eval_seed', type=int, default=3407)
    parser.add_argument('--retrieval_scope', default='batch', choices=['batch', 'global'])
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def resolve_device(device_arg: str) -> str:
    """Resolve ``auto`` to CUDA when available or CPU."""
    if device_arg == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return device_arg


def build_motion_normalizer(mean_path: Path, std_path: Path) -> MotionNormalizer:
    """Build a 22-joint normalizer from explicit event-training statistics.

    Args:
        mean_path: NumPy mean array shaped ``(J,D>=12)``.
        std_path: Matching standard-deviation array. Values below ``1e-8`` in
            magnitude are replaced with one.

    Returns:
        ``MotionNormalizer`` carrying CPU float tensors for the first 22 joints.

    Raises:
        ValueError: If the statistics have unequal or unsupported shapes.
    """
    # Explicit paths bypass MotionNormalizer's cwd-sensitive default statistics load.
    normalizer = MotionNormalizer('human3d', mean_path=mean_path, std_path=std_path)
    mean = np.load(mean_path).astype(np.float32)
    std = np.load(std_path).astype(np.float32)
    if mean.shape != std.shape:
        raise ValueError(f'Stats shape mismatch: mean={mean.shape}, std={std.shape}')
    if mean.ndim != 2 or mean.shape[1] < 12:
        raise ValueError(f'Expected stats shape (J,D>=12), got {mean.shape}')
    mean = mean[:22]
    std = np.where(np.abs(std[:22]) < 1e-8, 1.0, std[:22]).astype(np.float32)
    normalizer.motion_mean = torch.from_numpy(mean).float()
    normalizer.motion_std = torch.from_numpy(std).float()
    return normalizer


def apply_align_start_motion16(motion16: np.ndarray) -> np.ndarray:
    """Apply longpair root-only start alignment to motion16 ``(T,J,D)`` data.

    Returns a CPU float32 array of the same shape with root positions and all
    rot6d channels expressed relative to the first frame.
    """
    motion_t = torch.from_numpy(motion16).float().unsqueeze(0)
    rot6d_aligned, root_pos_aligned = align_start_fn(motion_t[..., 6:12], motion_t[..., 0, 0:3])
    motion_t[..., 6:12] = rot6d_aligned
    motion_t[..., 0, 0:3] = root_pos_aligned
    return motion_t.squeeze(0).cpu().numpy().astype(np.float32)


def motion16_to_feat138(motion16: np.ndarray, normalizer: MotionNormalizer) -> np.ndarray:
    """Normalize motion16 and extract float32 ``(T,138)`` longpair features.

    The fixed layout is ``[22x6 rot6d,root_pos(3),root_vel(3)]`` using
    normalized joint-0 channels ``0:6``. Root velocity retains the statistics'
    per-frame units.
    """
    motion16_t = torch.from_numpy(np.asarray(motion16[:, :22], dtype=np.float32)).float()
    motion16_norm = normalizer.forward(motion16_t)
    rot6d = motion16_norm[:, :, 6:12].reshape(motion16_norm.shape[0], 22 * 6)
    root_pos = motion16_norm[:, 0, 0:3]
    root_vel = motion16_norm[:, 0, 3:6]
    feat = torch.cat([rot6d, root_pos, root_vel], dim=-1)
    return feat.cpu().numpy().astype(np.float32)


def load_full_motion(name: str, motion_root: Path) -> np.ndarray:
    """Load ``<name>.npy`` and return float32 motion16 shaped ``(T,22,16)``."""
    motion_path = motion_root / f'{name}.npy'
    if not motion_path.is_file():
        raise FileNotFoundError(f'GT motion not found: {motion_path}')
    motion = np.load(motion_path).astype(np.float32)
    if motion.ndim != 3 or motion.shape[1] < 22 or motion.shape[2] < 16:
        raise ValueError(f'Expected GT motion shape (T,>=22,>=16), got {motion.shape} for {motion_path}')
    return motion[:, :22, :16]


def load_texts_for_name(name: str, text_root: Path, *, require_full_caption: bool) -> List[str]:
    """Load and deduplicate HumanML3D captions for one motion.

    When ``require_full_caption`` is true, parseable annotations with nonzero
    ``f_tag`` or ``to_tag`` (seconds in HumanML3D text files) are omitted.
    Missing files return an empty list.
    """
    text_path = text_root / f'{name}.txt'
    if not text_path.is_file():
        return []
    texts: List[str] = []
    with text_path.open('r', encoding='utf-8') as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            caption = line
            if '#' in line:
                parts = line.split('#')
                caption = parts[0].strip()
                if require_full_caption and len(parts) >= 4:
                    try:
                        f_tag = float(parts[2])
                        to_tag = float(parts[3])
                        if abs(f_tag) > 1e-6 or abs(to_tag) > 1e-6:
                            continue
                    except ValueError:
                        pass
            caption = caption.strip()
            if caption:
                texts.append(caption)
    seen: set[str] = set()
    deduped: List[str] = []
    for t in texts:
        if t not in seen:
            seen.add(t)
            deduped.append(t)
    return deduped


def gen_npz_to_motion16(arr: np.ndarray, name: str) -> np.ndarray:
    """Convert one generated array to float32 motion16 ``(T,22,16)``.

    Args:
        arr: ``(T,135)`` rotroot135, ``(T,J>=22,12:17)`` motion16-like, or
            ``(T,J>=22,D>=18)`` motion18-like input.
        name: Motion identity used only in error messages.

    Returns:
        CPU float32 motion16 array. Rotroot135 uses SMPL forward kinematics;
        motion18 uses ``motion18_to_motion16``; structured inputs retain the
        first 22 joints.

    Raises:
        ValueError: If the input shape is unsupported.
    """
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[1] == 135:
        return motion135_to_motion16(arr)
    if arr.ndim == 3 and arr.shape[1] >= 22 and arr.shape[2] >= 12:
        motion16 = arr[:, :22, :16].copy()
        if arr.shape[2] >= 18:
            motion16_t = motion18_to_motion16(torch.from_numpy(arr[:, :22].astype(np.float32)).float()[:, :22])
            motion16 = motion16_t.cpu().numpy().astype(np.float32)[:, :22, :16]
        return motion16
    raise ValueError(
        f'Unsupported generated motion shape for "{name}": {arr.shape}. '
        'Expected (T,135) or (T,J>=22,D>=12).'
    )


# ---------------------------------------------------------------------------
# Dataset building
# ---------------------------------------------------------------------------

def load_source_text_jsonl(jsonl_path: Path) -> Dict[str, str]:
    """Load JSONL objects with string ``name``/``text`` fields into a mapping.

    Blank lines and records missing either nonempty field are skipped; later
    duplicate names overwrite earlier text.
    """
    name_to_text: Dict[str, str] = {}
    with jsonl_path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            name = str(obj.get('name', '') or '').strip()
            text = str(obj.get('text', '') or '').strip()
            if name and text:
                name_to_text[name] = text
    return name_to_text


def build_test_items(
    event_cache_path: Path,
    event_split: str,
    motion_root: Path,
    text_root: Path,
    normalizer: MotionNormalizer,
    *,
    require_full_caption: bool,
    max_texts_per_motion: int,
    source_text_jsonl: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Build full-sequence GT motion-caption pairs for longpair evaluation.

    Args:
        event_cache_path: Motion-event-cache JSON used only to derive the unique
            motion names in ``event_split``.
        event_split: Split name passed to the cache loader.
        motion_root: Directory of float motion ``<name>.npy`` files shaped
            ``(T,J>=22,D>=16)``.
        text_root: Directory of HumanML3D ``<name>.txt`` annotations.
        normalizer: Longpair motion normalizer.
        require_full_caption: Exclude captions with nonzero temporal tags.
        max_texts_per_motion: Positive cap, or zero for all captions.
        source_text_jsonl: Optional generation-time ``name``/``text`` JSONL.
            When present and existing, it replaces annotation captions with at
            most one prompt per motion.

    Returns:
        Sorted records with ``uid``, ``name``, ``caption``, float32
        ``gt_feat138`` shaped ``(T,138)``, and ``motion_length`` in frames.
        Motions lacking usable text or GT files are skipped.
    """
    # Load per-motion generation texts from jsonl (overrides text_root when provided)
    source_text_map: Optional[Dict[str, str]] = None
    if source_text_jsonl is not None and source_text_jsonl.exists():
        source_text_map = load_source_text_jsonl(source_text_jsonl)
        print(f'[longpair138] loaded {len(source_text_map)} source texts from {source_text_jsonl}')

    cache_payload = load_motion_event_cache(str(event_cache_path), split=event_split)
    split_names = sorted({
        str(v.get('name', '') or '').strip()
        for v in dict(cache_payload.get('items', {})).values()
        if str(v.get('name', '') or '').strip()
    })

    items: List[Dict[str, Any]] = []
    for name in split_names:
        if source_text_map is not None:
            text = source_text_map.get(name, '')
            texts = [text] if text else []
        else:
            texts = load_texts_for_name(name, text_root, require_full_caption=require_full_caption)
            if max_texts_per_motion > 0:
                texts = texts[:max_texts_per_motion]
        if not texts:
            continue
        try:
            gt_motion16 = load_full_motion(name, motion_root)
        except FileNotFoundError:
            continue
        gt_motion16 = apply_align_start_motion16(gt_motion16)
        gt_feat138 = motion16_to_feat138(gt_motion16, normalizer)

        for idx, text in enumerate(texts):
            items.append({
                'uid': f'{name}|{idx}',
                'name': name,
                'caption': text,
                'gt_feat138': gt_feat138,
                'motion_length': int(gt_feat138.shape[0]),
            })

    items.sort(key=lambda x: (str(x['name']), int(x['uid'].split('|')[1])))
    return items


def attach_generated_features(
    items: List[Dict[str, Any]],
    npz_path: Path,
    normalizer: MotionNormalizer,
    *,
    skip_missing: bool = False,
) -> List[Dict[str, Any]]:
    """Attach aligned, normalized generated 138D features to GT items.

    Args:
        items: Records returned by :func:`build_test_items`.
        npz_path: Generated NPZ keyed by ``name`` or ``name::txt00``.
        normalizer: Longpair motion normalizer.
        skip_missing: Drop all caption rows for missing motions rather than
            raise ``KeyError``.

    Returns:
        New records retaining GT fields and adding float32 ``gen_feat138`` with
        shape ``(T_gen,138)``. A generated motion is converted once and shared
        by all captions for that name.

    Raises:
        KeyError: If a generated name is missing and ``skip_missing`` is false.
        ValueError: If a generated motion has an unsupported layout.
    """
    payload = np.load(npz_path, allow_pickle=False)
    gen_cache: Dict[str, np.ndarray] = {}
    skipped: List[str] = []

    for name in sorted({item['name'] for item in items}):
        # Support both plain name ("000001") and "000001::txt00" format
        if name in payload.files:
            key = name
        elif f'{name}::txt00' in payload.files:
            key = f'{name}::txt00'
        else:
            if skip_missing:
                skipped.append(name)
                continue
            raise KeyError(
                f'Generated NPZ is missing key "{name}" or "{name}::txt00". '
                f'Available keys (first 5): {payload.files[:5]}'
            )
        motion16 = gen_npz_to_motion16(payload[key], name)
        motion16 = apply_align_start_motion16(motion16)
        gen_cache[name] = motion16_to_feat138(motion16, normalizer)

    if skipped:
        import warnings
        warnings.warn(f'[eval_longpair138] Skipped {len(skipped)} motions missing from NPZ: {skipped[:5]}{"..." if len(skipped)>5 else ""}')

    result: List[Dict[str, Any]] = []
    for item in items:
        if item['name'] in gen_cache:
            result.append({**item, 'gen_feat138': gen_cache[item['name']]})
    return result


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------

def encode_batch(
    model,
    device: str,
    texts: List[str],
    feats: List[np.ndarray],
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode row-aligned captions and variable-length 138D motion features.

    Args:
        model: Longpair evaluator exposing text and motion encoders.
        device: PyTorch inference device.
        texts: ``N`` caption strings.
        feats: ``N`` float arrays shaped ``(T_i,138)``.
        batch_size: Positive maximum items per padded batch.

    Returns:
        CPU float32 ``(text_emb,motion_emb)``, both shaped ``(N,512)`` and in
        input order; empty input returns two ``(0,512)`` arrays.
    """
    text_embs: List[np.ndarray] = []
    motion_embs: List[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        text_chunk = texts[start:start + batch_size]
        feat_chunk = [torch.from_numpy(f.astype(np.float32)).float() for f in feats[start:start + batch_size]]
        motion_lens = torch.tensor([f.shape[0] for f in feat_chunk], dtype=torch.long, device=device)
        padded = pad_sequence(feat_chunk, batch_first=True).to(device)
        with torch.no_grad():
            te = model.encode_text(text_chunk).detach().cpu().numpy().astype(np.float32)
            me = model.encode_motion(padded, motion_lens).detach().cpu().numpy().astype(np.float32)
        text_embs.append(te)
        motion_embs.append(me)
    t = np.concatenate(text_embs, axis=0) if text_embs else np.zeros((0, 512), dtype=np.float32)
    m = np.concatenate(motion_embs, axis=0) if motion_embs else np.zeros((0, 512), dtype=np.float32)
    return t, m


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    rows: Sequence[Dict[str, Any]],
    text_emb: np.ndarray,
    motion_emb: np.ndarray,
    *,
    batch_size: int,
    retrieval_scope: str,
    seed: int,
) -> Dict[str, Any]:
    """Compute paired MMDist and global or randomized batch-local R@1/2/3.

    Args:
        rows: Row-aligned records containing ``name`` and ``caption``.
        text_emb: Float query embeddings shaped ``(N,512)``.
        motion_emb: Float paired candidate embeddings shaped ``(N,512)``.
        batch_size: Candidate count for batch-local retrieval.
        retrieval_scope: ``"global"`` ranks all candidates; ``"batch"`` uses
            seeded groups unique by motion identity and caption.
        seed: Seed forwarded to batch construction.

    Returns:
        Mapping with per-row ``mm_dist`` shaped ``(N,)``, cumulative
        ``top_k_mat`` shaped ``(N,3)``, and scalar ``R1``, ``R2``, ``R3``, and
        ``mm_dist_mean``. Unavailable K columns for pools below three are zero.
    """
    mm = np.asarray(calculate_matching_score(text_emb, motion_emb, sum_all=False), dtype=np.float64)

    if retrieval_scope == 'global':
        top_k = max(1, min(3, len(text_emb)))
        top_k_mat = np.asarray(calculate_R_precision(text_emb, motion_emb, top_k=top_k, sum_all=False), dtype=np.float64)
        if top_k < 3:
            top_k_mat = np.concatenate([top_k_mat, np.zeros((top_k_mat.shape[0], 3 - top_k))], axis=1)
    else:
        # Batch-local: dedup by motion name within each batch
        identity_keys = [str(row['name']) for row in rows]
        text_dedup_keys = [str(row['caption']) for row in rows]
        batch_groups = build_randomized_identity_batches(
            identity_keys,
            batch_size=batch_size,
            seed=seed,
            extra_unique_keys=text_dedup_keys,
        )
        top_k_mat = np.zeros((len(text_emb), 3), dtype=np.float64)
        for indices in batch_groups:
            tc = text_emb[indices]
            mc = motion_emb[indices]
            k = max(1, min(3, len(tc)))
            tkm = np.asarray(calculate_R_precision(tc, mc, top_k=k, sum_all=False), dtype=np.float64)
            if k < 3:
                tkm = np.concatenate([tkm, np.zeros((tkm.shape[0], 3 - k))], axis=1)
            top_k_mat[np.asarray(indices, dtype=np.int64)] = tkm

    return {
        'mm_dist': mm,
        'top_k_mat': top_k_mat,
        'R1': float(top_k_mat[:, 0].mean()) if len(top_k_mat) else 0.0,
        'R2': float(top_k_mat[:, 1].mean()) if len(top_k_mat) else 0.0,
        'R3': float(top_k_mat[:, 2].mean()) if len(top_k_mat) else 0.0,
        'mm_dist_mean': float(mm.mean()) if len(mm) else 0.0,
    }


def compute_fid(gen_emb: np.ndarray, gt_emb: np.ndarray) -> float:
    """Return nonnegative evaluator-space FID between float ``(N,512)`` sets.

    Both sets are scaled by the legacy factor six inside activation-statistics
    calculation before fitting their Gaussian means and covariances.
    """
    mu_gen, cov_gen = calculate_activation_statistics(gen_emb)
    mu_gt, cov_gt = calculate_activation_statistics(gt_emb)
    return float(max(calculate_frechet_distance(mu_gen, cov_gen, mu_gt, cov_gt), 0.0))


def make_json_serializable(x: Any) -> Any:
    """Recursively convert NumPy scalars/arrays into JSON-compatible values."""
    if isinstance(x, dict):
        return {str(k): make_json_serializable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [make_json_serializable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Build paired full-sequence data, evaluate it, and write JSON and CSV."""
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)

    # Load evaluator
    ckpt_path = Path(args.ckpt).resolve()
    cfg_path = Path(args.config).resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {ckpt_path}')
    if not cfg_path.is_file():
        raise FileNotFoundError(f'Config not found: {cfg_path}')
    print(f'[longpair138] loading evaluator from {ckpt_path}')
    model, load_report = build_model(cfg_path, ckpt_path, device)
    model.eval()

    # Motion normalizer (matches training stats)
    normalizer = build_motion_normalizer(
        Path(args.stats_mean).resolve(),
        Path(args.stats_std).resolve(),
    )

    # Build GT test items
    source_jsonl_path: Optional[Path] = None
    if str(getattr(args, 'source_text_jsonl', '') or '').strip():
        source_jsonl_path = Path(args.source_text_jsonl).resolve()
        if not source_jsonl_path.exists():
            raise FileNotFoundError(f'source_text_jsonl not found: {source_jsonl_path}')
    print('[longpair138] building GT test items from event cache ...')
    items = build_test_items(
        event_cache_path=Path(args.event_cache).resolve(),
        event_split=args.event_split,
        motion_root=Path(args.motion_root).resolve(),
        text_root=Path(args.text_root).resolve(),
        normalizer=normalizer,
        require_full_caption=bool(args.require_full_caption),
        max_texts_per_motion=int(args.max_texts_per_motion),
        source_text_jsonl=source_jsonl_path,
    )
    print(f'[longpair138] {len(items)} (name, caption) pairs from '
          f'{len({it["name"] for it in items})} unique motions')

    if not items:
        raise RuntimeError('No test items found. Check event_cache, motion_root, and text_root paths.')

    # Attach generated features
    npz_path = Path(args.npz).resolve()
    if not npz_path.is_file():
        raise FileNotFoundError(f'Generated NPZ not found: {npz_path}')
    print(f'[longpair138] loading generated motions from {npz_path}')
    items = attach_generated_features(items, npz_path, normalizer,
                                       skip_missing=bool(getattr(args, 'skip_missing', False)))

    texts = [item['caption'] for item in items]
    gt_feats = [item['gt_feat138'] for item in items]
    gen_feats = [item['gen_feat138'] for item in items]

    # Encode
    print('[longpair138] encoding text + GT motions ...')
    text_emb, gt_motion_emb = encode_batch(model, device, texts, gt_feats, args.eval_batch_size)
    print('[longpair138] encoding generated motions ...')
    _, gen_motion_emb = encode_batch(model, device, texts, gen_feats, args.eval_batch_size)

    # Metrics
    print('[longpair138] computing metrics ...')
    gt_metrics = compute_metrics(
        items, text_emb, gt_motion_emb,
        batch_size=args.eval_batch_size,
        retrieval_scope=args.retrieval_scope,
        seed=args.eval_seed,
    )
    gen_metrics = compute_metrics(
        items, text_emb, gen_motion_emb,
        batch_size=args.eval_batch_size,
        retrieval_scope=args.retrieval_scope,
        seed=args.eval_seed,
    )
    fid = compute_fid(gen_motion_emb, gt_motion_emb)

    # Per-motion summary (unique motion names)
    unique_names = sorted({item['name'] for item in items})
    uid_to_idx = {str(item['uid']): i for i, item in enumerate(items)}
    per_motion: Dict[str, Any] = {}
    for name in unique_names:
        idxs = [i for i, item in enumerate(items) if item['name'] == name]
        sub_gt = gt_metrics['top_k_mat'][idxs]
        sub_gen = gen_metrics['top_k_mat'][idxs]
        per_motion[name] = {
            'name': name,
            'num_captions': len(idxs),
            'gt_mm_dist_mean': float(gt_metrics['mm_dist'][idxs].mean()),
            'gen_mm_dist_mean': float(gen_metrics['mm_dist'][idxs].mean()),
            'gt_R1': float(sub_gt[:, 0].mean()),
            'gt_R2': float(sub_gt[:, 1].mean()),
            'gt_R3': float(sub_gt[:, 2].mean()),
            'gen_R1': float(sub_gen[:, 0].mean()),
            'gen_R2': float(sub_gen[:, 1].mean()),
            'gen_R3': float(sub_gen[:, 2].mean()),
        }

    # Per-item rows for CSV
    event_rows: List[Dict[str, Any]] = []
    for i, item in enumerate(items):
        event_rows.append({
            'uid': str(item['uid']),
            'name': str(item['name']),
            'caption': str(item['caption']),
            'motion_length': int(item['motion_length']),
            'gt_mm_dist': float(gt_metrics['mm_dist'][i]),
            'gen_mm_dist': float(gen_metrics['mm_dist'][i]),
            'gt_r1_hit': float(gt_metrics['top_k_mat'][i, 0]),
            'gt_r2_hit': float(gt_metrics['top_k_mat'][i, 1]),
            'gt_r3_hit': float(gt_metrics['top_k_mat'][i, 2]),
            'gen_r1_hit': float(gen_metrics['top_k_mat'][i, 0]),
            'gen_r2_hit': float(gen_metrics['top_k_mat'][i, 1]),
            'gen_r3_hit': float(gen_metrics['top_k_mat'][i, 2]),
        })

    # Build output payload
    payload = {
        'evaluator': {
            'kind': 'longpair138_norm',
            'ckpt': str(ckpt_path),
            'config': str(cfg_path),
            'load_report': make_json_serializable(load_report),
        },
        'inputs': {
            'generated_npz': str(npz_path),
            'event_cache': str(args.event_cache),
            'event_split': str(args.event_split),
            'motion_root': str(args.motion_root),
            'text_root': str(args.text_root),
            'source_text_jsonl': str(source_jsonl_path) if source_jsonl_path else '',
        },
        'eval_params': {
            'eval_batch_size': int(args.eval_batch_size),
            'eval_seed': int(args.eval_seed),
            'retrieval_scope': str(args.retrieval_scope),
            'require_full_caption': bool(args.require_full_caption),
            'max_texts_per_motion': int(args.max_texts_per_motion),
        },
        'dataset': {
            'num_pairs': int(len(items)),
            'num_unique_motions': int(len(unique_names)),
        },
        'gt_summary': {
            'weighted_mm_dist': float(gt_metrics['mm_dist_mean']),
            'weighted_R1': float(gt_metrics['R1']),
            'weighted_R2': float(gt_metrics['R2']),
            'weighted_R3': float(gt_metrics['R3']),
        },
        'gen_summary': {
            'weighted_mm_dist': float(gen_metrics['mm_dist_mean']),
            'weighted_R1': float(gen_metrics['R1']),
            'weighted_R2': float(gen_metrics['R2']),
            'weighted_R3': float(gen_metrics['R3']),
            'fid': float(fid),
        },
        'per_motion': per_motion,
        'event_rows': event_rows,
    }

    out_json = out_dir / 'eval_longpair138.json'
    out_csv = out_dir / 'eval_longpair138.csv'
    out_json.write_text(json.dumps(make_json_serializable(payload), ensure_ascii=False, indent=2) + '\n')

    csv_fields = [
        'uid', 'name', 'caption', 'motion_length',
        'gt_mm_dist', 'gen_mm_dist',
        'gt_r1_hit', 'gt_r2_hit', 'gt_r3_hit',
        'gen_r1_hit', 'gen_r2_hit', 'gen_r3_hit',
    ]
    with out_csv.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for row in event_rows:
            writer.writerow(row)

    print(json.dumps({
        'out_json': str(out_json),
        'out_csv': str(out_csv),
        'dataset': payload['dataset'],
        'gt_summary': payload['gt_summary'],
        'gen_summary': payload['gen_summary'],
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
