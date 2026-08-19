"""Build the legacy event-level GT embedding cache for 138D evaluation.

Each event in a motion-event cache is cropped from a HumanML3D motion, aligned
at its first frame, normalized with event-training statistics, converted to
``[22x6 rot6d, root_pos(3), root_vel(3)]``, and encoded with the selected
checkpoint. Historical cache ``seg`` endpoints are passed to Python slicing as
exclusive ends by the imported crop loader, even though cache construction
describes them as inclusive; this command preserves that established behavior.

Inputs: A motion-event-cache JSON, ``HumanML3D/single_motion`` arrays shaped
    ``(T,J>=22,D>=16)``, mean/std arrays shaped ``(J,D>=12)``, and an evaluator
    YAML/checkpoint pair.
Outputs: A compressed NPZ with scalar object arrays ``metadata_json`` and
    ``rows_json`` plus float32 ``text_emb`` and ``motion_emb`` arrays shaped
    ``(N,512)``. Rows contain ``uid``, ``verb``, ``key``, ``name``, ``caption``,
    ``event_text``, ``seg``, ``source_line_idx``, and ``length``.

Example:
    cd <datasets_root>
    python eval138_bundle/scripts/build_event138_gt_cache.py \
        --out_embed_npz checkpoints/newproj/analysis/standard138_cache/gt_test_embed.npz \
        --ckpt eval138_bundle/checkpoints/event138_singleevent/eventpair_eval.ckpt

Notes:
    This cache is checkpoint-bound. Supplying a different checkpoint or config
    requires rebuilding it; the current package's cache protocol is separate.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

# ── path setup ──────────────────────────────────────────────────────────────
BUNDLE_DIR = Path(__file__).resolve().parent.parent   # eval138_bundle/
_AUTO_DATASETS_ROOT = BUNDLE_DIR.parent               # The portable layout places the bundle under datasets/.

def _setup_paths(datasets_root: Path) -> None:
    for p in [str(datasets_root), str(datasets_root / "evalutil")]:
        if p not in sys.path:
            sys.path.insert(0, p)

# ── defaults ─────────────────────────────────────────────────────────────────
_DEFAULT_CKPT_EVENT138  = BUNDLE_DIR / "checkpoints" / "event138_singleevent" / "best.ckpt"
_DEFAULT_CKPT_LONGPAIR  = BUNDLE_DIR / "checkpoints" / "longpair138_norm" / "longpair_eval.ckpt"
_DEFAULT_CFG_EVENT138   = BUNDLE_DIR / "configs" / "flexible_eval_singleevent138_norm_flat_textdedup.yaml"
_DEFAULT_CFG_LONGPAIR   = BUNDLE_DIR / "configs" / "flexible_eval_longpair138_norm.yaml"


def _default_ckpt() -> Path:
    """Use event138 if available, else fall back to longpair138."""
    if _DEFAULT_CKPT_EVENT138.is_file():
        return _DEFAULT_CKPT_EVENT138
    return _DEFAULT_CKPT_LONGPAIR

def _default_cfg() -> Path:
    if _DEFAULT_CKPT_EVENT138.is_file():
        return _DEFAULT_CFG_EVENT138
    return _DEFAULT_CFG_LONGPAIR


def parse_args() -> argparse.Namespace:
    """Parse data, evaluator, batching, and destination paths."""
    p = argparse.ArgumentParser()
    p.add_argument("--datasets_root", default=str(_AUTO_DATASETS_ROOT),
                   help="Datasets root directory (holds HumanML3D/, animation/, checkpoints/, etc.)")
    p.add_argument("--event_cache", default="",
                   help="Event cache JSON path, relative to datasets_root (derived automatically by default)")
    p.add_argument("--event_split", default="test")
    p.add_argument("--motion_root", default="HumanML3D/single_motion")
    p.add_argument("--stats_mean", default="HumanML3D/split_eventcache_raw30_v3/event_alignstart_train_mean.npy")
    p.add_argument("--stats_std",  default="HumanML3D/split_eventcache_raw30_v3/event_alignstart_train_std.npy")
    p.add_argument("--ckpt",   default=str(_default_ckpt()))
    p.add_argument("--config", default=str(_default_cfg()))
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--eval_batch_size", type=int, default=60)
    p.add_argument("--out_embed_npz", required=True,
                   help="Output NPZ path (recommended location: datasets_root/checkpoints/newproj/analysis/standard138_cache/)")
    return p.parse_args()


def resolve_device(d: str) -> str:
    """Resolve ``auto`` to an available CUDA device or CPU."""
    return ("cuda" if torch.cuda.is_available() else "cpu") if d == "auto" else d


def build_normalizer(mean_path: Path, std_path: Path):
    """Build a HumanML3D normalizer from event-training statistics.

    Args:
        mean_path: NumPy mean array shaped ``(J,D)``; only the first 22 joints
            are retained.
        std_path: Matching standard-deviation array. Values below ``1e-8`` in
            magnitude are replaced by one.

    Returns:
        ``MotionNormalizer`` whose CPU float tensors preserve the source units
        represented by the supplied statistics.
    """
    from data.datasetutil import MotionNormalizer
    n = MotionNormalizer("human3d")
    mean = np.load(mean_path).astype(np.float32)[:22]
    std  = np.load(std_path).astype(np.float32)[:22]
    std  = np.where(np.abs(std) < 1e-8, 1.0, std)
    n.motion_mean = torch.from_numpy(mean).float()
    n.motion_std  = torch.from_numpy(std).float()
    return n


def apply_align_start(motion16: np.ndarray) -> np.ndarray:
    """Apply root-only first-frame alignment to motion16 features.

    Args:
        motion16: Float-compatible array shaped ``(T,J>=22,D>=12)`` with root
            position in joint-0 channels ``0:3`` and rot6d in ``6:12``.

    Returns:
        CPU float32 array with the same shape; root position and all joint
        rotations are expressed in the aligned starting frame.
    """
    from common.datautil import align_start as align_start_fn
    t = torch.from_numpy(motion16).float().unsqueeze(0)
    rot6d_a, root_pos_a = align_start_fn(t[..., 6:12], t[..., 0, 0:3])
    t[..., 6:12] = rot6d_a
    t[..., 0, 0:3] = root_pos_a
    return t.squeeze(0).cpu().numpy().astype(np.float32)


def motion16_to_feat138(motion16: np.ndarray, normalizer) -> np.ndarray:
    """Normalize aligned motion16 and extract the evaluator's 138D layout.

    Args:
        motion16: Float-compatible aligned motion shaped ``(T,J>=22,D>=12)``.
        normalizer: HumanML3D normalizer exposing ``forward``.

    Returns:
        CPU float32 array shaped ``(T,138)`` laid out as normalized
        ``[rot6d(132),root_pos(3),root_vel(3)]``. Root velocity is stored in
        joint-0 channels ``3:6`` and retains the statistics' per-frame units.
    """
    t = torch.from_numpy(np.asarray(motion16[:, :22], dtype=np.float32)).float()
    tn = normalizer.forward(t)
    rot6d = tn[:, :, 6:12].reshape(tn.shape[0], 22 * 6)
    root  = tn[:, 0, :]
    return torch.cat([rot6d, root[:, 0:3], root[:, 3:6]], dim=-1).cpu().numpy().astype(np.float32)


def encode_batch(model, payloads, batch_size: int, device: str, mode: str) -> np.ndarray:
    """Encode variable-length motion features or text payloads in batches.

    Args:
        model: Evaluator exposing ``encode_motion`` and ``encode_text``.
        payloads: Motion mode expects float arrays shaped ``(T,138)``; text
            mode expects captions accepted by the configured text encoder.
        batch_size: Positive maximum number of items per inference batch.
        device: PyTorch inference device.
        mode: ``"motion"`` selects padding and motion encoding; any other value
            selects text encoding, matching the historical implementation.

    Returns:
        CPU float32 embeddings shaped ``(N,512)`` in payload order.
    """
    results = []
    for start in range(0, len(payloads), batch_size):
        batch = payloads[start:start + batch_size]
        with torch.no_grad():
            if mode == "motion":
                tensors = [torch.from_numpy(f).float() for f in batch]
                padded  = pad_sequence(tensors, batch_first=True).to(device)
                lengths = torch.tensor([f.shape[0] for f in tensors], dtype=torch.long).to(device)
                emb = model.encode_motion(padded, lengths)
            else:
                emb = model.encode_text(batch)
        results.append(emb.cpu().numpy().astype(np.float32))
    return np.concatenate(results, axis=0)


def main() -> None:
    """Build and serialize the checkpoint-bound event GT embedding cache."""
    args = parse_args()
    datasets_root = Path(args.datasets_root).resolve()
    _setup_paths(datasets_root)

    from evalutil.event_embedding_dataset import load_motion_crop, save_embedding_dataset
    from evalutil.extract_chain_embeddings import build_model
    from newproj.data.motion_event_cache import load_motion_event_cache

    device = resolve_device(args.device)
    motion_root = datasets_root / args.motion_root
    out_path    = Path(args.out_embed_npz).resolve()

    event_cache_path = Path(args.event_cache).resolve() if args.event_cache else \
        datasets_root / "animation" / "newproj" / "motion_event_cache_raw30_v3" / f"motion_event_cache_{args.event_split}.json"

    print(f"[build_event138_gt_cache] datasets_root : {datasets_root}")
    print(f"[build_event138_gt_cache] event_cache   : {event_cache_path}")
    print(f"[build_event138_gt_cache] evaluator ckpt: {args.ckpt}")
    print(f"[build_event138_gt_cache] out           : {out_path}")

    cache_payload = load_motion_event_cache(str(event_cache_path), split=args.event_split)
    items_raw: Dict[str, Any] = dict(cache_payload.get("items", {}))
    print(f"[build_event138_gt_cache] {len(items_raw)} events loaded")

    normalizer = build_normalizer(
        datasets_root / args.stats_mean,
        datasets_root / args.stats_std,
    )
    model, load_report = build_model(
        Path(args.config).resolve(), Path(args.ckpt).resolve(), device
    )
    model.eval()
    print(f"[build_event138_gt_cache] model loaded (missing={load_report['missing_keys']})")

    rows: List[Dict[str, Any]] = []
    motion_feats: List[np.ndarray] = []
    texts: List[str] = []
    skipped = 0

    for uid, item in sorted(items_raw.items()):
        name = str(item.get("name", ""))
        seg  = list(item.get("seg", [0, 1]))
        verb = str(item.get("act", "") or item.get("verb", ""))
        try:
            crop = load_motion_crop(name, seg, motion_root)
        except FileNotFoundError:
            skipped += 1
            continue
        feat = motion16_to_feat138(apply_align_start(crop), normalizer)

        evt  = dict(item.get("event", {}) or {})
        text = str(evt.get("local_text", "") or "").strip() or str(item.get("caption", "") or "").strip()
        if not text:
            skipped += 1
            continue

        rows.append({
            "uid": uid,
            "verb": verb,
            "key": str(item.get("key", uid)),
            "name": name,
            "caption": str(item.get("caption", "") or ""),
            "event_text": str(evt.get("local_text", "") or ""),
            "seg": seg,
            "source_line_idx": int(item.get("source_line_idx", -1)),
            "length": int(feat.shape[0]),
        })
        motion_feats.append(feat)
        texts.append(text)

    print(f"[build_event138_gt_cache] encoding {len(rows)} events ({skipped} skipped) ...")
    motion_emb = encode_batch(model, motion_feats, args.eval_batch_size, device, "motion")
    text_emb   = encode_batch(model, texts,        args.eval_batch_size, device, "text")

    metadata = {
        "evaluator_kind": "event138_norm" if _DEFAULT_CKPT_EVENT138.is_file() else "longpair138_norm",
        "ckpt_path": str(Path(args.ckpt).resolve()),
        "cfg_path":  str(Path(args.config).resolve()),
        "event_cache": str(event_cache_path),
        "event_split": args.event_split,
        "num_events": len(rows),
        "feature_dim": 138,
        "align_start": True,
        "load_report": load_report,
    }
    save_embedding_dataset(out_path, metadata=metadata, rows=rows,
                           text_emb=text_emb, motion_emb=motion_emb)
    print(f"[build_event138_gt_cache] saved -> {out_path}")


if __name__ == "__main__":
    main()
