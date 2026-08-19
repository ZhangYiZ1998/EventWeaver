"""Build the checkpoint-coupled ground-truth cache for event evaluation.

This Step 1 entry point reads one motion-event cache, crops each referenced
``HumanML3D/single_motion/<name>.npy`` array, applies ALIGN_START, converts the
clip to normalized CUSTOM138 features, and encodes its motion and event text.
``eval_runs.py`` consumes the resulting cache in Step 2.

Inputs:
    An event-cache JSON whose ``items`` mapping contains ``name``, ``seg``,
    ``key``, ``act``/``verb``, and optional ``event.local_text`` records;
    motion16 files of shape ``[T, >=22, >=16]``; motion16 mean/std arrays; an
    evaluator YAML; and its checkpoint. Empty text and missing motion files are
    skipped. Stored segment ends are passed through the package's current crop
    convention, which uses them as Python-exclusive bounds even though cache
    producers model them as inclusive.

Outputs:
    ``--out_embed_npz`` with float32 ``text_emb`` and ``motion_emb`` arrays of
    shape ``[N, 512]`` plus scalar-object ``metadata_json`` and ``rows_json``
    strings. Rows preserve event identity, text, segment, source-line index, and
    encoded frame length. Metadata records evaluator paths, split, feature
    dimension 138, and ALIGN_START.

Example:
    python event138_eval_pkg/scripts/build_gt_cache.py \\
        --out_embed_npz checkpoints/event138_cache/gt_test_embed.npz

Notes:
    Embeddings are evaluator-specific. Rebuild this cache whenever the evaluator
    checkpoint or configuration changes; the file has no content hash with which
    downstream scripts could enforce that coupling. The stored
    ``evaluator_kind`` label is inferred from availability of the package's
    default event checkpoint, not validated against effective ``--ckpt`` and
    ``--config`` override paths.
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

# ── path setup ────────────────────────────────────────────────────────────────
PKG_DIR      = Path(__file__).resolve().parent.parent   # event138_eval_pkg/
_AUTO_DROOT  = PKG_DIR.parent                           # datasets/ (auto)

def _setup_paths(datasets_root: Path) -> None:
    for p in [str(PKG_DIR / "lib"), str(datasets_root), str(datasets_root / "evalutil")]:
        if p not in sys.path:
            sys.path.insert(0, p)

# ── defaults ──────────────────────────────────────────────────────────────────
_CKPT_EVENT138  = PKG_DIR / "checkpoints" / "event138_singleevent" / "eventpair_eval.ckpt"
_CKPT_LONGPAIR  = PKG_DIR / "checkpoints" / "longpair138_norm"     / "longpair_eval.ckpt"
_CFG_EVENT138   = PKG_DIR / "configs" / "flexible_eval_singleevent138_norm_flat_textdedup.yaml"
_CFG_LONGPAIR   = PKG_DIR / "configs" / "flexible_eval_longpair138_norm.yaml"

def _default_ckpt() -> Path:
    return _CKPT_EVENT138 if _CKPT_EVENT138.is_file() else _CKPT_LONGPAIR

def _default_cfg() -> Path:
    return _CFG_EVENT138 if _CKPT_EVENT138.is_file() else _CFG_LONGPAIR

def _default_evaluator_kind() -> str:
    return "event138_singleevent" if _CKPT_EVENT138.is_file() else "longpair138_norm"


# ── CLI ───────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build 138D GT event embedding cache.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--datasets_root", default=str(_AUTO_DROOT),
                   help="Datasets root directory (holds HumanML3D/, animation/, models/, etc.). "
                        "Defaults to the parent directory of event138_eval_pkg.")
    p.add_argument("--event_cache",
                   default="animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_test.json",
                   help="Path to the event cache JSON, relative to datasets_root.")
    p.add_argument("--event_split", default="test",
                   help="Split to encode (default: test).")
    p.add_argument("--motion_root", default="HumanML3D/single_motion",
                   help="Directory of motion .npy files, relative to datasets_root.")
    p.add_argument("--stats_mean",
                   default="HumanML3D/split_eventcache_raw30_v3/event_alignstart_train_mean.npy",
                   help="Normalization mean .npy, relative to datasets_root.")
    p.add_argument("--stats_std",
                   default="HumanML3D/split_eventcache_raw30_v3/event_alignstart_train_std.npy",
                   help="Normalization std .npy, relative to datasets_root.")
    p.add_argument("--ckpt",   default=str(_default_ckpt()),
                   help="Path to the eval model checkpoint (defaults to event138_singleevent or longpair138_norm, chosen automatically).")
    p.add_argument("--config", default=str(_default_cfg()),
                   help="Path to the model YAML config file.")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                   help="Device to run on (auto: use the GPU when one is available).")
    p.add_argument("--batch_size", type=int, default=60,
                   help="Encoding batch size (default: 60).")
    p.add_argument("--out_embed_npz", required=True,
                   help="Output NPZ path. Recommended location: checkpoints/newproj/analysis/event138_cache/.")
    return p.parse_args()


# ── encode helpers ────────────────────────────────────────────────────────────
def encode_batch(model: Any, payloads: list, batch_size: int, device: str, mode: str) -> np.ndarray:
    """Encode variable-length motions or text strings in evaluator space.

    Args:
        model: Evaluator exposing ``encode_motion`` and ``encode_text``.
        payloads: For ``mode == "motion"``, float-like arrays of shape
            ``[T_i, 138]``; otherwise, text strings.
        batch_size: Maximum number of payloads encoded per forward pass.
        device: Torch device used for padded motion tensors.
        mode: ``"motion"`` selects motion encoding; every other value selects
            text encoding.

    Returns:
        Float32 embeddings of shape ``[N, 512]`` in input order.

    Raises:
        ValueError: If ``payloads`` is empty, because concatenation has no input.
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


# ── main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    """Run GT loading, CUSTOM138 conversion, encoding, and cache serialization.

    Raises:
        FileNotFoundError: If required cache, statistics, configuration, or
            checkpoint files are unavailable. Missing individual motion files
            are instead counted and skipped by current behavior.
        ValueError: If loaded motion/statistics data violate their format
            contracts or no valid payload remains to concatenate.
    """
    args = parse_args()
    datasets_root = Path(args.datasets_root).resolve()
    _setup_paths(datasets_root)

    from event_data_utils import (
        apply_align_start, build_normalizer, load_motion_crop,
        motion16_to_feat138, save_embedding_dataset,
    )
    from extract_chain_embeddings import build_model
    from newproj.data.motion_event_cache import load_motion_event_cache

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    dr = datasets_root

    out_path  = Path(args.out_embed_npz).resolve()
    ckpt_path = Path(args.ckpt).resolve()
    cfg_path  = Path(args.config).resolve()
    cache_path = (dr / args.event_cache).resolve()

    print(f"[build_gt_cache] datasets_root : {dr}")
    print(f"[build_gt_cache] event_cache   : {cache_path}")
    print(f"[build_gt_cache] ckpt          : {ckpt_path}")
    print(f"[build_gt_cache] out           : {out_path}")

    normalizer = build_normalizer(dr / args.stats_mean, dr / args.stats_std)
    model, load_report = build_model(cfg_path, ckpt_path, device)
    model.eval()
    print(f"[build_gt_cache] model loaded (unexpected={load_report['unexpected_keys']})")

    cache_payload = load_motion_event_cache(str(cache_path), split=args.event_split)
    items: Dict[str, Any] = dict(cache_payload.get("items", {}))
    print(f"[build_gt_cache] {len(items)} events in cache")

    motion_root = (dr / args.motion_root).resolve()
    rows:  List[Dict[str, Any]] = []
    feats: List[np.ndarray]    = []
    texts: List[str]           = []
    skipped = 0

    for uid, item in sorted(items.items()):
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
            "uid":             uid,
            "verb":            verb,
            "key":             str(item.get("key", uid)),
            "name":            name,
            "caption":         str(item.get("caption", "") or ""),
            "event_text":      str(evt.get("local_text", "") or ""),
            "seg":             seg,
            "source_line_idx": int(item.get("source_line_idx", -1)),
            "length":          int(feat.shape[0]),
        })
        feats.append(feat)
        texts.append(text)

    print(f"[build_gt_cache] encoding {len(rows)} events ({skipped} skipped) ...")
    motion_emb = encode_batch(model, feats, args.batch_size, device, "motion")
    text_emb   = encode_batch(model, texts, args.batch_size, device, "text")
    print(f"[build_gt_cache] motion_emb {motion_emb.shape}, text_emb {text_emb.shape}")

    save_embedding_dataset(
        out_path,
        metadata={
            "evaluator_kind": _default_evaluator_kind(),
            "ckpt_path":      str(ckpt_path),
            "cfg_path":       str(cfg_path),
            "event_cache":    str(cache_path),
            "event_split":    args.event_split,
            "num_events":     len(rows),
            "feature_dim":    138,
            "align_start":    True,
        },
        rows=rows,
        text_emb=text_emb,
        motion_emb=motion_emb,
    )
    print(f"[build_gt_cache] saved -> {out_path}")


if __name__ == "__main__":
    main()
