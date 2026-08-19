"""Build a reusable CLIP embedding bank for event conditioning text.

The script gathers unique nonempty text values from one or more motion-event cache
JSON files, encodes the sorted strings with frozen OpenAI CLIP, and serializes the
texts and aligned embeddings for duration/event models. It never changes source
caches and does not L2-normalize CLIP outputs.

Inputs:
    One or more motion-event cache JSON files accepted by
    ``load_motion_event_cache``. Their ``items`` mapping contains ``event`` objects
    with ``modifier_text`` and/or ``local_text``. CLIP tokenization truncates inputs
    to the selected model's context length.
Outputs:
    A ``torch.save`` text-bank mapping with ``version=1``, ``clip_model``,
    ``text_field``, ordered ``cache_paths``, ``num_texts``, sorted unique ``texts``,
    and aligned CPU float32 ``embeddings`` of shape ``[num_texts, clip_dim]``.

Example:
    python common/event_processing/trainfile/tools/build_modifier_clip_text_bank.py \
        --cache_paths train.json val.json --output_path modifier_text_bank.pt
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import clip
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from newproj.data.motion_event_cache import load_motion_event_cache


def _condition_text(event: Dict, text_field: str) -> str:
    """Select and trim one event's configured conditioning string.

    Args:
        event: Cache event mapping with optional ``modifier_text``/``local_text``.
        text_field: ``modifier_text`` or ``local_text``.

    Returns:
        Stripped text. For ``modifier_text``, ``local_text`` is the fallback only
        when the modifier key is absent; an explicitly present empty modifier stays
        empty and is excluded by collection.

    Raises:
        ValueError: If ``text_field`` is unsupported.
    """
    text_field = str(text_field or "modifier_text").strip().lower()
    if text_field == "local_text":
        return str(event.get("local_text", "") or "").strip()
    if text_field == "modifier_text":
        if "modifier_text" in event:
            return str(event.get("modifier_text", "") or "").strip()
        return str(event.get("local_text", "") or "").strip()
    raise ValueError(f"Unsupported text_field: {text_field}")


def parse_args():
    """Parse cache inputs, CLIP settings, text field, device, and output path."""
    parser = argparse.ArgumentParser("Build a CLIP embedding bank for event text values in motion event caches")
    parser.add_argument("--cache_paths", type=str, nargs="+", required=True, help="One or more motion_event_cache JSON files")
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--clip_model", type=str, default="ViT-L/14@336px")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--text_field", type=str, default="modifier_text", choices=["modifier_text", "local_text"])
    return parser.parse_args()


def _collect_unique_texts(cache_paths: Sequence[str], *, text_field: str) -> List[str]:
    """Return sorted unique nonempty conditioning strings across cache ``items``."""
    uniq = set()
    for cache_path in cache_paths:
        payload = load_motion_event_cache(cache_path)
        items = payload.get("items", {})
        for item in items.values():
            event = dict(item.get("event", {}) or {})
            text = _condition_text(event, text_field=text_field)
            if text:
                uniq.add(text)
    return sorted(uniq)


def _encode_texts(texts: Sequence[str], *, clip_model_name: str, batch_size: int, device: torch.device) -> torch.Tensor:
    """Encode text in batches as unnormalized CPU float32 CLIP features.

    Args:
        texts: Ordered strings whose output rows must remain aligned.
        clip_model_name: Model identifier accepted by ``clip.load``.
        batch_size: Positive number of strings encoded per batch.
        device: Torch device used for model inference.

    Returns:
        CPU float32 tensor shaped ``[len(texts), clip_dim]``. Empty input produces
        shape ``[0, clip_dim]`` inferred from CLIP's final layer.
    """
    model, _ = clip.load(clip_model_name, device=device, jit=False)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    chunks: List[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = [t if str(t).strip() else " " for t in texts[start:start + batch_size]]
            toks = clip.tokenize(batch, truncate=True).to(device)
            emb = model.encode_text(toks).float().cpu()
            chunks.append(emb)
    if not chunks:
        clip_dim = int(model.ln_final.weight.shape[0])
        return torch.zeros(0, clip_dim, dtype=torch.float32)
    return torch.cat(chunks, dim=0)


def main():
    """Collect cache text, encode it, and save the versioned text-bank payload."""
    args = parse_args()
    cache_paths = [str(Path(p)) for p in args.cache_paths]
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    device_str = args.device.strip() if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)

    texts = _collect_unique_texts(cache_paths, text_field=str(args.text_field))
    embeddings = _encode_texts(
        texts,
        clip_model_name=str(args.clip_model),
        batch_size=int(args.batch_size),
        device=device,
    )

    payload = {
        "version": 1,
        "clip_model": str(args.clip_model),
        "text_field": str(args.text_field),
        "cache_paths": cache_paths,
        "num_texts": int(len(texts)),
        "texts": texts,
        "embeddings": embeddings.cpu().float(),
    }
    torch.save(payload, output_path)

    print(f"Saved event CLIP text bank: {output_path}")
    print(f"clip_model={args.clip_model}")
    print(f"text_field={args.text_field}")
    print(f"device={device}")
    print(f"num_texts={len(texts)}")
    print(f"embedding_shape={tuple(embeddings.shape)}")


if __name__ == "__main__":
    main()
