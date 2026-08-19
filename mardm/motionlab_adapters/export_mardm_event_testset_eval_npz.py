"""Export MARDM generations for the EXP1 event-level evaluation split.

This is the MARDM analogue of ``motionlab/export_custom138_testset_eval_npz.py``.
The NPZ contract is ``{event_key: float32[T, 135]}``, where an event key is
``"verb|name|start|end"`` and columns are 132 rot6d values plus a three-value
root position relative to frame 0. A JSON sidecar records the selected text,
length in frames, seed, run id, and split; ``summary.json`` stores
``{"event_split": split}`` for the event evaluator.

The MARDM-specific path constructs ``MARDMDecodePipeline`` from the event-level
dataset configuration and uses ``MARDM.generate_motion`` instead of MotionLab's
diffusion decoder. The architecture-compatible configuration may be paired with
a full-sequence checkpoint to evaluate that baseline on event items. Optional
subject insertion reuses the first-party helper because full-sequence checkpoints
were trained on sentence-like captions. Root predictor v3 and rotroot135 export
remain identical to the first-party contract.

Run (GPU node):
  python export_mardm_event_testset_eval_npz.py \
    --event-cfg configs/config_mardm_custom138_text_baseline_2gpu.yaml \
    --ckpt experiments/mardm/debug--mardm_custom138_text_fullseq_randsample_2gpu/checkpoints/epoch=509.ckpt \
    --prepend-subject "a person" \
    --output-npz experiments/mardm/debug--mardm_custom138_text_fullseq_randsample_2gpu/exports/fs_on_events/run_01/results_rotroot135.npz \
    --seed 1 --run-id 1
"""
import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

MOTIONLAB_ROOT = Path(__file__).resolve().parent.parent.parent / "motionlab"  # First-party package root.
for p in (str(MOTIONLAB_ROOT),):
    if p not in sys.path:
        sys.path.insert(0, p)

from mardm_decode_pipeline import MARDMDecodePipeline  # noqa: E402
from export_custom138_testset_eval_npz import _maybe_prepend_subject  # noqa: E402  (reused, not reimplemented)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--event-cfg", required=True,
                     help="config giving the event-level DATASET section + model architecture "
                          "(e.g. the ①-MARDM baseline config); NOT necessarily the config the "
                          "--ckpt weights were actually trained with.")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--output-npz", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--gen-batch-size", type=int, default=16)
    ap.add_argument("--prepend-subject", default="",
                     help="e.g. 'a person': prepend to subject-less event texts, for a "
                          "fullseq-trained (full-sentence) checkpoint generating on event text.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-id", type=int, default=-1)
    return ap.parse_args()


def main() -> None:
    """Generate an event split and write NPZ plus evaluation metadata.

    Outputs:
        ``--output-npz`` maps each event key to ``float32[T, 135]`` motion.
        ``<output>.json`` contains run metadata and per-key text/length records.
        ``summary.json`` in the output directory contains ``event_split``.

    Notes:
        All lengths are frame counts supplied by the event dataloader. The same
        seed initializes Python, NumPy, and Torch because both caption selection
        and MARDM sampling are stochastic.
    """
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    pipe = MARDMDecodePipeline(cfg_path=args.event_cfg, ckpt_path=args.ckpt)
    print(f"[export] pipeline ready (device={pipe.device})")

    from rfmotion.data.get_data import get_datasets
    datasets = get_datasets(pipe.cfg, logger=None)
    dm = datasets[0]
    dm.setup()
    dataset = dm.test_dataset if args.split == "test" else dm.val_dataset
    loader = dm.test_dataloader() if args.split == "test" else dm.val_dataloader()
    total = len(dataset)
    print(f"[export] {args.split} split: {total} samples")

    results: dict[str, np.ndarray] = {}
    metadata: dict[str, dict] = {}
    done = 0

    for batch in loader:
        keys = [str(k) for k in batch["key"]]
        texts = [str(t) for t in batch["text"]]
        raw_len = batch["length"]
        lengths = [int(x) for x in (raw_len.tolist() if isinstance(raw_len, torch.Tensor) else raw_len)]

        if args.prepend_subject:
            texts = [_maybe_prepend_subject(t, args.prepend_subject) for t in texts]

        rotroot135_list = []
        for start in range(0, len(keys), args.gen_batch_size):
            sl = slice(start, start + args.gen_batch_size)
            rotroot135_list.extend(
                pipe.generate_rotroot135(texts=texts[sl], target_lengths=lengths[sl])
            )

        for key, text, length, arr in zip(keys, texts, lengths, rotroot135_list):
            results[key] = arr
            metadata[key] = {
                "key": key, "text": text, "length": int(length),
                "run_id": int(args.run_id), "seed": int(args.seed), "split": str(args.split),
            }

        done += len(keys)
        if done % 200 < len(keys) or done >= total:
            print(f"[export] {done}/{total} done")

    out_path = Path(args.output_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out_path), **results)
    print(f"[export] saved {len(results)} samples -> {out_path}")

    # eval_ab_chain_event138.py requires a summary.json with event_split in the run dir.
    (out_path.parent / "summary.json").write_text(json.dumps({"event_split": args.split}))

    sidecar_path = out_path.with_suffix(".json")
    sidecar = {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "event_cfg": str(args.event_cfg),
            "checkpoint": str(args.ckpt),
            "output_npz": str(out_path),
            "split": str(args.split),
            "seed": int(args.seed),
            "run_id": int(args.run_id),
            "prepend_subject": str(args.prepend_subject),
            "num_samples": int(len(results)),
        },
        "samples": metadata,
    }
    sidecar_path.write_text(json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[export] saved text sidecar -> {sidecar_path}")


if __name__ == "__main__":
    main()
