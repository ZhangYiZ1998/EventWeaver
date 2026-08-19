"""Export MARDM full-sequence generations for EXP2 retrieval evaluation.

This is the MARDM analogue of ``motionlab/export_custom138_testset_eval_npz.py``
restricted to unique full-sequence test motions. Motion entries follow the
unified contract ``{motion_name: float32[T, 135]}``: 132 rot6d values followed
by root position relative to frame 0. The archive additionally embeds each
caption as ``{motion_name}::text -> uint8[N]`` UTF-8 bytes, and a JSONL sidecar
stores one ``{"name": ..., "text": ...}`` record per motion.

The MARDM-specific deviation is generation through ``MARDMDecodePipeline``.
Items, randomly selected training-style captions, and target frame counts come
from the real Custom138DataModule so the sampling contract is not reimplemented.
Embedding text in the NPZ supplements the first-party format because the
long-sequence judge normalizes lookup keys to ``{name}::txt00`` and otherwise
cannot associate bare-name motion keys with their generating captions.

Run (GPU node):
  python export_mardm_fullseq_testset_eval_npz.py \
    --cfg configs/config_mardm_custom138_text_fullseq_randsample_2gpu.yaml \
    --ckpt experiments/mardm/debug--mardm_custom138_text_fullseq_randsample_2gpu/checkpoints/epoch=509.ckpt \
    --num 50 \
    --out experiments/mardm/debug--mardm_custom138_text_fullseq_randsample_2gpu/testset_eval/results_rotroot135.npz
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

MOTIONLAB_ROOT = Path(__file__).resolve().parent.parent.parent / "motionlab"  # First-party package root.
for p in (str(MOTIONLAB_ROOT),):
    if p not in sys.path:
        sys.path.insert(0, p)

from mardm_decode_pipeline import MARDMDecodePipeline  # noqa: E402


def main():
    """Generate selected unique test motions and write NPZ and JSONL outputs.

    Outputs:
        ``--out`` contains bare motion-name keys with ``float32[T, 135]``
        rotroot135 values and ``{name}::text`` keys with UTF-8 ``uint8`` arrays.
        ``<out_stem>_input.jsonl`` records the exact caption used for each name.

    Notes:
        ``T`` is the ground-truth sequence length in frames. Supplying
        ``--only-names-jsonl`` changes the target set from the first ``--num``
        unique motions to the names listed in that file.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num", type=int, default=50,
                     help="ignored when --only-names-jsonl is given (that file's name set is the target).")
    ap.add_argument("--gen_batch_size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0,
                     help="varies the stochastic masked-AR + SiT sampling across repeated runs "
                          "on the same test items (multi-run statistical protocol)")
    ap.add_argument("--only-names-jsonl", default="",
                     help="Optional: restrict collection to the 'name' field of every line in this "
                          "JSONL (e.g. the shared canonical_ids_v2.jsonl 1934-name set used by ①'s "
                          "chain EXP2), for an apples-to-apples sample set across models/experiments.")
    args = ap.parse_args()

    # preflight checklist item 6: all three RNGs, not just torch (Custom138.py's
    # full-text random sampling uses Python's random.choice, not torch/np).
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    pipe = MARDMDecodePipeline(cfg_path=args.cfg, ckpt_path=args.ckpt)
    print(f"pipeline ready (device={pipe.device})")

    only_names = None
    if args.only_names_jsonl:
        only_names = set()
        for line in Path(args.only_names_jsonl).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                only_names.add(str(json.loads(line)["name"]).zfill(6))
        print(f"restricting to {len(only_names)} names from {args.only_names_jsonl}")

    from rfmotion.data.get_data import get_datasets
    datasets = get_datasets(pipe.cfg, logger=None)
    dm = datasets[0]
    dm.setup()
    test_loader = dm.test_dataloader()

    target_num = len(only_names) if only_names is not None else args.num
    names, texts, lengths = [], [], []
    seen_names = set()
    for batch in test_loader:
        for key, text, length in zip(batch["key"], batch["text"], batch["length"]):
            name = str(key).split("::")[0]
            if name in seen_names:
                continue
            if only_names is not None and name not in only_names:
                continue
            seen_names.add(name)
            names.append(name)
            texts.append(text)
            lengths.append(int(length))
            if len(names) >= target_num:
                break
        if len(names) >= target_num:
            break
    print(f"collected {len(names)} unique real test motions (target={target_num})")
    if only_names is not None and len(names) < target_num:
        missing = only_names - seen_names
        print(f"WARNING: {len(missing)} canonical names not found in this dataset's test split "
              f"(first 5: {sorted(missing)[:5]})")

    key_to_feat = {}
    name_to_text = {}
    for start in range(0, len(names), args.gen_batch_size):
        sl = slice(start, start + args.gen_batch_size)
        b_names, b_texts, b_lengths = names[sl], texts[sl], lengths[sl]
        rotroot135_list = pipe.generate_rotroot135(texts=b_texts, target_lengths=b_lengths)
        for name, text, arr in zip(b_names, b_texts, rotroot135_list):
            key_to_feat[name] = arr
            name_to_text[name] = text
        print(f"  generated {min(start + args.gen_batch_size, len(names))}/{len(names)}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Bare-name motion keys stay unchanged (eval_longpair138_from_npz.py's established
    # contract); additionally embed "{name}::text" uint8 arrays so this same NPZ is also
    # directly consumable by eval_judge_longseq_randomtext_test20.py, whose sidecar-jsonl
    # key lookup always normalizes to "{name}::txt00" and would silently miss bare-name
    # keys otherwise (verified against that script's _load_jsonl_samples/_decode_npz_text
    # before relying on it -- a bare-name NPZ without this would score 0 events for every
    # sample, silently, not a crash).
    npz_payload = {k: np.asarray(v, np.float32) for k, v in key_to_feat.items()}
    for name, text in name_to_text.items():
        npz_payload[f"{name}::text"] = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
    np.savez(out_path, **npz_payload)

    jsonl_path = out_path.with_name(out_path.stem + "_input.jsonl")
    with jsonl_path.open("w", encoding="utf-8") as f:
        for name, text in name_to_text.items():
            f.write(json.dumps({"name": name, "text": text}, ensure_ascii=False) + "\n")

    print(f"\nsaved {len(key_to_feat)} motions -> {out_path}")
    print(f"saved source texts -> {jsonl_path}")


if __name__ == "__main__":
    main()
