#!/usr/bin/env python3
"""Build the per-run input JSONL for the EXP2 long-text protocol.

This is the "step 1" that used to live inside a bash heredoc in
``job_scripts/chain_baseline_gtlen_array.sh``. Embedded there it could not be run,
tested or reused on its own, and the FullSeq path carried a second copy of the same
text-sampling rule. The logic is unchanged.

For each canonical id:

* every caption in ``HumanML3D/texts/<name>.txt`` is a candidate (the ``from ...``
  provenance lines are skipped and the trailing ``#pos-tags`` are stripped);
* candidates are shuffled with a per-run seed and the first one whose parsed events
  are all covered by the 74 supported verbs is taken, falling back to the first
  candidate when none qualify;
* ``total_frames`` is the ground-truth length from ``HumanML3D/single_motion/<name>.npy``.
  Conditioning on the GT total duration rather than the predicted one is what the
  ``gtlen`` protocol means, and it is what makes the chain comparable to FullSeq.

The shuffle consumes the RNG once per name in list order, so ``--limit N`` (a prefix
of the list) reproduces the full run's draw for those names. ``--names`` selects an
arbitrary subset and therefore draws different captions - fine for a smoke test, not
for reproducing a published run.

Example:
    python motionlab/make_exp2_freetext_input.py \
      --run-id 0 --out <OUT>/eb/input/exp2_input_run0.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

MOTIONLAB_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = MOTIONLAB_ROOT.parent
DATASETS_ROOT = WORKSPACE_ROOT / "datasets"
if str(DATASETS_ROOT) not in sys.path:
    sys.path.insert(0, str(DATASETS_ROOT))

from newproj.data.motion_event_parser import parse_motion_text_events  # noqa: E402

# The 74 action concepts the event models were trained on.
TRAIN_VERBS = {
    'balance', 'bend', 'bounce', 'bow', 'bring', 'catch', 'clap', 'clean', 'climb', 'come',
    'crawl', 'cross', 'crouch', 'dance', 'dodge', 'drink', 'drop', 'extend', 'fall', 'flap',
    'grab', 'hit', 'hold', 'hop', 'jog', 'jump', 'kick', 'lay', 'lean', 'lift', 'look', 'lower',
    'move', 'open', 'pace', 'pick', 'place', 'point', 'pour', 'pull', 'punch', 'push', 'put',
    'raise', 'reach', 'rub', 'run', 'scratch', 'shake', 'shuffle', 'sit', 'slide', 'spin',
    'spread', 'squat', 'stand', 'step', 'stop', 'stretch', 'stumble', 'sway', 'swim', 'swing',
    'take', 'tap', 'throw', 'touch', 'turn', 'twist', 'use', 'walk', 'wash', 'wave', 'wipe',
}

DEFAULT_CANONICAL = DATASETS_ROOT / "custom138" / "canonical_ids_v2.jsonl"
DEFAULT_TEXTS = DATASETS_ROOT / "HumanML3D" / "texts"
DEFAULT_MOTION = DATASETS_ROOT / "HumanML3D" / "single_motion"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-id", type=int, required=True, help="Run index; also the shuffle seed.")
    p.add_argument("--out", required=True, help="Output JSONL path.")
    p.add_argument("--canonical-jsonl", default=str(DEFAULT_CANONICAL))
    p.add_argument("--texts-dir", default=str(DEFAULT_TEXTS))
    p.add_argument("--single-motion-dir", default=str(DEFAULT_MOTION))
    p.add_argument("--limit", type=int, default=0,
                   help="Keep only the first N canonical ids (0 = all). Preserves the full-run draw.")
    p.add_argument("--names", default="",
                   help="Comma-separated ids to keep instead. Changes the caption draw; smoke use only.")
    return p.parse_args()


def _candidates(txt_path: Path) -> list[str]:
    if not txt_path.exists():
        return []
    out = []
    for line in txt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("from "):
            continue
        caption = line.split("#")[0].strip()
        if caption:
            out.append(caption)
    return out


def _is_valid(text: str) -> bool:
    try:
        _, events = parse_motion_text_events(text)
    except Exception:
        return False
    return bool(events) and all(ev.verb in TRAIN_VERBS for ev in events)


def main() -> int:
    args = parse_args()
    rng = random.Random(args.run_id)
    texts_dir = Path(args.texts_dir)
    motion_dir = Path(args.single_motion_dir)

    names = [
        str(json.loads(line)["name"]).zfill(6)
        for line in Path(args.canonical_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.names:
        keep = {n.strip().zfill(6) for n in args.names.split(",") if n.strip()}
        names = [n for n in names if n in keep]
        missing = keep - set(names)
        if missing:
            raise SystemExit(f"--names not in the canonical list: {sorted(missing)}")
    elif args.limit > 0:
        names = names[: args.limit]

    records, fallback, no_gt = [], 0, 0
    for name in names:
        cands = _candidates(texts_dir / f"{name}.txt")
        rng.shuffle(cands)
        chosen = next((c for c in cands if _is_valid(c)), None)
        if chosen is None:
            chosen = cands[0] if cands else ""
            fallback += 1
        rec = {"name": name, "text": chosen}
        npy = motion_dir / f"{name}.npy"
        if npy.exists():
            rec["total_frames"] = int(np.load(npy).shape[0])
        else:
            no_gt += 1
        records.append(rec)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[make_exp2_input] run{args.run_id}: {len(records)} records, "
          f"fallback={fallback}, no_gt={no_gt} → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
