"""Aggregate repeated MARDM runs from the first-party old-metrics stage.

This adapter consumes the per-run JSON files produced by
``datasets/eval138_bundle/scripts/eval_longpair138_from_npz.py``, the
first-party full-sequence evaluation stage also used for MotionLab outputs.
Each input is
``run_N/oldmetrics_eval/eval_longpair138.json`` beneath ``--base_dir``.

The output JSON contains ``found_runs`` and ``num_runs_found`` plus
``gen_mean_std`` and ``gt_mean_std`` mappings. Each metric record has the
schema ``{"mean": float, "std": float, "n": int}``; ``std`` is the
population standard deviation computed by NumPy. Generated metrics include
weighted MMDist, R@1/2/3, and FID, while GT metrics omit FID.

Unlike the compared single-run evaluator, this script skips missing run files
and summarizes every available value across repeated MARDM seeds. It does not
load motions or recompute metrics. Although GT inputs should be deterministic
for identical test items, the implementation aggregates their recorded values
rather than selecting one run so discrepancies remain visible.

Example:
    python mardm/motionlab_adapters/aggregate_mardm_oldmetrics_runs.py \
        --base_dir /path/to/mardm_oldmetrics_runs \
        --num_runs 10 \
        --out /path/to/aggregate_10runs.json
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    """Read per-run evaluator summaries and write one aggregate JSON file.

    Returns:
        None. The path supplied by ``--out`` receives the schema documented at
        module level, and a human-readable copy is printed to standard output.

    Raises:
        json.JSONDecodeError: If an available run summary is not valid JSON.
        OSError: If an available input cannot be read or the output cannot be
            written.

    Notes:
        Missing run files are reported and skipped. Metric values missing from
        an otherwise valid run are also skipped, so each metric's ``n`` may be
        smaller than ``num_runs_found``.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", required=True)
    ap.add_argument("--num_runs", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base = Path(args.base_dir)
    gen_keys = ["weighted_mm_dist", "weighted_R1", "weighted_R2", "weighted_R3", "fid"]
    gt_keys = ["weighted_mm_dist", "weighted_R1", "weighted_R2", "weighted_R3"]

    per_run_gen = {k: [] for k in gen_keys}
    per_run_gt = {k: [] for k in gt_keys}
    found_runs = []

    for run in range(1, args.num_runs + 1):
        jpath = base / f"run_{run}" / "oldmetrics_eval" / "eval_longpair138.json"
        if not jpath.is_file():
            print(f"  run_{run}: MISSING ({jpath})")
            continue
        d = json.loads(jpath.read_text())
        gs = d.get("gen_summary", {})
        ts = d.get("gt_summary", {})
        for k in gen_keys:
            if k in gs:
                per_run_gen[k].append(float(gs[k]))
        for k in gt_keys:
            if k in ts:
                per_run_gt[k].append(float(ts[k]))
        found_runs.append(run)
        print(f"  run_{run}: gen={gs}  gt={ts}")

    summary = {"found_runs": found_runs, "num_runs_found": len(found_runs)}
    summary["gen_mean_std"] = {
        k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "n": len(v)}
        for k, v in per_run_gen.items() if v
    }
    summary["gt_mean_std"] = {
        k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "n": len(v)}
        for k, v in per_run_gt.items() if v
    }

    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(f"\n=== Summary over {len(found_runs)}/{args.num_runs} runs ===")
    print("GT   :", json.dumps(summary["gt_mean_std"], indent=2))
    print("GEN  :", json.dumps(summary["gen_mean_std"], indent=2))
    print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
