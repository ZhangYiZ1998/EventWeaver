#!/usr/bin/env python3
"""Compare models on the frozen 18-pair parallel-event protocol.

The entry point loads all 15 validation pairs and three designated test pairs,
scores every repeated-run NPZ for each model, compares model and ground-truth
``A_lower`` values, and writes aggregate plus per-pair records to JSON.

Inputs: a pair-sublibrary JSON, a ground-truth baseline JSON, judge config and
checkpoint files, and model NPZs containing ``{motion_id}::txt00`` arrays of
``float32[T, 135]`` rotroot135 motion.

Outputs: a JSON object with ``date``, ``description``, and ``models``; each model
record contains ``label``, aggregate metrics, and per-pair repeated-run details.

Example:
    python common/event_processing/trainfile/tools/eval_parallel_18pairs.py \\
        --models "EventChain:relative/subdir:event_parallel_run*.npz" \\
        --motionlab-root experiments/rfmotion_seperate \\
        --out artifacts/parallel_eval.json --device cpu

``--models`` entries use ``label:subdir:glob`` for a shared validation/test glob
or ``label:subdir:val_glob:test_glob`` for split-specific files. ``subdir`` is
resolved relative to ``--motionlab-root``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Repository paths.
_THIS_FILE  = Path(__file__).resolve()
_ROOT       = _THIS_FILE.parents[4]
_DATA_ROOT  = _ROOT / "datasets"

sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_DATA_ROOT))
sys.path.insert(0, str(_ROOT / "motionlab"))

from eval_parallel_core import (   # noqa: E402
    ModelSpec,
    aggregate_results,
    load_judge,
    load_official_18pairs,
    load_gt_map,
    score_model_on_pairs,
    DEFAULT_JUDGE_CFG,
    DEFAULT_JUDGE_CKPT,
    DEFAULT_SUBLIB,
    DEFAULT_GT_JSON,
    _ROOT as CORE_ROOT,
)

# Default MotionLab experiment root.
DEFAULT_MOTIONLAB_EXP = _ROOT / "motionlab/experiments/rfmotion_seperate"

# Default model specifications; override with --models.
DEFAULT_MODELS = [
    "EventChain:custom138_text_baseline_2gpu/fullseq"
    ":event_parallel_epoch=194_rootv3_run*.npz",
    "Fullseq:debug--custom138_text_fullseq_randsample_2gpu/fullseq"
    ":val_parallel_epoch=844_rootv3_run*.npz"
    ":test_epoch=844_rootv3_run*.npz",
]

DEFAULT_OUT = _DATA_ROOT / "thesis/parallel_eval_result.json"


def parse_model_spec(spec_str: str, motionlab_root: Path) -> ModelSpec:
    """Parse a command-line model specification.

    Args:
        spec_str: Colon-delimited ``label:subdir:glob`` or
            ``label:subdir:val_glob:test_glob`` string.
        motionlab_root: Base directory against which ``subdir`` is resolved.

    Returns:
        A ``ModelSpec`` using either one shared glob or two split-specific globs.

    Raises:
        ValueError: If the specification has neither three nor four fields.
    """
    parts = spec_str.split(":")
    if len(parts) == 3:
        label, subdir, glob = parts
        return ModelSpec(
            label=label,
            npz_dir=motionlab_root / subdir,
            npz_glob=glob,
        )
    elif len(parts) == 4:
        label, subdir, val_glob, test_glob = parts
        return ModelSpec(
            label=label,
            npz_dir=motionlab_root / subdir,
            val_npz_glob=val_glob,
            test_npz_glob=test_glob,
        )
    else:
        raise ValueError(
            f"Invalid --models spec: '{spec_str}'. "
            "Expected 'label:subdir:glob' or 'label:subdir:val_glob:test_glob'."
        )


def print_summary(label: str, agg: dict) -> None:
    """Print one model's aggregate parallel-event metrics.

    Args:
        label: Model label shown in the heading.
        agg: Mapping returned by ``aggregate_results``. ``P_upper_pct`` is already
            expressed on a ``[0, 100]`` percentage scale.
    """
    pct = f"{agg['P_upper_pct']:.1f}% (n={agg['n_eligible']})" if agg.get("P_upper_pct") is not None else "—"
    print(f"\n[{label}] (mean over ok runs)")
    print(f"  seg_success   : {agg['n_ok_runs']}/{agg['total_runs']} = {agg['seg_success_rate']*100:.1f}%")
    print(f"  n_ok_pairs(≥1): {agg['n_ok_pairs']}")
    if agg.get("A_lower") is not None:
        print(f"  A_lower    = {agg['A_lower']:.4f}")
        print(f"  A_upper    = {agg['A_upper']:.4f}")
        print(f"  A_parallel = {agg['A_parallel']:.4f}")
        print(f"  overlap    = {agg['overlap']:.4f}")
    print(f"  P_upper    = {pct}")


def print_comparison_table(
    all_18:     list,
    gt_map:     dict,
    model_results: list[tuple[str, list]],
) -> None:
    """Print per-pair ground-truth and model ``A_lower`` values.

    Args:
        all_18: Ordered official pair records.
        gt_map: Ground-truth records indexed by motion ID.
        model_results: ``(label, results)`` tuples whose result order matches
            ``all_18``.
    """
    n_models = len(model_results)
    headers  = ["motion", "pair", "sp", "GT A_l"] + [f"{m[0]} A_l" for m in model_results]
    col_w    = [8, 22, 3, 7] + [10] * n_models
    sep_fmt  = "  " + "  ".join("-" * w for w in col_w)

    hdr_fmt = "  " + "  ".join(f"{h:>{w}s}" for h, w in zip(headers, col_w))
    print(f"\nPer-pair comparison (GT vs {' vs '.join(m[0] for m in model_results)}):")
    print(hdr_fmt)
    print(sep_fmt)

    for i, pair in enumerate(all_18):
        mid  = pair["motion_id"]
        gt_r = gt_map.get(mid, {})
        gal  = f"{gt_r.get('A_lower', 0):.3f}"
        vals = [gal]
        for label, results in model_results:
            r   = results[i]
            val = f"{r['A_lower']:.3f}" if r["A_lower"] is not None else " FAIL"
            vals.append(val)
        row = [mid, f"{pair['lower']['act']}+{pair['upper']['act']}", pair["split"][:3]] + vals
        print("  " + "  ".join(f"{v:>{w}s}" for v, w in zip(row, col_w)))


def main():
    """Run the multi-model 18-pair evaluation CLI and write its JSON report."""
    parser = argparse.ArgumentParser(
        description="Unified multi-model evaluation on parallel event pairs (18 pairs: 15 val + 3 test_parallel)"
    )
    parser.add_argument("--models",          nargs="+",  default=DEFAULT_MODELS,
                        help="Model specs, formatted as label:subdir:glob or label:subdir:val_glob:test_glob")
    parser.add_argument("--motionlab-root",  type=Path,  default=DEFAULT_MOTIONLAB_EXP,
                        help="MotionLab experiments/rfmotion_seperate directory")
    parser.add_argument("--sublib",          type=Path,  default=DEFAULT_SUBLIB)
    parser.add_argument("--gt-json",         type=Path,  default=DEFAULT_GT_JSON)
    parser.add_argument("--judge-cfg",       type=Path,  default=DEFAULT_JUDGE_CFG)
    parser.add_argument("--judge-ckpt",      type=Path,  default=DEFAULT_JUDGE_CKPT)
    parser.add_argument("--out",             type=Path,  default=DEFAULT_OUT)
    parser.add_argument("--device",          type=str,   default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[parallel_eval] device={device}")

    # Repository paths.
    args.motionlab_root = args.motionlab_root.resolve()
    args.sublib         = args.sublib.resolve()
    args.gt_json        = args.gt_json.resolve()
    args.judge_cfg      = args.judge_cfg.resolve()
    args.judge_ckpt     = args.judge_ckpt.resolve()
    args.out            = args.out.resolve()

    # The judge resolves assets relative to the datasets working directory.
    os.chdir(str(CORE_ROOT / "datasets"))

    # Load the judge.
    print("[parallel_eval] loading judge ...")
    judge = load_judge(args.judge_cfg, args.judge_ckpt, device)
    print("[parallel_eval] judge loaded.")

    # Load protocol data.
    all_18  = load_official_18pairs(args.sublib)
    gt_map  = load_gt_map(args.gt_json)
    print(f"[parallel_eval] {len(all_18)} pairs loaded.")

    # Parse model specifications.
    specs = [parse_model_spec(s, args.motionlab_root) for s in args.models]
    for sp in specs:
        v_n = len(sp.get_npz_files("val"))
        t_n = len(sp.get_npz_files("test"))
        print(f"  {sp.label}: val NPZs={v_n}  test NPZs={t_n}")

    # Evaluate each model.
    t0 = time.time()
    all_model_results = []
    for sp in specs:
        print(f"\n=== {sp.label} ===")
        results = score_model_on_pairs(judge, all_18, sp, device)
        agg     = aggregate_results(results)
        all_model_results.append((sp.label, results, agg))
        for rank, (r, pair) in enumerate(zip(results, all_18)):
            al = f"{r['A_lower']:.3f}" if r["A_lower"] is not None else "FAIL"
            gt_r = gt_map.get(r["motion_id"], {})
            gt_al = f"{gt_r.get('A_lower', 0):.3f}"
            print(f"  [{rank+1:02d}/18] {r['motion_id']} {r['pair']:22s}  "
                  f"ok={r['n_ok']}/{r['n_runs']}  {sp.label} A_l={al}  GT A_l={gt_al}")

    # Save machine-readable results.
    output = {
        "date":        "2026-06-18",
        "description": f"parallel eval: {len(all_18)} pairs, {len(specs)} models",
        "models":      [
            {"label": label, "agg": agg, "results": results}
            for label, results, agg in all_model_results
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, ensure_ascii=False))
    print(f"\n[parallel_eval] saved → {args.out}")

    # Print aggregate results.
    print("\n" + "=" * 72)
    print(f"  Parallel eval summary ({len(all_18)} pairs)")
    print("=" * 72)

    # Aggregate ground truth over the same 18 pairs.
    gt_18   = [gt_map[r["motion_id"]] for r in all_model_results[0][1] if r["motion_id"] in gt_map]
    gt_elig = [r for r in gt_18 if r.get("upper_eligible")]
    if gt_18:
        gt_al = float(np.mean([r["A_lower"] for r in gt_18]))
        gt_au = float(np.mean([r["A_upper"] for r in gt_18]))
        gt_p  = float(np.mean([r["P_upper"] for r in gt_elig])) * 100 if gt_elig else None
        print(f"\n[GT on the same {len(gt_18)} pairs]")
        print(f"  A_lower    = {gt_al:.4f}")
        print(f"  A_upper    = {gt_au:.4f}")
        print(f"  A_parallel = {0.5*(gt_al+gt_au):.4f}")
        if gt_p is not None:
            print(f"  P_upper    = {gt_p:.1f}%  (n={len(gt_elig)})")

    for label, results, agg in all_model_results:
        print_summary(label, agg)

    # Print the per-pair comparison.
    print_comparison_table(
        all_18, gt_map,
        [(label, results) for label, results, _ in all_model_results],
    )

    print(f"\n[parallel_eval] done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
