#!/usr/bin/env python3
"""Consolidate GT, event-chain, and full-sequence long-text evaluations.

The script reads three judge/part-match aggregate JSON files produced by the
long-sequence evaluation pipeline and renders a side-by-side CSV plus a Markdown
report. It reports stored decimal metrics directly (0--1 where applicable); it does
not recompute event windows, masks, or run statistics.

Inputs:
    Three JSON objects whose ``summary.metrics.<metric>`` and optional
    ``summary.groups.<group>.<metric>`` records contain ``mean``, ``std``, ``min``,
    and ``max``. ``metadata.judge_ckpt`` and ``summary.num_runs`` populate report
    provenance. Missing metric/stat fields fall back to ``0.0``.
Outputs:
    CSV rows with GT/chain/fullseq mean and standard deviation columns, and a
    Markdown report with input provenance, main metrics, and group part metrics.

Example:
    python common/event_processing/trainfile/tools/summarize_longseq_eval_results.py \
        --root datasets/thesis/longseq_eval_20260613
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

DEFAULT_ROOT = Path("datasets/thesis/longseq_eval_20260613")
DEFAULT_OUT_CSV = DEFAULT_ROOT / "longseq_eval_compare_consolidated_v1.csv"
DEFAULT_OUT_MD = DEFAULT_ROOT / "longseq_eval_compare_consolidated_v1.md"

INPUTS = {
    "gt": DEFAULT_ROOT / "gt_test20_consolidated_v1.json",
    "chain_baseline": DEFAULT_ROOT / "chain_baseline_10runs_consolidated_v1.json",
    "fullseq_randsample": DEFAULT_ROOT / "fullseq_randsample_10runs_consolidated_v1.json",
}

METRICS = [
    "event_window_coverage_rate",
    "action_mean",
    "action_whole_ref_mean",
    "part_window_coverage_rate",
    "part_mean_found_windows",
    "part_mean_missing_as_zero",
    "joint_part_mean",
]


def load(path: Path) -> Dict[str, Any]:
    """Load one UTF-8 long-sequence aggregate JSON object."""
    return json.loads(path.read_text(encoding="utf-8"))


def get_metric(payload: Dict[str, Any], metric: str) -> Dict[str, float]:
    """Return main metric ``mean/std/min/max``, coercing absent values to zero."""
    rec = ((payload.get("summary") or {}).get("metrics") or {}).get(metric) or {}
    return {k: float(rec.get(k, 0.0)) for k in ["mean", "std", "min", "max"]}


def get_group_metric(payload: Dict[str, Any], group: str, metric: str) -> Dict[str, float]:
    """Return grouped metric ``mean/std/min/max`` with zero-valued fallback."""
    rec = (((payload.get("summary") or {}).get("groups") or {}).get(group) or {}).get(metric) or {}
    return {k: float(rec.get(k, 0.0)) for k in ["mean", "std", "min", "max"]}


def main() -> None:
    """Resolve aggregate inputs and write the consolidated CSV/Markdown reports."""
    ap = argparse.ArgumentParser(description="Summarize GT/model long-sequence judge/part-match evaluation outputs.")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--gt_json", type=Path, default=None)
    ap.add_argument("--chain_json", type=Path, default=None)
    ap.add_argument("--fullseq_json", type=Path, default=None)
    ap.add_argument("--output_csv", type=Path, default=DEFAULT_OUT_CSV)
    ap.add_argument("--output_md", type=Path, default=DEFAULT_OUT_MD)
    args = ap.parse_args()

    paths = {k: (args.root / v.name if not v.is_absolute() else v) for k, v in INPUTS.items()}
    if args.gt_json is not None:
        paths["gt"] = args.gt_json
    if args.chain_json is not None:
        paths["chain_baseline"] = args.chain_json
    if args.fullseq_json is not None:
        paths["fullseq_randsample"] = args.fullseq_json
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing eval outputs:\n" + "\n".join(missing))
    payloads = {k: load(p) for k, p in paths.items()}

    rows: List[List[str]] = []
    rows.append(["metric", "gt_mean", "gt_std", "chain_baseline_mean", "chain_baseline_std", "fullseq_randsample_mean", "fullseq_randsample_std"])
    for metric in METRICS:
        row = [metric]
        for name in ["gt", "chain_baseline", "fullseq_randsample"]:
            rec = get_metric(payloads[name], metric)
            row += [f"{rec['mean']:.6f}", f"{rec['std']:.6f}"]
        rows.append(row)

    group_names = sorted({g for p in payloads.values() for g in ((p.get("summary") or {}).get("groups") or {}).keys()})
    for group in group_names:
        for metric in ["part_match_rate_found_windows", "part_match_rate_missing_as_zero", "joint_part_mean", "window_coverage_rate"]:
            row = [f"{group}.{metric}"]
            for name in ["gt", "chain_baseline", "fullseq_randsample"]:
                rec = get_group_metric(payloads[name], group, metric)
                row += [f"{rec['mean']:.6f}", f"{rec['std']:.6f}"]
            rows.append(row)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.output_csv.write_text("\n".join(",".join(r) for r in rows) + "\n", encoding="utf-8")

    md = ["# Long-Sequence Judge / Part-Match Eval Compare", ""]
    md.append("Inputs:")
    for name, path in paths.items():
        meta = payloads[name].get("metadata") or {}
        runs = (payloads[name].get("summary") or {}).get("num_runs")
        md.append(f"- `{name}`: `{path}`; runs={runs}; judge=`{meta.get('judge_ckpt', '')}`")
    md += ["", "## Main Metrics", "| metric | GT | Chain baseline | Fullseq randsample |", "|---|---:|---:|---:|"]
    for metric in METRICS:
        vals = []
        for name in ["gt", "chain_baseline", "fullseq_randsample"]:
            rec = get_metric(payloads[name], metric)
            vals.append(f"{rec['mean']:.4f} ± {rec['std']:.4f}")
        md.append(f"| {metric} | {vals[0]} | {vals[1]} | {vals[2]} |")
    md += ["", "## Group Part Metrics", "| group.metric | GT | Chain baseline | Fullseq randsample |", "|---|---:|---:|---:|"]
    for group in group_names:
        for metric in ["part_match_rate_found_windows", "joint_part_mean", "window_coverage_rate"]:
            vals = []
            for name in ["gt", "chain_baseline", "fullseq_randsample"]:
                rec = get_group_metric(payloads[name], group, metric)
                vals.append(f"{rec['mean']:.4f} ± {rec['std']:.4f}")
            md.append(f"| {group}.{metric} | {vals[0]} | {vals[1]} | {vals[2]} |")
    args.output_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {args.output_csv}")
    print(f"wrote {args.output_md}")


if __name__ == "__main__":
    main()
