#!/usr/bin/env python3
"""Evaluate event-clip action-presence scores over the full test cache.

This event-level diagnostic compares raw-30-fps GT clips with generated
``rotroot135`` NPZ banks. Generated arrays are float32 ``[T, 135]`` with
rot6d in columns 0:132 and root position in 132:135, then converted to
float32 ``Motion12[T, 22, 12]`` before judge scoring. Unlike long-text eval,
clips are already localized, so reported ``event_coverage_rate`` measures
available event keys rather than judge window localization.

Inputs: A motion-event cache, judge config/checkpoint, and optional generation
    roots containing per-run ``results_rotroot135.npz`` banks.
Outputs: JSON metadata, event records, GT/model/run summaries, and pooled
    generated statistics; CSV rows expose the same overall and per-verb score
    aggregates.

Example:
    python common/event_processing/trainfile/tools/eval_judge_event_action_fulltest.py \
        --cache_json motion_event_cache_test.json --gt_only \
        --output_json action.json --output_csv action.csv
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from models.action_judge import _compute_topk_k, mil_topk_pool_2d_masked
from newproj.trainfile.infer.judge_guidance_loader import _load_judge_for_guidance
from newproj.trainfile.tools.build_judge_user_study_blockBC_candidate_scores import (
    DEFAULT_CFG,
    DEFAULT_CKPT,
    DEFAULT_GEN_ROOTS,
    _ensure_human3d_stats_env,
    _iter_run_npzs,
    _load_gt_motion12_for_event,
    _refresh_judge_head_masks,
    _rotroot135_to_motion12,
)
from newproj.trainfile.tools.build_judge_user_study_blockBC_source_events_v2 import (
    CACHE_TEST_JSON,
    _is_mirror_item,
)
from newproj.trainfile.tools.export_judge_user_study_blockA_media import _resolve_motion_dirs


DEFAULT_OUTPUT_JSON = Path("datasets/thesis/judge_event_action_fulltest_eval_consolidated_v1.json")
DEFAULT_OUTPUT_CSV = Path("datasets/thesis/judge_event_action_fulltest_eval_consolidated_v1.csv")
SCORE_FIELDS = ["topk_010_prob", "topk_005_prob", "focused_mean_prob"]


def _load_cache_events(cache_json: Path, *, only_verb: str = "", max_events: int = 0) -> List[Dict[str, Any]]:
    payload = json.loads(Path(cache_json).read_text(encoding="utf-8"))
    events: List[Dict[str, Any]] = []
    for key, item in payload["items"].items():
        if _is_mirror_item(item):
            continue
        verb = str(item.get("act") or "")
        if only_verb and verb != only_verb:
            continue
        event = dict(item)
        event["key"] = str(key)
        event["verb"] = verb
        event["local_text"] = str((item.get("event") or {}).get("local_text") or "")
        event["modifier_text"] = str((item.get("event") or {}).get("modifier_text") or "")
        events.append(event)
        if max_events and len(events) >= int(max_events):
            break
    events.sort(key=lambda ev: (str(ev.get("verb", "")), str(ev.get("key", ""))))
    return events


def _new_accum() -> Dict[str, Any]:
    return {
        "count": 0,
        "event_keys": set(),
        "verbs": set(),
        "sum": {k: 0.0 for k in SCORE_FIELDS},
        "sum_sq": {k: 0.0 for k in SCORE_FIELDS},
        "min": {k: None for k in SCORE_FIELDS},
        "max": {k: None for k in SCORE_FIELDS},
    }


def _add_score(acc: Dict[str, Any], *, event_key: str, verb: str, scores: Dict[str, Any]) -> None:
    acc["count"] += 1
    acc["event_keys"].add(str(event_key))
    acc["verbs"].add(str(verb))
    for field in SCORE_FIELDS:
        x = float(scores.get(field, 0.0))
        acc["sum"][field] += x
        acc["sum_sq"][field] += x * x
        acc["min"][field] = x if acc["min"][field] is None else min(float(acc["min"][field]), x)
        acc["max"][field] = x if acc["max"][field] is None else max(float(acc["max"][field]), x)


def _score_motion12_batch(
    judge,
    verbs: Sequence[str],
    motions12: Sequence[np.ndarray],
    *,
    device: torch.device,
) -> List[Dict[str, Any]]:
    """Score a variable-length batch with the judge's action heads.

    Args:
        judge: Loaded action judge. Its action-specific part mask follows
            mask6 order ``[spine, lhand, rhand, lleg, rleg, root]``.
        verbs: One target verb per motion.
        motions12: Float-compatible arrays of shape ``[T_i, 22, 12]`` on the
            raw 30-fps timeline. Arrays are padded on ``device`` as float32.
        device: Torch device holding the judge and temporary tensors.

    Returns:
        One dictionary per input with ``T``, active-part count, top-k sizes,
        0.10/0.05 pooled probabilities and logits, and focused mean probability.
        ``topk_010_prob`` is the official action score A; the other fields are
        diagnostics.
    """
    if not motions12:
        return []
    lengths = [int(m.shape[0]) for m in motions12]
    max_t = max(lengths)
    batch = np.zeros((len(motions12), max_t, 22, 12), dtype=np.float32)
    time_mask_np = np.zeros((len(motions12), max_t), dtype=bool)
    for i, motion12 in enumerate(motions12):
        arr = np.asarray(motion12[:, :22, :12], dtype=np.float32)
        t = int(arr.shape[0])
        batch[i, :t] = arr
        time_mask_np[i, :t] = True

    motion = torch.from_numpy(batch).to(device=device, dtype=torch.float32)
    time_mask = torch.from_numpy(time_mask_np).to(device=device, dtype=torch.bool)
    with torch.no_grad():
        out010 = judge(motion, act=[str(v) for v in verbs], time_mask=time_mask)
        logits_map = out010["logits_map"]
        probs_map = out010["probs_map"]

        cfg005 = copy.deepcopy(judge.cfg)
        cfg005.topk_ratio = 0.05
        pooled_logit005 = mil_topk_pool_2d_masked(logits_map, time_mask=time_mask, cfg=cfg005)
        prob005 = torch.sigmoid(pooled_logit005)

    out: List[Dict[str, Any]] = []
    for i, verb in enumerate(verbs):
        t = lengths[i]
        head = judge.heads[str(verb)]
        head_mask = head.gpmask.to(device=probs_map.device, dtype=probs_map.dtype)
        valid = time_mask[i, :t].to(device=probs_map.device, dtype=probs_map.dtype).unsqueeze(-1)
        part_mask = head_mask.view(1, -1)
        denom = (valid * part_mask).sum().clamp_min(1.0)
        mean_prob = float((probs_map[i, :t] * valid * part_mask).sum().detach().cpu().item() / float(denom.detach().cpu().item()))
        out.append(
            {
                "T": int(t),
                "active_parts": int(head.gpmask.sum().item()),
                "topk_010_k": int(_compute_topk_k(t * int(judge.cfg.num_parts), judge.cfg)),
                "topk_010_prob": float(out010["pooled_probs"][i].detach().cpu().item()),
                "topk_010_logit": float(out010["pooled_logits"][i].detach().cpu().item()),
                "topk_005_k": int(_compute_topk_k(t * int(judge.cfg.num_parts), cfg005)),
                "topk_005_prob": float(prob005[i].detach().cpu().item()),
                "topk_005_logit": float(pooled_logit005[i].detach().cpu().item()),
                "focused_mean_prob": mean_prob,
            }
        )
    return out


def _finalize_accum(acc: Dict[str, Any], *, total_events: int) -> Dict[str, Any]:
    """Finalize candidate-level action scores and availability coverage.

    Args:
        acc: Mutable accumulator from :func:`_new_accum`.
        total_events: Fixed cache-event denominator for availability coverage.

    Returns:
        Counts of scored candidates and distinct event/verb keys, event-key
        coverage, and population mean/std/min/max for each ``SCORE_FIELDS``
        metric. Empty accumulators produce zeros.
    """
    n = int(acc["count"])
    out: Dict[str, Any] = {
        "count": n,
        "num_events_covered": len(acc["event_keys"]),
        "num_verbs_covered": len(acc["verbs"]),
        "event_coverage_rate": (len(acc["event_keys"]) / float(total_events)) if total_events else 0.0,
    }
    for field in SCORE_FIELDS:
        if n:
            mean = float(acc["sum"][field]) / n
            var = max(0.0, float(acc["sum_sq"][field]) / n - mean * mean)
            out[f"{field}_mean"] = mean
            out[f"{field}_std"] = var ** 0.5
            out[f"{field}_min"] = float(acc["min"][field])
            out[f"{field}_max"] = float(acc["max"][field])
        else:
            out[f"{field}_mean"] = 0.0
            out[f"{field}_std"] = 0.0
            out[f"{field}_min"] = 0.0
            out[f"{field}_max"] = 0.0
    return out


def _mean_of_run_summaries(run_summaries: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-run mean scores with equal weight per run.

    Args:
        run_summaries: Mapping from run name to finalized run summary.

    Returns:
        Run names/count, mean candidate count and coverage, plus mean and
        population standard deviation of each run-level score mean.
    """
    if not run_summaries:
        return {}
    out: Dict[str, Any] = {
        "num_runs": len(run_summaries),
        "run_names": sorted(run_summaries.keys()),
        "count_per_run_mean": float(np.mean([float(v.get("count", 0)) for v in run_summaries.values()])),
        "event_coverage_rate_mean": float(np.mean([float(v.get("event_coverage_rate", 0.0)) for v in run_summaries.values()])),
    }
    for field in SCORE_FIELDS:
        vals = [float(v.get(f"{field}_mean", 0.0)) for v in run_summaries.values()]
        out[f"{field}_runmean"] = float(np.mean(vals))
        out[f"{field}_runstd"] = float(np.std(vals))
    return out


def _runmean_summary_for_csv(runmean: Dict[str, Any]) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "count": runmean.get("count_per_run_mean", ""),
        "num_events_covered": "",
        "event_coverage_rate": runmean.get("event_coverage_rate_mean", ""),
    }
    for field in SCORE_FIELDS:
        row[f"{field}_mean"] = runmean.get(f"{field}_runmean", "")
        row[f"{field}_std"] = runmean.get(f"{field}_runstd", "")
        row[f"{field}_min"] = ""
        row[f"{field}_max"] = ""
    return row


def _write_csv(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    """Write event-action aggregate rows using the fixed CSV schema.

    Args:
        path: Output CSV path.
        rows: Records containing source/model/run/verb identifiers, coverage,
            and mean/std/min/max values for every name in ``SCORE_FIELDS``.

    Returns:
        None. Missing columns are emitted as empty CSV cells.
    """
    rows = list(rows)
    fieldnames = [
        "source_type",
        "model",
        "run",
        "verb",
        "count",
        "num_events_covered",
        "event_coverage_rate",
    ]
    for field in SCORE_FIELDS:
        fieldnames.extend([f"{field}_mean", f"{field}_std", f"{field}_min", f"{field}_max"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def evaluate_event_action_fulltest(
    *,
    cache_json: Path,
    output_json: Path,
    output_csv: Path,
    gen_roots: Sequence[Path],
    judge_cfg: Path,
    judge_ckpt: Path,
    include_gt: bool,
    gt_only: bool,
    only_verb: str = "",
    max_events: int = 0,
    batch_size: int = 64,
) -> None:
    """Score GT and generated event clips and write aggregate artifacts.

    GT cache segments are loaded through the shared event loader, which crops
    raw-30-fps clips with 20 context frames. Stored cache segment endpoints and
    Python half-open crop bounds are delegated unchanged to that loader.
    Generated NPZ values must be float-compatible ``rotroot135[T, 135]`` and
    are converted to ``Motion12[T, 22, 12]``. This script reports A and
    availability coverage only; it does not compute P or J=A*P.

    Args:
        cache_json: Motion-event cache JSON with an ``items`` mapping.
        output_json: Destination for ``metadata``, ``events``, optional ``gt``,
            nested per-model/run summaries, and ``pooled_generated``.
        output_csv: Destination for overall/per-verb GT and run summaries.
        gen_roots: Generation roots discovered as model/run NPZ banks.
        judge_cfg: Judge configuration path.
        judge_ckpt: Judge checkpoint path.
        include_gt: Whether to evaluate cache-backed GT clips.
        gt_only: Whether to suppress generated-run discovery and evaluation.
        only_verb: Optional exact verb filter; empty selects all cache verbs.
        max_events: Optional deterministic event limit; zero means unlimited.
        batch_size: Number of variable-length clips padded per judge call.

    Returns:
        None. Writes JSON and CSV artifacts.

    Raises:
        RuntimeError: If filtering leaves no cache events.
    """
    cache_json = Path(cache_json).resolve()
    output_json = Path(output_json).resolve()
    output_csv = Path(output_csv).resolve()
    judge_cfg = Path(judge_cfg).resolve()
    judge_ckpt = Path(judge_ckpt).resolve()
    gen_roots = [Path(x).resolve() for x in gen_roots]

    events = _load_cache_events(cache_json, only_verb=only_verb.strip(), max_events=int(max_events))
    if not events:
        raise RuntimeError(f"No events found in {cache_json} (only_verb={only_verb!r}, max_events={max_events})")

    _ensure_human3d_stats_env()
    motion_dirs = _resolve_motion_dirs()
    run_specs = [] if gt_only else _iter_run_npzs(gen_roots)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets_root = Path(__file__).resolve().parents[4] / "datasets"
    cwd_prev = Path.cwd()
    os.chdir(datasets_root)
    try:
        judge = _load_judge_for_guidance(device=device, judge_cfg_path=str(judge_cfg), judge_ckpt_path=str(judge_ckpt))
    finally:
        os.chdir(cwd_prev)
    _refresh_judge_head_masks(judge)

    total_events = len(events)
    total_verbs = len({str(ev["verb"]) for ev in events})
    csv_rows: List[Dict[str, Any]] = []
    out: Dict[str, Any] = {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "eval_version": "judge_event_action_fulltest_v1",
            "cache_json": str(cache_json),
            "judge_cfg": str(judge_cfg),
            "judge_ckpt": str(judge_ckpt),
            "generation_roots": [str(p) for p in gen_roots],
            "score_fields": SCORE_FIELDS,
            "include_gt": bool(include_gt),
            "gt_only": bool(gt_only),
            "only_verb": str(only_verb or ""),
            "max_events": int(max_events),
            "num_events": int(total_events),
            "num_verbs": int(total_verbs),
            "num_runs": len(run_specs),
            "batch_size": int(batch_size),
            "note": "All scores are judge action-presence scores for the event verb on the event clip. GT uses seg/core_seg expanded by 20 frames via the existing event loader.",
        },
        "events": [
            {
                "key": str(ev["key"]),
                "verb": str(ev["verb"]),
                "name": str(ev.get("name", "")),
                "seg": ev.get("seg"),
                "core_seg": ev.get("core_seg"),
                "local_text": str(ev.get("local_text", "")),
                "caption": str(ev.get("caption", "")),
            }
            for ev in events
        ],
        "gt": None,
        "models": {},
        "pooled_generated": None,
    }

    if include_gt:
        print(f"[event-action] scoring GT: {total_events} events", flush=True)
        gt_acc = _new_accum()
        gt_per_verb: Dict[str, Dict[str, Any]] = defaultdict(_new_accum)
        buf_events: List[Dict[str, Any]] = []
        buf_verbs: List[str] = []
        buf_motions: List[np.ndarray] = []

        def flush_gt() -> None:
            nonlocal buf_events, buf_verbs, buf_motions
            if not buf_events:
                return
            scores_list = _score_motion12_batch(judge, buf_verbs, buf_motions, device=device)
            for ev_b, scores in zip(buf_events, scores_list):
                _add_score(gt_acc, event_key=str(ev_b["key"]), verb=str(ev_b["verb"]), scores=scores)
                _add_score(gt_per_verb[str(ev_b["verb"])], event_key=str(ev_b["key"]), verb=str(ev_b["verb"]), scores=scores)
            buf_events, buf_verbs, buf_motions = [], [], []

        for idx, ev in enumerate(events, start=1):
            motion12, _ = _load_gt_motion12_for_event(ev, motion_dirs)
            buf_events.append(ev)
            buf_verbs.append(str(ev["verb"]))
            buf_motions.append(motion12)
            if len(buf_events) >= int(batch_size):
                flush_gt()
            if idx % 250 == 0 or idx == total_events:
                print(f"  [gt] {idx}/{total_events}", flush=True)
        flush_gt()
        gt_summary = _finalize_accum(gt_acc, total_events=total_events)
        out["gt"] = {
            "overall": gt_summary,
            "per_verb": {verb: _finalize_accum(acc, total_events=total_events) for verb, acc in sorted(gt_per_verb.items())},
        }
        csv_rows.append({"source_type": "gt", "model": "gt", "run": "all", "verb": "ALL", **gt_summary})
        for verb, acc in sorted(gt_per_verb.items()):
            csv_rows.append({"source_type": "gt", "model": "gt", "run": "all", "verb": verb, **_finalize_accum(acc, total_events=total_events)})

    pooled_gen_acc = _new_accum()
    for run_idx, run in enumerate(run_specs, start=1):
        model = str(run["root_label"])
        run_name = str(run["run_name"])
        npz_path = Path(run["npz_path"]).resolve()
        print(f"[event-action] run {run_idx}/{len(run_specs)}: {model}/{run_name}", flush=True)
        run_acc = _new_accum()
        run_per_verb: Dict[str, Dict[str, Any]] = defaultdict(_new_accum)
        with np.load(npz_path, allow_pickle=False) as bank:
            available_files = set(bank.files)
            buf_events = []
            buf_verbs = []
            buf_motions = []

            def flush_run() -> None:
                nonlocal buf_events, buf_verbs, buf_motions
                if not buf_events:
                    return
                scores_list = _score_motion12_batch(judge, buf_verbs, buf_motions, device=device)
                for ev_b, scores in zip(buf_events, scores_list):
                    key_b = str(ev_b["key"])
                    verb_b = str(ev_b["verb"])
                    _add_score(run_acc, event_key=key_b, verb=verb_b, scores=scores)
                    _add_score(run_per_verb[verb_b], event_key=key_b, verb=verb_b, scores=scores)
                    _add_score(pooled_gen_acc, event_key=key_b, verb=verb_b, scores=scores)
                buf_events, buf_verbs, buf_motions = [], [], []

            for ev in events:
                key = str(ev["key"])
                if key not in available_files:
                    continue
                motion12 = _rotroot135_to_motion12(np.asarray(bank[key], dtype=np.float32))
                buf_events.append(ev)
                buf_verbs.append(str(ev["verb"]))
                buf_motions.append(motion12)
                if len(buf_events) >= int(batch_size):
                    flush_run()
            flush_run()

        run_summary = _finalize_accum(run_acc, total_events=total_events)
        model_rec = out["models"].setdefault(model, {"runs": {}, "per_verb_runmean": {}, "pooled": None, "runmean": None})
        model_rec["runs"][run_name] = {
            "overall": run_summary,
            "per_verb": {verb: _finalize_accum(acc, total_events=total_events) for verb, acc in sorted(run_per_verb.items())},
            "npz_path": str(npz_path),
        }
        csv_rows.append({"source_type": "generated", "model": model, "run": run_name, "verb": "ALL", **run_summary})
        for verb, acc in sorted(run_per_verb.items()):
            csv_rows.append({"source_type": "generated", "model": model, "run": run_name, "verb": verb, **_finalize_accum(acc, total_events=total_events)})

    for model, rec in sorted(out["models"].items()):
        run_summaries = {run: info["overall"] for run, info in rec["runs"].items()}
        rec["runmean"] = _mean_of_run_summaries(run_summaries)
        per_verb_summaries: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for info in rec["runs"].values():
            for verb, summary in info["per_verb"].items():
                per_verb_summaries[verb].append(summary)
        rec["per_verb_runmean"] = {
            verb: _mean_of_run_summaries({str(i): s for i, s in enumerate(summaries)})
            for verb, summaries in sorted(per_verb_summaries.items())
        }
        csv_rows.append(
            {
                "source_type": "generated_runmean",
                "model": model,
                "run": "MEAN",
                "verb": "ALL",
                **_runmean_summary_for_csv(rec["runmean"]),
            }
        )

    out["pooled_generated"] = _finalize_accum(pooled_gen_acc, total_events=total_events)

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_csv(output_csv, csv_rows)
    print(f"[event-action] wrote: {output_json}", flush=True)
    print(f"[event-action] wrote: {output_csv}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate pure event action-presence judge scores on full test event cache.")
    parser.add_argument("--cache_json", type=Path, default=CACHE_TEST_JSON)
    parser.add_argument("--output_json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output_csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--judge_cfg", type=Path, default=DEFAULT_CFG)
    parser.add_argument("--judge_ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--gen_roots", nargs="*", type=Path, default=DEFAULT_GEN_ROOTS)
    parser.add_argument("--no_gt", action="store_true")
    parser.add_argument("--gt_only", action="store_true")
    parser.add_argument("--only_verb", type=str, default="")
    parser.add_argument("--max_events", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate_event_action_fulltest(
        cache_json=args.cache_json,
        output_json=args.output_json,
        output_csv=args.output_csv,
        gen_roots=args.gen_roots,
        judge_cfg=args.judge_cfg,
        judge_ckpt=args.judge_ckpt,
        include_gt=not bool(args.no_gt),
        gt_only=bool(args.gt_only),
        only_verb=str(args.only_verb or ""),
        max_events=int(args.max_events),
        batch_size=int(args.batch_size),
    )


if __name__ == "__main__":
    main()
