#!/usr/bin/env python3
"""Evaluate pure event clips with the official action and body-part metrics.

This is the event-level A/P/J evaluation entry point used by the paper's event
generation experiments. It scores ground-truth clips and one or more generated
rotroot135 NPZ banks with the same judge, applies the official hand/leg
part-matching rules, and aggregates repeated generation runs.

Inputs:
    An event-cache JSON, the supported-verb JSON, judge and leg-laterality
    checkpoints, and generated NPZ files mapping event keys to float32 ``[T, 135]``
    arrays (132 rot6d channels followed by 3 root-position channels).

Outputs:
    A detailed JSON report, a metric CSV, and a Markdown summary containing action
    score A, binary part match P, joint score ``A * P``, and coverage statistics.

Example:
    python common/event_processing/trainfile/tools/\
eval_event_level_judge_partmatch_current.py --no_gt --only_model mb_s1
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from newproj.trainfile.tools.build_judge_user_study_blockBC_candidate_scores import (
    DEFAULT_CFG,
    DEFAULT_CKPT,
    _ensure_human3d_stats_env,
    _iter_run_npzs,
    _judge_part6_result,
    _load_gt_motion12_for_event,
    _refresh_judge_head_masks,
    _rotroot135_to_motion12,
)
from newproj.trainfile.tools.build_judge_user_study_blockBC_source_events_v2 import (
    CACHE_TEST_JSON,
    _is_mirror_item,
)
from newproj.trainfile.tools.eval_judge_event_action_fulltest import _score_motion12_batch
from newproj.trainfile.tools.export_judge_user_study_blockA_media import _resolve_motion_dirs
from newproj.trainfile.infer.judge_guidance_loader import _load_judge_for_guidance
from newproj.trainfile.tools import eval_judge_longseq_randomtext_test20 as part_rules
from newproj.trainfile.tools.leg_laterality_official_standard import (
    DEFAULT_BINARY_HEAD_CKPT,
    DEFAULT_REGRESSION_HEAD_CKPT,
    OFFICIAL_LEG_VERBS,
    OfficialLegLateralityStandard,
)

DEFAULT_SUPPORTED_VERBS = Path("datasets/newproj/configs/longtext_event_normalizer/supported_verbs_v1.json")
DEFAULT_OUTDIR = Path("datasets/thesis/event_level_eval_20260615")
DEFAULT_OUTPUT_JSON = DEFAULT_OUTDIR / "event_level_judge_partmatch_current_v1.json"
DEFAULT_OUTPUT_CSV = DEFAULT_OUTDIR / "event_level_judge_partmatch_current_v1.csv"
DEFAULT_OUTPUT_MD = DEFAULT_OUTDIR / "event_level_judge_partmatch_current_v1.md"

DEFAULT_GEN_ROOTS = [
    Path("motionlab/experiments/rfmotion_seperate/custom138_text_baseline_2gpu/exports/mb_s1"),
    Path("motionlab/experiments/rfmotion_seperate/custom138_text_stage1_integrated_lora_fromtextbaseline_2gpu/exports/mb_i1"),
    Path("motionlab/experiments/rfmotion_seperate/custom138_text_stage2_separated_froms1integratedbest_epoch24_20260602_233720/exports/mb_i2"),
    Path("motionlab/experiments/rfmotion_seperate/custom138_text_stage2_separated_fromtb2best_epoch194_20260530_134403/exports/mb_s2"),
]

ACTION_FIELDS = ["topk_010_prob", "topk_010_logit", "topk_005_prob", "focused_mean_prob"]
PART_GROUPS = ["single_hand", "both_hands", "single_leg", "both_legs"]
METHOD_KEYS = ["loose_peak", "loose_mean", "strict_peak", "hybrid_peak", "leg_laterality_head"]
LEG_LATERALITY_VERBS = set(OFFICIAL_LEG_VERBS)


def _load_supported_verbs(path: Path) -> List[str]:
    """Load and validate the sorted set of verbs included in evaluation.

    Args:
        path: JSON file containing either a top-level list or a mapping whose
            ``verbs`` or ``supported_verbs`` value is a list.

    Returns:
        Sorted, deduplicated, non-empty verb strings.

    Raises:
        ValueError: If the JSON contains no usable verb.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        verbs = payload.get("verbs") or payload.get("supported_verbs") or []
    elif isinstance(payload, list):
        verbs = payload
    else:
        verbs = []
    out = sorted({str(v).strip() for v in verbs if str(v).strip()})
    if not out:
        raise ValueError(f"No supported verbs found in {path}")
    return out


def _load_cache_events(cache_json: Path, supported_verbs: set[str], *, max_events: int = 0) -> List[Dict[str, Any]]:
    """Load non-mirrored event records whose verbs are in the evaluation set.

    Args:
        cache_json: Event-cache JSON with an ``items`` mapping keyed by event ID.
        supported_verbs: Exact verb labels accepted by the current protocol.
        max_events: Maximum records to retain, or 0 for the full cache. Limiting is
            applied in cache insertion order before the returned records are sorted.

    Returns:
        Event dictionaries sorted by ``(verb, key)``. Each record is normalized to
        contain ``key``, ``verb``, ``local_text``, ``caption``, and ``_source_key``.

    Raises:
        RuntimeError: If no eligible event remains after filtering.
    """
    payload = json.loads(Path(cache_json).read_text(encoding="utf-8"))
    events: List[Dict[str, Any]] = []
    skipped_mirror = 0
    skipped_unsupported = 0
    for key, item in payload.get("items", {}).items():
        if _is_mirror_item(item):
            skipped_mirror += 1
            continue
        verb = str(item.get("act") or item.get("verb") or "").strip()
        if verb not in supported_verbs:
            skipped_unsupported += 1
            continue
        ev = dict(item)
        ev["key"] = str(key)
        ev["verb"] = verb
        ev["local_text"] = str((item.get("event") or {}).get("local_text") or item.get("local_text") or "")
        ev["caption"] = str(item.get("caption") or (item.get("event") or {}).get("caption") or "")
        ev["_source_key"] = str(key)
        events.append(ev)
        if max_events and len(events) >= int(max_events):
            break
    events.sort(key=lambda x: (str(x.get("verb", "")), str(x.get("key", ""))))
    if not events:
        raise RuntimeError(f"No events loaded from {cache_json}")
    print(
        f"[event-current] loaded {len(events)} events "
        f"(skipped_mirror={skipped_mirror}, skipped_unsupported={skipped_unsupported}, max_events={max_events})",
        flush=True,
    )
    return events


def _safe_std(vals: Sequence[float]) -> float:
    """Return sample standard deviation, or zero when fewer than two values exist."""
    if len(vals) <= 1:
        return 0.0
    return float(np.std(np.asarray(vals, dtype=np.float64), ddof=1))


class EvalCounter:
    """Accumulate event-level A/P/J and coverage statistics for one source or run.

    Missing generated events contribute zero to missing-as-zero part/joint metrics
    and group rates, but do not enter action-score moments or found-only metrics.

    Args:
        total_events: Number of event records expected for this evaluation.
        total_part_eligible: Number of expected events with an official part target.
    """

    def __init__(self, *, total_events: int, total_part_eligible: int):
        self.total_events = int(total_events)
        self.total_part_eligible = int(total_part_eligible)
        self.events_seen = 0
        self.event_keys: set[str] = set()
        self.verbs: set[str] = set()
        self.missing_events = 0
        self.action_sum = defaultdict(float)
        self.action_sq = defaultdict(float)
        self.action_min: Dict[str, Optional[float]] = {k: None for k in ACTION_FIELDS}
        self.action_max: Dict[str, Optional[float]] = {k: None for k in ACTION_FIELDS}
        self.part_eligible_seen = 0
        self.part_match_sum = 0.0
        self.joint_part_sum = 0.0
        self.group_count = defaultdict(int)
        self.group_match_sum = defaultdict(float)
        self.group_joint_sum = defaultdict(float)
        self.method_count = defaultdict(int)
        self.method_match_sum = defaultdict(float)
        self.method_group_count = defaultdict(lambda: defaultdict(int))
        self.method_group_match_sum = defaultdict(lambda: defaultdict(float))

    def add_missing(self, ev: Dict[str, Any], target: Optional[Dict[str, Any]]) -> None:
        """Record an expected event absent from a generated NPZ bank.

        Args:
            ev: Expected event record. It is accepted for API symmetry and future
                diagnostics; the current aggregation does not inspect it.
            target: Parsed part target, or ``None`` for a part-ineligible event.
        """
        self.missing_events += 1
        if target:
            group = str(target.get("group") or "other")
            self.group_count[group] += 1
            # Missing generated clips count as zero for missing-as-zero part/joint denominators.

    def add_action(self, ev: Dict[str, Any], scores: Dict[str, Any]) -> None:
        """Accumulate judge action scores for one available event clip.

        Args:
            ev: Event record containing at least ``key`` and ``verb``.
            scores: Judge output containing the fields listed in ``ACTION_FIELDS``.
                Missing fields are treated as zero.
        """
        self.events_seen += 1
        self.event_keys.add(str(ev["key"]))
        self.verbs.add(str(ev["verb"]))
        for field in ACTION_FIELDS:
            val = float(scores.get(field, 0.0))
            self.action_sum[field] += val
            self.action_sq[field] += val * val
            self.action_min[field] = val if self.action_min[field] is None else min(float(self.action_min[field]), val)
            self.action_max[field] = val if self.action_max[field] is None else max(float(self.action_max[field]), val)

    def add_part(
        self,
        ev: Dict[str, Any],
        target: Dict[str, Any],
        body: Dict[str, Any],
        action_prob: float,
        *,
        leg_laterality_pred_part: Optional[str] = None,
        leg_laterality_match: Optional[bool] = None,
        leg_laterality_rule: str = "",
    ) -> None:
        """Accumulate official and diagnostic body-part matches for one event.

        This implements the paper's event-level part score P and joint score J. For
        ``single_leg`` events, P is supplied by the calibrated laterality standard;
        the legacy peak/mean/hybrid rules remain diagnostic only. Other groups use
        the shared binary part-matching protocol with fixed side margin ``0.01``,
        bilateral peak threshold ``0.30``, leg presence weight ``0.70``, and hybrid
        threshold ``0.45``. J is accumulated as ``action_prob * P``.

        Args:
            ev: Event record containing its canonical ``verb``.
            target: Parsed target with at least ``group`` and ``target_key``.
            body: Judge part output consumed by the shared part-rule helpers.
            action_prob: Event action score A (``topk_010_prob``).
            leg_laterality_pred_part: Predicted leg label for exported diagnostics.
            leg_laterality_match: Official single-leg match decision. Required in
                practice when ``target['group'] == 'single_leg'``.
            leg_laterality_rule: Name of the calibrated rule used for that decision.
        """
        group = str(target.get("group") or "other")
        if group == "single_leg":
            # Formal single-leg metric is a strict laterality classifier for the
            # calibrated verbs only. The old hybrid rule remains as a diagnostic
            # method below, but is no longer the official P for single_leg.
            part_match = int(bool(leg_laterality_match))
        else:
            part_match, _ = part_rules._part_match_binary(
                target,
                body,
                strict_side_margin_peak=0.01,
                strict_bilateral_peak_min=0.30,
                leg_presence_weight=0.70,
                leg_hybrid_match_threshold=0.45,
            )
        all_methods = part_rules._part_match_all_methods(
            target,
            body,
            strict_side_margin_peak=0.01,
            strict_bilateral_peak_min=0.30,
            leg_presence_weight=0.70,
            leg_hybrid_match_threshold=0.45,
        )
        if group == "single_leg" and str(ev.get("verb")) in LEG_LATERALITY_VERBS:
            all_methods["leg_laterality_head"] = {
                "match": int(part_match),
                "group": group,
                "rule": str(leg_laterality_rule or "official_leg_laterality_standard"),
                "pred_part": str(leg_laterality_pred_part or ""),
            }
        self.part_eligible_seen += 1
        self.part_match_sum += float(part_match)
        self.joint_part_sum += float(action_prob) * float(part_match)
        self.group_count[group] += 1
        self.group_match_sum[group] += float(part_match)
        self.group_joint_sum[group] += float(action_prob) * float(part_match)
        for method, rec in all_methods.items():
            m = float(rec.get("match", 0.0))
            self.method_count[method] += 1
            self.method_match_sum[method] += m
            self.method_group_count[method][group] += 1
            self.method_group_match_sum[method][group] += m

    def finalize(self) -> Dict[str, Any]:
        """Convert accumulated sums into the serializable one-run metric summary.

        Returns:
            Mapping containing event and part coverage, action means/population
            standard deviations/ranges, found-only and missing-as-zero P/J metrics,
            per-part-group summaries, and diagnostic method rates.
        """
        n = int(self.events_seen)
        out: Dict[str, Any] = {
            "events_total": self.total_events,
            "events_seen": n,
            "events_missing": int(self.missing_events),
            "event_coverage_rate": (n / self.total_events) if self.total_events else 0.0,
            "num_verbs_seen": len(self.verbs),
            "part_eligible_total": self.total_part_eligible,
            "part_eligible_seen": int(self.part_eligible_seen),
            "part_coverage_rate": (self.part_eligible_seen / self.total_part_eligible) if self.total_part_eligible else 0.0,
            "part_match_rate_found": (self.part_match_sum / self.part_eligible_seen) if self.part_eligible_seen else 0.0,
            "part_match_rate_missing_as_zero": (self.part_match_sum / self.total_part_eligible) if self.total_part_eligible else 0.0,
            "joint_part_mean_found": (self.joint_part_sum / self.part_eligible_seen) if self.part_eligible_seen else 0.0,
            "joint_part_mean_missing_as_zero": (self.joint_part_sum / self.total_part_eligible) if self.total_part_eligible else 0.0,
            "groups": {},
            "method_rates": {},
            "method_group_rates": {},
        }
        for field in ACTION_FIELDS:
            if n:
                mean = self.action_sum[field] / n
                var = max(0.0, self.action_sq[field] / n - mean * mean)
                out[f"{field}_mean"] = float(mean)
                out[f"{field}_std"] = float(math.sqrt(var))
                out[f"{field}_min"] = float(self.action_min[field] or 0.0)
                out[f"{field}_max"] = float(self.action_max[field] or 0.0)
            else:
                out[f"{field}_mean"] = 0.0
                out[f"{field}_std"] = 0.0
                out[f"{field}_min"] = 0.0
                out[f"{field}_max"] = 0.0
        for group in PART_GROUPS:
            c = int(self.group_count[group])
            out["groups"][group] = {
                "count": c,
                "match_rate": (self.group_match_sum[group] / c) if c else 0.0,
                "joint_mean": (self.group_joint_sum[group] / c) if c else 0.0,
            }
        for method in METHOD_KEYS:
            c = int(self.method_count[method])
            if c:
                out["method_rates"][method] = self.method_match_sum[method] / c
            for group in PART_GROUPS:
                gc = int(self.method_group_count[method][group])
                if gc:
                    out["method_group_rates"].setdefault(method, {})[group] = self.method_group_match_sum[method][group] / gc
        return out


def _mean_summary(run_summaries: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-run summaries into mean and sample-standard-deviation fields.

    Args:
        run_summaries: Mapping from run name to :meth:`EvalCounter.finalize` output.

    Returns:
        Run-level aggregate. Returns an empty mapping for no runs. Group and method
        statistics are aggregated only where the corresponding per-run value exists.
    """
    if not run_summaries:
        return {}
    scalar_keys = [
        "events_seen",
        "event_coverage_rate",
        "part_eligible_seen",
        "part_coverage_rate",
        "part_match_rate_found",
        "part_match_rate_missing_as_zero",
        "joint_part_mean_found",
        "joint_part_mean_missing_as_zero",
    ] + [f"{field}_mean" for field in ACTION_FIELDS]
    out: Dict[str, Any] = {"num_runs": len(run_summaries), "run_names": sorted(run_summaries)}
    for key in scalar_keys:
        vals = [float(s.get(key, 0.0)) for s in run_summaries.values()]
        out[f"{key}_mean"] = float(np.mean(vals))
        out[f"{key}_std"] = _safe_std(vals)
    out["groups"] = {}
    for group in PART_GROUPS:
        out["groups"][group] = {}
        for subkey in ["count", "match_rate", "joint_mean"]:
            vals = [float((s.get("groups") or {}).get(group, {}).get(subkey, 0.0)) for s in run_summaries.values()]
            out["groups"][group][f"{subkey}_mean"] = float(np.mean(vals))
            out["groups"][group][f"{subkey}_std"] = _safe_std(vals)
    out["method_group_rates"] = {}
    for method in METHOD_KEYS:
        for group in PART_GROUPS:
            vals = []
            for s in run_summaries.values():
                rec = ((s.get("method_group_rates") or {}).get(method) or {})
                if group in rec:
                    vals.append(float(rec[group]))
            if vals:
                out["method_group_rates"].setdefault(method, {})[group] = {
                    "mean": float(np.mean(vals)),
                    "std": _safe_std(vals),
                }
    return out


def _write_metric_csv(path: Path, sources: Dict[str, Dict[str, Any]]) -> None:
    """Write the compact cross-source metric table used for result reporting.

    Args:
        path: Destination CSV; parent directories are created automatically.
        sources: Mapping from source label to a single GT summary or a generated
            model's run-mean summary. The reserved label ``gt`` selects single-source
            field names; all other labels select ``*_mean``/``*_std`` fields.
    """
    rows: List[Dict[str, Any]] = []

    def add(metric: str, values: Dict[str, float]) -> None:
        row = {"metric": metric}
        row.update(values)
        rows.append(row)

    for metric in [
        "topk_010_prob_mean",
        "topk_010_logit_mean",
        "topk_005_prob_mean",
        "focused_mean_prob_mean",
        "part_match_rate_found",
        "part_match_rate_missing_as_zero",
        "joint_part_mean_found",
        "joint_part_mean_missing_as_zero",
    ]:
        vals = {}
        for label, rec in sources.items():
            if label == "gt":
                vals[label] = float(rec.get(metric, 0.0))
            else:
                vals[label] = float(rec.get(f"{metric}_mean", 0.0))
                vals[f"{label}_std"] = float(rec.get(f"{metric}_std", 0.0))
        add(metric, vals)

    for group in PART_GROUPS:
        vals = {}
        for label, rec in sources.items():
            if label == "gt":
                vals[label] = float((rec.get("groups") or {}).get(group, {}).get("match_rate", 0.0))
            else:
                vals[label] = float((rec.get("groups") or {}).get(group, {}).get("match_rate_mean", 0.0))
                vals[f"{label}_std"] = float((rec.get("groups") or {}).get(group, {}).get("match_rate_std", 0.0))
        add(f"partmatch_{group}", vals)

    for group in PART_GROUPS:
        vals = {}
        for label, rec in sources.items():
            if label == "gt":
                vals[label] = float((rec.get("groups") or {}).get(group, {}).get("joint_mean", 0.0))
            else:
                vals[label] = float((rec.get("groups") or {}).get(group, {}).get("joint_mean_mean", 0.0))
                vals[f"{label}_std"] = float((rec.get("groups") or {}).get(group, {}).get("joint_mean_std", 0.0))
        add(f"joint_part_{group}", vals)

    columns = ["metric"]
    for label in sources:
        columns.append(label)
        if label != "gt":
            columns.append(f"{label}_std")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in columns})


def _write_markdown(path: Path, payload: Dict[str, Any], csv_path: Path, json_path: Path) -> None:
    """Write a human-readable summary of the JSON payload's principal metrics.

    Args:
        path: Destination Markdown file.
        payload: Complete evaluation payload produced by :func:`run_eval`.
        csv_path: CSV output path to cite in the report.
        json_path: JSON output path to cite in the report.
    """
    sources: Dict[str, Dict[str, Any]] = {}
    if payload.get("gt", {}).get("summary") is not None:
        sources["gt"] = payload["gt"]["summary"]
    for model, rec in payload.get("models", {}).items():
        if rec.get("runmean") is not None:
            sources[model] = rec["runmean"]
    lines = []
    lines.append("# Event-level judge + part-match eval (current rules)\n")
    lines.append(f"Generated: `{payload['metadata']['generated_at']}`\n")
    lines.append("## Configuration\n")
    for k in ["judge_ckpt", "judge_cfg", "cache_json", "supported_verbs_json"]:
        lines.append(f"- `{k}`: `{payload['metadata'][k]}`")
    lines.append("- Rule: pure event-level eval, 74 supported verbs only, non-mirror test events only.")
    lines.append("- Action A: `topk_010_prob` on each event clip.")
    lines.append("- Part P: single hand=`loose_mean`; both hands/legs=`bilateral_strict_peak`; single leg=`leg_laterality_head` for `kick/hop/jump` only.")
    lines.append("- Joint: `A * P`, averaged over part-eligible events.\n")
    lines.append("## Main Metrics\n")
    header = ["source", "runs", "A_mean", "P_found", "P_zero", "A*P_found", "coverage"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for label, rec in sources.items():
        if label == "gt":
            runs = "1"
            a = rec.get("topk_010_prob_mean", 0.0)
            p = rec.get("part_match_rate_found", 0.0)
            p0 = rec.get("part_match_rate_missing_as_zero", 0.0)
            j = rec.get("joint_part_mean_found", 0.0)
            cov = rec.get("event_coverage_rate", 0.0)
        else:
            runs = str(rec.get("num_runs", 0))
            a = rec.get("topk_010_prob_mean_mean", 0.0)
            p = rec.get("part_match_rate_found_mean", 0.0)
            p0 = rec.get("part_match_rate_missing_as_zero_mean", 0.0)
            j = rec.get("joint_part_mean_found_mean", 0.0)
            cov = rec.get("event_coverage_rate_mean", 0.0)
        lines.append(f"| {label} | {runs} | {a:.4f} | {p:.4f} | {p0:.4f} | {j:.4f} | {cov:.4f} |")
    lines.append("\n## Part Groups\n")
    header = ["source", "single_hand", "both_hands", "single_leg", "both_legs"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for label, rec in sources.items():
        vals = []
        for group in PART_GROUPS:
            if label == "gt":
                vals.append(float((rec.get("groups") or {}).get(group, {}).get("match_rate", 0.0)))
            else:
                vals.append(float((rec.get("groups") or {}).get(group, {}).get("match_rate_mean", 0.0)))
        lines.append(f"| {label} | " + " | ".join(f"{v:.4f}" for v in vals) + " |")
    lines.append("\n## Outputs\n")
    lines.append(f"- JSON: `{json_path}`")
    lines.append(f"- CSV: `{csv_path}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_judge(judge_cfg: Path, judge_ckpt: Path):
    """Load the part-aware action judge on CUDA when available, otherwise CPU.

    Args:
        judge_cfg: Judge configuration file.
        judge_ckpt: Consolidated stage-2 judge checkpoint.

    Returns:
        ``(judge, device)`` after refreshing the judge's verb-head masks.

    Notes:
        Loading temporarily changes into the datasets directory because the legacy
        judge loader resolves some assets relative to its working directory.
    """
    _ensure_human3d_stats_env()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets_root = Path(__file__).resolve().parents[4] / "datasets"
    prev = Path.cwd()
    os.chdir(datasets_root)
    try:
        judge = _load_judge_for_guidance(device=device, judge_cfg_path=str(judge_cfg), judge_ckpt_path=str(judge_ckpt))
    finally:
        os.chdir(prev)
    _refresh_judge_head_masks(judge)
    return judge, device


def _prepare_events(events: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Optional[Dict[str, Any]]]]:
    """Parse official part targets and disable unsupported single-leg cases.

    Args:
        events: Normalized event-cache records.

    Returns:
        ``(eligible_events, targets_by_key)``. ``eligible_events`` contains records
        with a usable target. ``targets_by_key`` contains a parsed target or ``None``
        for every input event. Single-leg scoring is limited to the calibrated
        ``kick``, ``hop``, and ``jump`` verb family.
    """
    targets: Dict[str, Optional[Dict[str, Any]]] = {}
    eligible = []
    for ev in events:
        target = part_rules._target_for_event(str(ev["verb"]), str(ev.get("local_text") or ""))
        if target and target.get("group") == "single_leg" and str(ev.get("verb")) not in LEG_LATERALITY_VERBS:
            target = None
        targets[str(ev["key"])] = target
        if target:
            eligible.append(ev)
    print(f"[event-current] part-eligible events: {len(eligible)}/{len(events)}", flush=True)
    return eligible, targets


def _flush_chunk(
    *,
    judge,
    device: torch.device,
    counter: EvalCounter,
    events: List[Dict[str, Any]],
    motions: List[np.ndarray],
    targets_by_key: Dict[str, Optional[Dict[str, Any]]],
    leg_laterality_standard=None,
) -> None:
    """Score one in-memory Motion12 batch and add its A/P/J values to a counter.

    Args:
        judge: Loaded part-aware action judge.
        device: Device on which judge inference runs.
        counter: Mutable accumulator for the current source/run.
        events: Event records aligned one-to-one with ``motions``.
        motions: Motion12 arrays of shape ``[T, 22, 12]``; temporal lengths may vary.
        targets_by_key: Parsed part target (or ``None``) for each event key.
        leg_laterality_standard: Calibrated single-leg predictor. It is required when
            the batch contains an eligible single-leg event.

    Raises:
        RuntimeError: If an eligible single-leg event is encountered without the
            calibrated laterality predictor.
    """
    if not events:
        return
    verbs = [str(ev["verb"]) for ev in events]
    score_list = _score_motion12_batch(judge, verbs, motions, device=device)
    for ev, motion12, scores in zip(events, motions, score_list):
        counter.add_action(ev, scores)
        target = targets_by_key.get(str(ev["key"]))
        if target:
            body = _judge_part6_result(judge, str(ev["verb"]), motion12, device=device)
            leg_pred_part = None
            leg_match = None
            leg_rule = ""
            if target.get("group") == "single_leg" and str(ev.get("verb")) in LEG_LATERALITY_VERBS:
                if leg_laterality_standard is None:
                    raise RuntimeError("single_leg official metric requires official leg laterality standard")
                leg_rec = leg_laterality_standard.predict(motion12, str(ev["verb"]), str(target.get("target_key") or ""))
                leg_pred_part = str(leg_rec.get("pred_part") or "")
                leg_match = bool(leg_rec.get("match"))
                leg_rule = str(leg_rec.get("rule") or "")
            counter.add_part(
                ev,
                target,
                body,
                action_prob=float(scores.get("topk_010_prob", 0.0)),
                leg_laterality_pred_part=leg_pred_part,
                leg_laterality_match=leg_match,
                leg_laterality_rule=leg_rule,
            )


def _evaluate_gt(
    *,
    judge,
    device: torch.device,
    events: List[Dict[str, Any]],
    targets_by_key: Dict[str, Optional[Dict[str, Any]]],
    motion_dirs: Sequence[Path],
    batch_size: int,
    leg_laterality_standard=None,
) -> Dict[str, Any]:
    """Evaluate all ground-truth event crops in bounded-size judge batches.

    Args:
        judge: Loaded part-aware action judge.
        device: Device on which judge inference runs.
        events: Expected event records.
        targets_by_key: Parsed part targets keyed by event ID.
        motion_dirs: Candidate roots searched by the ground-truth motion loader.
        batch_size: Maximum number of variable-length clips passed per judge call.
        leg_laterality_standard: Calibrated single-leg predictor.

    Returns:
        One-source metric summary from :meth:`EvalCounter.finalize`.
    """
    counter = EvalCounter(total_events=len(events), total_part_eligible=sum(1 for t in targets_by_key.values() if t))
    buf_e: List[Dict[str, Any]] = []
    buf_m: List[np.ndarray] = []
    for idx, ev in enumerate(events, start=1):
        motion12, _ = _load_gt_motion12_for_event(ev, motion_dirs)
        buf_e.append(ev)
        buf_m.append(motion12)
        if len(buf_e) >= batch_size:
            _flush_chunk(judge=judge, device=device, counter=counter, events=buf_e, motions=buf_m, targets_by_key=targets_by_key, leg_laterality_standard=leg_laterality_standard)
            buf_e, buf_m = [], []
        if idx % 500 == 0 or idx == len(events):
            print(f"  [gt] {idx}/{len(events)}", flush=True)
    _flush_chunk(judge=judge, device=device, counter=counter, events=buf_e, motions=buf_m, targets_by_key=targets_by_key, leg_laterality_standard=leg_laterality_standard)
    return counter.finalize()


def _evaluate_npz_run(
    *,
    judge,
    device: torch.device,
    events: List[Dict[str, Any]],
    targets_by_key: Dict[str, Optional[Dict[str, Any]]],
    npz_path: Path,
    batch_size: int,
    leg_laterality_standard=None,
) -> Dict[str, Any]:
    """Evaluate one generated rotroot135 NPZ bank against the expected event set.

    Args:
        judge: Loaded part-aware action judge.
        device: Device on which judge inference runs.
        events: Expected event records whose ``key`` values address the NPZ arrays.
        targets_by_key: Parsed part targets keyed by event ID.
        npz_path: NPZ mapping event keys to float32 arrays of shape ``[T, 135]``.
        batch_size: Maximum number of Motion12 clips passed per judge call.
        leg_laterality_standard: Calibrated single-leg predictor.

    Returns:
        One-run metric summary. Missing NPZ keys are counted in coverage and in the
        missing-as-zero part/joint denominators.
    """
    counter = EvalCounter(total_events=len(events), total_part_eligible=sum(1 for t in targets_by_key.values() if t))
    buf_e: List[Dict[str, Any]] = []
    buf_m: List[np.ndarray] = []
    with np.load(npz_path, allow_pickle=False) as bank:
        keys = set(bank.files)
        for ev in events:
            key = str(ev["key"])
            target = targets_by_key.get(key)
            if key not in keys:
                counter.add_missing(ev, target)
                continue
            motion12 = _rotroot135_to_motion12(np.asarray(bank[key], dtype=np.float32))
            buf_e.append(ev)
            buf_m.append(motion12)
            if len(buf_e) >= batch_size:
                _flush_chunk(judge=judge, device=device, counter=counter, events=buf_e, motions=buf_m, targets_by_key=targets_by_key, leg_laterality_standard=leg_laterality_standard)
                buf_e, buf_m = [], []
    _flush_chunk(judge=judge, device=device, counter=counter, events=buf_e, motions=buf_m, targets_by_key=targets_by_key, leg_laterality_standard=leg_laterality_standard)
    return counter.finalize()


def run_eval(args: argparse.Namespace) -> None:
    """Run ground-truth and generated event evaluation and write all reports.

    Args:
        args: Parsed CLI options from :func:`parse_args`. Generated roots are scanned
            for run NPZs; ``only_model`` may restrict the discovered model labels.

    Side Effects:
        Loads model checkpoints, prints progress, and writes ``output_json``,
        ``output_csv``, and ``output_md`` (creating their parent directories).
    """
    part_rules._load_runtime_helpers()
    supported_verbs = set(_load_supported_verbs(args.supported_verbs_json))
    events = _load_cache_events(args.cache_json, supported_verbs, max_events=int(args.max_events))
    _, targets_by_key = _prepare_events(events)
    judge, device = _load_judge(args.judge_cfg.resolve(), args.judge_ckpt.resolve())
    leg_laterality_standard = OfficialLegLateralityStandard(
        binary_head_ckpt=args.binary_leg_laterality_head_ckpt.resolve(),
        regression_head_ckpt=args.regression_leg_laterality_head_ckpt.resolve(),
        judge_cfg=args.judge_cfg.resolve(),
        judge_ckpt=args.judge_ckpt.resolve(),
        left_thr=float(args.reg_leg_left_thr),
        right_thr=float(args.reg_leg_right_thr),
        device=device,
    )
    motion_dirs = _resolve_motion_dirs()

    gen_roots = [Path(p).resolve() for p in args.gen_roots]
    run_specs = _iter_run_npzs(gen_roots)
    if args.only_model:
        run_specs = [r for r in run_specs if str(r["root_label"]) == str(args.only_model)]
    run_count_by_model = defaultdict(int)
    for r in run_specs:
        run_count_by_model[str(r["root_label"])] += 1

    payload: Dict[str, Any] = {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "eval_version": "event_level_judge_partmatch_current_v1",
            "mode": "pure_event_level_eval_supported_74_only",
            "judge_cfg": str(Path(args.judge_cfg).resolve()),
            "judge_ckpt": str(Path(args.judge_ckpt).resolve()),
            "cache_json": str(Path(args.cache_json).resolve()),
            "supported_verbs_json": str(Path(args.supported_verbs_json).resolve()),
            "num_supported_verbs": len(supported_verbs),
            "num_events": len(events),
            "num_part_eligible_events": sum(1 for t in targets_by_key.values() if t),
            "gen_roots": [str(p) for p in gen_roots],
            "run_count_by_model": dict(sorted(run_count_by_model.items())),
            "batch_size": int(args.batch_size),
            "max_events": int(args.max_events),
            "rules": {
                "action_A": "judge topk_010_prob on pure event clip",
                "gt_clip": "existing event GT loader with seg/core_seg expanded by 20 frames",
                "part_single_hand": "loose_mean: target part6 mean argmax",
                "part_both_hands_or_legs": "bilateral_strict_peak: min target peak >= 0.30 and > non-target peak max",
                "part_single_leg": "official: kick=binary laterality head; hop/jump=regression head with s<=0.20 left, s>=0.80 right; middle is both/ambiguous and single-leg mismatch",
                "part_single_leg_diagnostics": "legacy hybrid/loose/strict methods are still exported in method rates, but are not official P",
                "binary_leg_laterality_head_ckpt": str(Path(args.binary_leg_laterality_head_ckpt).resolve()),
                "regression_leg_laterality_head_ckpt": str(Path(args.regression_leg_laterality_head_ckpt).resolve()),
                "reg_leg_left_thr": float(args.reg_leg_left_thr),
                "reg_leg_right_thr": float(args.reg_leg_right_thr),
                "leg_laterality_verbs": sorted(LEG_LATERALITY_VERBS),
                "joint": "A * binary P",
            },
        },
        "events": [
            {
                "key": str(ev["key"]),
                "verb": str(ev["verb"]),
                "name": str(ev.get("name") or ""),
                "seg": ev.get("seg"),
                "core_seg": ev.get("core_seg"),
                "local_text": str(ev.get("local_text") or ""),
                "part_target": targets_by_key.get(str(ev["key"])),
            }
            for ev in events
        ],
        "gt": {"summary": None},
        "models": {},
    }

    if not args.no_gt:
        print("[event-current] scoring GT", flush=True)
        payload["gt"]["summary"] = _evaluate_gt(
            judge=judge,
            device=device,
            events=events,
            targets_by_key=targets_by_key,
            motion_dirs=motion_dirs,
            batch_size=int(args.batch_size),
            leg_laterality_standard=leg_laterality_standard,
        )

    for idx, run in enumerate(run_specs, start=1):
        model = str(run["root_label"])
        run_name = str(run["run_name"])
        npz_path = Path(run["npz_path"]).resolve()
        print(f"[event-current] scoring {idx}/{len(run_specs)} {model}/{run_name}: {npz_path}", flush=True)
        summary = _evaluate_npz_run(
            judge=judge,
            device=device,
            events=events,
            targets_by_key=targets_by_key,
            npz_path=npz_path,
            batch_size=int(args.batch_size),
            leg_laterality_standard=leg_laterality_standard,
        )
        rec = payload["models"].setdefault(model, {"runs": {}, "runmean": None})
        rec["runs"][run_name] = {"npz_path": str(npz_path), "summary": summary}

    for model, rec in payload["models"].items():
        rec["runmean"] = _mean_summary({run: info["summary"] for run, info in rec["runs"].items()})

    sources: Dict[str, Dict[str, Any]] = {}
    if payload["gt"].get("summary") is not None:
        sources["gt"] = payload["gt"]["summary"]
    for model, rec in payload["models"].items():
        sources[model] = rec["runmean"]

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_metric_csv(args.output_csv, sources)
    _write_markdown(args.output_md, payload, args.output_csv, args.output_json)
    print(f"[event-current] wrote {args.output_json}", flush=True)
    print(f"[event-current] wrote {args.output_csv}", flush=True)
    print(f"[event-current] wrote {args.output_md}", flush=True)


def parse_args() -> argparse.Namespace:
    """Parse command-line paths, protocol thresholds, filters, and output options.

    Returns:
        Parsed command-line namespace for :func:`run_eval`.
    """
    p = argparse.ArgumentParser(description="Current pure event-level judge and part-match eval for GT and generated runs.")
    p.add_argument("--cache_json", type=Path, default=CACHE_TEST_JSON)
    p.add_argument("--supported_verbs_json", type=Path, default=DEFAULT_SUPPORTED_VERBS)
    p.add_argument("--judge_cfg", type=Path, default=DEFAULT_CFG)
    p.add_argument("--judge_ckpt", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--binary_leg_laterality_head_ckpt", type=Path, default=DEFAULT_BINARY_HEAD_CKPT)
    p.add_argument("--regression_leg_laterality_head_ckpt", type=Path, default=DEFAULT_REGRESSION_HEAD_CKPT)
    p.add_argument("--reg_leg_left_thr", type=float, default=0.20)
    p.add_argument("--reg_leg_right_thr", type=float, default=0.80)
    p.add_argument("--gen_roots", nargs="*", type=Path, default=DEFAULT_GEN_ROOTS)
    p.add_argument("--output_json", type=Path, default=DEFAULT_OUTPUT_JSON)
    p.add_argument("--output_csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    p.add_argument("--output_md", type=Path, default=DEFAULT_OUTPUT_MD)
    p.add_argument("--batch_size", type=int, default=96)
    p.add_argument("--max_events", type=int, default=0)
    p.add_argument("--only_model", type=str, default="", help="Optional model label, e.g. mb_s1, for smoke tests.")
    p.add_argument("--no_gt", action="store_true")
    return p.parse_args()


def main() -> None:
    """Run the command-line event-level evaluation entry point."""
    run_eval(parse_args())


if __name__ == "__main__":
    main()
