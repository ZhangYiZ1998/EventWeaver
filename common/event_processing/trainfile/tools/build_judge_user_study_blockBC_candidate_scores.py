#!/usr/bin/env python3
"""Score and select candidate motions for the Block B/C judge study.

The script reads a source-event JSON file, ground-truth motion12 arrays, and one
or more ``run_*/results_rotroot135.npz`` banks. It evaluates every available
candidate with the action judge, records six-part diagnostics, and recommends a
high/low pair per event and per verb.

Inputs:
    Source JSON with ``verbs.{verb}.events[]`` records; generated NPZ banks whose
    keys are event keys and values are float arrays ``[T, 135]``; a judge YAML
    config; and a judge checkpoint.
Outputs:
    A JSON file containing metadata, scored candidate records, recommended
    pairs, and verb-level fallback decisions. File paths in metadata are
    resolved absolute paths.

Example:
    python common/event_processing/trainfile/tools/build_judge_user_study_blockBC_candidate_scores.py \
        --source_events_json datasets/thesis/source_events.json \
        --gen_root outputs/model_a --judge_cfg datasets/configs/dis.yaml \
        --judge_ckpt datasets/checkpoints/actdis/stage2_joint/stage2_consolidated.ckpt \
        --output_json outputs/candidate_scores.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from common.part_assign import verb2parts
from common.rawdatautil import get_config
from models.action_judge import _compute_topk_k, mil_topk_pool_2d_masked
from newproj.data.traindis_utils import seg_to_crop_bounds
from newproj.trainfile.infer.judge_guidance_loader import _load_judge_for_guidance
from newproj.trainfile.tools.export_judge_user_study_blockA_media import _load_motion12, _resolve_motion_dirs


DEFAULT_SOURCE_EVENTS = Path("datasets/thesis/judge_user_study_blockBC_source_events_v2.json")
DEFAULT_OUTPUT = Path("datasets/thesis/judge_user_study_blockBC_candidate_scores_v1.json")
DEFAULT_CFG = Path("datasets/configs/dis.yaml")
DEFAULT_CKPT = Path("datasets/checkpoints/actdis/stage2_joint/stage2_consolidated.ckpt")
DEFAULT_GEN_ROOTS = [
    Path("MotionLab/experiments/rfmotion_seperate/custom138_text_baseline_2gpu/exports/mb_s1"),
    Path("MotionLab/experiments/rfmotion_seperate/custom138_text_stage1_integrated_lora_fromtextbaseline_2gpu/exports/mb_i1"),
    Path("MotionLab/experiments/rfmotion_seperate/custom138_text_stage2_separated_fromtb2best_epoch194_20260530_134403/exports/mb_s2"),
    Path("MotionLab/experiments/rfmotion_seperate/custom138_text_stage2_separated_froms1integratedbest_epoch24_20260602_233720/exports/mb_i2"),
]
PART6_NAMES = ["spine", "lhand", "rhand", "lleg", "rleg", "root"]


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def _pushd(path: Path):
    prev = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)


def _ensure_human3d_stats_env() -> None:
    """Set missing HumanML3D statistic paths relative to the repository.

    Existing environment variables are preserved. Missing variables are added
    to ``os.environ`` as absolute paths, allowing judge loading to be independent
    of the caller's current working directory.
    """
    base = (Path(__file__).resolve().parents[4] / "datasets" / "HumanML3D")
    defaults = {
        "NEWPROJ_HUMAN3D_MOTION12D_PATH": str((base / "single_motionnew").resolve()),
        "NEWPROJ_HUMAN3D_MEAN_PATH": str((base / "mean_new.npy").resolve()),
        "NEWPROJ_HUMAN3D_STD_PATH": str((base / "std_new.npy").resolve()),
    }
    for key, value in defaults.items():
        if not str(os.environ.get(key, "") or "").strip():
            os.environ[key] = value



def _refresh_judge_head_masks(judge) -> None:
    """Replace every judge head's active-part metadata from ``verb2parts``.

    The source mask has four semantic branches ``[spine, hands, legs, root]``.
    It is expanded to the judge's six outputs ``[spine, lhand, rhand, lleg,
    rleg, root]``; a missing verb activates all four source branches. This
    mutates each head's ``gpmask``, ``K``, selected IDs, and selected types.
    """
    part_type_full = [0, 1, 1, 2, 2, 3]
    for verb, head in judge.heads.items():
        mask4 = verb2parts[verb][:4] if verb in verb2parts else [True, True, True, True]
        gpmask = [0] * 6
        gpmask[0] = 1 if mask4[0] else 0
        gpmask[1:3] = [1, 1] if mask4[1] else [0, 0]
        gpmask[3:5] = [1, 1] if mask4[2] else [0, 0]
        gpmask[5] = 1 if mask4[3] else 0
        new_mask = torch.tensor(gpmask, dtype=torch.bool, device=head.gpmask.device)
        head.gpmask.data = new_mask
        head.K = int(new_mask.sum().item())
        head.selected_part_ids = torch.where(new_mask)[0].tolist()
        head.selected_types = [part_type_full[p] for p in head.selected_part_ids]


def _focused_mean_prob(out: Dict[str, torch.Tensor], head_mask: torch.Tensor, time_mask: torch.Tensor) -> float:
    """Average judge probabilities over valid times and active six-part heads.

    ``time_mask`` uses ``True`` for valid frames. ``head_mask`` uses ``True``
    for active judge parts. The denominator is clamped to 1, and the first batch
    item's scalar probability is returned on the host.
    """
    probs_map = out["probs_map"]
    valid = time_mask.to(device=probs_map.device, dtype=probs_map.dtype).unsqueeze(-1)
    part_mask = head_mask.view(1, 1, -1).to(device=probs_map.device, dtype=probs_map.dtype)
    denom = (valid * part_mask).sum(dim=(1, 2)).clamp_min(1.0)
    score_b = (probs_map * valid * part_mask).sum(dim=(1, 2)) / denom
    return float(score_b[0].detach().cpu().item())


def _score_event(judge, verb: str, motion12: np.ndarray, *, device: torch.device) -> Dict[str, Any]:
    """Compute action-judge scores for one complete candidate clip.

    Args:
        judge: Loaded action judge whose output provides ``logits_map``,
            ``probs_map``, ``pooled_logits``, and ``pooled_probs``.
        verb: Judge-head name for the event action.
        motion12: Float-compatible motion array of shape ``[T, >=22, >=12]``.
            All ``T`` stored frames are evaluated; no temporal crop is applied.
        device: Torch device used for inference.

    Returns:
        JSON-compatible mapping with integer ``T`` and ``active_parts``;
        top-k counts, logits, and probabilities for fixed ratios 0.10 and 0.05;
        and ``focused_mean_prob`` over valid frames and active parts. All time
        mask entries are ``True`` because the input is an unpadded clip.
    """
    motion = torch.from_numpy(motion12[:, :22, :12]).unsqueeze(0).to(device=device, dtype=torch.float32)
    T = int(motion.shape[1])
    time_mask = torch.ones((1, T), dtype=torch.bool, device=device)
    with torch.no_grad():
        out = judge(motion, act=[verb], time_mask=time_mask)
        logits_map = out["logits_map"]
        head = judge.heads[str(verb)]
        cfg010 = judge.cfg
        k010 = int(_compute_topk_k(T * int(judge.cfg.num_parts), cfg010))
        prob010 = float(out["pooled_probs"][0].detach().cpu().item())
        logit010 = float(out["pooled_logits"][0].detach().cpu().item())

        cfg005 = copy.deepcopy(judge.cfg)
        cfg005.topk_ratio = 0.05
        k005 = int(_compute_topk_k(T * int(judge.cfg.num_parts), cfg005))
        pooled_logit005 = mil_topk_pool_2d_masked(logits_map, time_mask=time_mask, cfg=cfg005)
        prob005 = float(torch.sigmoid(pooled_logit005)[0].detach().cpu().item())
        logit005 = float(pooled_logit005[0].detach().cpu().item())

        mean_prob = _focused_mean_prob(out, head.gpmask, time_mask)

    return {
        "T": T,
        "active_parts": int(head.gpmask.sum().item()),
        "topk_010_k": k010,
        "topk_010_prob": prob010,
        "topk_010_logit": logit010,
        "topk_005_k": k005,
        "topk_005_prob": prob005,
        "topk_005_logit": logit005,
        "focused_mean_prob": mean_prob,
    }


def _judge_part6_result(judge, verb: str, motion12: np.ndarray, *, device: torch.device) -> Dict[str, Any]:
    """Summarize per-part judge probabilities for one unpadded clip.

    Returns:
        JSON-compatible mapping with ``T``; mean and peak probability mappings
        keyed by ``spine``, ``lhand``, ``rhand``, ``lleg``, ``rleg``, and
        ``root``; and the maximum-probability part names for each reduction.
    """
    motion = torch.from_numpy(motion12[:, :22, :12]).unsqueeze(0).to(device=device, dtype=torch.float32)
    T = int(motion.shape[1])
    time_mask = torch.ones((1, T), dtype=torch.bool, device=device)
    with torch.no_grad():
        out = judge(motion, act=[verb], time_mask=time_mask)
    probs = out["probs_map"][0].detach().cpu()
    part6_mean = probs.mean(dim=0).tolist()
    part6_peak = probs.max(dim=0).values.tolist()
    part6_mean_named = {PART6_NAMES[i]: float(part6_mean[i]) for i in range(6)}
    part6_peak_named = {PART6_NAMES[i]: float(part6_peak[i]) for i in range(6)}

    def _argmax_name(d: Dict[str, float]) -> str:
        return max(d.items(), key=lambda kv: kv[1])[0]

    return {
        "T": T,
        "part6_mean_prob": part6_mean_named,
        "part6_peak_prob": part6_peak_named,
        "pred_part6_by_mean": _argmax_name(part6_mean_named),
        "pred_part6_by_peak": _argmax_name(part6_peak_named),
    }


def _part6_checks(c_target: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    """Compare a requested six-part target with mean/peak judge predictions.

    Args:
        c_target: Event target mapping; ``part6`` may name a hand or leg side.
        body: Output schema from :func:`_judge_part6_result`.

    Returns:
        Mapping containing target, two exact-match booleans, and signed
        target-minus-opposite-side margins for hand/leg targets. Margins remain
        ``None`` when the target has no paired side.
    """
    target = str((c_target or {}).get("part6") or "")
    pred_peak = str(body.get("pred_part6_by_peak") or "")
    pred_mean = str(body.get("pred_part6_by_mean") or "")
    out = {
        "target_part6": target or None,
        "part6_match_by_peak": bool(target and pred_peak == target),
        "part6_match_by_mean": bool(target and pred_mean == target),
        "side_margin_peak": None,
        "side_margin_mean": None,
    }
    if target == "lhand":
        out["side_margin_peak"] = float(body["part6_peak_prob"]["lhand"] - body["part6_peak_prob"]["rhand"])
        out["side_margin_mean"] = float(body["part6_mean_prob"]["lhand"] - body["part6_mean_prob"]["rhand"])
    elif target == "rhand":
        out["side_margin_peak"] = float(body["part6_peak_prob"]["rhand"] - body["part6_peak_prob"]["lhand"])
        out["side_margin_mean"] = float(body["part6_mean_prob"]["rhand"] - body["part6_mean_prob"]["lhand"])
    elif target == "lleg":
        out["side_margin_peak"] = float(body["part6_peak_prob"]["lleg"] - body["part6_peak_prob"]["rleg"])
        out["side_margin_mean"] = float(body["part6_mean_prob"]["lleg"] - body["part6_mean_prob"]["rleg"])
    elif target == "rleg":
        out["side_margin_peak"] = float(body["part6_peak_prob"]["rleg"] - body["part6_peak_prob"]["lleg"])
        out["side_margin_mean"] = float(body["part6_mean_prob"]["rleg"] - body["part6_mean_prob"]["lleg"])
    return out


def _rotroot135_to_motion12(arr: np.ndarray) -> np.ndarray:
    """Convert a rotroot135 candidate to the judge's motion12 layout.

    Args:
        arr: Float-compatible array of shape ``[T, 135]`` containing 22 joint
            rotation-6D vectors followed by root position in motion units.

    Returns:
        ``float32`` array of shape ``[T, 22, 12]``. Rotation 6D occupies
        channels 6:12; root position occupies joint 0 channels 0:3; forward
        root differences occupy channels 3:6, with the final stored velocity
        left at zero.

    Raises:
        ValueError: If ``arr`` is not two-dimensional with 135 features.
    """
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 135:
        raise ValueError(f"Expected [T,135], got {tuple(arr.shape)}")
    T = int(arr.shape[0])
    motion12 = np.zeros((T, 22, 12), dtype=np.float32)
    motion12[:, :, 6:12] = arr[:, : 22 * 6].reshape(T, 22, 6)
    # rotroot135 = 22*6 rot6d + 3 root_pos. Judge only reads 6:12, but
    # visualizers use root translation from joint-0 0:3, so preserve it here.
    root_pos = arr[:, 22 * 6 : 22 * 6 + 3]
    motion12[:, 0, 0:3] = root_pos
    if T > 1:
        root_vel = np.zeros_like(root_pos, dtype=np.float32)
        root_vel[:-1] = root_pos[1:] - root_pos[:-1]
        motion12[:, 0, 3:6] = root_vel
    return motion12


def _iter_run_npzs(gen_roots: Sequence[Path]) -> List[Dict[str, Any]]:
    """Enumerate generated candidate banks below model export roots.

    Returns:
        Records with ``root_label``, absolute ``root_path``, ``run_name``,
        absolute ``npz_path``, and ``candidate_id`` formatted as
        ``{root_label}/{run_name}``. Only ``run_*/results_rotroot135.npz`` files
        are included.

    Raises:
        FileNotFoundError: If any requested generation root is absent.
        RuntimeError: If no candidate bank is found.
    """
    runs: List[Dict[str, Any]] = []
    for root in gen_roots:
        root = root.resolve()
        if not root.exists():
            raise FileNotFoundError(root)
        root_label = root.name
        for run_dir in sorted(root.glob("run_*")):
            npz_path = run_dir / "results_rotroot135.npz"
            if not npz_path.exists():
                continue
            runs.append(
                {
                    "root_label": root_label,
                    "root_path": str(root),
                    "run_name": run_dir.name,
                    "npz_path": str(npz_path.resolve()),
                    "candidate_id": f"{root_label}/{run_dir.name}",
                }
            )
    if not runs:
        raise RuntimeError("No run_xx/results_rotroot135.npz files found under provided generation roots.")
    return runs


def _load_gt_motion12_for_event(ev: Dict[str, Any], motion_dirs: Sequence[Path]) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Load and context-crop the ground-truth motion for a source event.

    The source ``core_seg`` (or ``seg`` fallback) stores inclusive event bounds.
    ``seg_to_crop_bounds`` adds 20 context frames and returns ``[start, end)``
    crop bounds; consequently ``display_seg`` is end-exclusive while the
    preserved ``anchor_seg`` retains the stored-inclusive convention.

    Args:
        ev: Event record containing ``name``, ``key``, and a two-index
            ``core_seg`` or ``seg``.
        motion_dirs: Directories searched by the shared motion12 loader.

    Returns:
        ``(clip, metadata)`` where ``clip`` has shape ``[T_crop, 22, 12]`` and
        metadata includes source path, end-exclusive ``display_seg``, inclusive
        ``anchor_seg``, and original sequence length.

    Raises:
        ValueError: If neither segment field contains exactly two indices.
    """
    name = str(ev["name"])
    motion12_all, motion_path = _load_motion12(name, motion_dirs)
    seq_len = int(motion12_all.shape[0])
    anchor_seg = list(ev.get("core_seg") or ev.get("seg") or [])
    if len(anchor_seg) != 2:
        raise ValueError(f"Missing seg/core_seg for event: {ev.get('key')}")
    start, end = seg_to_crop_bounds(anchor_seg, seq_len, context_frames=20)
    clip = motion12_all[start:end].copy()
    meta = {
        "motion_source_path": motion_path,
        "display_seg": [int(start), int(end)],
        "anchor_seg": [int(anchor_seg[0]), int(anchor_seg[1])],
        "source_seq_len": seq_len,
    }
    return clip, meta


def _candidate_sort_key(rec: Dict[str, Any], score_field: str) -> Tuple[float, int, str]:
    score = float(rec["scores"].get(score_field, float("-inf")))
    gt_bias = 1 if str(rec.get("candidate_type")) == "gt" else 0
    return (score, gt_bias, str(rec.get("candidate_id", "")))


def _eligible_candidates(
    candidates: Sequence[Dict[str, Any]],
    *,
    allow_gt_in_pair: bool,
) -> List[Dict[str, Any]]:
    return [c for c in candidates if allow_gt_in_pair or str(c.get("candidate_type")) != "gt"]


def _select_pair(
    candidates: Sequence[Dict[str, Any]],
    *,
    score_field: str,
    allow_gt_in_pair: bool,
    min_gap: float,
    strategy: str = "high_vs_low_by_score",
) -> Dict[str, Any]:
    """Select the highest scorer and a distinct low-scoring candidate.

    The lowest eligible candidate meeting ``high_score - score >= min_gap`` is
    preferred. If none meets the requested gap, the lowest distinct candidate
    is used, so ``min_gap`` is a preference rather than an exclusion threshold.

    Returns:
        JSON-compatible pair record containing policy inputs, high/low IDs,
        types, scores, and the signed ``score_gap``.

    Raises:
        ValueError: If fewer than two candidates are eligible.
        RuntimeError: If no distinct pair can be formed.
    """
    eligible = _eligible_candidates(candidates, allow_gt_in_pair=allow_gt_in_pair)
    if len(eligible) < 2:
        raise ValueError("Need at least two eligible candidates to select a comparison pair.")
    ranked = sorted(eligible, key=lambda rec: _candidate_sort_key(rec, score_field), reverse=True)
    high = ranked[0]
    high_score = float(high["scores"][score_field])

    low = None
    for rec in sorted(eligible, key=lambda rec: _candidate_sort_key(rec, score_field)):
        if str(rec["candidate_id"]) == str(high["candidate_id"]):
            continue
        score = float(rec["scores"][score_field])
        if (high_score - score) >= float(min_gap):
            low = rec
            break
    if low is None:
        for rec in reversed(ranked):
            if str(rec["candidate_id"]) != str(high["candidate_id"]):
                low = rec
                break
    if low is None:
        raise RuntimeError("Failed to choose distinct high/low candidates.")

    return {
        "strategy": strategy,
        "score_field": score_field,
        "allow_gt_in_pair": bool(allow_gt_in_pair),
        "min_gap": float(min_gap),
        "high_candidate_id": str(high["candidate_id"]),
        "low_candidate_id": str(low["candidate_id"]),
        "high_score": float(high["scores"][score_field]),
        "low_score": float(low["scores"][score_field]),
        "score_gap": float(high["scores"][score_field] - low["scores"][score_field]),
        "high_candidate_type": str(high.get("candidate_type")),
        "low_candidate_type": str(low.get("candidate_type")),
    }


def _candidate_by_id(candidates: Sequence[Dict[str, Any]], candidate_id: str) -> Dict[str, Any]:
    for rec in candidates:
        if str(rec.get("candidate_id")) == str(candidate_id):
            return rec
    raise KeyError(candidate_id)


def _attach_pair_event_info(pair: Dict[str, Any], candidates: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    out = dict(pair)
    high = _candidate_by_id(candidates, out["high_candidate_id"])
    low = _candidate_by_id(candidates, out["low_candidate_id"])
    out["high_event_key"] = str(high.get("event_key"))
    out["low_event_key"] = str(low.get("event_key"))
    out["same_event_pair"] = bool(out["high_event_key"] == out["low_event_key"])
    return out


def _select_trial_pair_for_verb(
    events_out: Sequence[Dict[str, Any]],
    *,
    score_field: str,
    allow_gt_in_pair: bool,
    min_gap: float,
) -> Dict[str, Any]:
    """Choose one study pair for a verb using the frozen fallback order.

    Selection first uses the same-event pair with the largest sufficient gap,
    then a cross-event pair sharing ``c_target.part6``, and finally a cross-event
    same-verb pair. The final fallback disables C-side evaluation because its
    candidates need not share a six-part target.

    Returns:
        Pair schema from :func:`_select_pair`, extended with
        ``selection_level``, ``triggered_fallback``, ``c_enabled``, event keys,
        and ``c_target_part6``.
    """
    local_pairs: List[Dict[str, Any]] = []
    for ev in events_out:
        pair = dict(ev["recommended_pair"])
        pair["event_key"] = str(ev["key"])
        pair["event_local_text"] = str(ev.get("local_text", ""))
        pair["c_target_part6"] = str((ev.get("c_target") or {}).get("part6") or "")
        local_pairs.append(pair)

    same_event_ok = [p for p in local_pairs if float(p["score_gap"]) >= float(min_gap)]
    if same_event_ok:
        best = max(
            same_event_ok,
            key=lambda p: (
                float(p["score_gap"]),
                float(p["high_score"]),
                str(p["event_key"]),
            ),
        )
        out = dict(best)
        out["selection_level"] = "same_event"
        out["triggered_fallback"] = False
        out["c_enabled"] = bool(out.get("c_target_part6"))
        return out

    # First fallback: same verb + same target_part6 across events.
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for ev in events_out:
        part6 = str((ev.get("c_target") or {}).get("part6") or "")
        if not part6:
            continue
        grouped.setdefault(part6, [])
        grouped[part6].extend(ev["candidates"])

    best_cross_same_part = None
    for part6, pool in grouped.items():
        eligible = _eligible_candidates(pool, allow_gt_in_pair=allow_gt_in_pair)
        event_keys = {str(c.get("event_key")) for c in eligible}
        if len(eligible) < 2 or len(event_keys) < 2:
            continue
        pair = _select_pair(
            eligible,
            score_field=score_field,
            allow_gt_in_pair=allow_gt_in_pair,
            min_gap=min_gap,
            strategy="cross_event_same_part6",
        )
        pair = _attach_pair_event_info(pair, eligible)
        if pair["same_event_pair"]:
            continue
        pair["c_target_part6"] = part6
        if best_cross_same_part is None or (
            float(pair["score_gap"]),
            float(pair["high_score"]),
        ) > (
            float(best_cross_same_part["score_gap"]),
            float(best_cross_same_part["high_score"]),
        ):
            best_cross_same_part = pair

    if best_cross_same_part is not None:
        out = dict(best_cross_same_part)
        out["selection_level"] = "cross_event_same_part6"
        out["triggered_fallback"] = True
        out["c_enabled"] = True
        return out

    # Final fallback: same verb across events regardless of part target.
    verb_pool: List[Dict[str, Any]] = []
    for ev in events_out:
        verb_pool.extend(ev["candidates"])
    eligible = _eligible_candidates(verb_pool, allow_gt_in_pair=allow_gt_in_pair)
    event_keys = {str(c.get("event_key")) for c in eligible}
    if len(eligible) < 2:
        raise ValueError("Need at least two eligible candidates at verb level.")
    pair = _select_pair(
        eligible,
        score_field=score_field,
        allow_gt_in_pair=allow_gt_in_pair,
        min_gap=min_gap,
        strategy="cross_event_same_verb",
    )
    pair = _attach_pair_event_info(pair, eligible)
    if len(event_keys) >= 2 and pair["same_event_pair"]:
        # Force cross-event if possible by choosing best high from one event and lowest from another.
        ranked = sorted(eligible, key=lambda rec: _candidate_sort_key(rec, score_field), reverse=True)
        forced = None
        for hi in ranked:
            for lo in reversed(ranked):
                if str(hi.get("candidate_id")) == str(lo.get("candidate_id")):
                    continue
                if str(hi.get("event_key")) == str(lo.get("event_key")):
                    continue
                forced = {
                    "strategy": "cross_event_same_verb",
                    "score_field": score_field,
                    "allow_gt_in_pair": bool(allow_gt_in_pair),
                    "min_gap": float(min_gap),
                    "high_candidate_id": str(hi["candidate_id"]),
                    "low_candidate_id": str(lo["candidate_id"]),
                    "high_score": float(hi["scores"][score_field]),
                    "low_score": float(lo["scores"][score_field]),
                    "score_gap": float(hi["scores"][score_field] - lo["scores"][score_field]),
                    "high_candidate_type": str(hi.get("candidate_type")),
                    "low_candidate_type": str(lo.get("candidate_type")),
                }
                break
            if forced is not None:
                break
        if forced is not None:
            pair = _attach_pair_event_info(forced, eligible)
    pair["selection_level"] = "cross_event_same_verb"
    pair["triggered_fallback"] = True
    pair["c_enabled"] = False
    pair["c_target_part6"] = None
    return pair


def build_candidate_scores(
    *,
    source_events_json: Path,
    output_json: Path,
    gen_roots: Sequence[Path],
    judge_cfg: Path,
    judge_ckpt: Path,
    score_field: str,
    allow_gt_in_pair: bool,
    min_gap: float,
    only_verb: str = "",
    only_event_key: str = "",
) -> None:
    """Build the complete scored-candidate JSON artifact.

    Args:
        source_events_json: Input JSON with top-level ``metadata`` and ``verbs``;
            each verb record contains ``events`` with event ``key``, motion
            ``name``, and inclusive ``core_seg`` or ``seg``.
        output_json: Destination JSON path. Parent directories are created.
        gen_roots: Export roots containing ``run_*/results_rotroot135.npz``.
        judge_cfg: Judge YAML configuration path.
        judge_ckpt: Judge checkpoint path.
        score_field: Candidate ranking field: ``topk_010_prob``,
            ``topk_005_prob``, or ``focused_mean_prob``.
        allow_gt_in_pair: Whether the ground-truth candidate is eligible for a
            recommended high/low pair.
        min_gap: Preferred minimum probability gap before fallback selection.
        only_verb: Optional exact verb filter; an empty string selects all.
        only_event_key: Optional exact event-key filter within selected verbs.

    Returns:
        ``None``. Writes UTF-8 JSON with top-level ``metadata`` and ``verbs``.
        Each event preserves its source fields and adds ``candidate_pool_summary``,
        ``candidates``, ``recommended_pair``, and ``same_event_gap_sufficient``.
        Candidate records contain identity/provenance, length, a ``scores``
        schema from :func:`_score_event`, and optional ``judge_part6`` and
        ``judge_part6_checks`` schemas. Each verb adds
        ``recommended_trial_pair``.

    Notes:
        This function sets missing HumanML3D environment variables, temporarily
        changes the working directory while loading the judge, loads model
        weights, may use CUDA, prints progress, and overwrites ``output_json``.
    """
    source_events_json = source_events_json.resolve()
    output_json = output_json.resolve()
    judge_cfg = judge_cfg.resolve()
    judge_ckpt = judge_ckpt.resolve()

    payload = _load_json(source_events_json)
    gen_roots = [Path(x).resolve() for x in gen_roots]
    run_specs = _iter_run_npzs(gen_roots)
    motion_dirs = _resolve_motion_dirs()
    _ensure_human3d_stats_env()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets_root = Path(__file__).resolve().parents[4] / "datasets"
    with _pushd(datasets_root):
        judge = _load_judge_for_guidance(
            device=device,
            judge_cfg_path=str(judge_cfg),
            judge_ckpt_path=str(judge_ckpt),
        )
    _refresh_judge_head_masks(judge)
    output: Dict[str, Any] = {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "study_version": "blockBC_candidate_scores_v1",
            "source_events_json": str(source_events_json),
            "judge_cfg": str(judge_cfg),
            "judge_ckpt": str(judge_ckpt),
            "generation_roots": [str(p) for p in gen_roots],
            "num_runs": len(run_specs),
            "pair_selection_policy": (
                "For each source event, score GT plus all run_xx candidates. "
                "First try a same-event high-vs-low pair. If its score gap is below min_gap, "
                "fall back to cross-event selection within the same verb; for C-capable verbs, "
                "prefer cross-event pairs that preserve the same target part6. "
                "C-related part6 diagnostics are stored for all candidates."
            ),
            "score_field": score_field,
            "allow_gt_in_pair": bool(allow_gt_in_pair),
            "min_gap": float(min_gap),
            "num_verbs": int(payload.get("metadata", {}).get("num_verbs", len(payload.get("verbs", {})))),
            "only_verb": str(only_verb or ""),
            "only_event_key": str(only_event_key or ""),
        },
        "verbs": {},
    }

    verb_items = list(payload["verbs"].items())
    if str(only_verb).strip():
        verb_items = [(v, info) for v, info in verb_items if v == str(only_verb).strip()]
    if not verb_items:
        raise ValueError(f"No verbs matched only_verb={only_verb!r}")

    for verb_idx, (verb, info) in enumerate(verb_items, start=1):
        print(f"[bc-cands] verb {verb_idx}/{len(payload['verbs'])}: {verb} ({len(info['events'])} events)", flush=True)
        events_out: List[Dict[str, Any]] = []
        events_iter = list(info["events"])
        if str(only_event_key).strip():
            events_iter = [ev for ev in events_iter if str(ev.get("key")) == str(only_event_key).strip()]
        if not events_iter:
            continue
        for ev_idx, ev in enumerate(events_iter, start=1):
            key = str(ev["key"])
            print(f"  [event] {verb} #{ev_idx}: {key}", flush=True)
            candidates: List[Dict[str, Any]] = []

            gt_motion12, gt_meta = _load_gt_motion12_for_event(ev, motion_dirs)
            gt_scores = _score_event(judge, verb, gt_motion12, device=device)
            gt_rec: Dict[str, Any] = {
                "candidate_id": "gt",
                "candidate_type": "gt",
                "source_label": "gt",
                "root_label": "gt",
                "run_name": None,
                "npz_path": None,
                "event_key": key,
                "scores": gt_scores,
                "display_seg": gt_meta["display_seg"],
                "anchor_seg": gt_meta["anchor_seg"],
                "motion_source_path": gt_meta["motion_source_path"],
                "length_T": int(gt_motion12.shape[0]),
            }
            if ev.get("c_target"):
                body = _judge_part6_result(judge, verb, gt_motion12, device=device)
                gt_rec["judge_part6"] = body
                gt_rec["judge_part6_checks"] = _part6_checks(dict(ev.get("c_target") or {}), body)
            candidates.append(gt_rec)

            for run in run_specs:
                with np.load(run["npz_path"], allow_pickle=False) as bank:
                    if key not in bank.files:
                        continue
                    arr135 = np.asarray(bank[key], dtype=np.float32)
                motion12 = _rotroot135_to_motion12(arr135)
                scores = _score_event(judge, verb, motion12, device=device)
                rec: Dict[str, Any] = {
                    "candidate_id": str(run["candidate_id"]),
                    "candidate_type": "generated",
                    "source_label": str(run["candidate_id"]),
                    "root_label": str(run["root_label"]),
                    "run_name": str(run["run_name"]),
                    "npz_path": str(run["npz_path"]),
                    "event_key": key,
                    "scores": scores,
                    "length_T": int(motion12.shape[0]),
                }
                if ev.get("c_target"):
                    body = _judge_part6_result(judge, verb, motion12, device=device)
                    rec["judge_part6"] = body
                    rec["judge_part6_checks"] = _part6_checks(dict(ev.get("c_target") or {}), body)
                candidates.append(rec)

            if len(candidates) < 2:
                raise RuntimeError(f"Event {key} has fewer than two candidates after scanning generation runs.")

            candidates_sorted = sorted(candidates, key=lambda rec: _candidate_sort_key(rec, score_field), reverse=True)
            pair = _select_pair(
                candidates_sorted,
                score_field=score_field,
                allow_gt_in_pair=allow_gt_in_pair,
                min_gap=min_gap,
                strategy="same_event_high_vs_low",
            )
            event_out = dict(ev)
            event_out["candidate_pool_summary"] = {
                "num_candidates_total": len(candidates_sorted),
                "num_generated": sum(1 for c in candidates_sorted if c["candidate_type"] == "generated"),
                "includes_gt": True,
            }
            event_out["candidates"] = candidates_sorted
            event_out["recommended_pair"] = pair
            event_out["same_event_gap_sufficient"] = bool(float(pair["score_gap"]) >= float(min_gap))
            events_out.append(event_out)
            print(
                f"    -> pool={len(candidates_sorted)} high={pair['high_candidate_id']} low={pair['low_candidate_id']} gap={pair['score_gap']:.4f}",
                flush=True,
            )

        verb_trial = _select_trial_pair_for_verb(
            events_out,
            score_field=score_field,
            allow_gt_in_pair=allow_gt_in_pair,
            min_gap=min_gap,
        )
        output["verbs"][verb] = {
            "selected_count": int(info.get("selected_count", len(events_out))),
            "c_focus_verb": bool(info.get("c_focus_verb", False)),
            "selected_c_count": int(info.get("selected_c_count", 0)),
            "events": events_out,
            "recommended_trial_pair": verb_trial,
        }
        print(
            f"  [trial] level={verb_trial['selection_level']} high={verb_trial['high_candidate_id']} "
            f"low={verb_trial['low_candidate_id']} gap={verb_trial['score_gap']:.4f} c_enabled={verb_trial['c_enabled']}",
            flush=True,
        )

    level_counts: Dict[str, int] = {}
    for info in output["verbs"].values():
        level = str((info.get("recommended_trial_pair") or {}).get("selection_level") or "")
        if not level:
            continue
        level_counts[level] = level_counts.get(level, 0) + 1
    output["metadata"]["trial_selection_level_counts"] = level_counts
    output["metadata"]["num_trial_fallbacks"] = int(
        sum(1 for info in output["verbs"].values() if bool((info.get("recommended_trial_pair") or {}).get("triggered_fallback")))
    )

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[bc-cands] wrote: {output_json}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score GT plus all generated candidates for each BC source event and recommend a comparison pair."
    )
    parser.add_argument("--source_events_json", type=Path, default=DEFAULT_SOURCE_EVENTS)
    parser.add_argument("--output_json", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--gen_root", type=Path, action="append", default=[])
    parser.add_argument("--judge_cfg", type=Path, default=DEFAULT_CFG)
    parser.add_argument("--judge_ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument(
        "--score_field",
        type=str,
        default="topk_010_prob",
        choices=["topk_010_prob", "topk_005_prob", "focused_mean_prob"],
        help="Primary score used to rank candidates and pick the recommended high/low pair.",
    )
    parser.add_argument(
        "--allow_gt_in_pair",
        action="store_true",
        help="Allow GT to be selected as one of the recommended front-end comparison candidates.",
    )
    parser.add_argument(
        "--min_gap",
        type=float,
        default=0.2,
        help="Preferred minimum score gap between recommended high and low. Falls back to farthest-apart pair if unmet.",
    )
    parser.add_argument("--only_verb", type=str, default="", help="Optional: only process one verb.")
    parser.add_argument("--only_event_key", type=str, default="", help="Optional: only process one specific event_key.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gen_roots = list(args.gen_root) if args.gen_root else list(DEFAULT_GEN_ROOTS)
    build_candidate_scores(
        source_events_json=args.source_events_json,
        output_json=args.output_json,
        gen_roots=gen_roots,
        judge_cfg=args.judge_cfg,
        judge_ckpt=args.judge_ckpt,
        score_field=args.score_field,
        allow_gt_in_pair=bool(args.allow_gt_in_pair),
        min_gap=float(args.min_gap),
        only_verb=str(args.only_verb or ""),
        only_event_key=str(args.only_event_key or ""),
    )


if __name__ == "__main__":
    main()
