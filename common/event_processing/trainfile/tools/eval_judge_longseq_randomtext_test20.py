#!/usr/bin/env python3
"""Evaluate localized judge A/P/J on generated long-sequence NPZ runs.

The clean-supported protocol parses configured verbs from each caption, runs
judge localization again on the evaluated motion, and aligns repeated verbs by
occurrence order. Generated values are float32 ``rotroot135[T,135]`` arrays
(rot6d 0:132, root position 132:135), converted to float32
``Motion12[T,22,12]`` on the raw 30-fps timeline. A is localized
``topk_010_prob``; P follows the current mask6 part rule; J is averaged as
A*P per eligible event. Missing windows contribute zero to A and eligible J.

Inputs: One or more NPZ banks matched by ``--npz_glob``, adjacent JSON/JSONL
    text sidecars, judge/laterality checkpoints, and a supported-verb JSON.
Outputs: JSON with ``metadata``, cross-run ``summary``, and per-run metrics;
    optional per-sample/event records are nested under each run. CSV flattens
    overall, group, and diagnostic-method summary statistics.

Example:
    python common/event_processing/trainfile/tools/eval_judge_longseq_randomtext_test20.py \
        --npz_glob 'exports/run*.npz' --expected_runs 10 \
        --output_json longseq.json --output_csv longseq.csv
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))


DEFAULT_CFG = Path("datasets/configs/dis.yaml")
DEFAULT_CKPT = Path("datasets/checkpoints/actdis/stage2_joint/stage2_consolidated.ckpt")
PART6_NAMES = ["spine", "lhand", "rhand", "lleg", "rleg", "root"]
DEFAULT_NPZ_GLOB = Path(
    "MotionLab/experiments/rfmotion_seperate/debug--custom138_text_fullseq_randsample_2gpu/"
    "eval_exports/test_epoch=844_rootv3_run*.npz"
)
DEFAULT_OUTPUT = Path("datasets/thesis/judge_longseq_randomtext_test20_eval_v1.json")
DEFAULT_CSV = Path("datasets/thesis/judge_longseq_randomtext_test20_eval_v1.csv")
DEFAULT_SUPPORTED_VERBS = Path("datasets/newproj/configs/longtext_event_normalizer/supported_verbs_v1.json")
DEFAULT_BINARY_HEAD_CKPT = Path("datasets/checkpoints/actdis/leg_laterality_head_v1/leg_laterality_heads.pt")
DEFAULT_REGRESSION_HEAD_CKPT = Path("datasets/checkpoints/actdis/leg_laterality_regression_head_v1_group_eventkey/single_leg_head.pt")
OFFICIAL_LEG_VERBS = {"hop", "jump", "kick"}
TRAINDIS5_EXTRACTION_DEFAULTS = None


def _load_runtime_helpers() -> None:
    """Install heavy parser, judge, conversion, and localization dependencies.

    The lazy import keeps CLI help lightweight. It also replaces compatibility
    constants with the authoritative implementations, including mask6 order
    ``[spine, lhand, rhand, lleg, rleg, root]`` and current official leg verbs.

    Returns:
        None. Populates this module's dependency globals.
    """
    # Keep heavy judge/model imports lazy so --help and Slurm argument startup stay quick.
    global extract_action_segments_from_motion
    global parse_motion_text_events
    global _load_judge_for_guidance
    global _ensure_human3d_stats_env
    global _judge_part6_result
    global _part6_checks
    global _refresh_judge_head_masks
    global _rotroot135_to_motion12
    global _score_event
    global _extended_target_from_local_text
    global _passes_limb_verb_filter
    global _target_part_compatible_with_verb
    global HAND_VERB_WHITELIST
    global HAND_VERB_BLACKLIST
    global LEG_VERB_WHITELIST
    global select_high_confidence_events_from_lines
    global load_traindis_dict
    global resolve_traindis_path
    global seg_to_crop_bounds
    global TRAINDIS5_EXTRACTION_DEFAULTS
    global OfficialLegLateralityStandard
    global DEFAULT_BINARY_HEAD_CKPT
    global DEFAULT_REGRESSION_HEAD_CKPT
    global OFFICIAL_LEG_VERBS

    from newproj.data.motion_event_parser import parse_motion_text_events as _parse_events
    from common.action_segment_extract import extract_action_segments_from_motion as _extract_segments
    from newproj.data.traindis_utils import (
        load_traindis_dict as _load_traindis_dict,
        resolve_traindis_path as _resolve_traindis_path,
        seg_to_crop_bounds as _seg_to_crop_bounds,
        TRAINDIS5_EXTRACTION_DEFAULTS as _traindis5_defaults,
    )
    from newproj.trainfile.infer.judge_guidance_loader import _load_judge_for_guidance as _load_judge
    from newproj.data.motion_event_cache import (
        select_high_confidence_events_from_lines as _select_high_confidence_events_from_lines,
    )
    from newproj.trainfile.tools.build_judge_user_study_blockBC_candidate_scores import (
        _ensure_human3d_stats_env as _ensure_stats,
        _judge_part6_result as _part6_result,
        _part6_checks as _checks,
        _refresh_judge_head_masks as _refresh_masks,
        _rotroot135_to_motion12 as _to_motion12,
        _score_event as _score,
    )
    from newproj.trainfile.tools.export_judge_partmatch_fulltest_events import (
        HAND_VERB_BLACKLIST as _hand_verb_blacklist,
        HAND_VERB_WHITELIST as _hand_verb_whitelist,
        LEG_VERB_WHITELIST as _leg_verb_whitelist,
        _extended_target_from_local_text as _target_from_text,
        _passes_limb_verb_filter as _passes_filter,
        _target_part_compatible_with_verb as _compatible,
    )
    from newproj.trainfile.tools.leg_laterality_official_standard import (
        DEFAULT_BINARY_HEAD_CKPT as _default_binary_head_ckpt,
        DEFAULT_REGRESSION_HEAD_CKPT as _default_regression_head_ckpt,
        OFFICIAL_LEG_VERBS as _official_leg_verbs,
        OfficialLegLateralityStandard as _official_leg_standard,
    )

    parse_motion_text_events = _parse_events
    extract_action_segments_from_motion = _extract_segments
    load_traindis_dict = _load_traindis_dict
    resolve_traindis_path = _resolve_traindis_path
    seg_to_crop_bounds = _seg_to_crop_bounds
    TRAINDIS5_EXTRACTION_DEFAULTS = dict(_traindis5_defaults)
    _load_judge_for_guidance = _load_judge
    select_high_confidence_events_from_lines = _select_high_confidence_events_from_lines
    _ensure_human3d_stats_env = _ensure_stats
    _judge_part6_result = _part6_result
    _part6_checks = _checks
    _refresh_judge_head_masks = _refresh_masks
    _rotroot135_to_motion12 = _to_motion12
    _score_event = _score
    _extended_target_from_local_text = _target_from_text
    _passes_limb_verb_filter = _passes_filter
    _target_part_compatible_with_verb = _compatible
    HAND_VERB_WHITELIST = _hand_verb_whitelist
    HAND_VERB_BLACKLIST = _hand_verb_blacklist
    LEG_VERB_WHITELIST = _leg_verb_whitelist
    OfficialLegLateralityStandard = _official_leg_standard
    DEFAULT_BINARY_HEAD_CKPT = _default_binary_head_ckpt
    DEFAULT_REGRESSION_HEAD_CKPT = _default_regression_head_ckpt
    OFFICIAL_LEG_VERBS = set(_official_leg_verbs)


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl_samples(path: Path) -> Dict[str, Dict[str, Any]]:
    samples: Dict[str, Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            name = str(rec.get("name") or rec.get("key") or "").strip()
            text = str(rec.get("text") or rec.get("caption") or "").strip()
            if not name:
                continue
            key = name if "::" in name else f"{name}::txt00"
            samples[key] = {"key": key, "name": name.split("::", 1)[0], "text": text, "source_line_idx": idx}
    return samples


def _resolve_sidecar_path(npz_path: Path) -> Path:
    candidates = [
        npz_path.with_suffix(".json"),
        npz_path.with_name(f"{npz_path.stem}_filtered.jsonl"),
        npz_path.with_name(f"{npz_path.stem}_input.jsonl"),
    ]
    # The chain baseline has run1 without an input sidecar but with filtered.
    if npz_path.stem.startswith("test_chain_run"):
        run_id = npz_path.stem.replace("test_chain_run", "")
        candidates.extend(
            [
                npz_path.with_name(f"test_chain_run{run_id}_filtered.jsonl"),
                npz_path.with_name(f"test_chain_run{run_id}_input.jsonl"),
            ]
        )
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Missing text sidecar for {npz_path}; tried {[str(x) for x in candidates]}")


def _load_sidecar_samples(sidecar_path: Path) -> Dict[str, Dict[str, Any]]:
    """Load sample text metadata from an adjacent JSON or JSONL sidecar.

    Args:
        sidecar_path: JSONL records with name/key and text/caption, or JSON with
            ``samples`` represented as a mapping or list.

    Returns:
        Mapping keyed by normalized ``<sample>::txt00``-style IDs. Malformed or
        unsupported ``samples`` payloads yield an empty mapping.
    """
    if sidecar_path.suffix == ".jsonl":
        return _load_jsonl_samples(sidecar_path)
    payload = _load_json(sidecar_path)
    samples = payload.get("samples") or {}
    if isinstance(samples, dict):
        return {str(k): dict(v or {}) for k, v in samples.items()}
    if isinstance(samples, list):
        out = {}
        for rec in samples:
            if not isinstance(rec, dict):
                continue
            key = str(rec.get("key") or rec.get("name") or "").strip()
            if key and "::" not in key:
                key = f"{key}::txt00"
            if key:
                out[key] = dict(rec)
        return out
    return {}


def _is_motion_array(arr: np.ndarray) -> bool:
    return arr.ndim == 2 and int(arr.shape[1]) == 135


def _decode_npz_text(bank, key: str) -> str:
    text_key = f"{_normalize_sample_name(key)}::text"
    if text_key not in bank.files:
        return ""
    arr = np.asarray(bank[text_key])
    if arr.dtype == np.uint8:
        try:
            return bytes(arr.tolist()).decode("utf-8").strip()
        except Exception:
            return ""
    try:
        return str(arr.tolist()).strip()
    except Exception:
        return ""


def _rate(num: float, den: float) -> float:
    return float(num) / float(den) if den else 0.0


def _mean(xs: Iterable[float]) -> float:
    vals = [float(x) for x in xs]
    return float(sum(vals) / len(vals)) if vals else 0.0


def _std(xs: Iterable[float]) -> float:
    vals = [float(x) for x in xs]
    if len(vals) <= 1:
        return 0.0
    mu = _mean(vals)
    return float(math.sqrt(sum((x - mu) ** 2 for x in vals) / (len(vals) - 1)))


def _group_name(target_key: str) -> str:
    if target_key in {"lhand", "rhand"}:
        return "single_hand"
    if target_key in {"lleg", "rleg"}:
        return "single_leg"
    if target_key == "both_hands":
        return "both_hands"
    if target_key == "both_legs":
        return "both_legs"
    return "other"


def _target_for_event(verb: str, local_text: str) -> Optional[Dict[str, Any]]:
    """Resolve and filter one event's eligible P target.

    Args:
        verb: Supported judge verb for the event.
        local_text: Event-local caption searched for side/bilateral phrases.

    Returns:
        A target dictionary containing ``target_key``, ``target_parts``, and
        group (single/both hand/leg), or ``None`` when parsing is ambiguous,
        incompatible with the verb's part family, or rejected by limb filters.
    """
    target = _extended_target_from_local_text(local_text)
    if not target:
        return None
    target_key = str(target.get("target_key") or "")
    if not target_key:
        return None
    if not _target_part_compatible_with_verb(verb, target_key):
        return None
    row = {"verb": verb, "target_key": target_key}
    if not _passes_limb_verb_filter(row):
        return None
    out = dict(target)
    out["target_key"] = target_key
    out["group"] = _group_name(target_key)
    return out


def _bilateral_part_match(
    target_parts: List[str],
    body: Dict[str, Any],
    *,
    strict_bilateral_peak_min: float,
) -> Tuple[int, Dict[str, float]]:
    """Compute bilateral strict-peak P and its diagnostics.

    Both requested peaks must be at least ``strict_bilateral_peak_min`` (0.30
    in the official protocol), and their minimum must exceed every non-target
    mask6 peak.

    Args:
        target_parts: Exactly the requested left/right hand or leg names.
        body: Judge result with ``part6_peak_prob`` and ``part6_mean_prob`` in
            order ``[spine, lhand, rhand, lleg, rleg, root]``.
        strict_bilateral_peak_min: Absolute minimum for each target peak.

    Returns:
        ``(P, diagnostics)`` where P is 0 or 1 and diagnostics contains target
        minima, maximum competing peak, and a linear dominance reference.
    """
    peak_probs = dict(body.get("part6_peak_prob") or {})
    mean_probs = dict(body.get("part6_mean_prob") or {})
    target_peak_vals = [float(peak_probs.get(p, 0.0)) for p in target_parts]
    target_mean_vals = [float(mean_probs.get(p, 0.0)) for p in target_parts]
    other_parts = [p for p in PART6_NAMES if p not in set(target_parts)]
    other_peak_max = max((float(peak_probs.get(p, 0.0)) for p in other_parts), default=0.0)
    pair_peak_min = min(target_peak_vals) if target_peak_vals else 0.0
    pair_mean_min = min(target_mean_vals) if target_mean_vals else 0.0
    pairdom_peak_linear = max(0.0, min(1.0, ((pair_peak_min - other_peak_max) + 1.0) / 2.0))
    match = bool(pair_peak_min >= float(strict_bilateral_peak_min) and pair_peak_min > other_peak_max)
    return int(match), {
        "pair_peak_min": float(pair_peak_min),
        "pair_mean_min": float(pair_mean_min),
        "other_peak_max": float(other_peak_max),
        "pairdom_peak_linear": float(pairdom_peak_linear),
    }


def _single_leg_hybrid(
    target_key: str,
    body: Dict[str, Any],
    checks: Dict[str, Any],
    *,
    leg_presence_weight: float,
    leg_hybrid_match_threshold: float,
) -> Tuple[int, Dict[str, float]]:
    """Compute the legacy single-leg peak hybrid and binary diagnostic.

    Target-versus-non-leg presence and target-versus-opposite-leg side margins
    are mapped to [0,1], then blended by ``leg_presence_weight``. This result is
    exported for comparison only and is not current official single-leg P.

    Args:
        target_key: ``lleg`` or ``rleg``.
        body: Judge mask6 score record.
        checks: Single-side judge comparisons; retained for schema symmetry.
        leg_presence_weight: Weight of target-versus-non-leg presence.
        leg_hybrid_match_threshold: Binary diagnostic cutoff.

    Returns:
        ``(match, diagnostics)`` with a 0/1 match and component scores.
    """
    peak_probs = dict(body.get("part6_peak_prob") or {})
    target_peak = float(peak_probs.get(target_key, 0.0))
    opposite = "rleg" if target_key == "lleg" else "lleg"
    opposite_peak = float(peak_probs.get(opposite, 0.0))
    non_leg_peak_max = max(
        float(peak_probs.get("lhand", 0.0)),
        float(peak_probs.get("rhand", 0.0)),
        float(peak_probs.get("spine", 0.0)),
        float(peak_probs.get("root", 0.0)),
    )
    presence = max(0.0, min(1.0, ((target_peak - non_leg_peak_max) + 1.0) / 2.0))
    side = max(0.0, min(1.0, ((target_peak - opposite_peak) + 1.0) / 2.0))
    hybrid = float(leg_presence_weight) * presence + (1.0 - float(leg_presence_weight)) * side
    return int(hybrid >= float(leg_hybrid_match_threshold)), {
        "target_peak": float(target_peak),
        "opposite_peak": float(opposite_peak),
        "non_leg_peak_max": float(non_leg_peak_max),
        "presence_peak_linear": float(presence),
        "side_peak_linear": float(side),
        "hybrid_peak": float(hybrid),
    }


def _part_match_binary(
    target: Dict[str, Any],
    body: Dict[str, Any],
    *,
    strict_side_margin_peak: float,
    strict_bilateral_peak_min: float,
    leg_presence_weight: float,
    leg_hybrid_match_threshold: float,
) -> Tuple[int, Dict[str, Any]]:
    """Apply the legacy mask6-only part decision for one target.

    Bilateral targets use strict peak dominance, hands use mean argmax, and
    single legs use the historical hybrid. The official evaluator replaces the
    single-leg branch through :func:`_part_match_for_event_clip`.

    Args:
        target: Parsed target metadata.
        body: Judge mask6 probabilities.
        strict_side_margin_peak: Strict-side diagnostic margin.
        strict_bilateral_peak_min: Bilateral target peak minimum.
        leg_presence_weight: Legacy hybrid presence weight.
        leg_hybrid_match_threshold: Legacy hybrid cutoff.

    Returns:
        Binary match and rule-specific diagnostics.
    """
    target_key = str(target.get("target_key") or "")
    group = _group_name(target_key)
    if group in {"both_hands", "both_legs"}:
        p, extra = _bilateral_part_match(
            [str(x) for x in target.get("target_parts", [])],
            body,
            strict_bilateral_peak_min=strict_bilateral_peak_min,
        )
        return p, {"rule": "bilateral_strict_peak", **extra}

    c_target = {"part6": target_key}
    checks = _part6_checks(c_target, body)
    if group == "single_leg":
        p, extra = _single_leg_hybrid(
            target_key,
            body,
            checks,
            leg_presence_weight=leg_presence_weight,
            leg_hybrid_match_threshold=leg_hybrid_match_threshold,
        )
        return p, {"rule": "single_leg_hybrid_peak", "checks": checks, **extra}

    if group == "single_hand":
        return int(bool(checks.get("part6_match_by_mean"))), {"rule": "single_hand_loose_mean", "checks": checks}

    strict_peak = bool(checks.get("part6_match_by_peak")) and float(checks.get("side_margin_peak") or 0.0) >= float(strict_side_margin_peak)
    return int(strict_peak), {"rule": "strict_peak", "checks": checks}


def _part_match_all_methods(
    target: Dict[str, Any],
    body: Dict[str, Any],
    *,
    strict_side_margin_peak: float,
    strict_bilateral_peak_min: float,
    leg_presence_weight: float,
    leg_hybrid_match_threshold: float,
) -> Dict[str, Dict[str, Any]]:
    """Compute all applicable mask6 diagnostic P methods for one target.

    Args:
        target: Parsed target metadata.
        body: Judge mask6 probabilities.
        strict_side_margin_peak: Required peak margin for strict-side output.
        strict_bilateral_peak_min: Bilateral target peak minimum.
        leg_presence_weight: Legacy hybrid presence weight.
        leg_hybrid_match_threshold: Legacy hybrid cutoff.

    Returns:
        Mapping from method name to a record containing ``match``, ``group``,
        rule name, and method diagnostics. Official regression laterality is
        appended by the higher-level event-clip function when applicable.
    """
    target_key = str(target.get("target_key") or "")
    group = _group_name(target_key)

    if group in {"both_hands", "both_legs"}:
        match, extra = _bilateral_part_match(
            [str(x) for x in target.get("target_parts", [])],
            body,
            strict_bilateral_peak_min=strict_bilateral_peak_min,
        )
        return {
            "strict_peak": {
                "match": int(match),
                "group": group,
                "rule": "bilateral_strict_peak",
                **extra,
            }
        }

    checks = _part6_checks({"part6": target_key}, body)
    loose_peak = int(bool(checks.get("part6_match_by_peak")))
    loose_mean = int(bool(checks.get("part6_match_by_mean")))
    strict_peak = int(loose_peak and float(checks.get("side_margin_peak") or 0.0) >= float(strict_side_margin_peak))

    out: Dict[str, Dict[str, Any]] = {
        "loose_peak": {"match": loose_peak, "group": group, "rule": f"{group}_loose_peak", "checks": checks},
        "loose_mean": {"match": loose_mean, "group": group, "rule": f"{group}_loose_mean", "checks": checks},
        "strict_peak": {"match": strict_peak, "group": group, "rule": f"{group}_strict_peak", "checks": checks},
    }
    if group == "single_leg":
        hybrid_match, extra = _single_leg_hybrid(
            target_key,
            body,
            checks,
            leg_presence_weight=leg_presence_weight,
            leg_hybrid_match_threshold=leg_hybrid_match_threshold,
        )
        out["hybrid_peak"] = {
            "match": int(hybrid_match),
            "group": group,
            "rule": "single_leg_hybrid_peak",
            "checks": checks,
            **extra,
        }
    return out


def _part_match_for_event_clip(
    *,
    target: Dict[str, Any],
    body: Dict[str, Any],
    motion12: np.ndarray,
    verb: str,
    official_leg_standard,
    strict_side_margin_peak: float,
    strict_bilateral_peak_min: float,
    leg_presence_weight: float,
    leg_hybrid_match_threshold: float,
) -> Tuple[int, Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Return the official P plus diagnostic methods for one event clip.

    Long-text eval first parses/extracts an event window, then applies the same
    event-level P rule here. Legacy loose/hybrid methods are still exported as
    diagnostics. Single hands use mask6 mean argmax; bilateral targets use the
    strict-peak rule; kick/hop/jump single legs use continuous regression with
    the middle interval treated as ambiguous and therefore a mismatch.

    Args:
        target: Parsed target record with ``target_key``, ``target_parts``, and
            group.
        body: Judge mask6 probability record.
        motion12: Float32-compatible event clip ``[T,22,12]`` at raw 30 fps.
        verb: Judge action verb.
        official_leg_standard: Loaded laterality wrapper, required for eligible
            single-leg targets.
        strict_side_margin_peak: Legacy strict-side diagnostic margin.
        strict_bilateral_peak_min: Bilateral target peak minimum, normally 0.30.
        leg_presence_weight: Legacy hybrid diagnostic weight.
        leg_hybrid_match_threshold: Legacy hybrid diagnostic cutoff.

    Returns:
        ``(P, official_details, diagnostic_methods)``. P is binary; diagnostic
        methods are not substituted for the official P.

    Raises:
        RuntimeError: If an official single-leg event lacks a laterality model.
    """
    group = _group_name(str(target.get("target_key") or ""))
    methods = _part_match_all_methods(
        target,
        body,
        strict_side_margin_peak=strict_side_margin_peak,
        strict_bilateral_peak_min=strict_bilateral_peak_min,
        leg_presence_weight=leg_presence_weight,
        leg_hybrid_match_threshold=leg_hybrid_match_threshold,
    )
    if group == "single_leg":
        if verb not in set(OFFICIAL_LEG_VERBS):
            return 0, {"rule": "unsupported_official_single_leg_verb"}, methods
        if official_leg_standard is None:
            raise RuntimeError("Official single-leg P requires OfficialLegLateralityStandard")
        leg_rec = official_leg_standard.predict(motion12, verb, str(target.get("target_key") or ""))
        p_match = int(bool(leg_rec.get("match")))
        methods["leg_laterality_head"] = {
            "match": p_match,
            "group": group,
            "rule": str(leg_rec.get("rule") or "official_leg_laterality_standard"),
            "pred_part": str(leg_rec.get("pred_part") or ""),
            "score": leg_rec.get("score"),
        }
        return p_match, {"rule": "single_leg_official_laterality", "official_leg_pred": leg_rec}, methods
    p_match, extra = _part_match_binary(
        target,
        body,
        strict_side_margin_peak=strict_side_margin_peak,
        strict_bilateral_peak_min=strict_bilateral_peak_min,
        leg_presence_weight=leg_presence_weight,
        leg_hybrid_match_threshold=leg_hybrid_match_threshold,
    )
    return int(p_match), extra, methods


def _normalize_sample_name(sample_key: str) -> str:
    text = str(sample_key or "").strip()
    if "::" in text:
        text = text.split("::", 1)[0]
    return text


def _selected_eval_verbs() -> set[str]:
    return set(LEG_VERB_WHITELIST) | (set(HAND_VERB_WHITELIST) - set(HAND_VERB_BLACKLIST))


def _load_supported_verbs(path: Path) -> List[str]:
    payload = _load_json(path)
    verbs = payload.get("verbs") or []
    out = [str(v).strip() for v in verbs if str(v).strip()]
    if not out:
        raise ValueError(f"No supported verbs found in {path}")
    return out


def _parse_clean_supported_events(
    *,
    text: str,
    allowed_verbs: Iterable[str],
) -> List[Dict[str, Any]]:
    """Parse text-only clean supported events in sequence order.

    This deliberately does not use cached GT windows or OOV alias/merge rules.
    Matching motion windows are extracted later from the evaluated motion.

    Args:
        text: Full long-sequence caption.
        allowed_verbs: Configured supported verbs intersected with judge heads.

    Returns:
        Ordered dictionaries with ``event_index``, ``gen_verb``, and serialized
        parser ``event`` metadata. Unsupported verbs are omitted.
    """
    if not str(text or "").strip():
        return []
    allowed = {str(v) for v in allowed_verbs if str(v).strip()}
    if not allowed:
        return []
    _, events = parse_motion_text_events(str(text), allowed_verbs=allowed)
    rows: List[Dict[str, Any]] = []
    for idx, ev in enumerate(events):
        evd = ev.to_dict() if hasattr(ev, "to_dict") else dict(ev)
        verb = str(evd.get("verb") or "").strip()
        if not verb or verb not in allowed:
            continue
        rows.append(
            {
                "event_index": int(idx),
                "gen_verb": verb,
                "event": evd,
            }
        )
    return rows


def _segment_decode_kwargs() -> Dict[str, Any]:
    """Return the localization parameters forwarded to the judge segmenter.

    Defaults include part threshold 0.4, minimum segment length 10 raw-30-fps
    frames, gap merge 10 frames, temporal smoothing window 7, and macro merge.
    The remaining macro thresholds are copied from
    ``TRAINDIS5_EXTRACTION_DEFAULTS`` with explicit fallbacks.

    Returns:
        Keyword dictionary accepted by
        ``extract_action_segments_from_motion``.
    """
    defaults = dict(TRAINDIS5_EXTRACTION_DEFAULTS or {})
    return {
        "thr_part": float(defaults.get("thr_part", 0.4)),
        "thr_global": defaults.get("thr_global", None),
        "global_mode": str(defaults.get("global_mode", "any")),
        "min_len": int(defaults.get("min_len", 10)),
        "gap_merge": int(defaults.get("gap_merge", 10)),
        "time_smooth": bool(defaults.get("time_smooth", True)),
        "time_smooth_window": int(defaults.get("time_smooth_window", 7)),
        "time_smooth_mode": str(defaults.get("time_smooth_mode", "avg")),
        "macro_merge": bool(defaults.get("macro_merge", True)),
        "macro_max_gap": int(defaults.get("macro_max_gap", 20)),
        "macro_max_pause_ratio": float(defaults.get("macro_max_pause_ratio", 0.35)),
        "macro_min_coverage": float(defaults.get("macro_min_coverage", 0.45)),
        "macro_min_part_iou": float(defaults.get("macro_min_part_iou", 0.5)),
        "macro_part_keep_ratio": float(defaults.get("macro_part_keep_ratio", 0.7)),
        "macro_min_part_score": float(defaults.get("macro_min_part_score", 0.2)),
        "macro_focus_reduce": str(defaults.get("macro_focus_reduce", "max")),
        "macro_smooth_window": int(defaults.get("macro_smooth_window", 9)),
    }


def _extract_segments_for_verb(
    *,
    judge,
    motion12: np.ndarray,
    verb: str,
    cache: Dict[str, List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Localize and cache all segments for one verb on one motion.

    Args:
        judge: Loaded judge used by the low-level segment extractor.
        motion12: Float-compatible full motion ``[T,22,12]`` at raw 30 fps.
        verb: Supported action head to localize.
        cache: Per-motion mapping from verb to sorted segment records.

    Returns:
        Segment dictionaries sorted by ``segment=[start,end]``. Extraction
        errors are represented as an empty list and cached for the verb.
    """
    if verb in cache:
        return cache[verb]
    try:
        result = extract_action_segments_from_motion(
            judge,
            motion12,
            verb,
            **_segment_decode_kwargs(),
        )
        segments = list(result.get("segments") or [])
    except Exception:
        segments = []
    segments.sort(key=lambda row: (int((row.get("segment") or [10**9, 10**9])[0]), int((row.get("segment") or [10**9, 10**9])[1])))
    cache[verb] = segments
    return segments


def _attach_dynamic_motion_windows(
    *,
    events: List[Dict[str, Any]],
    judge,
    motion12: np.ndarray,
) -> List[Dict[str, Any]]:
    """Attach judge-extracted motion windows by verb occurrence order.

    Args:
        events: Text events in sequence order.
        judge: Loaded judge used for dynamic localization.
        motion12: Evaluated full motion ``[T,22,12]`` at raw 30 fps.

    Returns:
        Copies of input events with occurrence metadata and, when available,
        ``seg``/``core_seg`` plus the full dynamic segment record. Repeated
        verbs map to the 0th, 1st, ... time-sorted extracted segment.
    """
    occurrence: Dict[str, int] = defaultdict(int)
    segment_cache: Dict[str, List[Dict[str, Any]]] = {}
    rows: List[Dict[str, Any]] = []
    for ev in events:
        verb = str(ev.get("gen_verb") or "").strip()
        occurrence_idx = int(occurrence[verb])
        occurrence[verb] += 1
        segments = _extract_segments_for_verb(judge=judge, motion12=motion12, verb=verb, cache=segment_cache)
        row = dict(ev)
        row["dynamic_window_source"] = "judge_segmenter"
        row["dynamic_occurrence_index"] = occurrence_idx
        if occurrence_idx < len(segments):
            seg = list(segments[occurrence_idx].get("segment") or [])
            if len(seg) == 2:
                row["seg"] = [int(seg[0]), int(seg[1])]
                row["core_seg"] = [int(seg[0]), int(seg[1])]
                row["dynamic_segment"] = dict(segments[occurrence_idx])
                row["dynamic_window_found"] = True
            else:
                row["dynamic_window_found"] = False
        else:
            row["dynamic_window_found"] = False
        rows.append(row)
    return rows


def _build_sample_act_entries(act_dic: Dict[str, Any]) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    sample_map: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for act, entries in dict(act_dic).items():
        if not isinstance(entries, (list, tuple)):
            continue
        for md in entries:
            if not isinstance(md, dict):
                continue
            name = str(md.get("name") or "").strip()
            seg = md.get("seg")
            gp = md.get("gp")
            if not name or seg is None or gp is None:
                continue
            sample_map[name][str(act)].append({"seg": seg, "gp": gp})
    return {name: {act: list(rows) for act, rows in by_act.items()} for name, by_act in sample_map.items()}


def _select_cached_events_for_text(
    *,
    sample_name: str,
    text: str,
    sample_act_entries: Dict[str, List[Dict[str, Any]]],
    allowed_verbs: Iterable[str],
) -> List[Dict[str, Any]]:
    if not str(text or "").strip():
        return []
    if not sample_act_entries:
        return []
    selected_verbs = {str(v) for v in allowed_verbs if str(v).strip()}
    sample_act_entries = {
        act: list(rows) for act, rows in dict(sample_act_entries).items() if str(act) in selected_verbs
    }
    if not sample_act_entries:
        return []
    chosen = select_high_confidence_events_from_lines(
        raw_lines=[str(text)],
        name=str(sample_name),
        act_entries_by_act=sample_act_entries,
        gap_threshold_frames=30,
        expand_short_segments_to=0,
        sample_total_frames=None,
    )
    rows = [cand.to_dict() for cand in chosen]
    rows.sort(
        key=lambda row: (
            int(row.get("source_event_idx", 10**9)),
            int((row.get("core_seg") or row.get("seg") or [10**9, 10**9])[0]),
            str(row.get("act", "")),
        )
    )
    return rows


def _clip_from_event_window(motion12: np.ndarray, ev_row: Dict[str, Any]) -> Optional[np.ndarray]:
    """Crop one localized event with 20 raw-30-fps context frames per side.

    Args:
        motion12: Full float-compatible motion of shape ``[T,22,12]``.
        ev_row: Event containing ``semantic_seg``, ``core_seg``, or ``seg``.
            Stored segments are two frame indices. The shared crop helper's end
            is passed unchanged to Python's half-open ``motion[start:end]``.

    Returns:
        A view/copy-compatible ``Motion12[t,22,12]`` clip, or ``None`` when no
        two-index segment exists. Bounds are clamped to a non-empty sequence.
    """
    seq_len = int(motion12.shape[0])
    anchor_seg = list(ev_row.get("semantic_seg") or ev_row.get("core_seg") or ev_row.get("seg") or [])
    if len(anchor_seg) != 2:
        return None
    start, end = seg_to_crop_bounds(anchor_seg, seq_len, context_frames=20)
    start = max(0, min(int(start), seq_len - 1))
    end = max(start + 1, min(int(end), seq_len))
    return motion12[start:end]


def _new_run_counter(run_name: str) -> Dict[str, Any]:
    return {
        "run_name": run_name,
        "num_sequences": 0,
        "num_sequences_with_events": 0,
        "num_events": 0,
        "num_windows_found": 0,
        "num_action_fail_zero": 0,
        "action_sum": 0.0,
        "action_whole_ref_sum": 0.0,
        "part_eligible": 0,
        "part_window_found": 0,
        "part_match_sum_found": 0.0,
        "part_match_sum_missing_zero": 0.0,
        "joint_part_sum": 0.0,
        "groups": defaultdict(lambda: {"eligible": 0, "window_found": 0, "match_sum": 0.0, "joint_sum": 0.0}),
        "group_methods": defaultdict(
            lambda: defaultdict(lambda: {"eligible": 0, "window_found": 0, "match_sum": 0.0, "joint_sum": 0.0})
        ),
        "parse_failures": 0,
    }


def _update_method_groups(
    counter: Dict[str, Any],
    *,
    target: Dict[str, Any],
    methods: Dict[str, Dict[str, Any]],
    action_score: float,
    window_found: bool,
) -> None:
    group = str(target.get("group") or "")
    for method_name, rec in methods.items():
        mrec = counter["group_methods"][group][str(method_name)]
        mrec["eligible"] += 1
        if not window_found:
            continue
        mrec["window_found"] += 1
        match = float(rec.get("match", 0.0))
        mrec["match_sum"] += match
        mrec["joint_sum"] += float(action_score) * match


def _finalize_run(counter: Dict[str, Any]) -> Dict[str, Any]:
    """Convert additive counts into one run's coverage and A/P/J metrics.

    Event coverage is found windows divided by all parsed supported events.
    ``action_mean`` includes missing windows as A=0. Part coverage uses only
    part-eligible events as its denominator; ``part_mean_found_windows`` omits
    missing windows, while ``part_mean_missing_as_zero`` and
    ``joint_part_mean=mean(A_i*P_i)`` include them as zero.

    Args:
        counter: Mutable counter created by :func:`_new_run_counter`.

    Returns:
        JSON-compatible run dictionary with counts, primary metrics, group
        metrics, diagnostic method metrics, and parse-failure count.
    """
    n_events = int(counter["num_events"])
    n_part = int(counter["part_eligible"])
    n_part_found = int(counter["part_window_found"])
    groups_out = {}
    for group, rec in sorted(dict(counter["groups"]).items()):
        eligible = int(rec["eligible"])
        found = int(rec["window_found"])
        groups_out[group] = {
            "eligible": eligible,
            "window_found": found,
            "window_coverage_rate": _rate(found, eligible),
            "part_match_rate_found_windows": _rate(float(rec["match_sum"]), found),
            "part_match_rate_missing_as_zero": _rate(float(rec["match_sum"]), eligible),
            "joint_part_mean": _rate(float(rec["joint_sum"]), eligible),
        }
    group_methods_out = {}
    for group, methods in sorted(dict(counter["group_methods"]).items()):
        group_methods_out[group] = {}
        for method_name, rec in sorted(dict(methods).items()):
            eligible = int(rec["eligible"])
            found = int(rec["window_found"])
            group_methods_out[group][method_name] = {
                "eligible": eligible,
                "window_found": found,
                "window_coverage_rate": _rate(found, eligible),
                "part_match_rate_found_windows": _rate(float(rec["match_sum"]), found),
                "part_match_rate_missing_as_zero": _rate(float(rec["match_sum"]), eligible),
                "joint_part_mean": _rate(float(rec["joint_sum"]), eligible),
            }
    return {
        "run_name": str(counter["run_name"]),
        "num_sequences": int(counter["num_sequences"]),
        "num_sequences_with_events": int(counter["num_sequences_with_events"]),
        "num_events": n_events,
        "event_window_coverage_rate": _rate(int(counter["num_windows_found"]), n_events),
        "action_mean": _rate(float(counter["action_sum"]), n_events),
        "action_whole_ref_mean": _rate(float(counter["action_whole_ref_sum"]), n_events),
        "num_action_fail_zero": int(counter["num_action_fail_zero"]),
        "part_eligible": n_part,
        "part_window_found": n_part_found,
        "part_window_coverage_rate": _rate(n_part_found, n_part),
        "part_mean_found_windows": _rate(float(counter["part_match_sum_found"]), n_part_found),
        "part_mean_missing_as_zero": _rate(float(counter["part_match_sum_missing_zero"]), n_part),
        "joint_part_mean": _rate(float(counter["joint_part_sum"]), n_part),
        "parse_failures": int(counter["parse_failures"]),
        "groups": groups_out,
        "group_methods": group_methods_out,
    }


def _summarize_runs(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate equally weighted run metrics with sample standard deviation.

    Args:
        runs: Finalized run dictionaries.

    Returns:
        JSON-compatible ``num_runs``, overall ``metrics``, ``groups``, and
        ``group_methods``. Each metric record has mean, sample std, min, and max.
    """
    metric_keys = [
        "event_window_coverage_rate",
        "action_mean",
        "action_whole_ref_mean",
        "part_window_coverage_rate",
        "part_mean_found_windows",
        "part_mean_missing_as_zero",
        "joint_part_mean",
    ]
    out = {
        "num_runs": len(runs),
        "metrics": {
            key: {
                "mean": _mean(run.get(key, 0.0) for run in runs),
                "std": _std(run.get(key, 0.0) for run in runs),
                "min": min((float(run.get(key, 0.0)) for run in runs), default=0.0),
                "max": max((float(run.get(key, 0.0)) for run in runs), default=0.0),
            }
            for key in metric_keys
        },
        "groups": {},
        "group_methods": {},
    }
    group_names = sorted({g for run in runs for g in dict(run.get("groups") or {}).keys()})
    for group in group_names:
        out["groups"][group] = {}
        for key in ["window_coverage_rate", "part_match_rate_found_windows", "part_match_rate_missing_as_zero", "joint_part_mean"]:
            vals = [float((run.get("groups") or {}).get(group, {}).get(key, 0.0)) for run in runs]
            out["groups"][group][key] = {"mean": _mean(vals), "std": _std(vals), "min": min(vals, default=0.0), "max": max(vals, default=0.0)}
    group_method_names = sorted(
        {
            (group, method)
            for run in runs
            for group, methods in dict(run.get("group_methods") or {}).items()
            for method in dict(methods).keys()
        }
    )
    for group, method in group_method_names:
        out["group_methods"].setdefault(group, {})
        out["group_methods"][group].setdefault(method, {})
        for key in ["window_coverage_rate", "part_match_rate_found_windows", "part_match_rate_missing_as_zero", "joint_part_mean"]:
            vals = [float((run.get("group_methods") or {}).get(group, {}).get(method, {}).get(key, 0.0)) for run in runs]
            out["group_methods"][group][method][key] = {
                "mean": _mean(vals),
                "std": _std(vals),
                "min": min(vals, default=0.0),
                "max": max(vals, default=0.0),
            }
    return out


def _write_csv(path: Path, summary: Dict[str, Any]) -> None:
    """Write flattened aggregate, group, and method metrics to CSV.

    Args:
        path: Destination CSV path.
        summary: Cross-run summary returned by :func:`_summarize_runs`.

    Returns:
        None. The fixed columns are ``metric,mean,std,min,max``.
    """
    rows = ["metric,mean,std,min,max"]
    for key, rec in sorted(dict(summary.get("metrics") or {}).items()):
        rows.append(f"{key},{rec['mean']:.6f},{rec['std']:.6f},{rec['min']:.6f},{rec['max']:.6f}")
    for group, grecs in sorted(dict(summary.get("groups") or {}).items()):
        for key, rec in sorted(dict(grecs).items()):
            rows.append(f"{group}.{key},{rec['mean']:.6f},{rec['std']:.6f},{rec['min']:.6f},{rec['max']:.6f}")
    for group, methods in sorted(dict(summary.get("group_methods") or {}).items()):
        for method, mrec in sorted(dict(methods).items()):
            for key, rec in sorted(dict(mrec).items()):
                rows.append(f"{group}.{method}.{key},{rec['mean']:.6f},{rec['std']:.6f},{rec['min']:.6f},{rec['max']:.6f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def evaluate_npz_run(
    *,
    npz_path: Path,
    sidecar_path: Path,
    judge,
    allowed_verbs: Iterable[str],
    strict_side_margin_peak: float,
    strict_bilateral_peak_min: float,
    leg_presence_weight: float,
    leg_hybrid_match_threshold: float,
    official_leg_standard,
    max_samples: int,
    key_allowlist: Optional[set[str]],
    save_sample_scores: bool = False,
) -> Dict[str, Any]:
    """Evaluate one generated long-sequence NPZ bank.

    Motion keys are identified by float-compatible two-dimensional arrays with
    135 columns. Each ``rotroot135[T,135]`` value is converted to
    ``Motion12[T,22,12]`` on the judge device; adjacent text sidecar records or
    embedded ``<sample>::text`` bytes supply captions. Judge windows are
    re-extracted from each generated motion rather than copied from generation.

    Args:
        npz_path: NPZ bank containing motion arrays and optional encoded text.
        sidecar_path: JSON or JSONL sample/text sidecar.
        judge: Loaded action judge.
        allowed_verbs: Clean supported evaluation verb set.
        strict_side_margin_peak: Legacy strict-side diagnostic margin.
        strict_bilateral_peak_min: Bilateral P peak minimum, normally 0.30.
        leg_presence_weight: Legacy hybrid diagnostic weight.
        leg_hybrid_match_threshold: Legacy hybrid diagnostic cutoff.
        official_leg_standard: Regression laterality wrapper for kick/hop/jump.
        max_samples: Optional motion-key prefix limit; zero means all.
        key_allowlist: Optional set of normalized base sample IDs.
        save_sample_scores: Whether to include per-sample and per-event records.

    Returns:
        One JSON-compatible run record with coverage, A/P/J, group/method
        statistics, and optional ``samples``. In sample records, the displayed
        ``action_mean`` averages found windows only; top-level ``action_mean``
        uses all events and therefore counts missing windows as zero.
    """
    samples = _load_sidecar_samples(sidecar_path)
    counter = _new_run_counter(npz_path.stem)
    allowed = set(str(v) for v in allowed_verbs)
    sample_records: List[Dict[str, Any]] = []

    with np.load(npz_path, allow_pickle=False) as bank:
        keys = []
        for k in sorted(bank.files):
            try:
                arr = np.asarray(bank[k])
            except Exception:
                continue
            if _is_motion_array(arr):
                if key_allowlist is not None and _normalize_sample_name(k) not in key_allowlist:
                    continue
                keys.append(k)
        if max_samples > 0:
            keys = keys[: int(max_samples)]
        for key in keys:
            rec = dict(samples.get(key) or {})
            text = str(rec.get("text") or "") or _decode_npz_text(bank, key)
            sample_name = _normalize_sample_name(str(rec.get("key") or key))
            counter["num_sequences"] += 1
            motion12 = _rotroot135_to_motion12(np.asarray(bank[key], dtype=np.float32))
            try:
                text_events = _parse_clean_supported_events(
                    text=text,
                    allowed_verbs=allowed,
                )
                events = _attach_dynamic_motion_windows(
                    events=text_events,
                    judge=judge,
                    motion12=motion12,
                )
            except Exception:
                events = []
                counter["parse_failures"] += 1
            if not events:
                continue
            counter["num_sequences_with_events"] += 1

            # Per-sample accumulators (used when save_sample_scores=True)
            seq_event_records: List[Dict[str, Any]] = []
            seq_action_sum = 0.0
            seq_action_count = 0

            for ev_idx, ev in enumerate(events):
                event_meta = dict(ev.get("event") or {})
                verb = str(ev.get("gen_verb") or event_meta.get("gen_verb") or event_meta.get("verb") or "")
                local_text = str(event_meta.get("local_text") or event_meta.get("normalized_local_text") or verb)
                counter["num_events"] += 1
                whole_scores = _score_event(judge, verb, motion12, device=next(judge.parameters()).device)
                whole_ref = float(whole_scores.get("topk_010_prob", 0.0))
                counter["action_whole_ref_sum"] += whole_ref

                target = _target_for_event(verb, local_text)
                clip12 = _clip_from_event_window(motion12, ev)
                if clip12 is None or int(clip12.shape[0]) <= 0:
                    counter["num_action_fail_zero"] += 1
                    if target is not None:
                        group = str(target["group"])
                        counter["part_eligible"] += 1
                        counter["groups"][group]["eligible"] += 1
                        empty_body = {
                            "part6_peak_prob": {name: 0.0 for name in PART6_NAMES},
                            "part6_mean_prob": {name: 0.0 for name in PART6_NAMES},
                            "pred_part6_by_peak": "",
                            "pred_part6_by_mean": "",
                        }
                        methods = _part_match_all_methods(
                            target,
                            empty_body,
                            strict_side_margin_peak=strict_side_margin_peak,
                            strict_bilateral_peak_min=strict_bilateral_peak_min,
                            leg_presence_weight=leg_presence_weight,
                            leg_hybrid_match_threshold=leg_hybrid_match_threshold,
                        )
                        _update_method_groups(counter, target=target, methods=methods, action_score=0.0, window_found=False)
                    if save_sample_scores:
                        seq_event_records.append({
                            "verb": verb, "local_text": local_text,
                            "window_found": False, "action_score": 0.0, "action_whole_ref": whole_ref,
                            "part_eligible": target is not None,
                            "part_group": str(target["group"]) if target else None,
                            "part_match": None, "joint_score": None,
                        })
                    continue

                scores = _score_event(judge, verb, clip12, device=next(judge.parameters()).device)
                action_score = float(scores.get("topk_010_prob", 0.0))
                counter["num_windows_found"] += 1
                counter["action_sum"] += action_score
                seq_action_sum += action_score
                seq_action_count += 1

                if target is None:
                    if save_sample_scores:
                        seq_event_records.append({
                            "verb": verb, "local_text": local_text,
                            "window_found": True, "action_score": action_score, "action_whole_ref": whole_ref,
                            "part_eligible": False,
                            "part_group": None, "part_match": None, "joint_score": None,
                        })
                    continue
                body = _judge_part6_result(judge, verb, clip12, device=next(judge.parameters()).device)
                p_match, _, methods = _part_match_for_event_clip(
                    target=target,
                    body=body,
                    motion12=clip12,
                    verb=verb,
                    official_leg_standard=official_leg_standard,
                    strict_side_margin_peak=strict_side_margin_peak,
                    strict_bilateral_peak_min=strict_bilateral_peak_min,
                    leg_presence_weight=leg_presence_weight,
                    leg_hybrid_match_threshold=leg_hybrid_match_threshold,
                )
                group = str(target["group"])
                counter["part_eligible"] += 1
                counter["part_window_found"] += 1
                counter["part_match_sum_found"] += float(p_match)
                counter["part_match_sum_missing_zero"] += float(p_match)
                counter["joint_part_sum"] += action_score * float(p_match)
                counter["groups"][group]["eligible"] += 1
                counter["groups"][group]["window_found"] += 1
                counter["groups"][group]["match_sum"] += float(p_match)
                counter["groups"][group]["joint_sum"] += action_score * float(p_match)
                _update_method_groups(counter, target=target, methods=methods, action_score=action_score, window_found=True)
                if save_sample_scores:
                    seq_event_records.append({
                        "verb": verb, "local_text": local_text,
                        "window_found": True, "action_score": action_score, "action_whole_ref": whole_ref,
                        "part_eligible": True, "part_group": group,
                        "part_match": bool(p_match), "joint_score": action_score * float(p_match),
                    })

            if save_sample_scores:
                sample_records.append({
                    "motion_id": sample_name,
                    "text": text,
                    "n_events": len(events),
                    "action_mean": seq_action_sum / seq_action_count if seq_action_count > 0 else 0.0,
                    "events": seq_event_records,
                })

    result = _finalize_run(counter)
    if save_sample_scores:
        result["samples"] = sample_records
    return result


def evaluate_all(
    *,
    npz_glob: str,
    expected_runs: int,
    output_json: Path,
    output_csv: Path,
    judge_cfg: Path,
    judge_ckpt: Path,
    supported_verbs_json: Path,
    strict_side_margin_peak: float,
    strict_bilateral_peak_min: float,
    leg_presence_weight: float,
    leg_hybrid_match_threshold: float,
    binary_leg_laterality_head_ckpt: Path,
    regression_leg_laterality_head_ckpt: Path,
    reg_leg_left_thr: float,
    reg_leg_right_thr: float,
    max_samples: int,
    key_allowlist_path: Optional[Path],
    save_sample_scores: bool = False,
) -> None:
    """Load shared models, evaluate all matched runs, and write summaries.

    Args:
        npz_glob: Glob selecting generated NPZ run banks.
        expected_runs: Required match count; values <=0 disable the check.
        output_json: Destination for ``metadata``, ``summary``, and ``runs``.
        output_csv: Destination for flattened summary rows.
        judge_cfg: Judge configuration path.
        judge_ckpt: Judge checkpoint path.
        supported_verbs_json: JSON whose ``verbs`` define clean eval scope.
        strict_side_margin_peak: Legacy strict-side diagnostic margin.
        strict_bilateral_peak_min: Bilateral strict-peak minimum, normally 0.30.
        leg_presence_weight: Legacy hybrid diagnostic weight.
        leg_hybrid_match_threshold: Legacy hybrid diagnostic cutoff.
        binary_leg_laterality_head_ckpt: Backward-compatible wrapper argument;
            current official single-leg inference uses regression for all
            kick/hop/jump events.
        regression_leg_laterality_head_ckpt: Regression laterality checkpoint.
        reg_leg_left_thr: Score cutoff predicting ``lleg``.
        reg_leg_right_thr: Score cutoff predicting ``rleg``; intermediate
            scores are bilateral/ambiguous and mismatch single-leg targets.
        max_samples: Optional sample limit applied independently to every run.
        key_allowlist_path: Optional newline-delimited base sample IDs.
        save_sample_scores: Whether to embed sample/event records in JSON.

    Returns:
        None. Writes JSON and CSV artifacts.

    Raises:
        RuntimeError: If the glob count differs from ``expected_runs`` or no
            configured verb exists in the judge.
        FileNotFoundError: If the glob or a run's text sidecar resolves to none.
    """
    import torch

    _load_runtime_helpers()
    npz_paths = [Path(p).resolve() for p in sorted(glob.glob(npz_glob))]
    if expected_runs > 0 and len(npz_paths) != int(expected_runs):
        raise RuntimeError(f"Expected {expected_runs} npz runs, found {len(npz_paths)} under {npz_glob}")
    if not npz_paths:
        raise FileNotFoundError(f"No npz files matched: {npz_glob}")
    key_allowlist = None
    if key_allowlist_path is not None:
        key_allowlist = {
            line.strip()
            for line in key_allowlist_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }

    _ensure_human3d_stats_env()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    judge_cfg_abs = judge_cfg.resolve()
    judge_ckpt_abs = judge_ckpt.resolve()
    datasets_root = Path(__file__).resolve().parents[4] / "datasets"
    cwd_prev = Path.cwd()
    os.chdir(datasets_root)
    try:
        judge = _load_judge_for_guidance(device=device, judge_cfg_path=str(judge_cfg_abs), judge_ckpt_path=str(judge_ckpt_abs))
    finally:
        os.chdir(cwd_prev)
    _refresh_judge_head_masks(judge)
    official_leg_standard = OfficialLegLateralityStandard(
        binary_head_ckpt=binary_leg_laterality_head_ckpt.resolve(),
        regression_head_ckpt=regression_leg_laterality_head_ckpt.resolve(),
        judge_cfg=judge_cfg.resolve(),
        judge_ckpt=judge_ckpt.resolve(),
        left_thr=float(reg_leg_left_thr),
        right_thr=float(reg_leg_right_thr),
        device=device,
    )
    supported_verbs = _load_supported_verbs(supported_verbs_json)
    judge_heads = {str(v) for v in judge.heads.keys()}
    allowed_verbs = sorted(v for v in supported_verbs if v in judge_heads)
    if not allowed_verbs:
        raise RuntimeError(f"No supported verbs from {supported_verbs_json} are available in judge heads.")

    runs: List[Dict[str, Any]] = []
    for i, npz_path in enumerate(npz_paths, start=1):
        sidecar_path = _resolve_sidecar_path(npz_path)
        print(f"[longseq-test20] run {i}/{len(npz_paths)}: {npz_path}", flush=True)
        runs.append(
            evaluate_npz_run(
                npz_path=npz_path,
                sidecar_path=sidecar_path,
                judge=judge,
                allowed_verbs=allowed_verbs,
                strict_side_margin_peak=strict_side_margin_peak,
                strict_bilateral_peak_min=strict_bilateral_peak_min,
                leg_presence_weight=leg_presence_weight,
                leg_hybrid_match_threshold=leg_hybrid_match_threshold,
                official_leg_standard=official_leg_standard,
                max_samples=max_samples,
                key_allowlist=key_allowlist,
                save_sample_scores=save_sample_scores,
            )
        )

    summary = _summarize_runs(runs)
    payload = {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "eval_version": "judge_longseq_randomtext_test20_v1",
            "npz_glob": npz_glob,
            "num_runs": len(runs),
            "judge_cfg": str(judge_cfg.resolve()),
            "judge_ckpt": str(judge_ckpt.resolve()),
            "supported_verbs_json": str(supported_verbs_json.resolve()),
            "scoring_mode": "clean-supported-dynamic-window-first; text parsing keeps only configured supported verbs; action windows are re-extracted from the evaluated motion by the judge segmenter; missing localized event window => A=0, P=null, J=0",
            "action_score": "action_mean is mean topk_010_prob over clean supported text events, scored on judge-extracted event clips from the evaluated motion.",
            "action_whole_ref": "Diagnostic mean topk_010_prob over full motion for each event verb.",
            "part_score": "part_mean_found_windows averages binary P only over part-eligible events whose windows are found; missing_as_zero includes missing windows as 0.",
            "joint_score": "joint_part_mean averages A*P over part-eligible events, with missing windows contributing 0.",
            "segment_source": "Dynamic judge extraction on each evaluated motion via common.action_segment_extract.extract_action_segments_from_motion using TRAINDIS5_EXTRACTION_DEFAULTS. Unsupported/OOV verbs are ignored for long-text eval.",
            "segment_extraction_defaults": dict(TRAINDIS5_EXTRACTION_DEFAULTS),
            "selected_eval_verbs": sorted(allowed_verbs),
            "part_rules": {
                "single_hand": "loose_mean: target hand must match judge part6 mean argmax.",
                "single_leg": f"official laterality: kick=binary head; hop/jump=regression head with score <= {reg_leg_left_thr} left, score >= {reg_leg_right_thr} right, middle ambiguous/mismatch. Legacy hybrid={leg_presence_weight}*presence_peak + {1.0 - leg_presence_weight}*side_peak >= {leg_hybrid_match_threshold} is exported only as diagnostic.",
                "both_hands_or_legs": f"min(target_part_peaks) >= {strict_bilateral_peak_min} and greater than max(non-target peaks)",
            },
            "binary_leg_laterality_head_ckpt": str(binary_leg_laterality_head_ckpt.resolve()),
            "regression_leg_laterality_head_ckpt": str(regression_leg_laterality_head_ckpt.resolve()),
            "reg_leg_left_thr": float(reg_leg_left_thr),
            "reg_leg_right_thr": float(reg_leg_right_thr),
            "leg_laterality_verbs": sorted(OFFICIAL_LEG_VERBS),
            "max_samples": int(max_samples),
            "key_allowlist_path": str(key_allowlist_path.resolve()) if key_allowlist_path is not None else None,
            "key_allowlist_size": len(key_allowlist) if key_allowlist is not None else None,
            "save_sample_scores": save_sample_scores,
        },
        "summary": summary,
        "runs": runs,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_csv(output_csv, summary)
    print(f"[longseq-test20] wrote: {output_json}", flush=True)
    print(f"[longseq-test20] wrote: {output_csv}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate long-sequence judge/part-match metrics on 20 random-text full-test generations.")
    p.add_argument("--npz_glob", default=str(DEFAULT_NPZ_GLOB))
    p.add_argument("--expected_runs", type=int, default=20)
    p.add_argument("--output_json", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--output_csv", type=Path, default=DEFAULT_CSV)
    p.add_argument("--judge_cfg", type=Path, default=DEFAULT_CFG)
    p.add_argument("--judge_ckpt", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--supported_verbs_json", type=Path, default=DEFAULT_SUPPORTED_VERBS)
    p.add_argument("--strict_side_margin_peak", type=float, default=0.01)
    p.add_argument("--strict_bilateral_peak_min", type=float, default=0.30)
    p.add_argument("--leg_presence_weight", type=float, default=0.70)
    p.add_argument("--leg_hybrid_match_threshold", type=float, default=0.45)
    p.add_argument("--binary_leg_laterality_head_ckpt", type=Path, default=None)
    p.add_argument("--regression_leg_laterality_head_ckpt", type=Path, default=None)
    p.add_argument("--reg_leg_left_thr", type=float, default=0.20)
    p.add_argument("--reg_leg_right_thr", type=float, default=0.80)
    p.add_argument("--max_samples", type=int, default=0, help="Optional smoke-test limit per npz run; 0 means full test.")
    p.add_argument("--key_allowlist", type=Path, default=None, help="Optional file of base sample ids to include.")
    p.add_argument("--save_sample_scores", action="store_true",
                   help="Save per-sample and per-event scores inside each run entry (enables multi-event subset analysis).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    evaluate_all(
        npz_glob=str(args.npz_glob),
        expected_runs=int(args.expected_runs),
        output_json=args.output_json,
        output_csv=args.output_csv,
        judge_cfg=args.judge_cfg,
        judge_ckpt=args.judge_ckpt,
        supported_verbs_json=args.supported_verbs_json,
        strict_side_margin_peak=float(args.strict_side_margin_peak),
        strict_bilateral_peak_min=float(args.strict_bilateral_peak_min),
        leg_presence_weight=float(args.leg_presence_weight),
        leg_hybrid_match_threshold=float(args.leg_hybrid_match_threshold),
        binary_leg_laterality_head_ckpt=Path(args.binary_leg_laterality_head_ckpt or DEFAULT_BINARY_HEAD_CKPT),
        regression_leg_laterality_head_ckpt=Path(args.regression_leg_laterality_head_ckpt or DEFAULT_REGRESSION_HEAD_CKPT),
        reg_leg_left_thr=float(args.reg_leg_left_thr),
        reg_leg_right_thr=float(args.reg_leg_right_thr),
        max_samples=int(args.max_samples),
        key_allowlist_path=args.key_allowlist,
        save_sample_scores=bool(args.save_sample_scores),
    )


if __name__ == "__main__":
    raise SystemExit(main())
