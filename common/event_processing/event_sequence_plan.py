"""Parse free text and allocate frame windows for event-chain generation.

The planner combines the paper's text-event parser, total-duration predictor,
per-event duration predictor, parallel-event conflict rule, and slack redistribution
mechanism. Its public APIs return JSON-serializable plans whose frame intervals drive
the free-text chain inference entry points.
"""

from __future__ import annotations

import glob
import json
import os
import statistics
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from common.datautil import get_config
from newproj.active_parts import event_to_active_parts_mask4
from newproj.data.motion_event_parser import parse_motion_text_events
from newproj.models.event_dura_predictor import (
    EventDuraPredictor,
    UNKNOWN_VERB_KEY,
    build_event_duration_prior_stats,
    collate_event_dura_records,
    resolve_verb_prior_log_dura,
)
from newproj.models.event_dura_v2_predictor import (
    EventDuraV2Predictor,
    build_event_dura_v2_verb_vocab,
    collate_event_dura_v2_records,
)
from newproj.models.text_total_dura_predictor import TextTotalDuraPredictor
from newproj.text_event_dura_utils import (
    DURATION_UNIT,
    PART4_VOCAB,
    build_chunks_from_events,
    schedule_chunks,
    schedule_chunks_with_gap_extras,
)

DEFAULT_MIN_GAP_FRAMES = 10


def _strip_module_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if not any(k.startswith("module.") for k in state_dict.keys()):
        return state_dict
    return {k[7:] if k.startswith("module.") else k: v for k, v in state_dict.items()}


def _resolve_checkpoint_path(explicit_ckpt: str, log_dir: str) -> str:
    ckpt = str(explicit_ckpt).strip()
    if ckpt and os.path.exists(ckpt):
        return ckpt

    log_dir = str(log_dir).strip()
    if not log_dir:
        raise FileNotFoundError("No explicit checkpoint path and empty TRAIN.LOG_DIR.")

    bests = []
    for path in glob.glob(os.path.join(log_dir, "best-*.ckpt")):
        base = os.path.basename(path)
        try:
            score = float(base.rsplit("-", 1)[-1].replace(".ckpt", ""))
        except Exception:
            score = float("inf")
        bests.append((score, path))
    if bests:
        bests.sort(key=lambda x: (x[0], x[1]))
        return bests[0][1]

    last = os.path.join(log_dir, "last.ckpt")
    if os.path.exists(last):
        return last
    raise FileNotFoundError(f"No checkpoint found under {log_dir!r}.")


def _safe_active_parts_mask4(event: Dict[str, Any]) -> List[bool]:
    try:
        return list(event_to_active_parts_mask4(event, fallback_to_verb=True))
    except Exception:
        parts_hint = {str(x).strip().lower() for x in event.get("parts_hint", []) or []}
        return [
            "spine" in parts_hint,
            "lhand" in parts_hint,
            "rhand" in parts_hint,
            "lower" in parts_hint,
        ]


def _active_part_names(mask4: Sequence[bool]) -> List[str]:
    names = list(PART4_VOCAB)
    return [names[i] for i, flag in enumerate(mask4) if bool(flag)]


def _frame_interval_from_frame_span(start_frame: int, end_frame_inclusive: int) -> Tuple[int, int]:
    start_frame = int(start_frame)
    end_frame_inclusive = int(end_frame_inclusive)
    return start_frame, int(end_frame_inclusive + 1)


def _allocate_integer_by_weights(total_units: int, weights: Sequence[float]) -> List[int]:
    """Apportion an integer budget by non-negative weights without losing units.

    The allocation uses the largest-remainder method. Ties prefer larger weights and
    then earlier positions, making frame allocation deterministic.

    Args:
        total_units: Non-negative integer budget, measured in frames in planner use.
        weights: Relative non-negative demands. Negative values are clamped to zero.

    Returns:
        One integer allocation per weight. The values sum to ``total_units`` when at
        least one weight is positive; otherwise all values are zero.
    """
    total_units = max(0, int(total_units))
    clean_weights = [max(0.0, float(w)) for w in weights]
    n = len(clean_weights)
    if n == 0 or total_units <= 0:
        return [0] * n
    denom = sum(clean_weights)
    if denom <= 0.0:
        return [0] * n
    raw = [float(total_units) * w / denom for w in clean_weights]
    base = [int(math.floor(x)) for x in raw]
    remain = int(total_units - sum(base))
    if remain > 0:
        order = sorted(range(n), key=lambda i: (raw[i] - base[i], clean_weights[i], -i), reverse=True)
        for i in order[:remain]:
            base[i] += 1
    return base


def _chunk_active_masks(
    chunks: Sequence[Dict[str, Any]],
    events: Sequence[Dict[str, Any]],
) -> List[List[bool]]:
    out: List[List[bool]] = []
    for chunk in chunks:
        mask = [False] * len(PART4_VOCAB)
        for event_id in chunk.get("events", []) or []:
            ev_mask = _safe_active_parts_mask4(events[int(event_id)])
            for idx, flag in enumerate(ev_mask):
                mask[idx] = bool(mask[idx] or flag)
        out.append(mask)
    return out


def _gap_transition_weights(
    chunks: Sequence[Dict[str, Any]],
    events: Sequence[Dict[str, Any]],
) -> List[float]:
    chunk_masks = _chunk_active_masks(chunks, events)
    weights: List[float] = []
    for idx in range(max(0, len(chunks) - 1)):
        left = chunk_masks[idx]
        right = chunk_masks[idx + 1]
        overlap = sum(1 for a, b in zip(left, right) if bool(a) and bool(b))
        weight = 1.0 + float(overlap)
        weights.append(weight)
    return weights


def _plan_chunk_durations_with_share(
    chunks: Sequence[Dict[str, Any]],
    events: Sequence[Dict[str, Any]],
    pred_by_id: Mapping[int, Dict[str, Any]],
    *,
    total_base: int,
    min_gap: int,
    chunk_slack_ratio: float = 0.5,
) -> Tuple[List[int], Dict[str, Any]]:
    """Allocate predicted event duration and sequence slack across event chunks.

    This implements the duration-allocation stage of the paper's long-text planning
    mechanism. A parallel chunk uses the maximum duration of its simultaneous events;
    a serial multi-event chunk uses their summed share-based target. The schedule is
    first built with ``min_gap`` frames between chunks. Up to
    ``chunk_slack_ratio`` of available tail slack is then assigned to under-length
    chunks, and the remainder is assigned to transitions in proportion to overlap in
    their active body-part masks.

    Args:
        chunks: Ordered chunk mappings containing ``events`` IDs and ``mode``.
        events: Event mappings indexed by the IDs stored in each chunk.
        pred_by_id: Per-event predictions keyed by event ID. Each prediction provides
            ``pred_event_dura`` and may provide ``pred_event_dura_from_share``.
        total_base: Target sequence length in frames.
        min_gap: Minimum inter-chunk gap in frames.
        chunk_slack_ratio: Fraction of tail slack initially reserved for growing
            chunks, clamped to ``[0, 1]``. Remaining slack grows transitions.

    Returns:
        ``(chunk_durations, bundle)``. ``chunk_durations`` is the final integer frame
        duration of every chunk. ``bundle['schedule']`` contains starts, inclusive
        ends, gaps, and total length; ``bundle['meta']`` records all intermediate
        targets and slack allocations.
    """
    base_chunk_duras: List[int] = []
    share_chunk_targets: List[float] = []
    extra_needs: List[float] = []
    for chunk in chunks:
        event_ids = [int(x) for x in chunk.get("events", []) or []]
        base_event_duras = [
            max(1, int(round(float(pred_by_id[event_id]["pred_event_dura"]))))
            for event_id in event_ids
        ]
        share_event_duras = [
            float(
                pred_by_id[event_id].get("pred_event_dura_from_share")
                if pred_by_id[event_id].get("pred_event_dura_from_share") is not None
                else pred_by_id[event_id]["pred_event_dura"]
            )
            for event_id in event_ids
        ]
        base_chunk = max(base_event_duras) if base_event_duras else 1
        if str(chunk.get("mode", "serial")) == "parallel":
            share_chunk = max(share_event_duras) if share_event_duras else float(base_chunk)
        else:
            share_chunk = float(sum(share_event_duras)) if len(share_event_duras) > 1 else (share_event_duras[0] if share_event_duras else float(base_chunk))
        base_chunk_duras.append(int(base_chunk))
        share_chunk_targets.append(float(share_chunk))
        extra_needs.append(max(0.0, float(share_chunk) - float(base_chunk)))

    base_schedule = schedule_chunks(base_chunk_duras, min_gap=int(min_gap), total_base=int(total_base))
    tail_slack = int(base_schedule["tail_slack"])
    extra_need_total = float(sum(extra_needs))
    slack_ratio = min(1.0, max(0.0, float(chunk_slack_ratio)))
    if len(chunks) <= 1:
        chunk_slack_budget = min(int(tail_slack), max(0, int(round(extra_need_total))))
    else:
        target_chunk_budget = int(round(float(tail_slack) * slack_ratio))
        chunk_slack_budget = min(int(tail_slack), max(0, target_chunk_budget), max(0, int(round(extra_need_total))))
    extra_alloc = _allocate_integer_by_weights(chunk_slack_budget, extra_needs)
    final_chunk_duras = [int(base + extra) for base, extra in zip(base_chunk_duras, extra_alloc)]
    remaining_slack = max(0, int(tail_slack - chunk_slack_budget))
    gap_weights = _gap_transition_weights(chunks, events)
    gap_extra_alloc = _allocate_integer_by_weights(remaining_slack, gap_weights)
    final_schedule = schedule_chunks_with_gap_extras(
        final_chunk_duras,
        min_gap=int(min_gap),
        total_base=int(total_base),
        gap_extras=gap_extra_alloc,
    )
    meta = {
        "base_chunk_duras": [int(x) for x in base_chunk_duras],
        "share_chunk_targets": [float(x) for x in share_chunk_targets],
        "extra_needs": [float(x) for x in extra_needs],
        "extra_alloc": [int(x) for x in extra_alloc],
        "gap_weights": [float(x) for x in gap_weights],
        "gap_extra_alloc": [int(x) for x in gap_extra_alloc],
        "base_schedule": base_schedule,
        "chunk_slack_ratio": float(slack_ratio),
        "chunk_slack_budget": int(chunk_slack_budget),
        "gap_slack_budget": int(sum(gap_extra_alloc)),
        "redistributed_total": int(chunk_slack_budget + sum(gap_extra_alloc)),
        "redistribution_enabled": bool((chunk_slack_budget + sum(gap_extra_alloc)) > 0),
    }
    return final_chunk_duras, {"schedule": final_schedule, "meta": meta}


def _build_total_batch(caption: str) -> Dict[str, Any]:
    return {
        "captions": [str(caption)],
        "total_dura": torch.tensor([1.0], dtype=torch.float32),
        "names": [""],
        "line_indices": [-1],
    }


def _build_total_batch_multi(captions: Sequence[str]) -> Dict[str, Any]:
    clean = [str(c) for c in captions]
    n = len(clean)
    return {
        "captions": clean,
        "total_dura": torch.ones(n, dtype=torch.float32),
        "names": [""] * n,
        "line_indices": [-1] * n,
    }


def _sample_log_value(mu: torch.Tensor, sigma: torch.Tensor, do_sample: bool, temperature: float) -> torch.Tensor:
    if not do_sample or float(temperature) <= 0.0:
        return mu
    return mu + torch.randn_like(mu) * sigma * float(temperature)


def _load_text_total_model(cfg_path: str, ckpt_path: str, device: torch.device):
    """Load the text-level total-duration predictor and resolve its checkpoint.

    Args:
        cfg_path: Predictor configuration file.
        ckpt_path: Explicit checkpoint, or an empty/missing path to select the best
            checkpoint from the config's training log directory.
        device: Torch device on which to place the model.

    Returns:
        ``(config, model, resolved_checkpoint_path)`` with the model in eval mode.

    Raises:
        FileNotFoundError: If no usable checkpoint can be resolved.
        ValueError: If the checkpoint does not contain a state mapping.
    """
    cfg = get_config(cfg_path)
    resolved = _resolve_checkpoint_path(ckpt_path, str(cfg.TRAIN.LOG_DIR))
    model = TextTotalDuraPredictor(cfg).to(device)
    raw = torch.load(resolved, map_location="cpu")
    state = raw.get("state_dict", raw)
    if not isinstance(state, dict):
        raise ValueError(f"Invalid checkpoint format: {resolved}")
    state = _strip_module_prefix(state)
    model_state = {k[len("model."):]: v for k, v in state.items() if k.startswith("model.")}
    if not model_state:
        model_state = state
    model.load_state_dict(model_state, strict=False)
    model.eval()
    return cfg, model, resolved


def _try_load_text_total_model(cfg_path: str, ckpt_path: str, device: torch.device):
    try:
        return _load_text_total_model(cfg_path, ckpt_path, device)
    except FileNotFoundError:
        return get_config(cfg_path), None, ""


def _build_event_dura_v2_prior_stats(jsonl_path: str) -> Dict[str, Any]:
    jsonl_path = str(jsonl_path)
    if not os.path.exists(jsonl_path):
        raise FileNotFoundError(jsonl_path)
    by_verb: Dict[str, List[float]] = {}
    all_logs: List[float] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            for ev in rec.get("events", []) or []:
                verb = str(ev.get("verb", "")).strip().lower()
                prior_log = ev.get("verb_prior_log_dura", None)
                if not verb or prior_log is None:
                    continue
                val = float(prior_log)
                by_verb.setdefault(verb, []).append(val)
                all_logs.append(val)
    if not all_logs:
        raise RuntimeError(f"No valid prior stats found in {jsonl_path}")
    priors = {verb: float(statistics.median(vals)) for verb, vals in by_verb.items() if vals}
    counts = {verb: int(len(vals)) for verb, vals in by_verb.items() if vals}
    global_prior = float(statistics.median(all_logs))
    priors[UNKNOWN_VERB_KEY] = global_prior
    return {
        "verb_prior_log_dura": priors,
        "verb_counts": counts,
        "global_prior_log_dura": global_prior,
    }


def _load_event_model(cfg_path: str, ckpt_path: str, device: torch.device):
    """Load the configured legacy or v2 per-event duration predictor.

    Args:
        cfg_path: Event-duration predictor configuration file. Presence of
            ``DATA.TRAIN_JSONL`` selects the v2 sequence model; otherwise the legacy
            independent-event model is used.
        ckpt_path: Explicit checkpoint, or an empty/missing path to resolve from the
            configured training log directory.
        device: Torch device on which to place the model.

    Returns:
        ``(config, model, resolved_checkpoint_path, metadata)``. Metadata identifies
        the predictor kind and includes duration priors, their source, and the v2 verb
        vocabulary when applicable.

    Raises:
        FileNotFoundError: If model assets or prior data cannot be found.
        ValueError: If the checkpoint does not contain a state mapping.
    """
    cfg = get_config(cfg_path)
    resolved = _resolve_checkpoint_path(ckpt_path, str(cfg.TRAIN.LOG_DIR))
    use_v2 = hasattr(cfg.DATA, "TRAIN_JSONL")
    if use_v2:
        verb_vocab = build_event_dura_v2_verb_vocab(str(cfg.DATA.TRAIN_JSONL))
        model = EventDuraV2Predictor(cfg, verb_vocab=verb_vocab).to(device)
    else:
        model = EventDuraPredictor(cfg).to(device)
    raw = torch.load(resolved, map_location="cpu")
    state = raw.get("state_dict", raw)
    if not isinstance(state, dict):
        raise ValueError(f"Invalid checkpoint format: {resolved}")
    state = _strip_module_prefix(state)
    model_state = {k[len("model."):]: v for k, v in state.items() if k.startswith("model.")}
    if not model_state:
        model_state = state
    model.load_state_dict(model_state, strict=False)
    model.eval()
    if use_v2:
        prior_stats = _build_event_dura_v2_prior_stats(str(cfg.DATA.TRAIN_JSONL))
        meta = {
            "kind": "event_dura_v2",
            "prior_stats": prior_stats,
            "prior_source": str(cfg.DATA.TRAIN_JSONL),
            "verb_vocab": verb_vocab,
        }
    else:
        prior_stats = build_event_duration_prior_stats(str(cfg.DATA.TRAIN_CACHE))
        meta = {
            "kind": "legacy_event_dura",
            "prior_stats": prior_stats,
            "prior_source": str(cfg.DATA.TRAIN_CACHE),
            "verb_vocab": None,
        }
    return cfg, model, resolved, meta


def _parallel_chunk_has_conflict(chunk: Dict[str, Any], events: Sequence[Dict[str, Any]]) -> bool:
    if str(chunk.get("mode", "")) != "parallel":
        return False
    used = [False] * len(PART4_VOCAB)
    for event_id in chunk.get("events", []) or []:
        mask4 = _safe_active_parts_mask4(events[int(event_id)])
        for idx, flag in enumerate(mask4):
            if bool(flag) and used[idx]:
                return True
        for idx, flag in enumerate(mask4):
            used[idx] = bool(used[idx] or flag)
    return False


def _resolve_parallel_conflicts(chunks: Sequence[Dict[str, Any]], events: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Replace body-part-conflicting parallel chunks with serial singleton chunks.

    Parallel generation assumes each event owns disjoint PART4 body channels. If two
    events activate the same channel, this planner rule serializes them instead of
    asking downstream feature blending to resolve an ambiguous owner.

    Args:
        chunks: Ordered chunk mappings from ``build_chunks_from_events``.
        events: Event mappings indexed by each chunk's event IDs.

    Returns:
        New chunk mappings with contiguous ``chunk_id`` values. Preserved chunks carry
        ``conflict_fallback=False``; serialized replacements carry the original chunk
        ID and ``conflict_fallback=True``.
    """
    resolved: List[Dict[str, Any]] = []
    for chunk in chunks:
        base = dict(chunk)
        if not _parallel_chunk_has_conflict(base, events):
            base["conflict_fallback"] = False
            resolved.append(base)
            continue
        for event_id in base.get("events", []) or []:
            resolved.append(
                {
                    "chunk_id": -1,
                    "events": [int(event_id)],
                    "mode": "serial",
                    "source_relation": "parallel_conflict_fallback",
                    "conflict_fallback": True,
                    "original_chunk_id": int(base.get("chunk_id", -1)),
                }
            )
    for idx, chunk in enumerate(resolved):
        chunk["chunk_id"] = int(idx)
    return resolved


def _predict_total_dura(
    model: Optional[TextTotalDuraPredictor],
    caption: str,
    *,
    device: torch.device,
    do_sample: bool,
    temperature: float,
) -> Optional[Dict[str, float]]:
    if model is None:
        return None
    batch = _build_total_batch(caption)
    batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    with torch.no_grad():
        out = model(batch)
    mu = out["total_log_dura_mu"][0]
    sigma = out["total_log_dura_sigma"][0]
    chosen = _sample_log_value(mu, sigma, do_sample=do_sample, temperature=temperature)
    return {
        "pred_total_dura": float(torch.exp(chosen).item()),
        "pred_total_dura_mu": float(torch.exp(mu).item()),
        "pred_total_log_sigma": float(torch.log(sigma).item()),
        "sampled": bool(do_sample),
        "temperature": float(temperature),
        "duration_unit": DURATION_UNIT,
    }


def _predict_total_dura_batch(
    model: Optional[TextTotalDuraPredictor],
    captions: Sequence[str],
    *,
    device: torch.device,
    do_sample: bool,
    temperature: float,
) -> List[Optional[Dict[str, float]]]:
    """Predict total frame counts for a batch of captions.

    Args:
        model: Loaded total-duration predictor, or ``None`` when callers supply total
            durations explicitly.
        captions: Text descriptions to predict in one forward pass.
        device: Model device.
        do_sample: Whether to sample in log-duration space instead of using its mean.
        temperature: Multiplier on predicted log-space standard deviation. Values at
            or below zero disable sampling.

    Returns:
        One prediction mapping per caption, or ``None`` entries when ``model`` is
        absent. Durations are in frames; mappings also record the log-space sigma and
        sampling settings.
    """
    captions = [str(c) for c in captions]
    if model is None:
        return [None] * len(captions)
    if not captions:
        return []
    batch = _build_total_batch_multi(captions)
    batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    with torch.no_grad():
        out = model(batch)
    mu = out["total_log_dura_mu"]
    sigma = out["total_log_dura_sigma"]
    chosen = _sample_log_value(mu, sigma, do_sample=do_sample, temperature=temperature)
    preds: List[Optional[Dict[str, float]]] = []
    for idx in range(len(captions)):
        preds.append(
            {
                "pred_total_dura": float(torch.exp(chosen[idx]).item()),
                "pred_total_dura_mu": float(torch.exp(mu[idx]).item()),
                "pred_total_log_sigma": float(torch.log(sigma[idx]).item()),
                "sampled": bool(do_sample),
                "temperature": float(temperature),
                "duration_unit": DURATION_UNIT,
            }
        )
    return preds


def _predict_event_dura_legacy(
    model: EventDuraPredictor,
    prior_stats: Dict[str, Any],
    caption: str,
    event: Dict[str, Any],
    *,
    device: torch.device,
    do_sample: bool,
    temperature: float,
) -> Dict[str, float]:
    prior_log_dura = float(resolve_verb_prior_log_dura(prior_stats, event.get("verb", "")))
    batch = collate_event_dura_records(
        [{
            "name": "",
            "source_line_idx": -1,
            "caption": str(caption),
            "event": event,
            "verb": str(event.get("verb", "")),
            "event_dura": 1.0,
            "verb_prior_log_dura": prior_log_dura,
        }],
        verb_to_idx=model.verb_to_idx,
        unk_verb_idx=model.unk_verb_idx,
    )
    batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    with torch.no_grad():
        out = model(batch)
    mu = out["event_log_dura_mu"][0]
    delta = out["event_log_dura_delta"][0]
    prior_log = out["verb_prior_log_dura"][0]
    return {
        "pred_event_dura": float(torch.exp(mu).item()),
        "pred_event_dura_mu": float(torch.exp(mu).item()),
        "pred_event_dura_prior": float(torch.exp(prior_log).item()),
        "pred_event_log_delta": float(delta.item()),
        "sampled": False,
        "sampling_supported": False,
        "temperature": float(temperature),
        "duration_unit": DURATION_UNIT,
        "pred_event_share": None,
        "pred_event_dura_from_share": None,
    }


def _build_event_dura_v2_infer_record(
    caption: str,
    events: Sequence[Dict[str, Any]],
    *,
    total_dura_gt: int,
    prior_stats: Mapping[str, Any],
) -> Dict[str, Any]:
    seq_events: List[Dict[str, Any]] = []
    for event in events:
        seq_events.append(
            {
                "verb": str(event.get("verb", "")),
                "relation_to_prev": str(event.get("relation_to_prev") or "none"),
                "modifier_text": str(event.get("modifier_text", "")),
                "slots": dict(event.get("slots", {}) or {}),
                "parts_hint": list(event.get("parts_hint", []) or []),
                "active_parts_mask4": [bool(x) for x in _safe_active_parts_mask4(event)],
                "effective_event_dura": 1,
                "verb_prior_log_dura": float(resolve_verb_prior_log_dura(prior_stats, event.get("verb", ""))),
            }
        )
    return {
        "caption": str(caption),
        "total_dura_gt": int(max(1, total_dura_gt)),
        "events": seq_events,
    }


def _predict_event_dura_v2(
    model: EventDuraV2Predictor,
    verb_vocab: Mapping[str, Any],
    prior_stats: Dict[str, Any],
    caption: str,
    events: Sequence[Dict[str, Any]],
    *,
    total_dura_gt: int,
    device: torch.device,
) -> List[Dict[str, Any]]:
    rec = _build_event_dura_v2_infer_record(
        caption,
        events,
        total_dura_gt=int(total_dura_gt),
        prior_stats=prior_stats,
    )
    batch = collate_event_dura_v2_records(
        [rec],
        verb_to_idx=dict(verb_vocab["verb_to_idx"]),
        unk_verb_idx=int(verb_vocab["unk_idx"]),
    )
    batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    with torch.no_grad():
        out = model(batch)

    event_mask = batch["event_mask"][0]
    pred_delta = out["event_log_dura_delta"][0]
    pred_share_logits = out["event_share_logits"][0]
    prior_log = batch["verb_prior_log_dura"][0]
    pred_log = prior_log + pred_delta
    pred_dura = torch.exp(pred_log)
    masked_logits = pred_share_logits.masked_fill(~event_mask, -1e9)
    pred_share = torch.softmax(masked_logits, dim=0)
    pred_share_dura = pred_share * float(total_dura_gt)

    out_list: List[Dict[str, Any]] = []
    valid_indices = torch.nonzero(event_mask, as_tuple=False).squeeze(-1).tolist()
    for idx in valid_indices:
        out_list.append(
            {
                "event_id": int(idx),
                "pred_event_dura": float(pred_dura[idx].item()),
                "pred_event_dura_mu": float(pred_dura[idx].item()),
                "pred_event_dura_prior": float(torch.exp(prior_log[idx]).item()),
                "pred_event_log_delta": float(pred_delta[idx].item()),
                "pred_event_share": float(pred_share[idx].item()),
                "pred_event_dura_from_share": float(pred_share_dura[idx].item()),
                "sampled": False,
                "sampling_supported": False,
                "temperature": 0.0,
                "duration_unit": DURATION_UNIT,
            }
        )
    return out_list


def _predict_event_dura_v2_batch(
    model: EventDuraV2Predictor,
    verb_vocab: Mapping[str, Any],
    prior_stats: Dict[str, Any],
    captions: Sequence[str],
    events_per_record: Sequence[Sequence[Dict[str, Any]]],
    *,
    total_dura_gt_list: Sequence[int],
    device: torch.device,
) -> List[List[Dict[str, Any]]]:
    """Predict absolute and total-relative durations with the v2 sequence model.

    Args:
        model: Loaded v2 event-duration predictor.
        verb_vocab: Mapping containing ``verb_to_idx`` and ``unk_idx``.
        prior_stats: Per-verb log-duration priors.
        captions: One caption per input sequence.
        events_per_record: Parsed event sequence aligned with each caption.
        total_dura_gt_list: Total frame budget used to convert predicted event shares
            into absolute frame targets.
        device: Model device.

    Returns:
        Per-sequence lists of prediction mappings. Each mapping contains an event ID,
        prior-adjusted duration in frames, predicted share, share-derived duration,
        and provenance fields used by the serialized plan.
    """
    if not captions:
        return []
    records = [
        _build_event_dura_v2_infer_record(
            str(caption),
            list(events),
            total_dura_gt=int(total_dura_gt),
            prior_stats=prior_stats,
        )
        for caption, events, total_dura_gt in zip(captions, events_per_record, total_dura_gt_list)
    ]
    batch = collate_event_dura_v2_records(
        records,
        verb_to_idx=dict(verb_vocab["verb_to_idx"]),
        unk_verb_idx=int(verb_vocab["unk_idx"]),
    )
    batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    with torch.no_grad():
        out = model(batch)

    event_mask = batch["event_mask"]
    pred_delta = out["event_log_dura_delta"]
    pred_share_logits = out["event_share_logits"]
    prior_log = batch["verb_prior_log_dura"]
    pred_log = prior_log + pred_delta
    pred_dura = torch.exp(pred_log)
    masked_logits = pred_share_logits.masked_fill(~event_mask, -1e9)
    pred_share = torch.softmax(masked_logits, dim=1)
    target_mass_sum = batch["total_dura_gt"].view(-1, 1).clamp_min(1.0)
    pred_share_dura = pred_share * target_mass_sum

    out_all: List[List[Dict[str, Any]]] = []
    for rec_idx in range(len(records)):
        rec_out: List[Dict[str, Any]] = []
        valid_indices = torch.nonzero(event_mask[rec_idx], as_tuple=False).squeeze(-1).tolist()
        for idx in valid_indices:
            rec_out.append(
                {
                    "event_id": int(idx),
                    "pred_event_dura": float(pred_dura[rec_idx, idx].item()),
                    "pred_event_dura_mu": float(pred_dura[rec_idx, idx].item()),
                    "pred_event_dura_prior": float(torch.exp(prior_log[rec_idx, idx]).item()),
                    "pred_event_log_delta": float(pred_delta[rec_idx, idx].item()),
                    "pred_event_share": float(pred_share[rec_idx, idx].item()),
                    "pred_event_dura_from_share": float(pred_share_dura[rec_idx, idx].item()),
                    "sampled": False,
                    "sampling_supported": False,
                    "temperature": 0.0,
                    "duration_unit": DURATION_UNIT,
                }
            )
        out_all.append(rec_out)
    return out_all


def _predict_event_dura_legacy_batch(
    model: EventDuraPredictor,
    prior_stats: Dict[str, Any],
    captions: Sequence[str],
    events_per_record: Sequence[Sequence[Dict[str, Any]]],
    *,
    device: torch.device,
    do_sample: bool,
    temperature: float,
) -> List[List[Dict[str, Any]]]:
    flat_records: List[Dict[str, Any]] = []
    flat_owner: List[Tuple[int, int]] = []
    for rec_idx, (caption, events) in enumerate(zip(captions, events_per_record)):
        for event in events:
            prior_log_dura = float(resolve_verb_prior_log_dura(prior_stats, event.get("verb", "")))
            flat_records.append(
                {
                    "name": "",
                    "source_line_idx": rec_idx,
                    "caption": str(caption),
                    "event": dict(event),
                    "verb": str(event.get("verb", "")),
                    "event_dura": 1.0,
                    "verb_prior_log_dura": prior_log_dura,
                }
            )
            flat_owner.append((int(rec_idx), int(event.get("event_id", len(flat_owner)))))

    if not flat_records:
        return [[] for _ in captions]

    batch = collate_event_dura_records(
        flat_records,
        verb_to_idx=model.verb_to_idx,
        unk_verb_idx=model.unk_verb_idx,
    )
    batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    with torch.no_grad():
        out = model(batch)

    mu = out["event_log_dura_mu"]
    delta = out["event_log_dura_delta"]
    prior_log = out["verb_prior_log_dura"]
    chosen = _sample_log_value(mu, out["event_log_dura_sigma"], do_sample=do_sample, temperature=temperature) if "event_log_dura_sigma" in out else mu

    out_all: List[List[Dict[str, Any]]] = [[] for _ in captions]
    for flat_idx, (rec_idx, event_id) in enumerate(flat_owner):
        out_all[rec_idx].append(
            {
                "event_id": int(event_id),
                "pred_event_dura": float(torch.exp(chosen[flat_idx]).item()),
                "pred_event_dura_mu": float(torch.exp(mu[flat_idx]).item()),
                "pred_event_dura_prior": float(torch.exp(prior_log[flat_idx]).item()),
                "pred_event_log_delta": float(delta[flat_idx].item()),
                "pred_event_share": None,
                "pred_event_dura_from_share": None,
                "sampled": bool(do_sample),
                "sampling_supported": "event_log_dura_sigma" in out,
                "temperature": float(temperature),
                "duration_unit": DURATION_UNIT,
            }
        )
    for rec_out in out_all:
        rec_out.sort(key=lambda x: int(x["event_id"]))
    return out_all


def _finalize_event_sequence_plan(
    *,
    text: str,
    record,
    ordered_events: Sequence[Dict[str, Any]],
    chunks: Sequence[Dict[str, Any]],
    pred_by_id: Mapping[int, Dict[str, Any]],
    total_cfg_path: str,
    event_cfg_path: str,
    total_ckpt: str,
    event_ckpt: str,
    event_meta: Mapping[str, Any],
    given_total_dura: Optional[int],
    total_pred: Optional[Mapping[str, Any]],
    total_base: int,
    min_gap_dura: int,
    chunk_slack_ratio: float,
    sample_total: bool,
    sample_event: bool,
    total_temperature: float,
    event_temperature: float,
    seed: int,
) -> Dict[str, Any]:
    """Materialize one parsed/predicted sequence as the public frame-plan contract.

    Args:
        text: Original free-text input.
        record: Parser record providing caption and source metadata.
        ordered_events: Parsed event mappings indexed by ``event_id``.
        chunks: Conflict-resolved serial/parallel chunks.
        pred_by_id: Duration prediction mapping keyed by event ID.
        total_cfg_path: Total-duration model config recorded for provenance.
        event_cfg_path: Event-duration model config recorded for provenance.
        total_ckpt: Resolved total-duration checkpoint path, possibly empty when a
            total duration was supplied and no checkpoint exists.
        event_ckpt: Resolved event-duration checkpoint path.
        event_meta: Event-model kind and prior-source metadata.
        given_total_dura: Caller-supplied total frames, or ``None`` when predicted.
        total_pred: Total-duration prediction mapping, or ``None`` if unavailable.
        total_base: Effective total frame budget before scheduling constraints.
        min_gap_dura: Minimum inter-chunk gap in frames.
        chunk_slack_ratio: Fraction of slack reserved for chunk growth.
        sample_total: Whether total duration was sampled.
        sample_event: Whether legacy event durations were sampled.
        total_temperature: Total-duration sampling temperature.
        event_temperature: Event-duration sampling temperature.
        seed: Torch RNG seed associated with the plan.

    Returns:
        JSON-serializable plan with parser/predictor provenance, sampling metadata,
        total prediction, schedule diagnostics, ``chunks``, and ``event_plan``.
        ``seg_frames`` and ``*_idx`` ends are inclusive; ``end_frame_exclusive`` is
        provided explicitly for slicing. All durations and positions are in frames.
    """
    chunk_duras, schedule_bundle = _plan_chunk_durations_with_share(
        chunks,
        ordered_events,
        pred_by_id,
        total_base=int(total_base),
        min_gap=int(min_gap_dura),
        chunk_slack_ratio=float(chunk_slack_ratio),
    )
    schedule = schedule_bundle["schedule"]
    schedule_meta = schedule_bundle["meta"]

    chunk_plan: List[Dict[str, Any]] = []
    event_plan: List[Dict[str, Any]] = []
    for chunk_idx, chunk in enumerate(chunks):
        chunk_start = int(schedule["chunk_starts"][chunk_idx])
        chunk_end = int(schedule["chunk_ends"][chunk_idx])
        chunk_dura = int(schedule["chunk_duras"][chunk_idx])
        chunk_mask = [False] * len(PART4_VOCAB)
        for event_id in chunk["events"]:
            event = ordered_events[int(event_id)]
            pred = pred_by_id[int(event_id)]
            base_event_dura = max(1, int(round(float(pred["pred_event_dura"]))))
            if str(chunk.get("mode", "serial")) == "serial" and len(chunk.get("events", []) or []) == 1:
                event_dura = int(chunk_dura)
            else:
                base_chunk_dura = max(
                    1,
                    max(
                        max(1, int(round(float(pred_by_id[int(ev_id)]["pred_event_dura"]))))
                        for ev_id in chunk.get("events", []) or [event_id]
                    ),
                )
                scale = float(chunk_dura) / float(base_chunk_dura) if base_chunk_dura > 0 else 1.0
                event_dura = min(int(chunk_dura), max(base_event_dura, int(round(float(base_event_dura) * scale))))
            event_start = int(chunk_start)
            event_end = int(chunk_start + event_dura - 1)
            mask4 = _safe_active_parts_mask4(event)
            for i, flag in enumerate(mask4):
                chunk_mask[i] = bool(chunk_mask[i] or flag)
            start_frame, end_frame_exclusive = _frame_interval_from_frame_span(event_start, event_end)
            event_plan.append(
                {
                    "event_id": int(event["event_id"]),
                    "verb": str(event.get("verb", "")),
                    "trigger_lemma": str(event.get("trigger_lemma", "")),
                    "relation_to_prev": str(event.get("relation_to_prev") or "none"),
                    "local_text": str(event.get("local_text", "")),
                    "modifier_text": str(event.get("modifier_text", "")),
                    "slots": dict(event.get("slots", {}) or {}),
                    "parts_hint": list(event.get("parts_hint", []) or []),
                    "active_parts_mask4": [bool(x) for x in mask4],
                    "active_parts": _active_part_names(mask4),
                    "chunk_id": int(chunk_idx),
                    "chunk_mode": str(chunk.get("mode", "serial")),
                    "start_frame_idx": int(event_start),
                    "end_frame_idx_inclusive": int(event_end),
                    "seg_frames": [int(event_start), int(event_end)],
                    "event_dura": int(event_dura),
                    "pred_event_dura_mu": float(pred["pred_event_dura_mu"]),
                    "pred_event_dura_prior": float(pred["pred_event_dura_prior"]),
                    "pred_event_log_delta": float(pred["pred_event_log_delta"]),
                    "pred_event_share": None if pred.get("pred_event_share") is None else float(pred["pred_event_share"]),
                    "pred_event_dura_from_share": None if pred.get("pred_event_dura_from_share") is None else float(pred["pred_event_dura_from_share"]),
                    "base_pred_event_dura": int(base_event_dura),
                    "sampling_supported": bool(pred.get("sampling_supported", False)),
                    "chunk_start_frame_idx": int(chunk_start),
                    "chunk_end_frame_idx_inclusive": int(chunk_end),
                    "start_frame": int(start_frame),
                    "end_frame_exclusive": int(end_frame_exclusive),
                    "num_frames": int(end_frame_exclusive - start_frame),
                    "duration_unit": DURATION_UNIT,
                }
            )
        chunk_start_frame, chunk_end_frame_exclusive = _frame_interval_from_frame_span(chunk_start, chunk_end)
        chunk_plan.append(
            {
                "chunk_id": int(chunk_idx),
                "mode": str(chunk.get("mode", "serial")),
                "source_relation": str(chunk.get("source_relation", "none")),
                "conflict_fallback": bool(chunk.get("conflict_fallback", False)),
                "events": [int(x) for x in chunk.get("events", []) or []],
                "chunk_dura": int(chunk_dura),
                "base_chunk_dura": int(schedule_meta["base_chunk_duras"][chunk_idx]),
                "share_chunk_target_dura": float(schedule_meta["share_chunk_targets"][chunk_idx]),
                "slack_alloc_frames": int(schedule_meta["extra_alloc"][chunk_idx]),
                "gap_after_frames": 0 if chunk_idx >= len(schedule["chunk_duras"]) - 1 else int(schedule["gap_frames"][chunk_idx]),
                "gap_after_extra_frames": 0 if chunk_idx >= len(schedule["chunk_duras"]) - 1 else int(schedule["gap_extras"][chunk_idx]),
                "start_frame_idx": int(chunk_start),
                "end_frame_idx_inclusive": int(chunk_end),
                "seg_frames": [int(chunk_start), int(chunk_end)],
                "active_parts_mask4": [bool(x) for x in chunk_mask],
                "active_parts": _active_part_names(chunk_mask),
                "start_frame": int(chunk_start_frame),
                "end_frame_exclusive": int(chunk_end_frame_exclusive),
                "num_frames": int(chunk_end_frame_exclusive - chunk_start_frame),
                "duration_unit": DURATION_UNIT,
            }
        )

    event_plan.sort(key=lambda x: (int(x["start_frame_idx"]), int(x["event_id"])))
    for plan_idx, item in enumerate(event_plan):
        item["plan_index"] = int(plan_idx)

    return {
        "text": str(text),
        "caption": str(record.caption),
        "parser_meta": {
            "file_id": record.file_id,
            "line_idx": record.line_idx,
            "f_tag": record.f_tag,
            "to_tag": record.to_tag,
        },
        "predictor_meta": {
            "total_cfg_path": str(total_cfg_path),
            "event_cfg_path": str(event_cfg_path),
            "total_ckpt_path": str(total_ckpt),
            "event_ckpt_path": str(event_ckpt),
            "event_model_kind": str(event_meta["kind"]),
            "event_prior_source": str(event_meta["prior_source"]),
        },
        "sampling": {
            "seed": int(seed),
            "sample_total": bool(sample_total),
            "sample_event": bool(sample_event),
            "total_temperature": float(total_temperature),
            "event_temperature": float(event_temperature),
        },
        "total_prediction": {
            "given_total_dura": None if given_total_dura is None else int(given_total_dura),
            "total_source": "given" if given_total_dura is not None else "predicted",
            "pred_total_dura": None if total_pred is None else float(total_pred["pred_total_dura"]),
            "pred_total_dura_mu": None if total_pred is None else float(total_pred["pred_total_dura_mu"]),
            "pred_total_log_sigma": None if total_pred is None else float(total_pred["pred_total_log_sigma"]),
            "total_base_dura": int(total_base),
            "duration_unit": DURATION_UNIT,
        },
        "schedule": {
            "min_gap_frames": int(min_gap_dura),
            "min_required_frames": int(schedule["min_required_dura"]),
            "total_frames": int(schedule["total_dura"]),
            "tail_slack_frames": int(schedule["tail_slack"]),
            "base_min_required_frames": int(schedule_meta["base_schedule"]["min_required_dura"]),
            "base_tail_slack_frames": int(schedule_meta["base_schedule"]["tail_slack"]),
            "redistributed_slack_frames": int(schedule_meta["redistributed_total"]),
            "redistributed_to_chunks_frames": int(schedule_meta["chunk_slack_budget"]),
            "redistributed_to_gaps_frames": int(schedule_meta["gap_slack_budget"]),
            "chunk_slack_ratio": float(schedule_meta["chunk_slack_ratio"]),
            "gap_frames": [int(x) for x in schedule["gap_frames"]],
            "gap_extra_frames": [int(x) for x in schedule["gap_extras"]],
            "slack_redistribution_enabled": bool(schedule_meta["redistribution_enabled"]),
            "duration_unit": DURATION_UNIT,
        },
        "chunks": chunk_plan,
        "event_plan": event_plan,
    }


class PlanningModels:
    """Preloaded planner runtime reused across batched planning calls.

    Attributes:
        total_model: Optional text-level total-duration predictor.
        event_model: Legacy or v2 per-event duration predictor.
        event_meta: Predictor kind, duration priors, and optional verb vocabulary.
        total_ckpt: Resolved total-duration checkpoint path, possibly empty.
        event_ckpt: Resolved event-duration checkpoint path.
        dev: Torch device holding both predictors.
    """
    __slots__ = ("total_model", "event_model", "event_meta", "total_ckpt", "event_ckpt", "dev")

    def __init__(self, total_model, event_model, event_meta, total_ckpt: str, event_ckpt: str, dev):
        self.total_model = total_model
        self.event_model = event_model
        self.event_meta = event_meta
        self.total_ckpt = total_ckpt
        self.event_ckpt = event_ckpt
        self.dev = dev


def load_planning_models(
    total_cfg_path: str,
    event_cfg_path: str,
    total_ckpt_path: str = "",
    event_ckpt_path: str = "",
    device: str = "cuda",
) -> "PlanningModels":
    """Load a reusable total/event-duration predictor bundle.

    Args:
        total_cfg_path: Text total-duration predictor configuration.
        event_cfg_path: Legacy or v2 event-duration predictor configuration.
        total_ckpt_path: Explicit total-duration checkpoint, or empty for automatic
            resolution. A missing checkpoint is allowed in this preload path.
        event_ckpt_path: Explicit event-duration checkpoint, or empty for automatic
            resolution.
        device: Requested torch device. ``cuda`` falls back to CPU when unavailable.

    Returns:
        Preloaded models and their resolved metadata. Pass the object as
        ``_preloaded_models`` to :func:`build_event_sequence_plans_batched`.
    """
    dev = torch.device(device if (str(device).lower() != "cuda" or torch.cuda.is_available()) else "cpu")
    _, total_model, total_ckpt = _try_load_text_total_model(total_cfg_path, total_ckpt_path, dev)
    _, event_model, event_ckpt, event_meta = _load_event_model(event_cfg_path, event_ckpt_path, dev)
    return PlanningModels(total_model, event_model, event_meta, str(total_ckpt), str(event_ckpt), dev)


def build_event_sequence_plans_batched(
    text_records: Sequence[Mapping[str, Any]],
    *,
    total_cfg_path: str,
    event_cfg_path: str,
    total_ckpt_path: str = "",
    event_ckpt_path: str = "",
    _preloaded_models: "Optional[PlanningModels]" = None,
    min_gap_dura: int = DEFAULT_MIN_GAP_FRAMES,
    chunk_slack_ratio: float = 0.5,
    sample_total: bool = False,
    sample_event: bool = False,
    total_temperature: float = 1.0,
    event_temperature: float = 1.0,
    seed: int = 42,
    device: str = "cuda",
) -> List[Dict[str, Any]]:
    """Build frame-level event plans for several free-text inputs in shared batches.

    This is the high-throughput public planning interface used by batched free-text
    generation. Parsing and conflict resolution remain per record, while total- and
    event-duration inference are batched. Random sampling, when supported by the
    selected predictor, is deterministic for ``seed``.

    Args:
        text_records: Sequence of mappings with required non-empty ``text`` and
            optional ``given_total_dura`` (frames) and ``name`` fields.
        total_cfg_path: Text total-duration predictor configuration.
        event_cfg_path: Legacy or v2 event-duration predictor configuration.
        total_ckpt_path: Explicit total-duration checkpoint, or empty for automatic
            resolution.
        event_ckpt_path: Explicit event-duration checkpoint, or empty for automatic
            resolution.
        _preloaded_models: Optional bundle from :func:`load_planning_models`; avoids
            repeated checkpoint I/O and determines the actual model device.
        min_gap_dura: Minimum inter-chunk gap in frames. Defaults to 10, the fixed
            long-text planning protocol value.
        chunk_slack_ratio: Fraction of available slack allocated to chunk growth
            before transition gaps, clamped to ``[0, 1]`` downstream.
        sample_total: Sample total log duration instead of using its predicted mean.
        sample_event: Sample legacy per-event log durations when the model exposes a
            sigma. The v2 predictor is deterministic.
        total_temperature: Total log-duration sampling scale.
        event_temperature: Legacy event log-duration sampling scale.
        seed: Torch CPU/CUDA RNG seed.
        device: Requested device when models are not preloaded; unavailable CUDA
            falls back to CPU.

    Returns:
        One JSON-serializable plan per input, in input order. Each plan contains
        inclusive/exclusive frame windows, chunk modes, active parts, duration-model
        outputs, slack allocation, provenance, and ``batch_meta``.

    Raises:
        ValueError: If a record has empty ``text``.
        RuntimeError: If parsing yields no motion event or neither a predicted nor a
            supplied total duration is available.
    """
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    if _preloaded_models is not None:
        total_model = _preloaded_models.total_model
        event_model = _preloaded_models.event_model
        event_meta  = _preloaded_models.event_meta
        total_ckpt  = _preloaded_models.total_ckpt
        event_ckpt  = _preloaded_models.event_ckpt
        dev         = _preloaded_models.dev
    else:
        dev = torch.device(device if (str(device).lower() != "cuda" or torch.cuda.is_available()) else "cpu")
        _, total_model, total_ckpt = _try_load_text_total_model(total_cfg_path, total_ckpt_path, dev)
        _, event_model, event_ckpt, event_meta = _load_event_model(event_cfg_path, event_ckpt_path, dev)

    parsed: List[Dict[str, Any]] = []
    captions: List[str] = []
    for rec in text_records:
        text = str(rec.get("text", "")).strip()
        if not text:
            raise ValueError("Each batch text record must contain non-empty 'text'")
        parser_record, motion_events = parse_motion_text_events(text)
        if not motion_events:
            raise RuntimeError(f"No motion events extracted from input text: {text}")
        ordered_events, chunks = build_chunks_from_events([ev.to_dict() for ev in motion_events])
        chunks = _resolve_parallel_conflicts(chunks, ordered_events)
        parsed.append(
            {
                "input": dict(rec),
                "text": text,
                "record": parser_record,
                "ordered_events": ordered_events,
                "chunks": chunks,
            }
        )
        captions.append(str(parser_record.caption))

    total_preds = _predict_total_dura_batch(
        total_model,
        captions,
        device=dev,
        do_sample=sample_total,
        temperature=total_temperature,
    )

    total_bases: List[int] = []
    for idx, rec in enumerate(parsed):
        given_total = rec["input"].get("given_total_dura", None)
        if given_total is not None:
            total_bases.append(max(1, int(given_total)))
        else:
            pred = total_preds[idx]
            if pred is None:
                raise RuntimeError("A total duration predictor or given_total_dura is required.")
            total_bases.append(max(1, int(round(float(pred["pred_total_dura"])))))

    events_per_record = [rec["ordered_events"] for rec in parsed]
    if str(event_meta["kind"]) == "event_dura_v2":
        event_predictions_all = _predict_event_dura_v2_batch(
            model=event_model,
            verb_vocab=event_meta["verb_vocab"],
            prior_stats=event_meta["prior_stats"],
            captions=captions,
            events_per_record=events_per_record,
            total_dura_gt_list=total_bases,
            device=dev,
        )
    else:
        event_predictions_all = _predict_event_dura_legacy_batch(
            model=event_model,
            prior_stats=event_meta["prior_stats"],
            captions=captions,
            events_per_record=events_per_record,
            device=dev,
            do_sample=sample_event,
            temperature=event_temperature,
        )

    plans: List[Dict[str, Any]] = []
    for idx, rec in enumerate(parsed):
        pred_by_id = {int(x["event_id"]): x for x in event_predictions_all[idx]}
        plan = _finalize_event_sequence_plan(
            text=str(rec["text"]),
            record=rec["record"],
            ordered_events=rec["ordered_events"],
            chunks=rec["chunks"],
            pred_by_id=pred_by_id,
            total_cfg_path=total_cfg_path,
            event_cfg_path=event_cfg_path,
            total_ckpt=str(total_ckpt),
            event_ckpt=str(event_ckpt),
            event_meta=event_meta,
            given_total_dura=rec["input"].get("given_total_dura", None),
            total_pred=total_preds[idx],
            total_base=int(total_bases[idx]),
            min_gap_dura=int(min_gap_dura),
            chunk_slack_ratio=float(chunk_slack_ratio),
            sample_total=bool(sample_total),
            sample_event=bool(sample_event),
            total_temperature=float(total_temperature),
            event_temperature=float(event_temperature),
            seed=int(seed),
        )
        plan["batch_meta"] = {
            "input_index": int(idx),
            "name": str(rec["input"].get("name", "")).strip(),
        }
        plans.append(plan)
    return plans


def build_event_sequence_plan(
    text: str,
    *,
    total_cfg_path: str,
    event_cfg_path: str,
    total_ckpt_path: str = "",
    event_ckpt_path: str = "",
    given_total_dura: Optional[int] = None,
    min_gap_dura: int = DEFAULT_MIN_GAP_FRAMES,
    chunk_slack_ratio: float = 0.5,
    sample_total: bool = False,
    sample_event: bool = False,
    total_temperature: float = 1.0,
    event_temperature: float = 1.0,
    seed: int = 42,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Build one frame-level event plan from a free-text description.

    Args:
        text: Non-empty free-text motion description.
        total_cfg_path: Text total-duration predictor configuration.
        event_cfg_path: Legacy or v2 event-duration predictor configuration.
        total_ckpt_path: Explicit total-duration checkpoint, or empty for automatic
            resolution.
        event_ckpt_path: Explicit event-duration checkpoint, or empty for automatic
            resolution.
        given_total_dura: Optional total sequence length in frames. When supplied, a
            missing total-duration checkpoint is tolerated and the supplied value is
            authoritative.
        min_gap_dura: Minimum inter-chunk gap in frames. Defaults to 10, the fixed
            long-text planning protocol value.
        chunk_slack_ratio: Fraction of tail slack initially assigned to chunk growth.
        sample_total: Whether to sample the total log duration.
        sample_event: Whether to sample legacy event log durations when supported.
        total_temperature: Total-duration sampling scale.
        event_temperature: Legacy event-duration sampling scale.
        seed: Torch CPU/CUDA RNG seed.
        device: Requested model device; unavailable CUDA falls back to CPU.

    Returns:
        JSON-serializable plan containing schedule metadata, serial/parallel chunks,
        and an ``event_plan`` with frame-unit intervals. ``seg_frames`` ends are
        inclusive and ``end_frame_exclusive`` is suitable for Python slicing.

    Raises:
        RuntimeError: If no event can be parsed or no total duration is available.
        FileNotFoundError: If required model assets cannot be resolved.
    """
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    dev = torch.device(device if (str(device).lower() != "cuda" or torch.cuda.is_available()) else "cpu")
    if given_total_dura is None:
        _, total_model, total_ckpt = _load_text_total_model(total_cfg_path, total_ckpt_path, dev)
    else:
        _, total_model, total_ckpt = _try_load_text_total_model(total_cfg_path, total_ckpt_path, dev)
    _, event_model, event_ckpt, event_meta = _load_event_model(event_cfg_path, event_ckpt_path, dev)

    record, motion_events = parse_motion_text_events(text)
    if not motion_events:
        raise RuntimeError("No motion events extracted from input text.")

    ordered_events, chunks = build_chunks_from_events([ev.to_dict() for ev in motion_events])
    chunks = _resolve_parallel_conflicts(chunks, ordered_events)

    total_pred = _predict_total_dura(
        total_model,
        record.caption,
        device=dev,
        do_sample=sample_total,
        temperature=total_temperature,
    )
    if given_total_dura is None and total_pred is None:
        raise RuntimeError("A total duration predictor or given_total_dura is required.")

    if given_total_dura is not None:
        total_base = max(1, int(given_total_dura))
        total_source = "given"
    else:
        total_base = max(1, int(round(float(total_pred["pred_total_dura"]))))
        total_source = "predicted"

    event_predictions: List[Dict[str, Any]] = []
    if str(event_meta["kind"]) == "event_dura_v2":
        event_predictions = _predict_event_dura_v2(
            model=event_model,
            verb_vocab=event_meta["verb_vocab"],
            prior_stats=event_meta["prior_stats"],
            caption=record.caption,
            events=ordered_events,
            total_dura_gt=int(total_base),
            device=dev,
        )
    else:
        for event in ordered_events:
            pred = _predict_event_dura_legacy(
                event_model,
                event_meta["prior_stats"],
                record.caption,
                event,
                device=dev,
                do_sample=sample_event,
                temperature=event_temperature,
            )
            event_predictions.append(
                {
                    "event_id": int(event["event_id"]),
                    "pred_event_dura": float(pred["pred_event_dura"]),
                    "pred_event_dura_mu": float(pred["pred_event_dura_mu"]),
                    "pred_event_dura_prior": float(pred["pred_event_dura_prior"]),
                    "pred_event_log_delta": float(pred["pred_event_log_delta"]),
                    "pred_event_share": pred.get("pred_event_share"),
                    "pred_event_dura_from_share": pred.get("pred_event_dura_from_share"),
                    "sampling_supported": bool(pred.get("sampling_supported", False)),
                    "sampled": bool(pred["sampled"]),
                    "temperature": float(pred["temperature"]),
                    "duration_unit": str(pred.get("duration_unit", DURATION_UNIT)),
                }
            )

    pred_by_id = {int(x["event_id"]): x for x in event_predictions}
    chunk_duras, schedule_bundle = _plan_chunk_durations_with_share(
        chunks,
        ordered_events,
        pred_by_id,
        total_base=int(total_base),
        min_gap=int(min_gap_dura),
        chunk_slack_ratio=float(chunk_slack_ratio),
    )
    schedule = schedule_bundle["schedule"]
    schedule_meta = schedule_bundle["meta"]

    chunk_plan: List[Dict[str, Any]] = []
    event_plan: List[Dict[str, Any]] = []
    for chunk_idx, chunk in enumerate(chunks):
        chunk_start = int(schedule["chunk_starts"][chunk_idx])
        chunk_end = int(schedule["chunk_ends"][chunk_idx])
        chunk_dura = int(schedule["chunk_duras"][chunk_idx])
        chunk_mask = [False] * len(PART4_VOCAB)
        for event_id in chunk["events"]:
            event = ordered_events[int(event_id)]
            pred = pred_by_id[int(event_id)]
            base_event_dura = max(1, int(round(float(pred["pred_event_dura"]))))
            if str(chunk.get("mode", "serial")) == "serial" and len(chunk.get("events", []) or []) == 1:
                event_dura = int(chunk_dura)
            else:
                base_chunk_dura = max(
                    1,
                    max(
                        max(1, int(round(float(pred_by_id[int(ev_id)]["pred_event_dura"]))))
                        for ev_id in chunk.get("events", []) or [event_id]
                    ),
                )
                scale = float(chunk_dura) / float(base_chunk_dura) if base_chunk_dura > 0 else 1.0
                event_dura = min(int(chunk_dura), max(base_event_dura, int(round(float(base_event_dura) * scale))))
            event_start = int(chunk_start)
            event_end = int(chunk_start + event_dura - 1)
            mask4 = _safe_active_parts_mask4(event)
            for i, flag in enumerate(mask4):
                chunk_mask[i] = bool(chunk_mask[i] or flag)
            start_frame, end_frame_exclusive = _frame_interval_from_frame_span(event_start, event_end)
            event_plan.append(
                {
                    "event_id": int(event["event_id"]),
                    "verb": str(event.get("verb", "")),
                    "trigger_lemma": str(event.get("trigger_lemma", "")),
                    "relation_to_prev": str(event.get("relation_to_prev") or "none"),
                    "local_text": str(event.get("local_text", "")),
                    "modifier_text": str(event.get("modifier_text", "")),
                    "slots": dict(event.get("slots", {}) or {}),
                    "parts_hint": list(event.get("parts_hint", []) or []),
                    "active_parts_mask4": [bool(x) for x in mask4],
                    "active_parts": _active_part_names(mask4),
                    "chunk_id": int(chunk_idx),
                    "chunk_mode": str(chunk.get("mode", "serial")),
                    "start_frame_idx": int(event_start),
                    "end_frame_idx_inclusive": int(event_end),
                    "seg_frames": [int(event_start), int(event_end)],
                    "event_dura": int(event_dura),
                    "pred_event_dura_mu": float(pred["pred_event_dura_mu"]),
                    "pred_event_dura_prior": float(pred["pred_event_dura_prior"]),
                    "pred_event_log_delta": float(pred["pred_event_log_delta"]),
                    "pred_event_share": None if pred.get("pred_event_share") is None else float(pred["pred_event_share"]),
                    "pred_event_dura_from_share": None if pred.get("pred_event_dura_from_share") is None else float(pred["pred_event_dura_from_share"]),
                    "base_pred_event_dura": int(base_event_dura),
                    "sampling_supported": bool(pred.get("sampling_supported", False)),
                    "chunk_start_frame_idx": int(chunk_start),
                    "chunk_end_frame_idx_inclusive": int(chunk_end),
                    "start_frame": int(start_frame),
                    "end_frame_exclusive": int(end_frame_exclusive),
                    "num_frames": int(end_frame_exclusive - start_frame),
                    "duration_unit": DURATION_UNIT,
                }
            )
        chunk_start_frame, chunk_end_frame_exclusive = _frame_interval_from_frame_span(chunk_start, chunk_end)
        chunk_plan.append(
            {
                "chunk_id": int(chunk_idx),
                "mode": str(chunk.get("mode", "serial")),
                "source_relation": str(chunk.get("source_relation", "none")),
                "conflict_fallback": bool(chunk.get("conflict_fallback", False)),
                "events": [int(x) for x in chunk.get("events", []) or []],
                "chunk_dura": int(chunk_dura),
                "base_chunk_dura": int(schedule_meta["base_chunk_duras"][chunk_idx]),
                "share_chunk_target_dura": float(schedule_meta["share_chunk_targets"][chunk_idx]),
                "slack_alloc_frames": int(schedule_meta["extra_alloc"][chunk_idx]),
                "gap_after_frames": 0 if chunk_idx >= len(schedule["chunk_duras"]) - 1 else int(schedule["gap_frames"][chunk_idx]),
                "gap_after_extra_frames": 0 if chunk_idx >= len(schedule["chunk_duras"]) - 1 else int(schedule["gap_extras"][chunk_idx]),
                "start_frame_idx": int(chunk_start),
                "end_frame_idx_inclusive": int(chunk_end),
                "seg_frames": [int(chunk_start), int(chunk_end)],
                "active_parts_mask4": [bool(x) for x in chunk_mask],
                "active_parts": _active_part_names(chunk_mask),
                "start_frame": int(chunk_start_frame),
                "end_frame_exclusive": int(chunk_end_frame_exclusive),
                "num_frames": int(chunk_end_frame_exclusive - chunk_start_frame),
                "duration_unit": DURATION_UNIT,
            }
        )

    event_plan.sort(key=lambda x: (int(x["start_frame_idx"]), int(x["event_id"])))
    for plan_idx, item in enumerate(event_plan):
        item["plan_index"] = int(plan_idx)

    return {
        "text": str(text),
        "caption": str(record.caption),
        "parser_meta": {
            "file_id": record.file_id,
            "line_idx": record.line_idx,
            "f_tag": record.f_tag,
            "to_tag": record.to_tag,
        },
        "predictor_meta": {
            "total_cfg_path": str(total_cfg_path),
            "event_cfg_path": str(event_cfg_path),
            "total_ckpt_path": str(total_ckpt),
            "event_ckpt_path": str(event_ckpt),
            "event_model_kind": str(event_meta["kind"]),
            "event_prior_source": str(event_meta["prior_source"]),
        },
        "sampling": {
            "seed": int(seed),
            "sample_total": bool(sample_total),
            "sample_event": bool(sample_event),
            "total_temperature": float(total_temperature),
            "event_temperature": float(event_temperature),
        },
        "total_prediction": {
            "given_total_dura": None if given_total_dura is None else int(given_total_dura),
            "total_source": str(total_source),
            "pred_total_dura": None if total_pred is None else float(total_pred["pred_total_dura"]),
            "pred_total_dura_mu": None if total_pred is None else float(total_pred["pred_total_dura_mu"]),
            "pred_total_log_sigma": None if total_pred is None else float(total_pred["pred_total_log_sigma"]),
            "total_base_dura": int(total_base),
            "duration_unit": DURATION_UNIT,
        },
        "schedule": {
            "min_gap_frames": int(min_gap_dura),
            "min_required_frames": int(schedule["min_required_dura"]),
            "total_frames": int(schedule["total_dura"]),
            "tail_slack_frames": int(schedule["tail_slack"]),
            "base_min_required_frames": int(schedule_meta["base_schedule"]["min_required_dura"]),
            "base_tail_slack_frames": int(schedule_meta["base_schedule"]["tail_slack"]),
            "redistributed_slack_frames": int(schedule_meta["redistributed_total"]),
            "redistributed_to_chunks_frames": int(schedule_meta["chunk_slack_budget"]),
            "redistributed_to_gaps_frames": int(schedule_meta["gap_slack_budget"]),
            "chunk_slack_ratio": float(schedule_meta["chunk_slack_ratio"]),
            "gap_frames": [int(x) for x in schedule["gap_frames"]],
            "gap_extra_frames": [int(x) for x in schedule["gap_extras"]],
            "slack_redistribution_enabled": bool(schedule_meta["redistribution_enabled"]),
            "duration_unit": DURATION_UNIT,
        },
        "chunks": chunk_plan,
        "event_plan": event_plan,
    }
