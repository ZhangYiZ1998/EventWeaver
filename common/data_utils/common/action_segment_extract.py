import inspect
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

SEGMENT_GROUP_NAMES = ["spine", "left_hand", "right_hand", "legs", "orientation"]
PART6_TO_GROUP5 = {
    0: 0,  # trunk -> spine
    1: 1,  # lhand -> left_hand
    2: 2,  # rhand -> right_hand
    3: 3,  # lleg -> legs
    4: 3,  # rleg -> legs
    5: 4,  # root -> orientation
}


def _normalize_judge_state_dict_keys(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    state_dict = dict(state_dict)
    removable_prefixes = ("module.", "net.", "model.")
    while True:
        keys = list(state_dict.keys())
        if any(
            k == "head_trained_mask"
            or k.startswith("raw_part_encoder.")
            or k.startswith("backbone.")
            or k.startswith("heads.")
            for k in keys
        ):
            return state_dict
        removed = False
        for prefix in removable_prefixes:
            if any(k.startswith(prefix) for k in keys):
                state_dict = {
                    (k[len(prefix):] if k.startswith(prefix) else k): v
                    for k, v in state_dict.items()
                }
                removed = True
                break
        if not removed:
            return state_dict


def load_action_judge_segmenter(
    ckpt_path: Union[str, Path],
    cfg_path: Union[str, Path] = "configs/dis.yaml",
    device: Optional[Union[str, torch.device]] = None,
    extra_verbs: Optional[Sequence[str]] = None,
):
    """Load a frozen action judge for temporal segment extraction.

    Args:
        ckpt_path: Judge checkpoint. It may contain either a raw state mapping
            or a mapping with a ``state_dict`` entry.
        cfg_path: YAML configuration consumed by ``PartWiseWTALSingleVerb``.
        device: Destination PyTorch device. When omitted, CUDA is selected if
            available and CPU otherwise.
        extra_verbs: Optional additional judge heads requested from model
            versions that expose the ``extra_verbs`` constructor argument.

    Returns:
        A ``PartWiseWTALSingleVerb`` module in evaluation mode on ``device``.
        All of its parameters have ``requires_grad=False``.

    Raises:
        FileNotFoundError: If the checkpoint or configuration does not exist.
        ValueError: If the checkpoint does not contain a state mapping.
    """
    from common.datautil import get_config
    from models.action_judge import PartWiseWTALSingleVerb

    ckpt_path = Path(ckpt_path)
    cfg_path = Path(cfg_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Judge checkpoint not found: {ckpt_path}")
    if not cfg_path.exists():
        raise FileNotFoundError(f"Judge config not found: {cfg_path}")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    judge_cfg = get_config(str(cfg_path))
    init_signature = inspect.signature(PartWiseWTALSingleVerb.__init__)
    if "extra_verbs" in init_signature.parameters:
        judge = PartWiseWTALSingleVerb(
            judge_cfg,
            extra_verbs=list(extra_verbs) if extra_verbs is not None else None,
        ).to(device)
    else:
        judge = PartWiseWTALSingleVerb(judge_cfg).to(device)

    ckpt = torch.load(ckpt_path, map_location="cpu")
    raw_state = ckpt.get("state_dict", ckpt)
    if not isinstance(raw_state, dict):
        raise ValueError(f"Invalid judge checkpoint format: {ckpt_path}")

    state_dict = _normalize_judge_state_dict_keys(raw_state)
    missing, unexpected = judge.load_state_dict(state_dict, strict=False)
    judge.eval()
    for param in judge.parameters():
        param.requires_grad_(False)

    print(
        f"[segmenter] loaded judge from {ckpt_path} on {device}, "
        f"missing={len(missing)}, unexpected={len(unexpected)}"
    )
    return judge


def _prepare_motion_for_judge(
    motion: Union[np.ndarray, torch.Tensor],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if isinstance(motion, np.ndarray):
        motion = torch.from_numpy(motion)
    motion = motion.float()
    if motion.dim() == 3:
        motion = motion.unsqueeze(0)
    if motion.dim() != 4:
        raise ValueError(f"motion must be (T,J,C) or (B,T,J,C), got {tuple(motion.shape)}")
    if motion.shape[2] < 22 or motion.shape[3] < 12:
        raise ValueError(f"motion needs at least 22 joints and 12 channels, got {tuple(motion.shape)}")

    motion = motion[:, :, :22, :12].to(device)
    time_mask = torch.ones(motion.shape[:2], dtype=torch.bool, device=device)
    return motion, time_mask


def _group_scores_from_segment_probs(probs_map_1: torch.Tensor, segment: Sequence[int]) -> List[float]:
    s, e = int(segment[0]), int(segment[1])
    seg_probs = probs_map_1[s : e + 1]  # (L, 6)
    part_peak = seg_probs.max(dim=0).values
    group_scores = [
        float(part_peak[0].item()),
        float(part_peak[1].item()),
        float(part_peak[2].item()),
        float(torch.max(part_peak[3], part_peak[4]).item()),
        float(part_peak[5].item()),
    ]
    return group_scores


def _segment_length(segment: Sequence[int]) -> int:
    return int(segment[1]) - int(segment[0]) + 1


def _segment_overlap_frames(seg_a: Sequence[int], seg_b: Sequence[int]) -> int:
    s = max(int(seg_a[0]), int(seg_b[0]))
    e = min(int(seg_a[1]), int(seg_b[1]))
    return max(0, e - s + 1)


def _segments_from_mask(mask_1d: torch.Tensor, min_len: int, gap_merge: int) -> List[Tuple[int, int]]:
    if mask_1d.dim() != 1:
        raise ValueError(f"mask_1d must be 1D, got {tuple(mask_1d.shape)}")

    t = int(mask_1d.shape[0])
    segs: List[Tuple[int, int]] = []
    in_seg = False
    start = 0
    for idx in range(t):
        if bool(mask_1d[idx]) and not in_seg:
            in_seg = True
            start = idx
        if in_seg and (idx == t - 1 or not bool(mask_1d[idx + 1])):
            segs.append((start, idx))
            in_seg = False

    merged: List[Tuple[int, int]] = []
    for seg in segs:
        if not merged:
            merged.append(seg)
            continue
        prev_s, prev_e = merged[-1]
        cur_s, cur_e = seg
        if cur_s - prev_e - 1 <= gap_merge:
            merged[-1] = (prev_s, cur_e)
        else:
            merged.append(seg)

    return [(s, e) for (s, e) in merged if (e - s + 1) >= min_len]


def _get_focus_signal(
    probs_map_1: torch.Tensor,
    active_part_mask_1: torch.Tensor,
    reduce: str = "max",
) -> torch.Tensor:
    probs_map_1 = torch.as_tensor(probs_map_1).detach().cpu()
    active_part_mask_1 = torch.as_tensor(active_part_mask_1).detach().cpu().bool()
    active_idx = torch.where(active_part_mask_1)[0]
    if len(active_idx) == 0:
        return torch.zeros(probs_map_1.shape[0], dtype=torch.float32)
    sub = probs_map_1[:, active_idx]
    if reduce == "max":
        return sub.max(dim=-1).values.float()
    if reduce == "mean":
        return sub.mean(dim=-1).float()
    raise ValueError(f"Unknown reduce mode: {reduce}")


def _smooth_signal_1d(signal_1d: torch.Tensor, window: int = 9) -> torch.Tensor:
    signal_1d = torch.as_tensor(signal_1d, dtype=torch.float32).view(1, 1, -1)
    if window <= 1:
        return signal_1d.view(-1)
    if window % 2 == 0:
        window += 1
    smoothed = F.avg_pool1d(signal_1d, kernel_size=window, stride=1, padding=window // 2)
    return smoothed.view(-1)


def _segment_part_set(
    probs_map_1: torch.Tensor,
    active_part_mask_1: torch.Tensor,
    seg: Sequence[int],
    *,
    part_keep_ratio: float = 0.7,
    min_part_score: float = 0.2,
) -> set:
    probs_map_1 = torch.as_tensor(probs_map_1).detach().cpu()
    active_part_mask_1 = torch.as_tensor(active_part_mask_1).detach().cpu().bool()
    active_idx = torch.where(active_part_mask_1)[0]
    if len(active_idx) == 0:
        return set()
    s, e = int(seg[0]), int(seg[1])
    seg_scores = probs_map_1[s : e + 1, active_idx].mean(dim=0)
    max_score = float(seg_scores.max().item())
    if max_score <= 0:
        return {int(i.item()) for i in active_idx}
    keep_thr = max(part_keep_ratio * max_score, min_part_score)
    keep = seg_scores >= keep_thr
    selected = active_idx[keep]
    if len(selected) == 0:
        selected = active_idx[seg_scores.argmax().view(1)]
    return {int(i.item()) for i in selected}


def _jaccard_score(set_a: set, set_b: set) -> float:
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    return inter / max(union, 1)


def _macro_merge_segments(
    micro_segs: Sequence[Sequence[int]],
    probs_map_1: torch.Tensor,
    active_part_mask_1: torch.Tensor,
    *,
    thr_part: float = 0.5,
    max_gap: int = 20,
    max_pause_ratio: float = 0.35,
    min_macro_coverage: float = 0.45,
    min_part_iou: float = 0.5,
    part_keep_ratio: float = 0.7,
    min_part_score: float = 0.2,
    focus_reduce: str = "max",
    smooth_window: int = 9,
) -> Dict[str, Any]:
    micro_segs = [tuple(seg) for seg in micro_segs]
    micro_segs = sorted(micro_segs, key=lambda seg: (seg[0], seg[1]))
    probs_map_1 = torch.as_tensor(probs_map_1).detach().cpu()
    active_part_mask_1 = torch.as_tensor(active_part_mask_1).detach().cpu().bool()
    focus_signal = _get_focus_signal(probs_map_1, active_part_mask_1, reduce=focus_reduce)
    smooth_focus_signal = _smooth_signal_1d(focus_signal, window=smooth_window)

    result = {
        "micro_segs": micro_segs,
        "macro_segs": [],
        "macro_groups": [],
        "decision_log": [],
    }
    if not micro_segs:
        return result

    current_group = [micro_segs[0]]
    for next_seg in micro_segs[1:]:
        current_macro = (current_group[0][0], current_group[-1][1])
        candidate_macro = (current_group[0][0], next_seg[1])
        gap = max(0, next_seg[0] - current_macro[1] - 1)
        span_len = _segment_length(candidate_macro)
        covered = sum(_segment_length(seg) for seg in current_group) + _segment_length(next_seg)
        macro_coverage = covered / max(span_len, 1)
        pause_ratio = gap / max(span_len, 1)

        prev_parts = _segment_part_set(
            probs_map_1,
            active_part_mask_1,
            current_group[-1],
            part_keep_ratio=part_keep_ratio,
            min_part_score=min_part_score,
        )
        next_parts = _segment_part_set(
            probs_map_1,
            active_part_mask_1,
            next_seg,
            part_keep_ratio=part_keep_ratio,
            min_part_score=min_part_score,
        )
        part_iou = _jaccard_score(prev_parts, next_parts)

        if gap > 0 and next_seg[0] > current_macro[1] + 1:
            gap_slice = slice(current_macro[1] + 1, next_seg[0])
            gap_peak = float(focus_signal[gap_slice].max().item())
            gap_smooth_peak = float(smooth_focus_signal[gap_slice].max().item())
        else:
            gap_peak = 1.0
            gap_smooth_peak = 1.0

        should_merge = (
            gap <= max_gap
            and pause_ratio <= max_pause_ratio
            and macro_coverage >= min_macro_coverage
            and part_iou >= min_part_iou
        )

        result["decision_log"].append(
            {
                "left_macro": current_macro,
                "right_micro": next_seg,
                "gap": gap,
                "pause_ratio": round(float(pause_ratio), 4),
                "macro_coverage": round(float(macro_coverage), 4),
                "part_iou": round(float(part_iou), 4),
                "gap_peak": round(float(gap_peak), 4),
                "gap_smooth_peak": round(float(gap_smooth_peak), 4),
                "thr_part": float(thr_part),
                "merge": bool(should_merge),
            }
        )

        if should_merge:
            current_group.append(next_seg)
        else:
            result["macro_groups"].append(current_group)
            result["macro_segs"].append((current_group[0][0], current_group[-1][1]))
            current_group = [next_seg]

    result["macro_groups"].append(current_group)
    result["macro_segs"].append((current_group[0][0], current_group[-1][1]))
    return result


def _temporal_smooth_group_probs(
    probs_map: torch.Tensor,
    window: int,
    mode: str,
) -> torch.Tensor:
    if probs_map.dim() != 3:
        raise ValueError(f"Expected group probs of shape (B,T,G), got {tuple(probs_map.shape)}")
    if window <= 1:
        return probs_map
    if mode != "avg":
        raise ValueError(f"Only mode='avg' is supported, got {mode}")

    if window % 2 == 0:
        window += 1

    b, t, g = probs_map.shape
    x = probs_map.permute(0, 2, 1).contiguous().view(b * g, 1, t)
    pad = window // 2
    x = F.pad(x, (pad, pad), mode="replicate")
    x = F.avg_pool1d(x, kernel_size=window, stride=1)
    return x.view(b, g, t).permute(0, 2, 1).contiguous()


def _collapse_part_mask_6_to_group_mask_5(active_part_mask_6: torch.Tensor) -> torch.Tensor:
    if active_part_mask_6.dim() != 2 or active_part_mask_6.shape[1] < 6:
        raise ValueError(
            f"active_part_mask_6 must have shape (B,>=6), got {tuple(active_part_mask_6.shape)}"
        )
    mask = active_part_mask_6 != 0
    return torch.stack(
        [
            mask[:, 0],
            mask[:, 1],
            mask[:, 2],
            mask[:, 3] | mask[:, 4],
            mask[:, 5],
        ],
        dim=1,
    )


def _build_group_probs_from_part_probs(probs_map: torch.Tensor) -> torch.Tensor:
    if probs_map.dim() != 3 or probs_map.shape[-1] < 6:
        raise ValueError(f"probs_map must have shape (B,T,>=6), got {tuple(probs_map.shape)}")
    return torch.stack(
        [
            probs_map[:, :, 0],
            probs_map[:, :, 1],
            probs_map[:, :, 2],
            torch.maximum(probs_map[:, :, 3], probs_map[:, :, 4]),
            probs_map[:, :, 5],
        ],
        dim=-1,
    )


def _decode_group_segments(
    group_probs_map: torch.Tensor,
    group_focus_mask: torch.Tensor,
    *,
    thr_group: float,
    min_len_group: int,
    gap_merge_group: int,
    time_smooth: bool,
    time_smooth_window: int,
    time_smooth_mode: str,
) -> List[Dict[int, List[Tuple[int, int]]]]:
    if time_smooth:
        group_probs_eval = _temporal_smooth_group_probs(
            group_probs_map,
            window=time_smooth_window,
            mode=time_smooth_mode,
        )
    else:
        group_probs_eval = group_probs_map

    b, _, g = group_probs_eval.shape
    results: List[Dict[int, List[Tuple[int, int]]]] = []
    focus = group_focus_mask != 0
    for batch_idx in range(b):
        per_group: Dict[int, List[Tuple[int, int]]] = {}
        for group_idx in range(g):
            if not bool(focus[batch_idx, group_idx]):
                per_group[group_idx] = []
                continue
            mask = group_probs_eval[batch_idx, :, group_idx] > thr_group
            per_group[group_idx] = _segments_from_mask(mask, min_len_group, gap_merge_group)
        results.append(per_group)
    return results


def extract_action_segments_from_motion(
    judge,
    motion: Union[np.ndarray, torch.Tensor],
    act: str,
    *,
    thr_part: float = 0.4,
    thr_global: Optional[float] = None,
    global_mode: str = "any",
    min_len: int = 10,
    gap_merge: int = 10,
    time_smooth: bool = True,
    time_smooth_window: int = 7,
    time_smooth_mode: str = "avg",
    macro_merge: bool = True,
    macro_max_gap: int = 20,
    macro_max_pause_ratio: float = 0.35,
    macro_min_coverage: float = 0.45,
    macro_min_part_iou: float = 0.5,
    macro_part_keep_ratio: float = 0.7,
    macro_min_part_score: float = 0.2,
    macro_focus_reduce: str = "max",
    macro_smooth_window: int = 9,
    part_label_thr: Optional[float] = None,
    group_thr: Optional[float] = None,
    group_min_len: Optional[int] = None,
    group_gap_merge: Optional[int] = None,
    group_overlap_min_frames: int = 3,
    group_overlap_min_ratio: float = 0.2,
    fallback_peak_thr: Optional[float] = None,
    fallback_ratio_thr: float = 0.15,
) -> Dict[str, Any]:
    """Localize one verb and label its active body-part groups.

    This is the shared localization API used by the parallel-event and
    long-sequence evaluators. Judge saliency is decoded into inclusive frame
    intervals. Optional macro merging joins compatible micro intervals, then
    each final interval receives five group labels. A group is active when its
    decoded interval overlaps sufficiently; otherwise peak probability and
    above-threshold frame ratio provide the documented fallback.

    Args:
        judge: Loaded action judge. Its output must contain ``probs_map`` with
            shape ``[B, T, 6]`` in part order ``[spine, lhand, rhand, lleg,
            rleg, root]``, plus scalar ``pooled_logits`` and ``pooled_probs``.
        motion: NumPy array or tensor shaped ``[T, J, C]`` or ``[B, T, J, C]``.
            The first 22 joints and first 12 channels are used, with channels
            ``[global_position_xyz, global_velocity_xyz, rot6d]``. Values are
            cast to ``float32`` and moved to the judge device; the input is not
            mutated. Positions and velocities retain their dataset units and
            frame convention.
        act: Verb naming a head in ``judge.heads``.
        thr_part: Per-part saliency threshold used for global decoding.
        thr_global: Optional threshold for the aggregated global signal. The
            judge decoder chooses its default when this is ``None``.
        global_mode: Part aggregation mode forwarded to the judge decoder.
        min_len: Minimum decoded micro-segment length in frames.
        gap_merge: Maximum inactive gap, in frames, merged by micro decoding.
        time_smooth: Whether to average saliency along time before decoding.
        time_smooth_window: Temporal averaging width in frames; even values are
            promoted to the next odd width.
        time_smooth_mode: Smoothing mode. The current implementation accepts
            only ``"avg"``.
        macro_merge: Whether to merge compatible micro segments.
        macro_max_gap: Largest inter-segment gap considered for macro merging.
        macro_max_pause_ratio: Largest gap-to-candidate-span ratio allowed.
        macro_min_coverage: Minimum fraction of a candidate macro span covered
            by decoded micro segments.
        macro_min_part_iou: Minimum Jaccard overlap between adjacent active-part
            sets.
        macro_part_keep_ratio: Relative-to-peak cutoff used to form those sets.
        macro_min_part_score: Absolute floor for macro part membership.
        macro_focus_reduce: ``"max"`` or ``"mean"`` reduction over active parts.
        macro_smooth_window: Averaging width for the macro focus signal.
        part_label_thr: Threshold used when measuring per-group evidence;
            defaults to ``thr_part``.
        group_thr: Threshold for decoding five group-level signals; defaults to
            ``thr_part``.
        group_min_len: Minimum group-segment length; defaults to
            ``max(3, min_len // 2)``.
        group_gap_merge: Maximum group-segment gap; defaults to ``gap_merge``.
        group_overlap_min_frames: Absolute overlap sufficient for a group label.
        group_overlap_min_ratio: Overlap ratio sufficient for a group label;
            the denominator is the shorter of the group and global segments.
        fallback_peak_thr: Minimum group peak when no decoded group interval
            overlaps; defaults to ``part_label_thr``.
        fallback_ratio_thr: Minimum fraction of interval frames whose group
            probability reaches ``fallback_peak_thr``.

    Returns:
        For one input sequence, a mapping with ``act``; ``segments``; inclusive
        ``global_segs``, ``micro_global_segs``, and optional
        ``macro_global_segs``; ``macro_decision_log``; ``parts_6`` indexed in
        judge part order; ``groups_5`` in order ``[spine, left_hand,
        right_hand, legs, orientation]``; matching binary active masks; and
        scalar ``pooled_logit``/``pooled_prob``. Each ``segments`` item contains
        inclusive ``segment=[start, end]``, binary ``groups``, peak
        ``group_scores``, ``group_ratio_above_thr``, and a ``group_sources``
        value from ``group_seg``, ``fallback_prob``, or ``none`` per group. For
        batched input the return is ``{"batch_results": [same schema, ...]}``.

    Raises:
        KeyError: If ``act`` has no judge head.
        ValueError: If the motion layout or a decode option is invalid.
    """
    from models.action_judge import decode_saliency_to_segments2

    if act not in judge.heads:
        raise KeyError(f"Verb '{act}' is not among the judge heads.")

    motion_tensor, time_mask = _prepare_motion_for_judge(motion, next(judge.parameters()).device)
    with torch.no_grad():
        out = judge(motion_tensor, [act] * motion_tensor.shape[0], time_mask)

    probs_map = out["probs_map"].detach().cpu()
    if "active_part_mask" in out:
        active_part_mask = out["active_part_mask"].detach().cpu()
    else:
        act_list = [str(act)] * motion_tensor.shape[0]
        mask_rows = []
        for act_name in act_list:
            head = judge.heads[str(act_name)]
            mask_rows.append(head.gpmask.detach().to(dtype=torch.bool, device="cpu"))
        active_part_mask = torch.stack(mask_rows, dim=0)
    pooled_logits = out["pooled_logits"].detach().cpu()
    pooled_probs = out["pooled_probs"].detach().cpu()

    if time_smooth:
        decode_probs_map = _temporal_smooth_group_probs(
            probs_map,
            window=time_smooth_window,
            mode=time_smooth_mode,
        )
    else:
        decode_probs_map = probs_map

    decoded = decode_saliency_to_segments2(
        decode_probs_map,
        active_part_mask,
        thr_part=thr_part,
        thr_global=thr_global,
        global_mode=global_mode,
        min_len=min_len,
        gap_merge=gap_merge,
    )

    macro_infos: List[Optional[Dict[str, Any]]] = []
    final_global_segs_all: List[List[Tuple[int, int]]] = []
    for b in range(motion_tensor.shape[0]):
        micro_global_segs = [tuple(seg) for seg in decoded[b]["global_segs"]]
        if macro_merge:
            macro_info = _macro_merge_segments(
                micro_global_segs,
                probs_map[b],
                active_part_mask[b],
                thr_part=thr_part,
                max_gap=macro_max_gap,
                max_pause_ratio=macro_max_pause_ratio,
                min_macro_coverage=macro_min_coverage,
                min_part_iou=macro_min_part_iou,
                part_keep_ratio=macro_part_keep_ratio,
                min_part_score=macro_min_part_score,
                focus_reduce=macro_focus_reduce,
                smooth_window=macro_smooth_window,
            )
            final_global_segs_all.append([tuple(seg) for seg in macro_info["macro_segs"]])
            macro_infos.append(macro_info)
        else:
            final_global_segs_all.append(micro_global_segs)
            macro_infos.append(None)

    if part_label_thr is None:
        part_label_thr = thr_part
    if group_thr is None:
        group_thr = thr_part
    if group_min_len is None:
        group_min_len = max(3, min_len // 2)
    if group_gap_merge is None:
        group_gap_merge = gap_merge
    if fallback_peak_thr is None:
        fallback_peak_thr = part_label_thr

    group_probs_map = _build_group_probs_from_part_probs(probs_map)
    group_focus_mask = _collapse_part_mask_6_to_group_mask_5(active_part_mask)
    group_segments_all = _decode_group_segments(
        group_probs_map,
        group_focus_mask,
        thr_group=group_thr,
        min_len_group=group_min_len,
        gap_merge_group=group_gap_merge,
        time_smooth=time_smooth,
        time_smooth_window=time_smooth_window,
        time_smooth_mode=time_smooth_mode,
    )

    batch_results: List[Dict[str, Any]] = []
    for b in range(motion_tensor.shape[0]):
        seg_results = []
        final_global_segs = final_global_segs_all[b]
        for seg in final_global_segs:
            s, e = int(seg[0]), int(seg[1])
            group_scores = _group_scores_from_segment_probs(probs_map[b], seg)
            seg_group_probs = group_probs_map[b, s : e + 1]
            group_ratio_above_thr = (
                (seg_group_probs >= fallback_peak_thr).float().mean(dim=0).tolist()
            )

            group_flags: List[int] = []
            group_sources: List[str] = []
            for group_idx in range(len(SEGMENT_GROUP_NAMES)):
                has_overlap = False
                best_overlap_frames = 0
                best_overlap_ratio = 0.0
                for group_seg in group_segments_all[b].get(group_idx, []):
                    overlap_frames = _segment_overlap_frames(seg, group_seg)
                    if overlap_frames <= 0:
                        continue
                    overlap_ratio = overlap_frames / max(
                        1, min(_segment_length(seg), _segment_length(group_seg))
                    )
                    best_overlap_frames = max(best_overlap_frames, overlap_frames)
                    best_overlap_ratio = max(best_overlap_ratio, overlap_ratio)
                    if (
                        overlap_frames >= group_overlap_min_frames
                        or overlap_ratio >= group_overlap_min_ratio
                    ):
                        has_overlap = True
                        break

                if has_overlap:
                    group_flags.append(1)
                    group_sources.append("group_seg")
                    continue

                peak_score = group_scores[group_idx]
                ratio_score = float(group_ratio_above_thr[group_idx])
                if (
                    peak_score >= float(fallback_peak_thr)
                    and ratio_score >= float(fallback_ratio_thr)
                ):
                    group_flags.append(1)
                    group_sources.append("fallback_prob")
                else:
                    group_flags.append(0)
                    group_sources.append("none")

            seg_results.append(
                {
                    "segment": [s, e],
                    "groups": group_flags,
                    "group_scores": group_scores,
                    "group_ratio_above_thr": [float(x) for x in group_ratio_above_thr],
                    "group_sources": group_sources,
                    "group_names": SEGMENT_GROUP_NAMES,
                }
            )

        batch_results.append(
            {
                "act": act,
                "segments": seg_results,
                "global_segs": [[int(s), int(e)] for (s, e) in final_global_segs],
                "micro_global_segs": [[int(s), int(e)] for (s, e) in decoded[b]["global_segs"]],
                "macro_global_segs": (
                    [[int(s), int(e)] for (s, e) in macro_infos[b]["macro_segs"]]
                    if macro_infos[b] is not None
                    else None
                ),
                "macro_decision_log": (
                    macro_infos[b]["decision_log"] if macro_infos[b] is not None else None
                ),
                "parts_6": {
                    int(k): [[int(s), int(e)] for (s, e) in v]
                    for k, v in decoded[b]["parts"].items()
                },
                "groups_5": {
                    SEGMENT_GROUP_NAMES[group_idx]: [[int(s), int(e)] for (s, e) in segs]
                    for group_idx, segs in group_segments_all[b].items()
                },
                "active_part_mask_6": [int(x) for x in active_part_mask[b].tolist()],
                "active_group_mask_5": [int(x) for x in group_focus_mask[b].tolist()],
                "pooled_logit": float(pooled_logits[b].item()),
                "pooled_prob": float(pooled_probs[b].item()),
            }
        )

    return batch_results[0] if motion_tensor.shape[0] == 1 else {"batch_results": batch_results}


def extract_action_segments_from_file(
    motion_file: Union[str, Path],
    act: str,
    *,
    judge=None,
    ckpt_path: Optional[Union[str, Path]] = None,
    cfg_path: Union[str, Path] = "configs/dis.yaml",
    device: Optional[Union[str, torch.device]] = None,
    **decode_kwargs,
) -> Dict[str, Any]:
    """Extract inclusive action segments from a NumPy motion file.

    Args:
        motion_file: Path to a ``.npy`` array accepted by
            :func:`extract_action_segments_from_motion`.
        act: Verb naming the judge head to evaluate.
        judge: Optional preloaded judge. Supplying one avoids checkpoint reloads.
        ckpt_path: Judge checkpoint used when ``judge`` is ``None``.
        cfg_path: Judge YAML configuration used with ``ckpt_path``.
        device: Device used when loading a judge.
        **decode_kwargs: Segment decoding options forwarded unchanged to
            :func:`extract_action_segments_from_motion`.

    Returns:
        The single-sequence mapping returned by
        :func:`extract_action_segments_from_motion`, extended with
        ``motion_file`` and ``motion_name`` string fields. Frame endpoints in
        all segment fields are inclusive.

    Raises:
        FileNotFoundError: If ``motion_file`` does not exist.
        ValueError: If neither ``judge`` nor ``ckpt_path`` is provided.
    """
    motion_file = Path(motion_file)
    if not motion_file.exists():
        raise FileNotFoundError(f"Motion file not found: {motion_file}")

    if judge is None:
        if ckpt_path is None:
            raise ValueError("ckpt_path is required when judge=None.")
        judge = load_action_judge_segmenter(ckpt_path, cfg_path=cfg_path, device=device)

    motion = np.load(motion_file)
    result = extract_action_segments_from_motion(judge, motion, act, **decode_kwargs)
    result["motion_file"] = str(motion_file)
    result["motion_name"] = motion_file.stem
    return result
