#!/usr/bin/env python3
"""Shared judge scoring: load the part-aware judge and score one event.

Every A/P/J number in the paper goes through this module. ``_score_event`` runs
the judge on one ``motion12`` clip for one verb and returns the action
probabilities; ``_judge_part6_result`` adds the six-part diagnostics in the fixed
order ``[spine, lhand, rhand, lleg, rleg, root]``; ``_part6_checks`` applies the
part-match rules on top of them. ``_rotroot135_to_motion12`` converts the
cross-model NPZ contract into the judge's input layout, ``_iter_run_npzs`` walks
the ``run_*/results_rotroot135.npz`` banks an export produces, and
``_load_gt_motion12_for_event`` fetches the ground-truth clip for one event.

``_ensure_human3d_stats_env`` and ``_refresh_judge_head_masks`` set up the
environment the judge expects; call them before the first scoring call.

This is a library module: it has no command-line interface, and the evaluation
entry points under this directory import from it.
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
from newproj.trainfile.tools.motion_sources import _load_motion12, _resolve_motion_dirs


DEFAULT_CFG = Path("datasets/configs/dis.yaml")
DEFAULT_CKPT = Path("datasets/checkpoints/actdis/stage2_joint/stage2_consolidated.ckpt")
DEFAULT_GEN_ROOTS = [
    Path("motionlab/experiments/rfmotion_seperate/custom138_text_baseline_2gpu/exports/mb_s1"),
    Path("motionlab/experiments/rfmotion_seperate/custom138_text_stage1_integrated_lora_fromtextbaseline_2gpu/exports/mb_i1"),
    Path("motionlab/experiments/rfmotion_seperate/custom138_text_stage2_separated_fromtb2best_epoch194_20260530_134403/exports/mb_s2"),
    Path("motionlab/experiments/rfmotion_seperate/custom138_text_stage2_separated_froms1integratedbest_epoch24_20260602_233720/exports/mb_i2"),
]
PART6_NAMES = ["spine", "lhand", "rhand", "lleg", "rleg", "root"]


@contextmanager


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


