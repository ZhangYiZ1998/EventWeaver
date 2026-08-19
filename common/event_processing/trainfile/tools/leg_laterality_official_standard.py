#!/usr/bin/env python3
"""Apply the official single-leg laterality rule to judge motion12 clips.

This module loads the frozen action judge and regression laterality checkpoint
on demand. It supports ``kick``, ``hop``, and ``jump`` and reports a
JSON-compatible decision record; unsupported verbs follow an explicit
non-matching fallback instead of raising.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))

from newproj.trainfile.tools.build_judge_user_study_blockBC_candidate_scores import (
    DEFAULT_CFG,
    DEFAULT_CKPT,
    _ensure_human3d_stats_env,
    _refresh_judge_head_masks,
)
from newproj.trainfile.infer.judge_guidance_loader import _load_judge_for_guidance
from newproj.trainfile.tools.leg_laterality_regression_model import LegLateralityRegressionModel

# Kept for backwards-compatible CLI arguments; no longer used by the official rule.
DEFAULT_BINARY_HEAD_CKPT = Path('datasets/checkpoints/actdis/leg_laterality_head_v1/leg_laterality_heads.pt')
DEFAULT_REGRESSION_HEAD_CKPT = Path('datasets/checkpoints/actdis/leg_laterality_regression_head_v1_group_eventkey/single_leg_head.pt')
REGRESSION_VERBS = {'kick', 'hop', 'jump'}
OFFICIAL_LEG_VERBS = REGRESSION_VERBS


def _load_judge(judge_cfg: Path, judge_ckpt: Path, device: torch.device):
    """Load the shared action judge with repository-relative data paths.

    Args:
        judge_cfg: Judge YAML configuration path.
        judge_ckpt: Judge checkpoint path.
        device: Device on which the judge will run.

    Returns:
        Loaded judge with its four-branch verb mask expanded to the six judge
        parts by ``_refresh_judge_head_masks``.

    Notes:
        Sets missing HumanML3D environment variables and temporarily changes the
        process working directory to ``datasets``. The original directory is
        restored even when loading fails.
    """
    _ensure_human3d_stats_env()
    # Anchor the datasets directory to this file so judge loading is independent
    # of the caller's working directory.
    datasets_root = Path(__file__).resolve().parents[4] / "datasets"
    prev = Path.cwd()
    os.chdir(datasets_root)
    try:
        judge = _load_judge_for_guidance(device=device, judge_cfg_path=str(judge_cfg), judge_ckpt_path=str(judge_ckpt))
    finally:
        os.chdir(prev)
    _refresh_judge_head_masks(judge)
    return judge


class OfficialLegLateralityStandard:
    """Official single-leg part-match standard for kick, hop, and jump.

    The regression head emits a laterality score ``s`` in ``[0, 1]``. A left-leg
    target matches when ``s <= 0.20`` and a right-leg target matches when
    ``s >= 0.80``. The closed middle interval is reported as ``both_legs`` and
    never matches a single-leg target. The 0.20/0.80 defaults are the frozen
    official evaluation thresholds; callers can override them only for
    non-standard analysis.

    Args:
        binary_head_ckpt: Deprecated compatibility argument. It is stored as an
            absolute path but never loaded by the official rule.
        regression_head_ckpt: Checkpoint containing ``state_dict`` and optional
            ``verbs``, ``head_dim``, and ``dropout`` fields.
        judge_cfg: YAML configuration for the frozen action-judge backbone.
        judge_ckpt: Checkpoint for that backbone.
        left_thr: Maximum score counted as left-leg; official default 0.20.
        right_thr: Minimum score counted as right-leg; official default 0.80.
        device: Inference device. Defaults to CUDA when available, else CPU.

    Notes:
        Regression and judge weights are loaded lazily on the first supported
        prediction and cached for later calls.
    """

    def __init__(
        self,
        *,
        binary_head_ckpt: Path | None = None,
        regression_head_ckpt: Path = DEFAULT_REGRESSION_HEAD_CKPT,
        judge_cfg: Path = DEFAULT_CFG,
        judge_ckpt: Path = DEFAULT_CKPT,
        left_thr: float = 0.20,
        right_thr: float = 0.80,
        device: torch.device | None = None,
    ) -> None:
        # Retained as a no-op argument so existing evaluation entry points remain callable.
        # The official rule now uses the regression head for every supported leg verb.
        self.binary_head_ckpt = Path(binary_head_ckpt).resolve() if binary_head_ckpt else None
        self.regression_head_ckpt = Path(regression_head_ckpt).resolve()
        self.judge_cfg = Path(judge_cfg).resolve()
        self.judge_ckpt = Path(judge_ckpt).resolve()
        self.left_thr = float(left_thr)
        self.right_thr = float(right_thr)
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._regression_model = None

    def _load_regression_model(self):
        """Load and cache the eval-mode regression model.

        Returns:
            ``LegLateralityRegressionModel`` on ``self.device`` with head state
            loaded from the checkpoint. Missing optional metadata falls back to
            verbs ``kick/hop/jump``, head dimension 128, and dropout 0.1.

        Raises:
            KeyError: If the checkpoint has no required ``state_dict`` field.
        """
        if self._regression_model is not None:
            return self._regression_model
        payload = torch.load(self.regression_head_ckpt, map_location='cpu')
        verbs = [str(v) for v in payload.get('verbs') or sorted(REGRESSION_VERBS)]
        judge = _load_judge(self.judge_cfg, self.judge_ckpt, self.device)
        model = LegLateralityRegressionModel(
            judge,
            verbs,
            head_dim=int(payload.get('head_dim') or 128),
            dropout=float(payload.get('dropout') or 0.1),
            finetune_backbone=False,
        ).to(self.device)
        model.heads.load_state_dict(payload['state_dict'])
        model.eval()
        self._regression_model = model
        return model

    @staticmethod
    def supported_verbs() -> Sequence[str]:
        """Return the sorted verbs covered by the official regression rule."""
        return sorted(OFFICIAL_LEG_VERBS)

    def predict(self, motion12: np.ndarray, verb: str, target_part: str | None = None) -> Dict[str, Any]:
        """Predict laterality and evaluate an optional single-leg target.

        Args:
            motion12: Float-compatible motion array of shape ``[T, >=22, >=12]``.
                The first 22 joints and 12 channels are evaluated on the
                configured device, with every stored frame marked valid.
            verb: Action verb. ``kick``, ``hop``, and ``jump`` use the regression
                head; every other value follows the unsupported fallback.
            target_part: Optional ``"lleg"`` or ``"rleg"`` target. Missing or
                unrecognized targets always produce ``match=False``.

        Returns:
            JSON-compatible mapping with ``rule``, ``verb``, ``target_part``,
            ``pred_part``, ``match``, ``score``, ``left_thr``, and ``right_thr``.
            Supported verbs return a float score and predict ``lleg``, ``rleg``,
            or ``both_legs``. Unsupported verbs return an empty prediction,
            ``score=None``, and ``match=False`` without loading checkpoints.
        """
        verb = str(verb)
        target_part = str(target_part or '')
        if verb in REGRESSION_VERBS:
            model = self._load_regression_model()
            arr = torch.from_numpy(motion12[:, :22, :12]).unsqueeze(0).to(device=self.device, dtype=torch.float32)
            mask = torch.ones((1, int(arr.shape[1])), device=self.device, dtype=torch.bool)
            with torch.no_grad():
                score = float(model(arr, mask, [verb])[0].detach().cpu().item())
            if score <= self.left_thr:
                pred_part = 'lleg'
            elif score >= self.right_thr:
                pred_part = 'rleg'
            else:
                pred_part = 'both_legs'
            match = (target_part == 'lleg' and score <= self.left_thr) or (target_part == 'rleg' and score >= self.right_thr)
            return {
                'rule': 'single_leg_regression_laterality_head_020_080',
                'verb': verb,
                'target_part': target_part,
                'pred_part': pred_part,
                'match': bool(match) if target_part in {'lleg', 'rleg'} else False,
                'score': score,
                'left_thr': self.left_thr,
                'right_thr': self.right_thr,
            }
        return {
            'rule': 'unsupported_single_leg_verb',
            'verb': verb,
            'target_part': target_part,
            'pred_part': '',
            'match': False,
            'score': None,
            'left_thr': self.left_thr,
            'right_thr': self.right_thr,
        }
