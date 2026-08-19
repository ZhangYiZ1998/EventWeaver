"""Load the frozen action judge used by event-level guidance and evaluation."""
from __future__ import annotations

import torch

from common.rawdatautil import get_config
from models.action_judge import PartWiseWTALSingleVerb


def _strip_module_prefix(state_dict: dict):
    if not any(k.startswith("module.") for k in state_dict.keys()):
        return state_dict
    return {k[7:] if k.startswith("module.") else k: v for k, v in state_dict.items()}


def _load_judge_for_guidance(device: torch.device, judge_cfg_path: str, judge_ckpt_path: str):
    """Build, restore, normalize, and freeze an action judge.

    Args:
        device: Target device for the judge.
        judge_cfg_path: Judge YAML path accepted by ``get_config``.
        judge_ckpt_path: PyTorch checkpoint containing a raw state mapping or
            ``state_dict``; optional ``module.`` and Lightning ``net.`` prefixes are
            removed.

    Returns:
        An evaluation-mode :class:`PartWiseWTALSingleVerb` with gradients disabled. Its
        normalizer statistics are sliced to 12 channels to match ``action_judge.forward``.

    Notes:
        Checkpoint loading is permissive (``strict=False``) and reports missing/unexpected
        key counts to standard output.
    """
    cfg = get_config(judge_cfg_path)
    judge = PartWiseWTALSingleVerb(cfg).to(device)
    ckpt = torch.load(judge_ckpt_path, map_location="cpu")
    state = ckpt.get("state_dict", ckpt)
    if not isinstance(state, dict):
        raise ValueError(f"Invalid judge checkpoint format: {judge_ckpt_path}")
    state = _strip_module_prefix(state)
    net_state = {k[len("net."):]: v for k, v in state.items() if k.startswith("net.")}
    if not net_state:
        net_state = state
    missing, unexpected = judge.load_state_dict(net_state, strict=False)

    # action_judge forward slices motion to :12 channels; keep normalizer aligned.
    normer = judge.raw_part_encoder.normalizer
    if normer.motion_mean.shape[-1] > 12:
        normer.motion_mean = normer.motion_mean[..., :12].contiguous()
    if normer.motion_std.shape[-1] > 12:
        normer.motion_std = normer.motion_std[..., :12].contiguous()

    judge.eval()
    for p in judge.parameters():
        p.requires_grad_(False)
    print(f"[chain] judge load: missing={len(missing)} unexpected={len(unexpected)}")
    return judge
