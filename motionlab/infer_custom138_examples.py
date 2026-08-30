#!/usr/bin/env python3
"""Core custom138 inference runtime shared by every MotionLab generation entry point.

This module owns the low-level machinery that all higher-level generation scripts
(event chains, free-text chains, edit experiments, parallel-event demos, eval NPZ
exporters) import rather than reimplement:

* resolving an experiment directory into a runtime config + checkpoint,
* loading a stage1 or stage2 (verb-LoRA) checkpoint into an rfmotion model,
* the three generation routes -- ``source_text`` editing, prefix-inpainting
  ``text_inpaint`` (event baseline), and pure ``text`` generation (fullseq baseline),
* decoding normalized 138D features back into SMPL joint positions, optionally
  replacing the feature-space root trajectory with a root-predictor prediction,
* temporal smoothing and MP4 preview rendering.

Feature conventions used throughout: ``motion16`` is the raw ``(T, 22, 16)`` joint
feature, ``138D``/``feat138`` is the normalized ``(T, 138)`` model space laid out as
132 rot6d (22 joints x 6) + 3 root_pos + 3 root_vel, and normalization always uses
the dataset ``mean``/``std`` carried by the datamodule.

Run as a script it generates a handful of preview samples (NPZ + optional MP4 +
``summary.json``) from a checkpoint.

Example:
    python motionlab/infer_custom138_examples.py \
        --experiment-dir motionlab/experiments/rfmotion_seperate/custom138_text_baseline_2gpu \
        --checkpoint event_epoch=194.ckpt \
        --num-examples 8
"""
from __future__ import annotations

import argparse
import os
import json
import random
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from rfmotion.config import get_module_config
from rfmotion.data.Custom138 import _extract_event_and_boundary_motion_from_full, _maybe_align_motion_crop, _motion16_to_138
from rfmotion.data.get_data import get_datasets
from rfmotion.models.get_model import get_model
from rfmotion.stage2.verb_lora_utils import VERB_LORA_PREFIX, load_state_dict_and_meta


MOTIONLAB_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
DATASETS_ROOT = WORKSPACE_ROOT / "datasets"
if str(DATASETS_ROOT) in sys.path:
    sys.path.remove(str(DATASETS_ROOT))
sys.path.insert(0, str(DATASETS_ROOT))

from common.datautil import align_start, animation_multi, get_config, split_motion  # type: ignore  # noqa: E402
from common.rotation_conversions import rotation_6d_to_matrix  # type: ignore  # noqa: E402
from models.smpl_joint import SMPLJoint  # type: ignore  # noqa: E402


ROOT_PREDICTOR_V1_CFG = DATASETS_ROOT / "newproj" / "configs" / "root_predictor.yaml"
ROOT_PREDICTOR_V1_CKPT = DATASETS_ROOT / "checkpoints" / "newproj" / "root_predictor_v1_trainval" / "best-613-0.000000.ckpt"
ROOT_PREDICTOR_V3_CKPT = (
    DATASETS_ROOT / "checkpoints" / "newproj" / "root_predictor_v3_jointspace_legacy16_bs256_20260528" / "best.ckpt"
)
ROOT_PREDICTOR_HUMAN3D_MEAN = DATASETS_ROOT / "HumanML3D" / "mean_b_legacy16.npy"
ROOT_PREDICTOR_HUMAN3D_STD = DATASETS_ROOT / "HumanML3D" / "std_b_legacy16.npy"
ROOT_PREDICTOR_GLOBAL_MEAN = DATASETS_ROOT / "mean_std" / "global_mean.npy"
ROOT_PREDICTOR_GLOBAL_STD = DATASETS_ROOT / "mean_std" / "global_std.npy"


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the standalone preview-generation entry point.

    Returns:
        argparse.Namespace: Parsed options. See the per-argument help strings for
            the meaning of each field.
    """
    parser = argparse.ArgumentParser(description="Generate custom138 inference examples for source-text or pure-text prefix-inpaint checkpoints.")
    parser.add_argument(
        "--experiment-dir",
        type=str,
        default="./experiments/rfmotion_seperate/debug--custom138_text",
        help="Experiment directory containing config snapshots and checkpoints.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Checkpoint to load. Defaults to the highest epoch=*.ckpt under the experiment, falling back to last.ckpt.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Merged experiment config yaml to load. Defaults to the latest config_*_train.yaml in the experiment dir.",
    )
    parser.add_argument(
        "--config-assets",
        type=str,
        default=str(MOTIONLAB_ROOT / "configs" / "assets.yaml"),
        help="Assets config used when --config points to a raw experiment yaml instead of a merged config snapshot.",
    )
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--num-examples", type=int, default=4)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Number of samples to infer together. Mixed-verb batches are allowed for stage2 merged checkpoints.",
    )
    parser.add_argument(
        "--indices",
        type=str,
        default="",
        help="Optional comma-separated dataset indices to run instead of evenly spaced selection.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to use: auto, cpu, or a torch device string such as cuda:0.",
    )
    parser.add_argument(
        "--inference-mode",
        choices=["auto", "source_text", "text_inpaint"],
        default="auto",
        help="Inference route to use. Defaults to auto, which maps source_text models to source_text and pure text models to text_inpaint.",
    )
    parser.add_argument(
        "--boundary-mode",
        choices=["dataset_prefix", "donor_tail_indices", "generated_tail_chain"],
        default="dataset_prefix",
        help="Boundary source for text_inpaint inference. `dataset_prefix` keeps the dataset-provided prefix; `donor_tail_indices` replaces it with the donor event's last boundary_frames core-event frames from --donor-indices; `generated_tail_chain` runs samples sequentially and feeds the previous generated tail back in as the next prefix.",
    )
    parser.add_argument(
        "--donor-indices",
        type=str,
        default="",
        help="Comma-separated donor dataset indices aligned one-to-one with --indices when --boundary-mode=donor_tail_indices.",
    )
    parser.add_argument(
        "--no-force-boundary-condition",
        action="store_true",
        default=False,
        help="Do NOT override USE_BOUNDARY_CONDITION to True. "
             "Use this for models trained without boundary conditioning (e.g. fullseq baseline), "
             "so inference stays consistent with training.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--source-text-guidance-scale-1",
        type=float,
        default=None,
        help="Optional inference-time override for source_text_guidance_scale_1. Defaults to the loaded config value.",
    )
    parser.add_argument(
        "--source-text-guidance-scale-2",
        type=float,
        default=1.5,
        help="Inference-time override for source_text_guidance_scale_2. Defaults to 1.5 to reduce opening-frame bursts.",
    )
    parser.add_argument(
        "--render-fps",
        type=int,
        default=30,
        help="Frame rate for rendered MP4 files.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for generated previews. Defaults to <experiment>/inference_examples_root0/<timestamp>_<ckpt_stem>.",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=9,
        help="Temporal smoothing window for edited 138D features. Values <= 1 disable smoothing.",
    )
    parser.add_argument(
        "--smooth-passes",
        type=int,
        default=1,
        help="Number of moving-average smoothing passes to apply when --smooth-window is enabled.",
    )
    parser.add_argument(
        "--root-traj-source",
        choices=["feature", "root_predictor_v1", "root_predictor_v3"],
        default="feature",
        help="How to reconstruct the translated preview: use custom138 root channels directly, or reuse the datasets-side root predictor runtime.",
    )
    parser.add_argument(
        "--root-predictor-cfg",
        type=str,
        default=str(ROOT_PREDICTOR_V1_CFG),
        help="datasets-side root predictor config used when --root-traj-source selects a root predictor runtime.",
    )
    parser.add_argument(
        "--root-predictor-checkpoint",
        type=str,
        default=str(ROOT_PREDICTOR_V1_CKPT),
        help="datasets-side root predictor checkpoint used when --root-traj-source selects a root predictor runtime. If left at the v1 default and --root-traj-source=root_predictor_v3, MotionLab auto-switches to the fixed V3 joint-space checkpoint.",
    )
    parser.add_argument(
        "--root-predictor-human3d-mean",
        type=str,
        default=str(ROOT_PREDICTOR_HUMAN3D_MEAN),
        help="Legacy HumanML3D mean stats for the root predictor human3d normalizer.",
    )
    parser.add_argument(
        "--root-predictor-human3d-std",
        type=str,
        default=str(ROOT_PREDICTOR_HUMAN3D_STD),
        help="Legacy HumanML3D std stats for the root predictor human3d normalizer.",
    )
    parser.add_argument(
        "--root-predictor-global-mean",
        type=str,
        default=str(ROOT_PREDICTOR_GLOBAL_MEAN),
        help="Legacy global mean stats paired with the root predictor checkpoint.",
    )
    parser.add_argument(
        "--root-predictor-global-std",
        type=str,
        default=str(ROOT_PREDICTOR_GLOBAL_STD),
        help="Legacy global std stats paired with the root predictor checkpoint.",
    )
    parser.add_argument(
        "--root-predictor-init-mode",
        choices=["source_first", "zero"],
        default="source_first",
        help="Initialization mode for root_predictor_v3 trajectory integration.",
    )
    parser.add_argument(
        "--root-predictor-preserve-source-y",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="For root_predictor_v3, preserve the source feature-space Y trajectory while predicting X/Z.",
    )
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="Skip MP4 rendering and only save NPZ/JSON artifacts.",
    )
    return parser.parse_args()


def resolve_latest_config(experiment_dir: Path) -> Path:
    """Pick the most recent training config snapshot written into an experiment dir.

    Snapshots are named ``config_<timestamp>_train.yaml``, so lexicographic ordering
    is chronological ordering.

    Args:
        experiment_dir (Path): Experiment directory, e.g.
            ``experiments/rfmotion_seperate/<run_name>``.

    Returns:
        Path: Path to the newest ``config_*_train.yaml``.

    Raises:
        FileNotFoundError: If the directory contains no such snapshot.
    """
    candidates = sorted(experiment_dir.glob("config_*_train.yaml"))
    if not candidates:
        raise FileNotFoundError(f"No config_*_train.yaml found under {experiment_dir}")
    return candidates[-1]


def load_runtime_config(config_path: Path, config_assets_path: Path) -> OmegaConf:
    """Load a config yaml and expand it into a fully merged runtime config.

    A merged training snapshot already contains ``model.denoiser`` and is returned
    unchanged. A raw experiment yaml instead only names its model target, so it is
    merged with ``configs/base.yaml``, the resolved model module config, and the
    assets config. Module resolution is done with the process cwd temporarily set to
    the motionlab package root because ``get_module_config`` resolves relative paths.

    Args:
        config_path (Path): Merged training snapshot or raw experiment yaml.
        config_assets_path (Path): ``configs/assets.yaml``-style file supplying
            dataset/model asset paths. Only used for the raw-yaml branch.

    Returns:
        OmegaConf: Runtime config ready to hand to ``get_datasets``/``get_model``.
    """
    cfg_loaded = OmegaConf.load(config_path)
    if OmegaConf.select(cfg_loaded, "model.denoiser", default=None) is not None:
        return cfg_loaded

    base_cfg_path = MOTIONLAB_ROOT / "configs" / "base.yaml"
    cfg_base = OmegaConf.load(base_cfg_path)
    cfg_exp = OmegaConf.merge(cfg_base, cfg_loaded)
    with temporary_cwd(MOTIONLAB_ROOT):
        cfg_model = get_module_config(cfg_exp.model, cfg_exp.model.target)
    cfg_assets = OmegaConf.load(config_assets_path)
    return OmegaConf.merge(cfg_exp, cfg_model, cfg_assets)


DEFAULT_CONFIG_ASSETS = MOTIONLAB_ROOT / "configs" / "assets.yaml"


def add_config_arguments(parser, snapshot_pattern: str = "config_*_train.yaml") -> None:
    """Register the ``--config`` / ``--config-assets`` pair on an argument parser.

    Every entry point that loads a generator needs the same two options, so they are
    registered from one place to keep the flag names and help text identical.

    Args:
        parser (argparse.ArgumentParser): Parser to add the two options to.
        snapshot_pattern (str): Snapshot glob this entry point falls back to, quoted
            in the help text so ``--help`` states what the default actually looks for.

    Returns:
        None.
    """
    parser.add_argument(
        "--config", default=None,
        help=f"Config yaml. Defaults to the newest {snapshot_pattern} inside the "
             f"experiment directory, which only exists for a locally trained run. "
             f"Pass the matching yaml from motionlab/configs/ otherwise.")
    parser.add_argument(
        "--config-assets", default=str(DEFAULT_CONFIG_ASSETS),
        help="assets.yaml supplying dataset and model asset paths. Only consulted "
             "when --config is a raw experiment yaml rather than a merged snapshot.")


def resolve_runtime_config(experiment_dir,
                           config_path=None,
                           config_assets_path=None,
                           snapshot_pattern: str = "config_*_train.yaml"):
    """Load the runtime config for an experiment, preferring an explicit path.

    Training writes a merged ``config_*_train.yaml`` snapshot into the experiment
    directory, and the entry points used to read only that. A clone that downloaded
    the released checkpoints has no such snapshot, so ``config_path`` takes priority
    and accepts the raw experiment yaml committed under ``motionlab/configs/``;
    :func:`load_runtime_config` expands it into the same runtime config.

    Args:
        experiment_dir (Path): Experiment directory to search when no explicit
            config is given.
        config_path (Path | str | None): Explicit config yaml. Wins when set.
        config_assets_path (Path | str | None): assets.yaml for the raw-yaml branch.
            Defaults to ``motionlab/configs/assets.yaml``.
        snapshot_pattern (str): Glob for the fallback snapshot.

    Returns:
        OmegaConf: Runtime config ready to hand to ``get_datasets``/``get_model``.

    Raises:
        FileNotFoundError: If no explicit config was given and the experiment
            directory holds no matching snapshot. The message names the configs
            that ship with the repository.
    """
    assets = Path(config_assets_path) if config_assets_path else DEFAULT_CONFIG_ASSETS
    if config_path:
        return load_runtime_config(Path(config_path), assets)
    experiment_dir = Path(experiment_dir)
    candidates = sorted(experiment_dir.glob(snapshot_pattern))
    if not candidates:
        shipped = sorted(p.name for p in (MOTIONLAB_ROOT / "configs").glob("config_*.yaml"))
        raise FileNotFoundError(
            f"No {snapshot_pattern} in {experiment_dir}. That snapshot is written by "
            f"train.py, so it only exists for a run trained in place. Pass --config "
            f"with the experiment yaml this checkpoint was trained from; the ones "
            f"shipped in motionlab/configs/ are: {', '.join(shipped)}")
    return load_runtime_config(candidates[-1], assets)


def resolve_best_checkpoint(experiment_dir: Path) -> Path:
    """Select the highest-epoch checkpoint under an experiment directory.

    Scans ``<experiment_dir>/checkpoints/epoch=*.ckpt`` and returns the one with the
    largest epoch number; files whose stem does not parse are skipped. Falls back to
    ``last.ckpt`` when no epoch checkpoint exists. Note this is "latest", not
    "best by validation metric".

    Args:
        experiment_dir (Path): Experiment directory containing a ``checkpoints/`` subdir.

    Returns:
        Path: Selected checkpoint file.

    Raises:
        FileNotFoundError: If neither an epoch checkpoint nor ``last.ckpt`` exists.
    """
    checkpoint_dir = experiment_dir / "checkpoints"
    epoch_ckpts: list[tuple[int, Path]] = []
    for path in checkpoint_dir.glob("epoch=*.ckpt"):
        stem = path.stem
        try:
            epoch = int(stem.split("=")[1])
        except (IndexError, ValueError):
            continue
        epoch_ckpts.append((epoch, path))
    if epoch_ckpts:
        epoch_ckpts.sort(key=lambda item: item[0])
        return epoch_ckpts[-1][1]
    last_ckpt = checkpoint_dir / "last.ckpt"
    if last_ckpt.is_file():
        return last_ckpt
    raise FileNotFoundError(f"No checkpoint found under {checkpoint_dir}")


def resolve_runtime_device(requested_device: str) -> tuple[torch.device, str, int | list[int]]:
    """Translate a device request into the torch/Lightning triple used by the config.

    Args:
        requested_device (str): ``"auto"``, ``"cpu"``, or a torch device string such
            as ``"cuda:1"``. ``"auto"`` picks ``cuda:0`` when CUDA is available and
            falls back to CPU.

    Returns:
        tuple: ``(device, accelerator, devices)`` where ``device`` is a
            ``torch.device``, ``accelerator`` is ``"gpu"`` or ``"cpu"`` for
            ``cfg.ACCELERATOR``, and ``devices`` is the GPU index list (``[i]``) or
            ``1`` for CPU, for ``cfg.DEVICE``.

    Raises:
        RuntimeError: If a CUDA device is requested but CUDA is unavailable.
    """
    requested = requested_device.strip().lower()
    if requested == "auto":
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            return torch.device("cuda:0"), "gpu", [0]
        return torch.device("cpu"), "cpu", 1

    device = torch.device(requested_device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested device {requested_device}, but CUDA is not available in this shell.")
        gpu_index = 0 if device.index is None else int(device.index)
        return torch.device(f"cuda:{gpu_index}"), "gpu", [gpu_index]

    return torch.device("cpu"), "cpu", 1


def choose_indices(dataset_size: int, num_examples: int, raw_indices: str) -> list[int]:
    """Resolve which dataset rows to run, either explicitly or evenly spaced.

    Args:
        dataset_size (int): Number of items in the split being sampled.
        num_examples (int): Requested sample count when no explicit indices are given;
            indices are then spread evenly across the whole split.
        raw_indices (str): Comma-separated explicit indices. Empty/blank means "use
            evenly spaced selection".

    Returns:
        list[int]: Deduplicated indices in request order (or ascending order for the
            evenly spaced case). Empty when ``dataset_size`` is 0 and no explicit
            indices were given.

    Raises:
        IndexError: If any index falls outside ``[0, dataset_size)``.
    """
    if raw_indices.strip():
        indices = [int(token.strip()) for token in raw_indices.split(",") if token.strip()]
    else:
        if dataset_size == 0:
            return []
        count = max(1, min(num_examples, dataset_size))
        indices = np.linspace(0, dataset_size - 1, num=count, dtype=int).tolist()
    normalized = []
    for idx in indices:
        if idx < 0 or idx >= dataset_size:
            raise IndexError(f"Index {idx} is out of bounds for dataset of size {dataset_size}")
        if idx not in normalized:
            normalized.append(idx)
    return normalized


def parse_explicit_indices(raw_indices: str, *, arg_name: str) -> list[int]:
    """Parse a comma-separated integer list, with the CLI flag name in the error text.

    Unlike :func:`choose_indices` this performs no bounds checking or deduplication.

    Args:
        raw_indices (str): Comma-separated integers; blank yields an empty list.
        arg_name (str): CLI flag name quoted in the error message, e.g. ``--donor-indices``.

    Returns:
        list[int]: Parsed indices in the order given.

    Raises:
        ValueError: If any token is not an integer.
    """
    if not raw_indices.strip():
        return []
    try:
        return [int(token.strip()) for token in raw_indices.split(",") if token.strip()]
    except ValueError as exc:
        raise ValueError(f"{arg_name} must be a comma-separated list of integers, got: {raw_indices}") from exc


def move_batch_to_device(batch: dict, device: torch.device) -> dict:
    """Copy a collated batch onto a device, leaving non-tensor entries untouched.

    Args:
        batch (dict): Collated batch; string/list metadata such as ``text``, ``key``
            and ``verb`` is passed through by reference.
        device (torch.device): Target device.

    Returns:
        dict: New dict with the same keys; tensors moved, everything else shared with
            the input.
    """
    moved = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def _infer_verb_lora_rank(state_dict: dict[str, torch.Tensor]) -> int:
    """Recover the LoRA rank from a stage2 checkpoint's first verb-LoRA ``A`` matrix.

    Args:
        state_dict (dict): Checkpoint state dict containing keys prefixed with
            ``VERB_LORA_PREFIX``.

    Returns:
        int: LoRA rank, i.e. the leading dimension of an ``A`` factor.

    Raises:
        ValueError: If no verb-LoRA ``A`` tensor is present, or one is not a 2D tensor.
    """
    for key, value in state_dict.items():
        if key.startswith(VERB_LORA_PREFIX) and key.endswith(".A"):
            if not torch.is_tensor(value) or value.ndim != 2:
                raise ValueError(f"Unexpected LoRA tensor for {key}: {type(value)} shape={getattr(value, 'shape', None)}")
            return int(value.shape[0])
    raise ValueError("Unable to infer verb LoRA rank from checkpoint state_dict.")


def _load_checkpoint_into_model(model, checkpoint_path: Path) -> dict[str, object]:
    """Load a stage1 or stage2 verb-LoRA checkpoint into ``model`` in place.

    Stage1 checkpoints are loaded directly; the only tolerated missing keys are
    ``role_embed`` parameters, which post-date some checkpoints and are zero-init
    no-ops for pure generation. Stage2 checkpoints carry per-verb LoRA weights, so the
    denoiser's LoRA bank is built first (rank inferred from the state dict) and then
    the full state dict must match exactly. Merged stage2 checkpoints that contain
    only LoRA weights and no base weights are rejected because they cannot run alone.

    Args:
        model: rfmotion Lightning module to populate. Mutated in place, and for stage2
            checkpoints its denoiser gains a verb LoRA bank.
        checkpoint_path (Path): ``.ckpt`` file to load.

    Returns:
        dict: Checkpoint metadata with keys ``checkpoint_kind``
            (``"standard"`` or ``"stage2_verb_lora_merged"``), ``trained_verbs``,
            ``state_verbs`` (verbs present in the LoRA bank) and ``verb_best``.

    Raises:
        ValueError: If the file holds no usable state dict, or holds LoRA weights only.
        AttributeError: If a stage2 checkpoint is given but the model has no
            ``denoiser.build_verb_lora_bank``.
        RuntimeError: On any key mismatch beyond the tolerated ``role_embed`` case.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)
    if not isinstance(state_dict, dict):
        raise ValueError(f"Checkpoint missing valid state_dict: {checkpoint_path}")

    stage2_state, trained_verbs, verb_best, state_verbs = load_state_dict_and_meta(str(checkpoint_path))
    has_stage2_lora = bool(state_verbs)

    if not has_stage2_lora:
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        # role_embed params (motion/text role embeddings) were added after some
        # checkpoints were trained; they are zero-init no-ops for pure generation
        # (source=None), so tolerate their absence. Any OTHER mismatch is a bug.
        missing_bad = [k for k in missing if "role_embed" not in k]
        if missing_bad or list(unexpected):
            raise RuntimeError(
                f"Checkpoint key mismatch for {checkpoint_path}: "
                f"missing={missing_bad} unexpected={list(unexpected)}"
            )
        return {
            "checkpoint_kind": "standard",
            "trained_verbs": [],
            "state_verbs": [],
            "verb_best": {},
        }

    has_base_weights = any(not key.startswith(VERB_LORA_PREFIX) for key in stage2_state.keys())
    if not has_base_weights:
        raise ValueError(
            f"Checkpoint contains only verb LoRA weights and cannot run standalone: {checkpoint_path}. "
            "Use merged_last.ckpt instead of lora_merged_last.ckpt."
        )

    if not hasattr(model, "denoiser") or not hasattr(model.denoiser, "build_verb_lora_bank"):
        raise AttributeError("Model does not expose denoiser.build_verb_lora_bank required for stage2 inference.")

    lora_rank = _infer_verb_lora_rank(stage2_state)
    model.denoiser.build_verb_lora_bank(
        verbs=state_verbs,
        rank=lora_rank,
        init_scale=0.0,
        scale=1.0,
    )
    missing_keys, unexpected_keys = model.load_state_dict(stage2_state, strict=False)
    missing_keys = list(missing_keys)
    unexpected_keys = list(unexpected_keys)
    if unexpected_keys:
        raise RuntimeError(
            "Stage2 checkpoint has unexpected keys; "
            f"first keys: {unexpected_keys[:10]}"
        )
    if missing_keys:
        raise RuntimeError(
            "Stage2 checkpoint is missing model keys after LoRA bank initialization; "
            f"first keys: {missing_keys[:10]}"
        )
    return {
        "checkpoint_kind": "stage2_verb_lora_merged",
        "trained_verbs": list(trained_verbs),
        "state_verbs": list(state_verbs),
        "verb_best": dict(verb_best),
    }


def _normalize_batch_verb_labels_for_inference(verbs) -> list[str]:
    """Normalize a batch ``verb`` field into a list of non-empty stripped labels.

    Args:
        verbs: ``None``, a single verb string, or a sequence of verb strings.

    Returns:
        list[str]: One stripped verb label per batch row.

    Raises:
        KeyError: If ``verbs`` is None (stage2 inference cannot select a LoRA).
        ValueError: If any label is empty after stripping.
    """
    if verbs is None:
        raise KeyError("Stage2 inference requires 'verb' in the batch to select the active LoRA.")
    if isinstance(verbs, str):
        batch_verbs = [str(verbs).strip()]
    else:
        batch_verbs = [str(verb).strip() for verb in verbs]
    if any(not verb for verb in batch_verbs):
        raise ValueError("Stage2 inference requires every sample in the batch to have a non-empty verb label.")
    return batch_verbs


def _set_active_verb_from_batch(model, batch: dict, checkpoint_meta: dict[str, object]) -> str | None:
    """Select the denoiser's active verb LoRA from the verbs present in a batch.

    No-op for stage1 checkpoints (no LoRA bank). For a stage2 checkpoint the batch is
    required to carry verbs, all of which must exist in the bank. A homogeneous batch
    activates that single verb globally; a mixed-verb batch clears the global
    selection so per-row ``verb_labels`` passed to ``diffusion_reverse`` take over.

    Args:
        model: rfmotion model whose ``denoiser.set_active_verb`` is called.
        batch (dict): Collated batch; ``batch["verb"]`` is read.
        checkpoint_meta (dict): Metadata from :func:`_load_checkpoint_into_model`.

    Returns:
        str | None: The globally activated verb, or None for stage1 / mixed batches.

    Raises:
        KeyError: If a batch verb is absent from the checkpoint's LoRA bank, or the
            batch carries no verbs at all for a stage2 checkpoint.
    """
    state_verbs = [str(verb) for verb in checkpoint_meta.get("state_verbs", []) or []]
    if not state_verbs:
        return None
    batch_verbs = _normalize_batch_verb_labels_for_inference(batch.get("verb"))
    missing_verbs = sorted({verb for verb in batch_verbs if verb not in state_verbs})
    if missing_verbs:
        raise KeyError(
            f"Verb(s) {missing_verbs} are missing from the stage2 checkpoint. "
            f"Available verbs: {state_verbs[:10]}{'...' if len(state_verbs) > 10 else ''}"
        )
    unique_verbs = sorted({verb for verb in batch_verbs if verb})
    if len(unique_verbs) != 1:
        if hasattr(model, "denoiser") and hasattr(model.denoiser, "set_active_verb"):
            model.denoiser.set_active_verb(None)
        return None
    active_verb = unique_verbs[0]
    model.denoiser.set_active_verb(active_verb)
    return active_verb


def _get_batch_verb_labels_for_inference(batch: dict) -> list[str] | None:
    """Return verb labels for LoRA selection, or None when not applicable.

    Returns None for stage1 models where batch verbs are absent or all empty.
    Raises ValueError only when verbs are present but partially empty (misconfiguration).
    """
    verbs = batch.get("verb")
    if verbs is None:
        return None
    if isinstance(verbs, str):
        batch_verbs = [verbs.strip()]
    else:
        batch_verbs = [str(v).strip() for v in verbs]
    # Stage1 fullseq models: verbs are all empty strings — not a LoRA selection context.
    if not any(batch_verbs):
        return None
    # Stage2 models: every sample must have a non-empty verb.
    if any(not v for v in batch_verbs):
        raise ValueError("Stage2 inference requires every sample in the batch to have a non-empty verb label.")
    return batch_verbs


def load_model_and_dataset(cfg: OmegaConf, checkpoint_path: Path, split: str, device: torch.device):
    """Build the datamodule and model for a config, load weights, and set eval mode.

    Args:
        cfg (OmegaConf): Runtime config from :func:`load_runtime_config`.
        checkpoint_path (Path): Checkpoint to load into the model.
        split (str): ``"val"`` or ``"test"``; anything other than ``"val"`` selects
            the test dataset.
        device (torch.device): Device the model is moved to.

    Returns:
        tuple: ``(model, datamodule, dataset, checkpoint_meta)`` where ``dataset`` is
            the split's dataset object and ``checkpoint_meta`` is the dict returned by
            :func:`_load_checkpoint_into_model`.
    """
    datasets = get_datasets(cfg)
    datamodule = datasets[0]
    dataset = datamodule.val_dataset if split == "val" else datamodule.test_dataset

    model = get_model(cfg, datamodule)
    checkpoint_meta = _load_checkpoint_into_model(model, checkpoint_path)
    model = model.to(device)
    model.eval()
    return model, datamodule, dataset, checkpoint_meta


def apply_source_text_guidance_overrides(
    model,
    *,
    scale1: float | None = None,
    scale2: float | None = None,
) -> dict[str, float]:
    """Override the model's source-text classifier-free guidance scales in place.

    Args:
        model: rfmotion model carrying ``source_text_guidance_scale_1/_2``.
        scale1 (float, optional): New value for the source-conditioning guidance
            scale. Defaults to None, which leaves the config value untouched.
        scale2 (float, optional): New value for the text-conditioning guidance scale.
            Defaults to None, which leaves the config value untouched.

    Returns:
        dict[str, float]: Only the scales that were actually overridden, read back
            from the model.

    Raises:
        AttributeError: If a scale is requested but the model does not expose it,
            which means the checkpoint is not a source_text model.
    """
    applied: dict[str, float] = {}
    if scale1 is not None:
        if not hasattr(model, "source_text_guidance_scale_1"):
            raise AttributeError("Model does not expose source_text_guidance_scale_1 for inference override.")
        setattr(model, "source_text_guidance_scale_1", float(scale1))
        applied["source_text_guidance_scale_1"] = float(getattr(model, "source_text_guidance_scale_1"))
    if scale2 is not None:
        if not hasattr(model, "source_text_guidance_scale_2"):
            raise AttributeError("Model does not expose source_text_guidance_scale_2 for inference override.")
        setattr(model, "source_text_guidance_scale_2", float(scale2))
        applied["source_text_guidance_scale_2"] = float(getattr(model, "source_text_guidance_scale_2"))
    return applied


def resolve_inference_mode(requested_mode: str, model_condition_type: str | None) -> str:
    """Map the requested inference route to a concrete one and validate compatibility.

    ``auto`` resolves a ``source_text`` model to the ``source_text`` editing route and
    a pure ``text`` model to the ``text_inpaint`` route. An explicit request is only
    accepted when it matches the checkpoint's ``condition_type``.

    Args:
        requested_mode (str): ``"auto"``, ``"source_text"`` or ``"text_inpaint"``.
        model_condition_type (str, optional): ``model.condition_type`` from the config.

    Returns:
        str: ``"source_text"`` or ``"text_inpaint"``.

    Raises:
        ValueError: If the condition type is unknown, or conflicts with an explicit
            mode request.
    """
    normalized_condition_type = str(model_condition_type or "").strip()
    if requested_mode == "auto":
        if normalized_condition_type == "source_text":
            return "source_text"
        if normalized_condition_type == "text":
            return "text_inpaint"
        raise ValueError(f"Unsupported model condition_type for auto inference mode: {normalized_condition_type!r}")
    if requested_mode == "source_text" and normalized_condition_type != "source_text":
        raise ValueError(
            f"inference_mode=source_text requires condition_type='source_text', got {normalized_condition_type!r}"
        )
    if requested_mode == "text_inpaint" and normalized_condition_type != "text":
        raise ValueError(
            f"inference_mode=text_inpaint requires condition_type='text', got {normalized_condition_type!r}"
        )
    return requested_mode


@contextmanager
def temporary_cwd(path: Path):
    """Context manager that chdirs into ``path`` and restores the previous cwd on exit.

    Needed because several config/model loaders resolve asset paths relative to the
    process working directory.

    Args:
        path (Path): Directory to switch into for the duration of the block.
    """
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def load_root_predictor_v1(
    cfg_path: Path,
    checkpoint_path: Path,
    human3d_mean_path: Path,
    human3d_std_path: Path,
    global_mean_path: Path,
    global_std_path: Path,
    device: torch.device,
) -> dict[str, object]:
    """Load the legacy v1 root-motion predictor and its two normalizers.

    The v1 predictor consumes leg/root rot6d plus discrete foot-contact ids and
    regresses a normalized absolute root position, so it needs both the legacy
    HumanML3D per-joint stats and the legacy global root stats.

    Args:
        cfg_path (Path): Root predictor yaml describing the network.
        checkpoint_path (Path): Root predictor ``.ckpt``.
        human3d_mean_path (Path): Legacy HumanML3D mean stats ``.npy``.
        human3d_std_path (Path): Legacy HumanML3D std stats ``.npy``.
        global_mean_path (Path): Legacy global root mean stats ``.npy``.
        global_std_path (Path): Legacy global root std stats ``.npy``.
        device (torch.device): Device the predictor is moved to.

    Returns:
        dict: Runtime bundle understood by
            :func:`reconstruct_root_predictor_trajectory_joints`, with keys
            ``version`` (``"v1"``), ``net`` (the eval-mode module), the six input
            paths as strings, and ``leg_joint_ids``/``contact_joint_ids`` tuples.

    Raises:
        FileNotFoundError: If any of the six artifacts is missing.
    """
    for required_path in [
        cfg_path,
        checkpoint_path,
        human3d_mean_path,
        human3d_std_path,
        global_mean_path,
        global_std_path,
    ]:
        if not required_path.is_file():
            raise FileNotFoundError(f"Required root predictor artifact not found: {required_path}")

    from data.datasetutil import MotionNormalizer  # type: ignore  # noqa: E402
    from newproj.models.root_predictor import (  # type: ignore  # noqa: E402
        CONTACT_JOINT_IDS,
        LEG_JOINT_IDS_NO_ROOT,
        _build_root_model,
        _load_root_checkpoint,
    )

    with temporary_cwd(DATASETS_ROOT):
        root_net, _ = _build_root_model(str(cfg_path), "v1", device=device)

    root_net.normalizer = MotionNormalizer(
        "human3d",
        mean_path=str(human3d_mean_path),
        std_path=str(human3d_std_path),
    )
    root_net.global_normalizer = MotionNormalizer(
        "global",
        mean_path=str(global_mean_path),
        std_path=str(global_std_path),
    )
    _load_root_checkpoint(root_net, str(checkpoint_path))
    root_net = root_net.to(device)
    root_net.eval()

    return {
        "version": "v1",
        "net": root_net,
        "cfg_path": str(cfg_path),
        "checkpoint_path": str(checkpoint_path),
        "human3d_mean_path": str(human3d_mean_path),
        "human3d_std_path": str(human3d_std_path),
        "global_mean_path": str(global_mean_path),
        "global_std_path": str(global_std_path),
        "leg_joint_ids": tuple(int(joint_id) for joint_id in LEG_JOINT_IDS_NO_ROOT),
        "contact_joint_ids": tuple(int(joint_id) for joint_id in CONTACT_JOINT_IDS),
    }


def _strip_module_prefix(state_dict: dict[str, object]) -> dict[str, object]:
    if not any(str(key).startswith("module.") for key in state_dict.keys()):
        return state_dict
    return {str(key)[7:] if str(key).startswith("module.") else str(key): value for key, value in state_dict.items()}


def _resolve_root_predictor_checkpoint(root_traj_source: str, checkpoint_arg: str) -> Path:
    """Auto-upgrade the default v1 checkpoint path when the v3 predictor is requested.

    Lets callers select ``--root-traj-source root_predictor_v3`` without also having
    to pass the matching ``--root-predictor-checkpoint``. An explicitly supplied
    checkpoint is always honoured.

    Args:
        root_traj_source (str): ``"feature"``, ``"root_predictor_v1"`` or
            ``"root_predictor_v3"``.
        checkpoint_arg (str): Checkpoint path as given on the command line.

    Returns:
        Path: Resolved checkpoint path.
    """
    checkpoint_path = Path(checkpoint_arg).resolve()
    if root_traj_source == "root_predictor_v3" and checkpoint_path == ROOT_PREDICTOR_V1_CKPT.resolve():
        return ROOT_PREDICTOR_V3_CKPT.resolve()
    return checkpoint_path


def load_root_predictor_v3(
    cfg_path: Path,
    checkpoint_path: Path,
    human3d_mean_path: Path,
    human3d_std_path: Path,
    device: torch.device,
    *,
    init_mode: str,
    preserve_source_y: bool,
) -> dict[str, object]:
    """Load the v3 joint-space root-motion predictor used for evaluation exports.

    v3 is built directly from the yaml's ``MODEL`` block, consumes normalized
    spine/leg/root rot6d, and integrates a root trajectory from an initial position,
    so it needs only the HumanML3D stats. Checkpoints saved from a DDP or Lightning
    wrapper are accepted: ``module.``/``net.`` key prefixes are stripped before
    loading, and loading is non-strict as long as at least one key matches.

    Args:
        cfg_path (Path): Root predictor yaml whose ``MODEL`` block defines the network.
        checkpoint_path (Path): Root predictor ``.ckpt``.
        human3d_mean_path (Path): Legacy HumanML3D mean stats ``.npy``.
        human3d_std_path (Path): Legacy HumanML3D std stats ``.npy``.
        device (torch.device): Device the predictor is moved to.
        init_mode (str): ``"source_first"`` starts integration from the input
            feature's first-frame root position; ``"zero"`` starts at the origin.
        preserve_source_y (bool): When True the predicted trajectory keeps the input
            feature's Y (height) channel and only X/Z are taken from the prediction.

    Returns:
        dict: Runtime bundle understood by
            :func:`reconstruct_root_predictor_trajectory_joints`, with keys
            ``version`` (``"v3"``), ``net``, the artifact paths (``global_mean_path``
            and ``global_std_path`` are empty strings, unused by v3), ``init_mode``
            and ``preserve_source_y``.

    Raises:
        FileNotFoundError: If any of the four artifacts is missing.
        ValueError: If the checkpoint contains no state dict.
        RuntimeError: If no checkpoint key matches the constructed network.
    """
    for required_path in [cfg_path, checkpoint_path, human3d_mean_path, human3d_std_path]:
        if not required_path.is_file():
            raise FileNotFoundError(f"Required root predictor artifact not found: {required_path}")

    from data.datasetutil import MotionNormalizer  # type: ignore  # noqa: E402
    from newproj.models.root_predictor import RootMotionPredictorV3  # type: ignore  # noqa: E402

    cfg = get_config(str(cfg_path), merge=False)
    model_cfg = cfg.MODEL
    with temporary_cwd(DATASETS_ROOT):
        root_net = RootMotionPredictorV3(
            d_model=int(model_cfg.D_MODEL),
            n_heads=int(model_cfg.N_HEADS),
            n_layers=int(model_cfg.N_LAYERS),
            d_ff=int(model_cfg.D_FF),
            dropout=float(model_cfg.DROPOUT),
            root_vel_is_normalized=bool(model_cfg.ROOT_VEL_IS_NORMALIZED),
            include_root_rot6d_input=bool(model_cfg.INCLUDE_ROOT_ROT6D_INPUT),
            contact_y_th=float(model_cfg.CONTACT_Y_TH),
            contact_v_th=float(model_cfg.CONTACT_V_TH),
            contact_tau_y=float(model_cfg.CONTACT_TAU_Y),
            contact_tau_v=float(model_cfg.CONTACT_TAU_V),
            foot_loss_floor=float(model_cfg.FOOT_LOSS_FLOOR),
            smpl_model_path=str(model_cfg.SMPL_MODEL_PATH),
        )

    root_net.normalizer = MotionNormalizer(
        "human3d",
        mean_path=str(human3d_mean_path),
        std_path=str(human3d_std_path),
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)
    if not isinstance(state_dict, dict):
        raise ValueError(f"Invalid root predictor checkpoint format: {checkpoint_path}")
    state_dict = _strip_module_prefix(state_dict)
    if any(str(key).startswith("net.") for key in state_dict.keys()):
        state_dict = {str(key)[len("net.") :]: value for key, value in state_dict.items() if str(key).startswith("net.")}

    matched = len(set(state_dict.keys()) & set(root_net.state_dict().keys()))
    missing, unexpected = root_net.load_state_dict(state_dict, strict=False)
    if matched <= 0:
        raise RuntimeError(f"No matched keys when loading root predictor checkpoint: {checkpoint_path}")

    root_net = root_net.to(device)
    root_net.eval()
    return {
        "version": "v3",
        "net": root_net,
        "cfg_path": str(cfg_path),
        "checkpoint_path": str(checkpoint_path),
        "human3d_mean_path": str(human3d_mean_path),
        "human3d_std_path": str(human3d_std_path),
        "global_mean_path": "",
        "global_std_path": "",
        "init_mode": str(init_mode),
        "preserve_source_y": bool(preserve_source_y),
    }


def resolve_smpl_model_path(cfg: OmegaConf) -> Path:
    """Locate an SMPL/SMPL-X body model file for forward kinematics.

    Tries ``cfg.DATASET.SMPLH_PATH`` first (absolute, then relative to the motionlab
    package and to the repository root), then the two conventional in-repo locations.

    Args:
        cfg (OmegaConf): Runtime config, optionally carrying ``DATASET.SMPLH_PATH``.

    Returns:
        Path: First candidate that exists on disk.

    Raises:
        FileNotFoundError: If no candidate exists.
    """
    candidates: list[Path] = []
    smpl_cfg = getattr(getattr(cfg, "DATASET", object()), "SMPLH_PATH", None)
    if smpl_cfg:
        smpl_path = Path(str(smpl_cfg))
        if smpl_path.is_absolute():
            candidates.append(smpl_path)
        else:
            candidates.append((Path(__file__).resolve().parent / smpl_path).resolve())
            candidates.append((WORKSPACE_ROOT / smpl_path).resolve())

    candidates.extend(
        [
            (WORKSPACE_ROOT / "datasets" / "models" / "SMPLX_NEUTRAL.npz").resolve(),
            (WORKSPACE_ROOT / "InterGen" / "body_models" / "smplx" / "SMPLX_NEUTRAL.npz").resolve(),
        ]
    )

    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Unable to locate an SMPL/SMPLX model for custom138 reconstruction.")


def generate_source_text_features_batch(model, batch: dict, stage: str = "demo") -> dict[str, torch.Tensor]:
    """Run the source_text editing route: edit a source motion under a text instruction.

    Both source and target motions are encoded into the model's latent space and the
    reverse rectified-flow pass is run with a triple-prompt batch layout
    (``["", ..., "", ..., text...]``) implementing dual classifier-free guidance over
    the source and text conditions.

    Args:
        model: rfmotion model with ``condition_type='source_text'``.
        batch (dict): Device-resident batch providing ``text`` plus the paired motion
            fields consumed by ``model.get_paired_motion_one``.
        stage (str): Stage tag forwarded to ``diffusion_reverse``. Defaults to ``"demo"``.

    Returns:
        dict[str, torch.Tensor]: CPU tensors of shape ``(B, T, 138)`` in normalized
            138D space, under keys ``source_features``, ``target_features`` and
            ``edited_features`` (the generated edit).
    """
    text = batch["text"]
    if isinstance(text, str):
        text = [text]
    elif isinstance(text, list):
        text = text
    else:
        text = list(text)
    verb_labels = _get_batch_verb_labels_for_inference(batch)

    with torch.no_grad():
        source_motion, source_lengths, target_motion, target_lengths = model.get_paired_motion_one(batch)
        source_motion_z, source_lengths_z, _ = model.encode_motion_into_latent(source_motion, source_lengths)
        target_motion_z, target_lengths_z, _ = model.encode_motion_into_latent(target_motion, target_lengths)

        encoder_hidden_states_lengths = [77] * len(text) * 3
        prompts = [""] * len(text) * 2 + text
        encoder_hidden_states = model.text_encoder(prompts)

        edited_motion_z = model.diffusion_reverse(
            stage=stage,
            text=encoder_hidden_states,
            text_lengths=encoder_hidden_states_lengths,
            source_motion=source_motion_z,
            source_lengths=source_lengths,
            source_lengths_z=source_lengths_z,
            target_motion=target_motion_z,
            target_lengths=target_lengths,
            target_lengths_z=target_lengths_z,
            verb_labels=verb_labels,
        )
        edited_motion = model.decode_latent_into_motion(edited_motion_z, target_lengths, target_lengths_z)

    return {
        "source_features": source_motion.detach().cpu(),
        "target_features": target_motion.detach().cpu(),
        "edited_features": edited_motion.detach().cpu(),
    }


def generate_source_text_features(model, batch: dict) -> dict[str, torch.Tensor]:
    """Single-sample wrapper around :func:`generate_source_text_features_batch`.

    Args:
        model: rfmotion model with ``condition_type='source_text'``.
        batch (dict): Batch holding exactly the sample of interest in row 0.

    Returns:
        dict[str, torch.Tensor]: Same keys as the batched version, each unbatched to
            shape ``(T, 138)`` by taking row 0.
    """
    batch_result = generate_source_text_features_batch(model, batch)
    return {
        "source_features": batch_result["source_features"][0],
        "target_features": batch_result["target_features"][0],
        "edited_features": batch_result["edited_features"][0],
    }


def _build_prefix_inpaint_full_reference(
    source_motion: torch.Tensor,
    source_lengths,
    target_motion: torch.Tensor,
    target_lengths,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Build the padded [prefix | event] canvas used by the prefix-inpainting route.

    Per row the full sequence is the boundary prefix followed by the target event, so
    the canvas width is the batch maximum of ``source_len + target_len``. Requested
    lengths are clamped to the tensors actually provided.

    Args:
        source_motion (torch.Tensor): Shape ``(B, Ts, 138)``. Normalized prefix frames.
        source_lengths: Per-row valid prefix length.
        target_motion (torch.Tensor): Shape ``(B, Tt, 138)``. Normalized ground-truth
            event frames, used here only for the reference copy.
        target_lengths: Per-row valid event length.

    Returns:
        tuple: ``(full_template, full_reference, full_lengths)``. ``full_template`` is
            an all-zero ``(B, Tmax, 138)`` tensor giving the generator its output
            shape; ``full_reference`` is the same shape filled with
            ``[prefix | ground-truth event]`` for later comparison; ``full_lengths``
            is the per-row valid length.
    """
    source_lengths = [max(0, min(int(length), int(source_motion.shape[1]))) for length in source_lengths]
    target_lengths = [max(0, min(int(length), int(target_motion.shape[1]))) for length in target_lengths]
    full_lengths = [int(source_len) + int(target_len) for source_len, target_len in zip(source_lengths, target_lengths)]
    max_full_len = max(full_lengths) if full_lengths else 1

    full_template = target_motion.new_zeros((target_motion.shape[0], max_full_len, target_motion.shape[-1]))
    full_reference = target_motion.new_zeros((target_motion.shape[0], max_full_len, target_motion.shape[-1]))

    for row_index, (source_len, target_len) in enumerate(zip(source_lengths, target_lengths)):
        if source_len > 0:
            full_reference[row_index, :source_len] = source_motion[row_index, :source_len]
        if target_len > 0:
            full_reference[row_index, source_len : source_len + target_len] = target_motion[row_index, :target_len]

    return full_template, full_reference, full_lengths


def generate_text_inpaint_features_batch(model, batch: dict) -> dict[str, torch.Tensor]:
    """Run the prefix-inpainting route used by the event baseline (model 1).

    The boundary prefix is clamped into the generated sequence at every reverse step,
    so the model continues from the previous event's tail while the text prompt drives
    the new event. Prompts are laid out as ``["", ..., text...]`` for single
    classifier-free guidance.

    Args:
        model: rfmotion model with ``condition_type='text'`` and no VAE.
        batch (dict): Device-resident batch requiring ``text``, ``source_motion``
            ``(B, Ts, 138)``, ``length_source``, plus the target fields consumed by
            ``model.get_paired_motion_one``.

    Returns:
        dict[str, torch.Tensor]: CPU tensors in normalized 138D space.
            ``source_features`` ``(B, Ts, 138)`` is the prefix, ``target_features``
            ``(B, Tt, 138)`` the ground-truth event, ``full_target_features``
            ``(B, Ts+Tt, 138)`` the concatenated reference, and ``inpaint_features``
            ``(B, Ts+Tt, 138)`` the generated sequence whose leading ``Ts`` frames are
            the clamped prefix.

    Raises:
        ValueError: If the model is not a pure-text no-VAE model.
        KeyError: If the batch lacks ``source_motion``/``length_source``.
    """
    if getattr(model, "condition_type", None) != "text":
        raise ValueError(
            f"generate_text_inpaint_features_batch expects a pure-text model, got condition_type={getattr(model, 'condition_type', None)!r}"
        )
    if getattr(model, "is_vae", False):
        raise ValueError("generate_text_inpaint_features_batch currently supports only no-VAE text models.")
    if "source_motion" not in batch or "length_source" not in batch:
        raise KeyError("Prefix inpainting inference requires batch['source_motion'] and batch['length_source'].")

    text = batch["text"]
    if isinstance(text, str):
        text = [text]
    elif isinstance(text, list):
        text = text
    else:
        text = list(text)
    verb_labels = _get_batch_verb_labels_for_inference(batch)

    with torch.no_grad():
        source_motion, source_lengths, target_motion, target_lengths = model.get_paired_motion_one(batch)
        full_motion_template, full_reference, full_lengths = _build_prefix_inpaint_full_reference(
            source_motion,
            source_lengths,
            target_motion,
            target_lengths,
        )

        encoder_hidden_states_lengths = [77] * len(text) * 2
        prompts = [""] * len(text) + text
        encoder_hidden_states = model.text_encoder(prompts)

        inpaint_motion_z = model.diffusion_reverse(
            stage="demo",
            text=encoder_hidden_states,
            text_lengths=encoder_hidden_states_lengths,
            target_motion=full_motion_template,
            target_lengths=full_lengths,
            target_lengths_z=full_lengths,
            verb_labels=verb_labels,
            inpaint_prefix_motion=source_motion,
            inpaint_prefix_lengths=source_lengths,
        )
        inpaint_motion = model.decode_latent_into_motion(inpaint_motion_z, full_lengths, full_lengths)

    return {
        "source_features": source_motion.detach().cpu(),
        "target_features": target_motion.detach().cpu(),
        "full_target_features": full_reference.detach().cpu(),
        "inpaint_features": inpaint_motion.detach().cpu(),
    }


def generate_text_features_batch(model, batch: dict, stage: str = "demo") -> dict[str, torch.Tensor]:
    """Run pure text-to-motion generation with no inpainting prefix (fullseq baseline).

    Matches the ``train_rectified_flow_text`` training path (``source_motion_input=None``),
    so this is the route for models trained with ``USE_BOUNDARY_CONDITION: False``.
    Prompts are laid out as ``["", ..., text...]`` for classifier-free guidance.

    Args:
        model: rfmotion model with ``condition_type='text'`` and no VAE.
        batch (dict): Batch requiring ``text``, ``motion`` ``(B, T, 138)`` (used only
            for output shape and dtype) and ``length``.
        stage (str): Stage tag forwarded to ``diffusion_reverse``. Defaults to ``"demo"``.

    Returns:
        dict[str, torch.Tensor]: Same key set as
            :func:`generate_text_inpaint_features_batch` so downstream code is route
            agnostic. ``source_features`` is ``(B, 0, 138)`` because no prefix exists;
            ``target_features`` is the ground-truth motion; ``full_target_features``
            and ``inpaint_features`` both hold the generated ``(B, T, 138)`` sequence.

    Raises:
        ValueError: If the model is not a pure-text no-VAE model.
    """
    if getattr(model, "condition_type", None) != "text":
        raise ValueError(
            f"generate_text_features_batch expects a pure-text model, got condition_type={getattr(model, 'condition_type', None)!r}"
        )
    if getattr(model, "is_vae", False):
        raise ValueError("generate_text_features_batch currently supports only no-VAE text models.")

    text = batch["text"]
    if isinstance(text, str):
        text = [text]
    elif not isinstance(text, list):
        text = list(text)
    verb_labels = _get_batch_verb_labels_for_inference(batch)

    with torch.no_grad():
        target_motion = batch["motion"].to(model.device)
        target_lengths = _normalize_lengths(batch["length"])

        # Classifier-free guidance: empty prompt first, then real text
        encoder_hidden_states_lengths = [77] * len(text) * 2
        prompts = [""] * len(text) + text
        encoder_hidden_states = model.text_encoder(prompts)

        # Pure diffusion reverse — no inpaint_prefix_motion / inpaint_prefix_lengths
        gen_motion_z = model.diffusion_reverse(
            stage=stage,
            text=encoder_hidden_states,
            text_lengths=encoder_hidden_states_lengths,
            target_motion=target_motion,
            target_lengths=target_lengths,
            target_lengths_z=target_lengths,
            verb_labels=verb_labels,
        )
        gen_motion = model.decode_latent_into_motion(gen_motion_z, target_lengths, target_lengths)

    # Return in the same format as generate_text_inpaint_features_batch
    # source_features has 0 frames (no prefix); inpaint_features is the full generation
    batch_size = target_motion.shape[0]
    empty_source = torch.zeros((batch_size, 0, target_motion.shape[-1]), dtype=torch.float32)
    return {
        "source_features": empty_source.cpu(),
        "target_features": target_motion.detach().cpu(),
        "full_target_features": gen_motion.detach().cpu(),
        "inpaint_features": gen_motion.detach().cpu(),
    }


def generate_text_inpaint_features(model, batch: dict) -> dict[str, torch.Tensor]:
    """Single-sample wrapper around :func:`generate_text_inpaint_features_batch`.

    Args:
        model: rfmotion model with ``condition_type='text'``.
        batch (dict): Batch holding exactly the sample of interest in row 0.

    Returns:
        dict[str, torch.Tensor]: Same keys as the batched version, each unbatched to
            shape ``(T, 138)`` by taking row 0.
    """
    batch_result = generate_text_inpaint_features_batch(model, batch)
    return {
        "source_features": batch_result["source_features"][0],
        "target_features": batch_result["target_features"][0],
        "full_target_features": batch_result["full_target_features"][0],
        "inpaint_features": batch_result["inpaint_features"][0],
    }


def _normalize_lengths(lengths) -> list[int]:
    if torch.is_tensor(lengths):
        return [int(x) for x in lengths.detach().cpu().tolist()]
    return [int(x) for x in lengths]


def _get_donor_event_tail_source(
    dataset,
    *,
    donor_idx: int,
    boundary_frames: int,
    cache: dict[int, dict[str, object]],
) -> dict[str, object]:
    """Extract a donor event's tail and turn it into a normalized 138D prefix.

    Loads the donor's full motion, crops its event window (dropping the boundary
    padding via the core mask), takes the last ``boundary_frames`` core frames, and
    re-anchors that clip with ``align_start`` so the prefix follows the training-time
    start convention instead of inheriting the donor's accumulated global drift.
    Finally converts motion16 to 138D and normalizes with the dataset stats.

    Args:
        dataset: Custom138 dataset exposing ``items``, ``_load_full_motion``, ``mean``
            and ``std``.
        donor_idx (int): Row index of the donor event in ``dataset.items``.
        boundary_frames (int): Number of tail frames to take. Used as fallback when the
            dataset does not define its own ``boundary_frames``.
        cache (dict): Donor-index keyed memo, read and written in place so repeated
            donors are only decoded once.

    Returns:
        dict: ``source_motion`` ``(Tb, 138)`` normalized float32 tensor,
            ``length_source`` (int), and the donor's ``donor_key``, ``donor_verb``,
            ``donor_prompt`` strings.

    Raises:
        RuntimeError: If the donor event crops to zero frames.
    """
    cached = cache.get(int(donor_idx))
    if cached is not None:
        return cached

    donor_item = dict(dataset.items[int(donor_idx)])
    full_motion = dataset._load_full_motion(str(donor_item["name"]))
    donor_motion16, _, donor_core_mask = _extract_event_and_boundary_motion_from_full(
        full_motion,
        donor_item["seg"],
        align_start_enabled=bool(getattr(dataset, "align_start", False)),
        boundary_frames=int(getattr(dataset, "boundary_frames", boundary_frames)),
        target_pre_frames=int(getattr(dataset, "target_pre_frames", 0)),
        target_post_frames=int(getattr(dataset, "target_post_frames", 0)),
    )
    if donor_motion16.shape[0] == 0:
        raise RuntimeError(f"Donor event has empty motion crop: {donor_item}")

    donor_core_mask = np.asarray(donor_core_mask).reshape(-1)
    donor_event16 = donor_motion16[donor_core_mask > 0.5]
    if donor_event16.shape[0] == 0:
        donor_event16 = donor_motion16

    donor_tail16 = donor_event16[-max(int(boundary_frames), 1) :]
    # Re-anchor the donor tail itself so the provided prefix follows the
    # training-time start convention instead of inheriting the donor event's
    # accumulated global drift.
    donor_tail16 = _maybe_align_motion_crop(donor_tail16, align_start_enabled=True)
    donor_tail138 = _motion16_to_138(donor_tail16)
    donor_tail138 = ((donor_tail138 - dataset.mean) / dataset.std).astype(np.float32)
    result = {
        "source_motion": torch.from_numpy(donor_tail138),
        "length_source": int(donor_tail138.shape[0]),
        "donor_key": str(donor_item.get("key", donor_idx)),
        "donor_verb": str(donor_item.get("verb", "") or ""),
        "donor_prompt": str(donor_item.get("text", "") or ""),
    }
    cache[int(donor_idx)] = result
    return result


def _override_batch_source_with_donor_event_tails(
    cpu_batch: dict,
    *,
    chunk_indices: list[int],
    dataset,
    donor_lookup: dict[int, int],
    boundary_frames: int,
    donor_cache: dict[int, dict[str, object]],
) -> list[dict[str, object]]:
    """Replace a batch's dataset prefix with donor-event tails, in place.

    Used by ``--boundary-mode donor_tail_indices`` to test how well an event
    continues from an arbitrary other event's ending. Overwrites ``cpu_batch``'s
    ``source_motion`` and ``length_source``.

    Args:
        cpu_batch (dict): Collated CPU batch. Mutated in place.
        chunk_indices (list[int]): Target dataset indices in this batch, row aligned.
        dataset: Custom138 dataset used to decode donors.
        donor_lookup (dict[int, int]): Maps each target index to its donor index.
        boundary_frames (int): Tail length to take from each donor.
        donor_cache (dict): Shared donor memo, mutated in place.

    Returns:
        list[dict[str, object]]: One provenance record per row with keys
            ``target_idx``, ``donor_idx``, ``donor_key``, ``donor_verb``,
            ``donor_prompt`` and ``length_source``.
    """
    donor_infos: list[dict[str, object]] = []
    donor_tensors: list[torch.Tensor] = []
    donor_lengths: list[int] = []
    feat_dim = int(cpu_batch["motion"].shape[-1])

    for target_idx in chunk_indices:
        donor_idx = int(donor_lookup[int(target_idx)])
        donor_data = _get_donor_event_tail_source(
            dataset,
            donor_idx=donor_idx,
            boundary_frames=int(boundary_frames),
            cache=donor_cache,
        )
        donor_tensor = donor_data["source_motion"]
        donor_len = int(donor_data["length_source"])
        donor_tensors.append(donor_tensor)
        donor_lengths.append(donor_len)
        donor_infos.append(
            {
                "target_idx": int(target_idx),
                "donor_idx": donor_idx,
                "donor_key": str(donor_data["donor_key"]),
                "donor_verb": str(donor_data["donor_verb"]),
                "donor_prompt": str(donor_data["donor_prompt"]),
                "length_source": donor_len,
            }
        )

    max_source_len = max(donor_lengths) if donor_lengths else 1
    source_motion = torch.zeros((len(chunk_indices), max_source_len, feat_dim), dtype=torch.float32)
    for row_index, donor_tensor in enumerate(donor_tensors):
        donor_len = int(donor_lengths[row_index])
        source_motion[row_index, :donor_len] = donor_tensor[:donor_len].to(dtype=source_motion.dtype)

    cpu_batch["source_motion"] = source_motion
    cpu_batch["length_source"] = [int(length) for length in donor_lengths]
    return donor_infos


def _align_custom138_feature_clip_start(
    features: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """Re-anchor a 138D clip so it starts at the canonical training-time pose/position.

    Denormalizes, applies ``align_start`` to the rot6d and root position channels
    (which zeroes the initial facing/offset), and renormalizes. Root velocity channels
    are carried through unchanged.

    Args:
        features (torch.Tensor): Shape ``(T, 138)``. Normalized 138D features.
        mean (torch.Tensor): Dataset mean used for denormalization, broadcastable to
            ``(T, 138)``.
        std (torch.Tensor): Dataset std, same broadcasting.

    Returns:
        torch.Tensor: Shape ``(T, 138)``. Re-anchored, renormalized features.

    Raises:
        ValueError: If ``features`` is not ``(T, 138)``.
    """
    if features.ndim != 2 or features.shape[-1] != 138:
        raise ValueError(f"Expected features with shape (T,138), got {tuple(features.shape)}")

    denorm = features * std + mean
    rot6d = denorm[:, : 22 * 6].reshape(1, denorm.shape[0], 22, 6)
    root_pos = denorm[:, 22 * 6 : 22 * 6 + 3].reshape(1, denorm.shape[0], 3)
    rot6d_aligned, root_pos_aligned = align_start(rot6d, root_pos)

    aligned = denorm.clone()
    aligned[:, : 22 * 6] = rot6d_aligned.reshape(denorm.shape[0], 22 * 6)
    aligned[:, 22 * 6 : 22 * 6 + 3] = root_pos_aligned.squeeze(0)
    return (aligned - mean) / std


def _replace_custom138_feature_root_positions(
    features: torch.Tensor,
    root_traj: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """Swap a clip's root-position channels for an externally predicted trajectory.

    The replacement trajectory is shifted so its first frame coincides with the
    clip's original first-frame root position, which keeps the clip attached where it
    already was and only changes how it moves from there. Root velocity channels are
    left untouched, so after this call they no longer correspond to the root positions.

    Args:
        features (torch.Tensor): Shape ``(T, 138)``. Normalized 138D features.
        root_traj (torch.Tensor): Shape ``(T, 3)``. Denormalized replacement root
            positions, typically from the root predictor.
        mean (torch.Tensor): Dataset mean used for denormalization.
        std (torch.Tensor): Dataset std.

    Returns:
        torch.Tensor: Shape ``(T, 138)``. Renormalized features with new root positions.

    Raises:
        ValueError: If ``features`` is not ``(T, 138)`` or ``root_traj`` is not ``(T, 3)``.
    """
    if features.ndim != 2 or features.shape[-1] != 138:
        raise ValueError(f"Expected features with shape (T,138), got {tuple(features.shape)}")
    if root_traj.ndim != 2 or root_traj.shape != (features.shape[0], 3):
        raise ValueError(f"Expected root_traj with shape {(features.shape[0], 3)}, got {tuple(root_traj.shape)}")

    root_start = 22 * 6
    denorm = features * std + mean
    updated = denorm.clone()
    root_offset = denorm[0, root_start : root_start + 3] - root_traj[0]
    updated[:, root_start : root_start + 3] = root_traj + root_offset.view(1, 3)
    return (updated - mean) / std


def _extract_aligned_generated_tail_source(
    edited_features: torch.Tensor,
    *,
    boundary_frames: int,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """Take the tail of a generated clip and re-anchor it into a next-step prefix.

    Backs the ``generated_tail_chain`` boundary mode, where each generated event feeds
    its own ending back in as the boundary condition for the following event.

    Args:
        edited_features (torch.Tensor): Shape ``(T, 138)``. Normalized generated clip.
        boundary_frames (int): Desired tail length; clamped to ``[1, T]``.
        mean (torch.Tensor): Dataset mean; also determines the working device/dtype.
        std (torch.Tensor): Dataset std.

    Returns:
        tuple: ``(aligned_tail, source_len)`` where ``aligned_tail`` is a CPU
            ``(source_len, 138)`` normalized tensor re-anchored by
            :func:`_align_custom138_feature_clip_start`.

    Raises:
        ValueError: If ``edited_features`` is not ``(T, 138)``.
    """
    if edited_features.ndim != 2 or edited_features.shape[-1] != 138:
        raise ValueError(f"Expected edited features with shape (T,138), got {tuple(edited_features.shape)}")

    source_len = max(1, min(int(boundary_frames), int(edited_features.shape[0])))
    tail_features = edited_features[-source_len:].detach().to(device=mean.device, dtype=mean.dtype)
    aligned_tail = _align_custom138_feature_clip_start(tail_features, mean, std)
    return aligned_tail.detach().cpu(), source_len


def _override_batch_source_with_generated_tail(
    cpu_batch: dict,
    *,
    source_features: torch.Tensor,
) -> int:
    """Install a previously generated tail as the batch's inpainting prefix, in place.

    Only meaningful for single-row batches, which is why ``generated_tail_chain``
    forces ``batch_size=1``. Overwrites ``cpu_batch``'s ``source_motion`` and
    ``length_source``.

    Args:
        cpu_batch (dict): Collated CPU batch. Mutated in place.
        source_features (torch.Tensor): Shape ``(T, D)``. Normalized prefix frames;
            ``D`` must match the batch's feature dimension.

    Returns:
        int: Number of prefix frames installed.

    Raises:
        ValueError: If ``source_features`` is not 2D or its feature dim disagrees with
            the batch.
    """
    if source_features.ndim != 2:
        raise ValueError(f"Expected source_features with shape (T,D), got {tuple(source_features.shape)}")

    source_len = int(source_features.shape[0])
    feat_dim = int(cpu_batch["motion"].shape[-1])
    if int(source_features.shape[-1]) != feat_dim:
        raise ValueError(f"Expected source feature dim {feat_dim}, got {int(source_features.shape[-1])}")

    source_motion = torch.zeros((1, source_len, feat_dim), dtype=torch.float32)
    source_motion[0, :source_len] = source_features.to(dtype=source_motion.dtype)
    cpu_batch["source_motion"] = source_motion
    cpu_batch["length_source"] = [source_len]
    return source_len


def decode_custom138_rot6d_and_root(
    features: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Denormalize 138D features and split off the rot6d and root-position channels.

    Args:
        features (torch.Tensor): Shape ``(T, 138)``. Normalized 138D features.
        mean (torch.Tensor): Dataset mean.
        std (torch.Tensor): Dataset std.

    Returns:
        tuple: ``(rot6d, root_pos)`` with shapes ``(T, 22, 6)`` and ``(T, 3)``, both
            denormalized. The trailing 3 root-velocity channels are discarded.

    Raises:
        ValueError: If ``features`` is not ``(T, 138)``.
    """
    if features.ndim != 2 or features.shape[-1] != 138:
        raise ValueError(f"Expected unbatched custom138 features with shape (T, 138), got {tuple(features.shape)}")
    denorm = features * std + mean
    rot6d = denorm[:, : 22 * 6].reshape(features.shape[0], 22, 6)
    root_pos = denorm[:, 22 * 6 : 22 * 6 + 3]
    return rot6d, root_pos


def decode_custom138_root_rotation_matrices(
    features: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """Decode per-frame global root orientation as rotation matrices.

    Args:
        features (torch.Tensor): Shape ``(T, 138)``. Normalized 138D features.
        mean (torch.Tensor): Dataset mean.
        std (torch.Tensor): Dataset std.

    Returns:
        torch.Tensor: Shape ``(T, 3, 3)``. Root joint rotation matrices.
    """
    rot6d, _ = decode_custom138_rot6d_and_root(features, mean, std)
    return rotation_6d_to_matrix(rot6d[:, 0, :])


def decode_custom138_local_joints_and_root(
    features: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    smpl_model: SMPLJoint,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run forward kinematics into root-centred joints plus a first-frame-relative root.

    The SMPL forward pass is done with a zero root translation, then joints are made
    root-relative, so the returned pose carries no global position. The root
    trajectory is returned separately, shifted so frame 0 sits at the origin.

    Args:
        features (torch.Tensor): Shape ``(T, 138)``. Normalized 138D features.
        mean (torch.Tensor): Dataset mean.
        std (torch.Tensor): Dataset std.
        smpl_model (SMPLJoint): Body model used for forward kinematics.

    Returns:
        tuple: ``(local_joints, root_traj)`` with shapes ``(T, 22, 3)`` and ``(T, 3)``.
    """
    rot6d, root_pos = decode_custom138_rot6d_and_root(features, mean, std)
    root_zero = torch.zeros(features.shape[0], 3, dtype=features.dtype, device=features.device)
    joints = split_motion(root_zero.unsqueeze(0), rot6d.unsqueeze(0), smpl_model, 22)[0, :, :, :3]
    local_joints = joints - joints[:, 0:1, :]
    root_traj = root_pos - root_pos[:1]
    return local_joints, root_traj


def reconstruct_root_fixed_joints(features: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, smpl_model: SMPLJoint) -> torch.Tensor:
    """Reconstruct joints with the root pinned at the origin (in-place preview).

    Args:
        features (torch.Tensor): Shape ``(T, 138)``. Normalized 138D features.
        mean (torch.Tensor): Dataset mean.
        std (torch.Tensor): Dataset std.
        smpl_model (SMPLJoint): Body model used for forward kinematics.

    Returns:
        torch.Tensor: Shape ``(T, 22, 3)``. Root-centred joint positions.
    """
    local_joints, _ = decode_custom138_local_joints_and_root(features, mean, std, smpl_model)
    return local_joints


def reconstruct_root_trajectory_joints(features: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, smpl_model: SMPLJoint) -> torch.Tensor:
    """Reconstruct translated joints using the root trajectory stored in the features.

    Args:
        features (torch.Tensor): Shape ``(T, 138)``. Normalized 138D features.
        mean (torch.Tensor): Dataset mean.
        std (torch.Tensor): Dataset std.
        smpl_model (SMPLJoint): Body model used for forward kinematics.

    Returns:
        torch.Tensor: Shape ``(T, 22, 3)``. Joint positions translated along the
            feature-space root trajectory, anchored so frame 0 starts at the origin.
    """
    local_joints, root_traj = decode_custom138_local_joints_and_root(features, mean, std, smpl_model)
    return local_joints + root_traj.unsqueeze(1)


def predict_contact_ids_from_joints_kinematic(
    joints_xyz: torch.Tensor,
    key_padding_mask: torch.Tensor,
    contact_joint_ids: tuple[int, ...],
    y_th: float = 0.2,
    v_th: float = 0.05,
) -> torch.Tensor:
    """Label per-frame foot contact state from joint kinematics alone.

    A foot joint is "in contact" when its height above the frame's lowest joint is
    below ``y_th``, and additionally "supporting" when its inter-frame displacement is
    below ``v_th``. Frame 0 has zero velocity by construction, so it can only reach
    the supporting label. Padded frames are forced to 0.

    Args:
        joints_xyz (torch.Tensor): Shape ``(B, T, J>=22, 3)``. Global joint positions.
        key_padding_mask (torch.Tensor): Shape ``(B, T)`` bool, True on valid frames.
        contact_joint_ids (tuple[int, ...]): Joint indices treated as feet.
        y_th (float): Height threshold, in the joint coordinate unit. Defaults to 0.2.
        v_th (float): Per-frame speed threshold. Defaults to 0.05.

    Returns:
        torch.Tensor: Shape ``(B, T, len(contact_joint_ids))`` long tensor with
            0 = airborne, 1 = contact, 2 = supporting contact.

    Raises:
        ValueError: If the input shapes do not match the documented layout.
    """
    if joints_xyz.dim() != 4 or joints_xyz.shape[2] < 22 or joints_xyz.shape[3] < 3:
        raise ValueError(f"Expected joints_xyz [B,T,22,3], got {tuple(joints_xyz.shape)}")
    if key_padding_mask.dim() != 2 or key_padding_mask.shape[:2] != joints_xyz.shape[:2]:
        raise ValueError(
            f"Expected key_padding_mask [B,T]={tuple(joints_xyz.shape[:2])}, got {tuple(key_padding_mask.shape)}"
        )

    pos = joints_xyz[:, :, :22, :3]
    y0 = pos[..., 1].min(dim=2).values
    foot_pos = pos[:, :, list(contact_joint_ids), :]
    foot_y = foot_pos[..., 1]

    foot_vel = torch.zeros_like(foot_pos)
    foot_vel[:, 1:, :, :] = foot_pos[:, 1:, :, :] - foot_pos[:, :-1, :, :]
    foot_speed = torch.linalg.norm(foot_vel, dim=-1)

    contact = (foot_y - y0.unsqueeze(-1)) < float(y_th)
    support = contact & (foot_speed < float(v_th))

    contact_ids = torch.zeros_like(foot_speed, dtype=torch.long)
    contact_ids[contact] = 1
    contact_ids[support] = 2
    contact_ids = contact_ids.masked_fill(~key_padding_mask.unsqueeze(-1), 0)
    return contact_ids


def reconstruct_root_predictor_trajectory_joints(
    features: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    smpl_model: SMPLJoint,
    root_predictor_runtime: dict[str, object],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reconstruct translated joints using a root predictor instead of feature roots.

    For the v3 runtime the clip's rot6d is renormalized into the predictor's HumanML3D
    statistics, split into spine/leg/root inputs, and integrated into a root
    trajectory starting either from the clip's own first-frame root position
    (``init_mode='source_first'``) or from the origin. With ``preserve_source_y`` the
    predicted Y channel is overwritten by the clip's own height track, so only the
    horizontal path is taken from the predictor.

    Note: only the v3 branch is complete; the v1 branch stops after preparing the
    normalization statistics and produces no return value.

    Args:
        features (torch.Tensor): Shape ``(T, 138)``. Normalized 138D features.
        mean (torch.Tensor): Dataset mean.
        std (torch.Tensor): Dataset std.
        smpl_model (SMPLJoint): Body model used for forward kinematics.
        root_predictor_runtime (dict): Bundle from :func:`load_root_predictor_v3`
            (or :func:`load_root_predictor_v1`).

    Returns:
        tuple: ``(predicted_joints, pred_root_traj, contact_ids)`` with shapes
            ``(T, 22, 3)``, ``(T, 3)`` and, for v3, ``None`` because v3 does not emit
            contact labels.

    Raises:
        ValueError: If ``features`` is not ``(T, 138)``.
    """
    root_net = root_predictor_runtime["net"]
    version = str(root_predictor_runtime.get("version", "v1"))
    if features.ndim != 2 or features.shape[-1] != 138:
        raise ValueError(f"Expected unbatched custom138 features with shape (T, 138), got {tuple(features.shape)}")

    rot6d, _ = decode_custom138_rot6d_and_root(features, mean, std)
    local_joints, feature_root_traj = decode_custom138_local_joints_and_root(features, mean, std, smpl_model)

    if version == "v3":
        human3d_mean = root_net.normalizer.motion_mean.to(device=features.device, dtype=features.dtype)
        human3d_std = root_net.normalizer.motion_std.to(device=features.device, dtype=features.dtype).clamp_min(1e-8)
        rot_mean = human3d_mean[:, 6:12].unsqueeze(0)
        rot_std = human3d_std[:, 6:12].unsqueeze(0)
        rot6d_norm = (rot6d - rot_mean) / rot_std

        sequence_length = int(features.shape[0])
        motion_norm = torch.zeros((1, sequence_length, 22, 12), device=features.device, dtype=features.dtype)
        motion_norm[0, :, :, 6:12] = rot6d_norm
        spine_rot6d_norm, leg_rot6d_norm, root_rot6d_norm = root_net.extract_inputs_from_motion_norm(motion_norm)
        valid_mask = torch.ones((1, sequence_length), device=features.device, dtype=torch.bool)
        if str(root_predictor_runtime.get("init_mode", "source_first")) == "source_first":
            init_root_pos = feature_root_traj[0].view(1, 3)
        else:
            init_root_pos = torch.zeros((1, 3), device=features.device, dtype=features.dtype)
        pred = root_net(
            leg_rot6d=leg_rot6d_norm,
            spine_rot6d=spine_rot6d_norm,
            root_rot6d=root_rot6d_norm,
            key_padding_mask=valid_mask,
            init_root_pos=init_root_pos,
        )
        pred_root_traj = pred["root_pos"][0]
        if bool(root_predictor_runtime.get("preserve_source_y", True)):
            pred_root_traj = pred_root_traj.clone()
            pred_root_traj[:, 1] = feature_root_traj[:, 1]
        predicted_joints = local_joints + pred_root_traj.unsqueeze(1)
        return predicted_joints, pred_root_traj, None

    leg_joint_ids = tuple(root_predictor_runtime["leg_joint_ids"])
    contact_joint_ids = tuple(root_predictor_runtime["contact_joint_ids"])
    feature_root_joints = local_joints + feature_root_traj.unsqueeze(1)

    human3d_mean = root_net.normalizer.motion_mean.to(device=features.device, dtype=features.dtype)
    human3d_std = root_net.normalizer.motion_std.to(device=features.device, dtype=features.dtype).clamp_min(1e-8)


def reconstruct_selected_trajectory_joints(
    features: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    smpl_model: SMPLJoint,
    *,
    root_traj_source: str,
    root_predictor_runtime: dict[str, object] | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Reconstruct translated joints from whichever root trajectory source is selected.

    Args:
        features (torch.Tensor): Shape ``(T, 138)``. Normalized 138D features.
        mean (torch.Tensor): Dataset mean.
        std (torch.Tensor): Dataset std.
        smpl_model (SMPLJoint): Body model used for forward kinematics.
        root_traj_source (str): ``"feature"`` to use the root channels carried by the
            138D features, otherwise the loaded root predictor is used.
        root_predictor_runtime (dict, optional): Runtime bundle; required unless
            ``root_traj_source`` is ``"feature"``.

    Returns:
        tuple: ``(joints, root_traj, contact_ids)`` with shapes ``(T, 22, 3)``,
            ``(T, 3)``, and contact ids or None.

    Raises:
        ValueError: If a predictor source is selected without a loaded runtime.
    """
    if root_traj_source == "feature":
        local_joints, root_traj = decode_custom138_local_joints_and_root(features, mean, std, smpl_model)
        return local_joints + root_traj.unsqueeze(1), root_traj, None
    if root_predictor_runtime is None:
        raise ValueError(f"root_traj_source={root_traj_source!r} requires a loaded root predictor runtime.")
    return reconstruct_root_predictor_trajectory_joints(features, mean, std, smpl_model, root_predictor_runtime)
    rot_mean = human3d_mean[:, 6:12].unsqueeze(0)
    rot_std = human3d_std[:, 6:12].unsqueeze(0)
    rot6d_norm = (rot6d - rot_mean) / rot_std

    sequence_length = int(features.shape[0])
    valid_mask = torch.ones((1, sequence_length), device=features.device, dtype=torch.bool)
    leg_rot6d_norm = rot6d_norm[:, list(leg_joint_ids), :].unsqueeze(0).contiguous()
    root_rot6d_norm = rot6d_norm[:, 0, :].unsqueeze(0).contiguous()

    contact_ids = predict_contact_ids_from_joints_kinematic(
        feature_root_joints.unsqueeze(0),
        valid_mask,
        contact_joint_ids,
    )
    pred_root_pos_norm = root_net(
        leg_rot6d=leg_rot6d_norm,
        root_rot6d=root_rot6d_norm,
        contact_ids=contact_ids,
        key_padding_mask=valid_mask,
    )
    pred_root_pos = root_net._denormalize_root_pos(pred_root_pos_norm)[0]
    pred_root_traj = pred_root_pos - pred_root_pos[:1]
    predicted_joints = local_joints + pred_root_traj.unsqueeze(1)

    refined_contact_ids = predict_contact_ids_from_joints_kinematic(
        predicted_joints.unsqueeze(0),
        valid_mask,
        contact_joint_ids,
    )
    if not torch.equal(refined_contact_ids, contact_ids):
        pred_root_pos_norm = root_net(
            leg_rot6d=leg_rot6d_norm,
            root_rot6d=root_rot6d_norm,
            contact_ids=refined_contact_ids,
            key_padding_mask=valid_mask,
        )
        pred_root_pos = root_net._denormalize_root_pos(pred_root_pos_norm)[0]
        pred_root_traj = pred_root_pos - pred_root_pos[:1]
        predicted_joints = local_joints + pred_root_traj.unsqueeze(1)
        contact_ids = refined_contact_ids

    return predicted_joints, pred_root_traj, contact_ids[0]


def _resolve_effective_smoothing_window(requested_window: int, sequence_length: int) -> int:
    """Coerce a requested smoothing window into a usable odd window, or 0 to disable.

    Even windows are rounded up to keep the moving average centred, and a window
    longer than the sequence is shrunk to the largest odd length that fits.

    Args:
        requested_window (int): Window size asked for; values <= 1 disable smoothing.
        sequence_length (int): Number of frames available; sequences of 2 frames or
            fewer are never smoothed.

    Returns:
        int: Effective odd window size, or 0 when smoothing should be skipped.
    """
    window = max(int(requested_window), 0)
    if window <= 1 or sequence_length <= 2:
        return 0
    if window % 2 == 0:
        window += 1
    if window > sequence_length:
        window = sequence_length if sequence_length % 2 == 1 else sequence_length - 1
    return max(window, 0)


def smooth_temporal_features(features: torch.Tensor, window: int, passes: int) -> tuple[torch.Tensor, int]:
    """Apply repeated centred moving-average smoothing along the time axis.

    Implemented as depthwise 1D convolution with reflect padding, so the output keeps
    the input length and the sequence ends are not pulled toward zero. All channels
    are smoothed identically, including the root position and velocity channels.

    Args:
        features (torch.Tensor): Shape ``(T, D)``. Feature sequence to smooth.
        window (int): Requested window size; see :func:`_resolve_effective_smoothing_window`.
        passes (int): Number of smoothing passes; values below 1 are treated as 1.

    Returns:
        tuple: ``(smoothed, effective_window)``. When smoothing is disabled the input
            tensor is returned unchanged together with ``0``.

    Raises:
        ValueError: If ``features`` is not 2D.
    """
    if features.ndim != 2:
        raise ValueError(f"Expected 2D features for smoothing, got {tuple(features.shape)}")

    effective_window = _resolve_effective_smoothing_window(window, int(features.shape[0]))
    effective_passes = max(int(passes), 1)
    if effective_window <= 1:
        return features, 0

    channels = int(features.shape[1])
    kernel = torch.full(
        (channels, 1, effective_window),
        1.0 / float(effective_window),
        dtype=features.dtype,
        device=features.device,
    )
    pad = effective_window // 2
    smoothed = features.transpose(0, 1).unsqueeze(0)
    for _ in range(effective_passes):
        smoothed = F.conv1d(F.pad(smoothed, (pad, pad), mode="reflect"), kernel, groups=channels)
    return smoothed.squeeze(0).transpose(0, 1).contiguous(), effective_window


def maybe_render(joints: np.ndarray, output_path: Path, title: str, fps: int) -> str | None:
    """Render a joint sequence to MP4, returning None instead of raising on failure.

    Rendering is a preview convenience, so an empty sequence or any renderer error
    (missing ffmpeg, headless matplotlib backend, ...) is reported as a warning on
    stdout and skipped rather than aborting a generation run.

    Args:
        joints (np.ndarray): Shape ``(T, 22, 3)``. Global joint positions.
        output_path (Path): MP4 file to write.
        title (str): Caption drawn on the animation.
        fps (int): Playback frame rate.

    Returns:
        str | None: The written path, or None if nothing was rendered.
    """
    if not joints.size:
        return None
    try:
        animation_multi([joints], str(output_path), title=title, fps=int(fps))
        return str(output_path)
    except Exception as exc:
        print(f"[warn] failed to render {output_path.name}: {exc}")
        return None


def _apply_rigid_transform_to_joints(
    joints: torch.Tensor,
    rotation: torch.Tensor,
    translation: torch.Tensor,
) -> torch.Tensor:
    """Apply one rigid transform to every frame of a joint sequence.

    Used when chaining generated events: each new clip is rotated and translated so
    its first frame attaches to the previous clip's boundary pose.

    Args:
        joints (torch.Tensor): Shape ``(T, J, 3)``. Joint positions to transform.
        rotation (torch.Tensor): Shape ``(3, 3)``. Rotation applied to all frames.
        translation (torch.Tensor): Shape ``(3,)``. Offset added after rotation.

    Returns:
        torch.Tensor: Shape ``(T, J, 3)``. Transformed joint positions.

    Raises:
        ValueError: If ``joints`` is not ``(T, J, 3)``.
    """
    if joints.ndim != 3 or joints.shape[-1] != 3:
        raise ValueError(f"Expected joints with shape (T,J,3), got {tuple(joints.shape)}")
    return torch.einsum("ab,tjb->tja", rotation, joints) + translation.view(1, 1, 3)


def main() -> int:
    """Generate preview samples for one checkpoint and write them to disk.

    Resolves config/checkpoint/device, loads the model and the requested split, picks
    the sample indices, then generates each batch through the resolved inference
    route. For ``generated_tail_chain`` the batch size is forced to 1 and each sample
    is rigidly attached to the previous one to build a single continuous sequence.

    Side effects: creates ``<output_dir>/sample_<rank>_idx_<index>_<key>/`` per sample
    containing ``motions.npz`` (normalized 138D features plus reconstructed joints),
    ``prompt.txt`` and optional MP4 previews; writes ``summary.json`` at the top level
    and, in chain mode, ``chain_sequence.npz`` and ``chain_root_traj.mp4``. Also seeds
    the global ``random``, ``numpy`` and ``torch`` RNGs, and prints one JSON line per
    sample to stdout.

    Returns:
        int: 0 on success (used as the process exit code).
    """
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    experiment_dir = Path(args.experiment_dir).resolve()
    config_path = Path(args.config).resolve() if args.config else resolve_latest_config(experiment_dir)
    config_assets_path = Path(args.config_assets).resolve()
    checkpoint_path = Path(args.checkpoint).resolve() if args.checkpoint else resolve_best_checkpoint(experiment_dir)
    device, accelerator, cfg_devices = resolve_runtime_device(args.device)

    cfg = load_runtime_config(config_path, config_assets_path)
    cfg.DEBUG = False
    cfg.DEVICE = cfg_devices
    cfg.ACCELERATOR = accelerator
    cfg.FOLDER_EXP = str(experiment_dir)
    cfg.TRAIN.RESUME = None
    cfg.TRAIN.PRETRAINED = str(checkpoint_path)
    cfg.TEST.CHECKPOINTS = str(checkpoint_path)
    cfg.DEMO.CHECKPOINTS = str(checkpoint_path)

    inference_mode = resolve_inference_mode(args.inference_mode, OmegaConf.select(cfg, "model.condition_type"))
    if inference_mode == "text_inpaint" and not args.no_force_boundary_condition:
        cfg.DATASET.CUSTOM138.USE_BOUNDARY_CONDITION = True

    model, datamodule, dataset, checkpoint_meta = load_model_and_dataset(cfg, checkpoint_path, args.split, device)
    guidance_overrides = {}
    if inference_mode == "source_text":
        guidance_overrides = apply_source_text_guidance_overrides(
            model,
            scale1=args.source_text_guidance_scale_1,
            scale2=args.source_text_guidance_scale_2,
        )
    smpl_model_path = resolve_smpl_model_path(cfg)
    smpl_model = SMPLJoint(str(smpl_model_path), ext="npz")
    collate_fn = datamodule.test_dataloader_options["collate_fn"]
    feature_mean = datamodule.mean.to(device=device, dtype=torch.float32)
    feature_std = datamodule.std.to(device=device, dtype=torch.float32)
    root_predictor_runtime = None
    root_predictor_checkpoint_path = _resolve_root_predictor_checkpoint(args.root_traj_source, args.root_predictor_checkpoint)
    if args.root_traj_source == "root_predictor_v1":
        root_predictor_runtime = load_root_predictor_v1(
            cfg_path=Path(args.root_predictor_cfg).resolve(),
            checkpoint_path=root_predictor_checkpoint_path,
            human3d_mean_path=Path(args.root_predictor_human3d_mean).resolve(),
            human3d_std_path=Path(args.root_predictor_human3d_std).resolve(),
            global_mean_path=Path(args.root_predictor_global_mean).resolve(),
            global_std_path=Path(args.root_predictor_global_std).resolve(),
            device=device,
        )
    elif args.root_traj_source == "root_predictor_v3":
        root_predictor_runtime = load_root_predictor_v3(
            cfg_path=Path(args.root_predictor_cfg).resolve(),
            checkpoint_path=root_predictor_checkpoint_path,
            human3d_mean_path=Path(args.root_predictor_human3d_mean).resolve(),
            human3d_std_path=Path(args.root_predictor_human3d_std).resolve(),
            device=device,
            init_mode=str(args.root_predictor_init_mode),
            preserve_source_y=bool(args.root_predictor_preserve_source_y),
        )

    indices = choose_indices(len(dataset), args.num_examples, args.indices)
    boundary_mode = str(args.boundary_mode)
    if boundary_mode != "dataset_prefix" and inference_mode != "text_inpaint":
        raise ValueError(f"boundary_mode={boundary_mode} is only supported for text_inpaint inference.")
    if boundary_mode == "generated_tail_chain" and max(int(args.batch_size), 1) != 1:
        print("[info] generated_tail_chain forces batch_size=1 for sequential chaining.")
    boundary_frames = int(getattr(dataset, "boundary_frames", 8))
    donor_lookup: dict[int, int] = {}
    donor_cache: dict[int, dict[str, object]] = {}
    donor_indices: list[int] = []
    if boundary_mode == "donor_tail_indices":
        if not hasattr(dataset, "_load_full_motion"):
            raise AttributeError("donor_tail_indices inference requires dataset._load_full_motion().")
        donor_indices = parse_explicit_indices(args.donor_indices, arg_name="--donor-indices")
        if len(donor_indices) != len(indices):
            raise ValueError(
                f"--donor-indices must contain exactly {len(indices)} entries to match --indices, got {len(donor_indices)}."
            )
        for donor_idx in donor_indices:
            if donor_idx < 0 or donor_idx >= len(dataset):
                raise IndexError(f"Donor index {donor_idx} is out of bounds for dataset of size {len(dataset)}")
        donor_lookup = {int(target_idx): int(donor_idx) for target_idx, donor_idx in zip(indices, donor_indices)}

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = Path(args.output_dir).resolve() if args.output_dir else (experiment_dir / "inference_examples_root0" / f"{timestamp}_{checkpoint_path.stem}")
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "experiment_dir": str(experiment_dir),
        "config": str(config_path),
        "config_assets": str(config_assets_path),
        "checkpoint": str(checkpoint_path),
        "checkpoint_kind": str(checkpoint_meta.get("checkpoint_kind", "standard")),
        "condition_type": str(getattr(model, "condition_type", "")),
        "inference_mode": inference_mode,
        "smpl_model": str(smpl_model_path),
        "split": args.split,
        "device": str(device),
        "render_fps": int(args.render_fps),
        "root_mode": "fixed_origin",
        "root_traj_source": args.root_traj_source,
        "additional_root_mode": (
            "first_frame_anchored_root_predictor_v1_trajectory"
            if args.root_traj_source == "root_predictor_v1"
            else "first_frame_anchored_root_predictor_v3_trajectory"
            if args.root_traj_source == "root_predictor_v3"
            else "first_frame_anchored_root_trajectory"
        ),
        "edited_smoothing": {
            "requested_window": int(args.smooth_window),
            "passes": max(int(args.smooth_passes), 1),
        },
        "source_text_guidance": {
            "scale_1": float(getattr(model, "source_text_guidance_scale_1", 0.0)),
            "scale_2": float(getattr(model, "source_text_guidance_scale_2", 0.0)),
            "overrides": guidance_overrides,
        },
        "boundary_condition": {
            "mode": boundary_mode,
            "boundary_frames": int(boundary_frames),
        },
        "batch_size": 1 if boundary_mode == "generated_tail_chain" else max(int(args.batch_size), 1),
        "indices": indices,
        "samples": [],
    }
    if donor_lookup:
        summary["boundary_condition"]["donor_mapping"] = [
            {"target_index": int(target_idx), "donor_index": int(donor_lookup[int(target_idx)])}
            for target_idx in indices
        ]
        summary["boundary_condition"]["donor_tail_align_start"] = True
    if boundary_mode == "generated_tail_chain":
        summary["boundary_condition"]["generated_tail_align_start"] = True
        summary["chain"] = {
            "init_boundary_mode": "dataset_prefix",
            "concatenate_skip_source_prefix": True,
            "samples": [],
        }
    if root_predictor_runtime is not None:
        summary["root_predictor"] = {
            "version": str(root_predictor_runtime.get("version", "")),
            "cfg": root_predictor_runtime["cfg_path"],
            "checkpoint": root_predictor_runtime["checkpoint_path"],
            "human3d_mean": root_predictor_runtime["human3d_mean_path"],
            "human3d_std": root_predictor_runtime["human3d_std_path"],
            "global_mean": root_predictor_runtime["global_mean_path"],
            "global_std": root_predictor_runtime["global_std_path"],
        }
        if "init_mode" in root_predictor_runtime:
            summary["root_predictor"]["init_mode"] = str(root_predictor_runtime["init_mode"])
        if "preserve_source_y" in root_predictor_runtime:
            summary["root_predictor"]["preserve_source_y"] = bool(root_predictor_runtime["preserve_source_y"])
    if checkpoint_meta.get("state_verbs"):
        summary["stage2"] = {
            "trained_verbs": list(checkpoint_meta.get("trained_verbs", []) or []),
            "state_verbs": list(checkpoint_meta.get("state_verbs", []) or []),
            "verb_best": dict(checkpoint_meta.get("verb_best", {}) or {}),
        }

    batch_size = 1 if boundary_mode == "generated_tail_chain" else max(int(args.batch_size), 1)
    chain_previous_tail_source: torch.Tensor | None = None
    chain_previous_tail_length = 0
    chain_previous_global_joints: torch.Tensor | None = None
    chain_previous_global_root_rot: torch.Tensor | None = None
    chain_previous_sample: dict[str, object] | None = None
    chain_combined_joints: torch.Tensor | None = None
    with torch.inference_mode():
        for batch_start in range(0, len(indices), batch_size):
            chunk_indices = indices[batch_start : batch_start + batch_size]
            samples = [dataset[index] for index in chunk_indices]
            cpu_batch = collate_fn(samples)
            donor_infos: list[dict[str, object]] = []
            chain_source_lengths: list[int] = []
            if inference_mode == "text_inpaint" and boundary_mode == "donor_tail_indices":
                donor_infos = _override_batch_source_with_donor_event_tails(
                    cpu_batch,
                    chunk_indices=chunk_indices,
                    dataset=dataset,
                    donor_lookup=donor_lookup,
                    boundary_frames=boundary_frames,
                    donor_cache=donor_cache,
                )
            elif inference_mode == "text_inpaint" and boundary_mode == "generated_tail_chain" and chain_previous_tail_source is not None:
                chain_source_len = _override_batch_source_with_generated_tail(
                    cpu_batch,
                    source_features=chain_previous_tail_source,
                )
                chain_source_lengths = [chain_source_len]
            batch = move_batch_to_device(cpu_batch, device)
            batch_active_verb = _set_active_verb_from_batch(model, batch, checkpoint_meta)
            if inference_mode == "source_text":
                batch_result = generate_source_text_features_batch(model, batch)
            elif inference_mode == "text_inpaint" and "source_motion" not in batch:
                # Model trained without boundary condition (USE_BOUNDARY_CONDITION: False).
                # Use pure text-to-motion generation — no inpainting prefix.
                batch_result = generate_text_features_batch(model, batch)
            else:
                batch_result = generate_text_inpaint_features_batch(model, batch)

            if "length_source" in batch:
                source_lengths = _normalize_lengths(batch["length_source"])
            else:
                source_lengths = [0] * len(batch["length"])
            if "length_target" in batch:
                target_lengths = _normalize_lengths(batch["length_target"])
            else:
                target_lengths = _normalize_lengths(batch["length"])
            prompts = [str(prompt) for prompt in batch["text"]]
            keys = [str(key) for key in batch["key"]]
            verbs = _get_batch_verb_labels_for_inference(batch) or [""] * len(chunk_indices)

            for row_index, index in enumerate(chunk_indices):
                rank = batch_start + row_index
                source_length = int(source_lengths[row_index])
                target_length = int(target_lengths[row_index])
                prompt = prompts[row_index]
                key = keys[row_index]
                verb = str(verbs[row_index]).strip()
                sample_active_verb = batch_active_verb if batch_active_verb is not None else (verb or None)
                donor_info = donor_infos[row_index] if row_index < len(donor_infos) else None
                full_length = int(source_length + target_length)

                source_features = batch_result["source_features"][row_index, :source_length].to(device=device, dtype=torch.float32)
                target_features = batch_result["target_features"][row_index, :target_length].to(device=device, dtype=torch.float32)
                full_target_features = None
                if inference_mode == "source_text":
                    edited_features = batch_result["edited_features"][row_index, :target_length].to(device=device, dtype=torch.float32)
                else:
                    full_target_features = batch_result["full_target_features"][row_index, :full_length].to(device=device, dtype=torch.float32)
                    edited_features = batch_result["inpaint_features"][row_index, :full_length].to(device=device, dtype=torch.float32)
                edited_features_smoothed, effective_smoothing_window = smooth_temporal_features(
                    edited_features,
                    args.smooth_window,
                    args.smooth_passes,
                )
                trajectory_features = edited_features_smoothed if effective_smoothing_window > 1 else edited_features

                edited_motion = reconstruct_root_fixed_joints(edited_features, feature_mean, feature_std, smpl_model).detach().cpu().numpy()
                edited_motion_root_traj_smoothed = None
                edited_root_traj = None
                edited_root_predictor_contact_ids = None
                if effective_smoothing_window > 1:
                    edited_motion_root_traj_tensor, edited_root_traj_tensor, edited_contact_ids_tensor = reconstruct_selected_trajectory_joints(
                        trajectory_features,
                        feature_mean,
                        feature_std,
                        smpl_model,
                        root_traj_source=str(args.root_traj_source),
                        root_predictor_runtime=root_predictor_runtime,
                    )
                    edited_motion_root_traj_smoothed = edited_motion_root_traj_tensor.detach().cpu().numpy()
                    if root_predictor_runtime is not None:
                        edited_root_traj = edited_root_traj_tensor.detach().cpu().numpy()
                        if edited_contact_ids_tensor is not None:
                            edited_root_predictor_contact_ids = edited_contact_ids_tensor.detach().cpu().numpy()

                chain_global_motion_root_traj = None
                chain_local_motion_root_traj = None
                if inference_mode == "text_inpaint" and boundary_mode == "generated_tail_chain":
                    chain_chain_features = trajectory_features.clone()
                    if str(args.root_traj_source) != "feature":
                        _, chain_selected_root_traj_tensor, _ = reconstruct_selected_trajectory_joints(
                            chain_chain_features,
                            feature_mean,
                            feature_std,
                            smpl_model,
                            root_traj_source=str(args.root_traj_source),
                            root_predictor_runtime=root_predictor_runtime,
                        )
                        chain_chain_features = _replace_custom138_feature_root_positions(
                            chain_chain_features,
                            chain_selected_root_traj_tensor,
                            feature_mean,
                            feature_std,
                        )
                    if source_length > 0:
                        chain_chain_features[:source_length] = source_features

                    chain_local_motion_root_traj_tensor, _, _ = reconstruct_selected_trajectory_joints(
                        chain_chain_features,
                        feature_mean,
                        feature_std,
                        smpl_model,
                        root_traj_source="feature",
                        root_predictor_runtime=None,
                    )
                    chain_local_root_rot = decode_custom138_root_rotation_matrices(
                        chain_chain_features,
                        feature_mean,
                        feature_std,
                    )
                    if chain_previous_global_joints is None or chain_previous_global_root_rot is None:
                        attach_rotation = torch.eye(3, dtype=chain_local_root_rot.dtype, device=chain_local_root_rot.device)
                        attach_translation = torch.zeros(3, dtype=chain_local_motion_root_traj_tensor.dtype, device=chain_local_motion_root_traj_tensor.device)
                        chain_anchor_frame = 0
                    else:
                        chain_anchor_frame = max(int(chain_previous_global_joints.shape[0]) - int(chain_previous_tail_length), 0)
                        attach_translation = chain_previous_global_joints[chain_anchor_frame, 0, :]
                        anchor_rotation = chain_previous_global_root_rot[chain_anchor_frame]
                        attach_rotation = anchor_rotation @ chain_local_root_rot[0].transpose(0, 1)

                    chain_global_motion_root_traj_tensor = _apply_rigid_transform_to_joints(
                        chain_local_motion_root_traj_tensor,
                        attach_rotation,
                        attach_translation,
                    )
                    chain_global_root_rot = torch.matmul(attach_rotation.unsqueeze(0), chain_local_root_rot)
                    chain_local_motion_root_traj = chain_local_motion_root_traj_tensor.detach().cpu().numpy()
                    chain_global_motion_root_traj = chain_global_motion_root_traj_tensor.detach().cpu().numpy()

                sample_dir = output_dir / f"sample_{rank:02d}_idx_{index:05d}_{key}"
                sample_dir.mkdir(parents=True, exist_ok=True)

                npz_path = sample_dir / "motions.npz"
                save_payload = {
                    "source_features": source_features.detach().cpu().numpy(),
                    "target_features": target_features.detach().cpu().numpy(),
                    "edited_features": edited_features.detach().cpu().numpy(),
                    "edited_motion_root0": edited_motion,
                }
                if full_target_features is not None:
                    save_payload["full_target_features"] = full_target_features.detach().cpu().numpy()
                    save_payload["edited_target_features"] = edited_features[source_length:full_length].detach().cpu().numpy()
                if effective_smoothing_window > 1:
                    save_payload["edited_features_smoothed"] = edited_features_smoothed.detach().cpu().numpy()
                    if edited_motion_root_traj_smoothed is not None:
                        save_payload["edited_motion_root_traj_smoothed"] = edited_motion_root_traj_smoothed
                    if edited_root_traj is not None:
                        save_payload["edited_root_predictor_traj"] = edited_root_traj
                    if edited_root_predictor_contact_ids is not None:
                        save_payload["edited_root_predictor_contact_ids"] = edited_root_predictor_contact_ids
                if chain_local_motion_root_traj is not None and chain_global_motion_root_traj is not None:
                    save_payload["edited_motion_chain_local_root_traj"] = chain_local_motion_root_traj
                    save_payload["edited_motion_chain_global_root_traj"] = chain_global_motion_root_traj
                np.savez_compressed(npz_path, **save_payload)
                (sample_dir / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")

                rendered = {}
                if not args.no_render:
                    rendered["edited_root0"] = maybe_render(
                        edited_motion,
                        sample_dir / "edited_root0.mp4",
                        f"{inference_mode} root@origin | {verb}",
                        args.render_fps,
                    )
                    if effective_smoothing_window > 1 and edited_motion_root_traj_smoothed is not None:
                        rendered["edited_root_traj_smoothed"] = maybe_render(
                            edited_motion_root_traj_smoothed,
                            sample_dir / "edited_root_traj_smoothed.mp4",
                            f"{inference_mode} root trajectory | smooth w{effective_smoothing_window}x{max(int(args.smooth_passes), 1)} | {verb}",
                            args.render_fps,
                        )

                sample_summary = {
                    "rank": rank,
                    "dataset_index": index,
                    "batch_start": batch_start,
                    "key": key,
                    "verb": verb,
                    "active_verb": sample_active_verb,
                    "prompt": prompt,
                    "inference_mode": inference_mode,
                    "source_length": source_length,
                    "target_length": target_length,
                    "full_length": full_length if inference_mode == "text_inpaint" else target_length,
                    "root_traj_source": args.root_traj_source,
                    "edited_smoothing": {
                        "requested_window": int(args.smooth_window),
                        "effective_window": int(effective_smoothing_window),
                        "passes": max(int(args.smooth_passes), 1),
                    },
                    "dir": str(sample_dir),
                    "npz": str(npz_path),
                    "rendered": rendered,
                }
                if donor_info is not None:
                    sample_summary["boundary_condition"] = {
                        "mode": boundary_mode,
                        "boundary_frames": int(boundary_frames),
                        "donor_tail_align_start": True,
                        "donor_index": int(donor_info["donor_idx"]),
                        "donor_key": str(donor_info["donor_key"]),
                        "donor_verb": str(donor_info["donor_verb"]),
                        "donor_prompt": str(donor_info["donor_prompt"]),
                    }
                elif boundary_mode == "generated_tail_chain":
                    if chain_previous_sample is None:
                        sample_summary["boundary_condition"] = {
                            "mode": "dataset_prefix",
                            "boundary_frames": int(source_length),
                            "chain_head": True,
                        }
                    else:
                        sample_summary["boundary_condition"] = {
                            "mode": boundary_mode,
                            "boundary_frames": int(source_length),
                            "generated_tail_align_start": True,
                            "source_sample_rank": int(chain_previous_sample["rank"]),
                            "source_sample_key": str(chain_previous_sample["key"]),
                            "source_sample_verb": str(chain_previous_sample["verb"]),
                        }
                summary["samples"].append(sample_summary)
                if boundary_mode == "generated_tail_chain":
                    current_global_joints = torch.from_numpy(chain_global_motion_root_traj).to(dtype=torch.float32)
                    if chain_combined_joints is None:
                        chain_combined_joints = current_global_joints.clone()
                    else:
                        chain_combined_joints = torch.cat([chain_combined_joints, current_global_joints[source_length:]], dim=0)
                    chain_previous_tail_source, chain_previous_tail_length = _extract_aligned_generated_tail_source(
                        chain_chain_features,
                        boundary_frames=boundary_frames,
                        mean=feature_mean,
                        std=feature_std,
                    )
                    chain_previous_global_joints = current_global_joints.to(device=feature_mean.device, dtype=feature_mean.dtype)
                    chain_previous_global_root_rot = chain_global_root_rot
                    chain_previous_sample = sample_summary
                    summary["chain"]["samples"].append(
                        {
                            "rank": rank,
                            "dataset_index": int(index),
                            "key": key,
                            "verb": verb,
                            "source_length": int(source_length),
                            "full_length": int(full_length),
                            "npz": str(npz_path),
                        }
                    )
                print(json.dumps(sample_summary, ensure_ascii=False))

    if boundary_mode == "generated_tail_chain" and chain_combined_joints is not None:
        chain_npz_path = output_dir / "chain_sequence.npz"
        chain_render_path = output_dir / "chain_root_traj.mp4"
        np.savez_compressed(
            chain_npz_path,
            combined_motion_root_traj=chain_combined_joints.detach().cpu().numpy(),
            indices=np.asarray(indices, dtype=np.int32),
        )
        chain_rendered = None
        if not args.no_render:
            chain_rendered = maybe_render(
                chain_combined_joints.detach().cpu().numpy(),
                chain_render_path,
                f"{inference_mode} generated-tail chain",
                args.render_fps,
            )
        summary["chain"]["combined_frames"] = int(chain_combined_joints.shape[0])
        summary["chain"]["npz"] = str(chain_npz_path)
        summary["chain"]["rendered"] = chain_rendered

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved inference preview to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())