"""Load MARDM and expose the shared MotionLab decode/export contracts.

This is the MARDM analogue of ``motionlab/infer_custom138_examples.py``. It
generates normalized CUSTOM138 features, applies the same temporal smoothing
and root-predictor-v3 reconstruction, and returns either global joints or the
unified evaluation representation ``float32[T, 135]``: 132 rot6d values for
22 joints followed by a three-coordinate root position relative to frame 0.

MARDM-specific deviations are confined to model loading and generation.
``MARDM.generate_motion`` returns normalized ``[B, T, 138]`` features directly;
its model-internal feature-layout code restores the AE's omitted root X/Z
channels as zeros. A standalone load must also call ``MARDM.on_load_checkpoint``
because saved checkpoints omit the frozen ``text_encoder.*`` parameters.
Downstream smoothing, root reconstruction, SMPL forward kinematics, and the
rotroot135 layout remain the first-party MotionLab operations.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent  # Repository root.
MOTIONLAB_ROOT = WORKSPACE_ROOT / "motionlab"
DATASETS_ROOT = WORKSPACE_ROOT / "datasets"

for p in (str(DATASETS_ROOT), str(MOTIONLAB_ROOT)):
    if p in sys.path:
        sys.path.remove(p)
sys.path.insert(0, str(MOTIONLAB_ROOT))
sys.path.insert(0, str(DATASETS_ROOT))

from models.smpl_joint import SMPLJoint  # type: ignore  # noqa: E402
from infer_custom138_examples import (  # noqa: E402
    ROOT_PREDICTOR_V1_CFG,
    ROOT_PREDICTOR_V3_CKPT,
    ROOT_PREDICTOR_HUMAN3D_MEAN,
    ROOT_PREDICTOR_HUMAN3D_STD,
    load_root_predictor_v3,
    reconstruct_root_predictor_trajectory_joints,
    resolve_smpl_model_path,
    smooth_temporal_features,
)
from rfmotion.config import parse_args  # noqa: E402
from rfmotion.models.modeltype.mardm import MARDM  # noqa: E402


def save_joints_npz(key_to_joints: dict, out_path) -> Path:
    """Write global joint sequences to a consolidated NPZ archive.

    Args:
        key_to_joints: Mapping from sample key to an array-like ``[T, 22, 3]``
            joint sequence in dataset spatial coordinates. Values are stored as
            ``float32``.
        out_path: Destination ``.npz`` path. Missing parent directories are
            created.

    Returns:
        Path: The destination path.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **{k: np.asarray(v, np.float32) for k, v in key_to_joints.items()})
    return out_path


def load_mardm_from_checkpoint(cfg, ckpt_path: str, device: torch.device) -> MARDM:
    """Build MARDM(cfg) then restore a trained checkpoint outside the Trainer.

    The checkpoint intentionally omits the frozen ``text_encoder.*`` weights.
    Calling ``MARDM.on_load_checkpoint`` reinserts the freshly constructed
    deterministic encoder state before strict restoration, matching Lightning's
    normal checkpoint hook path.

    Args:
        cfg: Resolved MARDM training configuration used to construct the model.
        ckpt_path: Path to a Lightning checkpoint containing ``state_dict``.
        device: Torch device on which inference will run.

    Returns:
        MARDM: Model in evaluation mode on ``device``.

    Raises:
        RuntimeError: If strict state-dict restoration reports missing or
            unexpected keys.
        KeyError: If the checkpoint has no ``state_dict`` entry.
    """
    model = MARDM(cfg=cfg, datamodule=None)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.on_load_checkpoint(ckpt)  # reinserts text_encoder.* keys
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=True)
    if missing or unexpected:
        raise RuntimeError(f"checkpoint load mismatch: missing={missing}, unexpected={unexpected}")
    model.to(device).eval()
    return model


class MARDMDecodePipeline:
    """MARDM generation plus shared CUSTOM138 post-processing resources.

    Args:
        cfg_path: MARDM YAML configuration path.
        ckpt_path: Trained MARDM Lightning checkpoint path.
        device: Requested torch device. An unavailable CUDA request falls back
            to CPU.
        smooth_window: Requested temporal moving-average width in frames.
        smooth_passes: Number of temporal smoothing passes.

    Notes:
        Dataset statistics are fixed to MotionLab CUSTOM138. Root-predictor v3
        preserves source Y while replacing the predicted X/Z trajectory.
    """

    def __init__(self, cfg_path: str, ckpt_path: str, device: str = "cuda",
                 smooth_window: int = 9, smooth_passes: int = 1):
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        self.smooth_window = int(smooth_window)
        self.smooth_passes = int(smooth_passes)

        sys.argv = ["mardm_decode_pipeline.py", "--cfg", cfg_path]
        self.cfg = parse_args(phase="train")

        self.mean138 = torch.tensor(np.load(MOTIONLAB_ROOT / "datasets" / "custom138" / "Mean.npy").astype(np.float32), device=self.device)
        self.std138 = torch.tensor(np.load(MOTIONLAB_ROOT / "datasets" / "custom138" / "Std.npy").astype(np.float32), device=self.device)
        assert self.mean138.shape == (138,)

        self.model = load_mardm_from_checkpoint(self.cfg, ckpt_path, self.device)

        self.smpl_model = SMPLJoint(str(resolve_smpl_model_path(OmegaConf.create({}))), ext="npz")
        # MARDM restores root X/Z as zeros, so ``source_first`` has the same
        # initial X/Z anchor as ``zero`` while retaining the shared adapter
        # invocation used by the other model integrations.
        self.root_runtime = load_root_predictor_v3(
            cfg_path=ROOT_PREDICTOR_V1_CFG,
            checkpoint_path=ROOT_PREDICTOR_V3_CKPT,
            human3d_mean_path=ROOT_PREDICTOR_HUMAN3D_MEAN,
            human3d_std_path=ROOT_PREDICTOR_HUMAN3D_STD,
            device=self.device,
            init_mode="source_first",
            preserve_source_y=True,
        )

    @torch.no_grad()
    def _generate_smoothed_features(self, texts: list[str], target_lengths: list[int],
                                     timesteps: int | None, cfg_scale: float | None) -> list[torch.Tensor]:
        """Generate and smooth one normalized CUSTOM138 sequence per prompt.

        Args:
            texts: Batch of text prompts.
            target_lengths: Requested output lengths in frames, aligned with
                ``texts``.
            timesteps: Optional number of SiT sampling steps; ``None`` uses the
                checkpoint configuration.
            cfg_scale: Optional classifier-free guidance scale; ``None`` uses
                the checkpoint configuration.

        Returns:
            list[torch.Tensor]: Device tensors of shape ``[T_i, 138]`` and
            dtype ``float32``, normalized with CUSTOM138 statistics.
        """
        gen = self.model.generate_motion(texts=texts, target_lengths=target_lengths,
                                          timesteps=timesteps, cfg_scale=cfg_scale)  # (B, T_max, 138) normalized
        out = []
        for i, t_len in enumerate(target_lengths):
            feat = gen[i, :t_len].to(self.device, torch.float32)
            feat_sm, _ = smooth_temporal_features(feat, self.smooth_window, self.smooth_passes)
            out.append(feat_sm)
        return out

    @torch.no_grad()
    def generate_joints(self, texts: list[str], target_lengths: list[int],
                         timesteps: int | None = None, cfg_scale: float | None = None) -> list[np.ndarray]:
        """Generate global 22-joint motions from text prompts.

        Args:
            texts: Batch of text prompts.
            target_lengths: Requested output lengths in frames, aligned with
                ``texts``.
            timesteps: Optional number of SiT sampling steps.
            cfg_scale: Optional classifier-free guidance scale.

        Returns:
            list[np.ndarray]: One ``float32[T_i, 22, 3]`` array per prompt in
            dataset spatial coordinates, translated by root predictor v3.
        """
        results = []
        for feat_sm in self._generate_smoothed_features(texts, target_lengths, timesteps, cfg_scale):
            joints, _root_traj, _ = reconstruct_root_predictor_trajectory_joints(
                feat_sm, self.mean138, self.std138, self.smpl_model, self.root_runtime
            )
            results.append(joints.detach().cpu().numpy().astype(np.float32))
        return results

    @torch.no_grad()
    def generate_rotroot135(self, texts: list[str], target_lengths: list[int],
                             timesteps: int | None = None, cfg_scale: float | None = None) -> list[np.ndarray]:
        """Generate motions in the unified rotroot135 evaluation format.

        Args:
            texts: Batch of text prompts.
            target_lengths: Requested output lengths in frames, aligned with
                ``texts``.
            timesteps: Optional number of SiT sampling steps.
            cfg_scale: Optional classifier-free guidance scale.

        Returns:
            list[np.ndarray]: One ``float32[T_i, 135]`` array per prompt. Columns
            ``0:132`` are 22 joint rotations in 6D representation; columns
            ``132:135`` are root positions in dataset spatial coordinates,
            relative to the first frame.

        Notes:
            The root trajectory comes from shared root predictor v3 rather than
            MARDM's generated root-position/root-velocity channels, matching
            ``export_custom138_testset_eval_npz._feats_to_rotroot135``.
        """
        results = []
        for feat_sm in self._generate_smoothed_features(texts, target_lengths, timesteps, cfg_scale):
            _joints, root_traj, _ = reconstruct_root_predictor_trajectory_joints(
                feat_sm, self.mean138, self.std138, self.smpl_model, self.root_runtime
            )
            feat_denorm = feat_sm * self.std138 + self.mean138
            rot6d = feat_denorm[:, :132].detach().cpu().numpy().astype(np.float32)
            root_rel = (root_traj - root_traj[:1]).detach().cpu().numpy().astype(np.float32)
            results.append(np.concatenate([rot6d, root_rel], axis=1))  # (T, 135)
        return results
