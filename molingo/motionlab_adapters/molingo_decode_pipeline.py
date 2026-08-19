"""Decode MoLingo features through the shared MotionLab reconstruction path.

This adapter corresponds to the post-processing in
``motionlab/infer_custom138_examples.py`` and
``motionlab/export_custom138_testset_eval_npz.py``. Evaluation callers receive
the same unified ``float32[T, 135]`` representation: columns ``0:132`` are
denormalized rot6d for 22 joints and ``132:135`` are root positions relative to
frame 0. Callers conventionally store it as ``{sample_key: array}`` in NPZ.

MoLingo differs because its VAE and latent generator operate in normalized 136D
space rather than MotionLab's normalized 138D space. The 136D layout is 132
rot6d values, root height Y, and three root-velocity values; absolute root X/Z
are intentionally omitted to avoid encoding accumulated translation drift.
This adapter reinserts normalized values that denormalize to X=Z=0, then uses
the shared root-predictor-v3 path to recover horizontal motion while preserving
source Y. It does not integrate the VAE's root velocity. Optional viewer output
instead stores ``{sample_key: float32[T, 22, 3]}`` global SMPL joints because
the viewer consumes joints rather than the evaluation representation.
"""
import sys
from pathlib import Path

import numpy as np
import torch

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent  # Repository root.
MOTIONLAB_ROOT = WORKSPACE_ROOT / "motionlab"
DATASETS_ROOT = WORKSPACE_ROOT / "datasets"
MOLINGO_ROOT = WORKSPACE_ROOT / "molingo" / "upstream"

for p in (str(DATASETS_ROOT), str(MOTIONLAB_ROOT), str(MOLINGO_ROOT)):
    if p in sys.path:
        sys.path.remove(p)
sys.path.insert(0, str(MOLINGO_ROOT))
sys.path.insert(0, str(MOTIONLAB_ROOT))
sys.path.insert(0, str(DATASETS_ROOT))

from omegaconf import OmegaConf  # noqa: E402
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
from mogen.models.vae.vae import VAE  # noqa: E402
from mogen.data.custom138_dataset import KEEP_IDX  # noqa: E402  (136D index map)

MEAN138_PATH = MOTIONLAB_ROOT / "datasets" / "custom138" / "Mean.npy"
STD138_PATH = MOTIONLAB_ROOT / "datasets" / "custom138" / "Std.npy"


class MolingoDecodePipeline:
    """MoLingo VAE decoding plus shared CUSTOM138 post-processing resources.

    Args:
        device: Requested PyTorch device. An unavailable CUDA request falls
            back to CPU.
        vae_ckpt: Optional MoLingo VAE checkpoint containing a ``state_dict``.
            It is required only by latent decoding and VAE reconstruction APIs.
        latent: VAE latent width per temporal token.
        down_t: Number of factor-two temporal downsampling stages. One latent
            token therefore represents ``2**down_t`` motion frames.
        width: Hidden channel width of the VAE encoder and decoder.
        std_factor: Training-time latent scale. Generation latents are divided
            by this value before VAE decoding.
        smooth_window: Requested temporal moving-average width in frames.
        smooth_passes: Number of moving-average passes.

    Notes:
        Dataset statistics are the MotionLab CUSTOM138 mean and standard
        deviation. Root-predictor v3 starts horizontal coordinates at zero,
        predicts X/Z from rot6d, and preserves the decoded source Y track.
    """

    def __init__(self, device="cuda", vae_ckpt=None, latent=32, down_t=1, width=1024,
                 std_factor=1.0, smooth_window=9, smooth_passes=1):
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        self.std_factor = float(std_factor)
        self.smooth_window = int(smooth_window)
        self.smooth_passes = int(smooth_passes)
        self.ds_rate = 2 ** int(down_t)

        self.mean138 = torch.tensor(np.load(MEAN138_PATH).astype(np.float32), device=self.device)
        self.std138 = torch.tensor(np.load(STD138_PATH).astype(np.float32), device=self.device)
        assert self.mean138.shape == (138,)

        # SMPL FK model (fallback path resolves datasets/models/SMPLX_NEUTRAL.npz)
        self.smpl_model = SMPLJoint(str(resolve_smpl_model_path(OmegaConf.create({}))), ext="npz")
        # shared root predictor v3: XZ from rot6d, init XZ at origin, keep source Y(height)
        self.root_runtime = load_root_predictor_v3(
            cfg_path=ROOT_PREDICTOR_V1_CFG,
            checkpoint_path=ROOT_PREDICTOR_V3_CKPT,
            human3d_mean_path=ROOT_PREDICTOR_HUMAN3D_MEAN,
            human3d_std_path=ROOT_PREDICTOR_HUMAN3D_STD,
            device=self.device,
            init_mode="source_first",   # init = (X=0, Y0, Z=0) since reassembled XZ denorm=0
            preserve_source_y=True,
        )

        self.vae = None
        if vae_ckpt is not None:
            self.vae = VAE(input_width=136, output_emb_width=latent, down_t=down_t, stride_t=2,
                           width=width, depth=3, dilation_growth_rate=3, activation="silu",
                           norm=None, pad_mode="zero", ae=False).to(self.device).eval()
            sd = torch.load(vae_ckpt, map_location="cpu")["state_dict"]
            self.vae.load_state_dict(sd)

    # --- 136D normalized features -> reassembled 138D normalized -----------------
    def reassemble_138(self, feat136):
        """Insert the omitted root X/Z channels into normalized 136D features.

        Args:
            feat136: Tensor of shape ``[T, 136]`` in normalized MoLingo feature
                space. Columns are rot6d ``0:132``, root Y at ``132``, and root
                velocity at ``133:136``.

        Returns:
            A tensor of shape ``[T, 138]`` on the input device and with the
            input dtype, normalized with CUSTOM138 statistics. Columns 132 and
            134 are set so that denormalization yields root X=Z=0; root Y and
            velocity are restored at columns 133 and ``135:138``.
        """
        T = feat136.shape[0]
        f = torch.empty(T, 138, device=feat136.device, dtype=feat136.dtype)
        f[:, :132] = feat136[:, :132]                 # rot6d (shared normalization)
        f[:, 132] = (0.0 - self.mean138[132]) / self.std138[132]  # X -> denorm 0
        f[:, 133] = feat136[:, 132]                   # Y height (shared normalization)
        f[:, 134] = (0.0 - self.mean138[134]) / self.std138[134]  # Z -> denorm 0
        f[:, 135:138] = feat136[:, 133:136]           # root_vel (shared normalization)
        return f

    # --- core reusable step: 136D features -> global joints (T,22,3) -------------
    @torch.no_grad()
    def features136_to_joints(self, feat136):
        """Convert normalized 136D frame features to global SMPL joints.

        Args:
            feat136: Tensor of shape ``[T, 136]`` in normalized MoLingo feature
                space. ``T`` is measured in motion frames, not latent tokens.

        Returns:
            A ``float32`` NumPy array of shape ``[T, 22, 3]`` in dataset spatial
            coordinates. Root-predictor v3 supplies X/Z, decoded source features
            supply Y, and SMPL forward kinematics supplies joint offsets.
        """
        feat136 = feat136.to(self.device, torch.float32)
        feat138 = self.reassemble_138(feat136)
        feat_sm, _ = smooth_temporal_features(feat138, self.smooth_window, self.smooth_passes)
        joints, _root_traj, _ = reconstruct_root_predictor_trajectory_joints(
            feat_sm, self.mean138, self.std138, self.smpl_model, self.root_runtime
        )
        return joints.detach().cpu().numpy().astype(np.float32)  # (T,22,3)

    # --- 136D features -> rotroot135 (T,135): rot6d(132) + root_pos_rel(3) ------
    @torch.no_grad()
    def features136_to_rotroot135(self, feat136, m_length=None):
        """Convert normalized MoLingo frame features to the evaluation layout.

        Args:
            feat136: Tensor of shape ``[T, 136]`` or ``[1, T, 136]`` in
                normalized 136D space. A batched input uses only row zero.
            m_length: Optional output length in frames. Trimming is applied
                after smoothing and root prediction.

        Returns:
            A ``float32`` NumPy array of shape ``[min(T, m_length), 135]`` when
            ``m_length`` is provided, otherwise ``[T, 135]``. Columns ``0:132``
            are denormalized rot6d and ``132:135`` are the predicted root
            positions made relative to frame 0.

        Notes:
            This matches ``export_custom138_testset_eval_npz._feats_to_rotroot135``.
            The decoded root-velocity channels are not integrated; root-predictor
            v3 reconstructs X/Z from rotations to preserve the shared evaluation
            convention.
        """
        feat136 = feat136.to(self.device, torch.float32)
        if feat136.dim() == 3:
            feat136 = feat136[0]
        feat138 = self.reassemble_138(feat136)
        feat_sm, _ = smooth_temporal_features(feat138, self.smooth_window, self.smooth_passes)
        _, root_traj, _ = reconstruct_root_predictor_trajectory_joints(
            feat_sm, self.mean138, self.std138, self.smpl_model, self.root_runtime
        )
        # denorm: rot6d cols (same mean/std for both 136 and 138 at [0:132])
        feat_denorm = feat_sm * self.std138 + self.mean138           # (T,138)
        rot6d = feat_denorm[:, :132].detach().cpu().numpy().astype(np.float32)
        root_np = root_traj.detach().cpu().numpy().astype(np.float32)
        root_rel = root_np - root_np[:1]                             # relative to frame 0
        result = np.concatenate([rot6d, root_rel], axis=1)          # (T,135)
        if m_length is not None:
            result = result[:int(m_length)]
        return result

    # --- generation-model path: sampled latents -> joints ------------------------
    @torch.no_grad()
    def latents_to_joints(self, latents):
        """Decode sampled MoLingo tokens into global SMPL joints.

        Args:
            latents: Tensor of shape ``[B, N, latent]`` in the generator's
                scaled latent space, where ``N`` is measured in tokens. The VAE
                expands it to approximately ``N * ds_rate`` motion frames; only
                batch row zero is returned.

        Returns:
            A ``float32`` NumPy array of shape ``[T, 22, 3]`` in dataset spatial
            coordinates.

        Raises:
            AssertionError: If the pipeline was constructed without ``vae_ckpt``.
        """
        assert self.vae is not None, "VAE required for latents_to_joints"
        latents = latents.to(self.device, torch.float32)
        feat136 = self.vae.decode(latents / self.std_factor)  # (B,T,136)
        if feat136.dim() == 3:
            feat136 = feat136[0]
        return self.features136_to_joints(feat136)

    # --- generation-model path: sampled latents -> rotroot135 -------------------
    @torch.no_grad()
    def latents_to_rotroot135(self, latents, m_length=None):
        """Decode sampled MoLingo tokens into the unified evaluation layout.

        Args:
            latents: Tensor of shape ``[B, N, latent]`` in the generator's
                scaled latent space. ``N`` is a token count; VAE decoding expands
                each token to ``ds_rate`` motion frames. Only batch row zero is
                exported.
            m_length: Optional valid length in motion frames, applied after VAE
                decoding and root recovery.

        Returns:
            A ``float32`` NumPy array of shape ``[T, 135]`` containing 132
            denormalized rot6d values and a three-coordinate root trajectory
            relative to frame 0.

        Raises:
            AssertionError: If the pipeline was constructed without ``vae_ckpt``.
        """
        assert self.vae is not None, "VAE required for latents_to_rotroot135"
        latents = latents.to(self.device, torch.float32)
        feat136 = self.vae.decode(latents / self.std_factor)  # (B,T,136)
        if feat136.dim() == 3:
            feat136 = feat136[0]
        return self.features136_to_rotroot135(feat136, m_length=m_length)

    # --- VAE round-trip for reconstruction inspection ----------------------------
    @torch.no_grad()
    def vae_reconstruct_features(self, feat136_norm):
        """Run a normalized 136D sequence through the stochastic VAE round trip.

        Args:
            feat136_norm: Tensor of shape ``[T, 136]`` in normalized MoLingo
                feature space. ``T`` is measured in motion frames.

        Returns:
            A tensor of shape ``[T, 136]`` in normalized 136D space. The input is
            zero-padded in normalized space to a multiple of ``ds_rate`` before
            encoding and the decoded padding is removed afterward.

        Raises:
            AssertionError: If the pipeline was constructed without ``vae_ckpt``.

        Notes:
            ``VAE.forward`` samples from its posterior, so repeated calls need
            not produce identical reconstructions unless the RNG is controlled.
        """
        assert self.vae is not None, "VAE required for vae_reconstruct_features"
        feat136_norm = feat136_norm.to(self.device, torch.float32)
        T = feat136_norm.shape[0]
        Tpad = int(np.ceil(T / self.ds_rate) * self.ds_rate)
        x = feat136_norm
        if Tpad > T:
            x = torch.cat([x, torch.zeros(Tpad - T, 136, device=self.device)], 0)
        rst, _z, _d = self.vae(x.unsqueeze(0))
        return rst[0, :T]


def save_joints_npz(key_to_joints, out_path):
    """Write global joint sequences to a consolidated viewer NPZ.

    Args:
        key_to_joints: Mapping from sample key to an array-like joint sequence
            of shape ``[T, 22, 3]`` in dataset spatial coordinates. Values are
            stored as ``float32``.
        out_path: Destination NPZ path. Missing parent directories are created.

    Returns:
        The destination :class:`pathlib.Path`.

    Notes:
        This viewer schema intentionally differs from the unified evaluation
        NPZ schema ``{sample_key: float32[T, 135]}``.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **{k: np.asarray(v, np.float32) for k, v in key_to_joints.items()})
    return out_path
