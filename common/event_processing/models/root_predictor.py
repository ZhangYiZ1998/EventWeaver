"""Root-trajectory predictors operating on normalized HumanML-style motion features.

Motion tensors use ``[B,T,22,C]`` with global position at channels ``0:3``, forward
difference velocity at ``3:6``, and rotation-6D at ``6:12``. Contact tensors use point
order ``[joint7, joint8, joint10, joint11]`` and class IDs 0=non-contact, 1=contact,
2=support, 3=masked/unknown. Every ``key_padding_mask`` in this module is true for a valid
frame (the inverse of PyTorch Transformer's native padding-mask convention).
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.datautil import split_motion
from common.rawdatautil import get_config
from data.datasetutil import MotionNormalizer
from models.smpl_joint import SMPLJoint


LEG_JOINT_IDS_NO_ROOT = [2, 5, 8, 11, 1, 4, 7, 10]
LEG_COUNT_NO_ROOT = len(LEG_JOINT_IDS_NO_ROOT)
SPINE_JOINT_IDS = [3, 6, 9, 12, 15]
SPINE_COUNT = len(SPINE_JOINT_IDS)
CONTACT_POINTS = 4
CONTACT_CLASSES = 4
CONTACT_JOINT_IDS = [7, 8, 10, 11]
CONTACT_MASK_ID = 3
# Only supervise root + both legs for d18 global position/velocity losses.
SUPERVISED_JOINT_IDS = [0] + LEG_JOINT_IDS_NO_ROOT


def extract_root_targets_from_motion(motion: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract global root position and rotation-6D from ``[B,T,J,C]`` motion.

    Returns float tensors ``root_pos[B,T,3]`` from joint 0 channels ``0:3`` and
    ``root_rot6d[B,T,6]`` from channels ``6:12`` in the input's current feature space.
    """
    if motion.dim() != 4:
        raise ValueError(f"Expected motion [B,T,J,C], got {tuple(motion.shape)}")
    if motion.shape[2] < 1 or motion.shape[3] < 12:
        raise ValueError(f"Expected motion with at least J>=1 and C>=12, got {tuple(motion.shape)}")
    root_pos = motion[:, :, 0, 0:3]
    root_rot6d = motion[:, :, 0, 6:12]
    return root_pos, root_rot6d


def extract_root_motion_targets_from_motion(motion: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract root position, velocity, and rotation from ``[B,T,J,C]`` motion.

    Returns ``[B,T,3]`` position, ``[B,T,3]`` forward-difference velocity, and
    ``[B,T,6]`` rotation-6D tensors from joint 0 channels ``0:12``.
    """
    if motion.dim() != 4:
        raise ValueError(f"Expected motion [B,T,J,C], got {tuple(motion.shape)}")
    if motion.shape[2] < 1 or motion.shape[3] < 12:
        raise ValueError(f"Expected motion with at least J>=1 and C>=12, got {tuple(motion.shape)}")
    root_pos = motion[:, :, 0, 0:3]
    root_vel = motion[:, :, 0, 3:6]
    root_rot6d = motion[:, :, 0, 6:12]
    return root_pos, root_vel, root_rot6d


def build_root_delta_from_pos(root_pos: torch.Tensor) -> torch.Tensor:
    """Build per-frame root displacement from root position.

    delta[:,0] is set to zero; delta[:,t] = pos[:,t] - pos[:,t-1] for t>=1.
    """
    if root_pos.dim() != 3 or root_pos.shape[-1] != 3:
        raise ValueError(f"Expected root_pos [B,T,3], got {tuple(root_pos.shape)}")
    delta = torch.zeros_like(root_pos)
    if root_pos.shape[1] > 1:
        delta[:, 1:] = root_pos[:, 1:] - root_pos[:, :-1]
    return delta


def build_root_velocity_from_position(root_pos: torch.Tensor) -> torch.Tensor:
    """Build forward-difference root velocity matching integrate_root_velocity().

    vel[:, t] = pos[:, t + 1] - pos[:, t] for t < T - 1, and vel[:, T - 1] = 0.
    """
    if root_pos.dim() != 3 or root_pos.shape[-1] != 3:
        raise ValueError(f"Expected root_pos [B,T,3], got {tuple(root_pos.shape)}")
    root_vel = torch.zeros_like(root_pos)
    if root_pos.shape[1] > 1:
        root_vel[:, :-1] = root_pos[:, 1:] - root_pos[:, :-1]
    return root_vel


def masked_mse(pred: torch.Tensor, target: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Average squared error over features and valid ``[B,T]`` positions.

    ``key_padding_mask`` uses true for valid frames. An all-false mask returns zero because
    the denominator is clamped to one.
    """
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: pred={tuple(pred.shape)} target={tuple(target.shape)}")
    diff = (pred - target) ** 2
    diff = diff.mean(dim=-1)  # [B,T]
    if key_padding_mask is None:
        return diff.mean()
    if key_padding_mask.shape != diff.shape:
        raise ValueError(f"Expected key_padding_mask {tuple(diff.shape)}, got {tuple(key_padding_mask.shape)}")
    valid = key_padding_mask.float()
    denom = valid.sum().clamp_min(1.0)
    return (diff * valid).sum() / denom


def masked_weighted_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
    key_padding_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Masked weighted MSE for tensors shaped like [B,T,K,D]."""
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: pred={tuple(pred.shape)} target={tuple(target.shape)}")
    if weights.shape != pred.shape[:-1]:
        raise ValueError(f"Expected weights shape {tuple(pred.shape[:-1])}, got {tuple(weights.shape)}")
    diff = ((pred - target) ** 2).mean(dim=-1)
    valid = weights.to(device=diff.device, dtype=diff.dtype)
    if key_padding_mask is not None:
        if key_padding_mask.shape != diff.shape[:2]:
            raise ValueError(f"Expected key_padding_mask {tuple(diff.shape[:2])}, got {tuple(key_padding_mask.shape)}")
        valid = valid * key_padding_mask.to(device=diff.device, dtype=diff.dtype).unsqueeze(-1)
    denom = valid.sum().clamp_min(1.0)
    return (diff * valid).sum() / denom


def _project_rot6d(rot6d: torch.Tensor) -> torch.Tensor:
    """Project arbitrary 6D vectors to valid rotation-6D representation."""
    a1 = rot6d[..., 0:3]
    a2 = rot6d[..., 3:6]
    b1 = F.normalize(a1, dim=-1, eps=1e-8)
    a2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(a2, dim=-1, eps=1e-8)
    return torch.cat([b1, b2], dim=-1)


def _rot6d_to_matrix(rot6d: torch.Tensor) -> torch.Tensor:
    rot6d = _project_rot6d(rot6d)
    b1 = rot6d[..., 0:3]
    b2 = rot6d[..., 3:6]
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def _root_yaw_from_rot6d(rot6d: torch.Tensor) -> torch.Tensor:
    mat = _rot6d_to_matrix(rot6d)
    x_axis = mat[..., :, 0]
    return torch.atan2(x_axis[..., 0], x_axis[..., 2])


def _yaw_trig_features_from_rot6d(rot6d: torch.Tensor) -> torch.Tensor:
    yaw = _root_yaw_from_rot6d(rot6d)
    return torch.stack([torch.sin(yaw), torch.cos(yaw)], dim=-1)


def split_root_and_legs_from_feat(pred_feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split legrot-contact model feature into root_rot6d and leg_rot6d (no root).

    Args:
        pred_feat: [B,T,54] or [B,T,9,6], where joint-0 is root and remaining 8 are legs.
    Returns:
        root_rot6d: [B,T,6]
        leg_rot6d_no_root: [B,T,8,6]
    """
    if pred_feat.dim() == 3:
        if pred_feat.shape[-1] != 54:
            raise ValueError(f"Expected pred_feat last dim=54, got {pred_feat.shape[-1]}")
        feat = pred_feat.view(pred_feat.shape[0], pred_feat.shape[1], 9, 6)
    elif pred_feat.dim() == 4:
        if pred_feat.shape[-2:] != (9, 6):
            raise ValueError(f"Expected pred_feat shape [B,T,9,6], got {tuple(pred_feat.shape)}")
        feat = pred_feat
    else:
        raise ValueError(f"Unsupported pred_feat shape: {tuple(pred_feat.shape)}")
    root_rot6d = feat[:, :, 0, :]
    leg_rot6d = feat[:, :, 1:, :]
    return root_rot6d, leg_rot6d


class _ContactEncoder(nn.Module):
    """Encode four contact IDs/probability vectors into one frame-level feature."""

    def __init__(self, emb_dim: int, out_dim: int):
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.embed = nn.Embedding(CONTACT_CLASSES, self.emb_dim)
        self.proj = nn.Sequential(
            nn.Linear(CONTACT_POINTS * self.emb_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(
        self,
        B: int,
        T: int,
        device: torch.device,
        dtype: torch.dtype,
        contact_ids: Optional[torch.Tensor] = None,
        contact_probs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return contact features ``[B,T,out_dim]``.

        ``contact_probs[B,T,4,4]`` takes precedence over ``contact_ids[B,T,4]``. If both
        are absent, all four points use class 0. IDs are clamped to ``[0,3]``.
        """
        if contact_probs is not None:
            if contact_probs.shape != (B, T, CONTACT_POINTS, CONTACT_CLASSES):
                raise ValueError(
                    f"Expected contact_probs shape {(B, T, CONTACT_POINTS, CONTACT_CLASSES)}, "
                    f"got {tuple(contact_probs.shape)}"
                )
            probs = contact_probs.to(device=device, dtype=dtype)
            emb_w = self.embed.weight.to(device=device, dtype=dtype)  # [4,E]
            c_emb = torch.einsum("btpc,ce->btpe", probs, emb_w)
        else:
            if contact_ids is None:
                ids = torch.zeros((B, T, CONTACT_POINTS), device=device, dtype=torch.long)
            else:
                if contact_ids.shape != (B, T, CONTACT_POINTS):
                    raise ValueError(
                        f"Expected contact_ids shape {(B, T, CONTACT_POINTS)}, got {tuple(contact_ids.shape)}"
                    )
                ids = contact_ids.to(device=device, dtype=torch.long).clamp(0, CONTACT_CLASSES - 1)
            c_emb = self.embed(ids).to(dtype=dtype)
        c_flat = c_emb.reshape(B, T, CONTACT_POINTS * self.emb_dim)
        return self.proj(c_flat)


class _TemporalBackbone(nn.Module):
    """Small temporal transformer backbone."""

    def __init__(
        self,
        in_dim: int,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.in_proj = nn.Linear(in_dim, self.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.out_norm = nn.LayerNorm(self.d_model)

    def _pos_encoding(self, T: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        pos = torch.arange(T, device=device).unsqueeze(0)  # [1,T]
        div = torch.exp(
            torch.arange(0, self.d_model, 2, device=device, dtype=dtype)
            * -(math.log(10000.0) / self.d_model)
        )
        pe = torch.zeros(1, T, self.d_model, device=device, dtype=dtype)
        pe[0, :, 0::2] = torch.sin(pos.unsqueeze(-1) * div)
        pe[0, :, 1::2] = torch.cos(pos.unsqueeze(-1) * div)
        return pe

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Encode ``x[B,T,D_in]``; a true ``key_padding_mask[B,T]`` marks valid frames."""
        h = self.in_proj(x)
        B, T, _ = h.shape
        h = h + self._pos_encoding(T, h.device, h.dtype)
        pad_mask = None
        if key_padding_mask is not None:
            if key_padding_mask.shape != (B, T):
                raise ValueError(f"Expected key_padding_mask {(B, T)}, got {tuple(key_padding_mask.shape)}")
            pad_mask = ~key_padding_mask.bool()  # transformer: True means padding.
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        return self.out_norm(h)


class RootPosPredictorV1(nn.Module):
    """Predict per-frame global root position from normalized leg/root rotations.

    The input contains eight leg joints, root rotation-6D, and optional four-point contact
    conditioning. The loss reconstructs 22-joint global position/velocity through SMPL and
    supervises root+leg joints, root position, and geometric contact consistency.
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 1024,
        dropout: float = 0.1,
        contact_emb_dim: int = 16,
        root_pos_is_normalized: bool = True,
        contact_y_th: float = 0.2,
        contact_v_th: float = 0.05,
        contact_tau_y: float = 0.03,
        contact_tau_v: float = 0.03,
        smpl_model_path: str = "models/SMPLX_NEUTRAL.npz",
    ):
        super().__init__()
        self.root_pos_is_normalized = bool(root_pos_is_normalized)
        self.contact_y_th = float(contact_y_th)
        self.contact_v_th = float(contact_v_th)
        self.contact_tau_y = float(contact_tau_y)
        self.contact_tau_v = float(contact_tau_v)

        self.contact_encoder = _ContactEncoder(emb_dim=contact_emb_dim, out_dim=d_model)
        self.normalizer = MotionNormalizer("human3d")
        self.global_normalizer = MotionNormalizer("global")
        self.smpl = SMPLJoint(smpl_model_path)
        in_dim = LEG_COUNT_NO_ROOT * 6 + 6 + d_model
        self.backbone = _TemporalBackbone(
            in_dim=in_dim,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 3),
        )

    @staticmethod
    def _flatten_leg_rot(leg_rot6d: torch.Tensor) -> torch.Tensor:
        if leg_rot6d.dim() == 4:
            if leg_rot6d.shape[-2:] != (LEG_COUNT_NO_ROOT, 6):
                raise ValueError(f"Expected leg_rot6d [B,T,8,6], got {tuple(leg_rot6d.shape)}")
            return leg_rot6d.reshape(leg_rot6d.shape[0], leg_rot6d.shape[1], LEG_COUNT_NO_ROOT * 6)
        if leg_rot6d.dim() == 3:
            if leg_rot6d.shape[-1] != LEG_COUNT_NO_ROOT * 6:
                raise ValueError(f"Expected leg_rot6d dim=48, got {leg_rot6d.shape[-1]}")
            return leg_rot6d
        raise ValueError(f"Unsupported leg_rot6d shape: {tuple(leg_rot6d.shape)}")

    def _denormalize_root_pos(self, root_pos_norm: torch.Tensor) -> torch.Tensor:
        if not self.root_pos_is_normalized:
            return root_pos_norm
        mean = self.normalizer.motion_mean.to(device=root_pos_norm.device, dtype=root_pos_norm.dtype)[0, 0:3]
        std = self.normalizer.motion_std.to(device=root_pos_norm.device, dtype=root_pos_norm.dtype)[0, 0:3].clamp_min(1e-8)
        return root_pos_norm * std + mean

    def _normalize_root_pos(self, root_pos: torch.Tensor) -> torch.Tensor:
        mean = self.normalizer.motion_mean.to(device=root_pos.device, dtype=root_pos.dtype)[0, 0:3]
        std = self.normalizer.motion_std.to(device=root_pos.device, dtype=root_pos.dtype)[0, 0:3].clamp_min(1e-8)
        return (root_pos - mean) / std

    def _normalize_d18(self, d18: torch.Tensor) -> torch.Tensor:
        if d18.shape[-2:] != (22, 18):
            raise ValueError(f"Expected d18 [...,22,18], got {tuple(d18.shape)}")
        mean = self.global_normalizer.motion_mean.to(device=d18.device, dtype=d18.dtype)
        std = self.global_normalizer.motion_std.to(device=d18.device, dtype=d18.dtype).clamp_min(1e-8)
        return (d18 - mean) / std

    def _normalize_global_posvel(self, posvel: torch.Tensor) -> torch.Tensor:
        if posvel.shape[-2:] != (22, 6):
            raise ValueError(f"Expected posvel [...,22,6], got {tuple(posvel.shape)}")
        mean = self.global_normalizer.motion_mean.to(device=posvel.device, dtype=posvel.dtype)[:, 0:6]
        std = self.global_normalizer.motion_std.to(device=posvel.device, dtype=posvel.dtype)[:, 0:6].clamp_min(1e-8)
        return (posvel - mean) / std

    def _denormalize_rot6d(self, rot6d_norm: torch.Tensor) -> torch.Tensor:
        if rot6d_norm.shape[-2:] != (22, 6):
            raise ValueError(f"Expected rot6d_norm [...,22,6], got {tuple(rot6d_norm.shape)}")
        mean = self.normalizer.motion_mean.to(device=rot6d_norm.device, dtype=rot6d_norm.dtype)[:, 6:12]
        std = self.normalizer.motion_std.to(device=rot6d_norm.device, dtype=rot6d_norm.dtype)[:, 6:12].clamp_min(1e-8)
        return rot6d_norm * std + mean

    def _build_full_rot6d_norm(
        self,
        root_rot6d_norm: torch.Tensor,
        leg_rot6d_norm: torch.Tensor,
        motion_gt_norm: torch.Tensor,
    ) -> torch.Tensor:
        B, T, _ = root_rot6d_norm.shape
        if motion_gt_norm.shape[:3] != (B, T, 22):
            raise ValueError(
                f"motion_gt_norm first dims must be {(B, T, 22)}, got {tuple(motion_gt_norm.shape[:3])}"
            )
        if leg_rot6d_norm.dim() == 3:
            if leg_rot6d_norm.shape[-1] != LEG_COUNT_NO_ROOT * 6:
                raise ValueError(f"Expected flattened leg_rot6d dim={LEG_COUNT_NO_ROOT * 6}, got {leg_rot6d_norm.shape[-1]}")
            leg_rot6d_norm = leg_rot6d_norm.view(B, T, LEG_COUNT_NO_ROOT, 6)
        elif leg_rot6d_norm.dim() == 4:
            if leg_rot6d_norm.shape[-2:] != (LEG_COUNT_NO_ROOT, 6):
                raise ValueError(f"Expected leg_rot6d [B,T,8,6], got {tuple(leg_rot6d_norm.shape)}")
        else:
            raise ValueError(f"Unsupported leg_rot6d shape: {tuple(leg_rot6d_norm.shape)}")

        mean = self.normalizer.motion_mean.to(device=root_rot6d_norm.device, dtype=root_rot6d_norm.dtype)[:, 6:12]
        std = self.normalizer.motion_std.to(device=root_rot6d_norm.device, dtype=root_rot6d_norm.dtype)[:, 6:12].clamp_min(1e-8)
        id6 = torch.tensor(
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            device=root_rot6d_norm.device,
            dtype=root_rot6d_norm.dtype,
        ).view(1, 1, 1, 6)
        full_rot_norm = ((id6 - mean.unsqueeze(0).unsqueeze(0)) / std.unsqueeze(0).unsqueeze(0)).expand(B, T, 22, 6).clone()
        full_rot_norm[:, :, 0, :] = root_rot6d_norm
        full_rot_norm[:, :, LEG_JOINT_IDS_NO_ROOT, :] = leg_rot6d_norm
        return full_rot_norm

    def _resolve_contact_target(
        self,
        contact_ids: Optional[torch.Tensor],
        contact_probs: Optional[torch.Tensor],
        B: int,
        T: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        if contact_ids is not None:
            if contact_ids.shape != (B, T, CONTACT_POINTS):
                raise ValueError(f"Expected contact_ids {(B, T, CONTACT_POINTS)}, got {tuple(contact_ids.shape)}")
            return contact_ids.to(device=device, dtype=torch.long)
        if contact_probs is not None:
            if contact_probs.shape != (B, T, CONTACT_POINTS, CONTACT_CLASSES):
                raise ValueError(
                    f"Expected contact_probs {(B, T, CONTACT_POINTS, CONTACT_CLASSES)}, got {tuple(contact_probs.shape)}"
                )
            return contact_probs.to(device=device, dtype=torch.float32).argmax(dim=-1).long()
        return None

    def _contact_soft_logits_from_d18(self, d18: torch.Tensor) -> torch.Tensor:
        pos = d18[:, :, :22, 0:3]
        vel = d18[:, :, :22, 3:6]
        y0 = pos[:, :, :, 1].min(dim=2).values  # [B,T]
        foot_y = pos[:, :, CONTACT_JOINT_IDS, 1]  # [B,T,4]
        foot_speed = torch.linalg.norm(vel[:, :, CONTACT_JOINT_IDS, :], dim=-1)  # [B,T,4]

        contact_prob = torch.sigmoid((self.contact_y_th - (foot_y - y0.unsqueeze(-1))) / max(self.contact_tau_y, 1e-6))
        support_gate = torch.sigmoid((self.contact_v_th - foot_speed) / max(self.contact_tau_v, 1e-6))

        p2 = contact_prob * support_gate
        p1 = contact_prob * (1.0 - support_gate)
        p0 = 1.0 - contact_prob
        probs = torch.stack([p0, p1, p2], dim=-1).clamp_min(1e-8)
        probs = probs / probs.sum(dim=-1, keepdim=True)
        return probs.log()

    def _contact_hard_ids_from_d18(self, d18: torch.Tensor) -> torch.Tensor:
        pos = d18[:, :, :22, 0:3]
        vel = d18[:, :, :22, 3:6]
        y0 = pos[:, :, :, 1].min(dim=2).values  # [B,T]
        foot_y = pos[:, :, CONTACT_JOINT_IDS, 1]  # [B,T,4]
        foot_speed = torch.linalg.norm(vel[:, :, CONTACT_JOINT_IDS, :], dim=-1)  # [B,T,4]
        contact = (foot_y - y0.unsqueeze(-1)) < self.contact_y_th
        support = contact & (foot_speed < self.contact_v_th)
        out = torch.zeros_like(foot_speed, dtype=torch.long)
        out[contact] = 1
        out[support] = 2
        return out

    def forward(
        self,
        leg_rot6d: torch.Tensor,
        root_rot6d: torch.Tensor,
        contact_ids: Optional[torch.Tensor] = None,
        contact_probs: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict root position features shaped ``[B,T,3]``.

        ``leg_rot6d`` is normalized ``[B,T,8,6]`` or flattened ``[B,T,48]``;
        ``root_rot6d`` is normalized ``[B,T,6]``. Contacts are IDs ``[B,T,4]`` or
        probabilities ``[B,T,4,4]``. A true ``key_padding_mask[B,T]`` means valid.
        Outputs remain normalized when ``root_pos_is_normalized=True``.
        """
        leg_flat = self._flatten_leg_rot(leg_rot6d)
        B, T, _ = leg_flat.shape
        if root_rot6d.shape != (B, T, 6):
            raise ValueError(f"Expected root_rot6d {(B, T, 6)}, got {tuple(root_rot6d.shape)}")
        c_feat = self.contact_encoder(
            B=B,
            T=T,
            device=leg_flat.device,
            dtype=leg_flat.dtype,
            contact_ids=contact_ids,
            contact_probs=contact_probs,
        )
        x = torch.cat([leg_flat, root_rot6d.to(dtype=leg_flat.dtype), c_feat], dim=-1)
        h = self.backbone(x, key_padding_mask=key_padding_mask)
        return self.head(h)  # [B,T,3]

    def compute_loss(
        self,
        pred_root_pos: torch.Tensor,
        motion_gt: torch.Tensor,
        motion_gt_norm: Optional[torch.Tensor] = None,
        leg_rot6d: Optional[torch.Tensor] = None,
        root_rot6d: Optional[torch.Tensor] = None,
        contact_ids: Optional[torch.Tensor] = None,
        contact_probs: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        w_global_pos: float = 1.0,
        w_global_vel: float = 1.0,
        w_contact: float = 0.5,
        w_root_pos: float = 0.25,
    ):
        """Compute weighted reconstruction/contact loss for V1 predictions.

        ``motion_gt`` and ``motion_gt_norm`` are physical and normalized ``[B,T,22,C]``
        tensors. The normalized leg/root rotations rebuild a full rotation tensor; omitted
        upper-body joints use normalized identity rotations. Returns ``(total, metrics)``
        with scalar tensors for global position/velocity, root position, and contact terms.
        Contact class 3 is ignored and mask true denotes valid frames.
        """
        if motion_gt_norm is None:
            raise ValueError("motion_gt_norm is required for split_motion-based V1 loss.")
        if leg_rot6d is None:
            raise ValueError("leg_rot6d (normalized input) is required for split_motion-based V1 loss.")
        if root_rot6d is None:
            raise ValueError("root_rot6d (normalized input) is required for split_motion-based V1 loss.")

        if motion_gt_norm.shape != motion_gt.shape:
            raise ValueError(f"motion_gt_norm shape must match motion_gt: {tuple(motion_gt_norm.shape)} vs {tuple(motion_gt.shape)}")

        B, T = motion_gt.shape[0:2]
        motion_gt = motion_gt.to(device=pred_root_pos.device, dtype=pred_root_pos.dtype)
        motion_gt_norm = motion_gt_norm.to(device=pred_root_pos.device, dtype=pred_root_pos.dtype)
        root_pos_gt, _ = extract_root_targets_from_motion(motion_gt)
        root_pos_gt = root_pos_gt.to(device=pred_root_pos.device, dtype=pred_root_pos.dtype)
        pred_root_pos_phys = self._denormalize_root_pos(pred_root_pos)

        full_rot_norm = self._build_full_rot6d_norm(
            root_rot6d_norm=root_rot6d.to(device=pred_root_pos.device, dtype=pred_root_pos.dtype),
            leg_rot6d_norm=leg_rot6d.to(device=pred_root_pos.device, dtype=pred_root_pos.dtype),
            motion_gt_norm=motion_gt_norm,
        )
        rot6d_pred = self._denormalize_rot6d(full_rot_norm)
        d18_pred = split_motion(pred_root_pos_phys, rot6d_pred, self.smpl, 22)
        pred_posvel_norm = self._normalize_global_posvel(d18_pred[:, :, :22, 0:6])
        gt_posvel_norm = self._normalize_global_posvel(motion_gt[:, :, :22, 0:6])

        gp_pred = pred_posvel_norm[:, :, SUPERVISED_JOINT_IDS, 0:3].reshape(B, T, -1)
        gp_gt = gt_posvel_norm[:, :, SUPERVISED_JOINT_IDS, 0:3].reshape(B, T, -1)
        gv_pred = pred_posvel_norm[:, :, SUPERVISED_JOINT_IDS, 3:6].reshape(B, T, -1)
        gv_gt = gt_posvel_norm[:, :, SUPERVISED_JOINT_IDS, 3:6].reshape(B, T, -1)
        loss_gpos = masked_mse(gp_pred, gp_gt, key_padding_mask=key_padding_mask)
        loss_gvel = masked_mse(gv_pred, gv_gt, key_padding_mask=key_padding_mask)
        pred_root_pos_norm = pred_root_pos if self.root_pos_is_normalized else self._normalize_root_pos(pred_root_pos_phys)
        root_pos_gt_norm = motion_gt_norm[:, :, 0, 0:3]
        loss_root_pos = masked_mse(pred_root_pos_norm, root_pos_gt_norm, key_padding_mask=key_padding_mask)

        contact_target = self._resolve_contact_target(
            contact_ids=contact_ids,
            contact_probs=contact_probs,
            B=B,
            T=T,
            device=pred_root_pos.device,
        )
        if contact_target is None:
            loss_contact = pred_root_pos.new_zeros(())
            contact_acc = pred_root_pos.new_zeros(())
        else:
            if key_padding_mask is None:
                valid = torch.ones((B, T, CONTACT_POINTS), device=pred_root_pos.device, dtype=torch.bool)
            else:
                valid = key_padding_mask.bool().unsqueeze(-1).expand(B, T, CONTACT_POINTS)

            contact_target_3 = contact_target.clamp(min=0, max=CONTACT_MASK_ID)
            target_known = (contact_target_3 <= 2) & valid

            pred_logp = self._contact_soft_logits_from_d18(d18_pred)  # [B,T,4,3]
            nll = F.nll_loss(
                pred_logp.reshape(B * T * CONTACT_POINTS, 3),
                contact_target_3.clamp_max(2).reshape(B * T * CONTACT_POINTS),
                reduction="none",
            ).reshape(B, T, CONTACT_POINTS)
            denom = target_known.float().sum().clamp_min(1.0)
            loss_contact = (nll * target_known.float()).sum() / denom

            hard_pred = self._contact_hard_ids_from_d18(d18_pred)
            correct = ((hard_pred == contact_target_3.clamp_max(2)) & target_known).float().sum()
            contact_acc = correct / denom
            gt1 = (contact_target_3 == 1) & target_known
            gt2 = (contact_target_3 == 2) & target_known
            rec1_denom = gt1.float().sum().clamp_min(1.0)
            rec2_denom = gt2.float().sum().clamp_min(1.0)
            recall_c1 = (((hard_pred == 1) & gt1).float().sum() / rec1_denom)
            recall_c2 = (((hard_pred == 2) & gt2).float().sum() / rec2_denom)
            # If class is absent in this batch, report 0 to avoid noisy NaN-like behavior.
            recall_c1 = torch.where(gt1.any(), recall_c1, recall_c1.new_zeros(()))
            recall_c2 = torch.where(gt2.any(), recall_c2, recall_c2.new_zeros(()))

        total = (
            float(w_global_pos) * loss_gpos
            + float(w_global_vel) * loss_gvel
            + float(w_contact) * loss_contact
            + float(w_root_pos) * loss_root_pos
        )
        losses = {
            "d18_global_pos_mse": loss_gpos,
            "d18_global_vel_mse": loss_gvel,
            "foot_contact_loss": loss_contact,
            "foot_contact_acc": contact_acc,
            "foot_contact_recall_c1": recall_c1 if contact_target is not None else loss_contact.new_zeros(()),
            "foot_contact_recall_c2": recall_c2 if contact_target is not None else loss_contact.new_zeros(()),
            "root_pos_mse": loss_root_pos,
        }
        return total, losses

    def forward_with_loss(
        self,
        leg_rot6d: torch.Tensor,
        root_rot6d: torch.Tensor,
        motion_gt: torch.Tensor,
        motion_gt_norm: Optional[torch.Tensor] = None,
        contact_ids: Optional[torch.Tensor] = None,
        contact_probs: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        w_global_pos: float = 1.0,
        w_global_vel: float = 1.0,
        w_contact: float = 0.5,
        w_root_pos: float = 0.25,
    ):
        """Run :meth:`forward` and :meth:`compute_loss`, returning prediction and losses."""
        pred_root_pos = self.forward(
            leg_rot6d=leg_rot6d,
            root_rot6d=root_rot6d,
            contact_ids=contact_ids,
            contact_probs=contact_probs,
            key_padding_mask=key_padding_mask,
        )
        loss, losses = self.compute_loss(
            pred_root_pos=pred_root_pos,
            motion_gt=motion_gt,
            motion_gt_norm=motion_gt_norm,
            leg_rot6d=leg_rot6d,
            root_rot6d=root_rot6d,
            contact_ids=contact_ids,
            contact_probs=contact_probs,
            key_padding_mask=key_padding_mask,
            w_global_pos=w_global_pos,
            w_global_vel=w_global_vel,
            w_contact=w_contact,
            w_root_pos=w_root_pos,
        )
        return pred_root_pos, loss, losses


class RootMotionPredictorV2(nn.Module):
    """Predict normalized root velocity and rotation from leg motion and contact.

    The loss anchors frame 0 to ground truth, integrates forward-difference root velocity,
    reconstructs global 22-joint features through SMPL, and supervises root+leg global
    motion, root rotation, and geometric contact consistency.
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 1024,
        dropout: float = 0.1,
        contact_emb_dim: int = 16,
        project_rot6d: bool = False,
        root_delta_is_normalized: bool = True,
        contact_y_th: float = 0.2,
        contact_v_th: float = 0.05,
        contact_tau_y: float = 0.03,
        contact_tau_v: float = 0.03,
        smpl_model_path: str = "models/SMPLX_NEUTRAL.npz",
    ):
        super().__init__()
        self.project_rot6d = bool(project_rot6d)
        self.root_delta_is_normalized = bool(root_delta_is_normalized)
        self.contact_y_th = float(contact_y_th)
        self.contact_v_th = float(contact_v_th)
        self.contact_tau_y = float(contact_tau_y)
        self.contact_tau_v = float(contact_tau_v)

        self.contact_encoder = _ContactEncoder(emb_dim=contact_emb_dim, out_dim=d_model)
        self.normalizer = MotionNormalizer("human3d")
        self.global_normalizer = MotionNormalizer("global")
        self.smpl = SMPLJoint(smpl_model_path)

        in_dim = LEG_COUNT_NO_ROOT * 6 + d_model
        self.backbone = _TemporalBackbone(
            in_dim=in_dim,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            dropout=dropout,
        )
        self.delta_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 3),
        )
        self.rot_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 6),
        )

    @staticmethod
    def _flatten_leg_rot(leg_rot6d: torch.Tensor) -> torch.Tensor:
        return RootPosPredictorV1._flatten_leg_rot(leg_rot6d)

    @staticmethod
    def integrate_root_delta(root_delta: torch.Tensor, init_pos: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Convert per-frame displacement to position by cumulative sum."""
        if root_delta.dim() != 3 or root_delta.shape[-1] != 3:
            raise ValueError(f"Expected root_delta [B,T,3], got {tuple(root_delta.shape)}")
        pos = torch.cumsum(root_delta, dim=1)
        if init_pos is not None:
            if init_pos.shape != (root_delta.shape[0], 3):
                raise ValueError(f"Expected init_pos {(root_delta.shape[0], 3)}, got {tuple(init_pos.shape)}")
            pos = pos + init_pos[:, None, :]
        return pos

    @staticmethod
    def integrate_root_velocity(root_vel: torch.Tensor, init_pos: torch.Tensor) -> torch.Tensor:
        """Integrate velocity layout used by split_motion/nprocess_motion.

        nprocess_motion defines vel[t] = pos[t+1]-pos[t], with vel[T-1]=0.
        Here we reconstruct pos from vel with a frame-0 anchor.
        """
        if root_vel.dim() != 3 or root_vel.shape[-1] != 3:
            raise ValueError(f"Expected root_vel [B,T,3], got {tuple(root_vel.shape)}")
        if init_pos.shape != (root_vel.shape[0], 3):
            raise ValueError(f"Expected init_pos {(root_vel.shape[0], 3)}, got {tuple(init_pos.shape)}")
        B, T, _ = root_vel.shape
        out = torch.zeros((B, T, 3), device=root_vel.device, dtype=root_vel.dtype)
        out[:, 0] = init_pos
        if T > 1:
            out[:, 1:] = init_pos[:, None, :] + torch.cumsum(root_vel[:, :-1], dim=1)
        return out

    def _denormalize_root_vel(self, root_vel_norm: torch.Tensor) -> torch.Tensor:
        if not self.root_delta_is_normalized:
            return root_vel_norm
        mean = self.normalizer.motion_mean.to(device=root_vel_norm.device, dtype=root_vel_norm.dtype)[0, 3:6]
        std = self.normalizer.motion_std.to(device=root_vel_norm.device, dtype=root_vel_norm.dtype)[0, 3:6].clamp_min(1e-8)
        return root_vel_norm * std + mean

    def _denormalize_rot6d(self, rot6d_norm: torch.Tensor) -> torch.Tensor:
        if rot6d_norm.shape[-2:] != (22, 6):
            raise ValueError(f"Expected rot6d_norm [...,22,6], got {tuple(rot6d_norm.shape)}")
        mean = self.normalizer.motion_mean.to(device=rot6d_norm.device, dtype=rot6d_norm.dtype)[:, 6:12]
        std = self.normalizer.motion_std.to(device=rot6d_norm.device, dtype=rot6d_norm.dtype)[:, 6:12].clamp_min(1e-8)
        return rot6d_norm * std + mean

    def _normalize_d18(self, d18: torch.Tensor) -> torch.Tensor:
        if d18.shape[-2:] != (22, 18):
            raise ValueError(f"Expected d18 [...,22,18], got {tuple(d18.shape)}")
        mean = self.global_normalizer.motion_mean.to(device=d18.device, dtype=d18.dtype)
        std = self.global_normalizer.motion_std.to(device=d18.device, dtype=d18.dtype).clamp_min(1e-8)
        return (d18 - mean) / std

    def _normalize_global_posvel(self, posvel: torch.Tensor) -> torch.Tensor:
        if posvel.shape[-2:] != (22, 6):
            raise ValueError(f"Expected posvel [...,22,6], got {tuple(posvel.shape)}")
        mean = self.global_normalizer.motion_mean.to(device=posvel.device, dtype=posvel.dtype)[:, 0:6]
        std = self.global_normalizer.motion_std.to(device=posvel.device, dtype=posvel.dtype)[:, 0:6].clamp_min(1e-8)
        return (posvel - mean) / std

    def _build_full_rot6d_norm(
        self,
        root_rot6d_norm: torch.Tensor,
        leg_rot6d_norm: torch.Tensor,
        motion_gt_norm: torch.Tensor,
    ) -> torch.Tensor:
        B, T, _ = root_rot6d_norm.shape
        if motion_gt_norm.shape[:3] != (B, T, 22):
            raise ValueError(
                f"motion_gt_norm first dims must be {(B, T, 22)}, got {tuple(motion_gt_norm.shape[:3])}"
            )
        if leg_rot6d_norm.dim() == 3:
            if leg_rot6d_norm.shape[-1] != LEG_COUNT_NO_ROOT * 6:
                raise ValueError(f"Expected flattened leg_rot6d dim={LEG_COUNT_NO_ROOT * 6}, got {leg_rot6d_norm.shape[-1]}")
            leg_rot6d_norm = leg_rot6d_norm.view(B, T, LEG_COUNT_NO_ROOT, 6)
        elif leg_rot6d_norm.dim() == 4:
            if leg_rot6d_norm.shape[-2:] != (LEG_COUNT_NO_ROOT, 6):
                raise ValueError(f"Expected leg_rot6d [B,T,8,6], got {tuple(leg_rot6d_norm.shape)}")
        else:
            raise ValueError(f"Unsupported leg_rot6d shape: {tuple(leg_rot6d_norm.shape)}")

        mean = self.normalizer.motion_mean.to(device=root_rot6d_norm.device, dtype=root_rot6d_norm.dtype)[:, 6:12]
        std = self.normalizer.motion_std.to(device=root_rot6d_norm.device, dtype=root_rot6d_norm.dtype)[:, 6:12].clamp_min(1e-8)
        id6 = torch.tensor(
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            device=root_rot6d_norm.device,
            dtype=root_rot6d_norm.dtype,
        ).view(1, 1, 1, 6)
        full_rot_norm = ((id6 - mean.unsqueeze(0).unsqueeze(0)) / std.unsqueeze(0).unsqueeze(0)).expand(B, T, 22, 6).clone()
        full_rot_norm[:, :, 0, :] = root_rot6d_norm
        full_rot_norm[:, :, LEG_JOINT_IDS_NO_ROOT, :] = leg_rot6d_norm
        return full_rot_norm

    def _resolve_contact_target(
        self,
        contact_ids: Optional[torch.Tensor],
        contact_probs: Optional[torch.Tensor],
        B: int,
        T: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        if contact_ids is not None:
            if contact_ids.shape != (B, T, CONTACT_POINTS):
                raise ValueError(f"Expected contact_ids {(B, T, CONTACT_POINTS)}, got {tuple(contact_ids.shape)}")
            return contact_ids.to(device=device, dtype=torch.long)
        if contact_probs is not None:
            if contact_probs.shape != (B, T, CONTACT_POINTS, CONTACT_CLASSES):
                raise ValueError(
                    f"Expected contact_probs {(B, T, CONTACT_POINTS, CONTACT_CLASSES)}, got {tuple(contact_probs.shape)}"
                )
            return contact_probs.to(device=device, dtype=torch.float32).argmax(dim=-1).long()
        return None

    def _contact_soft_logits_from_d18(self, d18: torch.Tensor) -> torch.Tensor:
        pos = d18[:, :, :22, 0:3]
        vel = d18[:, :, :22, 3:6]
        y0 = pos[:, :, :, 1].min(dim=2).values  # [B,T]
        foot_y = pos[:, :, CONTACT_JOINT_IDS, 1]  # [B,T,4]
        foot_speed = torch.linalg.norm(vel[:, :, CONTACT_JOINT_IDS, :], dim=-1)  # [B,T,4]

        # Differentiable contact surrogate from geometric thresholds.
        contact_prob = torch.sigmoid((self.contact_y_th - (foot_y - y0.unsqueeze(-1))) / max(self.contact_tau_y, 1e-6))
        support_gate = torch.sigmoid((self.contact_v_th - foot_speed) / max(self.contact_tau_v, 1e-6))

        p2 = contact_prob * support_gate
        p1 = contact_prob * (1.0 - support_gate)
        p0 = 1.0 - contact_prob
        probs = torch.stack([p0, p1, p2], dim=-1).clamp_min(1e-8)
        probs = probs / probs.sum(dim=-1, keepdim=True)
        return probs.log()

    def _contact_hard_ids_from_d18(self, d18: torch.Tensor) -> torch.Tensor:
        pos = d18[:, :, :22, 0:3]
        vel = d18[:, :, :22, 3:6]
        y0 = pos[:, :, :, 1].min(dim=2).values  # [B,T]
        foot_y = pos[:, :, CONTACT_JOINT_IDS, 1]  # [B,T,4]
        foot_speed = torch.linalg.norm(vel[:, :, CONTACT_JOINT_IDS, :], dim=-1)  # [B,T,4]
        contact = (foot_y - y0.unsqueeze(-1)) < self.contact_y_th
        support = contact & (foot_speed < self.contact_v_th)
        out = torch.zeros_like(foot_speed, dtype=torch.long)
        out[contact] = 1
        out[support] = 2
        return out

    def forward(
        self,
        leg_rot6d: torch.Tensor,
        contact_ids: Optional[torch.Tensor] = None,
        contact_probs: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ):
        """Predict root velocity/rotation dictionaries for a padded motion batch.

        Args:
            leg_rot6d: Normalized ``[B,T,8,6]`` or flattened ``[B,T,48]`` tensor.
            contact_ids: Optional int64 ``[B,T,4]`` contact classes.
            contact_probs: Optional float ``[B,T,4,4]``; takes precedence over IDs.
            key_padding_mask: Optional bool ``[B,T]`` with true for valid frames.

        Returns:
            ``root_delta[B,T,3]`` (normalized root velocity by default),
            ``root_rot6d_norm[B,T,6]``, and ``root_rot6d[B,T,6]``. The latter is projected
            to valid rotation-6D only when ``project_rot6d=True``.
        """
        leg_flat = self._flatten_leg_rot(leg_rot6d)
        B, T, _ = leg_flat.shape
        c_feat = self.contact_encoder(
            B=B,
            T=T,
            device=leg_flat.device,
            dtype=leg_flat.dtype,
            contact_ids=contact_ids,
            contact_probs=contact_probs,
        )
        x = torch.cat([leg_flat, c_feat], dim=-1)
        h = self.backbone(x, key_padding_mask=key_padding_mask)
        root_delta = self.delta_head(h)
        root_rot6d_norm = self.rot_head(h)
        # For training with normalized 6D supervision, keep normalized prediction.
        # Optional projection is kept for inference-only usage.
        root_rot6d = _project_rot6d(root_rot6d_norm) if self.project_rot6d else root_rot6d_norm
        return {
            "root_delta": root_delta,      # [B,T,3]
            "root_rot6d": root_rot6d,      # [B,T,6]
            "root_rot6d_norm": root_rot6d_norm,
        }

    def compute_loss(
        self,
        pred: dict,
        motion_gt: torch.Tensor,
        motion_gt_norm: Optional[torch.Tensor] = None,
        leg_rot6d: Optional[torch.Tensor] = None,
        contact_ids: Optional[torch.Tensor] = None,
        contact_probs: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        w_global_pos: float = 1.0,
        w_global_vel: float = 1.0,
        w_contact: float = 0.5,
        w_rot6d: float = 0.25,
    ):
        """Compute V2 SMPL reconstruction, rotation, and contact losses.

        Physical and normalized ground truth are ``[B,T,22,C]``. The root trajectory is
        anchored at ground-truth frame 0; class-3 contacts are ignored. Returns scalar total
        loss and a dictionary of scalar component/accuracy tensors.
        """
        if "root_delta" not in pred:
            raise ValueError("pred must contain 'root_delta'.")
        if leg_rot6d is None:
            raise ValueError("leg_rot6d (normalized input) is required to build full-body rot for split_motion loss.")
        if motion_gt_norm is None:
            raise ValueError("motion_gt_norm is required for normalized->denormalized reconstruction path.")

        root_delta_pred = pred["root_delta"]
        root_rot_pred_norm = pred.get("root_rot6d_norm", pred.get("root_rot6d", None))
        if root_rot_pred_norm is None:
            raise ValueError("pred must contain 'root_rot6d_norm' or 'root_rot6d'.")

        if motion_gt_norm.shape != motion_gt.shape:
            raise ValueError(
                f"motion_gt_norm shape must match motion_gt: {tuple(motion_gt_norm.shape)} vs {tuple(motion_gt.shape)}"
            )
        B, T = motion_gt.shape[0:2]

        root_pos_gt, _ = extract_root_targets_from_motion(motion_gt)
        root_pos_gt = root_pos_gt.to(device=root_delta_pred.device, dtype=root_delta_pred.dtype)
        motion_gt_norm = motion_gt_norm.to(device=root_delta_pred.device, dtype=root_delta_pred.dtype)
        motion_gt = motion_gt.to(device=root_delta_pred.device, dtype=root_delta_pred.dtype)

        _, root_rot_gt_norm = extract_root_targets_from_motion(motion_gt_norm)
        root_rot_gt_norm = root_rot_gt_norm.to(
            device=root_rot_pred_norm.device,
            dtype=root_rot_pred_norm.dtype,
        )
        loss_rot = masked_mse(root_rot_pred_norm, root_rot_gt_norm, key_padding_mask=key_padding_mask)

        root_vel_pred = self._denormalize_root_vel(root_delta_pred)
        trans_pred = self.integrate_root_velocity(root_vel_pred, init_pos=root_pos_gt[:, 0, :])

        full_rot_norm = self._build_full_rot6d_norm(
            root_rot6d_norm=root_rot_pred_norm,
            leg_rot6d_norm=leg_rot6d.to(device=root_delta_pred.device, dtype=root_delta_pred.dtype),
            motion_gt_norm=motion_gt_norm,
        )
        rot6d_pred = self._denormalize_rot6d(full_rot_norm)
        d18_pred = split_motion(trans_pred, rot6d_pred, self.smpl, 22)
        pred_posvel_norm = self._normalize_global_posvel(d18_pred[:, :, :22, 0:6])
        gt_posvel_norm = self._normalize_global_posvel(motion_gt[:, :, :22, 0:6])

        gp_pred = pred_posvel_norm[:, :, SUPERVISED_JOINT_IDS, 0:3].reshape(B, T, -1)
        gp_gt = gt_posvel_norm[:, :, SUPERVISED_JOINT_IDS, 0:3].reshape(B, T, -1)
        gv_pred = pred_posvel_norm[:, :, SUPERVISED_JOINT_IDS, 3:6].reshape(B, T, -1)
        gv_gt = gt_posvel_norm[:, :, SUPERVISED_JOINT_IDS, 3:6].reshape(B, T, -1)
        loss_gpos = masked_mse(gp_pred, gp_gt, key_padding_mask=key_padding_mask)
        loss_gvel = masked_mse(gv_pred, gv_gt, key_padding_mask=key_padding_mask)

        contact_target = self._resolve_contact_target(
            contact_ids=contact_ids,
            contact_probs=contact_probs,
            B=B,
            T=T,
            device=root_delta_pred.device,
        )
        if contact_target is None:
            loss_contact = root_delta_pred.new_zeros(())
            contact_acc = root_delta_pred.new_zeros(())
        else:
            if key_padding_mask is None:
                valid = torch.ones((B, T, CONTACT_POINTS), device=root_delta_pred.device, dtype=torch.bool)
            else:
                valid = key_padding_mask.bool().unsqueeze(-1).expand(B, T, CONTACT_POINTS)

            contact_target_3 = contact_target.clamp(min=0, max=CONTACT_MASK_ID)
            target_known = (contact_target_3 <= 2) & valid

            pred_logp = self._contact_soft_logits_from_d18(d18_pred)  # [B,T,4,3]
            nll = F.nll_loss(
                pred_logp.reshape(B * T * CONTACT_POINTS, 3),
                contact_target_3.clamp_max(2).reshape(B * T * CONTACT_POINTS),
                reduction="none",
            ).reshape(B, T, CONTACT_POINTS)
            denom = target_known.float().sum().clamp_min(1.0)
            loss_contact = (nll * target_known.float()).sum() / denom

            hard_pred = self._contact_hard_ids_from_d18(d18_pred)
            correct = ((hard_pred == contact_target_3.clamp_max(2)) & target_known).float().sum()
            contact_acc = correct / denom
            gt1 = (contact_target_3 == 1) & target_known
            gt2 = (contact_target_3 == 2) & target_known
            rec1_denom = gt1.float().sum().clamp_min(1.0)
            rec2_denom = gt2.float().sum().clamp_min(1.0)
            recall_c1 = (((hard_pred == 1) & gt1).float().sum() / rec1_denom)
            recall_c2 = (((hard_pred == 2) & gt2).float().sum() / rec2_denom)
            recall_c1 = torch.where(gt1.any(), recall_c1, recall_c1.new_zeros(()))
            recall_c2 = torch.where(gt2.any(), recall_c2, recall_c2.new_zeros(()))

        total = (
            float(w_global_pos) * loss_gpos
            + float(w_global_vel) * loss_gvel
            + float(w_contact) * loss_contact
            + float(w_rot6d) * loss_rot
        )
        losses = {
            "d18_global_pos_mse": loss_gpos,
            "d18_global_vel_mse": loss_gvel,
            "foot_contact_loss": loss_contact,
            "foot_contact_acc": contact_acc,
            "foot_contact_recall_c1": recall_c1 if contact_target is not None else loss_contact.new_zeros(()),
            "foot_contact_recall_c2": recall_c2 if contact_target is not None else loss_contact.new_zeros(()),
            "root_rot6d_mse": loss_rot,
        }
        return total, losses

    def forward_with_loss(
        self,
        leg_rot6d: torch.Tensor,
        motion_gt: torch.Tensor,
        motion_gt_norm: torch.Tensor,
        contact_ids: Optional[torch.Tensor] = None,
        contact_probs: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        w_global_pos: float = 1.0,
        w_global_vel: float = 1.0,
        w_contact: float = 0.5,
        w_rot6d: float = 0.25,
    ):
        """Run V2 prediction and loss, returning ``(pred_dict, total, metrics)``."""
        pred = self.forward(
            leg_rot6d=leg_rot6d,
            contact_ids=contact_ids,
            contact_probs=contact_probs,
            key_padding_mask=key_padding_mask,
        )
        loss, losses = self.compute_loss(
            pred=pred,
            motion_gt=motion_gt,
            motion_gt_norm=motion_gt_norm,
            leg_rot6d=leg_rot6d,
            contact_ids=contact_ids,
            contact_probs=contact_probs,
            key_padding_mask=key_padding_mask,
            w_global_pos=w_global_pos,
            w_global_vel=w_global_vel,
            w_contact=w_contact,
            w_rot6d=w_rot6d,
        )
        return pred, loss, losses


class RootMotionPredictorV3(nn.Module):
    """Predict root velocity from normalized leg, spine, and root rotations.

    Inputs use eight leg joints, five spine joints, and root heading/root rotation context.
    The implemented V3 loss supervises the predicted translation using ground-truth
    root-relative foot offsets, with higher weights on soft support frames; it does not run
    predicted rotations through FK. Optional acceleration regularization limits root drift.
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 1024,
        dropout: float = 0.1,
        root_vel_is_normalized: bool = True,
        include_root_rot6d_input: bool = True,
        contact_y_th: float = 0.2,
        contact_v_th: float = 0.05,
        contact_tau_y: float = 0.03,
        contact_tau_v: float = 0.03,
        foot_loss_floor: float = 0.1,
        foot_joint_ids: Optional[Tuple[int, ...]] = None,
        smpl_model_path: str = "models/SMPLX_NEUTRAL.npz",
    ):
        super().__init__()
        self.root_vel_is_normalized = bool(root_vel_is_normalized)
        self.include_root_rot6d_input = bool(include_root_rot6d_input)
        self.contact_y_th = float(contact_y_th)
        self.contact_v_th = float(contact_v_th)
        self.contact_tau_y = float(contact_tau_y)
        self.contact_tau_v = float(contact_tau_v)
        self.foot_loss_floor = float(max(0.0, min(1.0, foot_loss_floor)))
        self.foot_joint_ids = tuple(int(joint_id) for joint_id in (foot_joint_ids or tuple(CONTACT_JOINT_IDS)))

        self.normalizer = MotionNormalizer("human3d")
        self.global_normalizer = MotionNormalizer("global")
        self.smpl = SMPLJoint(smpl_model_path)

        in_dim = (LEG_COUNT_NO_ROOT * 6) + (SPINE_COUNT * 6) + 2
        if self.include_root_rot6d_input:
            in_dim += 6

        self.backbone = _TemporalBackbone(
            in_dim=in_dim,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            dropout=dropout,
        )
        self.vel_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 3),
        )

    @staticmethod
    def extract_inputs_from_motion_norm(motion_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract normalized spine ``[B,T,5,6]``, leg ``[B,T,8,6]``, and root ``[B,T,6]``."""
        if motion_norm.dim() != 4:
            raise ValueError(f"Expected motion_norm [B,T,J,C], got {tuple(motion_norm.shape)}")
        if motion_norm.shape[2] < 22 or motion_norm.shape[3] < 12:
            raise ValueError(f"Expected motion_norm with J>=22 and C>=12, got {tuple(motion_norm.shape)}")
        spine_rot6d = motion_norm[:, :, SPINE_JOINT_IDS, 6:12].contiguous()
        leg_rot6d = motion_norm[:, :, LEG_JOINT_IDS_NO_ROOT, 6:12].contiguous()
        root_rot6d = motion_norm[:, :, 0, 6:12].contiguous()
        return spine_rot6d, leg_rot6d, root_rot6d

    @staticmethod
    def _flatten_spine_rot(spine_rot6d: torch.Tensor) -> torch.Tensor:
        if spine_rot6d.dim() == 3:
            if spine_rot6d.shape[-1] != SPINE_COUNT * 6:
                raise ValueError(f"Expected flattened spine_rot6d dim={SPINE_COUNT * 6}, got {spine_rot6d.shape[-1]}")
            return spine_rot6d
        if spine_rot6d.dim() == 4 and spine_rot6d.shape[-2:] == (SPINE_COUNT, 6):
            return spine_rot6d.reshape(spine_rot6d.shape[0], spine_rot6d.shape[1], SPINE_COUNT * 6)
        raise ValueError(f"Unsupported spine_rot6d shape: {tuple(spine_rot6d.shape)}")

    @staticmethod
    def _flatten_leg_rot(leg_rot6d: torch.Tensor) -> torch.Tensor:
        return RootPosPredictorV1._flatten_leg_rot(leg_rot6d)

    @staticmethod
    def integrate_root_velocity(root_vel: torch.Tensor, init_pos: torch.Tensor) -> torch.Tensor:
        return RootMotionPredictorV2.integrate_root_velocity(root_vel, init_pos)

    def _denormalize_root_vel(self, root_vel_norm: torch.Tensor) -> torch.Tensor:
        if not self.root_vel_is_normalized:
            return root_vel_norm
        mean = self.normalizer.motion_mean.to(device=root_vel_norm.device, dtype=root_vel_norm.dtype)[0, 3:6]
        std = self.normalizer.motion_std.to(device=root_vel_norm.device, dtype=root_vel_norm.dtype)[0, 3:6].clamp_min(1e-8)
        return root_vel_norm * std + mean

    def _denormalize_root_rot6d(self, root_rot6d_norm: torch.Tensor) -> torch.Tensor:
        mean = self.normalizer.motion_mean.to(device=root_rot6d_norm.device, dtype=root_rot6d_norm.dtype)[0, 6:12]
        std = self.normalizer.motion_std.to(device=root_rot6d_norm.device, dtype=root_rot6d_norm.dtype)[0, 6:12].clamp_min(1e-8)
        return root_rot6d_norm * std + mean

    def _denormalize_rot6d(self, rot6d_norm: torch.Tensor) -> torch.Tensor:
        if rot6d_norm.shape[-2:] != (22, 6):
            raise ValueError(f"Expected rot6d_norm [...,22,6], got {tuple(rot6d_norm.shape)}")
        mean = self.normalizer.motion_mean.to(device=rot6d_norm.device, dtype=rot6d_norm.dtype)[:, 6:12]
        std = self.normalizer.motion_std.to(device=rot6d_norm.device, dtype=rot6d_norm.dtype)[:, 6:12].clamp_min(1e-8)
        return rot6d_norm * std + mean

    def _normalize_global_posvel(self, posvel: torch.Tensor) -> torch.Tensor:
        if posvel.shape[-2:] != (22, 6):
            raise ValueError(f"Expected posvel [...,22,6], got {tuple(posvel.shape)}")
        mean = self.global_normalizer.motion_mean.to(device=posvel.device, dtype=posvel.dtype)[:, 0:6]
        std = self.global_normalizer.motion_std.to(device=posvel.device, dtype=posvel.dtype)[:, 0:6].clamp_min(1e-8)
        return (posvel - mean) / std

    def _build_full_rot6d_norm(
        self,
        root_rot6d_norm: torch.Tensor,
        spine_rot6d_norm: torch.Tensor,
        leg_rot6d_norm: torch.Tensor,
        motion_gt_norm: torch.Tensor,
    ) -> torch.Tensor:
        B, T, _ = root_rot6d_norm.shape
        if motion_gt_norm.shape[:3] != (B, T, 22):
            raise ValueError(
                f"motion_gt_norm first dims must be {(B, T, 22)}, got {tuple(motion_gt_norm.shape[:3])}"
            )
        if spine_rot6d_norm.dim() == 3:
            if spine_rot6d_norm.shape[-1] != SPINE_COUNT * 6:
                raise ValueError(f"Expected flattened spine_rot6d dim={SPINE_COUNT * 6}, got {spine_rot6d_norm.shape[-1]}")
            spine_rot6d_norm = spine_rot6d_norm.view(B, T, SPINE_COUNT, 6)
        elif spine_rot6d_norm.dim() == 4:
            if spine_rot6d_norm.shape[-2:] != (SPINE_COUNT, 6):
                raise ValueError(f"Expected spine_rot6d [B,T,{SPINE_COUNT},6], got {tuple(spine_rot6d_norm.shape)}")
        else:
            raise ValueError(f"Unsupported spine_rot6d shape: {tuple(spine_rot6d_norm.shape)}")

        if leg_rot6d_norm.dim() == 3:
            if leg_rot6d_norm.shape[-1] != LEG_COUNT_NO_ROOT * 6:
                raise ValueError(f"Expected flattened leg_rot6d dim={LEG_COUNT_NO_ROOT * 6}, got {leg_rot6d_norm.shape[-1]}")
            leg_rot6d_norm = leg_rot6d_norm.view(B, T, LEG_COUNT_NO_ROOT, 6)
        elif leg_rot6d_norm.dim() == 4:
            if leg_rot6d_norm.shape[-2:] != (LEG_COUNT_NO_ROOT, 6):
                raise ValueError(f"Expected leg_rot6d [B,T,{LEG_COUNT_NO_ROOT},6], got {tuple(leg_rot6d_norm.shape)}")
        else:
            raise ValueError(f"Unsupported leg_rot6d shape: {tuple(leg_rot6d_norm.shape)}")

        full_rot_norm = motion_gt_norm[:, :, :22, 6:12].clone()
        full_rot_norm[:, :, 0, :] = root_rot6d_norm
        full_rot_norm[:, :, SPINE_JOINT_IDS, :] = spine_rot6d_norm
        full_rot_norm[:, :, LEG_JOINT_IDS_NO_ROOT, :] = leg_rot6d_norm
        return full_rot_norm

    def _support_weights_from_posvel(self, posvel: torch.Tensor) -> torch.Tensor:
        if posvel.shape[-2:] != (22, 6):
            raise ValueError(f"Expected posvel [...,22,6], got {tuple(posvel.shape)}")
        pos = posvel[:, :, :, 0:3]
        vel = posvel[:, :, :, 3:6]
        floor_y = pos[:, :, :, 1].min(dim=2).values
        foot_y = pos[:, :, self.foot_joint_ids, 1]
        foot_speed = torch.linalg.norm(vel[:, :, self.foot_joint_ids, :], dim=-1)
        contact_prob = torch.sigmoid((self.contact_y_th - (foot_y - floor_y.unsqueeze(-1))) / max(self.contact_tau_y, 1e-6))
        support_prob = torch.sigmoid((self.contact_v_th - foot_speed) / max(self.contact_tau_v, 1e-6))
        soft_support = contact_prob * support_prob
        return self.foot_loss_floor + (1.0 - self.foot_loss_floor) * soft_support

    def forward(
        self,
        leg_rot6d: torch.Tensor,
        spine_rot6d: torch.Tensor,
        root_rot6d: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        init_root_pos: Optional[torch.Tensor] = None,
    ):
        """Predict physical and normalized root velocity.

        Args:
            leg_rot6d: Normalized ``[B,T,8,6]`` or ``[B,T,48]`` tensor.
            spine_rot6d: Normalized ``[B,T,5,6]`` or ``[B,T,30]`` tensor.
            root_rot6d: Normalized ``[B,T,6]`` tensor used for heading and optionally as
                direct context.
            key_padding_mask: Optional bool ``[B,T]`` with true for valid frames.
            init_root_pos: Optional physical frame-0 anchor ``[B,3]``.

        Returns:
            A dictionary containing ``root_vel_norm[B,T,3]``, physical
            ``root_vel[B,T,3]``, and ``root_heading_trig[B,T,2]`` in ``[sin,cos]`` order;
            ``root_pos[B,T,3]`` is included when an anchor is supplied.
        """
        leg_flat = self._flatten_leg_rot(leg_rot6d)
        spine_flat = self._flatten_spine_rot(spine_rot6d)
        if root_rot6d.dim() != 3 or root_rot6d.shape[-1] != 6:
            raise ValueError(f"Expected root_rot6d [B,T,6], got {tuple(root_rot6d.shape)}")
        root_rot_raw = self._denormalize_root_rot6d(root_rot6d)
        heading_feat = _yaw_trig_features_from_rot6d(root_rot_raw)

        input_parts = [leg_flat, spine_flat, heading_feat]
        if self.include_root_rot6d_input:
            input_parts.append(root_rot6d)
        x = torch.cat(input_parts, dim=-1)
        h = self.backbone(x, key_padding_mask=key_padding_mask)
        root_vel_norm = self.vel_head(h)
        root_vel = self._denormalize_root_vel(root_vel_norm)
        out = {
            "root_vel_norm": root_vel_norm,
            "root_vel": root_vel,
            "root_heading_trig": heading_feat,
        }
        if init_root_pos is not None:
            out["root_pos"] = self.integrate_root_velocity(root_vel, init_root_pos)
        return out

    def compute_loss(
        self,
        pred: dict,
        motion_gt: torch.Tensor,
        motion_gt_norm: torch.Tensor,
        leg_rot6d: torch.Tensor,
        spine_rot6d: torch.Tensor,
        root_rot6d: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        w_root_pos: float = 1.0,
        w_root_vel: float = 1.0,
        w_foot_pos: float = 1.0,
        w_foot_vel: float = 1.0,
        w_smooth: float = 0.0,
    ):
        """Compute the implemented V3 translation-surrogate objective.

        Root position/velocity errors are evaluated in globally normalized feature space.
        Foot predictions reuse ground-truth root-relative foot position/velocity and replace
        only root translation/velocity, so foot terms are support-weighted translation
        errors rather than FK consistency from the supplied rotations. ``motion_gt_norm``
        and the three rotation arguments are currently interface-compatible inputs and do
        not change the returned loss. Returns ``(total, metrics)`` of scalar tensors.
        """
        root_vel_pred_norm = pred.get("root_vel_norm", None)
        if root_vel_pred_norm is None:
            raise ValueError("pred must contain 'root_vel_norm'.")

        root_vel_pred = pred.get("root_vel", None)
        if root_vel_pred is None:
            root_vel_pred = self._denormalize_root_vel(root_vel_pred_norm)

        motion_gt = motion_gt.to(device=root_vel_pred.device, dtype=root_vel_pred.dtype)
        motion_gt_norm = motion_gt_norm.to(device=root_vel_pred.device, dtype=root_vel_pred.dtype)
        root_pos_gt, root_vel_gt, _ = extract_root_motion_targets_from_motion(motion_gt)
        root_pos_pred = self.integrate_root_velocity(root_vel_pred, init_pos=root_pos_gt[:, 0, :])
        gt_posvel = motion_gt[:, :, :22, 0:6]
        pred_posvel = gt_posvel.clone()
        pred_posvel[:, :, 0, 0:3] = root_pos_pred
        pred_posvel[:, :, 0, 3:6] = root_vel_pred

        foot_pos_rel_gt = gt_posvel[:, :, self.foot_joint_ids, 0:3] - root_pos_gt[:, :, None, :]
        foot_vel_rel_gt = gt_posvel[:, :, self.foot_joint_ids, 3:6] - root_vel_gt[:, :, None, :]
        pred_posvel[:, :, self.foot_joint_ids, 0:3] = root_pos_pred[:, :, None, :] + foot_pos_rel_gt
        pred_posvel[:, :, self.foot_joint_ids, 3:6] = root_vel_pred[:, :, None, :] + foot_vel_rel_gt

        pred_posvel_norm = self._normalize_global_posvel(pred_posvel)
        gt_posvel_norm = self._normalize_global_posvel(gt_posvel)

        loss_root_pos = masked_mse(
            pred_posvel_norm[:, :, 0, 0:3],
            gt_posvel_norm[:, :, 0, 0:3],
            key_padding_mask=key_padding_mask,
        )
        loss_root_vel = masked_mse(
            pred_posvel_norm[:, :, 0, 3:6],
            gt_posvel_norm[:, :, 0, 3:6],
            key_padding_mask=key_padding_mask,
        )

        support_weights = self._support_weights_from_posvel(motion_gt[:, :, :22, 0:6])
        foot_pos_pred = pred_posvel_norm[:, :, self.foot_joint_ids, 0:3]
        foot_pos_gt = gt_posvel_norm[:, :, self.foot_joint_ids, 0:3]
        foot_vel_pred = pred_posvel_norm[:, :, self.foot_joint_ids, 3:6]
        foot_vel_gt = gt_posvel_norm[:, :, self.foot_joint_ids, 3:6]
        loss_foot_pos = masked_weighted_mse(
            foot_pos_pred,
            foot_pos_gt,
            weights=support_weights,
            key_padding_mask=key_padding_mask,
        )
        loss_foot_vel = masked_weighted_mse(
            foot_vel_pred,
            foot_vel_gt,
            weights=support_weights,
            key_padding_mask=key_padding_mask,
        )

        if root_vel_pred.shape[1] <= 1 or float(w_smooth) == 0.0:
            loss_smooth = root_vel_pred.new_zeros(())
        else:
            root_acc = root_vel_pred[:, 1:] - root_vel_pred[:, :-1]
            if key_padding_mask is None:
                acc_mask = None
            else:
                acc_mask = key_padding_mask[:, 1:] & key_padding_mask[:, :-1]
            loss_smooth = masked_mse(root_acc, torch.zeros_like(root_acc), key_padding_mask=acc_mask)

        total = (
            float(w_root_pos) * loss_root_pos
            + float(w_root_vel) * loss_root_vel
            + float(w_foot_pos) * loss_foot_pos
            + float(w_foot_vel) * loss_foot_vel
            + float(w_smooth) * loss_smooth
        )
        losses = {
            "root_pos_mse": loss_root_pos,
            "root_vel_mse": loss_root_vel,
            "foot_pos_mse": loss_foot_pos,
            "foot_vel_mse": loss_foot_vel,
            "root_smoothness": loss_smooth,
            "foot_support_weight_mean": support_weights.mean(),
        }
        return total, losses

    def forward_with_loss(
        self,
        leg_rot6d: torch.Tensor,
        spine_rot6d: torch.Tensor,
        root_rot6d: torch.Tensor,
        motion_gt: torch.Tensor,
        motion_gt_norm: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        w_root_pos: float = 1.0,
        w_root_vel: float = 1.0,
        w_foot_pos: float = 1.0,
        w_foot_vel: float = 1.0,
        w_smooth: float = 0.0,
    ):
        """Run V3 prediction with a ground-truth frame-0 anchor and compute its loss."""
        root_pos_gt, _, _ = extract_root_motion_targets_from_motion(motion_gt)
        pred = self.forward(
            leg_rot6d=leg_rot6d,
            spine_rot6d=spine_rot6d,
            root_rot6d=root_rot6d,
            key_padding_mask=key_padding_mask,
            init_root_pos=root_pos_gt[:, 0, :].to(device=motion_gt.device, dtype=motion_gt.dtype),
        )
        loss, losses = self.compute_loss(
            pred=pred,
            motion_gt=motion_gt,
            motion_gt_norm=motion_gt_norm,
            leg_rot6d=leg_rot6d,
            spine_rot6d=spine_rot6d,
            root_rot6d=root_rot6d,
            key_padding_mask=key_padding_mask,
            w_root_pos=w_root_pos,
            w_root_vel=w_root_vel,
            w_foot_pos=w_foot_pos,
            w_foot_vel=w_foot_vel,
            w_smooth=w_smooth,
        )
        return pred, loss, losses


class RootMotionPredictorV4(RootMotionPredictorV3):
    """Predict a frame-0-relative root trajectory from normalized rotations.

    V4 derives forward-difference velocity from the predicted trajectory and, unlike V3,
    rebuilds full rotations and runs SMPL FK for root/foot position and velocity losses.
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 1024,
        dropout: float = 0.1,
        include_root_rot6d_input: bool = True,
        contact_y_th: float = 0.2,
        contact_v_th: float = 0.05,
        contact_tau_y: float = 0.03,
        contact_tau_v: float = 0.03,
        foot_loss_floor: float = 0.1,
        foot_joint_ids: Optional[Tuple[int, ...]] = None,
        smpl_model_path: str = "models/SMPLX_NEUTRAL.npz",
    ):
        super().__init__(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            dropout=dropout,
            root_vel_is_normalized=False,
            include_root_rot6d_input=include_root_rot6d_input,
            contact_y_th=contact_y_th,
            contact_v_th=contact_v_th,
            contact_tau_y=contact_tau_y,
            contact_tau_v=contact_tau_v,
            foot_loss_floor=foot_loss_floor,
            foot_joint_ids=foot_joint_ids,
            smpl_model_path=smpl_model_path,
        )
        self.vel_head = None
        self.pos_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 3),
        )

    @staticmethod
    def build_root_velocity_from_position(root_pos: torch.Tensor) -> torch.Tensor:
        return build_root_velocity_from_position(root_pos)

    def forward(
        self,
        leg_rot6d: torch.Tensor,
        spine_rot6d: torch.Tensor,
        root_rot6d: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        init_root_pos: Optional[torch.Tensor] = None,
    ):
        """Predict relative and optionally absolute root trajectory.

        Inputs and valid-mask semantics match V3. Always returns
        ``root_pos_rel[B,T,3]`` anchored to exact zero at frame 0 and
        ``root_heading_trig[B,T,2]``. If ``init_root_pos[B,3]`` is supplied, also returns
        physical ``root_pos[B,T,3]`` and forward-difference ``root_vel[B,T,3]`` whose final
        frame is zero.
        """
        leg_flat = self._flatten_leg_rot(leg_rot6d)
        spine_flat = self._flatten_spine_rot(spine_rot6d)
        if root_rot6d.dim() != 3 or root_rot6d.shape[-1] != 6:
            raise ValueError(f"Expected root_rot6d [B,T,6], got {tuple(root_rot6d.shape)}")
        root_rot_raw = self._denormalize_root_rot6d(root_rot6d)
        heading_feat = _yaw_trig_features_from_rot6d(root_rot_raw)

        input_parts = [leg_flat, spine_flat, heading_feat]
        if self.include_root_rot6d_input:
            input_parts.append(root_rot6d)
        x = torch.cat(input_parts, dim=-1)
        h = self.backbone(x, key_padding_mask=key_padding_mask)

        root_pos_rel = self.pos_head(h)
        root_pos_rel = root_pos_rel - root_pos_rel[:, :1, :]
        out = {
            "root_pos_rel": root_pos_rel,
            "root_heading_trig": heading_feat,
        }
        if init_root_pos is not None:
            root_pos = init_root_pos[:, None, :] + root_pos_rel
            out["root_pos"] = root_pos
            out["root_vel"] = self.build_root_velocity_from_position(root_pos)
        return out

    def compute_loss(
        self,
        pred: dict,
        motion_gt: torch.Tensor,
        motion_gt_norm: torch.Tensor,
        leg_rot6d: torch.Tensor,
        spine_rot6d: torch.Tensor,
        root_rot6d: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        w_root_pos: float = 1.0,
        w_root_vel: float = 1.0,
        w_foot_pos: float = 1.0,
        w_foot_vel: float = 1.0,
        w_smooth: float = 0.0,
    ):
        """Compute V4 FK-derived root/foot motion and smoothness losses.

        ``pred`` must contain physical ``root_pos[B,T,3]``. Normalized input rotations and
        untouched ground-truth joints form a full rotation tensor for SMPL reconstruction.
        Returns ``(total, metrics)`` with scalar normalized-space losses; mask true denotes
        valid frames.
        """
        root_pos_pred = pred.get("root_pos", None)
        if root_pos_pred is None:
            raise ValueError("pred must contain 'root_pos'.")

        root_vel_pred = pred.get("root_vel", None)
        if root_vel_pred is None:
            root_vel_pred = self.build_root_velocity_from_position(root_pos_pred)

        motion_gt = motion_gt.to(device=root_pos_pred.device, dtype=root_pos_pred.dtype)
        motion_gt_norm = motion_gt_norm.to(device=root_pos_pred.device, dtype=root_pos_pred.dtype)
        B, T = motion_gt.shape[0:2]

        full_rot_norm = self._build_full_rot6d_norm(
            root_rot6d_norm=root_rot6d.to(device=root_pos_pred.device, dtype=root_pos_pred.dtype),
            spine_rot6d_norm=spine_rot6d.to(device=root_pos_pred.device, dtype=root_pos_pred.dtype),
            leg_rot6d_norm=leg_rot6d.to(device=root_pos_pred.device, dtype=root_pos_pred.dtype),
            motion_gt_norm=motion_gt_norm,
        )
        rot6d_pred = self._denormalize_rot6d(full_rot_norm)
        d18_pred = split_motion(root_pos_pred, rot6d_pred, self.smpl, 22)

        pred_posvel_norm = self._normalize_global_posvel(d18_pred[:, :, :22, 0:6])
        gt_posvel_norm = self._normalize_global_posvel(motion_gt[:, :, :22, 0:6])

        loss_root_pos = masked_mse(
            pred_posvel_norm[:, :, 0, 0:3],
            gt_posvel_norm[:, :, 0, 0:3],
            key_padding_mask=key_padding_mask,
        )
        loss_root_vel = masked_mse(
            pred_posvel_norm[:, :, 0, 3:6],
            gt_posvel_norm[:, :, 0, 3:6],
            key_padding_mask=key_padding_mask,
        )

        support_weights = self._support_weights_from_posvel(motion_gt[:, :, :22, 0:6])
        foot_pos_pred = pred_posvel_norm[:, :, self.foot_joint_ids, 0:3]
        foot_pos_gt = gt_posvel_norm[:, :, self.foot_joint_ids, 0:3]
        foot_vel_pred = pred_posvel_norm[:, :, self.foot_joint_ids, 3:6]
        foot_vel_gt = gt_posvel_norm[:, :, self.foot_joint_ids, 3:6]
        loss_foot_pos = masked_weighted_mse(
            foot_pos_pred,
            foot_pos_gt,
            weights=support_weights,
            key_padding_mask=key_padding_mask,
        )
        loss_foot_vel = masked_weighted_mse(
            foot_vel_pred,
            foot_vel_gt,
            weights=support_weights,
            key_padding_mask=key_padding_mask,
        )

        if root_vel_pred.shape[1] <= 1 or float(w_smooth) == 0.0:
            loss_smooth = root_vel_pred.new_zeros(())
        else:
            root_acc = root_vel_pred[:, 1:] - root_vel_pred[:, :-1]
            if key_padding_mask is None:
                acc_mask = None
            else:
                acc_mask = key_padding_mask[:, 1:] & key_padding_mask[:, :-1]
            loss_smooth = masked_mse(root_acc, torch.zeros_like(root_acc), key_padding_mask=acc_mask)

        total = (
            float(w_root_pos) * loss_root_pos
            + float(w_root_vel) * loss_root_vel
            + float(w_foot_pos) * loss_foot_pos
            + float(w_foot_vel) * loss_foot_vel
            + float(w_smooth) * loss_smooth
        )
        losses = {
            "root_pos_mse": loss_root_pos,
            "root_vel_mse": loss_root_vel,
            "foot_pos_mse": loss_foot_pos,
            "foot_vel_mse": loss_foot_vel,
            "root_smoothness": loss_smooth,
            "foot_support_weight_mean": support_weights.mean(),
        }
        return total, losses

    def forward_with_loss(
        self,
        leg_rot6d: torch.Tensor,
        spine_rot6d: torch.Tensor,
        root_rot6d: torch.Tensor,
        motion_gt: torch.Tensor,
        motion_gt_norm: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        w_root_pos: float = 1.0,
        w_root_vel: float = 1.0,
        w_foot_pos: float = 1.0,
        w_foot_vel: float = 1.0,
        w_smooth: float = 0.0,
    ):
        """Run anchored V4 trajectory prediction and return prediction plus losses."""
        root_pos_gt, _, _ = extract_root_motion_targets_from_motion(motion_gt)
        pred = self.forward(
            leg_rot6d=leg_rot6d,
            spine_rot6d=spine_rot6d,
            root_rot6d=root_rot6d,
            key_padding_mask=key_padding_mask,
            init_root_pos=root_pos_gt[:, 0, :].to(device=motion_gt.device, dtype=motion_gt.dtype),
        )
        loss, losses = self.compute_loss(
            pred=pred,
            motion_gt=motion_gt,
            motion_gt_norm=motion_gt_norm,
            leg_rot6d=leg_rot6d,
            spine_rot6d=spine_rot6d,
            root_rot6d=root_rot6d,
            key_padding_mask=key_padding_mask,
            w_root_pos=w_root_pos,
            w_root_vel=w_root_vel,
            w_foot_pos=w_foot_pos,
            w_foot_vel=w_foot_vel,
            w_smooth=w_smooth,
        )
        return pred, loss, losses


def _strip_module_prefix(state_dict: dict):
    if not any(str(k).startswith("module.") for k in state_dict.keys()):
        return state_dict
    return {k[7:] if str(k).startswith("module.") else k: v for k, v in state_dict.items()}


def _build_root_model(root_cfg_path: str, root_version: str, device: torch.device):
    """Build a legacy V1 or V2 root model from YAML.

    Args:
        root_cfg_path: Config path accepted by ``get_config(..., merge=False)``.
        root_version: Exact ``"v1"`` selects :class:`RootPosPredictorV1`; every other
            value selects :class:`RootMotionPredictorV2`. V3/V4 callers construct directly.
        device: Target torch device.

    Returns:
        ``(model_on_device, MODEL_config_section)``.
    """
    root_cfg = get_config(root_cfg_path, merge=False)
    model_cfg = root_cfg.MODEL
    common_kwargs = dict(
        d_model=int(model_cfg.D_MODEL),
        n_heads=int(model_cfg.N_HEADS),
        n_layers=int(model_cfg.N_LAYERS),
        d_ff=int(model_cfg.D_FF),
        dropout=float(model_cfg.DROPOUT),
        contact_emb_dim=int(model_cfg.CONTACT_EMB_DIM),
        contact_y_th=float(model_cfg.CONTACT_Y_TH),
        contact_v_th=float(model_cfg.CONTACT_V_TH),
        contact_tau_y=float(model_cfg.CONTACT_TAU_Y),
        contact_tau_v=float(model_cfg.CONTACT_TAU_V),
        smpl_model_path=str(model_cfg.SMPL_MODEL_PATH),
    )
    if root_version == "v1":
        net = RootPosPredictorV1(
            root_pos_is_normalized=bool(model_cfg.ROOT_POS_IS_NORMALIZED),
            **common_kwargs,
        )
    else:
        net = RootMotionPredictorV2(
            project_rot6d=bool(model_cfg.PROJECT_ROT6D),
            root_delta_is_normalized=bool(model_cfg.ROOT_DELTA_IS_NORMALIZED),
            **common_kwargs,
        )
    return net.to(device), model_cfg


def _load_root_checkpoint(root_net: torch.nn.Module, ckpt_path: str):
    """Permissively load a root checkpoint after common prefix normalization.

    Raw mappings and ``state_dict`` payloads are accepted; ``module.`` is stripped and a
    present Lightning ``net.`` namespace is selected. Loading uses ``strict=False`` but
    raises if no checkpoint key matches the target model. Missing/unexpected counts are
    printed and no value is returned.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("state_dict", ckpt)
    if not isinstance(state, dict):
        raise ValueError(f"Invalid root checkpoint format: {ckpt_path}")
    state = _strip_module_prefix(state)
    if any(str(k).startswith("net.") for k in state.keys()):
        state = {k[len("net."):]: v for k, v in state.items() if str(k).startswith("net.")}
    matched = len(set(state.keys()) & set(root_net.state_dict().keys()))
    missing, unexpected = root_net.load_state_dict(state, strict=False)
    print(
        f"[root-predictor] load: loaded={len(state)}, matched={matched}, "
        f"missing={len(missing)}, unexpected={len(unexpected)}"
    )
    if matched <= 0:
        raise RuntimeError(f"No matched keys when loading root checkpoint: {ckpt_path}")
