import torch
import torch.nn as nn

from common.datautil import compute_mse_loss, remove_first_prefix
from data.datasetutil import MotionNormalizer
from models.part import STDiffusion, _compute_so3_temporal_losses
from models.utils import set_requires_grad


# root(0) + both legs, rot6d only
LEG_ROT_JOINT_IDS = [0, 2, 5, 8, 11, 1, 4, 7, 10]
LEG_ROT_FEAT_DIM_PER_JOINT = 6
LEG_ROT_INPUT_DIM = len(LEG_ROT_JOINT_IDS) * LEG_ROT_FEAT_DIM_PER_JOINT

SO3_VEL_LOSS_WEIGHT = 0.2
SO3_ACC_LOSS_WEIGHT = 0.05


class PGenLegRotOnly(nn.Module):
    """
    Stage-1 legs-only denoiser (rot6d only).
    Feature layout per joint: rot6d(6), total joints=9 -> 54 dims.
    """

    def __init__(self, diff_cfg, model_opt):
        super().__init__()
        self.decoders = nn.ModuleList(
            [STDiffusion(diff_cfg, model_opt, LEG_ROT_INPUT_DIM, dmodel=model_opt.d_model)]
        )
        self.normalizer = MotionNormalizer("human3d")

    def _normalize_motion(self, motion: torch.Tensor) -> torch.Tensor:
        mean = self.normalizer.motion_mean.to(device=motion.device, dtype=motion.dtype)
        std = self.normalizer.motion_std.to(device=motion.device, dtype=motion.dtype).clamp_min(1e-8)
        if mean.shape[-1] != motion.shape[-1]:
            if mean.shape[-1] < motion.shape[-1]:
                raise ValueError(
                    f"Normalizer channels ({mean.shape[-1]}) < motion channels ({motion.shape[-1]})"
                )
            mean = mean[..., : motion.shape[-1]]
            std = std[..., : motion.shape[-1]]
        return (motion - mean) / std

    @staticmethod
    def _get_single_param(param, name: str):
        if isinstance(param, (list, tuple)):
            if len(param) == 0:
                raise ValueError(f"{name} cannot be empty")
            return param[0]
        return param

    def _build_part_kwargs(self, model_kwargs: dict) -> dict:
        return {"key_padding_mask": model_kwargs["key_padding_mask"]}

    def _extract_legs_rot_features(self, motion_norm: torch.Tensor) -> torch.Tensor:
        # motion_norm: (B,T,22,12), use rot6d channels only.
        rot = motion_norm[:, :, LEG_ROT_JOINT_IDS, 6:12]
        return rot.reshape(rot.shape[0], rot.shape[1], LEG_ROT_INPUT_DIM)

    def loss_rollout(self, batch, P, K, t=None, spike_checker=None, use_so3_loss: bool = True):
        x = batch["motions"].clone()
        x = self._normalize_motion(x[:, :, :22, :12])
        x0 = self._extract_legs_rot_features(x)
        B = x0.shape[0]
        model_kwargs = batch["kwargs"]
        timemask = model_kwargs["key_padding_mask"]
        part_kwargs = self._build_part_kwargs(model_kwargs)

        p_val = float(self._get_single_param(P, "P"))
        k_val = int(self._get_single_param(K, "K"))

        roll_mask = torch.bernoulli(
            torch.full((B,), p_val, device=x.device, dtype=torch.float32)
        ).bool()
        pred = torch.zeros_like(x0)
        sample_steps = [None]

        t_i = t
        if isinstance(t, (list, tuple)):
            t_i = t[0] if len(t) > 0 else None

        if roll_mask.any():
            rollout, samplestep = self.decoders[0].forward_test(x0, k_val, part_kwargs, t=t_i)
            sample_steps[0] = samplestep
            pred[roll_mask] = rollout[roll_mask]
        if (~roll_mask).any():
            terms, _ = self.decoders[0].compute_logit(x0, part_kwargs, t=t_i)
            pred[~roll_mask] = terms["pred"][~roll_mask]

        loss0 = compute_mse_loss(pred, x0, ~timemask)[0]
        if use_so3_loss:
            rot_mean = self.normalizer.motion_mean[LEG_ROT_JOINT_IDS, 6:12].to(device=x.device, dtype=x.dtype)
            rot_std = (
                self.normalizer.motion_std[LEG_ROT_JOINT_IDS, 6:12]
                .to(device=x.device, dtype=x.dtype)
                .clamp_min(1e-8)
            )
            so3_vel, so3_acc = _compute_so3_temporal_losses(
                pred,
                x0,
                timemask,
                part_idx=0,
                rot6d_mean=rot_mean,
                rot6d_std=rot_std,
                normalize_so3=True,
            )
            total_loss = (
                loss0
                + SO3_VEL_LOSS_WEIGHT * so3_vel
                + SO3_ACC_LOSS_WEIGHT * so3_acc
            )
            losses = {
                "0_diff": loss0,
                "0_so3_vel": so3_vel,
                "0_so3_acc": so3_acc,
            }
        else:
            total_loss = loss0
            losses = {
                "0_diff": loss0,
            }

        if spike_checker is not None:
            checker = spike_checker[0] if isinstance(spike_checker, (list, tuple)) else spike_checker
            noroll_loss = compute_mse_loss(
                pred[~roll_mask], x0[~roll_mask], ~(timemask[~roll_mask])
            )[0]
            checker.update(noroll_loss.detach().cpu())

        return total_loss, losses, sample_steps


class PGenLegRotOnlyStage2(PGenLegRotOnly):
    """
    Stage-2 wrapper for rot-only leg branch:
    - reuses stage-1 PGenLegRotOnly backbone weights
    - enables conditional kwargs (LoRA + g_cond + z_gate)
    """

    def _build_part_kwargs(self, model_kwargs: dict) -> dict:
        part_kwargs = {"key_padding_mask": model_kwargs["key_padding_mask"]}
        if "lora_per_layer" in model_kwargs:
            part_kwargs["lora_per_layer"] = model_kwargs["lora_per_layer"]
        if "gcond" in model_kwargs:
            part_kwargs["gcond"] = model_kwargs["gcond"]
        if "z_gate" in model_kwargs:
            part_kwargs["z_gate"] = model_kwargs["z_gate"]
        return part_kwargs

    def load_stage1_checkpoint(self, ckpt_path: str):
        ckpt = torch.load(ckpt_path, map_location="cpu")
        raw_state = ckpt.get("state_dict", ckpt)
        if not isinstance(raw_state, dict):
            raise ValueError(f"Invalid checkpoint format at {ckpt_path}")

        target_keys = set(self.state_dict().keys())
        candidates = []
        candidates.append(("raw", raw_state))
        stripped = remove_first_prefix(raw_state)
        candidates.append(("remove_first_prefix(raw)", stripped))

        best_name = None
        best_state = None
        best_match = -1
        for name, cand in candidates:
            if not isinstance(cand, dict):
                continue
            cur_match = len(target_keys & set(cand.keys()))
            if cur_match > best_match:
                best_match = cur_match
                best_name = name
                best_state = cand

        if best_state is None or best_match <= 0:
            raise ValueError(f"No compatible stage-1 leg-rot weights found in {ckpt_path}")

        try:
            missing, unexpected = self.load_state_dict(best_state, strict=False)
        except RuntimeError as exc:
            raise RuntimeError(
                f"Failed to load stage-1 leg-rot checkpoint: {ckpt_path}. "
                f"Current LEG_ROT_INPUT_DIM={LEG_ROT_INPUT_DIM}, joint_ids={LEG_ROT_JOINT_IDS}."
            ) from exc
        print(f"Loaded stage-1 leg-rot checkpoint: {ckpt_path}")
        print(f"Selected state_dict key: {best_name} (match={best_match})")
        print(f"Unexpected keys: {unexpected}")
        print(f"Missing keys: {missing}")

    def freeze_backbone(self):
        set_requires_grad(self, False)

    def _decode_rotfeat_to_motion_norm(self, pred_feat: torch.Tensor):
        if pred_feat.shape[-1] != LEG_ROT_INPUT_DIM:
            raise ValueError(f"Expected leg-rot feat dim={LEG_ROT_INPUT_DIM}, got {pred_feat.shape[-1]}")
        B, T = pred_feat.shape[0:2]
        pred_motion_norm = torch.zeros(
            B,
            T,
            22,
            12,
            device=pred_feat.device,
            dtype=pred_feat.dtype,
        )
        pred_leg = pred_feat.view(B, T, len(LEG_ROT_JOINT_IDS), LEG_ROT_FEAT_DIM_PER_JOINT)
        pred_motion_norm[:, :, LEG_ROT_JOINT_IDS, 6:12] = pred_leg
        return pred_motion_norm

    def _denormalize_motion(self, motion_norm: torch.Tensor):
        mean = self.normalizer.motion_mean.to(device=motion_norm.device, dtype=motion_norm.dtype)
        std = self.normalizer.motion_std.to(device=motion_norm.device, dtype=motion_norm.dtype).clamp_min(1e-8)
        mean = mean[..., : motion_norm.shape[-1]]
        std = std[..., : motion_norm.shape[-1]]
        return motion_norm * std + mean

    def forward_test(self, batch, return_raw: bool = False):
        part_kwargs = self._build_part_kwargs(batch["kwargs"])
        pred_feat = self.decoders[0].forward(part_kwargs)
        pred_motion_norm = self._decode_rotfeat_to_motion_norm(pred_feat)
        pred_motion = self._denormalize_motion(pred_motion_norm)
        if not return_raw:
            return pred_feat
        return {
            "pred_feat": pred_feat,
            "pred_motion_norm": pred_motion_norm,
            "pred_motion": pred_motion,
        }
