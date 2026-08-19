import torch
import torch.nn as nn
import numpy as np
from models.utils import set_requires_grad
from common.datautil import LatentNormalizer,compute_mse_loss,split_motion,remove_first_prefix
from common.rotation_conversions import rotation_6d_to_matrix, matrix_to_axis_angle
from data.datasetutil import MotionNormalizer
from models.smpl_joint import SMPLJoint
from models.lora_transformer import MotionDenoiser,Legspart
from models.gaussian_diffusion import (
    GaussianDiffusion,
    space_timesteps,
    get_named_beta_schedule,
    create_named_schedule_sampler,
    ModelMeanType,
    ModelVarType,
    LossType,
    _WrappedModel
)


# The released leg branch jointly models root joint 0 and both kinematic legs.
LEG_JOINT_IDS = [0, 2, 5, 8, 11, 1, 4, 7, 10]
LEG_FEAT_DIM_PER_JOINT = 7
LEG_INPUT_DIM = len(LEG_JOINT_IDS) * LEG_FEAT_DIM_PER_JOINT
# Fixed training-protocol weights balance rotation dynamics and vertical motion.
SO3_VEL_LOSS_WEIGHT = 0.2
SO3_ACC_LOSS_WEIGHT = 0.05
LEG_Y_MSE_LOSS_WEIGHT = 2.0
LEG_Y_VEL_MSE_LOSS_WEIGHT = 1.0


def _extract_rot6d_from_flat(pred: torch.Tensor, part_idx: int):
    """
    Convert flattened part prediction to rot6d tensor [B,T,J,6] for temporal SO(3) loss.
    Supports:
    - plain 6d layout: D = J*6
    - leg-only 6d+y layout: D = J*7
    - legacy leg branch with trajectory tail: D = J*6 + 3 (drop traj)
    """
    if pred.ndim != 3:
        return None
    d = pred.shape[-1]
    if d % 6 == 0:
        return pred.reshape(pred.shape[0], pred.shape[1], d // 6, 6)
    if d % 7 == 0:
        tmp = pred.reshape(pred.shape[0], pred.shape[1], d // 7, 7)
        return tmp[..., :6]
    if part_idx == 3 and d > 3 and (d - 3) % 6 == 0:
        rot = pred[:, :, : d - 3]
        return rot.reshape(rot.shape[0], rot.shape[1], (d - 3) // 6, 6)
    return None


def _clamp_axis_angle_magnitude(w: torch.Tensor, max_angle: float = np.pi - 1e-4, eps: float = 1e-8):
    mag = torch.linalg.norm(w, dim=-1, keepdim=True)
    scale = torch.clamp(max_angle / torch.clamp(mag, min=eps), max=1.0)
    return w * scale


def _masked_mean(per_step: torch.Tensor, valid: torch.Tensor):
    if valid.numel() == 0 or valid.sum() == 0:
        return per_step.new_zeros(())
    return per_step[valid].mean()


def _masked_scalar_mean_std(x: torch.Tensor, valid: torch.Tensor, eps: float = 1e-6):
    """
    x: [B,S,J,3], valid: [B,S]
    Return scalar mean/std over all valid elements.
    """
    if x.numel() == 0 or valid.numel() == 0:
        z = x.new_zeros(())
        o = x.new_ones(())
        return z, o
    w = valid.to(dtype=x.dtype, device=x.device).unsqueeze(-1).unsqueeze(-1)
    count = w.sum() * float(x.shape[2] * x.shape[3])
    if count <= 0:
        z = x.new_zeros(())
        o = x.new_ones(())
        return z, o
    mean = (x * w).sum() / count
    var = (((x - mean) * w) ** 2).sum() / count
    std = torch.sqrt(var.clamp_min(eps))
    return mean, std


def _compute_so3_temporal_losses(
    pred_flat: torch.Tensor,
    target_flat: torch.Tensor,
    valid_tmask: torch.Tensor,
    part_idx: int,
    rot6d_mean: torch.Tensor = None,
    rot6d_std: torch.Tensor = None,
    normalize_so3: bool = False,
    so3_eps: float = 1e-6,
):
    """Compute part-generator velocity and acceleration losses on SO(3).

    Args:
        pred_flat: Predicted flattened part features of shape ``[B, T, D]``.
        target_flat: Target features matching ``pred_flat``.
        valid_tmask: Boolean valid-frame mask of shape ``[B, T]``.
        part_idx: Decoder index; index 3 permits the legacy three-channel root
            trajectory tail when extracting rotations.
        rot6d_mean: Optional rot6d normalization mean broadcastable to
            ``[B, T, J, 6]``.
        rot6d_std: Optional matching normalization standard deviation.
        normalize_so3: Whether to standardize angular velocity/acceleration by
            target statistics over valid frames.
        so3_eps: Minimum variance used by optional standardization.

    Returns:
        Pair of scalar MSE tensors ``(angular_velocity, angular_acceleration)``.
        Values are zero when the layout cannot be decoded or is too short.

    Notes:
        Relative rotations are converted to axis-angle radians and clamped just
        below pi to avoid the representation discontinuity. The caller applies
        fixed weights ``0.2`` and ``0.05`` from the released training protocol.
    """
    rot_pred = _extract_rot6d_from_flat(pred_flat, part_idx)
    rot_target = _extract_rot6d_from_flat(target_flat, part_idx)
    if rot_pred is None or rot_target is None:
        z = pred_flat.new_zeros(())
        return z, z
    if rot_pred.shape[1] < 2:
        z = pred_flat.new_zeros(())
        return z, z
    if rot6d_mean is not None and rot6d_std is not None:
        mean = rot6d_mean.to(device=rot_pred.device, dtype=rot_pred.dtype)
        std = rot6d_std.to(device=rot_pred.device, dtype=rot_pred.dtype).clamp_min(1e-8)
        if mean.ndim == 2:
            mean = mean.unsqueeze(0).unsqueeze(0)  # [1,1,J,6]
            std = std.unsqueeze(0).unsqueeze(0)
        elif mean.ndim == 1:
            mean = mean.view(1, 1, 1, -1)
            std = std.view(1, 1, 1, -1)
        rot_pred = rot_pred * std + mean
        rot_target = rot_target * std + mean

    R_pred = rotation_6d_to_matrix(rot_pred)      # [B,T,J,3,3]
    R_target = rotation_6d_to_matrix(rot_target)  # [B,T,J,3,3]

    dR_pred = torch.matmul(R_pred[:, :-1].transpose(-1, -2), R_pred[:, 1:])
    dR_target = torch.matmul(R_target[:, :-1].transpose(-1, -2), R_target[:, 1:])

    w_pred = matrix_to_axis_angle(dR_pred)
    w_target = matrix_to_axis_angle(dR_target)
    w_pred = _clamp_axis_angle_magnitude(w_pred)
    w_target = _clamp_axis_angle_magnitude(w_target)

    vel_valid = valid_tmask[:, 1:] & valid_tmask[:, :-1]  # [B,T-1]
    if normalize_so3:
        vel_mean, vel_std = _masked_scalar_mean_std(w_target, vel_valid, eps=so3_eps)
        w_pred = (w_pred - vel_mean) / vel_std
        w_target = (w_target - vel_mean) / vel_std
    per_step_vel = ((w_pred - w_target) ** 2).mean(dim=(-1, -2))  # [B,T-1]
    vel_loss = _masked_mean(per_step_vel, vel_valid)

    if w_pred.shape[1] < 2:
        acc_loss = pred_flat.new_zeros(())
    else:
        a_pred = w_pred[:, 1:] - w_pred[:, :-1]
        a_target = w_target[:, 1:] - w_target[:, :-1]
        acc_valid = vel_valid[:, 1:] & vel_valid[:, :-1]  # [B,T-2]
        if normalize_so3:
            acc_mean, acc_std = _masked_scalar_mean_std(a_target, acc_valid, eps=so3_eps)
            a_pred = (a_pred - acc_mean) / acc_std
            a_target = (a_target - acc_mean) / acc_std
        per_step_acc = ((a_pred - a_target) ** 2).mean(dim=(-1, -2))  # [B,T-2]
        acc_loss = _masked_mean(per_step_acc, acc_valid)
    return vel_loss, acc_loss



class MotionDiffusion(GaussianDiffusion):
    """Gaussian diffusion with a respaced-to-original timestep mapping."""

    def __init__(self, use_timesteps, **kwargs):
        self.use_timesteps = set(use_timesteps)
        self.timestep_map = []
        self.original_num_steps = len(kwargs["betas"])

        base_diffusion = GaussianDiffusion(**kwargs)  # pylint: disable=missing-kwoa
        last_alpha_cumprod = 1.0
        new_betas = []
        for i, alpha_cumprod in enumerate(base_diffusion.alphas_cumprod):
            if i in self.use_timesteps:
                new_betas.append(1 - alpha_cumprod / last_alpha_cumprod)
                last_alpha_cumprod = alpha_cumprod
                self.timestep_map.append(i)
        # print(self.timestep_map)
        kwargs["betas"] = np.array(new_betas)
        super().__init__(**kwargs)

    def p_mean_variance(
            self, model, *args, **kwargs
    ):  # pylint: disable=signature-differs
        return super().p_mean_variance(self._wrap_model(model), *args, **kwargs)

    def condition_mean(self, cond_fn, *args, **kwargs):
        return super().condition_mean(self._wrap_model(cond_fn), *args, **kwargs)

    def condition_score(self, cond_fn, *args, **kwargs):
        return super().condition_score(self._wrap_model(cond_fn), *args, **kwargs)

    def _wrap_model(self, model):
        if isinstance(model, _WrappedModel):
            return model
        return _WrappedModel(
            model, self.timestep_map, self.rescale_timesteps, self.original_num_steps
        )

    def _scale_timesteps(self, t):
        # Scaling is done by the wrapped model.
        return t

    def ddim_tsample(
            self,
            x_start,
            model,
            start_step,
            K=1,
            noise=None,
            clip_denoised=True,
            denoised_fn=None,
            cond_fn=None,
            model_kwargs=None,
            device=None,
            eta=0.0,
            cond_fn_with_grad=False,

    ):
        """Noise an input and run K reverse DDIM steps from ``start_step``.

        Args:
            x_start: Clean floating-point features of shape ``[B, T, D]``.
            model: Denoiser accepting mapped diffusion timesteps.
            start_step: Integer timestep tensor of shape ``[B]``.
            K: Number of reverse steps.
            noise: Optional Gaussian noise matching ``x_start``.
            clip_denoised: Whether the base diffusion clips denoised samples.
            denoised_fn: Optional base-diffusion postprocessor.
            cond_fn: Optional guidance function.
            model_kwargs: Conditioning dictionary forwarded to the denoiser.
            device: Sampling device; inferred from ``model`` when omitted.
            eta: DDIM stochasticity coefficient.
            cond_fn_with_grad: Whether guidance requires gradients.

        Returns:
            Denoiser prediction at the final reached timestep, with shape
            matching ``x_start``.
        """

        if device is None:
            device = next(model.parameters()).device
        if noise is None:
            noise = torch.randn_like(x_start)

        x_t = self.q_sample(x_start, start_step, noise=noise)
        if model_kwargs is None:
            model_kwargs = {}

        sample_fn = self.ddim_sample_with_grad if cond_fn_with_grad else self.ddim_sample
        for i in range(K):
            t = start_step - i
            if cond_fn_with_grad:
                out = sample_fn(
                    model,
                    x_t,
                    t,
                    clip_denoised=clip_denoised,
                    denoised_fn=denoised_fn,
                    cond_fn=cond_fn,
                    model_kwargs=model_kwargs,
                    eta=eta,
                )
            else:
                with torch.no_grad():
                    out = sample_fn(
                        model,
                        x_t,
                        t,
                        clip_denoised=clip_denoised,
                        denoised_fn=denoised_fn,
                        cond_fn=cond_fn,
                        model_kwargs=model_kwargs,
                        eta=eta,
                    )
            x_t = out["sample"]

        model_output = self._wrap_model(model)(x_t, t-1, **model_kwargs)
        return model_output

class STDiffusion(nn.Module):
    """Wrap one spatiotemporal part denoiser for training and DDIM sampling."""
    def __init__(self,diff_cfg, model_opt,indim,dmodel):
        super().__init__()

        self.diffusion_steps = diff_cfg.DIFFUSION_STEPS
        self.beta_scheduler = diff_cfg.BETA_SCHEDULER
        self.sampler_name = diff_cfg.SAMPLER
        self.D = indim
        self.net = MotionDenoiser(model_opt, indim, dmodel)

        self.diffusion_steps = self.diffusion_steps
        self.betas = get_named_beta_schedule(self.beta_scheduler, self.diffusion_steps)

        timestep_respacing=[self.diffusion_steps]
        self.diffusion = MotionDiffusion(
            use_timesteps=space_timesteps(self.diffusion_steps, timestep_respacing),
            betas=self.betas,
            model_mean_type=ModelMeanType.START_X,
            model_var_type=ModelVarType.FIXED_SMALL,
            loss_type=LossType.MSE,
            rescale_timesteps = False,
        )
        self.sampler = create_named_schedule_sampler(self.sampler_name, self.diffusion)

        self.diffusion_test = MotionDiffusion(
            use_timesteps=space_timesteps(self.diffusion_steps, diff_cfg.STRATEGY),
            betas=self.betas,
            model_mean_type=ModelMeanType.START_X,
            model_var_type=ModelVarType.FIXED_SMALL,
            loss_type=LossType.MSE,
            rescale_timesteps = False,
        )
    def compute_logit(self, x_start,model_kwargs,t=None):
        """Run the denoising training objective at sampled or supplied timesteps.

        Args:
            x_start: Normalized part features of shape ``[B, T, D]``.
            model_kwargs: Conditioning dictionary, including a valid-frame
                ``key_padding_mask`` used by the denoiser.
            t: Optional scalar or ``[B]`` timestep, clipped to the configured
                diffusion range. If omitted, the schedule sampler chooses it.

        Returns:
            Pair ``(terms, timesteps)`` where ``terms`` is the diffusion loss/
            prediction dictionary and ``timesteps`` is integer ``[B]``.
        """

        B,T = x_start.shape[:2]
        if t is None:
            self.timesteps, _ = self.sampler.sample(B, x_start.device)
        else:
            # Diffusion indexing requires integer timestep tensor.
            t_tensor = torch.as_tensor(t, device=x_start.device)
            if t_tensor.ndim == 0:
                t_tensor = t_tensor.repeat(B)
            if t_tensor.numel() != B:
                raise ValueError(f"Expected t with {B} elements, got shape {tuple(t_tensor.shape)}")
            t_tensor = t_tensor.reshape(B)
            t_tensor = t_tensor.long()
            t_tensor = t_tensor.clamp(min=0, max=self.diffusion.num_timesteps - 1)
            self.timesteps = t_tensor
        terms = self.diffusion.denoise_forward(
            model=self.diffusion._wrap_model(self.net),
            x_start=x_start,
            t=self.timesteps,
            model_kwargs=model_kwargs,
        )
        #terms['t'] = t
        return terms,self.timesteps

    def update_sampler(self, last_loss):
        self.sampler.update_with_all_losses(self.timesteps.int(), last_loss)

    def forward(self, model_kwargs):
        """Generate one normalized part sequence with the test DDIM schedule.

        Args:
            model_kwargs: Conditioning dictionary whose ``key_padding_mask``
                has shape ``[B, T]`` and uses ``True`` for valid frames.

        Returns:
            Floating-point generated features of shape ``[B, T, D]``.
        """
        B,T = model_kwargs['key_padding_mask'].shape[0:2]
        output = self.diffusion_test.ddim_sample_loop(
            self.net,
            (B, T, self.D),
            clip_denoised=False,
            progress=True,
            model_kwargs=model_kwargs,
            x_start=None)
        return output

    def forward_guided(self, model_kwargs, cond_fn, cond_fn_with_grad=True):
        B, T = model_kwargs["key_padding_mask"].shape[0:2]
        output = self.diffusion_test.ddim_sample_loop(
            self.net,
            (B, T, self.D),
            clip_denoised=False,
            progress=True,
            model_kwargs=model_kwargs,
            cond_fn=cond_fn,
            cond_fn_with_grad=cond_fn_with_grad,
            x_start=None,
        )
        return output
     
    def forward_test(self, x_start,K,model_kwargs, t=None):
        B = x_start.shape[0]
        tmax = self.diffusion_test.num_timesteps
        step = 1000.0 / tmax
        if t is not None:
            if not isinstance(t, torch.Tensor):
                t = torch.as_tensor(t, device=x_start.device)
            t = t.to(device=x_start.device)
            timesteps = torch.round((t / step) + K).to(dtype=torch.long)
        else:
            timesteps = torch.randint(K, tmax-1, (B,), device=x_start.device)
        timesteps = timesteps.clamp(min=K, max=tmax - 1)
        x_t_k = self.diffusion_test.ddim_tsample(
                                                x_start, self.net, timesteps, K=K, 
                                                model_kwargs=model_kwargs)
        timesteps -= K
        return x_t_k, timesteps*step

    def forward_test_guided(
        self,
        x_start,
        K,
        model_kwargs,
        cond_fn,
        t=None,
        cond_fn_with_grad=True,
    ):
        B = x_start.shape[0]
        tmax = self.diffusion_test.num_timesteps
        step = 1000.0 / tmax
        if t is not None:
            if not isinstance(t, torch.Tensor):
                t = torch.as_tensor(t, device=x_start.device)
            t = t.to(device=x_start.device)
            timesteps = torch.round((t / step) + K).to(dtype=torch.long)
        else:
            timesteps = torch.randint(K, tmax - 1, (B,), device=x_start.device)
        timesteps = timesteps.clamp(min=K, max=tmax - 1)
        x_t_k = self.diffusion_test.ddim_tsample(
            x_start,
            self.net,
            timesteps,
            K=K,
            model_kwargs=model_kwargs,
            cond_fn=cond_fn,
            cond_fn_with_grad=cond_fn_with_grad,
        )
        timesteps -= K
        return x_t_k, timesteps * step
class PGen(nn.Module):
    """Generate full motion with spine, hand, and root/leg diffusion branches.

    Decoder order is ``[spine, lhand, rhand, lower]``. The lower branch emits
    nine joints' rot6d plus three normalized root-position channels; this order
    differs from the judge's six-part score order.
    """
    def __init__(self, diff_cfg, model_opt):
        super().__init__()
        self.decoders = nn.ModuleList()
        self.decoders.append(STDiffusion(diff_cfg,model_opt, 30 , dmodel=model_opt.d_model)) 
        self.decoders.append(STDiffusion(diff_cfg,model_opt, 24 , dmodel=model_opt.d_model))   
        self.decoders.append(STDiffusion(diff_cfg,model_opt, 24 , dmodel=model_opt.d_model))
        legsdiff = STDiffusion(diff_cfg,model_opt, 57 , dmodel=model_opt.d_model)
        legsdiff.net = Legspart(model_opt)
        self.decoders.append(legsdiff)
        self.d_model = model_opt.d_model
        self.mask_rate = diff_cfg.mask_rate
        self.smpl = SMPLJoint('models/SMPLX_NEUTRAL.npz')
        self.normalizer = MotionNormalizer('human3d')

    def load_leg_decoder_checkpoint(self, ckpt_path: str, target_decoder_idx: int = 3):
        """Load compatible leg-only weights into one full-model decoder.

        Args:
            ckpt_path: PyTorch checkpoint containing a ``state_dict`` or a raw
                state dictionary. Keys may use ``decoders.0.*`` (leg-only),
                ``decoders.<target>.*`` (compatibility export), or wrapper
                prefixes such as ``net.``/``module.``.
            target_decoder_idx: Destination decoder index; ``3`` is the lower
                root/leg branch in :class:`PGen`.

        Returns:
            Dictionary of mapping/load counts, including shape and missing-key
            diagnostics.

        Raises:
            ValueError: If the target index, checkpoint schema, or compatible
                key set is invalid.

        Notes:
            Only keys present in the destination with exactly matching tensor
            shapes are loaded; all other model parameters remain unchanged.
        """
        if target_decoder_idx < 0 or target_decoder_idx >= len(self.decoders):
            raise ValueError(
                f"target_decoder_idx out of range: {target_decoder_idx}, "
                f"expected in [0, {len(self.decoders) - 1}]"
            )

        ckpt = torch.load(ckpt_path, map_location="cpu")
        state_dict = ckpt.get("state_dict", ckpt)
        if not isinstance(state_dict, dict):
            raise ValueError(f"Invalid checkpoint format at {ckpt_path}")

        target_prefix = f"decoders.{target_decoder_idx}."
        model_state = self.state_dict()
        target_keys = {k for k in model_state.keys() if k.startswith(target_prefix)}

        def _normalize_decoder_key(key: str) -> str:
            # Peel wrapper prefixes until a decoder-relative key is reached.
            candidate = key
            for _ in range(6):
                if candidate.startswith("decoders."):
                    return candidate
                if "." not in candidate:
                    break
                candidate = candidate.split(".", 1)[1]
            return key

        mapped = {}
        from_dec0 = 0
        from_target = 0
        for key, val in state_dict.items():
            norm_key = _normalize_decoder_key(key)
            if norm_key.startswith(target_prefix):
                mapped[norm_key] = val
                from_target += 1
            elif norm_key.startswith("decoders.0."):
                dst_key = target_prefix + norm_key[len("decoders.0."):]
                mapped[dst_key] = val
                from_dec0 += 1

        if not mapped:
            raise ValueError(
                f"No leg-decoder weights found in {ckpt_path}. "
                f"Expected keys like decoders.0.* or {target_prefix}*."
            )

        loadable = {}
        skipped_shape = []
        skipped_not_found = 0
        for key, val in mapped.items():
            if key not in target_keys:
                skipped_not_found += 1
                continue
            if model_state[key].shape != val.shape:
                skipped_shape.append((key, tuple(val.shape), tuple(model_state[key].shape)))
                continue
            loadable[key] = val

        if not loadable:
            raise ValueError(
                f"No compatible leg weights to load from {ckpt_path}. "
                f"mapped={len(mapped)}, skipped_shape={len(skipped_shape)}, "
                f"skipped_not_found={skipped_not_found}"
            )

        missing, unexpected = self.load_state_dict(loadable, strict=False)
        missing_target = [k for k in missing if k.startswith(target_prefix)]
        unexpected_target = [k for k in unexpected if k.startswith(target_prefix)]

        print(f"Loaded leg-branch checkpoint: {ckpt_path}")
        print(
            f"Mapping stats: from_dec0={from_dec0}, from_{target_prefix}={from_target}, "
            f"mapped={len(mapped)}, loaded={len(loadable)}, "
            f"skipped_shape={len(skipped_shape)}, skipped_not_found={skipped_not_found}"
        )
        print(
            f"target-branch missing keys={len(missing_target)}, "
            f"target-branch unexpected keys={len(unexpected_target)}"
        )
        if skipped_shape:
            preview = skipped_shape[:5]
            print(f"Shape-mismatch examples (up to 5): {preview}")

        return {
            "loaded": len(loadable),
            "mapped": len(mapped),
            "from_dec0": from_dec0,
            "from_target": from_target,
            "skipped_shape": len(skipped_shape),
            "skipped_not_found": skipped_not_found,
            "missing_target": len(missing_target),
            "unexpected_target": len(unexpected_target),
        }

    def _traj_pos_denorm(self, traj_norm: torch.Tensor) -> torch.Tensor:
        # traj_norm: (B,T,3), normalized root position channels
        mean_pos = self.normalizer.motion_mean[0, :3].to(device=traj_norm.device, dtype=traj_norm.dtype)
        std_pos = self.normalizer.motion_std[0, :3].to(device=traj_norm.device, dtype=traj_norm.dtype)
        return traj_norm * std_pos + mean_pos

    def _traj_vel_norm(self, traj_vel: torch.Tensor) -> torch.Tensor:
        # traj_vel: (B,T-1,3), raw velocity channels -> normalize by root velocity stats
        mean_vel = self.normalizer.motion_mean[0, 3:6].to(device=traj_vel.device, dtype=traj_vel.dtype)
        std_vel = self.normalizer.motion_std[0, 3:6].to(device=traj_vel.device, dtype=traj_vel.dtype).clamp_min(1e-8)
        return (traj_vel - mean_vel) / std_vel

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

    def _build_part_kwargs(self, model_kwargs: dict, part_idx: int) -> dict:
        return {"key_padding_mask": model_kwargs["key_padding_mask"]}

    @staticmethod
    def _resolve_part_sample_mask(model_kwargs: dict, part_idx: int, batch_size: int, device) -> torch.Tensor | None:
        part_masks = model_kwargs.get("part_active_mask_per_decoder", None)
        if part_masks is None:
            return None
        if torch.is_tensor(part_masks):
            if part_masks.ndim != 2 or int(part_masks.shape[0]) != int(batch_size):
                raise ValueError(
                    f"Expected part_active_mask_per_decoder [B,N], got {tuple(part_masks.shape)}"
                )
            if int(part_masks.shape[1]) <= int(part_idx):
                raise ValueError(
                    f"part_active_mask_per_decoder has only {part_masks.shape[1]} columns, missing part_idx={part_idx}"
                )
            return part_masks[:, part_idx].to(device=device, dtype=torch.bool)
        if isinstance(part_masks, (list, tuple)):
            if len(part_masks) <= int(part_idx):
                raise ValueError(
                    f"part_active_mask_per_decoder has only {len(part_masks)} entries, missing part_idx={part_idx}"
                )
            mask = part_masks[part_idx]
            if mask is None:
                return None
            if not torch.is_tensor(mask):
                mask = torch.as_tensor(mask, device=device)
            if mask.ndim != 1 or int(mask.shape[0]) != int(batch_size):
                raise ValueError(
                    f"Expected part_active_mask_per_decoder[{part_idx}] [B], got {tuple(mask.shape)}"
                )
            return mask.to(device=device, dtype=torch.bool)
        raise TypeError(
            f"Unsupported part_active_mask_per_decoder type: {type(part_masks)}"
        )


    def compute_loss(self, batch,t=None):
        loss,losses,d18pre,timesteps = self.compute_loss_train(batch,t)
        return loss,losses
    def compute_loss_test(self, batch,t=None):
        loss,losses,d18pre,timesteps =self.compute_loss_train(batch,t)
        return loss,losses,d18pre,timesteps

    def forward_test(self, batch, return_raw: bool = False):
        """Sample four branches and reconstruct full-body joint features.

        Args:
            batch: Mapping with ``batch["kwargs"]["key_padding_mask"]`` of
                shape ``[B, T]``; ``True`` denotes valid frames.
            return_raw: Return normalized/denormalized intermediates when true.

        Returns:
            By default, ``d18pre`` motion produced by :func:`split_motion`.
            With ``return_raw=True``, returns a dictionary containing ``d18pre``
            plus ``rot6d_norm [B,T,22,6]``, denormalized ``rot6d``, normalized
            root trajectory ``traj_norm [B,T,3]``, and root translation
            ``trans [B,T,3]`` in dataset coordinate units.
        """
        key_padding_mask = batch["kwargs"]["key_padding_mask"]
        B, T = key_padding_mask.shape[:2]

        part_kwargs = [self._build_part_kwargs(batch["kwargs"], i) for i in range(len(self.decoders))]

        # Sample the lower branch first to establish output dtype and device.
        legs_x = self.decoders[3].forward(part_kwargs[3])  # (B,T,57=9*6+3)
        device = legs_x.device
        dtype = legs_x.dtype

        rot6d_norm = torch.zeros(B, T, 22, 6, device=device, dtype=dtype)
        rot6d_norm[:, :, [3, 6, 9, 12, 15], :] = self.decoders[0].forward(part_kwargs[0]).reshape(B, T, 5, 6)
        rot6d_norm[:, :, [14, 17, 19, 21], :] = self.decoders[1].forward(part_kwargs[1]).reshape(B, T, 4, 6)
        rot6d_norm[:, :, [13, 16, 18, 20], :] = self.decoders[2].forward(part_kwargs[2]).reshape(B, T, 4, 6)
        rot6d_norm[:, :, [2, 5, 8, 11, 1, 4, 7, 10, 0], :] = legs_x[:, :, :-3].reshape(B, T, 9, 6)

        # SMPL forward kinematics consumes denormalized rotations/translations.
        mean_rot = self.normalizer.motion_mean[:, 6:12].to(device=device, dtype=dtype)
        std_rot = self.normalizer.motion_std[:, 6:12].to(device=device, dtype=dtype)
        rot6d = rot6d_norm * std_rot + mean_rot
        traj_norm = legs_x[:, :, -3:]
        trans = self._traj_pos_denorm(traj_norm)

        d18pre = split_motion(trans, rot6d, self.smpl, 22)
        if not return_raw:
            return d18pre
        return {
            "d18pre": d18pre,
            "rot6d_norm": rot6d_norm,
            "rot6d": rot6d,
            "traj_norm": traj_norm,
            "trans": trans,
        }

    def register_judge(self, judge) -> None:
        self.judge = judge

    def loss_rollout(self, batch, P, K,t=None,spike_checker=None):
        """Mix teacher-forced and K-step rollout predictions for part training.

        Args:
            batch: Mapping containing raw ``motions [B,T,22,C]`` and ``kwargs``
                with a ``key_padding_mask [B,T]`` where ``True`` is valid.
            P: Four rollout probabilities in decoder order
                ``[spine, lhand, rhand, lower]``.
            K: Four integer rollout depths in the same order.
            t: Optional scalar timestep or four per-decoder timesteps.
            spike_checker: Optional sequence of stability monitors, updated
                from non-rollout samples in each branch.

        Returns:
            Tuple ``(total, losses, sample_steps)`` containing a scalar loss,
            component tensor dictionary, and four optional timestep tensors.

        Notes:
            The lower branch's trajectory/root terms are included in its flat
            diffusion MSE. The commented legacy decomposition is intentionally
            inactive in the released objective.
        """
        x = batch['motions'].clone()
        x = self._normalize_motion(x[:, :, :22, :12])
        B,T = x.shape[0:2]
        partlst = [
            [3, 6, 9, 12, 15],
            [14, 17, 19, 21],
            [13, 16, 18, 20],
            [2, 5, 8, 11,1, 4, 7, 10,0]
        ]
        spin = x[:,:,partlst[0],6:12].reshape(B,T,5*6)
        lhand = x[:,:,partlst[1],6:12].reshape(B,T,4*6)
        rhand = x[:,:,partlst[2],6:12].reshape(B,T,4*6)
        legs = x[:,:,partlst[3],6:12].reshape(B,T,9*6)
        legs = torch.cat([legs,x[:,:,0,:3]],dim=-1)
        startlst = [spin,lhand,rhand,legs]
        model_kwargs = batch['kwargs']
        timemask = model_kwargs['key_padding_mask']  #(B,T), True means valid
        loss = {}
        total = 0.0
        lst = [None] * len(self.decoders)
        base_timemask = timemask
        for i,decoder in enumerate(self.decoders):
            part_kwargs = self._build_part_kwargs(model_kwargs, i)
            part_sample_mask = self._resolve_part_sample_mask(model_kwargs, i, B, x.device)
            roll_mask = torch.bernoulli(torch.full((B,), P[i], device=x.device, dtype=torch.float32)).bool()
            x0 = startlst[i]
            pred = torch.zeros_like(x0)
            if part_sample_mask is None:
                part_timemask = base_timemask
            else:
                part_timemask = base_timemask & part_sample_mask.unsqueeze(1)
            if int(part_timemask.sum().item()) <= 0:
                if i == 3:
                    zero = x.new_zeros(())
                    loss['vel'] = zero
                    loss['traj'] = zero
                    loss['root'] = zero
                loss[(str(i)+'_diff')] = x.new_zeros(())
                continue
            if roll_mask.any():
                t_roll = None
                if t is not None:
                    if isinstance(t, (list, tuple)):
                        t_roll = t[i] 
                    else:
                        t_roll = t
                rollout, samplestep = decoder.forward_test(x0, K[i], part_kwargs, t=t_roll)
                lst[i] = samplestep
                pred[roll_mask] = rollout[roll_mask]
            if (~roll_mask).any():
                t_i = None
                if t is not None:
                    if isinstance(t, (list, tuple)):
                        t_i = t[i] if i < len(t) else None
                    else:
                        t_i = t
                terms, _ = decoder.compute_logit(x0, part_kwargs, t=t_i)
                pred[~roll_mask] = terms['pred'][~roll_mask]
            target = x0
            pred_full = pred
            target_full = target
            if i==3:
                traj_pred = pred[:, :, -3:]
                traj_target = target[:, :, -3:]
                traj_pred_raw = self._traj_pos_denorm(traj_pred)
                traj_target_raw = self._traj_pos_denorm(traj_target)
                traj_vel_pred = self._traj_vel_norm(traj_pred_raw[:, 1:] - traj_pred_raw[:, :-1])
                traj_vel_target = self._traj_vel_norm(traj_target_raw[:, 1:] - traj_target_raw[:, :-1])
                loss['vel'] = compute_mse_loss(traj_vel_pred, traj_vel_target, ~part_timemask[:,1:])[0]
                loss['traj'] = compute_mse_loss(pred[:,:,-3:], target[:,:,-3:], ~part_timemask)[0]
                loss['root'] = compute_mse_loss(pred[:,:, -9:-3], target[:,:, -9:-3], ~part_timemask)[0]
                pred = pred[:,:,:-9]
                target = target[:,:,:-9]
                total += loss['vel']*0.2 + loss['traj'] + loss['root']
            # so3_vel, so3_acc = _compute_so3_temporal_losses(pred, target, part_timemask, i)
            # loss[(str(i)+'_so3_vel')] = so3_vel
            # loss[(str(i)+'_so3_acc')] = so3_acc
            # total += SO3_VEL_LOSS_WEIGHT * so3_vel + SO3_ACC_LOSS_WEIGHT * so3_acc
            if spike_checker is not None:
                # Stability should monitor the same prediction space used by this part.
                # For i==3, keep root/traj included (use pred_full/target_full).
                check_pred = pred_full if i == 3 else pred
                check_target = target_full if i == 3 else target
                noroll_loss = compute_mse_loss(
                    check_pred[~roll_mask],
                    check_target[~roll_mask],
                    ~(part_timemask[~roll_mask]),
                )[0]
                spike_checker[i].update(noroll_loss.detach().cpu())
            loss[(str(i)+'_diff')] = compute_mse_loss(pred, target, ~part_timemask)[0]
            total += loss[(str(i)+'_diff')]
        return total, loss ,lst            

    @torch.no_grad()
    def rollout_pred_to_d18(self, batch, P, K, t=None):
        """Reconstruct rollout predictions and ground truth for inspection.

        Args:
            batch: Same motion/kwargs mapping accepted by :meth:`loss_rollout`.
            P: Four rollout probabilities in decoder order.
            K: Four rollout depths in decoder order.
            t: Optional scalar or four per-decoder diffusion timesteps.

        Returns:
            Dictionary containing predicted/ground-truth d18 motion, rot6d
            tensors ``[B,T,22,6]``, translations ``[B,T,3]``, four rollout
            masks ``[B]``, sampled timesteps, and valid-frame mask ``[B,T]``.
        """
        x = batch["motions"].clone()
        x = self._normalize_motion(x[:, :, :22, :12])
        B, T = x.shape[0:2]

        partlst = [
            [3, 6, 9, 12, 15],
            [14, 17, 19, 21],
            [13, 16, 18, 20],
            [2, 5, 8, 11, 1, 4, 7, 10, 0],
        ]
        startlst = [
            x[:, :, partlst[0], 6:12].reshape(B, T, 5 * 6),
            x[:, :, partlst[1], 6:12].reshape(B, T, 4 * 6),
            x[:, :, partlst[2], 6:12].reshape(B, T, 4 * 6),
            torch.cat(
                [
                    x[:, :, partlst[3], 6:12].reshape(B, T, 9 * 6),
                    x[:, :, 0, :3],
                ],
                dim=-1,
            ),
        ]

        model_kwargs = batch["kwargs"]
        timemask = model_kwargs["key_padding_mask"]

        preds = [None] * len(self.decoders)
        sample_steps = [None] * len(self.decoders)
        roll_masks = [None] * len(self.decoders)

        for i, decoder in enumerate(self.decoders):
            part_kwargs = self._build_part_kwargs(model_kwargs, i)
            x0 = startlst[i]
            pred = x0.clone()
            roll_mask = torch.bernoulli(
                torch.full((B,), float(P[i]), device=x.device, dtype=torch.float32)
            ).bool()
            roll_masks[i] = roll_mask

            if roll_mask.any():
                t_roll = t[i] if isinstance(t, (list, tuple)) else t
                rollout, samplestep = decoder.forward_test(x0, K[i], part_kwargs, t=t_roll)
                sample_steps[i] = samplestep
                pred[roll_mask] = rollout[roll_mask]
            if (~roll_mask).any():
                t_i = None
                if t is not None:
                    if isinstance(t, (list, tuple)):
                        t_i = t[i] if i < len(t) else None
                    else:
                        t_i = t
                terms, _ = decoder.compute_logit(x0, part_kwargs, t=t_i)
                pred[~roll_mask] = terms["pred"][~roll_mask]

            preds[i] = pred

        rot6d_pred_norm = torch.zeros(B, T, 22, 6, device=x.device, dtype=x.dtype)
        rot6d_gt_norm = x[:, :, :22, 6:12].clone()
        rot6d_pred_norm[:, :, partlst[0], :] = preds[0].reshape(B, T, 5, 6)
        rot6d_pred_norm[:, :, partlst[1], :] = preds[1].reshape(B, T, 4, 6)
        rot6d_pred_norm[:, :, partlst[2], :] = preds[2].reshape(B, T, 4, 6)
        rot6d_pred_norm[:, :, partlst[3], :] = preds[3][:, :, :-3].reshape(B, T, 9, 6)

        traj_pred_norm = preds[3][:, :, -3:]
        traj_gt_norm = startlst[3][:, :, -3:]

        mean_rot = self.normalizer.motion_mean[:, 6:12].to(device=x.device, dtype=x.dtype)
        std_rot = self.normalizer.motion_std[:, 6:12].to(device=x.device, dtype=x.dtype)
        rot6d_pred = rot6d_pred_norm * std_rot + mean_rot
        rot6d_gt = rot6d_gt_norm * std_rot + mean_rot

        trans_pred = self._traj_pos_denorm(traj_pred_norm)
        trans_gt = self._traj_pos_denorm(traj_gt_norm)

        d18_pred = split_motion(trans_pred, rot6d_pred, self.smpl, 22)
        d18_gt = split_motion(trans_gt, rot6d_gt, self.smpl, 22)

        return {
            "d18_pred": d18_pred,
            "d18_gt": d18_gt,
            "rot6d_pred": rot6d_pred,
            "rot6d_gt": rot6d_gt,
            "trans_pred": trans_pred,
            "trans_gt": trans_gt,
            "roll_masks": roll_masks,
            "sample_steps": sample_steps,
            "timemask": timemask,
        }


class PGenLegOnly(nn.Module):
    """Stage-1 root-and-legs denoiser over 63 normalized features.

    Each of nine joints contributes rot6d plus vertical position y. Joint 0 is
    included, but the branch does not model root x/z trajectory.
    """

    def __init__(self, diff_cfg, model_opt):
        super().__init__()
        self.decoders = nn.ModuleList(
            [STDiffusion(diff_cfg, model_opt, LEG_INPUT_DIM, dmodel=model_opt.d_model)]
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

    def _build_part_kwargs(self, model_kwargs: dict, part_idx: int) -> dict:
        return {"key_padding_mask": model_kwargs["key_padding_mask"]}

    def _extract_legs_features(self, motion_norm: torch.Tensor) -> torch.Tensor:
        # motion_norm: (B,T,22,12) normalized channels.
        rot = motion_norm[:, :, LEG_JOINT_IDS, 6:12]
        y = motion_norm[:, :, LEG_JOINT_IDS, 2:3]
        feat = torch.cat([rot, y], dim=-1)
        return feat.reshape(feat.shape[0], feat.shape[1], LEG_INPUT_DIM)

    @staticmethod
    def _get_single_param(param, name: str):
        if isinstance(param, (list, tuple)):
            if len(param) == 0:
                raise ValueError(f"{name} cannot be empty")
            return param[0]
        return param

    def loss_rollout(self, batch, P, K, t=None, spike_checker=None):
        """Compute the leg-only mixed rollout training objective.

        Args:
            batch: Mapping containing raw ``motions [B,T,22,C]`` and a valid
                ``key_padding_mask [B,T]`` in ``batch["kwargs"]``.
            P: Scalar or sequence whose first value is rollout probability.
            K: Scalar or sequence whose first value is rollout depth.
            t: Optional scalar or sequence whose first value is the timestep.
            spike_checker: Optional monitor or sequence whose first monitor is
                updated from non-rollout samples.

        Returns:
            Tuple ``(total, losses, [sample_steps])``. ``total`` combines flat
            diffusion MSE, vertical-position MSE (weight 2), vertical-velocity
            MSE (weight 1), SO(3) velocity (0.2), and acceleration (0.05).
        """
        x = batch["motions"].clone()
        x = self._normalize_motion(x[:, :, :22, :12])
        x0 = self._extract_legs_features(x)
        B = x0.shape[0]
        model_kwargs = batch["kwargs"]
        timemask = model_kwargs["key_padding_mask"]
        part_kwargs = self._build_part_kwargs(model_kwargs, 0)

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
        y_pred = pred.view(B, -1, len(LEG_JOINT_IDS), LEG_FEAT_DIM_PER_JOINT)[..., 6]
        y_gt = x0.view(B, -1, len(LEG_JOINT_IDS), LEG_FEAT_DIM_PER_JOINT)[..., 6]
        y_mse = compute_mse_loss(y_pred, y_gt, ~timemask)[0]
        if y_pred.shape[1] >= 2:
            y_vel_pred = y_pred[:, 1:] - y_pred[:, :-1]
            y_vel_gt = y_gt[:, 1:] - y_gt[:, :-1]
            vel_valid = timemask[:, 1:] & timemask[:, :-1]
            y_vel_mse = compute_mse_loss(y_vel_pred, y_vel_gt, ~vel_valid)[0]
        else:
            y_vel_mse = y_mse.new_zeros(())
        # Mean absolute error on y for easier scale interpretation.
        y_abs = torch.abs(y_pred - y_gt).mean(dim=-1)  # (B,T)
        valid = timemask.to(dtype=y_abs.dtype)
        y_mae = (y_abs * valid).sum() / valid.sum().clamp_min(1.0)
        rot_mean = self.normalizer.motion_mean[LEG_JOINT_IDS, 6:12].to(device=x.device, dtype=x.dtype)
        rot_std = (
            self.normalizer.motion_std[LEG_JOINT_IDS, 6:12]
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
            + LEG_Y_MSE_LOSS_WEIGHT * y_mse
            + LEG_Y_VEL_MSE_LOSS_WEIGHT * y_vel_mse
            + SO3_VEL_LOSS_WEIGHT * so3_vel
            + SO3_ACC_LOSS_WEIGHT * so3_acc
        )
        losses = {
            "0_diff": loss0,
            "0_y_mse": y_mse,
            "0_y_vel_mse": y_vel_mse,
            "0_y_mae": y_mae,
            "0_so3_vel": so3_vel,
            "0_so3_acc": so3_acc,
        }

        if spike_checker is not None:
            checker = spike_checker[0] if isinstance(spike_checker, (list, tuple)) else spike_checker
            noroll_loss = compute_mse_loss(
                pred[~roll_mask], x0[~roll_mask], ~(timemask[~roll_mask])
            )[0]
            checker.update(noroll_loss.detach().cpu())

        return total_loss, losses, sample_steps

    def export_dec3_compat_state_dict(self):
        """Export leg-only weights under the full PGen lower-branch prefix.

        Returns:
            Checkpoint dictionary with remapped ``decoders.3.*`` tensors and a
            ``legs_feature_spec`` describing joint IDs, channel indices, and
            the 63-dimensional no-trajectory layout.
        """
        compat_state = {}
        prefix_src = "decoders.0."
        prefix_dst = "decoders.3."
        for key, val in self.state_dict().items():
            if key.startswith(prefix_src):
                compat_state[prefix_dst + key[len(prefix_src) :]] = val

        return {
            "state_dict": compat_state,
            "legs_feature_spec": {
                "joint_ids": list(LEG_JOINT_IDS),
                "channels": {"rot6d": [6, 12], "y": 2},
                "dim_per_joint": int(LEG_FEAT_DIM_PER_JOINT),
                "total_dim": int(LEG_INPUT_DIM),
                "no_root_traj": False,
                "no_traj": True,
            },
            "stage2_compat_target": "future_leg_branch_with_root_rot_y_without_traj",
        }


class PGenLegOnlyStage2(PGenLegOnly):
    """Add LoRA and event conditions to the stage-1 leg-only architecture.

    The wrapper preserves the stage-1 feature contract while forwarding
    ``lora_per_layer``, ``gcond``, and ``z_gate`` to its sole decoder.
    """

    def _build_part_kwargs(self, model_kwargs: dict, part_idx: int) -> dict:
        part_kwargs = {"key_padding_mask": model_kwargs["key_padding_mask"]}
        if "lora_per_layer" in model_kwargs:
            part_kwargs["lora_per_layer"] = model_kwargs["lora_per_layer"]
        if "gcond" in model_kwargs:
            part_kwargs["gcond"] = model_kwargs["gcond"]
        if "z_gate" in model_kwargs:
            part_kwargs["z_gate"] = model_kwargs["z_gate"]
        return part_kwargs

    @staticmethod
    def _replace_prefix_keys(state_dict: dict, src_prefix: str, dst_prefix: str) -> dict:
        out = {}
        for key, val in state_dict.items():
            if key.startswith(src_prefix):
                out[dst_prefix + key[len(src_prefix):]] = val
        return out

    def load_stage1_checkpoint(self, ckpt_path: str):
        """Load a stage-1 leg-only checkpoint across supported key layouts.

        Args:
            ckpt_path: Checkpoint containing a raw or nested ``state_dict``.
                Normal ``decoders.0.*``, wrapped, and ``decoders.3.*``
                compatibility exports are considered.

        Raises:
            ValueError: If no candidate contains compatible parameter keys.
            RuntimeError: If selected tensors reveal an incompatible legacy
                feature layout, such as the former eight-joint 56-D branch.
        """
        ckpt = torch.load(ckpt_path, map_location="cpu")
        raw_state = ckpt.get("state_dict", ckpt)
        if not isinstance(raw_state, dict):
            raise ValueError(f"Invalid checkpoint format at {ckpt_path}")

        target_keys = set(self.state_dict().keys())
        candidates = []

        # Raw and prefix-stripped candidates.
        candidates.append(("raw", raw_state))
        stripped = remove_first_prefix(raw_state)
        candidates.append(("remove_first_prefix(raw)", stripped))

        # dec3compat -> dec0 remap candidates.
        map_raw_d3 = self._replace_prefix_keys(raw_state, "decoders.3.", "decoders.0.")
        if map_raw_d3:
            candidates.append(("raw:dec3->dec0", map_raw_d3))

        map_strip_d3 = self._replace_prefix_keys(stripped, "decoders.3.", "decoders.0.")
        if map_strip_d3:
            candidates.append(("strip:dec3->dec0", map_strip_d3))

        # legacy lit-style keys may still carry net.decoders.*
        map_raw_net_d3 = self._replace_prefix_keys(raw_state, "net.decoders.3.", "net.decoders.0.")
        if map_raw_net_d3:
            candidates.append(("raw:net.dec3->net.dec0", map_raw_net_d3))
        map_strip_net_d3 = self._replace_prefix_keys(stripped, "net.decoders.3.", "net.decoders.0.")
        if map_strip_net_d3:
            candidates.append(("strip:net.dec3->net.dec0", map_strip_net_d3))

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
            raise ValueError(f"No compatible stage-1 leg-only weights found in {ckpt_path}")

        try:
            missing, unexpected = self.load_state_dict(best_state, strict=False)
        except RuntimeError as exc:
            raise RuntimeError(
                f"Failed to load stage-1 leg-only checkpoint: {ckpt_path}. "
                f"Current LEG_INPUT_DIM={LEG_INPUT_DIM}, joint_ids={LEG_JOINT_IDS}. "
                "This usually means the checkpoint was trained with the old "
                "8-joint (56-dim) layout."
            ) from exc
        print(f"Loaded stage-1 leg-only checkpoint: {ckpt_path}")
        print(f"Selected state_dict key: {best_name} (match={best_match})")
        print(f"Unexpected keys: {unexpected}")
        print(f"Missing keys: {missing}")

    def freeze_backbone(self):
        set_requires_grad(self, False)

    def _decode_legfeat_to_motion_norm(self, pred_feat: torch.Tensor):
        if pred_feat.shape[-1] != LEG_INPUT_DIM:
            raise ValueError(f"Expected leg feat dim={LEG_INPUT_DIM}, got {pred_feat.shape[-1]}")
        B, T = pred_feat.shape[0:2]
        pred_motion_norm = torch.zeros(
            B,
            T,
            22,
            12,
            device=pred_feat.device,
            dtype=pred_feat.dtype,
        )
        pred_leg = pred_feat.view(B, T, len(LEG_JOINT_IDS), LEG_FEAT_DIM_PER_JOINT)
        pred_motion_norm[:, :, LEG_JOINT_IDS, 6:12] = pred_leg[..., :6]
        pred_motion_norm[:, :, LEG_JOINT_IDS, 2:3] = pred_leg[..., 6:7]
        return pred_motion_norm

    def _denormalize_motion(self, motion_norm: torch.Tensor):
        mean = self.normalizer.motion_mean.to(device=motion_norm.device, dtype=motion_norm.dtype)
        std = self.normalizer.motion_std.to(device=motion_norm.device, dtype=motion_norm.dtype).clamp_min(1e-8)
        mean = mean[..., : motion_norm.shape[-1]]
        std = std[..., : motion_norm.shape[-1]]
        return motion_norm * std + mean

    def forward_test(self, batch, return_raw: bool = False):
        key_padding_mask = batch["kwargs"]["key_padding_mask"]
        _B, _T = key_padding_mask.shape[:2]
        part_kwargs = self._build_part_kwargs(batch["kwargs"], 0)
        pred_feat = self.decoders[0].forward(part_kwargs)
        pred_motion_norm = self._decode_legfeat_to_motion_norm(pred_feat)
        pred_motion = self._denormalize_motion(pred_motion_norm)
        if not return_raw:
            return pred_feat
        return {
            "pred_feat": pred_feat,
            "pred_motion_norm": pred_motion_norm,
            "pred_motion": pred_motion,
        }

    def forward_test_guided(self, batch, judge, guidance_cfg, return_raw: bool = False):
        if guidance_cfg is None:
            raise ValueError("guidance_cfg is required for guided inference.")
        cond_fn = guidance_cfg.get("cond_fn", None)
        if cond_fn is None:
            raise ValueError("guidance_cfg['cond_fn'] is required for guided inference.")
        if judge is None:
            raise ValueError("judge is required for guided inference.")

        key_padding_mask = batch["kwargs"]["key_padding_mask"]
        _B, _T = key_padding_mask.shape[:2]
        part_kwargs = self._build_part_kwargs(batch["kwargs"], 0)
        cond_fn_with_grad = bool(guidance_cfg.get("cond_fn_with_grad", True))
        pred_feat = self.decoders[0].forward_guided(
            part_kwargs,
            cond_fn=cond_fn,
            cond_fn_with_grad=cond_fn_with_grad,
        )
        pred_motion_norm = self._decode_legfeat_to_motion_norm(pred_feat)
        pred_motion = self._denormalize_motion(pred_motion_norm)
        if not return_raw:
            return pred_feat
        return {
            "pred_feat": pred_feat,
            "pred_motion_norm": pred_motion_norm,
            "pred_motion": pred_motion,
        }


class PGenHybridLegOnly(nn.Module):
    """Combine legacy upper-body decoders with a leg-only lower branch.

    Decoders 0/1/2 come from stage-1 PGen, while decoder 3 comes from
    :class:`PGenLegOnly` and emits root/leg rot6d plus y. This inference-only
    class intentionally exposes no training objective.
    """

    def __init__(self, diff_cfg, model_opt):
        super().__init__()
        self.decoders = nn.ModuleList()
        self.decoders.append(STDiffusion(diff_cfg, model_opt, 30, dmodel=model_opt.d_model))
        self.decoders.append(STDiffusion(diff_cfg, model_opt, 24, dmodel=model_opt.d_model))
        self.decoders.append(STDiffusion(diff_cfg, model_opt, 24, dmodel=model_opt.d_model))
        self.decoders.append(STDiffusion(diff_cfg, model_opt, LEG_INPUT_DIM, dmodel=model_opt.d_model))
        self.smpl = SMPLJoint('models/SMPLX_NEUTRAL.npz')
        self.normalizer = MotionNormalizer('human3d')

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

    def _traj_pos_denorm(self, traj_norm: torch.Tensor) -> torch.Tensor:
        mean_pos = self.normalizer.motion_mean[0, :3].to(device=traj_norm.device, dtype=traj_norm.dtype)
        std_pos = self.normalizer.motion_std[0, :3].to(device=traj_norm.device, dtype=traj_norm.dtype)
        return traj_norm * std_pos + mean_pos

    @staticmethod
    def _pick_state_dict_for_model(state_dict: dict, model_keys: set):
        stripped = remove_first_prefix(state_dict)
        raw_match = len(model_keys & set(state_dict.keys()))
        stripped_match = len(model_keys & set(stripped.keys()))
        return stripped if stripped_match > raw_match else state_dict

    @staticmethod
    def _normalize_decoder_key(key: str) -> str:
        candidate = key
        for _ in range(6):
            if candidate.startswith("decoders."):
                return candidate
            if "." not in candidate:
                break
            candidate = candidate.split(".", 1)[1]
        return key

    def _load_by_mapping(self, src_state: dict, map_fn):
        model_state = self.state_dict()
        mapped = {}
        skipped_shape = 0
        skipped_not_found = 0
        for key, val in src_state.items():
            dst_key = map_fn(key)
            if dst_key is None:
                continue
            if dst_key not in model_state:
                skipped_not_found += 1
                continue
            if model_state[dst_key].shape != val.shape:
                skipped_shape += 1
                continue
            mapped[dst_key] = val
        if not mapped:
            raise ValueError(
                "No compatible parameters to load after mapping. "
                f"skipped_shape={skipped_shape}, skipped_not_found={skipped_not_found}"
            )
        missing, unexpected = self.load_state_dict(mapped, strict=False)
        return {
            "loaded": len(mapped),
            "skipped_shape": skipped_shape,
            "skipped_not_found": skipped_not_found,
            "missing": len(missing),
            "unexpected": len(unexpected),
        }

    def load_upper3_checkpoint(self, ckpt_path: str):
        """Load shape-compatible upper-body decoder tensors from stage-1 PGen.

        Args:
            ckpt_path: PyTorch checkpoint with raw or nested ``state_dict``.

        Returns:
            Mapping/load statistics for decoders 0, 1, and 2.

        Raises:
            ValueError: If the checkpoint schema or mapped key set is invalid.
        """
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state_dict = ckpt.get("state_dict", ckpt)
        if not isinstance(state_dict, dict):
            raise ValueError(f"Invalid checkpoint format at {ckpt_path}")
        state_dict = self._pick_state_dict_for_model(state_dict, set(self.state_dict().keys()))

        def map_fn(key: str):
            k = self._normalize_decoder_key(key)
            if k.startswith("decoders.0.") or k.startswith("decoders.1.") or k.startswith("decoders.2."):
                return k
            return None

        stat = self._load_by_mapping(state_dict, map_fn)
        print(f"[PGenHybridLegOnly] loaded upper3 from: {ckpt_path}")
        print(stat)
        return stat

    def load_legonly_checkpoint(self, ckpt_path: str):
        """Load the hybrid lower branch from a leg-only checkpoint.

        Args:
            ckpt_path: Checkpoint using ``decoders.0.*``, wrapped
                ``net.decoders.0.*``, or compatibility ``decoders.3.*`` keys.

        Returns:
            Mapping/load statistics for decoder 3.

        Raises:
            ValueError: If the checkpoint schema or mapped key set is invalid.
        """
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state_dict = ckpt.get("state_dict", ckpt)
        if not isinstance(state_dict, dict):
            raise ValueError(f"Invalid checkpoint format at {ckpt_path}")

        def map_fn(key: str):
            k = self._normalize_decoder_key(key)
            if k.startswith("decoders.3."):
                return k
            if k.startswith("decoders.0."):
                return "decoders.3." + k[len("decoders.0."):]
            return None

        stat = self._load_by_mapping(state_dict, map_fn)
        print(f"[PGenHybridLegOnly] loaded legonly decoder from: {ckpt_path}")
        print(stat)
        return stat

    def _build_part_kwargs(self, model_kwargs: dict):
        return [{"key_padding_mask": model_kwargs["key_padding_mask"]} for _ in range(4)]

    def forward_test(self, batch, return_raw: bool = False):
        """Sample hybrid branches and reconstruct full-body joint features.

        Args:
            batch: Mapping with valid-frame mask ``batch["kwargs"]
                ["key_padding_mask"] [B,T]`` and optional raw ``motions``.
            return_raw: Return reconstruction intermediates when true.

        Returns:
            By default, d18 motion from :func:`split_motion`. With raw output,
            returns d18, normalized/denormalized rot6d, translation, normalized
            leg y, and booleans reporting whether root/trajectory came from the
            input. If motion is absent, root trajectory uses normalized zeros.
        """
        key_padding_mask = batch["kwargs"]["key_padding_mask"]
        B, T = key_padding_mask.shape[:2]
        part_kwargs = self._build_part_kwargs(batch["kwargs"])

        spin = self.decoders[0].forward(part_kwargs[0]).reshape(B, T, 5, 6)
        lhand = self.decoders[1].forward(part_kwargs[1]).reshape(B, T, 4, 6)
        rhand = self.decoders[2].forward(part_kwargs[2]).reshape(B, T, 4, 6)
        legs_feat = self.decoders[3].forward(part_kwargs[3])
        if legs_feat.shape[-1] != LEG_INPUT_DIM:
            raise ValueError(
                f"Expected leg-only decoder output dim {LEG_INPUT_DIM}, got {legs_feat.shape[-1]}"
            )
        legs_feat = legs_feat.reshape(B, T, len(LEG_JOINT_IDS), LEG_FEAT_DIM_PER_JOINT)
        legs_rot = legs_feat[..., :6]
        legs_y = legs_feat[..., 6]

        device = spin.device
        dtype = spin.dtype
        rot6d_norm = torch.zeros(B, T, 22, 6, device=device, dtype=dtype)
        rot6d_norm[:, :, [3, 6, 9, 12, 15], :] = spin
        rot6d_norm[:, :, [14, 17, 19, 21], :] = lhand
        rot6d_norm[:, :, [13, 16, 18, 20], :] = rhand
        rot6d_norm[:, :, LEG_JOINT_IDS, :] = legs_rot

        root_from_input = False
        traj_from_input = False
        if "motions" in batch and batch["motions"] is not None:
            x = batch["motions"][:, :, :22, :12]
            x = self._normalize_motion(x.to(device=device, dtype=dtype))
            # If root is not predicted by leg decoder, fallback to input root rotation.
            if 0 not in LEG_JOINT_IDS:
                rot6d_norm[:, :, 0, :] = x[:, :, 0, 6:12]
                root_from_input = True
            traj_norm = x[:, :, 0, :3]
            traj_from_input = True
        else:
            traj_norm = torch.zeros(B, T, 3, device=device, dtype=dtype)

        mean_rot = self.normalizer.motion_mean[:, 6:12].to(device=device, dtype=dtype)
        std_rot = self.normalizer.motion_std[:, 6:12].to(device=device, dtype=dtype)
        rot6d = rot6d_norm * std_rot + mean_rot
        trans = self._traj_pos_denorm(traj_norm)
        d18pre = split_motion(trans, rot6d, self.smpl, 22)

        if not return_raw:
            return d18pre
        return {
            "d18pre": d18pre,
            "rot6d_norm": rot6d_norm,
            "rot6d": rot6d,
            "trans": trans,
            "legs_y_norm": legs_y,
            "root_from_input": root_from_input,
            "traj_from_input": traj_from_input,
        }


class PGenStage2(PGen):
    """Add event conditioning and active-part filtering to stage-1 PGen.

    This stage preserves decoder order ``[spine, lhand, rhand, lower]`` while
    forwarding LoRA, global conditions, and gates per branch.
    """

    def _build_part_kwargs(self, model_kwargs: dict, part_idx: int) -> dict:
        part_kwargs = {
            "key_padding_mask": model_kwargs["key_padding_mask"],
        }
        gcond_per_part = model_kwargs.get("gcond_per_part", None)
        if gcond_per_part is not None:
            if not isinstance(gcond_per_part, (list, tuple)):
                raise ValueError("gcond_per_part must be list/tuple with length equal to decoder count.")
            if len(gcond_per_part) != len(self.decoders):
                raise ValueError(
                    f"Expected gcond_per_part length {len(self.decoders)}, got {len(gcond_per_part)}"
                )
            g_part = gcond_per_part[part_idx]
            if g_part is not None:
                part_kwargs["gcond"] = g_part
        elif "gcond" in model_kwargs:
            part_kwargs["gcond"] = model_kwargs["gcond"]
        if "z_gate" in model_kwargs:
            part_kwargs["z_gate"] = model_kwargs["z_gate"]
        lora_all = model_kwargs.get("lora_per_layer", None)
        if lora_all is not None:
            if len(lora_all) != len(self.decoders):
                raise ValueError(
                    f"Expected lora_per_layer for {len(self.decoders)} parts, got {len(lora_all)}"
                )
            part_kwargs["lora_per_layer"] = lora_all[part_idx]
        return part_kwargs

    def load_leg_decoder_checkpoint(self, ckpt_path: str, target_decoder_idx: int = 3):
        """Load leg-only weights through the stage-1 compatibility mapper."""
        return super().load_leg_decoder_checkpoint(
            ckpt_path=ckpt_path, target_decoder_idx=target_decoder_idx
        )

    def load_stage1_checkpoint(self, ckpt_path: str):
        """Load whichever raw or one-prefix-stripped stage-1 state matches best.

        Args:
            ckpt_path: Checkpoint containing a raw or nested ``state_dict``.

        Raises:
            ValueError: If the loaded object does not contain a dictionary.

        Notes:
            Loading is non-strict so stage-2 conditioning parameters remain at
            their initialized values when absent from the stage-1 checkpoint.
        """
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state_dict = ckpt.get("state_dict", ckpt)
        if not isinstance(state_dict, dict):
            raise ValueError(f"Invalid checkpoint format at {ckpt_path}")

        net_keys = set(self.state_dict().keys())
        raw_keys = set(state_dict.keys())
        stripped = remove_first_prefix(state_dict)
        stripped_keys = set(stripped.keys())

        raw_match = len(net_keys & raw_keys)
        stripped_match = len(net_keys & stripped_keys)
        best_state = stripped if stripped_match > raw_match else state_dict
        selected = "remove_first_prefix(state_dict)" if stripped_match > raw_match else "state_dict"

        missing, unexpected = self.load_state_dict(best_state, strict=False)
        print(f"Loaded stage-1 checkpoint: {ckpt_path}")
        print(f"Selected state_dict key: {selected} (raw_match={raw_match}, stripped_match={stripped_match})")
        print(f"Unexpected keys when loading diffnet: {unexpected}")
        print(f"Missing keys when loading diffnet: {missing}")

    def freeze_backbone(self):
        set_requires_grad(self, False)

    def loss_rollout(self, batch, P, K, t=None):
        x = batch['motions'].clone()
        #0:3global position,3:6 global velocity,6:12 rot6d
        x = self._normalize_motion(x[:, :, :22, :12])
        B,T = x.shape[0:2]
        partlst = [
            [3, 6, 9, 12, 15],
            [14, 17, 19, 21],
            [13, 16, 18, 20],
            [2, 5, 8, 11,1, 4, 7, 10,0]
        ]
        spin = x[:,:,partlst[0],6:12].reshape(B,T,5*6)
        lhand = x[:,:,partlst[1],6:12].reshape(B,T,4*6)
        rhand = x[:,:,partlst[2],6:12].reshape(B,T,4*6)
        legs = x[:,:,partlst[3],6:12].reshape(B,T,9*6)
        legs = torch.cat([legs,x[:,:,0,:3]],dim=-1)
        startlst = [spin,lhand,rhand,legs]
        model_kwargs = batch['kwargs']
        timemask = model_kwargs['key_padding_mask']  #(B,T), True means valid
        disable_so3_loss = bool(model_kwargs.get("disable_so3_loss", False))
        active_parts = model_kwargs.get("active_parts", None)
        if active_parts is None:
            active_parts = [True] * len(self.decoders)
        elif torch.is_tensor(active_parts):
            active_parts = active_parts.detach().cpu().view(-1).tolist()
        else:
            active_parts = list(active_parts)
        if len(active_parts) != len(self.decoders):
            raise ValueError(
                f"Expected active_parts length {len(self.decoders)}, got {len(active_parts)}"
            )
        active_parts = [bool(v) for v in active_parts]
        gpmask = batch['gpmask'] if 'gpmask' in batch else None
        if gpmask is None:
            gp7 = None
        else:
            legs = ((gpmask[:,3]+gpmask[:,4]+gpmask[:,5])>0).unsqueeze(1).repeat(1,4) #(B,4)
            gp7 = torch.cat([gpmask[:,0:3],legs],dim=1).bool()  #(B,7)
        loss = {}
        total = 0.0
        lst = [None] * len(self.decoders)
        base_timemask = timemask
        for i,decoder in enumerate(self.decoders):
            if not active_parts[i]:
                continue
            part_kwargs = self._build_part_kwargs(model_kwargs, i)
            roll_mask = torch.bernoulli(torch.full((B,), P[i], device=x.device, dtype=torch.float32)).bool()
            x0 = startlst[i]
            pred = torch.zeros_like(x0)
            if gp7 is not None and gp7[:,i].sum() == 0:
                continue
            # Build per-part mask without contaminating other parts.
            if gp7 is not None:
                part_timemask = base_timemask & gp7[:,i:i+1]
            else:
                part_timemask = base_timemask
            if roll_mask.any():
                t_roll = None
                if t is not None:
                    if isinstance(t, (list, tuple)):
                        t_roll = t[i]
                    else:
                        t_roll = t
                rollout, samplestep = decoder.forward_test(x0, K[i], part_kwargs, t=t_roll)
                lst[i] = samplestep
                pred[roll_mask] = rollout[roll_mask]
            if (~roll_mask).any():
                t_i = None
                if t is not None:
                    if isinstance(t, (list, tuple)):
                        t_i = t[i] if i < len(t) else None
                    else:
                        t_i = t
                terms, _ = decoder.compute_logit(x0, part_kwargs, t=t_i)
                pred[~roll_mask] = terms['pred'][~roll_mask]
            target = x0
            if disable_so3_loss:
                so3_vel = pred.new_zeros(())
                so3_acc = pred.new_zeros(())
            else:
                so3_vel, so3_acc = _compute_so3_temporal_losses(pred, target, part_timemask, i)
                total += SO3_VEL_LOSS_WEIGHT * so3_vel + SO3_ACC_LOSS_WEIGHT * so3_acc
            loss[(str(i)+'_so3_vel')] = so3_vel
            loss[(str(i)+'_so3_acc')] = so3_acc
            loss[(str(i)+'_diff')] = compute_mse_loss(pred, target, ~part_timemask)[0]
            total += loss[(str(i)+'_diff')]
        return total, loss ,lst
