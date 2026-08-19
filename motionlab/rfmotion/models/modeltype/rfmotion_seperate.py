"""Rectified-flow motion model with separate source and target conditioning.

The model supports text generation, source-conditioned editing, spatial hints,
inbetweening, and style transfer.  It trains a velocity field between clean
motion features (or VAE latents) and Gaussian noise, then integrates that field
with a discrete flow-matching scheduler at evaluation and demo time.
"""

import numpy as np
import torch
import time
import math
import itertools
import random

from torch.optim import AdamW
from torchmetrics import MetricCollection

from .base import BaseModel
from rfmotion.config import instantiate_from_config
from rfmotion.models.losses.rfmotion import RFMotionLosses
from rfmotion.models.modeltype.base import BaseModel
from rfmotion.models.operator.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler
from rfmotion.utils.temos_utils import lengths_to_mask, lengths_to_query_mask

class RFMOTION_SEPERATE(BaseModel):
    """Train and evaluate the separately conditioned RFMotion variant.

    The configured ``condition_type`` selects one of several conditioning
    contracts: text and hint modes use two classifier-free-guidance branches,
    while source-text and source-hint modes use three branches to distinguish
    unconditional, source-only, and fully conditioned predictions.  Motion
    tensors use the feature layout supplied by ``datamodule`` and have shape
    ``[batch, frames, features]`` unless a method explicitly requests joint
    coordinates.

    Training is split into a VAE stage and a rectified-flow diffusion stage.
    When the VAE ablation is disabled, motion features are used directly as the
    diffusion state.
    """

    def __init__(self, cfg, datamodule, **kwargs):
        super().__init__()
        self.datamodule = datamodule
        self.cfg = cfg
    
        self.stage = cfg.TRAIN.STAGE
        self.is_vae = cfg.TRAIN.ABLATION.VAE
        self.debug = cfg.DEBUG
        self.nfeats = cfg.DATASET.NFEATS
        self.njoints = cfg.DATASET.NJOINTS
        self.token_dim = cfg.model.token_dim
        self.ln_sampling = cfg.TRAIN.ABLATION.LN_Sampling
        self.warm_up = cfg.TRAIN.ABLATION.WARM_UP
        self.is_hint_guidance = cfg.TRAIN.ABLATION.HINT_GUIDANCE
        self.condition_type = cfg.model.condition_type

        if self.is_vae:
            if "mld" in cfg.model.motion_vae.target:
                self.vae_type = 'mld'
            elif "rfmotion" in cfg.model.motion_vae.target:
                if "native" in cfg.model.motion_vae.target:
                    self.vae_type = 'rfmotion_native'
                elif "seperate" in cfg.model.motion_vae.target:
                    self.vae_type = 'rfmotion_seperate'

            self.vae = instantiate_from_config(cfg.model.motion_vae)
            if self.stage == "diffusion":  # Don't train the motion encoder and decoder
                self.vae.training = False
                for p in self.vae.parameters():
                    p.requires_grad = False
        else:
            self.vae_type = 'no'
        
        self.denoiser = instantiate_from_config(cfg.model.denoiser)
        self.predict_type = "v_prediction"
        self.scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=cfg.model.noise_scheduler.params.num_train_timesteps)
        self.noise_scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=cfg.model.noise_scheduler.params.num_train_timesteps)
        self.text_encoder = instantiate_from_config(cfg.model.text_encoder)
        if self.condition_type == "style":
            self.get_style_encoder(cfg)
            self.get_content_encoder(cfg)
            self.get_style_test_dataset(cfg)
        else:
            self.style_encoder = None
            self.content_encoder = None
            self.test_content_feats = None
            self.test_content_lengths = []
            self.test_style_feats = None
            self.test_style_lengths = []
        self.configure_conditions_prob_and_scale(cfg, condition_type=self.condition_type)
        self.boundary_replace_prob = float(getattr(cfg.model, "boundary_replace_prob", 0.0))
        # Inpainting training augmentation (fullseq inpaint task)
        self.inpaint_train_prob = float(getattr(cfg.model, "inpaint_train_prob", 0.0))
        self.inpaint_train_min_context = int(getattr(cfg.model, "inpaint_train_min_context", 8))
        self.inpaint_train_min_frames = int(getattr(cfg.model, "inpaint_train_min_frames", 8))
        self.inpaint_train_max_ratio = float(getattr(cfg.model, "inpaint_train_max_ratio", 0.8))
        # When True, inpaint steps condition on the CLEAN known frames via the (idle)
        # source branch — known frames are fed as a full-length clean motion with a
        # source_mask marking the known region, so they join the MMDiT joint attention
        # at position-aligned ROPE (arbitrary inbetween region). When False, fall back
        # to the legacy masked-loss-only behaviour.
        self.inpaint_source_cond = bool(getattr(cfg.model, "inpaint_source_cond", False))
        self.integrated_verb_lora_enabled = self._integrated_verb_lora_enabled()
        if self.integrated_verb_lora_enabled:
            self._initialize_integrated_verb_lora()
        
        self.optimizer = AdamW(lr=cfg.TRAIN.OPTIM.LR,params=self.parameters())
        self.metrics_dict = list(cfg.METRIC.TYPE)
        self.configure_metrics()
        if self.metrics_dict:
            self.get_t2m_evaluator(cfg)
        self._losses = MetricCollection({split: RFMotionLosses(vae=self.is_vae, mode="xyz", cfg=cfg, prediction_type=self.predict_type) for split in ["losses_train", "losses_test", "losses_val"]})
        self.losses = {key: self._losses["losses_" + key] for key in ["train", "test", "val"]}

    def _get_integrated_verb_lora_cfg(self):
        return getattr(self.cfg, "INTEGRATED_VERB_LORA", None)

    def _integrated_verb_lora_enabled(self):
        integrated_cfg = self._get_integrated_verb_lora_cfg()
        return bool(getattr(integrated_cfg, "ENABLED", False))

    def _get_integrated_train_verbs(self):
        """Collect the sorted routing vocabulary for integrated verb LoRA.

        Returns:
            A sorted list of distinct, non-empty verb strings read from
            ``datamodule.train_dataset.items``.

        Raises:
            AttributeError: If the training dataset does not expose ``items``.
            ValueError: If no dictionary item contains a non-empty ``verb``.
        """
        train_dataset = getattr(self.datamodule, "train_dataset")
        items = getattr(train_dataset, "items", None)
        if items is None:
            raise AttributeError("Integrated verb LoRA training requires dataset.items on the training dataset.")
        verbs = sorted(
            {
                str(item.get("verb", "")).strip()
                for item in items
                if isinstance(item, dict) and str(item.get("verb", "")).strip()
            }
        )
        if not verbs:
            raise ValueError("Integrated verb LoRA training found no non-empty verbs in the training dataset.")
        return verbs

    def _initialize_integrated_verb_lora(self):
        """Create one denoiser LoRA route per verb in the training dataset.

        The rank, initialization scale, and inference scale come from
        ``cfg.INTEGRATED_VERB_LORA``.  Building the bank during model
        initialization keeps the parameter set stable before the optimizer is
        constructed.

        Raises:
            ValueError: If the configured conditioning mode is not ``text`` or
                ``source_text``.
            AttributeError: If the denoiser lacks ``build_verb_lora_bank`` or
                the training dataset lacks the required verb metadata.
        """
        if self.condition_type not in {"source_text", "text"}:
            raise ValueError("Integrated verb LoRA stage1 currently supports only text or source_text condition_type.")
        if not hasattr(self.denoiser, "build_verb_lora_bank"):
            raise AttributeError("Denoiser does not expose build_verb_lora_bank required for integrated stage1.")

        integrated_cfg = self._get_integrated_verb_lora_cfg()
        self.denoiser.build_verb_lora_bank(
            verbs=self._get_integrated_train_verbs(),
            rank=int(getattr(integrated_cfg, "RANK", 16)),
            init_scale=float(getattr(integrated_cfg, "INIT_SCALE", 0.02)),
            scale=float(getattr(integrated_cfg, "SCALE", 1.0)),
        )

    def _normalize_batch_verb_labels(self, verb_labels, expected_batch_size=None):
        """Normalize and validate optional per-sample LoRA routing labels.

        Args:
            verb_labels: Iterable of values convertible to strings, or ``None``
                to disable per-sample routing for this call.
            expected_batch_size: Optional required number of labels.

        Returns:
            A list of stripped, non-empty strings, or ``None``.

        Raises:
            ValueError: If the label count differs from ``expected_batch_size``
                or any normalized label is empty.
        """
        if verb_labels is None:
            return None
        normalized = [str(verb).strip() for verb in verb_labels]
        if expected_batch_size is not None and len(normalized) != int(expected_batch_size):
            raise ValueError(
                f"Expected {expected_batch_size} verb labels, got {len(normalized)}"
            )
        if any(not verb for verb in normalized):
            raise ValueError("Integrated verb LoRA routing requires every sample to have a non-empty verb label.")
        return normalized

    def _get_batch_verb_labels(self, batch):
        if not self.integrated_verb_lora_enabled:
            return None
        if "verb" not in batch:
            raise KeyError("Integrated verb LoRA training requires batch['verb'].")
        return self._normalize_batch_verb_labels(batch["verb"], expected_batch_size=len(batch["verb"]))

    @staticmethod
    def _repeat_verb_labels(verb_labels, repeats: int):
        if verb_labels is None:
            return None
        if int(repeats) <= 1:
            return list(verb_labels)
        return list(verb_labels) * int(repeats)

    def _sample_inpaint_train_mask(self, target_lengths, T_max: int, device, rng=None) -> torch.Tensor:
        """Sample one contiguous unknown interval per sequence for inpainting.

        The interval leaves at least ``inpaint_train_min_context`` valid frames
        at both ends.  Its length is sampled inclusively from
        ``inpaint_train_min_frames`` through the configured maximum ratio.  A
        sequence too short to satisfy those constraints is treated as ordinary
        generation by marking all of its valid frames unknown.

        Args:
            target_lengths: Sequence of ``B`` valid lengths in frames.
            T_max: Padded sequence length in frames.
            device: Device on which to allocate the mask.
            rng: Optional ``numpy.random.RandomState``.  Validation supplies a
                seeded instance; training uses NumPy's global generator.

        Returns:
            A ``float32`` tensor of shape ``[B, T_max]`` on ``device``.  Ones
            mark unknown frames included in the loss, and zeros mark known or
            padded frames.
        """
        randint = (rng.randint if rng is not None else np.random.randint)
        B = len(target_lengths)
        min_ctx = self.inpaint_train_min_context
        min_msk = self.inpaint_train_min_frames
        mask = torch.zeros((B, T_max), dtype=torch.float32, device=device)
        for b in range(B):
            T = int(target_lengths[b])
            if T < 2 * min_ctx + min_msk:
                mask[b, :T] = 1.0
                continue
            available = T - 2 * min_ctx
            max_msk = max(min_msk, int(available * self.inpaint_train_max_ratio))
            mask_len = int(randint(min_msk, max_msk + 1))
            max_start = T - min_ctx - mask_len
            a_start = int(randint(min_ctx, max(min_ctx + 1, max_start + 1)))
            a_end = min(a_start + mask_len, T)
            mask[b, a_start:a_end] = 1.0
        return mask

    def _build_inpaint_tensors(self, target_motion_z, target_lengths, rng=None):
        """Optionally turn a training batch into an inbetweening objective.

        Args:
            target_motion_z: Clean diffusion states of shape ``[B, T, D]``.
            target_lengths: Sequence of ``B`` valid lengths in frames (or latent
                steps when a VAE is active).
            rng: Optional ``numpy.random.RandomState`` controlling both the
                batch-level decision and interval sampling.

        Returns:
            A tuple ``(apply, source_motion, source_mask, target_mask)``.  The
            first item records whether augmentation was selected.  When clean
            source conditioning is enabled, ``source_motion`` is the input
            tensor, ``source_mask`` is boolean ``[B, T]`` and true at known
            frames, and ``target_mask`` is float ``[B, T]`` and one at unknown
            loss frames.  Without clean conditioning, only ``target_mask`` is
            returned.  All optional tensors are ``None`` when augmentation is
            not selected.

        Notes:
            Reusing the full clean sequence preserves frame indices for the
            source branch's rotary positions; ``source_mask`` alone controls
            which frames are visible.
        """
        rand = (rng.rand if rng is not None else np.random.rand)
        if self.inpaint_train_prob <= 0 or float(rand()) >= self.inpaint_train_prob:
            return False, None, None, None

        T = target_motion_z.shape[1]
        device = target_motion_z.device
        unknown = self._sample_inpaint_train_mask(target_lengths, T, device, rng=rng)  # [B,T] 1=unknown
        if not self.inpaint_source_cond:
            # Legacy: masked-loss only, no clean-known conditioning.
            return True, None, None, unknown

        valid = lengths_to_mask(target_lengths, device, max_len=T).to(unknown.dtype)  # [B,T]
        known = valid * (1.0 - unknown)  # [B,T] 1=known context frames
        if float(known.sum().item()) <= 0:
            # Degenerate (all-unknown / too short) → pure generation, no source.
            return True, None, None, unknown
        # source = the SAME clean motion (full length); source_mask selects the known
        # region. ROPE for the source branch is sequential 0..T-1, so it position-aligns
        # with the main motion frames — known frames condition the unknown ones at the
        # correct relative positions for an arbitrary inbetween region.
        source_motion = target_motion_z
        source_mask = known.bool()
        return True, source_motion, source_mask, unknown

    def _build_prefix_inpaint_velocity(self, noisy_latents, prefix_motion, prefix_lengths):
        """Build a fixed prefix trajectory for every reverse-flow step.

        Args:
            noisy_latents: Initial diffusion noise of shape ``[B, T, D]``.
            prefix_motion: Clean prefix features of shape ``[B, P, D]``.
                Values are cast to the noise tensor's dtype and device.
            prefix_lengths: Sequence of ``B`` valid prefix lengths in frames;
                each value is clipped to ``[0, P]``.

        Returns:
            A tuple containing the constant velocity ``noise - clean``, a
            boolean mask expanded to ``[B, T, D]``, and the zero-padded clean
            prefix tensor, all on the noise tensor's device.

        Raises:
            ValueError: If VAE latents or a non-text conditioning mode are in
                use, batch sizes differ, or ``P`` exceeds ``T``.
        """
        if self.is_vae:
            raise ValueError("Prefix inpainting currently supports only no-VAE diffusion states.")
        if self.condition_type != "text":
            raise ValueError("Prefix inpainting reverse currently supports only text condition_type.")

        batch_size, seq_len, _ = noisy_latents.shape
        prefix_lengths = [max(0, min(int(length), int(prefix_motion.shape[1]))) for length in prefix_lengths]
        if len(prefix_lengths) != batch_size:
            raise ValueError(f"Expected {batch_size} prefix lengths, got {len(prefix_lengths)}")
        if prefix_motion.shape[0] != batch_size:
            raise ValueError(
                f"Prefix motion batch size {prefix_motion.shape[0]} does not match noisy latents {batch_size}"
            )
        if prefix_motion.shape[1] > seq_len:
            raise ValueError(
                f"Prefix motion length {prefix_motion.shape[1]} exceeds reverse sequence length {seq_len}"
            )

        prefix_motion = prefix_motion.to(device=noisy_latents.device, dtype=noisy_latents.dtype)
        prefix_motion_full = torch.zeros_like(noisy_latents)
        prefix_motion_full[:, : prefix_motion.shape[1]] = prefix_motion

        prefix_mask = torch.zeros((batch_size, seq_len), dtype=torch.bool, device=noisy_latents.device)
        if prefix_motion.shape[1] > 0:
            local_prefix_mask = lengths_to_mask(prefix_lengths, noisy_latents.device, max_len=prefix_motion.shape[1])
            prefix_mask[:, : prefix_motion.shape[1]] = local_prefix_mask

        prefix_velocity = noisy_latents - prefix_motion_full
        prefix_mask = prefix_mask.unsqueeze(-1).expand_as(noisy_latents)
        return prefix_velocity, prefix_mask, prefix_motion_full

    def _build_suffix_inpaint_velocity(self, noisy_latents, suffix_motion, suffix_lengths, total_lengths):
        """Build a fixed right-boundary trajectory for reverse-flow steps.

        Args:
            noisy_latents: Initial diffusion noise of shape ``[B, T, D]``.
            suffix_motion: Clean right-boundary features of shape ``[B, S, D]``.
                Values are cast to the noise tensor's dtype and device.
            suffix_lengths: Sequence of ``B`` valid suffix lengths in frames;
                each value is clipped to ``[0, S]``.
            total_lengths: Sequence of ``B`` output lengths in frames, clipped
                to ``[0, T]``.  Each suffix ends at its corresponding output
                endpoint rather than at the padded batch endpoint.

        Returns:
            A tuple containing the constant velocity ``noise - clean``, a
            boolean mask expanded to ``[B, T, D]``, and the clean suffix placed
            in a zero-padded full-length tensor.

        Raises:
            ValueError: If VAE latents or a non-text conditioning mode are in
                use.
        """
        if self.is_vae:
            raise ValueError("Suffix inpainting currently supports only no-VAE diffusion states.")
        if self.condition_type != "text":
            raise ValueError("Suffix inpainting reverse currently supports only text condition_type.")

        batch_size, seq_len, feat_dim = noisy_latents.shape
        suffix_lengths = [max(0, min(int(length), int(suffix_motion.shape[1]))) for length in suffix_lengths]
        total_lengths  = [max(0, min(int(tl), seq_len)) for tl in total_lengths]

        suffix_motion = suffix_motion.to(device=noisy_latents.device, dtype=noisy_latents.dtype)
        suffix_motion_full = torch.zeros_like(noisy_latents)
        suffix_mask = torch.zeros((batch_size, seq_len), dtype=torch.bool, device=noisy_latents.device)

        for b in range(batch_size):
            slen = suffix_lengths[b]
            tlen = total_lengths[b]
            if slen <= 0 or tlen <= 0:
                continue
            start = max(0, tlen - slen)
            end   = tlen
            actual = min(slen, end - start, suffix_motion.shape[1])
            if actual <= 0:
                continue
            suffix_motion_full[b, start:start + actual] = suffix_motion[b, :actual]
            suffix_mask[b, start:start + actual] = True

        suffix_velocity = noisy_latents - suffix_motion_full
        suffix_mask = suffix_mask.unsqueeze(-1).expand_as(noisy_latents)
        return suffix_velocity, suffix_mask, suffix_motion_full

    def diffusion_reverse(self, stage,
                          target_motion, target_lengths, target_lengths_z,
                          source_motion=None, source_lengths=None, source_lengths_z=None,
                          text=None, text_lengths=None,
                          hint=None, hint_lengths=None, hint_masks=None,
                          content=None, content_lengths=None,
                          style=None, style_lengths=None, verb_labels=None,
                          inpaint_prefix_motion=None, inpaint_prefix_lengths=None,
                          inpaint_suffix_motion=None, inpaint_suffix_lengths=None,):
        """Integrate the learned velocity field from noise to a motion state.

        Args:
            stage: ``"eval"`` selects ``num_eval_steps``; every other value
                selects ``num_demo_steps``.
            target_motion: Shape template of ``[B, T, D]`` on the sampling
                device.  Its values are not used to initialize the trajectory.
            target_lengths: Sequence of ``B`` valid output lengths in frames.
            target_lengths_z: Corresponding lengths in diffusion-state steps.
            source_motion: Optional source states of shape ``[B, S, D]`` for
                source-conditioned modes.
            source_lengths: Optional source lengths in frames.
            source_lengths_z: Optional source lengths in latent steps.
            text: Optional encoded text condition, already expanded to the
                classifier-free-guidance batch layout.
            text_lengths: Optional valid text-token lengths for that layout.
            hint: Optional normalized joint hints of shape ``[G*B, T, 66]``,
                where ``G`` is the guidance branch count.
            hint_lengths: Optional visibility mask of shape ``[G*B, T]``.
            hint_masks: Optional boolean spatial mask of shape
                ``[B, T, 22, 3]`` used only by gradient hint guidance.
            content: Optional encoded content tokens for style transfer.
            content_lengths: Optional valid content-token lengths.
            style: Optional encoded style tokens.
            style_lengths: Optional valid style-token lengths.
            verb_labels: Optional ``B``-element verb route list for integrated
                LoRA.  It is repeated to match guidance branches internally.
            inpaint_prefix_motion: Optional clean prefix of shape ``[B, P, D]``.
            inpaint_prefix_lengths: Required valid lengths when a prefix is
                supplied.
            inpaint_suffix_motion: Optional clean suffix of shape ``[B, S, D]``.
            inpaint_suffix_lengths: Required valid lengths when a suffix is
                supplied.

        Returns:
            The final diffusion state of shape ``[B, T, D]`` on the target
            device.  Prefix and suffix positions follow their clean boundary
            trajectories throughout integration.

        Raises:
            ValueError: If only one member of a boundary-motion/length pair is
                provided, or boundary inpainting is incompatible with the
                configured VAE or conditioning mode.

        Notes:
            Text, hint, inbetween, and style modes use two guidance branches.
            Source-text and source-hint modes use three branches: dropped-all,
            source-only, and fully conditioned.
        """
        verb_labels = self._normalize_batch_verb_labels(verb_labels, expected_batch_size=target_motion.shape[0])
        noise = torch.randn_like(target_motion, device=target_motion.device,dtype=torch.float,)
        noisy_latents = noise.clone()
        num_inference_steps = self.cfg.model.scheduler.num_eval_steps if stage == "eval" else self.cfg.model.scheduler.num_demo_steps
        self.scheduler.set_timesteps(num_inference_steps=num_inference_steps, device=target_motion.device)
        timesteps = self.scheduler.timesteps

        prefix_inpaint_velocity = None
        prefix_inpaint_mask = None
        prefix_inpaint_clean_motion = None
        prefix_inpaint_noise = None
        if inpaint_prefix_motion is not None or inpaint_prefix_lengths is not None:
            if inpaint_prefix_motion is None or inpaint_prefix_lengths is None:
                raise ValueError("Both inpaint_prefix_motion and inpaint_prefix_lengths are required for prefix inpainting.")
            prefix_inpaint_velocity, prefix_inpaint_mask, prefix_inpaint_clean_motion = self._build_prefix_inpaint_velocity(
                noisy_latents,
                prefix_motion=inpaint_prefix_motion,
                prefix_lengths=inpaint_prefix_lengths,
            )
            prefix_inpaint_noise = prefix_inpaint_velocity + prefix_inpaint_clean_motion

        suffix_inpaint_velocity = None
        suffix_inpaint_mask = None
        suffix_inpaint_clean_motion = None
        suffix_inpaint_noise = None
        if inpaint_suffix_motion is not None or inpaint_suffix_lengths is not None:
            if inpaint_suffix_motion is None or inpaint_suffix_lengths is None:
                raise ValueError("Both inpaint_suffix_motion and inpaint_suffix_lengths are required for suffix inpainting.")
            suffix_inpaint_velocity, suffix_inpaint_mask, suffix_inpaint_clean_motion = self._build_suffix_inpaint_velocity(
                noisy_latents,
                suffix_motion=inpaint_suffix_motion,
                suffix_lengths=inpaint_suffix_lengths,
                total_lengths=target_lengths,
            )
            suffix_inpaint_noise = suffix_inpaint_velocity + suffix_inpaint_clean_motion

        # reverse
        for i, t in enumerate(timesteps):
            if t==0:
                continue

            # expand the latents if we are doing classifier free guidance
            if self.condition_type == "none":
                latent_model_input = noisy_latents
                source_motion_input = source_motion
                source_lengths_input = source_lengths
                source_lengths_z_input = source_lengths_z
                target_lengths_input = target_lengths
                target_lengths_z_input = target_lengths_z
                verb_labels_input = verb_labels
            elif self.condition_type == "text" or self.condition_type == "hint" or self.condition_type == "inbetween":
                latent_model_input = torch.cat([noisy_latents] *2)
                source_motion_input = None
                source_lengths_input = None
                source_lengths_z_input = None
                target_lengths_input = target_lengths + target_lengths
                target_lengths_z_input = target_lengths_z + target_lengths_z
                verb_labels_input = self._repeat_verb_labels(verb_labels, 2)
            elif self.condition_type == "style":
                latent_model_input = torch.cat([noisy_latents] *2)
                source_motion_input = None
                source_lengths_input = None
                source_lengths_z_input = None
                target_lengths_input = target_lengths + target_lengths
                target_lengths_z_input = target_lengths_z + target_lengths_z
                verb_labels_input = self._repeat_verb_labels(verb_labels, 2)
            elif self.condition_type == "source_text" or self.condition_type == "source_hint":
                latent_model_input = torch.cat([noisy_latents] *3)
                source_motion_input = torch.cat([source_motion] *3)
                source_lengths_input = [0] * len(source_lengths) + source_lengths + source_lengths
                source_lengths_z_input = [0] * len(source_lengths_z) + source_lengths_z + source_lengths_z
                target_lengths_input = target_lengths + target_lengths + target_lengths
                target_lengths_z_input = target_lengths_z + target_lengths_z + target_lengths_z
                verb_labels_input = self._repeat_verb_labels(verb_labels, 3)

            v_pred = self.denoiser(instructions=None,
                                   hidden_states=latent_model_input,
                                   timestep=t,
                                   text=text,
                                   text_lengths=text_lengths,
                                   hint=hint,
                                   hint_lengths=hint_lengths,
                                   style=style,
                                   style_lengths=style_lengths,
                                   content=content,
                                   content_lengths=content_lengths,
                                   source_motion=source_motion_input,
                                   source_lengths=source_lengths_input,
                                   source_lengths_z=source_lengths_z_input,
                                   target_lengths=target_lengths_input,
                                   target_lengths_z=target_lengths_z_input,
                                   verb_labels=verb_labels_input,
                                   return_dict=False,)[0]

            # perform CFG guidance
            if self.condition_type == "text":
                v_uncond, v_cond = v_pred.chunk(2)
                v_pred = v_uncond + self.text_guidance_scale * (v_cond - v_uncond)
            elif self.condition_type == "hint":
                v_uncond, v_cond = v_pred.chunk(2)
                v_pred = v_uncond + self.text_hint_guidance_scale * (v_cond - v_uncond)
                if self.is_hint_guidance:
                    v_pred = self.hint_guidance(t, noisy_latents, v_pred, hint, hint_masks)
            elif self.condition_type == "inbetween":
                v_uncond, v_cond = v_pred.chunk(2)
                v_pred = v_uncond + self.inbetween_guidance_scale * (v_cond - v_uncond)
                if self.is_hint_guidance:
                    v_pred = self.hint_guidance(t, noisy_latents, v_pred, hint, hint_masks)
            elif self.condition_type=='source_text':
                v_pred_dropall, v_pred_with_source, v_pred_with_all = v_pred.chunk(3)
                v_pred = v_pred_dropall + self.source_text_guidance_scale_1 * (v_pred_with_source - v_pred_dropall) + self.source_text_guidance_scale_2 * (v_pred_with_all - v_pred_with_source)
            elif self.condition_type=='source_hint':
                v_pred_dropall, v_pred_with_source, v_pred_with_all = v_pred.chunk(3)
                v_pred = v_pred_dropall + self.source_hint_guidance_scale_1 * (v_pred_with_source - v_pred_dropall) + self.source_hint_guidance_scale_2 * (v_pred_with_all - v_pred_with_source)
                if self.is_hint_guidance:
                    v_pred = self.hint_guidance(t, noisy_latents, v_pred, hint, hint_masks)
            elif self.condition_type == "style":
                v_uncond, v_cond = v_pred.chunk(2)
                v_pred = v_uncond + self.style_guidance_scale * (v_cond - v_uncond)
            if prefix_inpaint_velocity is not None:
                v_pred = torch.where(prefix_inpaint_mask, prefix_inpaint_velocity, v_pred)
            if suffix_inpaint_velocity is not None:
                v_pred = torch.where(suffix_inpaint_mask, suffix_inpaint_velocity, v_pred)
            noisy_latents = self.scheduler.step(v_pred, t, noisy_latents, return_dict=False)[0]
            sigma_next = None
            if prefix_inpaint_velocity is not None or suffix_inpaint_velocity is not None:
                sigma_next = self.scheduler.sigmas[self.scheduler.step_index].to(
                    device=noisy_latents.device,
                    dtype=noisy_latents.dtype,
                )
                while sigma_next.ndim < noisy_latents.ndim:
                    sigma_next = sigma_next.unsqueeze(-1)
            if prefix_inpaint_velocity is not None:
                prefix_state = sigma_next * prefix_inpaint_noise + (1.0 - sigma_next) * prefix_inpaint_clean_motion
                noisy_latents = torch.where(prefix_inpaint_mask, prefix_state, noisy_latents)
            if suffix_inpaint_velocity is not None:
                suffix_state = sigma_next * suffix_inpaint_noise + (1.0 - sigma_next) * suffix_inpaint_clean_motion
                noisy_latents = torch.where(suffix_inpaint_mask, suffix_state, noisy_latents)

        return noisy_latents

    def diffusion_process(self,
                          target_motion, target_lengths, target_lengths_z,
                          source_motion=None, source_lengths=None, source_lengths_z=None, source_mask=None,
                          source_rope_positions=None,
                          text=None, text_lengths=None,
                          style=None, style_lengths=None,
                          content=None, content_lengths=None,
                          hint=None, hint_lengths=None, hint_masks=None,
                          timesteps=None, noise=None, target_mask=None, verb_labels=None,):
        """Construct masked rectified-flow velocity targets for one batch.

        The forward path samples ``x_t`` between clean target states and
        Gaussian noise, asks the denoiser for velocity, and supervises it with
        ``noise - target_motion``.  This mapping is consumed by
        ``RFMotionLosses.compute_loss`` and ``update``.

        Args:
            target_motion: Clean states of shape ``[B, T, D]``.
            target_lengths: Valid motion lengths in frames.
            target_lengths_z: Valid lengths in latent steps.  These equal frame
                lengths in no-VAE mode.
            source_motion: Optional source-condition states ``[B, S, D]``.
            source_lengths: Optional source lengths in frames.
            source_lengths_z: Optional source lengths in latent steps.
            source_mask: Optional boolean source visibility mask ``[B, S]``.
            source_rope_positions: Optional integer rotary-position tensor
                passed through unchanged to the denoiser.
            text: Optional encoded text condition.
            text_lengths: Optional valid text-token lengths.
            style: Optional encoded style condition.
            style_lengths: Optional valid style-token lengths.
            content: Optional encoded content condition.
            content_lengths: Optional valid content-token lengths.
            hint: Optional normalized hint features.
            hint_lengths: Optional hint visibility mask.
            hint_masks: Accepted for caller symmetry but not consumed here.
            timesteps: Optional integer tensor of shape ``[B]``.  If omitted,
                steps are sampled uniformly from the inclusive scheduler range.
            noise: Optional tensor matching ``target_motion``.  If omitted,
                standard Gaussian noise is sampled on the target device.
            target_mask: Optional float or boolean mask of shape ``[B, T]`` or
                ``[B, T, D]``.  It is intersected with the valid-length mask.
            verb_labels: Optional ``B``-element verb route list.

        Returns:
            A mapping with ``v_gt`` and ``v_pred`` tensors of shape
            ``[B, T, D]`` and ``target_mask`` broadcast to the same shape.
            Values outside the effective mask are zero.
        """
        verb_labels = self._normalize_batch_verb_labels(verb_labels, expected_batch_size=target_motion.shape[0])

        # Supplying timesteps and noise lets validation compare epochs on the
        # same diffusion task instead of adding sampler variance to the metric.
        bsz = target_motion.shape[0]
        if timesteps is None:
            timesteps = torch.randint(0,self.noise_scheduler.config.num_train_timesteps+1,(bsz, ),device=target_motion.device,dtype=torch.long,)
        else:
            timesteps = timesteps.to(device=target_motion.device, dtype=torch.long)

        if noise is None:
            noise = torch.randn_like(target_motion, device=target_motion.device)
        else:
            noise = noise.to(device=target_motion.device, dtype=target_motion.dtype)
        noisy_latents = self.noise_scheduler.scale_noise(sample=target_motion.clone(), noise=noise, timestep=timesteps) 

        # predicted result
        v_pred = self.denoiser(instructions=None,
                               hidden_states=noisy_latents,
                               timestep=timesteps,
                               text=text,
                               text_lengths=text_lengths,
                               style=style,
                               style_lengths=style_lengths,
                               content = content,
                               content_lengths = content_lengths,
                               hint=hint,
                               hint_lengths=hint_lengths,
                               source_motion=source_motion,
                               source_lengths=source_lengths,
                               source_lengths_z=source_lengths_z,
                               source_mask=source_mask,
                               source_rope_positions=source_rope_positions,
                               target_lengths=target_lengths,
                               target_lengths_z=target_lengths_z,
                               verb_labels=verb_labels,
                               return_dict=False,)[0]
        v_gt = noise-target_motion

        if not self.is_vae:
            target_mask_base = lengths_to_mask(target_lengths, target_motion.device, max_len=v_pred.shape[1]).unsqueeze(-1).expand(-1, -1, target_motion.shape[-1])
        elif self.vae_type == "rfmotion_native":
            target_mask_base = lengths_to_mask(target_lengths_z, target_motion.device, max_len=v_pred.shape[1]).unsqueeze(-1).expand(-1, -1, target_motion.shape[-1])
        elif self.vae_type == "rfmotion_seperate":
            _, target_mask_base = lengths_to_query_mask(target_lengths, target_lengths_z, target_motion.device, max_len=v_pred.shape[1])
            target_mask_base = target_mask_base.unsqueeze(-1).expand(-1, -1, target_motion.shape[-1])
        if target_mask is not None:
            if target_mask.dim() == 2:
                target_mask = target_mask.unsqueeze(-1)
            if target_mask.shape[-1] == 1:
                target_mask = target_mask.expand(-1, -1, target_motion.shape[-1])
            target_mask_base = target_mask_base * target_mask.to(device=target_motion.device, dtype=target_mask_base.dtype)
        n_set = {
            "v_gt": torch.mul(v_gt, target_mask_base),
            "v_pred": torch.mul(v_pred, target_mask_base),
            "target_mask": target_mask_base,
        }

        return n_set

    def build_validation_diffusion_inputs(self, target_motion, source_lengths=None, target_lengths=None):
        """Create deterministic timesteps and noise for validation.

        Args:
            target_motion: Tensor of shape ``[B, T, D]`` whose shape and dtype
                define the generated noise.
            source_lengths: Optional source lengths in frames.  They contribute
                to the seed so differently shaped edit batches do not share a
                validation task accidentally.
            target_lengths: Optional target lengths in frames.

        Returns:
            A pair ``(timesteps, noise)`` on ``target_motion.device``.
            ``timesteps`` is ``int64[B]`` and ``noise`` matches the input shape
            and dtype.

        Notes:
            Generation occurs on CPU from a seed derived only from lengths and
            tensor dimensions, making the result independent of ambient CUDA
            RNG state and stable across epochs.
        """
        seed = 17
        source_lengths = [] if source_lengths is None else list(source_lengths)
        target_lengths = [] if target_lengths is None else list(target_lengths)
        for length in list(source_lengths) + list(target_lengths):
            seed = (seed * 1000003 + int(length) + 0x9E3779B9) % 2147483647
        seed = (seed * 1000003 + int(target_motion.shape[1]) + 0x9E3779B9) % 2147483647
        seed = (seed * 1000003 + int(target_motion.shape[2]) + 0x9E3779B9) % 2147483647
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        timesteps = torch.randint(
            0,
            self.noise_scheduler.config.num_train_timesteps + 1,
            (target_motion.shape[0],),
            generator=generator,
            dtype=torch.long,
        )
        noise = torch.randn(
            target_motion.shape,
            generator=generator,
            dtype=target_motion.dtype,
        )
        return timesteps.to(target_motion.device), noise.to(target_motion.device)

    def get_motion_batch(self, batch):
        target_motion = batch["motion"].to(self.device)
        target_lengths = batch["length"]

        return target_motion, target_lengths

    def get_paired_motion_one(self, batch):
        """Read and normalize a single source-target editing example.

        Args:
            batch: Dataset-specific mapping.  MotionFix supplies decomposed
                feature keys and ``length_source``/``length_target``;
                MotionFix-retarget supplies ``source_motion`` and
                ``target_motion``; CUSTOM138/CUSTOM242 supplies
                ``source_motion`` and ``motion``.

        Returns:
            ``(source_motion, source_lengths, target_motion, target_lengths)``.
            Motion tensors have shape ``[1, T, D]`` on the model device and are
            normalized according to the datamodule contract.  Length lists are
            clipped to their tensors' padded frame dimensions.
        """
        if self.datamodule.name == "motionfix":
            if "body_transl_delta_pelv" in self.datamodule.load_feats and "body_joints_local_wo_z_rot" in self.datamodule.load_feats:
                source_motion = torch.cat((batch["body_transl_delta_pelv_source"], batch["body_orient_xy_source"], batch["z_orient_delta_source"], batch["body_pose_source"], batch["body_joints_local_wo_z_rot_source"]), 1)
                target_motion = torch.cat((batch["body_transl_delta_pelv_target"], batch["body_orient_xy_target"], batch["z_orient_delta_target"], batch["body_pose_target"], batch["body_joints_local_wo_z_rot_target"]), 1)
            elif "body_transl" in self.datamodule.load_feats:
                source_motion = torch.cat((batch["body_transl_source"], batch["body_orient_source"], batch["body_pose_source"]), 1)
                target_motion = torch.cat((batch["body_transl_target"], batch["body_orient_target"], batch["body_pose_target"]), 1)

            source_motion = source_motion.unsqueeze(0).to(self.device)
            target_motion = target_motion.unsqueeze(0).to(self.device)

            source_motion = self.datamodule.cat_inputs(self.datamodule.norm_inputs(self.datamodule.uncat_inputs(source_motion,self.datamodule.nfeats),self.datamodule.load_feats))[0]
            target_motion = self.datamodule.cat_inputs(self.datamodule.norm_inputs(self.datamodule.uncat_inputs(target_motion,self.datamodule.nfeats),self.datamodule.load_feats))[0]

            source_lengths = [batch['length_source']]
            target_lengths = [batch['length_target']]

        elif self.datamodule.name == "motionfix_retarget":
            source_motion = batch["source_motion"].to(self.device)
            target_motion = batch["target_motion"].to(self.device)  

            source_lengths = batch['length_source']
            target_lengths = batch['length_target']

        elif self.datamodule.name in ["custom138", "custom242"]:
            source_motion = batch["source_motion"].to(self.device)
            target_motion = batch["motion"].to(self.device)

            source_lengths = batch['length_source']
            target_lengths = batch['length']

        max_source_lengths = source_motion.shape[1]
        source_lengths = [i if i < max_source_lengths else max_source_lengths for i in source_lengths]

        max_target_lengths = target_motion.shape[1]
        target_lengths = [i if i < max_target_lengths else max_target_lengths for i in target_lengths]

        return source_motion, source_lengths, target_motion, target_lengths

    def get_paired_motion_batch(self, batch):
        """Read and normalize a batched source-target editing pair.

        Args:
            batch: Dataset-specific mapping accepted by the configured
                datamodule.  CUSTOM138/CUSTOM242 use ``source_motion``,
                ``motion``, ``length_source``, and ``length``.

        Returns:
            ``(source_motion, source_lengths, target_motion, target_lengths)``.
            Both tensors are model-device floats of shape ``[B, T, D]``;
            lengths are Python sequences in frames, clipped to their padded
            tensor dimensions.
        """
        if self.datamodule.name == "motionfix":
            if "body_transl_delta_pelv" in self.datamodule.load_feats:
                source_motion = torch.cat((batch["body_transl_delta_pelv_source"], batch["body_orient_xy_source"], batch["z_orient_delta_source"], batch["body_pose_source"], batch["body_joints_local_wo_z_rot_source"]), 2)
                target_motion = torch.cat((batch["body_transl_delta_pelv_target"], batch["body_orient_xy_target"], batch["z_orient_delta_target"], batch["body_pose_target"], batch["body_joints_local_wo_z_rot_target"]), 2)
            elif "body_transl" in self.datamodule.load_feats:
                source_motion = torch.cat((batch["body_transl_source"], batch["body_orient_source"], batch["body_pose_source"]), 2)
                target_motion = torch.cat((batch["body_transl_target"], batch["body_orient_target"], batch["body_pose_target"]), 2)
            source_motion = self.datamodule.cat_inputs(self.datamodule.norm_inputs(self.datamodule.uncat_inputs(source_motion,self.datamodule.nfeats),self.datamodule.load_feats))[0]
            target_motion = self.datamodule.cat_inputs(self.datamodule.norm_inputs(self.datamodule.uncat_inputs(target_motion,self.datamodule.nfeats),self.datamodule.load_feats))[0]
        elif self.datamodule.name == "motionfix_retarget":
            source_motion = batch["source_motion"].to(self.device)
            target_motion = batch["target_motion"].to(self.device)  

        elif self.datamodule.name in ["custom138", "custom242"]:
            source_motion = batch["source_motion"].to(self.device)
            target_motion = batch["motion"].to(self.device)

        source_lengths = batch['length_source']
        max_source_lengths = source_motion.shape[1]
        source_lengths = [i if i < max_source_lengths else max_source_lengths for i in source_lengths]

        if self.datamodule.name in ["custom138", "custom242"]:
            target_lengths = batch['length']
        else:
            target_lengths = batch['length_target']
        max_target_lengths = target_motion.shape[1]
        target_lengths = [i if i < max_target_lengths else max_target_lengths for i in target_lengths]

        return source_motion, source_lengths, target_motion, target_lengths

    def get_paired_motion_cat(self, batch):
        target_motion = batch["motion"].to(self.device)
        target_lengths = batch["length"]

        reference_motion = batch["reference_motion"].to(self.device)
        reference_lengths = batch["reference_length"].detach().cpu().tolist()

        # padding and aligning
        if target_motion.shape[1] < reference_motion.shape[1]:
            target_motion = torch.cat([target_motion, torch.zeros(target_motion.shape[0], reference_motion.shape[1] - target_motion.shape[1], target_motion.shape[2], device=target_motion.device)], dim=1)
        elif target_motion.shape[1] > reference_motion.shape[1]:
            reference_motion = torch.cat([reference_motion, torch.zeros(reference_motion.shape[0], target_motion.shape[1] - reference_motion.shape[1], reference_motion.shape[2], device=reference_motion.device)], dim=1)

        return target_motion, target_lengths, reference_motion, reference_lengths

    def encode_motion_into_latent(self, motion, lengths,):
        """Map normalized motion features into the configured diffusion state.

        Args:
            motion: Float tensor of shape ``[B, T, D]`` on the model device.
            lengths: Sequence of ``B`` valid lengths in frames.

        Returns:
            ``(motion_z, lengths_z, distribution)``.  ``motion_z`` is batch
            first with shape ``[B, Z, C]``; ``lengths_z`` contains valid latent
            lengths; and ``distribution`` is the VAE posterior or ``None`` in
            no-VAE mode.  No-VAE mode returns ``motion`` without copying it.

        Notes:
            The implemented branches cover MLD-like fixed-token VAEs,
            ``rfmotion_native``, and no-VAE diffusion.  Other ``vae_type``
            values do not assign a return value in the current implementation.
        """
        if self.vae_type in ["mld", "vposert", "actor"]:
            lengths_z = [self.cfg.train.ABLATION.VAE_LATENT_NUMS] * len(lengths)
            motion_z, dist_m = self.vae.encode(motion, lengths, lengths_z)
            motion_z = motion_z.permute(1, 0, 2)
        elif self.vae_type in ["rfmotion_native"]:
            lengths_z = [math.ceil(l / self.cfg.train.ABLATION.VAE_LATENT_NUMS) for l in lengths]
            motion_z, dist_m = self.vae.encode(motion, lengths, lengths_z)
            motion_z = motion_z.permute(1, 0, 2)
        elif self.vae_type == "no":
            motion_z = motion
            lengths_z = lengths
            dist_m = None

        return motion_z, lengths_z, dist_m

    def decode_latent_into_motion(self, motion_z, lengths, lengths_z,):
        """Decode diffusion states to normalized framewise motion features.

        Args:
            motion_z: Float diffusion states of shape ``[B, Z, C]``.
            lengths: Sequence of output lengths in frames.
            lengths_z: Sequence of valid latent lengths.

        Returns:
            A float tensor of shape ``[B, T, D]``.  In no-VAE mode the input is
            returned unchanged.

        Notes:
            The implemented branches cover MLD-like VAEs,
            ``rfmotion_native``, and no-VAE diffusion.  Other ``vae_type``
            values do not assign a return value in the current implementation.
        """
        if self.vae_type in ["mld", "vposert", "actor"]:
            motion = self.vae.decode(motion_z, lengths, lengths_z)
        elif self.vae_type in ["rfmotion_native"]:
            motion = self.vae.decode(motion_z, lengths, lengths_z)
        elif self.vae_type == "no":
            motion = motion_z

        return motion

    def _sample_boundary_donor_indices(self, batch_size, device):
        if batch_size <= 1:
            return None
        shift = int(torch.randint(1, batch_size, (1,), device=device).item())
        return (torch.arange(batch_size, device=device) + shift) % batch_size

    def _build_source_text_supervision_masks(self, batch, target_lengths, device, max_len):
        """Align optional core-event supervision to the target time axis.

        Args:
            batch: Training mapping that may contain ``target_core_mask`` with
                shape ``[B, T_core]``.
            target_lengths: Sequence of valid target lengths in frames.
            device: Device for returned tensors.
            max_len: Required padded mask length.

        Returns:
            ``(full_mask, core_mask)`` as floating tensors of shape
            ``[B, max_len]``.  Both exclude padding.  If no core mask is
            provided, the two returned objects are the same full-length mask;
            otherwise the core mask is truncated or right-padded with zeros.
        """
        full_mask = lengths_to_mask(target_lengths, device=device, max_len=max_len).float()
        core_mask = batch.get("target_core_mask")
        if core_mask is None:
            return full_mask, full_mask

        core_mask = core_mask.to(device=device, dtype=full_mask.dtype)
        if core_mask.shape[1] != max_len:
            aligned_core_mask = full_mask.new_zeros((core_mask.shape[0], max_len))
            copy_len = min(core_mask.shape[1], max_len)
            aligned_core_mask[:, :copy_len] = core_mask[:, :copy_len]
            core_mask = aligned_core_mask
        core_mask = core_mask * full_mask
        return full_mask, core_mask

    def hint_mask(self, target_motion, target_motion_lens, prompt=None, n_joints=22, hint_type=None):
        """Build normalized spatial hints and their temporal visibility masks.

        Args:
            target_motion: Joint coordinates of shape ``[1, T, n_joints, 3]``
                on the desired output device.
            target_motion_lens: Number of valid frames in the sample.
            prompt: Text inspected for named body parts in ``trajectory`` mode.
                It must be string-like whenever that mode is selected.
            n_joints: Joint count.  The downstream hint encoder expects 22
                joints and therefore 66 flattened coordinates.
            hint_type: One of ``inbetween``, ``trajectory``, ``random_joints``,
                or ``pelvis``.  If omitted, inbetween and trajectory modes are
                sampled with equal probability.

        Returns:
            A tuple ``(hint, visibility, spatial_mask)``.  ``hint`` is a
            normalized float tensor of shape ``[1, T, 3*n_joints]`` with zeros
            outside selected coordinates; ``visibility`` is boolean
            ``[1, T]``; and ``spatial_mask`` is boolean
            ``[1, T, n_joints, 3]``.

        Notes:
            Inbetween mode samples up to 20 valid time indices and exposes all
            joints.  Trajectory mode exposes all frames for joints named in the
            prompt; if none are named, it samples one fallback joint and a
            random subset of frames.
        """
        if hint_type == None:
            choice = np.random.rand(1)
            if choice < 0.5:
                hint_type = "inbetween"
            else:
                hint_type = "trajectory"

        if hint_type == 'inbetween':
            specify_joints = torch.arange(n_joints, dtype=torch.long, device=target_motion.device)
            # controllable_joints_lens = torch.randint(1, math.ceil(target_motion_lens/2), (1,), device=target_motion.device)
            controllable_joints_lens = torch.randint(20, 21, (1,), device=target_motion.device)
            choose_seq = torch.arange(target_motion_lens, dtype=torch.long, device=target_motion.device)
            choose_seq = choose_seq[torch.randperm(target_motion_lens)][:controllable_joints_lens]
            choose_seq = choose_seq.sort()[0]
            
        elif hint_type == "trajectory" :
            specify_joints = []
            if 'head' in prompt:
                specify_joints.append(15)
            if "sit" in prompt or "stand" in prompt or 'hips' in prompt or 'pelvis' in prompt or "walk"  in prompt or "run"  in prompt or "jog"  in prompt:
                specify_joints.append(0)
            if 'shoulder' in prompt or 'shoulders' in prompt:
                specify_joints.append(16)
                specify_joints.append(17)
            if 'left shoulder' in prompt:
                specify_joints.append(16)
            if 'right shoulder' in prompt:
                specify_joints.append(17)
            if 'hands' in prompt or 'arms' in prompt:
                specify_joints.append(20)
                specify_joints.append(21)
            if 'left hand' in prompt or 'left arm' in prompt or "left wrist" in prompt:
                specify_joints.append(20)
            if 'right hand' in prompt or 'right arm' in prompt or "right wrist" in prompt:
                specify_joints.append(21)
            if 'elbows' in prompt:
                specify_joints.append(18)
                specify_joints.append(19)   
            if 'left elbow' in prompt:
                specify_joints.append(18)
            if 'right elbow' in prompt:
                specify_joints.append(19)
            if 'legs' in prompt :
                specify_joints.append(4)
                specify_joints.append(5)
            if 'left leg' in prompt:
                specify_joints.append(4)
            if 'right leg' in prompt:  
                specify_joints.append(5)
            if "feet" in prompt:
                specify_joints.append(10)
                specify_joints.append(11)
            if 'left foot' in prompt:
                specify_joints.append(10)
            if 'right foot' in prompt:
                specify_joints.append(11)

            if len(specify_joints) > 0:
                specify_joints = torch.tensor(specify_joints, dtype=torch.long, device=target_motion.device)
                choose_seq = torch.arange(target_motion_lens, dtype=torch.long, device=target_motion.device)
            elif len(specify_joints) == 0:
                specify_joints = self.random_joints[torch.randperm(6,device=target_motion.device)][:1]
                controllable_joints_lens = torch.randint(1, target_motion_lens, (1,), device=target_motion.device)
                choose_seq = torch.arange(target_motion_lens, dtype=torch.long, device=target_motion.device)
                choose_seq = choose_seq[torch.randperm(target_motion_lens)][:controllable_joints_lens]
                choose_seq = choose_seq.sort()[0]

        elif hint_type == "random_joints":
            specify_joints = self.random_joints[torch.randperm(6,device=target_motion.device)][:1]
            controllable_joints_lens = torch.randint(1, target_motion_lens, (1,), device=target_motion.device)
            choose_seq = torch.arange(target_motion_lens, dtype=torch.long, device=target_motion.device)
            choose_seq = choose_seq[torch.randperm(target_motion_lens)][:controllable_joints_lens]
            choose_seq = choose_seq.sort()[0]

        elif hint_type == "pelvis":
            specify_joints = torch.tensor([0], dtype=torch.long, device=target_motion.device)
            choose_seq = torch.arange(target_motion_lens, dtype=torch.long, device=target_motion.device)

        mask1 = torch.zeros((1, target_motion.shape[1], n_joints, 3), dtype=torch.bool, device=target_motion.device)
        mask1[:, choose_seq, :, :] = True
        mask2 = torch.zeros((1, target_motion.shape[1], n_joints, 3), dtype=torch.bool, device=target_motion.device)
        mask2[:, :, specify_joints, :] = True
        hint_mask = mask1 & mask2

        encoder_hidden_state = target_motion
        encoder_hidden_state = encoder_hidden_state - self.datamodule.mean_motion 
        encoder_hidden_state = encoder_hidden_state / self.datamodule.std_motion
        encoder_hidden_state = encoder_hidden_state * hint_mask
        encoder_hidden_state = encoder_hidden_state.reshape(1, -1, n_joints * 3)
        encoder_hidden_state_mask = torch.zeros((1, target_motion.shape[1]), dtype=torch.bool, device=target_motion.device)
        encoder_hidden_state_mask[:, choose_seq] = True

        return encoder_hidden_state, encoder_hidden_state_mask, hint_mask

    def hint_guidance(self, t, noisy_latents, v_pred, encoder_hidden_states, hint_masks):
        """Apply a joint-space gradient correction to a velocity prediction.

        Args:
            t: Current scheduler timestep.  It is normalized by the configured
                inference-step count before reconstructing an estimated clean
                state.
            noisy_latents: Current states of shape ``[B, T, D]``.
            v_pred: Guided velocity prediction with the same shape and device.
            encoder_hidden_states: Hint tensor whose leading dimension is split
                into three equal guidance branches; only the third branch is
                used as the coordinate target.
            hint_masks: Boolean spatial masks of shape ``[B, T, 22, 3]``.

        Returns:
            A velocity tensor with the same shape, dtype, and device as
            ``v_pred`` after one differentiable joint-coordinate correction.

        Notes:
            The correction strength is ``20 / max_keyframes`` per sample, so
            denser hints do not automatically create a proportionally larger
            update.  The current helper contract is specifically three-branch;
            callers using another guidance layout must still satisfy that
            leading-dimension assumption.
        """
        noisy_latents_ = noisy_latents.detach().clone()
        scale = torch.tensor([t/self.cfg.model.scheduler.num_inference_steps], device=v_pred.device).detach()
        _, _, encoder_hidden_state = encoder_hidden_states.detach().chunk(3)

        batch_size = encoder_hidden_state.shape[0]
        seq_len = encoder_hidden_state.shape[1]
        encoder_hidden_state = encoder_hidden_state.reshape(batch_size, seq_len, 22, 3)

        keyframes = torch.sum(hint_masks, dim=-1).bool()
        num_keyframes = torch.sum(keyframes, dim=1)
        max_keyframes = torch.max(num_keyframes, dim=1).values
        strength = 20/max_keyframes
        strength = strength.unsqueeze(-1).unsqueeze(-1)

        with torch.enable_grad():
            x = noisy_latents_ - v_pred.clone() * scale
            x.requires_grad_(True)
            x_ = self.datamodule.feat2motion(x)
            loss = torch.norm((x_ - encoder_hidden_state) * hint_masks, dim=-1)
            grad = torch.autograd.grad([loss.sum()], [x])[0]
            x.detach()

        x = x - grad * strength
        v_pred = (noisy_latents_ - x)/scale
            
        return v_pred

    def get_motion_eval_emb(self, feat, lengths):
        motion = self.datamodule.feats2joints(feat)
        motion_ = self.datamodule.renorm4t2m(feat)

        m_lens = lengths.copy()
        m_lens = torch.tensor(m_lens, device=feat.device)
        align_idx = np.argsort(m_lens.data.tolist())[::-1].copy()
        motion_ = motion_[align_idx]
        m_lens = m_lens[align_idx]
        m_lens = torch.div(m_lens,self.cfg.DATASET.HUMANML3D.UNIT_LEN,rounding_mode="floor")

        motion_mov = self.t2m_moveencoder(motion_[..., :-4]).detach()
        motion_emb = self.t2m_motionencoder(motion_mov, m_lens)

        return motion, motion_emb
    
    def get_text_eval_emb(self, batch, is_MM):
        text = batch["text"]
        motions = batch["motion"].detach().clone()
        lengths = batch["length"]
        word_embs = batch["word_embs"].detach().clone()
        pos_ohot = batch["pos_ohot"].detach().clone()
        text_lengths = batch["text_len"].detach().clone()

        m_lens = lengths.copy()
        m_lens = torch.tensor(m_lens, device=motions.device)
        align_idx = np.argsort(m_lens.data.tolist())[::-1].copy()

        if is_MM:
            text = text * self.cfg.TEST.MM_NUM_REPEATS
            word_embs = word_embs.repeat_interleave(self.cfg.TEST.MM_NUM_REPEATS, dim=0)
            pos_ohot = pos_ohot.repeat_interleave(self.cfg.TEST.MM_NUM_REPEATS, dim=0)
            text_lengths = text_lengths.repeat_interleave(self.cfg.TEST.MM_NUM_REPEATS, dim=0)

        text_emb = self.t2m_textencoder(word_embs, pos_ohot, text_lengths)[align_idx]
        return text, text_emb

    def train_paired_vae(self, batch):
        source_motion, source_lengths, target_motion, target_lengths = self.get_paired_motion_batch(batch)
        source_motion_z, source_lengths_z, source_dist_m, = self.encode_motion_into_latent(source_motion, source_lengths,)
        target_motion_z, target_lengths_z, target_dist_m, = self.encode_motion_into_latent(target_motion, target_lengths,)
        source_motion_rst = self.decode_latent_into_motion(source_motion_z, source_lengths, source_lengths_z,)
        target_motion_rst = self.decode_latent_into_motion(target_motion_z, target_lengths, target_lengths_z,)

        if source_dist_m is not None:  # Create a centred normal distribution to compare with
            mu_ref = torch.zeros_like(source_dist_m.loc)
            scale_ref = torch.ones_like(source_dist_m.scale)
            source_dist_ref = torch.distributions.Normal(mu_ref, scale_ref)

        if target_dist_m is not None:  # Create a centred normal distribution to compare with
            mu_ref = torch.zeros_like(target_dist_m.loc)
            scale_ref = torch.ones_like(target_dist_m.scale)
            target_dist_ref = torch.distributions.Normal(mu_ref, scale_ref)
        
        rs_set = {
            "source_m_ref": source_motion,
            "source_m_rst": source_motion_rst,
            "source_dist_m": source_dist_m,
            "source_dist_ref": source_dist_ref,

            "target_m_ref": target_motion, 
            "target_m_rst": target_motion_rst,
            "target_dist_m": target_dist_m,
            "target_dist_ref": target_dist_ref,
        }
        return rs_set
    
    def eval_paired_vae(self,batch):
        source_motion, source_lengths, target_motion, target_lengths = self.get_paired_motion_batch(batch)
        with torch.no_grad():
            source_motion_z, source_lengths_z, source_dist_m, = self.encode_motion_into_latent(source_motion, source_lengths,)
            target_motion_z, target_lengths_z, target_dist_m, = self.encode_motion_into_latent(target_motion, target_lengths,)
            source_motion_rst = self.decode_latent_into_motion(source_motion_z, source_lengths, source_lengths_z,)
            target_motion_rst = self.decode_latent_into_motion(target_motion_z, target_lengths, target_lengths_z,)

        rs_set = {
            ## for MotionReconstruction
            "source_m_ref": self.datamodule.feat2motion(source_motion).detach(),
            "source_m_rst": self.datamodule.feat2motion(source_motion_rst).detach(),
            "target_m_ref": self.datamodule.feat2motion(target_motion).detach(),
            "target_m_rst": self.datamodule.feat2motion(target_motion_rst).detach(),
            
            ## for UnCondition
            "source_motion": self.datamodule.feat2joint(source_motion).detach(),
            "source_motion_rst": self.datamodule.feat2joint(source_motion_rst).detach(),
            "target_motion": self.datamodule.feat2joint(target_motion).detach(),
            "target_motion_rst": self.datamodule.feat2joint(target_motion_rst).detach(),
        }
        return rs_set

    def train_rectified_flow_text(self, batch):
        text = batch["text"]
        with torch.no_grad():
            target_motion, target_lengths = self.get_motion_batch(batch)
            target_motion_z, target_lengths_z, target_dist_m, = self.encode_motion_into_latent(target_motion, target_lengths,)

        encoder_hidden_states = []
        encoder_hidden_states_lengths = []
        for i in range(len(target_motion)):
            choice = np.random.rand(1)
            if choice < self.none_guidance_prob:
                encoder_hidden_states.append('')
                encoder_hidden_states_lengths.append(77)
            else:
                encoder_hidden_states.append(text[i])
                encoder_hidden_states_lengths.append(77)
        encoder_hidden_states = self.text_encoder(encoder_hidden_states)

        # With probability inpaint_train_prob, this step becomes an inbetween step:
        # the clean known frames condition the generation via the source branch
        # (inpaint_source_cond=True) or, in legacy mode, only mask the loss to the
        # unknown region. Loss is always computed only on the unknown frames.
        _, source_motion, source_mask, inpaint_mask = self._build_inpaint_tensors(
            target_motion_z, target_lengths
        )
        src_lengths = list(target_lengths) if source_motion is not None else None
        src_lengths_z = list(target_lengths_z) if source_motion is not None else None

        # diffusion process
        n_set = self.diffusion_process(text=encoder_hidden_states, text_lengths=encoder_hidden_states_lengths,
                                       target_motion=target_motion_z, target_lengths=target_lengths, target_lengths_z=target_lengths_z,
                                       source_motion=source_motion, source_lengths=src_lengths,
                                       source_lengths_z=src_lengths_z, source_mask=source_mask,
                                       target_mask=inpaint_mask,)
        return {**n_set}

    def val_rectified_flow_text(self, batch):
        text = batch["text"]
        with torch.no_grad():
            target_motion, target_lengths = self.get_motion_batch(batch)
            target_motion_z, target_lengths_z, target_dist_m, = self.encode_motion_into_latent(target_motion, target_lengths,)

        encoder_hidden_states_lengths = [77] * len(text)
        encoder_hidden_states = self.text_encoder(text)
        timesteps, noise = self.build_validation_diffusion_inputs(target_motion_z, target_lengths=target_lengths)

        # Mirror training's inpainting task in validation so the monitored val loss
        # reflects the SAME generation+inpainting objective the model is fine-tuned on
        # (otherwise best-on-val would select a pre-inpainting checkpoint). The decision,
        # mask and known region are derived from a deterministic seed so the metric is
        # reproducible across epochs.
        source_motion = source_mask = inpaint_mask = None
        if self.inpaint_train_prob > 0:
            seed = 911
            for length in list(target_lengths):
                seed = (seed * 1000003 + int(length) + 0x9E3779B9) % 2147483647
            seed = (seed * 1000003 + int(target_motion_z.shape[1]) + 0x9E3779B9) % 2147483647
            rng = np.random.RandomState(seed)
            _, source_motion, source_mask, inpaint_mask = self._build_inpaint_tensors(
                target_motion_z, target_lengths, rng=rng
            )
        src_lengths = list(target_lengths) if source_motion is not None else None
        src_lengths_z = list(target_lengths_z) if source_motion is not None else None

        n_set = self.diffusion_process(text=encoder_hidden_states, text_lengths=encoder_hidden_states_lengths,
                                       target_motion=target_motion_z, target_lengths=target_lengths, target_lengths_z=target_lengths_z,
                                       source_motion=source_motion, source_lengths=src_lengths,
                                       source_lengths_z=src_lengths_z, source_mask=source_mask,
                                       timesteps=timesteps, noise=noise, target_mask=inpaint_mask)
        return {**n_set}

    def eval_rectified_flow_text_MM(self,batch):
        # motion encode
        with torch.no_grad():
            text, text_emb = self.get_text_eval_emb(batch, True)
            target_motion, target_lengths = self.get_motion_batch(batch)
            target_motion_z, target_lengths_z, target_dist_m, = self.encode_motion_into_latent(target_motion, target_lengths,)
            target_motion_z = target_motion_z.repeat_interleave(self.cfg.TEST.MM_NUM_REPEATS, dim=0)
            target_lengths = target_lengths * self.cfg.TEST.MM_NUM_REPEATS
            target_lengths_z = target_lengths_z * self.cfg.TEST.MM_NUM_REPEATS

        # text encode
        encoder_hidden_states_lengths = [77] * len(text) * 2
        text = [""]*len(text) + text 
        encoder_hidden_states = self.text_encoder(text)

        with torch.no_grad():
            # generate motion
            generated_motion_z = self.diffusion_reverse(stage="eval",
                                                        text=encoder_hidden_states, text_lengths=encoder_hidden_states_lengths,
                                                        target_motion=target_motion_z, target_lengths=target_lengths, target_lengths_z=target_lengths_z,)

            # decode motion
            generated_motion = self.decode_latent_into_motion(generated_motion_z, target_lengths, target_lengths_z,)

        # get eval embeddings
        generated_motion, generated_motion_emb = self.get_motion_eval_emb(generated_motion, target_lengths)

        rs_set = { 
                   "target_emb_rst":generated_motion_emb, 
                   "length_target":target_lengths,
                   }
        return rs_set
    
    def eval_rectified_flow_text_T2M(self,batch):
        # motion encode
        with torch.no_grad():
            text, text_emb = self.get_text_eval_emb(batch, False)
            target_motion, target_lengths = self.get_motion_batch(batch)
            target_motion_z, target_lengths_z, target_dist_m, = self.encode_motion_into_latent(target_motion, target_lengths,)

        # text encode
        encoder_hidden_states_lengths = [77] * len(text) * 2
        text = [""]*len(text) + text 
        encoder_hidden_states = self.text_encoder(text)

        with torch.no_grad():
            # start
            start = time.time()
            # generate motion
            generated_motion_z = self.diffusion_reverse(stage="eval",
                                                        text=encoder_hidden_states, text_lengths=encoder_hidden_states_lengths,
                                                        target_motion=target_motion_z, target_lengths=target_lengths, target_lengths_z=target_lengths_z,)
            # end time
            end = time.time()
            self.text_times.append(end - start)
            self.text_samples += target_motion_z.shape[0]

            # decode motion
            generated_motion = self.decode_latent_into_motion(generated_motion_z, target_lengths, target_lengths_z,)


        # get eval embeddings
        generated_motion, generated_motion_emb = self.get_motion_eval_emb(generated_motion, target_lengths)
        target_motion, target_motion_emb = self.get_motion_eval_emb(target_motion, target_lengths)

        rs_set = { 
                   "length_target":target_lengths, "text_emb":text_emb,
                   "target_emb_ref":target_motion_emb, "target_emb_rst":generated_motion_emb, 
                   }
        return rs_set

    def train_rectified_flow_hint(self, batch):
        self.random_joints = self.random_joints.to(self.device)
        self.datamodule.mean_motion = self.datamodule.mean_motion.to(self.device)
        self.datamodule.std_motion = self.datamodule.std_motion.to(self.device)
        text = batch["text"]

        with torch.no_grad():
            target_motion, target_lengths = self.get_motion_batch(batch)
            target_motion_z, target_lengths_z, target_dist_m, = self.encode_motion_into_latent(target_motion, target_lengths,)

        seq_len = target_motion.shape[1]
        input_text = []
        text_lengths = []
        input_hint = []
        hint_lengths = []
        hint_masks = []

        for i in range(len(target_motion)):
            choice = np.random.rand(1)
            if choice < self.none_guidance_prob:
                input_text.append('')
                text_lengths.append(77)

                input_hint.append(torch.zeros((1, seq_len, 66), device=target_motion.device))
                hint_lengths.append(torch.zeros((1, seq_len), device=target_motion.device))
                hint_masks.append(torch.zeros((1, seq_len, 22, 3), dtype=torch.bool, device=target_motion.device))
            elif choice < self.none_guidance_prob + self.hint_guidance_prob:
                input_text.append('')
                text_lengths.append(77)

                encoder_hidden_state, encoder_hidden_state_mask, hint_mask = self.hint_mask(self.datamodule.feats2joints(target_motion[i].unsqueeze(0)).detach().to(target_motion.device), target_lengths[i], prompt=text[i], hint_type="trajectory")
                input_hint.append(encoder_hidden_state)
                hint_lengths.append(encoder_hidden_state_mask)
                hint_masks.append(hint_mask)

            elif choice < self.none_guidance_prob + self.hint_guidance_prob + self.text_guidance_prob:
                input_text.append(text[i])
                text_lengths.append(77)

                input_hint.append(torch.zeros((1, seq_len, 66), device=target_motion.device))
                hint_lengths.append(torch.zeros((1, seq_len), device=target_motion.device))
                hint_masks.append(torch.zeros((1, seq_len, 22, 3), dtype=torch.bool, device=target_motion.device))

            else:
                input_text.append(text[i])
                text_lengths.append(77)

                encoder_hidden_state, encoder_hidden_state_mask, hint_mask = self.hint_mask(self.datamodule.feats2joints(target_motion[i].unsqueeze(0)).detach().to(target_motion.device), target_lengths[i], prompt=text[i], hint_type="trajectory")
                input_hint.append(encoder_hidden_state)
                hint_lengths.append(encoder_hidden_state_mask)
                hint_masks.append(hint_mask)

        input_text = self.text_encoder(input_text)
        input_hint = torch.cat(input_hint, dim=0)
        hint_lengths = torch.cat(hint_lengths, dim=0)
        hint_masks = torch.cat(hint_masks, dim=0)

        # diffusion process
        n_set = self.diffusion_process(text=input_text, text_lengths=text_lengths,
                                       hint=input_hint, hint_lengths=hint_lengths, hint_masks=hint_masks,
                                       target_motion=target_motion_z, target_lengths=target_lengths, target_lengths_z=target_lengths_z,)
        return {**n_set}

    def val_rectified_flow_hint(self, batch):
        self.random_joints = self.random_joints.to(self.device)
        self.datamodule.mean_motion = self.datamodule.mean_motion.to(self.device)
        self.datamodule.std_motion = self.datamodule.std_motion.to(self.device)
        text = batch["text"]

        with torch.no_grad():
            target_motion, target_lengths = self.get_motion_batch(batch)
            target_motion_z, target_lengths_z, target_dist_m, = self.encode_motion_into_latent(target_motion, target_lengths,)

        seq_len = target_motion.shape[1]
        text_lengths = [77] * len(text)
        input_hint = []
        hint_lengths = []
        hint_masks = []

        for i in range(len(target_motion)):
            encoder_hidden_state, encoder_hidden_state_mask, hint_mask = self.hint_mask(self.datamodule.feats2joints(target_motion[i].unsqueeze(0)).detach().to(target_motion.device), target_lengths[i], prompt=text[i], hint_type="trajectory")
            input_hint.append(encoder_hidden_state)
            hint_lengths.append(encoder_hidden_state_mask)
            hint_masks.append(hint_mask)

        input_text = self.text_encoder(text)
        input_hint = torch.cat(input_hint, dim=0)
        hint_lengths = torch.cat(hint_lengths, dim=0)
        hint_masks = torch.cat(hint_masks, dim=0)
        timesteps, noise = self.build_validation_diffusion_inputs(target_motion_z, target_lengths=target_lengths)

        n_set = self.diffusion_process(text=input_text, text_lengths=text_lengths,
                                       hint=input_hint, hint_lengths=hint_lengths, hint_masks=hint_masks,
                                       target_motion=target_motion_z, target_lengths=target_lengths, target_lengths_z=target_lengths_z,
                                       timesteps=timesteps, noise=noise)
        return {**n_set}

    def eval_rectified_flow_hint(self,batch):
        self.random_joints = self.random_joints.to(self.device)
        self.datamodule.mean_motion = self.datamodule.mean_motion.to(self.device)
        self.datamodule.std_motion = self.datamodule.std_motion.to(self.device)

        # motion encode
        with torch.no_grad():
            text, text_emb = self.get_text_eval_emb(batch, False)
            target_motion, target_lengths = self.get_motion_batch(batch)
            target_motion_z, target_lengths_z, target_dist_m, = self.encode_motion_into_latent(target_motion, target_lengths,)

        seq_len = target_motion.shape[1]
        input_text = [""] * len(text) + text
        text_lengths = [77] * len(text) * 2
        input_hint = [torch.zeros((len(text), seq_len, 66), device=target_motion.device)] 
        hint_lengths = [torch.zeros((len(text), seq_len), device=target_motion.device)]
        hint_masks = []

        for i in range(len(text)):
            encoder_hidden_state, encoder_hidden_state_mask, hint_mask = self.hint_mask(self.datamodule.feats2joints(target_motion[i].unsqueeze(0)).detach().to(target_motion.device), target_lengths[i], prompt=text[i], hint_type="trajectory")
            input_hint.append(encoder_hidden_state)
            hint_lengths.append(encoder_hidden_state_mask)
            hint_masks.append(hint_mask)

        input_text = self.text_encoder(input_text)
        input_hint = torch.cat(input_hint, dim=0)
        hint_lengths = torch.cat(hint_lengths, dim=0)
        hint_masks = torch.cat(hint_masks, dim=0)

        with torch.no_grad():
            # start
            start = time.time()
            # generate motion
            generated_motion_z = self.diffusion_reverse(stage="eval",
                                                        text=input_text, text_lengths=text_lengths,
                                                        hint=input_hint, hint_lengths=hint_lengths, hint_masks=hint_masks,
                                                        target_motion=target_motion_z, target_lengths=target_lengths, target_lengths_z=target_lengths_z,)
            # end time
            end = time.time()
            self.text_hint_times.append(end - start)
            self.text_hint_samples += target_motion_z.shape[0]

            # decode motion
            generated_motion = self.decode_latent_into_motion(generated_motion_z, target_lengths, target_lengths_z,)

        # get eval embeddings
        generated_motion, generated_motion_emb = self.get_motion_eval_emb(generated_motion, target_lengths)
        target_motion, target_motion_emb = self.get_motion_eval_emb(target_motion, target_lengths)

        rs_set = { 
                   "length_target":target_lengths, "text_emb":text_emb,
                   "target_emb_ref":target_motion_emb, "target_emb_rst":generated_motion_emb, 
                   "target_motion_ref":target_motion, "target_motion_rst":generated_motion, "hint_masks":hint_masks,
                   }
        return rs_set

    def train_rectified_flow_source_text(self, batch):
        """Train source-conditioned text editing with three guidance branches.

        Each example is assigned to an unconditional, source-only, or fully
        conditioned branch using the configured guidance probabilities.  Fully
        conditioned examples may replace their source boundary with a different
        batch member; those donor examples supervise only ``target_core_mask``
        so the model is not penalized for boundary frames that no longer match.

        Args:
            batch: Paired-motion mapping accepted by
                :meth:`get_paired_motion_batch`, plus ``text`` strings.  When
                integrated verb LoRA is enabled it must also contain one
                non-empty ``verb`` per sample.  ``target_core_mask`` is optional
                and has shape ``[B, T]`` with one at core-event frames.

        Returns:
            The :meth:`diffusion_process` mapping with masked ``v_gt``,
            ``v_pred``, and ``target_mask`` tensors of shape ``[B, T, D]``.

        Notes:
            A cyclic non-zero batch shift chooses donor indices, preventing an
            example from selecting itself when ``B > 1``.  For ``B == 1`` no
            boundary replacement is attempted.
        """
        text = batch["text"]
        verb_labels = self._get_batch_verb_labels(batch)

        # motion encode
        with torch.no_grad():
            source_motion, source_lengths, target_motion, target_lengths = self.get_paired_motion_batch(batch)
            source_motion_z, source_lengths_z, source_dist_m, = self.encode_motion_into_latent(source_motion, source_lengths,)
            target_motion_z, target_lengths_z, target_dist_m, = self.encode_motion_into_latent(target_motion, target_lengths,)

        source_lengths = list(source_lengths)
        source_lengths_z = list(source_lengths_z)
        target_lengths = list(target_lengths)
        target_lengths_z = list(target_lengths_z)

        # padding and aligning
        if max(source_lengths_z) > max(target_lengths_z):
            target_motion_z = torch.cat([target_motion_z, torch.zeros(target_motion_z.shape[0], max(source_lengths_z) - max(target_lengths_z), target_motion_z.shape[2], device=target_motion_z.device)], dim=1)
        elif max(source_lengths_z) < max(target_lengths_z):
            source_motion_z = torch.cat([source_motion_z, torch.zeros(source_motion_z.shape[0], max(target_lengths_z) - max(source_lengths_z), source_motion_z.shape[2], device=source_motion_z.device)], dim=1)

        full_target_mask, core_target_mask = self._build_source_text_supervision_masks(
            batch,
            target_lengths,
            target_motion_z.device,
            target_motion_z.shape[1],
        )
        training_target_mask = full_target_mask.clone()

        donor_indices = self._sample_boundary_donor_indices(len(text), source_motion_z.device)
        donor_source_motion_z = source_motion_z.clone()
        donor_source_lengths = list(source_lengths)
        donor_source_lengths_z = list(source_lengths_z)
        if donor_indices is not None:
            donor_source_motion_z = source_motion_z[donor_indices].clone()
            donor_source_lengths = [source_lengths[idx] for idx in donor_indices.tolist()]
            donor_source_lengths_z = [source_lengths_z[idx] for idx in donor_indices.tolist()]

        branch_probs = np.array(
            [self.none_guidance_prob, self.source_guidance_prob, self.source_text_guidance_prob],
            dtype=np.float64,
        )
        branch_prob_total = float(branch_probs.sum())
        if branch_prob_total <= 0.0:
            branch_probs = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            branch_prob_total = 1.0

        encoder_hidden_states = []
        encoder_hidden_states_lengths = []
        for i in range(len(text)):
            choice = float(np.random.rand() * branch_prob_total)
            encoder_hidden_states_lengths.append(77)

            if choice < branch_probs[0]:
                encoder_hidden_states.append("")
                source_lengths[i] = 0
                source_lengths_z[i] = 0
                training_target_mask[i] = full_target_mask[i]
            elif choice < (branch_probs[0] + branch_probs[1]):
                encoder_hidden_states.append("")
                training_target_mask[i] = full_target_mask[i]
            else:
                encoder_hidden_states.append(text[i])
                if donor_indices is not None and self.boundary_replace_prob > 0.0 and float(np.random.rand()) < self.boundary_replace_prob:
                    source_motion_z[i] = donor_source_motion_z[i]
                    source_lengths[i] = donor_source_lengths[i]
                    source_lengths_z[i] = donor_source_lengths_z[i]
                    training_target_mask[i] = core_target_mask[i]
                else:
                    training_target_mask[i] = full_target_mask[i]
        encoder_hidden_states = self.text_encoder(encoder_hidden_states)

        # diffusion process
        n_set = self.diffusion_process(text=encoder_hidden_states, text_lengths=encoder_hidden_states_lengths, 
                                       source_motion=source_motion_z, source_lengths=source_lengths, source_lengths_z=source_lengths_z,
                                       target_motion=target_motion_z, target_lengths=target_lengths, target_lengths_z=target_lengths_z,
                                       target_mask=training_target_mask, verb_labels=verb_labels)
        return {**n_set}

    def val_rectified_flow_source_text(self, batch):
        text = batch["text"]
        verb_labels = self._get_batch_verb_labels(batch)

        with torch.no_grad():
            source_motion, source_lengths, target_motion, target_lengths = self.get_paired_motion_batch(batch)
            source_motion_z, source_lengths_z, source_dist_m, = self.encode_motion_into_latent(source_motion, source_lengths,)
            target_motion_z, target_lengths_z, target_dist_m, = self.encode_motion_into_latent(target_motion, target_lengths,)

        if max(source_lengths_z) > max(target_lengths_z):
            target_motion_z = torch.cat([target_motion_z, torch.zeros(target_motion_z.shape[0], max(source_lengths_z) - max(target_lengths_z), target_motion_z.shape[2], device=target_motion_z.device)], dim=1)
        elif max(source_lengths_z) < max(target_lengths_z):
            source_motion_z = torch.cat([source_motion_z, torch.zeros(source_motion_z.shape[0], max(target_lengths_z) - max(source_lengths_z), source_motion_z.shape[2], device=source_motion_z.device)], dim=1)

        encoder_hidden_states_lengths = [77] * len(text)
        encoder_hidden_states = self.text_encoder(text)
        timesteps, noise = self.build_validation_diffusion_inputs(target_motion_z, source_lengths, target_lengths)

        n_set = self.diffusion_process(text=encoder_hidden_states, text_lengths=encoder_hidden_states_lengths,
                                       source_motion=source_motion_z, source_lengths=source_lengths, source_lengths_z=source_lengths_z,
                                       target_motion=target_motion_z, target_lengths=target_lengths, target_lengths_z=target_lengths_z,
                                       timesteps=timesteps, noise=noise, verb_labels=verb_labels)
        return {**n_set}

    def eval_rectified_flow_source_text(self,batch):
        text = batch["text"]
        verb_labels = self._get_batch_verb_labels(batch)

        # motion encode
        with torch.no_grad():
            source_motion, source_lengths, target_motion, target_lengths = self.get_paired_motion_batch(batch)
            source_motion_z, source_lengths_z, source_dist_m, = self.encode_motion_into_latent(source_motion, source_lengths,)
            target_motion_z, target_lengths_z, target_dist_m, = self.encode_motion_into_latent(target_motion, target_lengths,)

        # text encode
        encoder_hidden_states_lengths = [77] * len(text) * 3
        text = [""]*len(text)*2 + text
        encoder_hidden_states = self.text_encoder(text)

        with torch.no_grad():
            # start
            start = time.time()
            # edit motion
            edited_motion_z = self.diffusion_reverse(stage="eval",
                                                     text=encoder_hidden_states, text_lengths=encoder_hidden_states_lengths, 
                                                     source_motion=source_motion_z, source_lengths=source_lengths, source_lengths_z=source_lengths_z,
                                                     target_motion=target_motion_z, target_lengths=target_lengths, target_lengths_z=target_lengths_z,
                                                     verb_labels=verb_labels)
            # end time
            end = time.time()
            self.source_text_times.append(end - start)
            self.source_text_samples += target_motion_z.shape[0]

            # decode motion
            edited_motion = self.decode_latent_into_motion(edited_motion_z, target_lengths, target_lengths_z,)


        # # for MotionFixMetrics
        # rs_set = { "length_source":source_lengths, "length_target":target_lengths,
        #            "source_motion_ref":self.datamodule.feat2joint(source_motion).detach(), "target_motion_ref":self.datamodule.feat2joint(target_motion).detach(), "target_motion_rst":self.datamodule.feat2joint(edited_motion).detach(),}

        # for SourceTextMetrics
        edited_motion, edited_motion_emb = self.get_motion_eval_emb(edited_motion, target_lengths)
        target_motion, target_motion_emb = self.get_motion_eval_emb(target_motion, target_lengths)
        source_motion, source_motion_emb = self.get_motion_eval_emb(source_motion, source_lengths)
        rs_set = { "source_emb_ref":source_motion_emb,
                   "target_emb_ref":target_motion_emb, 
                   "target_emb_rst":edited_motion_emb,}

        return rs_set

    def train_rectified_flow_source_hint(self, batch):
        self.random_joints = self.random_joints.to(self.device)
        self.datamodule.mean_motion = self.datamodule.mean_motion.to(self.device)
        self.datamodule.std_motion = self.datamodule.std_motion.to(self.device)
        text = batch["text"]

        # motion encode
        with torch.no_grad():
            source_motion, source_lengths, target_motion, target_lengths = self.get_paired_motion_batch(batch)

            # padding and aligning
            if source_motion.shape[1] > target_motion.shape[1]:
                target_motion = torch.cat([target_motion, torch.zeros(target_motion.shape[0], source_motion.shape[1] - target_motion.shape[1], target_motion.shape[2], device=target_motion.device)], dim=1)
            elif source_motion.shape[1] < target_motion.shape[1]:
                source_motion = torch.cat([source_motion, torch.zeros(source_motion.shape[0], target_motion.shape[1] - source_motion.shape[1], source_motion.shape[2], device=source_motion.device)], dim=1)

            source_motion_z, source_lengths_z, source_dist_m, = self.encode_motion_into_latent(source_motion, source_lengths,)
            target_motion_z, target_lengths_z, target_dist_m, = self.encode_motion_into_latent(target_motion, target_lengths,)

            # padding and aligning
            if source_motion_z.shape[1] > target_motion_z.shape[1]:
                target_motion_z = torch.cat([target_motion_z, torch.zeros(target_motion_z.shape[0], source_motion_z.shape[1] - target_motion_z.shape[1], target_motion_z.shape[2], device=target_motion_z.device)], dim=1)
            elif source_motion_z.shape[1] < target_motion_z.shape[1]:
                source_motion_z = torch.cat([source_motion_z, torch.zeros(source_motion_z.shape[0], target_motion_z.shape[1] - source_motion_z.shape[1], source_motion_z.shape[2], device=source_motion_z.device)], dim=1)

        seq_len = target_motion.shape[1]
        encoder_hidden_states = []
        encoder_hidden_states_lengths = []
        hint_masks = []
        for i in range(len(text)):
            prompt = text[i]
            choice = np.random.rand(1)
            if choice < (self.none_guidance_prob/2): # drop all, 2source
                encoder_hidden_states.append(torch.zeros((1, seq_len, 66), device=target_motion.device))
                encoder_hidden_states_lengths.append(torch.zeros((1, seq_len), device=target_motion.device))
                target_motion_z[i] = source_motion_z[i].clone()
                target_lengths[i] = source_lengths[i]
                target_lengths_z[i] = source_lengths_z[i]
                source_lengths[i] = 0
                source_lengths_z[i] = 0
                hint_masks.append(torch.zeros((1, seq_len, 22, 3), dtype=torch.bool, device=target_motion.device))

            elif choice < self.none_guidance_prob: # drop all, 2target
                encoder_hidden_states.append(torch.zeros((1, seq_len, 66), device=target_motion.device))
                encoder_hidden_states_lengths.append(torch.zeros((1, seq_len), device=target_motion.device))
                source_lengths[i] = 0
                source_lengths_z[i] = 0
                hint_masks.append(torch.zeros((1, seq_len, 22, 3), dtype=torch.bool, device=target_motion.device))

            elif choice < (self.none_guidance_prob + self.source_guidance_prob/2): # drop hint, source2source
                encoder_hidden_states.append(torch.zeros((1, seq_len, 66), device=target_motion.device))
                encoder_hidden_states_lengths.append(torch.zeros((1, seq_len), device=target_motion.device))
                target_motion_z[i] = source_motion_z[i].clone()
                target_lengths[i] = source_lengths[i]
                target_lengths_z[i] = source_lengths_z[i]
                hint_masks.append(torch.zeros((1, seq_len, 22, 3), dtype=torch.bool, device=target_motion.device))

            elif choice < (self.none_guidance_prob + self.source_guidance_prob): # drop hint, target2target
                encoder_hidden_states.append(torch.zeros((1, seq_len, 66), device=target_motion.device))
                encoder_hidden_states_lengths.append(torch.zeros((1, seq_len), device=target_motion.device))
                source_motion_z[i] = target_motion_z[i].clone()
                source_lengths[i] = target_lengths[i]
                source_lengths_z[i] = target_lengths_z[i]
                hint_masks.append(torch.zeros((1, seq_len, 22, 3), dtype=torch.bool, device=target_motion.device))

            elif choice < (self.none_guidance_prob + self.source_guidance_prob + self.hint_guidance_prob/2): # drop source, 2maskedsource
                # encoder_hidden_state, encoder_hidden_states_length, hint_mask = self.hint_mask(self.datamodule.feat2motion(source_motion[i].unsqueeze(0)).detach().to(source_motion.device), source_lengths[i], prompt, hint_type='trajectory')
                encoder_hidden_state, encoder_hidden_states_length, hint_mask = self.hint_mask(self.datamodule.feats2joints(source_motion[i].unsqueeze(0)).detach().to(target_motion.device), target_lengths[i], prompt, hint_type='trajectory')
                encoder_hidden_states.append(encoder_hidden_state)
                encoder_hidden_states_lengths.append(encoder_hidden_states_length)

                target_motion_z[i] = source_motion_z[i].clone()
                target_lengths[i] = source_lengths[i]
                target_lengths_z[i] = source_lengths_z[i]
                source_lengths[i] = 0
                source_lengths_z[i] = 0
                hint_masks.append(hint_mask)

            elif choice < (self.none_guidance_prob + self.source_guidance_prob + self.hint_guidance_prob): # drop source, 2maskedtarget
                # encoder_hidden_state, encoder_hidden_states_length, hint_mask = self.hint_mask(self.datamodule.feat2motion(target_motion[i].unsqueeze(0)).detach().to(target_motion.device), target_lengths[i], prompt, hint_type='trajectory')
                encoder_hidden_state, encoder_hidden_states_length, hint_mask = self.hint_mask(self.datamodule.feats2joints(target_motion[i].unsqueeze(0)).detach().to(target_motion.device), target_lengths[i], prompt, hint_type='trajectory')
                encoder_hidden_states.append(encoder_hidden_state)
                encoder_hidden_states_lengths.append(encoder_hidden_states_length)

                source_lengths[i] = 0
                source_lengths_z[i] = 0
                hint_masks.append(hint_mask)

            else: # with source and hint
                # encoder_hidden_state, encoder_hidden_states_length, hint_mask = self.hint_mask(self.datamodule.feat2motion(target_motion[i].unsqueeze(0)).detach().to(target_motion.device), target_lengths[i], prompt, hint_type='trajectory')
                encoder_hidden_state, encoder_hidden_states_length, hint_mask = self.hint_mask(self.datamodule.feats2joints(target_motion[i].unsqueeze(0)).detach().to(target_motion.device), target_lengths[i], prompt, hint_type='trajectory')
                encoder_hidden_states.append(encoder_hidden_state)
                encoder_hidden_states_lengths.append(encoder_hidden_states_length)
                hint_masks.append(hint_mask)

        encoder_hidden_states = torch.cat(encoder_hidden_states, dim=0)
        encoder_hidden_states_lengths = torch.cat(encoder_hidden_states_lengths, dim=0)
        hint_masks = torch.cat(hint_masks, dim=0)

        # diffusion process
        n_set = self.diffusion_process(hint=encoder_hidden_states, hint_lengths=encoder_hidden_states_lengths, hint_masks=hint_masks,
                                       source_motion=source_motion_z, source_lengths=source_lengths, source_lengths_z=source_lengths_z,
                                       target_motion=target_motion_z, target_lengths=target_lengths, target_lengths_z=target_lengths_z,)
        return {**n_set}

    def val_rectified_flow_source_hint(self, batch):
        self.random_joints = self.random_joints.to(self.device)
        self.datamodule.mean_motion = self.datamodule.mean_motion.to(self.device)
        self.datamodule.std_motion = self.datamodule.std_motion.to(self.device)
        text = batch["text"]

        with torch.no_grad():
            source_motion, source_lengths, target_motion, target_lengths = self.get_paired_motion_batch(batch)

            if source_motion.shape[1] > target_motion.shape[1]:
                target_motion = torch.cat([target_motion, torch.zeros(target_motion.shape[0], source_motion.shape[1] - target_motion.shape[1], target_motion.shape[2], device=target_motion.device)], dim=1)
            elif source_motion.shape[1] < target_motion.shape[1]:
                source_motion = torch.cat([source_motion, torch.zeros(source_motion.shape[0], target_motion.shape[1] - source_motion.shape[1], source_motion.shape[2], device=source_motion.device)], dim=1)

            source_motion_z, source_lengths_z, source_dist_m, = self.encode_motion_into_latent(source_motion, source_lengths,)
            target_motion_z, target_lengths_z, target_dist_m, = self.encode_motion_into_latent(target_motion, target_lengths,)

            if source_motion_z.shape[1] > target_motion_z.shape[1]:
                target_motion_z = torch.cat([target_motion_z, torch.zeros(target_motion_z.shape[0], source_motion_z.shape[1] - target_motion_z.shape[1], target_motion_z.shape[2], device=target_motion_z.device)], dim=1)
            elif source_motion_z.shape[1] < target_motion_z.shape[1]:
                source_motion_z = torch.cat([source_motion_z, torch.zeros(source_motion_z.shape[0], target_motion_z.shape[1] - source_motion_z.shape[1], source_motion_z.shape[2], device=source_motion_z.device)], dim=1)

        seq_len = target_motion.shape[1]
        encoder_hidden_states = []
        encoder_hidden_states_lengths = []
        hint_masks = []
        for i in range(len(text)):
            prompt = text[i]
            encoder_hidden_state, encoder_hidden_states_length, hint_mask = self.hint_mask(self.datamodule.feats2joints(target_motion[i].unsqueeze(0)).detach().to(target_motion.device), target_lengths[i], prompt, hint_type='trajectory')
            encoder_hidden_states.append(encoder_hidden_state)
            encoder_hidden_states_lengths.append(encoder_hidden_states_length)
            hint_masks.append(hint_mask)

        encoder_hidden_states = torch.cat(encoder_hidden_states, dim=0)
        encoder_hidden_states_lengths = torch.cat(encoder_hidden_states_lengths, dim=0)
        hint_masks = torch.cat(hint_masks, dim=0)
        timesteps, noise = self.build_validation_diffusion_inputs(target_motion_z, source_lengths=source_lengths, target_lengths=target_lengths)

        n_set = self.diffusion_process(hint=encoder_hidden_states, hint_lengths=encoder_hidden_states_lengths, hint_masks=hint_masks,
                                       source_motion=source_motion_z, source_lengths=source_lengths, source_lengths_z=source_lengths_z,
                                       target_motion=target_motion_z, target_lengths=target_lengths, target_lengths_z=target_lengths_z,
                                       timesteps=timesteps, noise=noise)
        return {**n_set}

    def eval_rectified_flow_source_hint(self,batch):
        self.random_joints = self.random_joints.to(self.device)
        self.datamodule.mean_motion = self.datamodule.mean_motion.to(self.device)
        self.datamodule.std_motion = self.datamodule.std_motion.to(self.device)
        text = batch["text"]

        # motion encode
        with torch.no_grad():
            source_motion, source_lengths, target_motion, target_lengths = self.get_paired_motion_batch(batch)
            source_motion_z, source_lengths_z, source_dist_m, = self.encode_motion_into_latent(source_motion, source_lengths,)
            target_motion_z, target_lengths_z, target_dist_m, = self.encode_motion_into_latent(target_motion, target_lengths,)

        # hint encode
        encoder_hidden_states=[torch.zeros((len(text)*2, target_motion.shape[1], 66), device=target_motion.device)]
        encoder_hidden_states_lengths=[torch.zeros((len(text)*2, target_motion.shape[1]), device=target_motion.device)]
        hint_masks = []

        for i in range(len(text)):
            prompt = text[i]
            # encoder_hidden_state, encoder_hidden_states_length, hint_mask = self.hint_mask(self.datamodule.feat2motion(target_motion[i].unsqueeze(0)).to(target_motion.device).detach(), target_lengths[i], prompt, hint_type='trajectory')
            encoder_hidden_state, encoder_hidden_states_length, hint_mask = self.hint_mask(self.datamodule.feats2joints(target_motion[i].unsqueeze(0)).to(target_motion.device).detach(), target_lengths[i], prompt, hint_type='trajectory')
            encoder_hidden_states.append(encoder_hidden_state)
            encoder_hidden_states_lengths.append(encoder_hidden_states_length)
            hint_masks.append(hint_mask)
        encoder_hidden_states = torch.cat(encoder_hidden_states, dim=0)
        encoder_hidden_states_lengths = torch.cat(encoder_hidden_states_lengths, dim=0)
        hint_masks = torch.cat(hint_masks, dim=0)

        with torch.no_grad():
            # start
            start = time.time()
            # edit motion
            edited_motion_z = self.diffusion_reverse(stage="eval",
                                                     hint=encoder_hidden_states, hint_lengths=encoder_hidden_states_lengths, hint_masks=hint_masks,
                                                     source_motion=source_motion_z, source_lengths=source_lengths, source_lengths_z=source_lengths_z,
                                                     target_motion=target_motion_z, target_lengths=target_lengths, target_lengths_z=target_lengths_z,)
            
            # end time
            end = time.time()
            self.source_hint_times.append(end - start)
            self.source_hint_samples += target_motion_z.shape[0]

            # decode motion
            edited_motion = self.decode_latent_into_motion(edited_motion_z, target_lengths, target_lengths_z,)


        # for MotionFixHintMetrics
        # rs_set = { 
        #            "length_source":source_lengths, "length_target":target_lengths,
        #            "source_joint_ref":self.datamodule.feat2joint(source_motion).detach(), "target_joint_ref":self.datamodule.feat2joint(target_motion).detach(), "target_joint_rst":self.datamodule.feat2joint(edited_motion).detach(),
        #            "target_motion_ref":self.datamodule.feat2motion(target_motion).detach(), "target_motion_rst":self.datamodule.feat2motion(edited_motion).detach(), "hint_masks": hint_masks,
        #            }

        # for SourceHintMetrics
        edited_motion, edited_motion_emb = self.get_motion_eval_emb(edited_motion, target_lengths)
        target_motion, target_motion_emb = self.get_motion_eval_emb(target_motion, target_lengths)
        source_motion, source_motion_emb = self.get_motion_eval_emb(source_motion, source_lengths)
        rs_set = { 
                   "target_emb_ref":target_motion_emb, "target_emb_rst":edited_motion_emb, "source_emb_ref":source_motion_emb,
                   "target_motion_ref":target_motion, "target_motion_rst":edited_motion, "hint_masks":hint_masks,
                   }
        return rs_set

    def train_rectified_flow_inbetween(self, batch):
        self.random_joints = self.random_joints.to(self.device)
        self.datamodule.mean_motion = self.datamodule.mean_motion.to(self.device)
        self.datamodule.std_motion = self.datamodule.std_motion.to(self.device)

        with torch.no_grad():
            target_motion, target_lengths = self.get_motion_batch(batch)
            target_motion_z, target_lengths_z, target_dist_m, = self.encode_motion_into_latent(target_motion, target_lengths,)

        text = batch["text"]
        text_lengths = [77] * len(text)
        seq_len = target_motion.shape[1]
        encoder_hidden_states = []
        encoder_hidden_states_lengths = []
        hint_masks = []

        for i in range(len(target_motion)):
            choice = np.random.rand(1)
            if choice < 0.1:
                encoder_hidden_states.append(torch.zeros((1, seq_len, 66), device=target_motion.device))
                encoder_hidden_states_lengths.append(torch.zeros((1, seq_len), device=target_motion.device))
                hint_masks.append(torch.zeros((1, seq_len, 22, 3), dtype=torch.bool, device=target_motion.device))
                text_lengths[i] = 0
            elif choice < 0.2:
                encoder_hidden_state, encoder_hidden_states_length, hint_mask = self.hint_mask(self.datamodule.feats2joints(target_motion[i].unsqueeze(0)).detach().to(target_motion.device), target_lengths[i], hint_type='inbetween')
                encoder_hidden_states.append(encoder_hidden_state)
                encoder_hidden_states_lengths.append(encoder_hidden_states_length)
                hint_masks.append(hint_mask)
                text_lengths[i] = 0
            elif choice < 0.3:
                encoder_hidden_states.append(torch.zeros((1, seq_len, 66), device=target_motion.device))
                encoder_hidden_states_lengths.append(torch.zeros((1, seq_len), device=target_motion.device))
                hint_masks.append(torch.zeros((1, seq_len, 22, 3), dtype=torch.bool, device=target_motion.device))
            else:
                encoder_hidden_state, encoder_hidden_states_length, hint_mask = self.hint_mask(self.datamodule.feats2joints(target_motion[i].unsqueeze(0)).detach().to(target_motion.device), target_lengths[i], hint_type='inbetween')
                encoder_hidden_states.append(encoder_hidden_state)
                encoder_hidden_states_lengths.append(encoder_hidden_states_length)
                hint_masks.append(hint_mask)

        encoder_hidden_states = torch.cat(encoder_hidden_states, dim=0)
        encoder_hidden_states_lengths = torch.cat(encoder_hidden_states_lengths, dim=0)
        hint_masks = torch.cat(hint_masks, dim=0)
        text = self.text_encoder(text)

        # diffusion process
        n_set = self.diffusion_process(text=text, text_lengths=text_lengths,
                                       hint=encoder_hidden_states, hint_lengths=encoder_hidden_states_lengths, hint_masks=hint_masks,
                                       target_motion=target_motion_z, target_lengths=target_lengths, target_lengths_z=target_lengths_z,)
        return {**n_set}

    def val_rectified_flow_inbetween(self, batch):
        self.random_joints = self.random_joints.to(self.device)
        self.datamodule.mean_motion = self.datamodule.mean_motion.to(self.device)
        self.datamodule.std_motion = self.datamodule.std_motion.to(self.device)

        with torch.no_grad():
            target_motion, target_lengths = self.get_motion_batch(batch)
            target_motion_z, target_lengths_z, target_dist_m, = self.encode_motion_into_latent(target_motion, target_lengths,)

        text = batch["text"]
        text_lengths = [77] * len(text)
        encoder_hidden_states = []
        encoder_hidden_states_lengths = []
        hint_masks = []

        for i in range(len(target_motion)):
            encoder_hidden_state, encoder_hidden_states_length, hint_mask = self.hint_mask(self.datamodule.feats2joints(target_motion[i].unsqueeze(0)).detach().to(target_motion.device), target_lengths[i], hint_type='inbetween')
            encoder_hidden_states.append(encoder_hidden_state)
            encoder_hidden_states_lengths.append(encoder_hidden_states_length)
            hint_masks.append(hint_mask)

        encoder_hidden_states = torch.cat(encoder_hidden_states, dim=0)
        encoder_hidden_states_lengths = torch.cat(encoder_hidden_states_lengths, dim=0)
        hint_masks = torch.cat(hint_masks, dim=0)
        text = self.text_encoder(text)
        timesteps, noise = self.build_validation_diffusion_inputs(target_motion_z, target_lengths=target_lengths)

        n_set = self.diffusion_process(text=text, text_lengths=text_lengths,
                                       hint=encoder_hidden_states, hint_lengths=encoder_hidden_states_lengths, hint_masks=hint_masks,
                                       target_motion=target_motion_z, target_lengths=target_lengths, target_lengths_z=target_lengths_z,
                                       timesteps=timesteps, noise=noise)
        return {**n_set}
    
    def eval_rectified_flow_inbetween(self,batch):
        self.random_joints = self.random_joints.to(self.device)
        self.datamodule.mean_motion = self.datamodule.mean_motion.to(self.device)
        self.datamodule.std_motion = self.datamodule.std_motion.to(self.device)

        # motion encode
        with torch.no_grad():
            text, text_emb = self.get_text_eval_emb(batch, False)
            target_motion, target_lengths = self.get_motion_batch(batch)
            target_motion_z, target_lengths_z, target_dist_m, = self.encode_motion_into_latent(target_motion, target_lengths,)

        # hint encode
        encoder_hidden_states=[torch.zeros((len(text), target_motion.shape[1], 66), device=target_motion.device)]
        encoder_hidden_states_lengths=[torch.zeros((len(text), target_motion.shape[1]), device=target_motion.device)]
        hint_masks = []

        input_text = [""]*len(text) + text
        input_text = self.text_encoder(input_text)
        text_lengths = [0] * len(text) + [77] * len(text)

        for i in range(len(text)):
            encoder_hidden_state, encoder_hidden_states_length, hint_mask = self.hint_mask(self.datamodule.feats2joints(target_motion[i].unsqueeze(0)).detach().to(target_motion.device), target_lengths[i], hint_type='inbetween')
            encoder_hidden_states.append(encoder_hidden_state)
            encoder_hidden_states_lengths.append(encoder_hidden_states_length)
            hint_masks.append(hint_mask)
        encoder_hidden_states = torch.cat(encoder_hidden_states, dim=0)
        encoder_hidden_states_lengths = torch.cat(encoder_hidden_states_lengths, dim=0)
        hint_masks = torch.cat(hint_masks, dim=0)

        with torch.no_grad():
            # start
            start = time.time()
            # inbetween motion
            inbetween_motion_z = self.diffusion_reverse(stage="eval",
                                                        text=input_text, text_lengths=text_lengths,
                                                        hint=encoder_hidden_states, hint_lengths=encoder_hidden_states_lengths, hint_masks=hint_masks,
                                                        target_motion=target_motion_z, target_lengths=target_lengths, target_lengths_z=target_lengths_z,)
            # end time
            end = time.time()
            self.text_inbetween_times.append(end - start)
            self.text_inbetween_samples += target_motion_z.shape[0]

            # decode motion
            inbetween_motion = self.decode_latent_into_motion(inbetween_motion_z, target_lengths, target_lengths_z,)

        # get eval embeddings
        inbetween_motion, inbetween_motion_emb = self.get_motion_eval_emb(inbetween_motion, target_lengths)
        target_motion, target_motion_emb = self.get_motion_eval_emb(target_motion, target_lengths)

        rs_set = { 
                   "length_target":target_lengths, "hint_masks": hint_masks, "text_emb":text_emb,
                   "target_motion_ref":target_motion, "target_motion_rst":inbetween_motion,
                   "target_emb_ref":target_motion_emb, "target_emb_rst":inbetween_motion_emb, 
                   }
        return rs_set
    
    def train_rectified_flow_style(self, batch):
        self.datamodule.mean_motion = self.datamodule.mean_motion.to(self.device)
        self.datamodule.std_motion = self.datamodule.std_motion.to(self.device)
        self.datamodule.mean = self.datamodule.mean.to(self.device)
        self.datamodule.std = self.datamodule.std.to(self.device)

        with torch.no_grad():
            motion, lengths = self.get_motion_batch(batch) 
            
            motion_for_hint = motion.clone()
            motion_for_hint = self.datamodule.feats2joints(motion_for_hint).reshape(motion_for_hint.shape[0], motion_for_hint.shape[1], 66)
            hint = torch.zeros(motion.shape[0], motion.shape[1], 66, device=motion.device)
            hint[..., :3] = motion_for_hint[..., :3].clone()
            hint = hint - self.datamodule.mean_motion.reshape(-1)
            hint = hint / self.datamodule.std_motion.reshape(-1)
            hint_lengths = lengths_to_mask(lengths, device=motion.device)

            content = motion.clone()
            content[..., :3] = 0
            content, _ = self.content_encoder.encode(content, lengths)
            content = content.permute(1,0,2)
            content_lengths = [7] * len(lengths)

            motion_seq = motion.clone() * self.datamodule.std + self.datamodule.mean
            motion_seq[...,:3]= 0
            motion_seq = motion_seq.unsqueeze(-1).permute(0,2,3,1)
            style = self.style_encoder.encoder({'x': motion_seq,
                                                'y': torch.zeros(motion_seq.shape[0], dtype=int, device=motion_seq.device),
                                                'mask': lengths_to_mask(lengths, device=motion_seq.device)})["mu"].unsqueeze(1)
            style_lengths = [1] * len(lengths)

            for i in range(len(style)):
                choice = np.random.rand(1)
                if choice < self.none_guidance_prob:
                    hint_lengths[i, :] = False
                    style_lengths[i] = 0
                    content_lengths[i] = 0
                elif choice < self.none_guidance_prob + self.drop_hint_guidance_prob:
                    hint_lengths[i, :] = False
                elif choice < self.none_guidance_prob + self.drop_hint_guidance_prob + self.drop_style_guidance_prob:
                    style_lengths[i] = 0
                elif choice < self.none_guidance_prob + self.drop_hint_guidance_prob + self.drop_style_guidance_prob + self.drop_content_guidance_prob:
                    content_lengths[i] = 0
                

        # diffusion process
        n_set = self.diffusion_process(
                                       style=style, style_lengths=style_lengths,
                                       content=content, content_lengths = content_lengths,
                                       hint = hint, hint_lengths = hint_lengths,
                                       target_motion=motion, target_lengths=lengths, target_lengths_z=lengths,)
        return {**n_set}

    def val_rectified_flow_style(self, batch):
        self.datamodule.mean_motion = self.datamodule.mean_motion.to(self.device)
        self.datamodule.std_motion = self.datamodule.std_motion.to(self.device)
        self.datamodule.mean = self.datamodule.mean.to(self.device)
        self.datamodule.std = self.datamodule.std.to(self.device)

        with torch.no_grad():
            motion, lengths = self.get_motion_batch(batch)

            motion_for_hint = motion.clone()
            motion_for_hint = self.datamodule.feats2joints(motion_for_hint).reshape(motion_for_hint.shape[0], motion_for_hint.shape[1], 66)
            hint = torch.zeros(motion.shape[0], motion.shape[1], 66, device=motion.device)
            hint[..., :3] = motion_for_hint[..., :3].clone()
            hint = hint - self.datamodule.mean_motion.reshape(-1)
            hint = hint / self.datamodule.std_motion.reshape(-1)
            hint_lengths = lengths_to_mask(lengths, device=motion.device)

            content = motion.clone()
            content[..., :3] = 0
            content, _ = self.content_encoder.encode(content, lengths)
            content = content.permute(1,0,2)
            content_lengths = [7] * len(lengths)

            motion_seq = motion.clone() * self.datamodule.std + self.datamodule.mean
            motion_seq[...,:3]= 0
            motion_seq = motion_seq.unsqueeze(-1).permute(0,2,3,1)
            style = self.style_encoder.encoder({'x': motion_seq,
                                                'y': torch.zeros(motion_seq.shape[0], dtype=int, device=motion_seq.device),
                                                'mask': lengths_to_mask(lengths, device=motion_seq.device)})["mu"].unsqueeze(1)
            style_lengths = [1] * len(lengths)

        timesteps, noise = self.build_validation_diffusion_inputs(motion, target_lengths=lengths)
        n_set = self.diffusion_process(
                                       style=style, style_lengths=style_lengths,
                                       content=content, content_lengths = content_lengths,
                                       hint = hint, hint_lengths = hint_lengths,
                                       target_motion=motion, target_lengths=lengths, target_lengths_z=lengths,
                                       timesteps=timesteps, noise=noise)
        return {**n_set}
    
    def eval_rectified_flow_style(self, batch):
        self.datamodule.mean_motion = self.datamodule.mean_motion.to(self.device)
        self.datamodule.std_motion = self.datamodule.std_motion.to(self.device)
        self.datamodule.mean = self.datamodule.mean.to(self.device)
        self.datamodule.std = self.datamodule.std.to(self.device)

        # pick up 32 test samples
        content_samples = list(range(self.test_content_feats.shape[0]))
        style_samples = list(range(self.test_style_feats.shape[0]))
        all_combinations = list(itertools.product(content_samples, style_samples))
        selected_combinations = random.sample(all_combinations, 32)
        content_samples = [int(x[0]) for x in selected_combinations]
        style_samples = [int(x[1]) for x in selected_combinations]
        content_motion = self.test_content_feats[content_samples].clone().to(self.device)
        content_lengths = [self.test_content_lengths[i] for i in content_samples]
        style_motion = self.test_style_feats[style_samples].clone().to(self.device)
        style_lengths = [self.test_style_lengths[i] for i in style_samples]

        # motion encode
        with torch.no_grad():
            motion_for_hint = content_motion.clone()
            motion_for_hint = self.datamodule.feats2joints(motion_for_hint).reshape(motion_for_hint.shape[0], motion_for_hint.shape[1], 66)
            hint = torch.zeros(content_motion.shape[0], content_motion.shape[1], 66, device=content_motion.device)
            hint[..., :3] = motion_for_hint[..., :3].clone()
            hint = hint - self.datamodule.mean_motion.reshape(-1)
            hint = hint / self.datamodule.std_motion.reshape(-1)
            hint = hint.repeat(2,1,1) # for CFG
            hint_lengths = lengths_to_mask(content_lengths, device=content_motion.device, max_len=content_motion.shape[1]).repeat(2,1)

            content = content_motion.clone()
            content[..., :3] = 0
            content, _ = self.content_encoder.encode(content, content_lengths)
            content = content.permute(1,0,2).repeat(2,1,1)

            motion_seq = style_motion * self.datamodule.std + self.datamodule.mean
            motion_seq[...,:3]= 0
            motion_seq = motion_seq.unsqueeze(-1).permute(0,2,3,1)
            style = self.style_encoder.encoder({'x': motion_seq,
                                                'y': torch.zeros(motion_seq.shape[0], dtype=int, device=motion_seq.device),
                                                'mask': lengths_to_mask(style_lengths, device=motion_seq.device)})["mu"].unsqueeze(1)
            style = style.repeat(2,1,1)

            # start
            start = time.time()
            # generate motion
            generated_motion = self.diffusion_reverse(stage="eval",
                                                        style=style, style_lengths=[0] * len(style_lengths) + [1] * len(style_lengths),
                                                        content=content, content_lengths = [7] * len(content_lengths) * 2,
                                                        hint = hint, hint_lengths = hint_lengths,
                                                        target_motion=content_motion, target_lengths=content_lengths, target_lengths_z=content_lengths,)
            # end time
            end = time.time()
            self.style_times.append(end - start)
            self.style_samples += content_motion.shape[0]

        # get eval embeddings
        generated_motion_ = generated_motion.clone()
        generated_motion_ = generated_motion_ * self.datamodule.std + self.datamodule.mean
        generated_motion_ = generated_motion_.unsqueeze(-1).permute(0,2,3,1)
        style_rst = self.style_encoder.encoder({'x': generated_motion_,
                                        'y': torch.zeros(generated_motion_.shape[0], dtype=int, device=generated_motion_.device),
                                        'mask': lengths_to_mask(content_lengths, device=generated_motion_.device)})["mu"].unsqueeze(1)
        style_ref = style.chunk(2)[0]

        content_motion, content_ref = self.get_motion_eval_emb(content_motion, content_lengths)
        generated_motion, content_rst = self.get_motion_eval_emb(generated_motion, content_lengths)

        hint_masks = torch.zeros((content_motion.shape[0], content_motion.shape[1], 22, 3), dtype=torch.bool, device=content_motion.device)
        for i in range(hint_masks.shape[0]):
            hint_masks[i, :content_lengths[i], :, :] = True

        rs_set = {"content_lengths":content_lengths,
                  "content_ref":content_ref, "content_rst":content_rst,
                  "style_ref":style_ref, "style_rst":style_rst,
                  "target_motion_rst":generated_motion, "target_motion_ref": content_motion, "hint_masks": hint_masks,
                   }
        return rs_set

    def demo_text(self,batch):
        text = batch["text"]
        
        # motion encode
        with torch.no_grad():
            target_motion, target_lengths = self.get_motion_batch(batch)
            target_motion_z, target_lengths_z, target_dist_m, = self.encode_motion_into_latent(target_motion, target_lengths,)

        # text encode
        encoder_hidden_states_lengths = [77] * len(text) * 2
        text = [""]*len(text) + text 
        encoder_hidden_states = self.text_encoder(text)

        with torch.no_grad():
            # generate motion
            generated_motion_z = self.diffusion_reverse(stage="demo",
                                                        text=encoder_hidden_states, text_lengths=encoder_hidden_states_lengths,
                                                        target_motion=target_motion_z, target_lengths=target_lengths, target_lengths_z=target_lengths_z,)

            # decode motion
            generated_motion = self.decode_latent_into_motion(generated_motion_z, target_lengths, target_lengths_z,)

        rs_set = { 
                   "length_target":target_lengths,
                   "target_motion": self.datamodule.feats2joints(target_motion)[0].detach().cpu(),
                   "generated_motion":self.datamodule.feats2joints(generated_motion)[0],
                   }
        return rs_set

    def demo_hint(self,batch):
        self.random_joints = self.random_joints.to(self.device)
        self.datamodule.mean_motion = self.datamodule.mean_motion.to(self.device)
        self.datamodule.std_motion = self.datamodule.std_motion.to(self.device)
        text = batch["text"]
        
        # motion encode
        with torch.no_grad():
            target_motion, target_lengths = self.get_motion_batch(batch)
            target_motion_z, target_lengths_z, target_dist_m, = self.encode_motion_into_latent(target_motion, target_lengths,)

        # text encode
        input_text = [""] * len(text) + text
        text_lengths = [77] * len(text) * 2

        # hint encode
        hint=[torch.zeros((len(text), target_motion.shape[1], 66), device=target_motion.device)]
        hint_lengths=[torch.zeros((len(text), target_motion.shape[1]), device=target_motion.device)]
        hint_masks = []

        for i in range(len(text)):
            encoder_hidden_state, encoder_hidden_states_length, hint_mask = self.hint_mask(self.datamodule.feats2joints(target_motion[i].unsqueeze(0)).detach().to(target_motion.device), target_lengths[i], prompt=text[i], hint_type='trajectory')
            hint.append(encoder_hidden_state)
            hint_lengths.append(encoder_hidden_states_length)
            hint_masks.append(hint_mask)
        hint = torch.cat(hint, dim=0)
        hint_lengths = torch.cat(hint_lengths, dim=0)
        hint_masks = torch.cat(hint_masks, dim=0)
        input_text = self.text_encoder(input_text)

        with torch.no_grad():
            # edit motion
            generated_motion_z = self.diffusion_reverse(stage="demo",
                                                        text=input_text, text_lengths=text_lengths,
                                                        hint=hint, hint_lengths=hint_lengths, hint_masks=hint_masks,
                                                        target_motion=target_motion_z, target_lengths=target_lengths, target_lengths_z=target_lengths_z,)

            # decode motion
            generated_motion = self.decode_latent_into_motion(generated_motion_z, target_lengths, target_lengths_z,)

        rs_set = { 
                   "length_target":target_lengths, "hint_masks": hint_masks[0].detach().cpu(),
                   "target_motion": self.datamodule.feats2joints(target_motion)[0].detach().cpu(),
                   "generated_motion":self.datamodule.feats2joints(generated_motion)[0].detach().cpu(),
                   }
        return rs_set

    def demo_source_text(self, batch):
        """Edit one source motion according to a text instruction.

        Args:
            batch: Single-example paired-motion mapping accepted by
                :meth:`get_paired_motion_one`.  ``text`` may be a string or a
                one-element list.

        Returns:
            A mapping containing CPU feature tensors ``source_features``,
            ``target_features``, and ``edited_features`` with shape ``[T, D]``,
            plus joint-coordinate tensors ``source_motion``, ``target_motion``,
            and ``edited_motion`` with shape ``[T, J, 3]``.  Padded frames are
            retained.
        """
        # the batch is 1
        text = batch["text"]
        if type(text) == str:
            text = [text]
        elif type(text) == list:
            text = text

        # motion encode
        with torch.no_grad():
            source_motion, source_lengths, target_motion, target_lengths = self.get_paired_motion_one(batch)
            source_motion_z, source_lengths_z, source_dist_m, = self.encode_motion_into_latent(source_motion, source_lengths,)
            target_motion_z, target_lengths_z, target_dist_m, = self.encode_motion_into_latent(target_motion, target_lengths,)

        # text encode
        encoder_hidden_states_lengths = [77] * len(text) * 3
        text = [""]*len(text)*2 + text
        encoder_hidden_states = self.text_encoder(text)

        with torch.no_grad():
            # edit motion
            edited_motion_z = self.diffusion_reverse(stage="demo",
                                                     text=encoder_hidden_states, text_lengths=encoder_hidden_states_lengths, 
                                                     source_motion=source_motion_z, source_lengths=source_lengths, source_lengths_z=source_lengths_z,
                                                     target_motion=target_motion_z, target_lengths=target_lengths, target_lengths_z=target_lengths_z,)
            # decode motion
            edited_motion = self.decode_latent_into_motion(edited_motion_z, target_lengths, target_lengths_z,)

        # rs_set = { 
        #           "source_motion":self.datamodule.feat2joint(source_motion)[0,:batch['length_source'],:].detach().cpu(), 
        #           "target_motion":self.datamodule.feat2joint(target_motion)[0,:batch['length_target'],:].detach().cpu(), 
        #           "edited_motion":self.datamodule.feat2joint(edited_motion)[0,:batch['length_target'],:].detach().cpu(),}

        rs_set = {
              "source_features": source_motion[0].detach().cpu(),
              "target_features": target_motion[0].detach().cpu(),
              "edited_features": edited_motion[0].detach().cpu(),
              "source_motion":self.datamodule.feats2joints(source_motion)[0].detach().cpu(), 
              "target_motion":self.datamodule.feats2joints(target_motion)[0].detach().cpu(), 
              "edited_motion":self.datamodule.feats2joints(edited_motion)[0].detach().cpu(),}
        return rs_set

    def demo_source_hint(self, batch):
        # the batch is 1
        self.random_joints = self.random_joints.to(self.device)
        self.datamodule.mean_motion = self.datamodule.mean_motion.to(self.device)
        self.datamodule.std_motion = self.datamodule.std_motion.to(self.device)
        text = batch["text"]
        if type(text) == str:
            text = [text]
        elif type(text) == list:
            text = text

        # motion encode
        with torch.no_grad():
            source_motion, source_lengths, target_motion, target_lengths = self.get_paired_motion_one(batch)
            source_motion_z, source_lengths_z, source_dist_m, = self.encode_motion_into_latent(source_motion, source_lengths,)
            target_motion_z, target_lengths_z, target_dist_m, = self.encode_motion_into_latent(target_motion, target_lengths,)

        # hint encode
        encoder_hidden_states=[torch.zeros((len(text)*2, target_motion.shape[1], 66), device=target_motion.device)]
        encoder_hidden_states_lengths=[torch.zeros((len(text)*2, target_motion.shape[1]), device=target_motion.device)]
        hint_masks = []

        prompt = text[0]
        encoder_hidden_state, encoder_hidden_states_length, hint_mask = self.hint_mask(self.datamodule.feats2joints(target_motion[0].unsqueeze(0)).to(target_motion.device).detach(), target_lengths[0], prompt, hint_type='trajectory')
        
        encoder_hidden_states.append(encoder_hidden_state)
        encoder_hidden_states_lengths.append(encoder_hidden_states_length)
        hint_masks.append(hint_mask)
        encoder_hidden_states = torch.cat(encoder_hidden_states, dim=0).to(target_motion.device)
        encoder_hidden_states_lengths = torch.cat(encoder_hidden_states_lengths, dim=0).to(target_motion.device)
        hint_masks = torch.cat(hint_masks, dim=0).to(target_motion.device)

        with torch.no_grad():
            # edit motion
            edited_motion_z = self.diffusion_reverse(stage="demo",
                                                     hint=encoder_hidden_states, hint_lengths=encoder_hidden_states_lengths, hint_masks=hint_masks,
                                                     source_motion=source_motion_z, source_lengths=source_lengths, source_lengths_z=source_lengths_z,
                                                     target_motion=target_motion_z, target_lengths=target_lengths, target_lengths_z=target_lengths_z,)
            # decode motion
            edited_motion = self.decode_latent_into_motion(edited_motion_z, target_lengths, target_lengths_z,)

        # print(source_motion.shape, target_motion.shape, edited_motion.shape) # [1, frames, 207]
        # rs_set = {"hint": self.datamodule.feat2motion(target_motion)[0,:batch['length_target'],:].detach().cpu(), 
        #           "hint_masks":hint_masks[0,:batch['length_target'],:].detach().cpu(),
        #           "source_motion":self.datamodule.feat2joint(source_motion)[0,:batch['length_source'],:].detach().cpu(), 
        #           "target_motion":self.datamodule.feat2joint(target_motion)[0,:batch['length_target'],:].detach().cpu(), 
        #           "edited_motion":self.datamodule.feat2joint(edited_motion)[0,:batch['length_target'],:].detach().cpu(),
        #         }
        rs_set = {"hint": self.datamodule.feats2joints(target_motion)[0].detach().cpu(), 
                  "hint_masks":hint_masks[0].detach().cpu(),
                  "source_motion":self.datamodule.feats2joints(source_motion)[0].detach().cpu(), 
                  "target_motion":self.datamodule.feats2joints(target_motion)[0].detach().cpu(), 
                  "edited_motion":self.datamodule.feats2joints(edited_motion)[0].detach().cpu(),
                }
        return rs_set

    def demo_inbetween(self,batch):
        self.random_joints = self.random_joints.to(self.device)
        self.datamodule.mean_motion = self.datamodule.mean_motion.to(self.device)
        self.datamodule.std_motion = self.datamodule.std_motion.to(self.device)
        text = batch["text"]
        
        # motion encode
        with torch.no_grad():
            target_motion, target_lengths = self.get_motion_batch(batch)
            target_motion_z, target_lengths_z, target_dist_m, = self.encode_motion_into_latent(target_motion, target_lengths,)

        # hint encode
        encoder_hidden_states=[torch.zeros((len(text), target_motion.shape[1], 66), device=target_motion.device)]
        encoder_hidden_states_lengths=[torch.zeros((len(text), target_motion.shape[1]), device=target_motion.device)]
        hint_masks = []
        # input_text = [""]*len(text) + text
        # text_lengths = [0] * len(text) + [77] * len(text)
        input_text = text + text
        text_lengths = [77] * len(text) * 2

        for i in range(len(text)):
            encoder_hidden_state, encoder_hidden_states_length, hint_mask = self.hint_mask(self.datamodule.feats2joints(target_motion[i].unsqueeze(0)).detach().to(target_motion.device), target_lengths[i], hint_type='inbetween')
            encoder_hidden_states.append(encoder_hidden_state)
            encoder_hidden_states_lengths.append(encoder_hidden_states_length)
            hint_masks.append(hint_mask)
        encoder_hidden_states = torch.cat(encoder_hidden_states, dim=0)
        encoder_hidden_states_lengths = torch.cat(encoder_hidden_states_lengths, dim=0)
        hint_masks = torch.cat(hint_masks, dim=0)
        input_text = self.text_encoder(input_text)


        with torch.no_grad():
            # edit motion
            inbetween_motion_z = self.diffusion_reverse(stage="demo",
                                                        text=input_text, text_lengths=text_lengths,
                                                        hint=encoder_hidden_states, hint_lengths=encoder_hidden_states_lengths, hint_masks=hint_masks,
                                                        target_motion=target_motion_z, target_lengths=target_lengths, target_lengths_z=target_lengths_z,)

            # decode motion
            inbetween_motion = self.decode_latent_into_motion(inbetween_motion_z, target_lengths, target_lengths_z,)

        rs_set = { 
                   "length_target":target_lengths, "hint_masks": hint_masks[0].detach().cpu(),
                   "target_motion": self.datamodule.feats2joints(target_motion)[0].detach().cpu(),
                   "inbetween_motion":self.datamodule.feats2joints(inbetween_motion)[0].detach().cpu(),
                   }
        return rs_set

    def demo_style(self, content_i, style_j):
        self.datamodule.mean_motion = self.datamodule.mean_motion.to(self.device)
        self.datamodule.std_motion = self.datamodule.std_motion.to(self.device)
        self.datamodule.mean = self.datamodule.mean.to(self.device)
        self.datamodule.std = self.datamodule.std.to(self.device)

        # pick up 32 test samples
        content_motion = self.test_content_feats[content_i].clone().to(self.device).unsqueeze(0)
        content_lengths = [self.test_content_lengths[content_i]]
        style_motion = self.test_style_feats[style_j].clone().to(self.device).unsqueeze(0)
        style_lengths = [self.test_style_lengths[style_j]]

        # motion encode
        with torch.no_grad():
            motion_for_hint = content_motion.clone()
            motion_for_hint = self.datamodule.feats2joints(motion_for_hint).reshape(motion_for_hint.shape[0], motion_for_hint.shape[1], 66)
            hint = torch.zeros(content_motion.shape[0], content_motion.shape[1], 66, device=content_motion.device)
            hint[..., :3] = motion_for_hint[..., :3].clone()
            hint = hint - self.datamodule.mean_motion.reshape(-1)
            hint = hint / self.datamodule.std_motion.reshape(-1)
            hint = hint.repeat(2,1,1) # for CFG
            hint_lengths = lengths_to_mask(content_lengths, device=content_motion.device, max_len=content_motion.shape[1]).repeat(2,1)

            content = content_motion.clone()
            content[..., :3] = 0
            content, _ = self.content_encoder.encode(content, content_lengths)
            content = content.permute(1,0,2).repeat(2,1,1)

            motion_seq = style_motion * self.datamodule.std + self.datamodule.mean
            motion_seq[...,:3]= 0
            motion_seq = motion_seq.unsqueeze(-1).permute(0,2,3,1)
            style = self.style_encoder.encoder({'x': motion_seq,
                                                'y': torch.zeros(motion_seq.shape[0], dtype=int, device=motion_seq.device),
                                                'mask': lengths_to_mask(style_lengths, device=motion_seq.device)})["mu"].unsqueeze(1)
            style = style.repeat(2,1,1)

            # generate motion
            generated_motion = self.diffusion_reverse(stage="demo",
                                                        style=style, style_lengths=[0] * len(style_lengths) + [1] * len(style_lengths),
                                                        content=content, content_lengths = [7] * len(content_lengths) * 2,
                                                        hint = hint, hint_lengths = hint_lengths,
                                                        target_motion=content_motion, target_lengths=content_lengths, target_lengths_z=content_lengths,)

        content_motion, _ = self.get_motion_eval_emb(content_motion, content_lengths)
        generated_motion, _ = self.get_motion_eval_emb(generated_motion, content_lengths)
        style_motion, _ = self.get_motion_eval_emb(style_motion, style_lengths)
        hint_masks = torch.zeros((content_motion.shape[0], content_motion.shape[1], 22, 3), dtype=torch.bool, device=content_motion.device)
        for i in range(hint_masks.shape[0]):
            hint_masks[i, :content_lengths[i], :, :] = True

        rs_set = {"content_lengths":content_lengths, "hint_masks": hint_masks[0].detach().cpu(),
                  "generated_motion":generated_motion[0, :content_lengths[0], ...].detach().cpu(), "content_motion": content_motion[0, :content_lengths[0], ...].detach().cpu(), "style_motion": style_motion[0, :style_lengths[0], ...].detach().cpu(),
                   }
        return rs_set

    def allsplit_step(self, split: str, batch, batch_idx):
        if split == "train" or split == "val":
            if self.stage == "vae":
                rs_set = self.train_paired_vae(batch)
            elif self.stage == "diffusion":
                if self.condition_type == "text":
                    if split == "train":
                        rs_set = self.train_rectified_flow_text(batch)
                    else:
                        rs_set = self.val_rectified_flow_text(batch)
                elif self.condition_type == "hint":
                    if split == "train":
                        rs_set = self.train_rectified_flow_hint(batch)
                    else:
                        rs_set = self.val_rectified_flow_hint(batch)
                elif self.condition_type == "source_text":
                    if split == "train":
                        rs_set = self.train_rectified_flow_source_text(batch)
                    else:
                        rs_set = self.val_rectified_flow_source_text(batch)
                elif self.condition_type == "source_hint":
                    if split == "train":
                        rs_set = self.train_rectified_flow_source_hint(batch)
                    else:
                        rs_set = self.val_rectified_flow_source_hint(batch)
                elif self.condition_type == "inbetween":
                    if split == "train":
                        rs_set = self.train_rectified_flow_inbetween(batch)
                    else:
                        rs_set = self.val_rectified_flow_inbetween(batch)
                elif self.condition_type == "style":
                    if split == "train":
                        rs_set = self.train_rectified_flow_style(batch)
                    else:
                        rs_set = self.val_rectified_flow_style(batch)
            loss = self.losses[split].compute_loss(rs_set)
            self.losses[split].update(rs_set)

        if split == "val" or split == "test":
            if self.stage == "vae":
                rs_set = self.eval_paired_vae(batch)
                for metric in self.metrics_dict:
                    if metric == "MRMetrics":
                        getattr(self, metric).update(batch["length_source"],rs_set["source_m_rst"],rs_set["source_m_ref"],
                                                    batch["length_target"],rs_set["target_m_rst"],rs_set["target_m_ref"],)
                    elif metric == "UncondSMPLPairedMetrics":
                        getattr(self, metric).update(batch["length_source"],rs_set["source_motion_rst"],rs_set["source_motion"],
                                                    batch["length_target"],rs_set["target_motion_rst"],rs_set["target_motion"],)

            elif self.stage == "diffusion":
                if self.condition_type == "text":
                    for metric in self.metrics_dict:
                        if metric == "TM2TMetrics":
                            rs_set = self.eval_rectified_flow_text_T2M(batch)
                            getattr(self, metric).update(rs_set["text_emb"], rs_set['target_emb_rst'], rs_set['target_emb_ref'], rs_set["length_target"])
                        if metric == "MMMetrics":
                            rs_set = self.eval_rectified_flow_text_MM(batch)
                            getattr(self, metric).update(rs_set['target_emb_rst'], rs_set["length_target"])

                elif self.condition_type == "hint":
                    rs_set = self.eval_rectified_flow_hint(batch)
                    for metric in self.metrics_dict:
                        if metric == "TextHintMetrics":
                            rs_set = self.eval_rectified_flow_hint(batch)
                            getattr(self, metric).update(rs_set["text_emb"], rs_set['target_emb_rst'], rs_set['target_emb_ref'], rs_set["length_target"], 
                                                         rs_set['target_motion_ref'], rs_set['target_motion_rst'], rs_set["hint_masks"])

                elif self.condition_type == "source_text":
                    for metric in self.metrics_dict:
                        if metric == "MotionFixMetrics":
                            rs_set = self.eval_rectified_flow_source_text(batch)
                            getattr(self, metric).update(rs_set["length_source"], rs_set["length_target"], rs_set['source_motion_ref'] ,rs_set['target_motion_ref'],rs_set['target_motion_rst'])
                        if metric == "SourceTextMetrics":
                            rs_set = self.eval_rectified_flow_source_text(batch)
                            getattr(self, metric).update(rs_set['source_emb_ref'] ,rs_set['target_emb_ref'],rs_set['target_emb_rst'])

                elif self.condition_type == "source_hint":
                    for metric in self.metrics_dict:
                        if metric == "MotionFixHintMetrics":
                            rs_set = self.eval_rectified_flow_source_hint(batch)
                            getattr(self, metric).update(rs_set["length_source"], rs_set["length_target"], 
                                                         rs_set['source_joint_ref'] ,rs_set['target_joint_ref'],rs_set['target_joint_rst'],
                                                         rs_set['target_motion_ref'] ,rs_set['target_motion_rst'], rs_set['hint_masks'],
                                                         )
                        if metric == "SourceHintMetrics": 
                            rs_set = self.eval_rectified_flow_source_hint(batch)
                            getattr(self, metric).update(rs_set['source_emb_ref'] ,rs_set['target_emb_ref'],rs_set['target_emb_rst'],
                                                 rs_set["target_motion_ref"], rs_set["target_motion_rst"], rs_set['hint_masks']
                                                )
                            
                elif self.condition_type == "inbetween":
                    for metric in self.metrics_dict:
                        if metric == "TextInbetweenMetrics":
                            rs_set = self.eval_rectified_flow_inbetween(batch)
                            getattr(self, metric).update(rs_set["text_emb"],
                                                         rs_set['target_emb_rst'], rs_set['target_emb_ref'], rs_set["length_target"],
                                                         rs_set['target_motion_rst'], rs_set['target_motion_ref'], rs_set["hint_masks"],
                                                         )
                
                elif self.condition_type == "style":
                    for metric in self.metrics_dict:
                        if self.style_samples >= 1200:
                            continue
                        if metric == "StyleMetrics":
                            rs_set = self.eval_rectified_flow_style(batch)
                            getattr(self, metric).update(rs_set["content_lengths"],
                                                         rs_set["content_ref"], rs_set["content_rst"], 
                                                         rs_set["style_ref"], rs_set["style_rst"], 
                                                         rs_set["target_motion_rst"], rs_set["target_motion_ref"], rs_set["hint_masks"])
        
        if split == "test":
            loss = None

        return loss
