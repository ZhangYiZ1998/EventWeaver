"""Adapt the MARDM training and sampling lifecycle to normalized CUSTOM138.

The external contract remains ``[B,T,138]``: 22 joint rotations in 6D form,
root position XYZ, and root velocity XYZ. With ``drop_root_xz=True``, only the
autoencoder uses a 136-channel internal layout that omits absolute root X/Z and
reconstructs those two channels as zeros on output.

Training has two configured stages. ``vae`` optimizes Smooth-L1 reconstruction;
``diffusion`` freezes the autoencoder and trains the masked-autoregressive
generator from pooled CLIP text features. Generation returns normalized
CUSTOM138 tensors for downstream root prediction, conversion, or evaluation.
"""

import torch
import torch.nn as nn
from omegaconf import OmegaConf
from pytorch_lightning import LightningModule
from torch.optim import AdamW

from rfmotion.models.architectures.mardm import feature_layout
from rfmotion.models.architectures.mardm.ae import MARDMAE
from rfmotion.models.architectures.mardm.generator import MARDMGenerator
from rfmotion.models.architectures.rfmotion_clip import RFMotionTextEncoder


def _cfg(cfg, path, default):
    return OmegaConf.select(cfg, path, default=default)


class MARDM(LightningModule):
    """Coordinate MARDM autoencoding, diffusion training, and text generation.

    Args:
        cfg: OmegaConf configuration defining ``TRAIN.STAGE`` (``"vae"`` or
            ``"diffusion"``), CUSTOM138 feature width, autoencoder/generator
            geometry, CLIP path, optimizer schedule, and default CFG settings.
        datamodule: Lightning data module retained for integration compatibility.
        **kwargs: Accepted for configuration-factory compatibility.

    Notes:
        Input batches contain normalized float ``motion`` tensors ``[B,T,138]``,
        text strings, and frame lengths. ``self.vae`` deliberately keeps the
        attribute name expected by the repository's pretrained-VAE loader.
    """

    def __init__(self, cfg, datamodule, **kwargs):
        super().__init__()
        self.cfg = cfg
        self.datamodule = datamodule
        self.stage = cfg.TRAIN.STAGE
        assert self.stage in ("vae", "diffusion"), f"MARDM TRAIN.STAGE must be 'vae' or 'diffusion', got {self.stage!r}"

        self.nfeats = cfg.DATASET.NFEATS
        self.condition_type = str(cfg.model.condition_type)
        assert self.condition_type == "text", "MARDM currently only supports model.condition_type == 'text'"

        # -------------------------------------------------------------
        # The optional 136D AE space drops translation-variant root position X/Z
        # while retaining root Y and XYZ velocity; feature_layout owns the mapping.
        # -------------------------------------------------------------
        self.drop_root_xz = bool(_cfg(cfg, "model.mardm_ae.drop_root_xz", True))
        self.ae_nfeats = feature_layout.NFEATS_AE if self.drop_root_xz else self.nfeats

        # -------------------------------------------------------------
        # AutoEncoder (named `vae` on purpose: train.py's PRETRAINED_VAE
        # loading path hardcodes `model.vae.load_state_dict(...)`; reusing
        # that attribute name lets us reuse it unmodified for Stage2).
        # -------------------------------------------------------------
        self.vae = MARDMAE(
            input_width=self.ae_nfeats,
            output_emb_width=int(_cfg(cfg, "model.mardm_ae.output_emb_width", 512)),
            down_t=int(_cfg(cfg, "model.mardm_ae.down_t", 2)),
            stride_t=int(_cfg(cfg, "model.mardm_ae.stride_t", 2)),
            width=int(_cfg(cfg, "model.mardm_ae.width", 512)),
            depth=int(_cfg(cfg, "model.mardm_ae.depth", 3)),
            dilation_growth_rate=int(_cfg(cfg, "model.mardm_ae.dilation_growth_rate", 3)),
            activation=str(_cfg(cfg, "model.mardm_ae.activation", "relu")),
            norm=_cfg(cfg, "model.mardm_ae.norm", None),
        )
        self.downsample_rate = self.vae.downsample_rate  # stride_t ** down_t, default 4

        if self.stage == "diffusion":
            self.vae.training = False
            for p in self.vae.parameters():
                p.requires_grad = False

        # -------------------------------------------------------------
        # Reuse the configured project-wide Hugging Face CLIP encoder so derived
        # baselines share one text embedding space.
        # -------------------------------------------------------------
        self.text_encoder = RFMotionTextEncoder(
            modelpath=cfg.model.clip_path,
            finetune=False,
            last_hidden_state=False,
            max_length=int(_cfg(cfg, "model.clip_max_length", 30)),
        )
        text_dim = self.text_encoder.text_encoded_dim

        # -------------------------------------------------------------
        # MAR transformer + per-token SiT diffusion heads.
        # -------------------------------------------------------------
        self.generator = MARDMGenerator(
            ae_dim=self.vae.output_emb_width,
            text_dim=text_dim,
            latent_dim=int(_cfg(cfg, "model.mardm_generator.latent_dim", 1024)),
            ff_size=int(_cfg(cfg, "model.mardm_generator.ff_size", 4096)),
            num_layers=int(_cfg(cfg, "model.mardm_generator.num_layers", 1)),
            num_heads=int(_cfg(cfg, "model.mardm_generator.num_heads", 16)),
            dropout=float(_cfg(cfg, "model.mardm_generator.dropout", 0.2)),
            diffmlps_batch_mul=int(_cfg(cfg, "model.mardm_generator.diffmlps_batch_mul", 4)),
            diffmlps_model=str(_cfg(cfg, "model.mardm_generator.diffmlps_model", "SiT-M")),
            cond_drop_prob=float(_cfg(cfg, "model.mardm_generator.cond_drop_prob", 0.1)),
        )
        self.num_gen_timesteps = int(_cfg(cfg, "model.mardm_generator.num_gen_timesteps", 10))
        self.default_cfg_scale = float(_cfg(cfg, "model.mardm_generator.cfg_scale", 4.5))

        self.recon_criterion = nn.SmoothL1Loss()

        # -------------------------------------------------------------
        # Use stage-specific MARDM-style AdamW and per-iteration LR decay values;
        # these settings stabilize long, low-gradient autoencoder training.
        # -------------------------------------------------------------
        # Note: keys live under `model.mardm_optim.*` (not mardm_ae/mardm_generator)
        # since this optimizer/schedule applies to whichever submodule is
        # actually being trained this stage (vae vs generator) -- defaults
        # differ by stage to match the two official scripts' own settings.
        default_betas = [0.9, 0.99]
        default_wd = 0.0 if self.stage == "vae" else 1e-5
        default_milestones = [3000, 8000] if self.stage == "vae" else [50000]
        betas = tuple(_cfg(cfg, "model.mardm_optim.adamw_betas", default_betas))
        weight_decay = float(_cfg(cfg, "model.mardm_optim.weight_decay", default_wd))
        self.lr_milestones = [int(m) for m in _cfg(cfg, "model.mardm_optim.lr_milestones", default_milestones)]
        self.lr_decay_gamma = float(_cfg(cfg, "model.mardm_optim.lr_decay_gamma", 0.1))

        self.optimizer = AdamW(
            params=self.parameters(),
            lr=cfg.TRAIN.OPTIM.LR,
            betas=betas,
            weight_decay=weight_decay,
        )

    # -----------------------------------------------------------------
    # Length <-> latent-token bookkeeping.
    #
    # The AE downsamples time by `self.downsample_rate` (4 by default).
    # Our batch's raw frame lengths are *not* pre-rounded to a multiple of
    # this factor (unlike upstream MARDM's HumanML3D pipeline, which rounds
    # via `unit_length` in its Text2MotionDataset). CUSTOM138 frame lengths are
    # not pre-rounded, so this model owns the required padding/conversion.
    # -----------------------------------------------------------------
    def _pad_motion_to_multiple(self, motion: torch.Tensor) -> torch.Tensor:
        """Pad a motion sequence to a whole number of AE temporal blocks.

        Args:
            motion: Float tensor ``[B,T,C]`` on any device, where ``C`` is 136
                or 138 according to the active AE layout.

        Returns:
            Tensor ``[B,T',C]`` on the same dtype/device, with zero padding and
            ``T' = ceil(T / downsample_rate) * downsample_rate``.
        """
        b, t, c = motion.shape
        rate = self.downsample_rate
        t_pad = ((t + rate - 1) // rate) * rate
        if t_pad == t:
            return motion
        pad = motion.new_zeros(b, t_pad - t, c)
        return torch.cat([motion, pad], dim=1)

    def _lengths_to_latent_tokens(self, lengths: torch.Tensor) -> torch.Tensor:
        """Convert frame lengths to nearest rounded, positive latent lengths.

        Args:
            lengths: Numeric tensor ``[B]`` of frame counts on any device.

        Returns:
            Long tensor ``[B]`` on the same device, computed by rounding
            ``length / downsample_rate`` and clamping each result to at least one.
        """
        rate = self.downsample_rate
        return torch.clamp(torch.round(lengths.float() / rate).long(), min=1)

    # -----------------------------------------------------------------
    # Stage "vae": AutoEncoder reconstruction.
    # -----------------------------------------------------------------
    def _to_ae_space(self, motion138: torch.Tensor) -> torch.Tensor:
        """Map normalized ``[B,T,138]`` CUSTOM138 motion to the configured AE layout."""
        return feature_layout.slice_138_to_136(motion138) if self.drop_root_xz else motion138

    def _from_ae_space(self, motion_ae: torch.Tensor) -> torch.Tensor:
        """Restore AE output ``[B,T,136|138]`` to normalized CUSTOM138 layout."""
        return feature_layout.reassemble_136_to_138(motion_ae) if self.drop_root_xz else motion_ae

    def _ae_step(self, batch):
        """Compute Smooth-L1 reconstruction loss for a VAE-stage batch.

        Args:
            batch: Mapping containing float ``motion`` ``[B,T,138]``.

        Returns:
            ``{"total": loss}``, where ``loss`` is a scalar tensor on the
            motion/autoencoder device.
        """
        motion = self._to_ae_space(batch["motion"].float())
        motion_padded = self._pad_motion_to_multiple(motion)
        recon = self.vae(motion_padded)[:, : motion.shape[1]]
        loss = self.recon_criterion(recon, motion)
        return {"total": loss}

    # -----------------------------------------------------------------
    # Stage "diffusion": masked-autoregressive generation loss.
    # -----------------------------------------------------------------
    def _diffusion_step(self, batch):
        """Compute masked-autoregressive diffusion loss from motion and text.

        Args:
            batch: Mapping with normalized float ``motion`` ``[B,T,138]``,
                frame-count ``length`` values ``[B]``, and ``B`` text strings.

        Returns:
            ``{"total": loss}`` containing the scalar generator loss on
            ``self.device``. The frozen AE latent is ``[B,ae_dim,L]`` and pooled
            CLIP conditioning is ``[B,text_dim]``.
        """
        device = self.device
        motion = self._to_ae_space(batch["motion"].float().to(device))
        lengths = torch.as_tensor(batch["length"], device=device, dtype=torch.float32)
        texts = list(batch["text"])

        motion_padded = self._pad_motion_to_multiple(motion)
        with torch.no_grad():
            latent = self.vae.encode(motion_padded)  # (B, ae_dim, L)

        cond_vector = self.text_encoder(texts)[0].squeeze(1)  # (B, text_dim), pooled CLIP features
        m_lens_latent = self._lengths_to_latent_tokens(lengths)
        m_lens_latent = torch.clamp(m_lens_latent, max=latent.shape[-1])

        loss = self.generator.forward_loss(latent, cond_vector, m_lens_latent)
        return {"total": loss}

    def _step(self, batch):
        """Dispatch a batch to the configured ``vae`` or ``diffusion`` stage."""
        if self.stage == "vae":
            return self._ae_step(batch)
        return self._diffusion_step(batch)

    def training_step(self, batch, batch_idx):
        """Log and return one stage-specific training loss tensor."""
        rs = self._step(batch)
        self.log("total/train", rs["total"], on_step=True, on_epoch=True, prog_bar=True, batch_size=len(batch["text"]) if "text" in batch else batch["motion"].shape[0])
        return rs["total"]

    def validation_step(self, batch, batch_idx):
        """Log and return one stage-specific validation loss tensor."""
        rs = self._step(batch)
        self.log("total/val", rs["total"], on_step=False, on_epoch=True, prog_bar=True, batch_size=len(batch["text"]) if "text" in batch else batch["motion"].shape[0])
        return rs["total"]

    def test_step(self, batch, batch_idx):
        """Reuse validation loss and logging for a test batch."""
        return self.validation_step(batch, batch_idx)

    def configure_optimizers(self):
        """Configure AdamW with a step-interval multi-milestone LR scheduler.

        Returns:
            Lightning optimizer dictionary containing ``self.optimizer`` and a
            ``MultiStepLR`` named ``mardm_lr`` that advances after every step.
        """
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            self.optimizer, milestones=self.lr_milestones, gamma=self.lr_decay_gamma,
        )
        return {
            "optimizer": self.optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",  # official train_AE.py/train_MARDM.py call scheduler.step() every iteration
                "name": "mardm_lr",
            },
        }

    # -----------------------------------------------------------------
    # Omit the frozen CLIP state to keep checkpoints compact, then reinsert the
    # runtime encoder tensors before Lightning performs a strict restore.
    # -----------------------------------------------------------------
    def on_save_checkpoint(self, checkpoint):
        """Remove frozen text-encoder tensors from a checkpoint in place.

        Args:
            checkpoint: Mutable Lightning checkpoint. Its ``state_dict`` maps
                parameter names to tensors and is replaced by a mapping without
                ``text_encoder.*`` entries; AE/generator tensors are retained.
        """
        sd = checkpoint.get("state_dict", {})
        checkpoint["state_dict"] = {k: v for k, v in sd.items() if not k.startswith("text_encoder.")}

    def on_load_checkpoint(self, checkpoint):
        """Fill missing text-encoder entries from the runtime model state.

        Args:
            checkpoint: Mutable Lightning checkpoint with an optional
                ``state_dict`` name-to-tensor mapping. Missing ``text_encoder.*``
                values are inserted before strict restoration.
        """
        sd = checkpoint.get("state_dict", {})
        own_sd = self.state_dict()
        for k, v in own_sd.items():
            if k.startswith("text_encoder.") and k not in sd:
                sd[k] = v
        checkpoint["state_dict"] = sd

    # -----------------------------------------------------------------
    # Generation entry point (Stage "diffusion" only). Mirrors the
    # `generate_text_features_batch` contract from
    # infer_custom138_examples.py: returns normalized (B, T, 138) features
    # matching each requested target length exactly -- everything downstream
    # (root predictor v3 -> rotroot135 -> eval) is untouched.
    # -----------------------------------------------------------------
    @torch.no_grad()
    def generate_motion(self, texts: list[str], target_lengths: list[int],
                         timesteps: int | None = None, cfg_scale: float | None = None) -> torch.Tensor:
        """Generate normalized CUSTOM138 motion from text at requested lengths.

        Args:
            texts: Batch of ``B`` text prompts.
            target_lengths: ``B`` positive frame counts. Output is padded to the
                largest requested count; shorter samples remain zero after their
                requested endpoint.
            timesteps: Number of generator denoising steps, or ``None`` for the
                configured default.
            cfg_scale: Classifier-free guidance scale, or ``None`` for the
                configured default.

        Returns:
            Float tensor ``[B,max(target_lengths),138]`` on ``self.device`` in
            normalized CUSTOM138 layout. If nearest-token rounding decodes fewer
            frames than requested, the last generated frame is repeated to the
            endpoint. With the 136D AE layout, root position X/Z are zeros.
        """
        assert self.condition_type == "text"
        device = self.device
        was_training = self.training
        self.eval()

        timesteps = int(timesteps) if timesteps is not None else self.num_gen_timesteps
        cfg_scale = float(cfg_scale) if cfg_scale is not None else self.default_cfg_scale

        target_lengths_t = torch.as_tensor(target_lengths, device=device, dtype=torch.float32)
        n_tokens = self._lengths_to_latent_tokens(target_lengths_t)

        cond_vector = self.text_encoder(list(texts))[0].squeeze(1)
        latents = self.generator.generate(
            cond_vector=cond_vector, m_lens=n_tokens, timesteps=timesteps, cond_scale=cfg_scale,
        )  # (B, ae_dim, L)

        decoded = self.vae.decode(latents)  # (B, L * downsample_rate, ae_nfeats)
        decoded = self._from_ae_space(decoded)  # -> (B, L * downsample_rate, 138), root_pos X/Z reinserted as zeros

        b = decoded.shape[0]
        max_target = int(max(target_lengths))
        out = decoded.new_zeros(b, max_target, self.nfeats)
        for i in range(b):
            t_target = int(target_lengths[i])
            t_avail = decoded.shape[1]
            if t_avail >= t_target:
                out[i, :t_target] = decoded[i, :t_target]
            else:
                # Rounding to the nearest latent token can leave the decoded
                # clip a few frames short of the requested length; pad by
                # repeating the last generated frame rather than leaving
                # zeros (which would be a spurious T-pose hold discontinuity
                # for anything reading rotations off this tensor).
                out[i, :t_avail] = decoded[i]
                out[i, t_avail:t_target] = decoded[i, -1:].expand(t_target - t_avail, -1)

        if was_training:
            self.train()
        return out

    # -----------------------------------------------------------------
    # Token clamping preserves encoded context while the generator fills the
    # unconstrained portion of an editing window.
    # -----------------------------------------------------------------
    @torch.no_grad()
    def encode_motion_to_tokens(self, motion138: torch.Tensor) -> torch.Tensor:
        """Encode normalized CUSTOM138 clips into token-major AE latents.

        Args:
            motion138: Float tensor ``[B,T,138]`` on any device. ``T`` may be
                non-divisible by the downsample rate but must be nonzero.

        Returns:
            Float tensor ``[B,L_tok,ae_dim]`` on ``self.device``, suitable for a
            ``given_latents_tokens`` clamping buffer.
        """
        motion_ae = self._to_ae_space(motion138.to(self.device).float())
        motion_ae = self._pad_motion_to_multiple(motion_ae)
        latents = self.vae.encode(motion_ae)  # (B, ae_dim, L_tok)
        return latents.permute(0, 2, 1)  # (B, L_tok, ae_dim)

    @torch.no_grad()
    def generate_motion_with_clamping(
        self, texts: list[str], m_lens_tokens: torch.Tensor,
        given_latents_tokens: torch.Tensor, given_mask_tokens: torch.Tensor,
        timesteps: int | None = None, cfg_scale: float | None = None,
    ) -> torch.Tensor:
        """Generate an editing window while clamping specified latent tokens.

        Args:
            texts: Batch of ``B`` text prompts.
            m_lens_tokens: Integer tensor ``[B]`` giving complete window lengths
                in latent tokens; no frame-to-token conversion occurs here.
            given_latents_tokens: Float tensor ``[B,L_tok,ae_dim]`` containing
                separately encoded clean context at its target token positions.
            given_mask_tokens: Boolean tensor ``[B,L_tok]``; ``True`` fixes that
                token to ``given_latents_tokens`` throughout generation.
            timesteps: Denoising-step count, or ``None`` for the configured value.
            cfg_scale: Classifier-free guidance scale, or ``None`` for default.

        Returns:
            Normalized float CUSTOM138 tensor
            ``[B,L_tok_max * downsample_rate,138]`` on ``self.device``. With the
            136D AE layout, root position X/Z are reinserted as zeros. The caller
            is responsible for slicing its requested free-motion frame interval.

        Notes:
            Encode each contiguous context region independently before placing it
            in the clamping buffer; this avoids an AE token spanning a
            constrained/unconstrained boundary.
        """
        assert self.condition_type == "text"
        device = self.device
        was_training = self.training
        self.eval()

        timesteps = int(timesteps) if timesteps is not None else self.num_gen_timesteps
        cfg_scale = float(cfg_scale) if cfg_scale is not None else self.default_cfg_scale

        cond_vector = self.text_encoder(list(texts))[0].squeeze(1)
        latents = self.generator.generate(
            cond_vector=cond_vector, m_lens=m_lens_tokens.to(device), timesteps=timesteps, cond_scale=cfg_scale,
            given_latents=given_latents_tokens.to(device), given_mask=given_mask_tokens.to(device),
        )  # (B, ae_dim, L_tok)

        decoded = self.vae.decode(latents)  # (B, L_tok * downsample_rate, ae_nfeats)
        decoded = self._from_ae_space(decoded)  # -> (B, L_tok * downsample_rate, 138)

        if was_training:
            self.train()
        return decoded
