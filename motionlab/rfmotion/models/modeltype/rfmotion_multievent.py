"""Train the derived MotionLab multi-event flow-matching variant.

Each batch carries ``N`` parallel events as lists of normalized CUSTOM138
motions ``[B, L_i, 138]``, frame lengths ``[B]``, text lists, and global segment
starts ``[B, N]``. The model jointly denoises the events with a shared timestep,
global-frame positional coordinates, optional clean context events, and a masked
velocity loss. Classifier-free dropout removes every event caption for a selected
sample so its multi-event condition remains internally consistent.

This module exposes training/validation/test steps and checkpoint hooks. It does
not define the sampling pipeline; generation is provided by the associated
multi-event denoiser/inference code.
"""
import random
import numpy as np
import torch
import torch.nn.functional as F
from collections import OrderedDict
from types import SimpleNamespace

from torch.optim import AdamW
from torchmetrics import MetricCollection

from .base import BaseModel
from rfmotion.config import instantiate_from_config
from rfmotion.models.losses.rfmotion import RFMotionLosses
from rfmotion.models.operator.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
# Direct imports — avoid instantiate_from_config which is confused by modules/*.yaml merging
from rfmotion.models.architectures.rfmotion_denoiser_multievent import RFMotionMultiEventDenoiser
from rfmotion.models.architectures.rfmotion_clip import RFMotionTextEncoder


class RFMOTION_MULTIEVENT(BaseModel):
    """Coordinate text encoding, CFG dropout, and multi-event denoising loss.

    Args:
        cfg: OmegaConf configuration. Relevant fields select the CUSTOM138
            feature width, denoiser geometry, CLIP path, flow scheduler length,
            unconditional-caption probability, learning rate, and warm-up mode.
        datamodule: Lightning data module retained for base-class metrics/export.
        **kwargs: Accepted for configuration-factory compatibility.

    Notes:
        Stage 1 trains the backbone and can randomly mark events as clean
        context. Stage 2 installs a verb-indexed LoRA bank, freezes the backbone,
        disables caption dropout/context selection, and computes loss only for
        batch elements routed to a target verb.
    """

    def __init__(self, cfg, datamodule, **kwargs):
        super().__init__()
        self.cfg = cfg
        self.datamodule = datamodule
        self.debug = cfg.DEBUG

        # ── denoiser (direct construction to avoid modules/denoiser.yaml override) ──
        from omegaconf import OmegaConf
        ablation_dict = OmegaConf.to_container(cfg.TRAIN.ABLATION, resolve=True)
        ablation = SimpleNamespace(**ablation_dict)

        self.denoiser = RFMotionMultiEventDenoiser(
            ablation=ablation,
            nfeats=int(cfg.DATASET.NFEATS),
            token_dim=int(cfg.model.token_dim),
            num_layers=int(getattr(cfg.model, "num_layers", 9)),
            num_heads=int(getattr(cfg.model, "num_heads", 8)),
            text_encoded_dim=int(getattr(cfg.model, "text_encoded_dim", 768)),
        )

        # ── text encoder (direct construction) ───────────────────────────────
        clip_path = str(getattr(cfg.model, "clip_path", "openai/clip-vit-large-patch14"))
        self.text_encoder = RFMotionTextEncoder(
            modelpath=clip_path,
            finetune=False,
            last_hidden_state=True,
            max_length=77,
        )
        self.text_encoder.eval()
        for p in self.text_encoder.parameters():
            p.requires_grad = False

        # ── noise scheduler ───────────────────────────────────────────────────
        num_train_ts = cfg.model.noise_scheduler.params.num_train_timesteps
        self.noise_scheduler = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=num_train_ts
        )

        # ── training hyperparams ──────────────────────────────────────────────
        self.none_guidance_prob = float(
            getattr(cfg.model, "none_guidance_prob", 0.1)
        )
        self.warm_up = bool(cfg.TRAIN.ABLATION.WARM_UP)

        # ── optimizer ─────────────────────────────────────────────────────────
        self.optimizer = AdamW(
            params=self.denoiser.parameters(),
            lr=float(cfg.TRAIN.OPTIM.LR),
            weight_decay=1e-2,
        )

        # ── metrics (disabled for multi-event) ────────────────────────────────
        self.metrics_dict = list(cfg.METRIC.TYPE)   # expected []
        self.configure_metrics()

        # ── losses (used only for logging bookkeeping via self.losses) ─────────
        # We don't use RFMotionLosses internally but keep the attribute empty
        # so BaseModel.allsplit_epoch_end doesn't crash on metrics_dict loop.
        self._losses = MetricCollection({
            split: RFMotionLosses(
                vae=False, mode="xyz", cfg=cfg, prediction_type="v_prediction"
            )
            for split in ["losses_train", "losses_test", "losses_val"]
        })
        self.losses = {
            key: self._losses["losses_" + key]
            for key in ["train", "test", "val"]
        }

    # ── Stage2 LoRA training setup ────────────────────────────────────────────

    def setup_stage2_lora_training(
        self,
        verbs: list,
        rank: int = 16,
        init_scale: float = 0.02,
        lora_scale: float = 1.0,
    ) -> int:
        """Switch to Stage-2 verb-routed LoRA fine-tuning.

        Args:
            verbs: Verb labels used as keys in the denoiser's LoRA module bank.
            rank: Rank of each low-rank adapter.
            init_scale: Initialization scale passed to the LoRA bank builder.
            lora_scale: Runtime multiplier applied to adapter updates.

        Returns:
            Number of scalar parameters in the trainable LoRA bank.

        Notes:
            The method freezes every denoiser parameter whose name is outside
            ``verb_lora_bank`` and replaces ``self.optimizer`` in place.
        """
        self.denoiser.build_verb_lora_bank(
            verbs=verbs, rank=rank, init_scale=init_scale, scale=lora_scale
        )

        # Freeze backbone; only LoRA bank stays trainable
        for name, param in self.denoiser.named_parameters():
            param.requires_grad = "verb_lora_bank" in name

        lora_params = list(self.denoiser.verb_lora_bank.parameters())
        self.optimizer = AdamW(
            params=lora_params,
            lr=float(self.cfg.TRAIN.OPTIM.LR),
            weight_decay=1e-2,
        )
        return sum(p.numel() for p in lora_params)

    # ── checkpoint: skip text encoder weights ────────────────────────────────

    def on_save_checkpoint(self, checkpoint):
        """Strip frozen encoder/evaluator weights from a checkpoint.

        Args:
            checkpoint: Mutable Lightning checkpoint whose ``state_dict`` maps
                fully qualified parameter names to tensors. Matching frozen
                encoder entries are deleted in place; denoiser and LoRA entries
                remain serializable.
        """
        sd = checkpoint["state_dict"]
        to_delete = [
            k for k in sd
            if any(
                tag in k
                for tag in ("text_encoder", "style_encoder", "content_encoder",
                            "moveencoder", "motionencoder", "textencoder")
            )
        ]
        for k in to_delete:
            del checkpoint["state_dict"][k]

    def on_load_checkpoint(self, checkpoint):
        """Rehydrate omitted text-encoder tensors before Lightning restore.

        Args:
            checkpoint: Mutable Lightning checkpoint containing a ``state_dict``
                name-to-tensor mapping. Runtime ``text_encoder.*`` values replace
                any saved entries; denoiser/LoRA values are preserved.
        """
        clip_sd = self.text_encoder.state_dict()
        new_sd = OrderedDict()
        for k, v in clip_sd.items():
            new_sd["text_encoder." + k] = v
        for k, v in checkpoint["state_dict"].items():
            if "text_encoder" not in k:
                new_sd[k] = v
        checkpoint["state_dict"] = new_sd

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Load model state after injecting runtime text-encoder weights.

        Args:
            state_dict: Parameter-name to tensor mapping, possibly without
                ``text_encoder.*`` keys.
            strict: Forwarded to PyTorch's state loader.
            assign: Forwarded when supported by the installed PyTorch version.

        Returns:
            PyTorch incompatible-key report from the superclass loader.
        """
        clip_sd = self.text_encoder.state_dict()
        new_sd = OrderedDict()
        for k, v in clip_sd.items():
            new_sd["text_encoder." + k] = v
        for k, v in state_dict.items():
            if "text_encoder" not in k:
                new_sd[k] = v
        try:
            return super().load_state_dict(new_sd, strict=strict, assign=assign)
        except TypeError:
            return super().load_state_dict(new_sd, strict=strict)

    # ── Lightning training hooks ──────────────────────────────────────────────

    def allsplit_step(self, split: str, batch, batch_idx):
        """Run the shared multi-event loss with split-dependent timestep seeding.

        Args:
            split: Lightning split name. ``"train"`` samples timesteps normally;
                other values seed timestep sampling from event lengths.
            batch: Multi-event batch described by :meth:`_step`, or an empty
                batch to skip.
            batch_idx: Zero-based Lightning batch index; unused by this model.

        Returns:
            Scalar loss tensor on the model device, or ``None`` for an empty batch.
        """
        if not batch:
            return None
        if split == "train":
            return self._step(batch, split, deterministic=False)
        else:
            return self._step(batch, split, deterministic=True)

    def on_train_epoch_end(self):
        """Log the active optimizer learning rate before base epoch aggregation."""
        lr = float(self.trainer.optimizers[0].param_groups[0]["lr"])
        self.log("total/learning_rate", lr, rank_zero_only=True, sync_dist=False)
        return super().on_train_epoch_end()

    # ── core step ─────────────────────────────────────────────────────────────

    def _step(self, batch, split: str, deterministic: bool = False):
        """Compute one masked multi-event velocity-matching loss.

        Args:
            batch: Mapping with ``motions`` as ``N`` float tensors
                ``[B,L_i,138]`` in normalized CUSTOM138 layout, ``lengths`` as
                ``N`` integer tensors ``[B]``, ``seg_starts`` as global frame
                offsets ``[B,N]``, and ``texts`` as ``N`` lists of ``B`` strings.
                Stage 2 additionally requires ``verbs`` with the same nested-list
                layout. Tensors are transferred to ``self.device``.
            split: Split name used for logging and Stage-1 context sampling.
            deterministic: If true, seed the shared integer timestep ``[B]``
                from event lengths. This does not seed ``randn_like`` noise.

        Returns:
            Scalar float loss on ``self.device``: the mean of per-generated-event
            masked MSEs between predicted velocity and ``noise - motion``.

        Raises:
            ValueError: If Stage-2 LoRA routing is active but ``batch['verbs']``
                is absent.

        Notes:
            Stage 1 selects one or more context events with probability ``0.6``
            for multi-event training batches; those events enter clean and do not
            contribute loss. CFG dropout removes all event texts for a selected
            sample. The loss divisor assumes the 138-channel CUSTOM138 layout.
        """
        motions    = [m.to(self.device) for m in batch["motions"]]   # list[N] [B,L,138]
        lengths    = [l.to(self.device) for l in batch["lengths"]]   # list[N] [B]
        seg_starts = batch["seg_starts"].to(self.device)              # [B, N]

        B = motions[0].shape[0]
        N = len(motions)

        # ── Stage2 LoRA routing ───────────────────────────────────────────────
        # When a LoRA bank exists, derive per-event verb labels from batch["verbs"]
        # (the collate already provides list[N][B] of verb strings).  An event verb
        # that matches a bank entry routes its tokens through that verb's LoRA;
        # any other verb (or empty) → None → backbone-only for that event.
        verb_labels_list = None
        is_stage2 = self.denoiser.verb_lora_bank is not None
        if is_stage2:
            bank_verbs = set(self.denoiser.verb_lora_bank.moduleDic.keys())
            raw_verbs = batch.get("verbs", None)  # list[N][B] of str
            if raw_verbs is None:
                raise ValueError("Stage2 LoRA training requires batch['verbs'].")
            verb_labels_list = [
                [
                    (v if str(v).strip() in bank_verbs else None)
                    for v in raw_verbs[n]
                ]
                for n in range(N)
            ]

        # ── text encode with CFG dropout ──────────────────────────────────────
        # Per-sample dropout: all events for sample b are dropped together.
        # In Stage2, skip CFG dropout so the model always sees the verb text.
        drop_mask = [
            (not is_stage2) and random.random() < self.none_guidance_prob
            for _ in range(B)
        ]
        texts_for_enc = []                   # list[N] of list[B] of str
        for n in range(N):
            texts_n = [
                "" if drop_mask[b] else batch["texts"][n][b]
                for b in range(B)
            ]
            texts_for_enc.append(texts_n)

        with torch.no_grad():
            # list[N] of (pooled [B,1,768], seq [B,77,768])
            text_list = [self.text_encoder(ts) for ts in texts_for_enc]

        # ── timestep and noise ────────────────────────────────────────────────
        if deterministic:
            # Seed from sequence lengths for reproducible validation
            seed = 17
            for li in lengths:
                for v in li.cpu().tolist():
                    seed = (seed * 1000003 + int(v) + 0x9E3779B9) % 2147483647
            gen = torch.Generator(device=self.device)
            gen.manual_seed(seed)
            t = torch.randint(
                0, self.noise_scheduler.config.num_train_timesteps + 1,
                (B,), generator=gen, dtype=torch.long, device=self.device,
            )
        else:
            t = torch.randint(
                0, self.noise_scheduler.config.num_train_timesteps + 1,
                (B,), dtype=torch.long, device=self.device,
            )

        # ── add noise ─────────────────────────────────────────────────────────
        noisy_list = []
        noise_list = []
        for i in range(N):
            noise_i = torch.randn_like(motions[i])
            noisy_i = self.noise_scheduler.scale_noise(
                sample=motions[i].clone(), noise=noise_i, timestep=t
            )
            noisy_list.append(noisy_i)
            noise_list.append(noise_i)

        # ── Mode 2: randomly designate some events as context (Stage1 only) ──
        # In Stage2 we keep all events as "generate" so every target event
        # receives LoRA-influenced denoising and contributes to the LoRA gradient.
        context_mask = None
        if not is_stage2 and split == "train" and N > 1 and random.random() < 0.6:
            k = random.randint(1, N - 1)
            ctx_indices = set(random.sample(range(N), k))
            context_mask = [i in ctx_indices for i in range(N)]

        # Context events pass clean motion; generate events pass noisy motion
        hidden_states_list = [
            motions[i] if (context_mask is not None and context_mask[i]) else noisy_list[i]
            for i in range(N)
        ]

        # ── forward ───────────────────────────────────────────────────────────
        seg_starts_list = [seg_starts[:, i] for i in range(N)]
        pred_list = self.denoiser.forward_multievent(
            timestep=t,
            hidden_states_list=hidden_states_list,
            target_lengths_list=lengths,
            text_list=text_list,
            seg_starts_list=seg_starts_list,
            context_mask=context_mask,
            verb_labels_list=verb_labels_list,
        )

        # ── loss ──────────────────────────────────────────────────────────────
        # Stage1: MSE on all generate events.
        # Stage2: MSE only on events that have an active LoRA verb — backbone is frozen
        #         so only target events have non-zero gradients through the LoRA path.
        total_loss = torch.tensor(0.0, device=self.device)
        n_events_with_loss = 0

        for i in range(N):
            # Skip context events — their output is meaningless (not denoised)
            if context_mask is not None and context_mask[i]:
                continue

            # In Stage2, only batch elements whose verb at event i is a target verb
            # carry a non-zero LoRA gradient.  Build a per-element target mask and
            # restrict the loss to those elements, so the LoRA gradient is not diluted
            # by None-verb elements (which contribute zero gradient but inflate n_valid).
            elem_target = None
            if is_stage2:
                elem_target = torch.tensor(
                    [v is not None and str(v).strip() != "" for v in verb_labels_list[i]],
                    device=self.device,
                )  # [B]
                if not bool(elem_target.any()):
                    continue

            v_gt   = noise_list[i] - motions[i]   # [B, Li, 138]
            v_pred = pred_list[i]                  # [B, Li, 138]
            Li     = lengths[i]                    # [B]
            max_L  = v_gt.shape[1]

            # valid frame mask: [B, max_L]
            frame_idx = torch.arange(max_L, device=self.device).unsqueeze(0)
            mask = frame_idx < Li.unsqueeze(1)     # [B, max_L]
            if elem_target is not None:
                mask = mask & elem_target.unsqueeze(1)  # keep only target-verb elements
            n_valid = mask.sum()
            if n_valid == 0:
                continue

            # mean over (B, L, 138) valid elements
            sq_err = (v_pred - v_gt).pow(2) * mask.float().unsqueeze(-1)
            mse_i  = sq_err.sum() / (n_valid * 138)
            total_loss = total_loss + mse_i
            n_events_with_loss += 1

        if n_events_with_loss > 0:
            total_loss = total_loss / n_events_with_loss

        # ── log ───────────────────────────────────────────────────────────────
        on_step  = (split == "train")
        on_epoch = True
        prog_bar = True
        self.log(
            f"total/{split}", total_loss,
            on_step=on_step, on_epoch=on_epoch,
            prog_bar=prog_bar, sync_dist=True, batch_size=B,
        )
        return total_loss
