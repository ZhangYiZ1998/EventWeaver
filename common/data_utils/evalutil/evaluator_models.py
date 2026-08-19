"""Legacy InterCLIP text-motion evaluator architectures.

These models consume padded two-person motion batches and CLIP-tokenized text,
and produce 512D embeddings for contrastive training or retrieval evaluation.
New event/full-sequence evaluation paths use ``flexible_clip_evaluator.py``.
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import clip
from common.datautil import set_requires_grad
from models import *
from clip.simple_tokenizer import SimpleTokenizer as Tokenizer
from torch.utils.checkpoint import checkpoint
loss_ce = nn.CrossEntropyLoss()
tokenizer = Tokenizer()
class InterCLIP(nn.Module):
    """Encode paired-actor motion and text into scaled 512D embeddings.

    ``cfg.INPUT_DIM`` describes one actor's flattened per-frame feature width;
    :class:`MotionEncoder` therefore projects ``2 * INPUT_DIM`` values per
    frame. The text tower reuses frozen CLIP ViT-L/14@336 token embeddings and
    positional embeddings, followed by an eight-layer trainable transformer.
    """
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.latent_dim = cfg.LATENT_DIM
        self.motion_encoder = MotionEncoder(cfg)

        self.latent_dim = self.latent_dim

        clip_model, _ = clip.load("ViT-L/14@336px", device="cpu", jit=False)

        self.token_embedding = clip_model.token_embedding
        self.positional_embedding = clip_model.positional_embedding
        self.dtype = clip_model.dtype
        init_value = math.log(1 / 0.07)  # ≈ 2.659
        self.latent_scale = nn.Parameter(torch.ones([]) * init_value)

        set_requires_grad(self.token_embedding, False)

        textTransEncoderLayer = nn.TransformerEncoderLayer(
            d_model=768,
            nhead=8,
            dim_feedforward=cfg.FF_SIZE,
            dropout=0.1,
            activation="gelu",
            batch_first=True)
        self.textTransEncoder = nn.TransformerEncoder(
            textTransEncoderLayer,
            num_layers=8)
        self.text_ln = nn.LayerNorm(768)
        self.out = nn.Linear(768, 512)

        self.clip_training = "text_"
        self.l1_criterion = torch.nn.L1Loss(reduction='mean')

    def compute_loss(self, batch):
        losses = {}
        losses["total"] = 0

        # compute clip losses
        batch = self.encode_text(batch)
        batch = self.encode_motion(batch)

        mixed_clip_loss, clip_losses = self.compute_clip_losses(batch)
        losses.update(clip_losses)
        losses["total"] += mixed_clip_loss

        return losses["total"], losses

    def forward(self, batch):
        return self.compute_loss(batch)

    def compute_clip_losses(self, batch):
        """Compute symmetric in-batch contrastive cross entropy.

        Row ``i`` of the text and motion batches is treated as the sole positive
        pair. Embeddings are normalized for the similarity matrix, and the
        learned legacy scale is squared before applying logits.
        """
        mixed_clip_loss = 0.
        clip_losses = {}

        if 1:
            for d in self.clip_training.split('_')[:1]:
                if d == 'image':
                    features = self.clip_model.encode_image(batch['images']).float()  # preprocess is done in dataloader
                elif d == 'text':
                    features = batch['text_emb']
                motion_features = batch['motion_emb']
                # normalized features
                features_norm = features / features.norm(dim=-1, keepdim=True)
                motion_features_norm = motion_features / motion_features.norm(dim=-1, keepdim=True)

                logit_scale = self.latent_scale ** 2
                logits_per_motion = logit_scale * motion_features_norm @ features_norm.t()
                logits_per_d = logits_per_motion.t()

                batch_size = motion_features.shape[0]
                ground_truth = torch.arange(batch_size, dtype=torch.long, device=motion_features.device)

                ce_from_motion_loss = loss_ce(logits_per_motion, ground_truth)
                ce_from_d_loss = loss_ce(logits_per_d, ground_truth)
                clip_mixed_loss = (ce_from_motion_loss + ce_from_d_loss) / 2.

                clip_losses[f'{d}_ce_from_d'] = ce_from_d_loss.item()
                clip_losses[f'{d}_ce_from_motion'] = ce_from_motion_loss.item()
                clip_losses[f'{d}_mixed_ce'] = clip_mixed_loss.item()
                mixed_clip_loss += clip_mixed_loss

        return mixed_clip_loss, clip_losses

    def generate_src_mask(self, T, length):
        """Return a CPU float mask of shape ``(B, T)`` for valid frame prefixes."""
        B = length.shape[0]
        src_mask = torch.ones(B, T)
        for i in range(B):
            for j in range(length[i], T):
                src_mask[i, j] = 0
        return src_mask

    def encode_motion(self, batch):
        """Add a scaled motion embedding to a mutable legacy batch mapping.

        ``batch["motions"]`` must have shape ``(B, T, 2*INPUT_DIM)`` and
        ``batch["motion_lens"]`` must contain ``B`` valid-frame counts. The
        added ``motion_emb`` tensor has shape ``(B, 512)`` on the motion device
        and is L2-normalized before multiplication by ``latent_scale``.
        """
        batch["mask"] = self.generate_src_mask(batch["motions"].shape[1], batch["motion_lens"]).to(batch["motions"].device)
        batch.update(self.motion_encoder(batch))
        batch["motion_emb"] = batch["motion_emb"] / batch["motion_emb"].norm(dim=-1, keepdim=True) * self.latent_scale

        return batch

    def encode_text(self, batch):
        """Add scaled CLIP-transformer text embeddings to a mutable batch.

        Args:
            batch: Mapping whose ``text`` value is a sequence of ``B`` strings.

        Returns:
            The same mapping with ``text_emb`` of shape ``(B, 512)`` on the
            model device. CLIP tokenization truncates to its context limit.
        """
        device = next(self.parameters()).device
        raw_text = batch["text"]

        with torch.no_grad():
            text = clip.tokenize(raw_text, truncate=True).to(device)
            x = self.token_embedding(text).type(self.dtype)  # [batch_size, n_ctx, d_model]
            pe_tokens = x + self.positional_embedding.type(self.dtype)


        out = self.textTransEncoder(pe_tokens)
        out = self.text_ln(out)

        out = out[torch.arange(x.shape[0]), text.argmax(dim=-1)]
        out = self.out(out)

        batch['text_emb'] = out
        batch["text_emb"] = batch["text_emb"] / batch["text_emb"].norm(dim=-1, keepdim=True) * self.latent_scale

        return batch

class MotionEncoder(nn.Module):
    """Pool a padded flattened two-person sequence with a query token."""
    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg
        self.input_feats = cfg.INPUT_DIM
        self.latent_dim = cfg.LATENT_DIM
        self.ff_size = cfg.FF_SIZE
        self.num_layers = cfg.NUM_LAYERS
        self.num_heads = cfg.NUM_HEADS
        self.dropout = cfg.DROPOUT
        self.activation = cfg.ACTIVATION

        self.query_token = nn.Parameter(torch.randn(1, self.latent_dim))

        self.embed_motion = nn.Linear(self.input_feats*2, self.latent_dim)
        self.sequence_pos_encoder = PositionalEncoding(self.latent_dim, self.dropout, max_len=2000)

        seqTransEncoderLayer = nn.TransformerEncoderLayer(d_model=self.latent_dim,
                                                          nhead=self.num_heads,
                                                          dim_feedforward=self.ff_size,
                                                          dropout=self.dropout,
                                                          activation=self.activation,
                                                          batch_first=True)
        self.transformer = nn.TransformerEncoder(seqTransEncoderLayer, num_layers=self.num_layers)
        self.out_ln = nn.LayerNorm(self.latent_dim)
        self.out = nn.Linear(self.latent_dim, 512)


    def forward(self, batch):
        """Encode ``motions`` of shape ``(B, T, 2*INPUT_DIM)`` to ``(B, 512)``.

        ``batch["mask"]`` is a valid-frame mask with shape ``(B, T)``. The
        method mutates and returns ``batch`` by adding ``motion_emb``.
        """
        x, mask = batch["motions"], batch["mask"]
        #print(f"Input shape: {x.shape}")
        B, T, D  = x.shape

        #x = x.reshape(B, T, 2, -1)[..., :-4].reshape(B, T, -1)

        x_emb = self.embed_motion(x)

        emb = torch.cat([self.query_token[torch.zeros(B, dtype=torch.long, device=x.device)][:,None], x_emb], dim=1)

        seq_mask = (mask>0.5)
        token_mask = torch.ones((B, 1), dtype=bool, device=x.device)
        valid_mask = torch.cat([token_mask, seq_mask], dim=1)

        h = self.sequence_pos_encoder(emb)
        h = self.transformer(h, src_key_padding_mask=~valid_mask)
        h = self.out_ln(h)
        motion_emb = self.out(h[:,0])

        batch["motion_emb"] = motion_emb

        return batch
    

class InterCLIPV2(nn.Module):
    """Legacy dual-branch evaluator for actor action and pair interaction.

    The action branch encodes concatenated per-joint rot6d from two actors;
    the interaction branch encodes all pairwise joint-position distances.
    Enabled branches are selected by ``cfg.ACTION_USE`` and
    ``cfg.INTERACT_USE`` and each produces a scaled 512D embedding.
    """
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.motion_action_encoder = MoEncoder(cfg.ACTION,'motions')
        self.motion_interact_encoder = MoEncoder(cfg.DM,'dm')
        clip_model, _ = clip.load("ViT-L/14@336px", device="cpu", jit=False)
        self.token_embedding = clip_model.token_embedding
        self.positional_embedding = clip_model.positional_embedding
        self.dtype = clip_model.dtype
        init_value = math.log(1 / 0.07)  # ≈ 2.659
        self.scale_action = nn.Parameter(torch.ones([]) * init_value)
        self.scale_interact = nn.Parameter(torch.ones([]) * init_value)
        set_requires_grad(self.token_embedding, False)
        self.action_use = cfg.ACTION_USE
        self.interact_use = cfg.INTERACT_USE
        textTransEncoderLayer = nn.TransformerEncoderLayer(
            d_model=768,
            nhead=8,
            dim_feedforward=2048,
            dropout=0.1,
            activation="gelu",
            batch_first=True)
        self.textTransEncoder = nn.TransformerEncoder(
            textTransEncoderLayer,
            num_layers=8)
        self.text_ln = nn.LayerNorm(768)
        self.out_actionprj = nn.Linear(768, 512)
        self.out_interactprj = nn.Linear(768, 512)

        self.clip_training = "text_"
        self.l1_criterion = torch.nn.L1Loss(reduction='mean')

    def compute_loss(self, batch):
        losses = {}
        losses["total"] = 0

        # compute clip losses
        batch = self.encode_text(batch)
        batch = self.encode_motion(batch)

        mixed_clip_loss, clip_losses = self.compute_clip_losses(batch)
        losses.update(clip_losses)
        losses["total"] += mixed_clip_loss

        return losses["total"], losses

    def forward(self, batch):
        return self.compute_loss(batch)

    def compute_clip_losses(self, batch):
        """Compute symmetric diagonal-pair contrastive loss per enabled branch."""
        mixed_clip_loss = 0.
        clip_losses = {}
        for text, motion, name, scale,use in zip(['text_action','text_interact'],
                                             ['motions_emb', 'dm_emb'],
                                             ['act','inter'],
                                             [self.scale_action, self.scale_interact],
                                             [self.action_use, self.interact_use]):
            if not use:
                continue
            features = batch[text]
            motion_features = batch[motion]
            # normalized features
            features_norm = features / features.norm(dim=-1, keepdim=True)
            motion_features_norm = motion_features / motion_features.norm(dim=-1, keepdim=True)

            logit_scale = scale ** 2
            logits_per_motion = logit_scale * motion_features_norm @ features_norm.t()
            logits_per_d = logits_per_motion.t()

            batch_size = motion_features.shape[0]
            ground_truth = torch.arange(batch_size, dtype=torch.long, device=motion_features.device)

            ce_from_motion_loss = loss_ce(logits_per_motion, ground_truth)
            ce_from_d_loss = loss_ce(logits_per_d, ground_truth)
            clip_mixed_loss = (ce_from_motion_loss + ce_from_d_loss) / 2.

            clip_losses[f'd_{name}'] = ce_from_d_loss.item()
            clip_losses[f'motion_{name}'] = ce_from_motion_loss.item()
            clip_losses[f'mixed_{name}'] = clip_mixed_loss.item()
            clip_losses[f'scale_{name}'] = scale.item()
            mixed_clip_loss += clip_mixed_loss

        return mixed_clip_loss, clip_losses

    def generate_src_mask(self, T, length):
        """Return a CPU float mask of shape ``(B, T)`` for valid frame prefixes."""
        B = length.shape[0]
        src_mask = torch.ones(B, T)
        for i in range(B):
            for j in range(length[i], T):
                src_mask[i, j] = 0
        return src_mask

    def encode_motion(self, batch): # motion inputs have shape (B, T, J, 18)
        """Encode action and interaction features from two structured actors.

        ``motion1`` and ``motion2`` have shape ``(B, T, J, >=12)``. The action
        tensor concatenates rot6d channels ``6:12`` to shape ``(B,T,J,12)``;
        the interaction tensor contains pairwise XYZ distances with shape
        ``(B,T,J,J)``. Added embeddings have shape ``(B,512)``.
        """
        motion1,motion2 = batch['motion1'], batch['motion2']
        B,T,J,D = motion1.shape
        batch["mask"] = self.generate_src_mask(batch["motion1"].shape[1], batch["motion_lens"]).to(batch["motion1"].device)
        if self.action_use:
            batch["motions"] = torch.cat([motion1[...,6:12], motion2[..., 6:12]], dim=-1) # Angular velocity is intentionally omitted.
            batch.update(self.motion_action_encoder(batch))
            batch["motions_emb"] = batch["motions_emb"] / batch["motions_emb"].norm(dim=-1, keepdim=True) * self.scale_action
        if self.interact_use:
            batch["dm"] = torch.stack([motion1[:,:,i:i+1,:3]- motion2[:,:,:,:3] for i in range(J)], dim=2).norm(dim=-1) # (B,T,J,J)
            batch.update(self.motion_interact_encoder(batch))       
            batch["dm_emb"] = batch["dm_emb"] / batch["dm_emb"].norm(dim=-1, keepdim=True) * self.scale_interact
        return batch

    def encode_text(self, batch):
        """Encode text into separately projected action/interaction embeddings.

        Both legacy branches pool the transformer hidden state at CLIP's EOT
        position, then apply distinct action and interaction projections.
        """
        device = next(self.parameters()).device
        raw_text = batch["text"]

        with torch.no_grad():
            text = clip.tokenize(raw_text, truncate=True).to(device)
            x = self.token_embedding(text).type(self.dtype)  # [batch_size, n_ctx, d_model]
            pe_tokens = x + self.positional_embedding.type(self.dtype)

        out = self.textTransEncoder(pe_tokens)
        out = self.text_ln(out)
        sot_token = tokenizer.encoder["<|startoftext|>"]
        eot_token = tokenizer.encoder["<|endoftext|>"]
        sot_positions = text.argmax(dim=-1)  # Legacy action pooling uses the highest-token position (normally EOT).
        eot_positions = (text == eot_token).nonzero(as_tuple=True)[1]  
        out_action = out[torch.arange(out.size(0)), sot_positions]
        out_interact = out[torch.arange(out.size(0)), eot_positions]
        out_action = self.out_actionprj(out_action)
        out_interact = self.out_interactprj(out_interact)
        out_action = out_action / out_action.norm(dim=-1, keepdim=True) * self.scale_action
        out_interact = out_interact / out_interact.norm(dim=-1, keepdim=True) * self.scale_interact
        batch['text_action'] = out_action
        batch['text_interact'] = out_interact

        return batch



class MoEncoder(nn.Module):
    """Pool structured motion first over time and then over joints.

    The selected ``batch[name]`` tensor must have shape ``(B, T, J, INPUT_DIM)``.
    A valid-frame ``batch["mask"]`` controls temporal attention. During
    training, temporal and joint transformer calls may use activation
    checkpointing to trade compute for memory.
    """
    def __init__(self, cfg, name, checkpoint_enabled=True):
        super().__init__()
        self.cfg = cfg
        self.name = name
        self.checkpoint_enabled = checkpoint_enabled

        self.input_feats = cfg.INPUT_DIM
        self.latent_dim = cfg.LATENT_DIM
        self.ff_size = cfg.FF_SIZE
        self.num_layers = cfg.NUM_LAYERS
        self.num_heads = cfg.NUM_HEADS
        self.dropout = cfg.DROPOUT
        self.activation = cfg.ACTIVATION

        self.query_token_t = nn.Parameter(torch.randn(1, self.latent_dim))
        self.query_token_j = nn.Parameter(torch.randn(1, self.latent_dim))
        self.embed_motion = nn.Linear(self.input_feats, self.latent_dim)

        self.sequence_pos_encoder = PositionalEncoding(self.latent_dim, self.dropout, max_len=2000)

        TimeEncoderLayer = nn.TransformerEncoderLayer(
            d_model=self.latent_dim,
            nhead=self.num_heads,
            dim_feedforward=self.ff_size,
            dropout=self.dropout,
            activation=self.activation,
            batch_first=True
        )
        JointEncoderLayer = nn.TransformerEncoderLayer(
            d_model=self.latent_dim,
            nhead=self.num_heads,
            dim_feedforward=self.ff_size,
            dropout=self.dropout,
            activation=self.activation,
            batch_first=True
        )

        self.transformer_time = nn.TransformerEncoder(TimeEncoderLayer, num_layers=self.num_layers)
        self.transformer_joint = nn.TransformerEncoder(JointEncoderLayer, num_layers=self.num_layers)

        self.out_ln = nn.LayerNorm(self.latent_dim)
        self.out_t = nn.Linear(self.latent_dim, self.latent_dim)
        self.out_j = nn.Linear(self.latent_dim, 512)

    def forward(self, batch):
        """Add ``batch[name + '_emb']`` with shape ``(B, 512)`` and return it."""
        x, mask = batch[self.name], batch["mask"]
        B, T, J1, D = x.shape

        x = x.reshape(B * J1, T, D)
        x_emb = self.embed_motion(x)  # [B*J1, T, d_model]

        # Time axis encoding
        emb = torch.cat([self.query_token_t[torch.zeros(B * J1, dtype=torch.long, device=x.device)][:, None], x_emb], dim=1)
        expanded_mask = mask.repeat_interleave(J1, dim=0)
        seq_mask = (expanded_mask > 0.5)
        token_mask = torch.ones((B * J1, 1), dtype=torch.bool, device=x.device)
        valid_mask = torch.cat([token_mask, seq_mask], dim=1)
        h = self.sequence_pos_encoder(emb)

        if self.checkpoint_enabled and self.training:
            h = checkpoint(self.time_block, h, ~valid_mask, use_reentrant=False)
        else:
            h = self.transformer_time(h, src_key_padding_mask=~valid_mask)

        h = self.out_ln(h)
        t_emb = self.out_t(h[:, 0])  # [B*J1, d_model]

        # Joint axis encoding
        t_emb = t_emb.reshape(B, J1, -1)
        input = torch.cat([self.query_token_j[torch.zeros(B, dtype=torch.long, device=x.device)][:, None], t_emb], dim=1)
        h = self.sequence_pos_encoder(input)

        if self.checkpoint_enabled and self.training:
            h = checkpoint(self.transformer_joint, h, use_reentrant=False)
        else:
            h = self.transformer_joint(h)

        h = self.out_ln(h)
        motion_emb = self.out_j(h[:, 0])  # [B, 512]

        batch[self.name + '_emb'] = motion_emb
        return batch

    def time_block(self, x, src_key_padding_mask):
        return self.transformer_time(x, src_key_padding_mask=src_key_padding_mask)



class PositionalEncoding(nn.Module):
    """Add fixed sinusoidal positions to batch-first sequence tensors."""
    def __init__(self, d_model, dropout=0.0, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # pe = pe.unsqueeze(0)#.transpose(0, 1)

        self.register_buffer('pe', pe)

    def forward(self, x):
        # not used in the final model
        x = x + self.pe[:x.shape[1], :].unsqueeze(0)
        return self.dropout(x)


def set_requires_grad(nets, requires_grad=False):
    """Set ``requires_grad`` for every parameter in one or more modules.

    Args:
        nets: A module, list of modules, or ``None`` entries.
        requires_grad: Whether parameters should accumulate gradients.
    """
    if not isinstance(nets, list):
        nets = [nets]
    for net in nets:
        if net is not None:
            for param in net.parameters():
                param.requires_grad = requires_grad
