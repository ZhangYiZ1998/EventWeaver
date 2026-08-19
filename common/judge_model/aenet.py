"""Neural encoder and decoder blocks used by the motion autoencoders.

The blocks operate on in-memory PyTorch tensors and do not perform file I/O.
Sequence lengths are measured in frames or compressed motion tokens as noted by
each interface.
"""

import torch.nn as nn
import torch
from models.resnet import Resnet1D
from common.datautil import *
import numpy as np
import torch.nn.functional as F
class PercentageEncoding(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.linear = nn.Linear(1, d_model)

    def forward(self, rel_pos_percentage):

        return self.linear(rel_pos_percentage)  # (B, T_out, d_model)
    

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return x
    
    
class ConvEncoder(nn.Module):
    def __init__(self, opt,input_emb_width):
        super().__init__()
        blocks = []
        filter_t, pad_t = opt.stride_t * 2, opt.stride_t // 2
        blocks.append(nn.Conv1d(input_emb_width, opt.width, 3, 1, 1))
        blocks.append(nn.ReLU())
        for i in range(opt.down_t):
            input_dim = opt.width
            block = nn.Sequential(
                nn.Conv1d(input_dim, opt.width, filter_t, opt.stride_t, pad_t),
                Resnet1D(opt.width, opt.depth, opt.dilation_growth_rate, activation=opt.activation, norm=opt.norm),
            )
            blocks.append(block)
        blocks.append(nn.Conv1d(opt.width, opt.output_emb_width, 3, 1, 1))
        self.model = nn.Sequential(*blocks)

    def forward(self, x):
        return self.model(x)
    

class TransDecoder(nn.Module):
    """Expand compressed motion tokens into per-frame joint features."""

    def __init__(self, opt, ratio=4, input_width=512, outfeat=126):
        super().__init__()
        self.opt = opt
        self.ratio = ratio
        self.dropout = getattr(opt, 'dropout', 0.1)
        self.smpluse = opt.smpluse
        self.d_model = opt.d_model
        self.rel_pos_emb = nn.Embedding(self.ratio, self.d_model)
        self.abs_pos_emb = nn.Embedding(1024, self.d_model)
        self.input_emb_width = input_width
        self.token_proj = nn.Linear(input_width, self.d_model)

        decoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=opt.nhead,
            dim_feedforward=opt.ff_dim,
            dropout=self.dropout,
            activation="gelu",
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(decoder_layer, opt.num_layers)

        self.output_proj = nn.Linear(self.d_model, outfeat)

    def get_positional_encoding(self, T_in, ratio, device, batch_size):
        """Build relative-within-token and absolute-token position embeddings.

        Args:
            T_in: Number of compressed input tokens.
            ratio: Number of output frames represented by each input token.
            device: PyTorch device on which to create position indices.
            batch_size: Number of sequences.

        Returns:
            A pair of floating-point tensors, each shaped
            ``[batch_size, T_in * ratio, d_model]`` on ``device``.
        """
        rel_pos_ids = torch.arange(ratio, device=device).repeat(T_in)
        rel_pos_emb = self.rel_pos_emb(rel_pos_ids)
        rel_pos_emb = rel_pos_emb.unsqueeze(0).expand(batch_size, -1, -1)
        abs_pos_ids = torch.arange(T_in, device=device).repeat_interleave(ratio)
        abs_pos_emb = self.abs_pos_emb(abs_pos_ids)
        abs_pos_emb = abs_pos_emb.unsqueeze(0).expand(batch_size, -1, -1)
        return rel_pos_emb, abs_pos_emb

    def forward(self, x, mask=None):
        """Decode compressed tokens at the configured temporal expansion ratio.

        Args:
            x: Floating-point tensor of shape ``[B, T_token, input_width]``.
                The tensor and module must be on the same device.
            mask: Optional boolean padding mask of shape ``[B, T_token]`` where
                ``True`` marks a token that attention must ignore.

        Returns:
            Floating-point tensor of shape
            ``[B, T_token * ratio, outfeat]`` on the input device.

        Notes:
            Absolute token positions are limited to 1,024 entries by the
            learned embedding table.
        """
        B, T_in, D = x.shape
        ratio = self.ratio
        T_out = T_in * ratio
        x = self.token_proj(x)
        x = x.unsqueeze(2).repeat(1, 1, ratio, 1)
        x = x.reshape(B, T_out, self.d_model)
        mask = mask.unsqueeze(1).repeat(1, ratio, 1).reshape(B, T_out) if mask is not None else None
        rel_pos_emb, abs_pos_emb = self.get_positional_encoding(T_in, ratio, x.device, B)
        x = x + rel_pos_emb + abs_pos_emb
        x = self.transformer(x, src_key_padding_mask=mask)
        out = self.output_proj(x)
        return out
    


class ConvDecoder(nn.Module):
    def __init__(self, output_width, input_width, down_t, opt):
        super().__init__()
        # The remaining architecture parameters come from ``opt``.
        down_t = down_t
        width = opt.d_model if hasattr(opt, 'd_model') else opt.width
        depth = opt.depth
        dilation_growth_rate = opt.dilation_growth_rate
        activation = opt.activation
        norm = opt.norm
        blocks = []
        # filter_t, pad_t = stride_t * 2, stride_t // 2
        blocks.append(nn.Conv1d(input_width, width, 3, 1, 1))
        blocks.append(nn.ReLU())
        for i in range(down_t):
            out_dim = width
            block = nn.Sequential(
                Resnet1D(width, depth, dilation_growth_rate, reverse_dilation=True, activation=activation, norm=norm),
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv1d(width, out_dim, 3, 1, 1)
            )
            blocks.append(block)
        blocks.append(nn.Conv1d(width, width, 3, 1, 1))
        blocks.append(nn.ReLU())
        blocks.append(nn.Conv1d(width, output_width, 3, 1, 1))
        self.model = nn.Sequential(*blocks)
    def forward(self, x): # (B, T/ self.sample_rate, code_dim*len(jointgroup))
        x = x.permute(0, 2, 1)
        x = self.model(x)
        return x.permute(0, 2, 1)

class nnConvDecoder(ConvDecoder):
    def __init__(self, output_width, input_width, down_t, opt, transopt):
        super().__init__(output_width, input_width, down_t, opt)
        # The remaining architecture parameters come from ``opt``.
        width = opt.d_model if hasattr(opt, 'd_model') else opt.width
        self.output_conv = nn.Conv1d(width, output_width, 3, 1, 1)
        self.transdecoder = TranslationDecoder(transopt, down_t=down_t, pose_dim=width)
    def forward(self, x, trans=None): # (B, T/ self.sample_rate, code_dim*len(jointgroup))
        x = x.permute(0, 2, 1)
        
        pose_h = self.model(x)
        pose = self.output_conv(pose_h)
        if trans is not None:
            trans = trans.permute(0, 2, 1)
            trans = self.transdecoder(trans, pose_h)
            return pose.permute(0, 2, 1), trans.permute(0, 2, 1)
        else:
            return pose.permute(0, 2, 1), None


class MLPEncoder(nn.Module):
    """Map flattened per-token motion features to a latent vector."""

    def __init__(self, in_dim=132,hidden_dim=512, latent_dim=256, num_joints=22, vae_use=False):
        super().__init__()
        input_dim = in_dim * num_joints
        out_dim = latent_dim*2 if  vae_use else latent_dim
        self.vae_use = vae_use
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),  
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, out_dim)  # Produce the latent parameters.
        )

    def forward(self, x):
        """Encode a batch of flattened motion features.

        Args:
            x: Floating-point tensor whose final dimension is
                ``in_dim * num_joints``.

        Returns:
            Tensor with final dimension ``latent_dim``. When ``vae_use`` is
            enabled, this is a reparameterized sample from the predicted
            diagonal Gaussian rather than the mean itself.
        """
        x =  self.encoder(x)
        if self.vae_use:
            mu, logvar = x.chunk(2, dim=-1)
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std
        else:
            z = x
        return z


class TransEncoder(nn.Module):
    def __init__(self,
                 input_dim=18,         # Feature width per joint and frame.
                 rate=4,               # Frames represented by one token.
                 num_joints=22,        # Number of joints.
                 latent_dim=128,
                 num_layers=2,
                 num_heads=4):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_joints = num_joints
        self.input_dim = input_dim
        self.rate = rate
        self.total_input_dim = input_dim * rate  # Flattened per-joint token width.

        if input_dim == 18:
            type_per_frame = torch.tensor([0]*3 + [1]*3 + [2]*6 + [3]*6)
        elif input_dim == 12:
            type_per_frame = torch.tensor([2]*6 + [3]*6)
        elif input_dim == 9:
            type_per_frame = torch.tensor([0]*3 + [2]*6)
        elif input_dim == 6:
            type_per_frame = torch.tensor([2]*6)
        else:
            raise ValueError(f"Unsupported input_dim={input_dim}, must be 6/9/12/18")

        self.register_buffer('type_ids', type_per_frame.repeat(rate))  # shape: (input_dim × rate,)
        self.type_embed = nn.Embedding(4, 1)  # Four feature families at most.

        self.input_proj = nn.Linear(self.total_input_dim, latent_dim)
        self.input_norm = nn.LayerNorm(latent_dim)

        self.joint_embed = nn.Embedding(num_joints, latent_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, latent_dim))
        self.cls_pos = nn.Parameter(torch.randn(1, 1, latent_dim))
        self.joint_pos = nn.Parameter(torch.randn(1, num_joints, latent_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=num_heads,
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_proj = nn.Linear(latent_dim, latent_dim)

    def forward(self, x):
        """Pool a frame-block token across joints with a CLS token.

        Args:
            x: Floating-point tensor of shape
                ``[B, num_joints, input_dim * rate]`` on the module device.

        Returns:
            Floating-point latent tensor of shape ``[B, latent_dim]``.

        Raises:
            RuntimeError: If the joint count or flattened feature width does
                not match the configuration.
        """
 
        B, J, D = x.shape
        device = x.device

        # Distinguish position, velocity, and rotation feature families.
        type_emb = self.type_embed(self.type_ids.to(device)).T  # shape: (1, total_input_dim)
        x = x + type_emb  # Broadcast over batches and joints.

        # Project each joint token into the shared latent width.
        x = self.input_proj(x)         # (B, J, latent_dim)
        x = self.input_norm(x)

        # Retain joint identity before attention pools across the skeleton.
        joint_ids = torch.arange(self.num_joints, device=device).unsqueeze(0).expand(B, -1)  # (B, J)
        joint_emb = self.joint_embed(joint_ids)  # (B, J, latent_dim)
        x = x + joint_emb + self.joint_pos

        # The CLS output is the fixed-width representation of the frame block.
        cls_token = self.cls_token + self.cls_pos
        cls_token = cls_token.expand(B, -1, -1)   # (B, 1, latent_dim)
        x = torch.cat([cls_token, x], dim=1)      # (B, 1 + J, latent_dim)

        x = self.transformer(x)                   # (B, 1 + J, latent_dim)
        x = x[:, 0]                               # Select the CLS token.
        x = self.output_proj(x)                   # (B, latent_dim)

        return x


    
class PoseFiLM(nn.Module):
    """Apply a zero-initialized pose-conditioned residual FiLM update."""

    def __init__(self, C, k_ctx=8, rate=1):
        super().__init__()
        self.rate = rate

        self.tfilm_ctx = nn.Sequential(
            nn.Conv1d(C, C, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(C, 2 * C, kernel_size=k_ctx, stride=rate, padding=(k_ctx - 1) // 2)
        )

        for layer in self.tfilm_ctx:
            if isinstance(layer, nn.Conv1d):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

        self.tfilm_scale = nn.Parameter(torch.tensor(0.0)) 
        self.act = nn.SiLU()
        self.pw = nn.Conv1d(C, C, kernel_size=1)
        self.drop = nn.Dropout(p=0.1)

    def forward(self, x, h_pose):
        """Condition a temporal feature map on aligned pose features.

        Args:
            x: Floating-point tensor of shape ``[B, C, T_out]``.
            h_pose: Floating-point conditioning tensor of shape
                ``[B, C, T_pose]``. The configured convolution stride maps it
                to ``T_out``.

        Returns:
            Tensor shaped like ``x``. The learned residual is initially zero,
            which preserves the unconditioned decoder at initialization.
        """

        gamma_beta = self.tfilm_ctx(h_pose)
        gamma, beta = gamma_beta.chunk(2, dim=1)  # [B, C, T], [B, C, T]

        y = x + self.tfilm_scale * (gamma * x + beta)

        y = self.act(y)
        y = self.pw(y)
        return x + self.drop(y)
    


    

class TranslationDecoder(nn.Module):
    """Upsample low-rate translation latents with pose-conditioned FiLM."""

    def __init__(self, opt, down_t, pose_dim):
        super().__init__()
        self.opt = opt
        width = opt.width
        hidden_dim = opt.hidden_dim
        dilation_growth_rate = opt.dilation_growth_rate
        self.in_proj = nn.Conv1d(hidden_dim, width, kernel_size=1)
        self.pose_enc = nn.Conv1d(pose_dim, width, kernel_size=1)
        self.ups = nn.Upsample(scale_factor=2, mode='nearest')

        self.blocks = nn.ModuleList()
        self.ca_positions = nn.ModuleList()
        for i in range(down_t):
            block = nn.Sequential(
                Resnet1D(width, 2, dilation_growth_rate, reverse_dilation=True),
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv1d(width, width, 3, 1, 1)
            )
            self.blocks.append(block)
            self.ca_positions.append(
                PoseFiLM(C=width, k_ctx=7, rate=2**(down_t-i-1))
            )

        self.out = nn.Conv1d(width, opt.output_width, kernel_size=1)

    def forward(self, z_low, pose, k = None, k_len = None) :
        """Decode per-frame translation features.

        Args:
            z_low: Floating-point tensor of shape ``[B, hidden_dim, T_low]``.
            pose: Floating-point pose features of shape ``[B, pose_dim, T]``.
            k: Reserved compatibility argument; currently unused.
            k_len: Reserved compatibility argument; currently unused.

        Returns:
            Floating-point tensor of shape ``[B, output_width, T]`` on the
            input device, assuming the configured upsampling factor maps
            ``T_low`` to ``T``.
        """
        B, _, T_low = z_low.shape
        T = pose.shape[1]
        x = self.in_proj(z_low)                         # [B, C, T]
        h_pose = self.pose_enc(pose)                # [B, Cp, T]

        for i, blk in enumerate(self.blocks):
            x = blk(x)
            x = self.ca_positions[i](x, h_pose)

        dX_hat = self.out(x)                        # [B, C_out, T]
        return dX_hat
