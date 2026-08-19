"""Trajectory autoencoder components used by the judge-model code.

The transformer variant pools valid point features into one conditioning
vector and decodes two-dimensional coordinates at requested time fractions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from common.losses import vector_loss,error_path
class TrajEncoder(nn.Module):
    """Encode a masked point sequence as one trajectory-conditioning vector.

    Args:
        input_dim: Number of features per point. The default eight-channel
            layout is ``(x, y, r, g, b, h, s, v)``.
        d_model: Transformer feature width and output width.
        n_heads: Number of self-attention heads.
        ff_dim: Transformer feed-forward width.
        num_layers: Number of transformer encoder layers.
        dropout: Dropout probability used by each encoder layer.
    """

    def __init__(self,
                 input_dim = 8,   # (x,y,r,g,b,h,s,v)
                 d_model = 256,   # Transformer hidden width.
                 n_heads = 8,       
                 ff_dim = 512,       
                 num_layers = 4,     
                 dropout = 0.1     
                 ):
        super().__init__()

        self.input_proj = nn.Linear(input_dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True 
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model)
        )

        self.output_norm = nn.LayerNorm(d_model)

    def forward(self,point_feats,mask ):
        """Pool valid trajectory-point features.

        Args:
            point_feats: Floating-point tensor of shape ``[B, N, input_dim]``.
                Coordinate/color units are preserved; this module performs no
                unit conversion.
            mask: Boolean tensor of shape ``[B, N]`` on the same device;
                ``True`` marks a valid point and ``False`` marks padding.

        Returns:
            Floating-point tensor of shape ``[B, d_model]`` on the input
            device.

        Raises:
            TypeError: If ``mask`` is ``None``; the legacy signature requires
                an explicit validity mask.
        """

        B, N, _ = point_feats.shape

        # Project each point before contextualizing it with valid neighbors.
        x = self.input_proj(point_feats)

        padding_mask = ~mask  

        per_point = self.transformer_encoder(x, src_key_padding_mask=padding_mask)

        if mask is not None:
            mask_float = mask.float().unsqueeze(-1)  # [B, N, 1]
        else:
            mask_float = torch.ones((B, N, 1), device=point_feats.device)

        # Pool only valid points so padding does not change the conditioning vector.
        summed = torch.sum(per_point * mask_float, dim=1)         # [B, d_model]
        counts = torch.clamp(torch.sum(mask_float, dim=1), min=1) # [B, 1]; clamping avoids division by zero.
        global_feat = summed / counts                             # [B, d_model]

        global_feat = self.output_norm(global_feat)

        return  global_feat
    

class TrajDecoder(nn.Module):
    """Decode two-dimensional coordinates from time and trajectory context.

    Args:
        d_time: Number of scalar time features per output step.
        d_model: Transformer hidden width and conditioning width.
        n_heads: Number of self-attention heads.
        ff_dim: Transformer feed-forward width.
        num_layers: Number of transformer encoder layers.
        dropout: Dropout probability used by each encoder layer.
    """

    def __init__(self,
                 d_time = 1,
                 d_model= 256,
                 n_heads = 8,
                 ff_dim= 512,
                 num_layers = 4,
                 dropout = 0.1
                 ):
        super().__init__()

        self.time_proj = nn.Linear(d_time, d_model)

        self.cond_proj = nn.Linear(d_model, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model)
        )

        self.output_proj = nn.Linear(d_model, 2)

    def forward(self,time_inputs,cond_feat,mask = None) :
        """Decode a coordinate at each valid requested time step.

        Args:
            time_inputs: Floating-point tensor of shape ``[B, T, d_time]``.
                Current callers use unitless normalized trajectory progress.
            cond_feat: Floating-point conditioning tensor of shape
                ``[B, d_model]`` on the same device.
            mask: Boolean validity mask of shape ``[B, T]``; ``True`` marks a
                requested output and ``False`` marks padding.

        Returns:
            Floating-point coordinates of shape ``[B, T, 2]``. Coordinate
            units are learned from the training targets and are not converted.

        Raises:
            TypeError: If ``mask`` is ``None``; despite the legacy default, an
                explicit validity mask is required by the implementation.
        """
        B, T, _ = time_inputs.shape

        x_time = self.time_proj(time_inputs)  # [B, T, d_model]

        cond_mapped = self.cond_proj(cond_feat)           # [B, d_model]
        cond_token = cond_mapped.unsqueeze(1)             # [B, 1, d_model]

        x = torch.cat([cond_token, x_time], dim=1)        # [B, T+1, d_model]

        time_mask = ~mask

        prefix_mask = torch.zeros((B, 1), dtype=torch.bool, device=x.device)
        padding_mask = torch.cat([prefix_mask, time_mask], dim=1)  # [B, T+1]

        out = self.transformer(x, src_key_padding_mask=padding_mask)  # [B, T+1, d_model]

        per_time = out[:, 1:, :]  # [B, T, d_model]

        coords = self.output_proj(per_time)  # [B, T, 2]
        return coords



class TrajAutoencoder(nn.Module):
    """Encode raster or point trajectories and reconstruct 2-D coordinates.

    ``opt.encodertype`` selects a CNN image encoder or the masked transformer
    point encoder. A learned affine transform conditions the latent vector on
    the per-sample trajectory size before decoding.

    Args:
        opt: Configuration with ``encodertype``, ``in_channels``, ``d_model``,
            ``n_heads``, ``ff_dim``, ``enc_layers``, ``dec_layers``, ``dropout``,
            and ``d_time`` fields.
    """

    def __init__(self,opt):
        super().__init__()
        self.encodertype = opt.encodertype
        if opt.encodertype == 'cnn':
            self.encoder = nn.Sequential(
                nn.Conv2d(opt.in_channels, 32, 4, stride=2, padding=1),  # 128x128
                nn.ReLU(),
                nn.Conv2d(32, 64, 4, stride=2, padding=1),           # 64x64
                nn.ReLU(),
                nn.Conv2d(64, 128, 4, stride=2, padding=1),          # 32x32
                nn.ReLU(),
                nn.Conv2d(128, 256, 4, stride=2, padding=1),         # 16x16
                nn.ReLU(),
                nn.Conv2d(256, opt.d_model, 4, stride=2, padding=1),     # 8x8
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 1)),                       # [B, d_model, 1, 1]
                nn.Flatten(start_dim=1)                              # [B, d_model]
            )
        elif opt.encodertype == 'transformer':
            self.encoder = TrajEncoder(opt.in_channels, opt.d_model, opt.n_heads, opt.ff_dim, opt.enc_layers, opt.dropout)

        self.decoder = TrajDecoder(opt.d_time, opt.d_model, opt.n_heads, opt.ff_dim, opt.dec_layers, opt.dropout)

        self.sizeada = nn.Linear(1, 2*opt.d_model)

    def forward(self,
                point_feats,
                time_inputs,
                outputmask,
                size,
                inputmask=None,
                ):
        """Reconstruct a trajectory from source features and requested times.

        Args:
            point_feats: Floating-point source tensor. The CNN encoder expects
                ``[B, in_channels, H, W]``; the transformer expects
                ``[B, N, in_channels]``.
            time_inputs: Floating-point tensor of shape ``[B, T, d_time]``;
                current callers use unitless normalized trajectory progress.
            outputmask: Boolean tensor of shape ``[B, T]`` where ``True`` marks
                a valid requested coordinate and ``False`` marks padding.
            size: Floating-point tensor of shape ``[B, 1]`` in the same units
                as the target coordinates.
            inputmask: For the transformer encoder, a boolean tensor of shape
                ``[B, N]`` where ``True`` marks a valid input point. It is
                ignored by the CNN encoder.

        Returns:
            Floating-point coordinate tensor of shape ``[B, T, 2]`` on the
            input device and in the training target's coordinate units.
        """
        # Encode before applying size-dependent affine conditioning.
        cond_feat = self.encode(point_feats, inputmask)
        cond_feat = self.size_adjust(cond_feat, size)  
        # Decode only after the global scale has modulated the latent vector.
        coords = self.decoder(time_inputs, cond_feat, outputmask)
        return coords

    def encode(self, point_feats, inputmask):
        """Encode source trajectory features without size conditioning.

        Args:
            point_feats: CNN input ``[B, C, H, W]`` or transformer input
                ``[B, N, C]``, depending on ``encodertype``.
            inputmask: Transformer boolean validity mask ``[B, N]`` with
                ``True`` for valid points; ignored by the CNN encoder.

        Returns:
            Floating-point latent tensor of shape ``[B, d_model]``.
        """
        if self.encodertype == 'cnn':
            z =  self.encoder(point_feats)
        elif self.encodertype == 'transformer':
            z = self.encoder(point_feats, inputmask)
        return z
    def compute_loss(self, point_feats, input, outputmask,inputmask= None):
        """Run the legacy reconstruction-loss wrapper without a size argument.

        Args:
            point_feats: Source tensor accepted by :meth:`encode`.
            input: Floating-point tensor of shape ``[B, T, >=3]``. Channels
                ``0:2`` are target coordinates and channel ``2`` is unitless
                normalized trajectory progress.
            outputmask: Boolean tensor of shape ``[B, T]`` with ``True`` at
                valid target frames.
            inputmask: Optional transformer input validity mask ``[B, N]``.

        Returns:
            A pair ``(loss, losses)`` where ``loss`` is the scalar
            ``mse + velocity + 0.5 * amplitude`` objective and ``losses`` maps
            ``mse``, ``vel``, ``amp``, and ``dir`` to scalar tensors.

        Notes:
            This dormant compatibility wrapper passes ``inputmask`` into the
            positional ``size`` slot of :meth:`forward` and does not pass an
            encoder mask. It is unsafe when ``inputmask`` is absent or is not
            a floating-point ``[B, 1]`` size tensor. No in-repository caller is
            currently known; the behavior is documented rather than changed.
        """
        gt = input[:, :, :2]  # [B, T, 2]
        timepercent = input[:, :, 2:3]

        coords = self.forward(point_feats, timepercent, outputmask, inputmask)
        mseloss = nn.MSELoss()(coords[outputmask], gt[outputmask])

        amp_err , vel_err , dir_err = vector_loss(coords, gt, outputmask)
        losses = {
            'mse': mseloss,
            'vel': vel_err,
            'amp': amp_err,
            'dir': dir_err,
        }
        loss = mseloss + vel_err + amp_err*0.5
        return loss, losses

    def size_adjust(self, trajcond, size):
        """Apply learned size-dependent affine modulation to a latent vector.

        The transform is ``trajcond * (1 + gamma(size)) + beta(size)``. The
        explicit identity offset preserves the unmodulated scale when the
        learned ``gamma`` is zero.

        Args:
            trajcond: Floating-point tensor of shape ``[B, d_model]``.
            size: Floating-point tensor of shape ``[B, 1]`` in target-coordinate
                units and on the same device as ``trajcond``.

        Returns:
            Modulated tensor with the same shape, dtype, and device as
            ``trajcond``.
        """
        x = self.sizeada(size)
        gamma, beta = x.chunk(2, dim=-1)

        return trajcond * (1+gamma) + beta

    def compute_loss2(self, point_feats, input, outputmask,size):  # ``size`` has shape [B, 1].
        """Compute size-normalized losses from pre-encoded trajectory features.

        Args:
            point_feats: Pre-encoded floating-point features of shape
                ``[B, d_model]``; despite the legacy name, raw points are not
                encoded by this method.
            input: Floating-point tensor of shape ``[B, T, >=3]``. Channels
                ``0:2`` contain target coordinates and channel ``2`` contains
                unitless normalized trajectory progress.
            outputmask: Boolean validity mask of shape ``[B, T]`` with
                ``True`` at scored frames.
            size: Floating-point scale tensor of shape ``[B, 1]`` in the same
                units as coordinates. Both predictions and targets are divided
                by this value before loss evaluation.

        Returns:
            A pair ``(loss, losses)`` where ``loss`` is the scalar
            ``mse + velocity + 0.5 * amplitude`` objective and ``losses`` maps
            ``mse``, ``vel``, ``amp``, and ``dir`` to scalar tensors.

        Notes:
            ``size`` must be nonzero; the implementation does not clamp it.
        """
        gt = input[:, :, :2]  # [B, T, 2]
        timepercent = input[:, :, 2:3]
        z = self.size_adjust(point_feats, size)
        coords = self.decoder(timepercent, z, outputmask)
        size = size.unsqueeze(-1)
        gt = gt/size
        coords = coords/size
        mseloss = nn.MSELoss()(coords[outputmask], gt[outputmask])

        amp_err , vel_err , dir_err = vector_loss(coords, gt, outputmask)
        losses = {
            'mse': mseloss,
            'vel': vel_err,
            'amp': amp_err,
            'dir': dir_err,
        }
        loss = mseloss + vel_err + amp_err*0.5
        return loss, losses
