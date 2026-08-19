"""Dormant legacy spatiotemporal blocks with optional two-person attention.

No in-repository consumer of this module is known. It is retained as a legacy
source variant and must not be interpreted as the active two-person protocol.
"""

import torch
import torch.nn as nn
from .utils import *
from models.motionAE import ROOTCAL
class TextMHABlock(nn.Module):
    """Legacy wrapper for trajectory-conditioned and optional cross-person attention."""

    def __init__(self,opt, mode):
        super().__init__()

        self.tsatten = STSelfAtten(opt, trajcond_mode= opt.trajcond_mode)
        self.mode = mode
        if mode == '2p':
            # The legacy two-person branch applies self-attention before cross-attention.
            self.p2_tsatten = STSelfAtten(opt, trajcond_mode= opt.trajcond_mode)
            self.p2_cross_attn = MHACrossAtten(opt,opt.d_model, residual=True, winmode=True, winsize=opt.winsize)
    
    def forward(self,x, timecond, cos_sin,x2=None,x2_pad_mask=None,
                 g_traj=None,history=None, attn_bias=None,
                 time_pad_mask=None,txt_cond=None,traj_repl_mask=None):
        """Run the legacy single- or two-person attention path.

        Args:
            x: Floating-point tensor of shape ``[B, T, P, d]``.
            timecond: Diffusion-timestep conditioning of shape ``[B, d]``.
            cos_sin: RoPE cosine/sine tensor of shape
                ``[2, B, T, rotary_dim]``.
            x2: Optional second-person features shaped ``[B, T, P, d]``.
            x2_pad_mask: Optional second-person temporal padding mask of shape
                ``[B, T]``; forwarded unchanged to cross-attention.
            g_traj: Optional projected trajectory conditioning.
            history: Optional history tensor shaped ``[B, 2, P, d]``.
            attn_bias: Optional temporal-attention bias.
            time_pad_mask: Optional temporal padding mask shaped ``[B, T]``.
            txt_cond: Optional text conditioning shaped ``[B, T, cond_dim]``.
            traj_repl_mask: Optional batch selector for hiding appended
                trajectory-group self-attention.

        Returns:
            A floating-point tensor with the same shape, dtype, and device as
            ``x``.
        """
        y = self.tsatten(x,timecond, cos_sin, g_traj,history, attn_bias, time_pad_mask,h_cond=txt_cond,traj_repl_mask=traj_repl_mask)
    
        if self.mode == '2p' and x2 is not None:
            y2 = self.p2_tsatten(y,timecond, cos_sin, g_traj,history, attn_bias, time_pad_mask)
            y2 = self.p2_cross_attn(y2, x2,timecond, time_pad_mask=time_pad_mask, key_padding=x2_pad_mask)
            y = y2.view_as(y)

        return y
    


class STBlock(nn.Module):
    """Dormant legacy diffusion block with an optional second-person branch.

    No in-repository consumer is known. The implementation retains its
    historical two-person masking behavior.
    """

    def __init__(self,opt ):
        super().__init__()
        self.mode = opt.mode
        d = opt.d_model
        h = opt.n_heads
        self.rootcal = opt.rotcal
        rotary_dim = int(d // h * opt.rotary_frac)
        self.rope = RotaryEmbedding(rotary_dim)
        self.motionproj = GroupwiseLinear(opt.motion_dim, d, g_idx=opt.g_idx)
        self.historyproj = GroupwiseLinear(opt.motion_dim, d, g_idx=opt.g_idx)
        self.trajsizeproj = nn.Linear( 1, opt.traj_dim//2) 
        self.trajproj = nn.Linear( opt.traj_dim+opt.traj_dim//2, d)
        st = []
        for i in range(opt.ts_num):
            st.append(TextMHABlock(opt,self.mode))
        self.ts_attn = TransSequential(st)

        self.t_embed = TimestepEmbedding(d_model=d)

        self.multihead_out = GroupwiseLinear(d, opt.motion_dim, g_idx=opt.g_idx)
        if opt.rotcal:
            self.rootcal = ROOTCAL(opt.motion_dim)
            set_requires_grad(self.rootcal, False)
        if self.mode == '2p':
            self.maskrate = opt.maskrate if hasattr(opt, 'maskrate') else 0.0
            self.p2motion_proj = STSelfAtten(opt,  trajcond_mode=None)
            self.mask_token = nn.Parameter(torch.zeros(opt.P,d))  # Learned replacement for masked person-two tokens.
    def forward(self, x, timestep, 
                pos_abs=None,
                g_traj=None,trajsize=None,
                other_motion = None,
                other_motion_pad_mask=None,history=None,
                other_history=None,**kwargs):
        """Predict grouped motion with optional legacy person-two conditioning.

        Args:
            x: Floating-point motion tensor of shape
                ``[B, T, P, motion_dim]`` on the module device.
            timestep: Diffusion timesteps of shape ``[B]``, conventionally in
                ``[0, 1]`` for this legacy block.
            pos_abs: Absolute frame indices shaped ``[B, T]`` for RoPE.
            g_traj: Global trajectory tensor shaped ``[B, D]`` or
                ``[B, 1, D]``; values are consumed without unit conversion.
            trajsize: Per-sample trajectory scale shaped ``[B]`` or ``[B, 1]``.
            other_motion: Optional second-person motion shaped
                ``[B, T, P, motion_dim]``.
            other_motion_pad_mask: Optional second-person temporal padding
                mask shaped ``[B, T]``.
            history: Optional primary-person history shaped
                ``[B, 2, P, motion_dim]``; slots store aggregate and recent
                history, respectively.
            other_history: Optional second-person history with the same layout.
            **kwargs: Attention arguments forwarded to the legacy stack.

        Returns:
            Predicted motion features shaped ``[B, T, P, motion_dim]``.

        Notes:
            The dormant two-person path only initializes its replacement mask
            while training with a positive mask rate. Calls outside that case
            may raise ``UnboundLocalError`` before producing an output.
        """
        x = self.motionproj(x)  # [B,T,P,d]
        history = self.historyproj(history) if history is not None else None  # [B,2,P,d]
        B, T, P, d = x.shape
        timecond = self.t_embed(timestep,d)  # [B,d]
        cos_sin = self.rope.get_cos_sin(pos_abs)  # [2,B,T,rotary_dim]
        trajsize_feat = self.trajsizeproj(trajsize.reshape(B,1))  # [B,traj_dim//2]
        g_traj = self.trajproj(torch.cat([g_traj.squeeze(1), trajsize_feat], dim=-1)) 
        g_traj = g_traj.unsqueeze(1).expand(-1,T,-1) if g_traj.dim()==2 else g_traj  # [B,T,d]
        x2 = None
        x2_pad_mask = None
        if self.mode == '2p' and other_motion is not None:
            x2 = self.motionproj(other_motion) # [B,T+2,P,d]
            x2his = self.motionproj(other_history) if other_history is not None else None  # [B,2,P,d]
            x2_pad_mask = other_motion_pad_mask
            if self.training == True and self.maskrate > 0:
                x2, x2_mask = self.setmask_token(x2)  # [B,T,P,d], [B,T,P]
            x2 = self.p2motion_proj(x2,timecond, cos_sin,attn_bias=x2_mask, time_pad_mask=x2_pad_mask,history = x2his)  # [B,T,P,d]

        y = self.ts_attn(x, timecond, cos_sin,g_traj=g_traj,x2=x2, x2_pad_mask=x2_pad_mask, **kwargs)  # [B,T,P,d]
        Z_out = self.multihead_out(y)  # [B,T,P,d]
        if self.rootcal:
            Z_out = self.recalculate_root(Z_out,kwargs['time_pad_mask'])
        return Z_out

    def recalculate_root(self, motion, timemask):
        """Replace legacy root groups using frozen leg/spine-derived features.

        Args:
            motion: Floating-point tensor shaped ``[B, T, P, motion_dim]``;
                groups 0, 3, and 4 feed ``ROOTCAL``, and groups 5 and 6 are
                replaced in place.
            timemask: Temporal mask shaped ``[B, T]`` and forwarded unchanged.

        Returns:
            The modified input tensor, preserving dtype and device.
        """

        legs_spin = motion[:,:,[0,3,4]]
        root_ori,root_trans = self.rootcal(legs_spin,timemask)
        motion[:,:,5] = root_ori
        motion[:,:,6] = root_trans
        return motion

    def setmask_token(self, x):
        """Replace independently sampled group tokens with learned mask tokens.

        Args:
            x: Floating-point tensor shaped ``[B, T, P, d]``.

        Returns:
            A tuple containing the modified tensor and a floating-point mask
            shaped ``[B, T, P]``, where 1 marks a replaced token.
        """
        B,T,P,d = x.shape
        mask = []
        for i in range(P):
            x1 = x[:,:,i,:]  # [B,T,d]
            prob = torch.rand(B,T, device=x.device)  # [B,T]
            mask_i = (prob < self.maskrate).float()
            mask.append(mask_i)
            x1[mask_i.bool()] = self.mask_token[i,:]
            x[:,:,i,:] = x1
        return x, torch.stack(mask, dim=-1)  # [B,T,P]
