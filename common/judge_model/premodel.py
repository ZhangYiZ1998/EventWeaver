"""Legacy spatiotemporal attention blocks with trajectory conditioning.

No in-repository consumer of this module is known. The classes are retained as
legacy source variants and are not presented as an active model protocol.
"""

import torch
import torch.nn as nn
from .utils import *
from models.motionAE import ROOTCAL

class STSelfAtten(nn.Module):
    """Legacy temporal-then-spatial attention layer.

    ``trajcond_mode='exgroup'`` appends trajectory conditioning as an extra
    spatial group, whereas ``'rootfuse'`` fuses it into the final/root group.
    No in-repository consumer of this legacy variant is known.
    """

    def __init__(self, opt,trajcond_mode=None):  # Seven groups for one person; six for a two-person target.
        super().__init__()
        dropout,ffn_mult,n_heads,d = opt.dropout, opt.ffn_mult, opt.n_heads, opt.d_model
        self.trajcond_mode,self.P = trajcond_mode, opt.P
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=n_heads,
            dim_feedforward=ffn_mult*d,
            dropout=dropout,
            activation="gelu",
            batch_first=True
        )

        self.temporal_attn = TemporalAttn(opt,trajcond_mode=trajcond_mode, layernum=opt.temporal_layernum)
        self.spatial_attn = nn.TransformerEncoder(decoder_layer, opt.spatial_layernum)

        self.adanorm = AdaNorm_cond(d_model=d,P=self.P, kind=opt.normkind, scale=opt.normscale)
        if self.trajcond_mode == 'exgroup':
            self.spa_pe = JointEmbeddingPE(jnum = self.P+1, d=d)
        else:
            self.spa_pe = JointEmbeddingPE(jnum = self.P, d=d)
            if self.trajcond_mode == 'rootfuse':
                self.rootfuse = nn.Linear(2*d, d)

        self.his_pe = nn.Parameter(torch.zeros(2,self.P,d))  # Distinguishes aggregate and recent history slots.
        


    def forward(self, xin, timecond, cos_sin, g_traj=None, history=None,
                 attn_bias=None, time_pad_mask=None,h_cond=None,traj_repl_mask=None):
        """Apply temporal and spatial attention to grouped motion features.

        Args:
            xin: Floating-point tensor of shape ``[B, T, P, d]`` on the
                module device.
            timecond: Diffusion-timestep conditioning of shape ``[B, d]``.
            cos_sin: RoPE cosine/sine tensor of shape
                ``[2, B, T, rotary_dim]``.
            g_traj: Optional projected trajectory tensor. It is reshaped to
                ``[B, T, 1, d]`` for ``exgroup`` or ``[B, T, d]`` for
                ``rootfuse``; values are consumed without unit conversion.
            history: Optional tensor of shape ``[B, 2, P, d]``; slot 0 is
                aggregate history and slot 1 is the most recent history.
            attn_bias: Optional temporal-attention bias forwarded unchanged.
            time_pad_mask: Optional temporal padding mask forwarded unchanged.
            h_cond: Optional conditioning tensor for adaptive normalization.
            traj_repl_mask: Optional batch selector. Selected rows mask the
                appended trajectory group from attending to itself.

        Returns:
            A floating-point tensor of shape ``[B, T, P, d]`` on the input
            device.
        """
        B,T,P,d = xin.shape
        x = xin
        x = self.adanorm(x, timecond,h_cond)
        if history is not None:
            assert history.shape == (B,2, P, d)
            history = history + self.his_pe.unsqueeze(0).expand(B, -1, -1, -1)  # [B,2,P,d]
        # Trajectory context is either appended as a group or fused into the root group.
        G = P
        if self.trajcond_mode != None:
            if g_traj is None:
                zero_traj = torch.zeros(B*T, 1, d, device=x.device)  # Zero denotes absent trajectory context.
                g_traj = zero_traj           
            if self.trajcond_mode == 'exgroup':
                g_traj_exp = g_traj.view(B,T,1,-1)              # [B,T,1,D]
                x = torch.cat([x,g_traj_exp], dim=2)  # [B,T, P+1, d]
                if history is not None :
                    # The synthetic trajectory group has no historical state.
                    history = torch.cat([history, torch.zeros(B,2,1,d, device=x.device)], dim=2) if history is not None else None
                G = P + 1
                spmask = torch.zeros(B,T, G,device=x.device).bool()  # False keeps every group visible by default.
                if traj_repl_mask is not None:
                    spmask[traj_repl_mask,:,-1] = True  # Hide self-attention for selected trajectory groups.
                spmask = spmask.reshape(B*T, G)  # [B*G,G]
            elif self.trajcond_mode == 'rootfuse':
                g_traj_exp = g_traj.view(B,T,-1)              # [B,T,1,D]
                x[:,:,-1,:] = self.rootfuse(torch.cat([x[:,:,-1,:], g_traj_exp], dim=-1)) # [B,T,P, d]
        x = self.temporal_attn(x, cos_sin=cos_sin, history=history, time_pad_mask=time_pad_mask, attn_bias=attn_bias)
        x = x.view(B*T, G, d)
        x = self.spa_pe(x)
        x = self.spatial_attn(x, src_key_padding_mask=spmask if self.trajcond_mode=='exgroup' else None)
        x = x[:,:P,:].view(B, T, P, d)
        return x
        
class STBlock(nn.Module):
    """Legacy diffusion block that projects grouped motion through ST attention.

    No in-repository consumer of this legacy variant is known. The output may
    optionally replace its root-orientation and root-translation groups via a
    frozen ``ROOTCAL`` module.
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
            st.append(STSelfAtten(opt,self.mode))
        self.ts_attn = TransSequential(st)

        self.t_embed = TimestepEmbedding(d_model=d)

        self.multihead_out = GroupwiseLinear(d, opt.motion_dim, g_idx=opt.g_idx)
        if opt.rotcal:
            self.rootcal = ROOTCAL(opt.motion_dim)
            set_requires_grad(self.rootcal, False)

    def forward(self, x, timestep, 
                pos_abs=None,
                g_traj=None,trajsize=None
                ,history=None,**kwargs):
        """Predict grouped motion features at one diffusion timestep.

        Args:
            x: Floating-point motion tensor of shape
                ``[B, T, P, motion_dim]`` on the module device.
            timestep: Diffusion timesteps of shape ``[B]``, conventionally in
                ``[0, 1]`` for this legacy block.
            pos_abs: Absolute frame indices of shape ``[B, T]`` used by RoPE.
            g_traj: Global trajectory tensor of shape ``[B, D]`` or
                ``[B, 1, D]``; values are consumed without unit conversion.
            trajsize: Per-sample trajectory scale of shape ``[B]`` or
                ``[B, 1]``, in the same coordinate units as ``g_traj``.
            history: Optional historical motion of shape
                ``[B, 2, P, motion_dim]``; slot 0 is aggregate history and
                slot 1 is the most recent history.
            **kwargs: Attention arguments forwarded to the legacy stack.
                When root recalculation is enabled, ``time_pad_mask`` must be
                present and have shape ``[B, T]``.

        Returns:
            Predicted motion features of shape ``[B, T, P, motion_dim]`` on
            the input device.
        """
        x = self.motionproj(x)  # [B,T,P,d]
        history = self.historyproj(history) if history is not None else None  # [B,2,P,d]
        B, T, P, d = x.shape
        timecond = self.t_embed(timestep,d)  # [B,d]
        cos_sin = self.rope.get_cos_sin(pos_abs)  # [2,B,T,rotary_dim]
        trajsize_feat = self.trajsizeproj(trajsize.reshape(B,1))  # [B,traj_dim//2]
        g_traj = self.trajproj(torch.cat([g_traj.squeeze(1), trajsize_feat], dim=-1)) 
        g_traj = g_traj.unsqueeze(1).expand(-1,T,-1) if g_traj.dim()==2 else g_traj  # [B,T,d]

        y = self.ts_attn(x, timecond, cos_sin,g_traj=g_traj, **kwargs)  # [B,T,P,d]
        Z_out = self.multihead_out(y)  # [B,T,P,d]
        if self.rootcal:
            Z_out = self.recalculate_root(Z_out,kwargs['time_pad_mask'])
        return Z_out

    def recalculate_root(self, motion, timemask):
        """Replace legacy root groups using frozen leg/spine-derived features.

        Args:
            motion: Floating-point tensor of shape ``[B, T, P, motion_dim]``.
                Groups 0, 3, and 4 feed ``ROOTCAL``; groups 5 and 6 are
                replaced in place.
            timemask: Temporal mask of shape ``[B, T]`` forwarded to
                ``ROOTCAL`` without reinterpretation.

        Returns:
            The input tensor with root-orientation and root-translation groups
            replaced, preserving dtype and device.
        """

        legs_spin = motion[:,:,[0,3,4]]
        root_ori,root_trans = self.rootcal(legs_spin,timemask)
        motion[:,:,5] = root_ori
        motion[:,:,6] = root_trans
        return motion

    def setmask_token(self, x):
        """Replace independently sampled group tokens with learned mask tokens.

        Args:
            x: Floating-point tensor of shape ``[B, T, P, d]``.

        Returns:
            A tuple containing the modified tensor and a floating-point mask of
            shape ``[B, T, P]``, where 1 marks a replaced token.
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
