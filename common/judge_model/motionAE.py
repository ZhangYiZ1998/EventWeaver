"""Motion autoencoders and the shared root-orientation/translation predictor."""

import torch.nn as nn
import torch
from models.quantize_cnn import QuantizeEMAReset
from models.smpl_joint import SMPLJoint
from common.datautil import *
from models.aenet import *
from functools import partial
from common.datautil import LatentNormalizer
class TMotionAE(nn.Module):
    """Encode frame blocks and reconstruct joint motion plus root translation."""

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.sample_rate = opt.rate
        self.Joint_num = opt.Joint_num
        self.encodertype = opt.encodertype
        self.decoder_type = opt.decoder_type
        self.latent_dim = opt.latent_dim
        self.inJ_dim = opt.input_J_width
        self.outJ_dim = opt.output_J_width
        self.partencoder = opt.partencoder
        self.translation_opt = opt.translation


        self.translationencoder = MLPEncoder(in_dim= 6*self.sample_rate, 
                                             hidden_dim= self.translation_opt.hidden_dim,
                                             latent_dim=self.translation_opt.latent_dim,
                                             num_joints = 1,
                                             vae_use=opt.vae_use)

        if self.decoder_type == 'trans':
            self.transdecoder = TransDecoder(opt.Decoder,
                                        ratio=opt.rate,
                                        input_width=opt.latent_dim,
                                        outfeat=self.outJ_dim*self.Joint_num)
        elif self.decoder_type == 'conv':
            self.convdecoder = nnConvDecoder( output_width=self.outJ_dim*self.Joint_num,
                                            input_width=opt.latent_dim,
                                            down_t=self.sample_rate//2,
                                            opt=opt.ConvDecoder,
                                            transopt=self.translation_opt
                                            )

        if self.encodertype == 'mlp':
            self.Encoder = partial(MLPEncoder, in_dim=self.inJ_dim*self.sample_rate,
                                    hidden_dim=opt.hidden_dim,vae_use=opt.vae_use)
        elif self.encodertype == 'trans':
            self.Encoder = partial(TransEncoder, input_dim=self.inJ_dim,
                                    rate=self.sample_rate,
                                    num_layers=2, num_heads=4)

        if self.partencoder:
            self.encoders = nn.ModuleDict({
                part: self.Encoder(num_joints=len(joints), latent_dim=opt.partlatent_dim)
                for part, joints in jointgroup.items()
            })
            self.latent_proj = nn.Linear(len(jointgroup) * opt.partlatent_dim, self.latent_dim)
        else:
            self.encoders = self.Encoder(num_joints=self.Joint_num, latent_dim=self.latent_dim)

        quant_opt = opt.Quantizer
        self.quant = quant_opt.type != 'none'
        if self.quant:
            self.quantizers =  QuantizeEMAReset(quant_opt.nb_code, self.latent_dim, quant_opt.mu)
        
        set_requires_grad(self.convdecoder.model, False)
        set_requires_grad(self.convdecoder.output_conv, False)
        set_requires_grad(self.encoders, False)
        self.d18normer = Normalizer()
        self.pvnormer = pvNormalizer()
        self.smpl = SMPLJoint('models/SMPLX_NEUTRAL.npz')


    def encode_forward(self, input):# (N, r, J, D)
        """Encode normalized frame blocks and optionally vector-quantize them.

        Args:
            input: Floating-point tensor containing ``N`` frame blocks. With
                part encoders it has shape ``[N, rate, J, input_J_width]``;
                otherwise the MLP path accepts the same tensor and flattens it,
                while the transformer path rearranges it per joint.

        Returns:
            Tuple ``(latent, vq_loss, perplexity_log, usage_stats, code_idx)``.
            ``latent`` has shape ``[N, latent_dim]``. Quantizer diagnostics and
            indices may be ``None`` when quantization is disabled.
        """
        loss = .0
        perplelog = {}
        user_stats = None
        perplexity = .0
        if self.partencoder:
            part_data = {}
            code_idx = None
            for part, joints in jointgroup.items():
                if self.encodertype == 'mlp':
                    part_data[part] = input[:, :, joints, :].contiguous().reshape(input.size(0), -1)
                elif self.encodertype == 'trans':
                    part_data[part] = input[:, :, joints, :].contiguous().reshape(input.size(0),input.size(1), -1)  # (N, J*dim, r)

            z = {part: self.encoders[part](data) for part, data in part_data.items()}
            xz = [data for part,data in z.items()]
            xz = torch.cat(xz, dim=1).squeeze() #(N,dim*len(jointgroup))
            xz = self.latent_proj(xz)  # (N, latent_dim)
            
        else:
            if self.encodertype == 'mlp':
                input = input.reshape(input.shape[0], -1)  # (N, r*J*D)
            elif self.encodertype == 'trans':
                input = input.reshape(input.shape[0], self.Joint_num, self.sample_rate*self.inJ_dim)  # (N, J, r*dim)

            z = self.encoders(input)  # (N, latent_dim, 1)
            z = F.normalize(z, p=2, dim=-1).unsqueeze(-1)  # Unit-normalize latent vectors before quantization.
            xz,loss,perplexity,user_stats,code_idx = self.quantizers(z) if self.quant else z
            xz = xz.squeeze(-1)  # (N, latent_dim)
            loss += loss
            perplexity += perplexity
            user_stats = user_stats
            perplelog['p'] = perplexity
        return xz, loss, perplelog, user_stats, code_idx



    def decode(self,z, trans, mask=None):
        if self.decoder_type == 'trans':
            recon = self.transdecoder(z, mask=mask)  # (N, sl * rate, J*6+3)
        elif self.decoder_type == 'conv':
            recon,t_recon = self.convdecoder(z,trans)
        return  recon,t_recon


    def preprocess(self, x, length, sequence_len=1, step=1):
        """Normalize motion and split it into fixed-rate frame blocks.

        Args:
            x: Floating-point motion tensor of shape ``[B, T, J, 18]``. The
                final axis stores global position/velocity in ``0:6`` and
                rotation-related features in ``6:18``.
            length: Integer tensor-like object of shape ``[B]`` containing valid
                sequence lengths in frames. Values above the retained multiple
                of ``rate`` are clipped in place.
            sequence_len: Number of compressed tokens per extracted chunk.
            step: Compatibility argument; extraction currently advances by
                ``rate`` frames regardless of this value.

        Returns:
            ``(motion_chunks, translation_chunks, T_kept, lengths)`` where the
            tensors have shapes ``[N, sequence_len * rate, J, 18]`` and
            ``[N, sequence_len * rate, 6]``. Returns ``None`` if no complete
            chunk can be formed.
        """
        B, T, J, D = x.shape
        d = T % self.sample_rate
        if d > 0:
            x = x[:, :-d, :, :]
            T_max = T - d
        else:
            T_max = T
        rate = self.sample_rate
        frame_len = sequence_len * rate
        x_chunks = []
        t_chunks = []
        glob = x[..., 0:6]  # (B, T, J, 6)
        trans =  glob[...,0:1,:]
        pvgt = glob - trans  # (B, T, J, 6)
        angel = x[..., 6:18]  # (B, T, J, 12)
        if self.decoder_type == 'trans':
            angel[...,0:1,:6] = align_forward(angel[...,0:1,:6])#(N,2,1,6)


        fwpv = self.pvnormer.forward(pvgt)  # (B, T, J, 6)
        fwag = self.d18normer.forward(angel,'angel')  # (B, T, J, 12)
        normed_trans = self.d18normer.forward(trans,'trans')  # (B, T, J, 6)
        normed_x = torch.cat([fwpv, fwag], dim=-1)  # (B, T, J, 18)
        
        for b in range(B):
            t = T_max
            step = self.sample_rate
            max_start = t - frame_len + 1

            if length[b] > T_max:
                length[b] = T_max

            if max_start <= 0:
                continue

            for start in range(0, max_start, step):
                t_start = start
                t_end = start + frame_len
                if t_end > t:
                    continue
                chunk = normed_x[b:b+1, t_start:t_end, :, :].contiguous()  # (1, sequence_len * rate, J, D)
                tchunk = normed_trans[b:b+1, t_start:t_end, :, :].contiguous()
                x_chunks.append(chunk)
                t_chunks.append(tchunk)
        if not x_chunks:
            return None
        x_all = torch.cat(x_chunks, dim=0)  # (N, sequence_len * rate, J, D)
        t_all = torch.cat(t_chunks, dim=0).squeeze()  # (N, sequence_len * rate, 6)
        return x_all, t_all, T_max, length


    def compute_loss(self, x, length, sequence_len=1, step=1):
        """Compute normalized global-position and velocity reconstruction loss.

        Args:
            x: Floating-point motion tensor of shape ``[B, T, J, 18]``.
            length: Integer tensor-like object of shape ``[B]`` with valid frame
                counts.
            sequence_len: Compressed tokens per preprocessing chunk.
            step: Forwarded to :meth:`preprocess`; currently has no effect on
                the extraction stride.

        Returns:
            Pair ``(total_loss, losses)``. ``total_loss`` is a scalar tensor and
            ``losses`` maps ``"posi"`` and ``"vel"`` to scalar tensors.

        Raises:
            ValueError: If ``input_J_width`` is not one of 6, 9, 12, or 18.
        """
        B, _, J, D = x.shape
        proced_x, trans, T, length = self.preprocess(x, length, sequence_len=sequence_len, step=step) # (N, r, J, D)
        if self.inJ_dim == 18:
            input = proced_x
        elif self.inJ_dim == 12:
            input = proced_x[..., 6:18]
        elif self.inJ_dim == 9:
            input = torch.cat([proced_x[..., :3], proced_x[..., 6:12]], dim=-1) 
        elif self.inJ_dim == 6:
            input = proced_x[..., 6:12]
        else:
            raise ValueError(f"Unsupported input_J_width: {self.inJ_dim}")

        xz, vqloss, perplelog, user_stats, code_idx = self.encode_forward(input)  # xz: (N, sequence_len, ...)
        zt = self.translationencoder(trans.reshape(trans.shape[0], -1))  # (N, r*6)--(N,64)
        losses = {}

        xgt = self.d18normer.forward(x[:,:T,:,:6],'glob') 
        xz = xz.reshape(B, -1, self.latent_dim)
        zt = zt.reshape(B, -1, self.translation_opt.latent_dim)
        mask_x, mask_xz, velmask_x = self.getmasks(xgt, xz, length)  

        logit,t_recon = self.decode(xz,zt,mask= ~mask_xz)  # (N, T//rate, latent_dim)--> (N, T, J*dim)
        logit = logit.reshape(B, T, J, -1)

        # initial_position = torch.zeros(B, 1, 1, 3, device=t_recon.device)  
        # t_recon = torch.cat([initial_position, t_recon], dim=1)
        # t_recon = torch.cumsum(t_recon, dim=1)[:,:T]

        bwtran = self.d18normer.backward(t_recon, 'tranposi').squeeze()
        bwlogit = self.d18normer.backward(logit, 'rot')
        d18pre = split_motion(bwtran, bwlogit, self.smpl, 22)
        d18pre[...,:3] -= torch.tensor([ 0.0031232, -0.3514074,  0.0120365], device=d18pre.device).reshape(1,1,1,3)
        d18pre = self.d18normer.forward(d18pre[...,:6], 'glob')

        losses['posi'] = self.compute_mse_loss(d18pre[...,0:3][mask_x], xgt[...,0:3][mask_x])
        losses['vel'] = self.compute_mse_loss(d18pre[...,3:6][velmask_x], xgt[...,3:6][velmask_x])

        total_loss = 0.0
        for term in losses.keys():
            total_loss += losses[term]
        return  total_loss,losses


    def forward(self, x, length, sequence_len=1, step=1):
        return self.compute_loss(x, length, sequence_len=sequence_len, step=step)

    def compute_mse_loss(self, pred, target):
        mse_loss = nn.functional.mse_loss(pred, target, reduction='mean')
        return mse_loss

    def getmasks(self, x,xz, length):
        """Build valid-frame, valid-token, and valid-velocity masks.

        Args:
            x: Tensor of shape ``[B, T_frame, J, D]``.
            xz: Tensor of shape ``[B, T_token, ...]``.
            length: Integer tensor of shape ``[B]`` measured in frames.

        Returns:
            Three boolean tensors shaped ``[B, T_frame]``, ``[B, T_token]``,
            and ``[B, T_frame]``. ``True`` always denotes a valid value; the
            velocity mask excludes the final valid frame because it has no
            following-frame difference.
        """
        B,T_max,J,D = x.shape
        sample_rate = self.sample_rate
        enc_lens = (length // sample_rate)
        T_enc_max = xz.size(1)
        glens = enc_lens * sample_rate
        # These masks use True for valid data, unlike Transformer padding masks.
        mask_x = torch.arange(T_max, device=x.device)[None, :] < glens[:, None]  # (B, T_max)
        mask_xz = torch.arange(T_enc_max, device=x.device)[None, :] < enc_lens[:, None]  # (B, T_enc_max)
        velmask_x = torch.arange(T_max , device=x.device)[None, :] < (glens-1)[:, None]  # (B, T_max)
        return mask_x, mask_xz, velmask_x

    def decoder_forward(self, xz , zt):
        xz = xz.reshape(1, -1, self.latent_dim)
        zt = zt.reshape(1, -1, self.translation_opt.latent_dim)
        logit,t_recon = self.decode(xz,zt)  # (N, T//rate, latent_dim)--> (N, T, J*6)
        logit = logit.reshape(1, -1, 22, 6)
        bwtran = self.d18normer.backward(t_recon, 'tranposi').squeeze().unsqueeze(0)
        bwlogit = self.d18normer.backward(logit, 'rot')
        print(bwtran.shape, bwlogit.shape)
        d18pre = split_motion(bwtran, bwlogit, self.smpl, 22)
        return d18pre
    
    def get_latent(self, x, length, sequence_len=1, step=1):

        proced_x,trans, T, length = self.preprocess(x, length, sequence_len=sequence_len, step=step) # (N, r, J, D)        
        if self.inJ_dim == 18:
            input = proced_x
        elif self.inJ_dim == 12:
            input = proced_x[..., 6:18]
        elif self.inJ_dim == 9:
            input = torch.cat([proced_x[..., :3], proced_x[..., 6:12]], dim=-1) 
        elif self.inJ_dim == 6:
            input = proced_x[..., 6:12]
        else:
            raise ValueError(f"Unsupported input_J_width: {self.inJ_dim}")

        xz, vqloss, perplelog, user_stats, code_idx = self.encode_forward(input)  # xz: (N, sequence_len, ...)
        zt = self.translationencoder(trans.reshape(trans.shape[0], -1))
        return  code_idx, xz, zt

    def recon_forward(self, x, length):
        code_idx,xz,zt = self.get_latent( x, length)
        d18pre = self.decoder_forward(xz,zt)
        return d18pre


class MotionAE(TMotionAE):
    """Part-wise variant that keeps one latent token per body-part group."""

    def __init__(self, opt):
        super().__init__(opt)

    def encode_forward(self, input):# (N, r, J, D)

        part_data = {}
        for part, joints in jointgroup.items():
            if self.encodertype == 'mlp':
                part_data[part] = input[:, :, joints, :].contiguous().reshape(input.size(0), -1)
            elif self.encodertype == 'trans':
                part_data[part] = input[:, :, joints, :].contiguous().reshape(input.size(0),input.size(1), -1)  # (N, J*dim, r)

        z = {part: self.encoders[part](data) for part, data in part_data.items()}
        xz = [data.unsqueeze(1) for part,data in z.items()]
        xz = torch.stack(xz, dim=1).squeeze() #(N,P,dim)
        #xz = self.latent_proj(xz)  # (N,P,dim)
        return xz
    
    def preprocess(self, x, length, sequence_len=1, step=1):
        B, T, J, D = x.shape
        d = T % self.sample_rate
        if d > 0:
            x = x[:, :-d, :, :]
            T_max = T - d
            for motion_len in length:
                if motion_len > T_max:
                    motion_len = T_max
        else:
            T_max = T
        rate = self.sample_rate
        frame_len = sequence_len * rate
        glob = x[..., 0:6]  # (B, T, J, 6)
        trans =  glob[...,0:1,:]
        pvgt = glob - trans  # (B, T, J, 6)
        angel = x[..., 6:18]  # (B, T, J, 12)
        if self.decoder_type == 'trans':
            angel[...,0:1,:6] = align_forward(angel[...,0:1,:6])#(N,2,1,6)

        fwpv = self.pvnormer.forward(pvgt)  # (B, T, J, 6)
        fwag = self.d18normer.forward(angel,'angel')  # (B, T, J, 12)
        normed_trans = self.d18normer.forward(trans,'trans')  # (B, T, J, 6)
        normed_x = torch.cat([fwpv, fwag], dim=-1)  # (B, T, J, 18)
        x = normed_x.reshape(-1, frame_len, J, D) # (N, r, J, D)
        t = normed_trans.reshape(-1, frame_len, 6)
        return x, t, T_max, length
    
    def get_latent(self, x, length, sequence_len=1, step=1):
        B, _, J, D = x.shape
        P = len(jointgroup)
        proced_x,trans, T, length = self.preprocess(x, length, sequence_len=sequence_len, step=step) # (N, r, J, D)        
        if self.inJ_dim == 18:
            input = proced_x
        elif self.inJ_dim == 12:
            input = proced_x[..., 6:18]
        elif self.inJ_dim == 9:
            input = torch.cat([proced_x[..., :3], proced_x[..., 6:12]], dim=-1) 
        elif self.inJ_dim == 6:
            input = proced_x[..., 6:12]
        else:
            raise ValueError(f"Unsupported input_J_width: {self.inJ_dim}")
        #input: (N, r, J, D) trans: (N, r, 6)
        xz = self.encode_forward(input)  # xz: (N, P, D)
        zt = self.translationencoder(trans.reshape(trans.shape[0], -1))
        xz = xz.reshape(B,-1, P, xz.size(-1))
        zt = zt.reshape(B, -1, self.translation_opt.latent_dim)
        return  xz, zt , length
    
    def decoder_forward(self, x):
        #xz: (B,T,P,dim) zt:(B,T,dim)
        B,T,P,D = x.shape
        xz = x[:,:,:-1,:]  #(B,T,P,dim)
        zt = x[:,:,-1,:]  #(B,T,dim)

        xz = xz.reshape(B,T,-1)

        xz = self.latent_proj(xz)  # (B,T,latent_dim)
        logit,t_recon = self.decode(xz,zt)  # (N, T//rate, latent_dim)--> (N, T, J*6)
        logit = logit.reshape(B, -1, 22, 6)
        bwtran = self.d18normer.backward(t_recon, 'tranposi').squeeze()
        bwlogit = self.d18normer.backward(logit, 'rot')
        #print(bwtran.shape, bwlogit.shape)
        d18pre = split_motion(bwtran, bwlogit, self.smpl, 22)
        return d18pre
    


class ROOTCAL(nn.Module):
    """Predict root orientation and translation latents from selected joints.

    This class is shared by the current LoRA transformer and retained legacy
    spatiotemporal blocks. Inputs and outputs remain in latent-normalized space;
    callers are responsible for applying the matching ``LatentNormalizer``.
    """

    def __init__(self, motion_dim,numj = 3):
        super().__init__()
        self.motion_dim = motion_dim
        self.latent_dim = self.motion_dim*4
        self.mlpproj = MLPEncoder(in_dim=self.motion_dim,hidden_dim=self.latent_dim,
                                  latent_dim=self.latent_dim,num_joints=numj,vae_use=False)
        encoder_layer = nn.TransformerEncoderLayer(d_model=self.latent_dim, nhead=4,batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=4)  #2
        self.outproj = nn.Linear(self.latent_dim, self.motion_dim*2)
        self.pe = PositionalEncoding(self.latent_dim, max_len=1000)
        self.normalizer = LatentNormalizer()
    def forward(self, x, timemask=None):  # x: (B, T,3, motion_dim)
        """Predict root channels from per-joint latent features.

        Args:
            x: Floating-point tensor of shape ``[B, T, numj, motion_dim]`` or
                an already flattened tensor ``[B, T, numj * motion_dim]``.
            timemask: Optional boolean padding mask of shape ``[B, T]`` where
                ``True`` denotes a timestep ignored by self-attention.

        Returns:
            Pair ``(orientation, translation)`` of floating-point tensors, each
            shaped ``[B, T, motion_dim]`` on the input device.
        """
        if x.dim() == 4:
            B,T,J,D = x.shape
            x = x.reshape(B,T, J*D)
        z = self.mlpproj(x)  # (B,T, latent_dim)
        z = self.pe(z)
        z = self.transformer_encoder(z,src_key_padding_mask = timemask)  # (B, T, latent_dim)
        out = self.outproj(z)  # (B, T, motion_dim*2)
        orient , trans = out.chunk(2, dim=-1)
        return orient, trans
    # Losses are evaluated in latent-normalized space to match model outputs.
    def compute_loss(self, x,timemask):# x: (B, T,7, motion_dim)
        """Train the root predictor against normalized orientation/translation.

        Args:
            x: Floating-point tensor of shape ``[B, T, 7, motion_dim]``. Joint
                groups ``[0, 3, 4]`` condition the prediction, group ``5`` is
                the orientation target, and the final group is translation.
            timemask: Boolean padding mask of shape ``[B, T]`` where ``True``
                denotes padding excluded from attention and masked MSE.

        Returns:
            Pair ``(total_loss, losses)`` where ``losses`` contains scalar
            tensors ``loss_ori`` and ``loss_trans`` and ``total_loss`` is their
            sum.
        """
        x = self.normalizer.forward(x)
        legs = x[..., [0,3,4],:]  # (B, T,3)
        ori_gt = x[...,5,:]
        trans_gt = x[...,-1,:]
        pre_ori , pre_trans = self.forward(legs, timemask)  # (B, T, motion_dim)
        losses = {}
        losses['loss_ori'] = compute_mse_loss(pre_ori, ori_gt, timemask)
        losses['loss_trans'] = compute_mse_loss(pre_trans, trans_gt, timemask)
        total_loss = losses['loss_ori'] + losses['loss_trans']
        return total_loss, losses
