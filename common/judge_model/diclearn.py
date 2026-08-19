"""Text and dictionary conditioning blocks for motion diffusion models."""

import torch
import torch.nn as nn
from models.utils import *
from common.datautil import jointgroup
import clip
class Dic_txt_Atten(nn.Module):
    def __init__(self,opt):  # Six body-part groups are used by this model.
        super().__init__()
        self.P = 6
        self.opt = opt
        d = self.opt.d_model
        self.d = d
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d*self.P,
            nhead=4,
            dim_feedforward=d*2,
            dropout=0.1,
            activation="gelu",
            batch_first=True
        )
        self.q_token = nn.Parameter(torch.zeros(300,d*self.P))  # Global motion query tokens.
        self.selfatten1 = nn.TransformerEncoder(encoder_layer, num_layers=1)
        opt.d_model = d*self.P
        self.txt_mha = MHACrossAtten(opt,opt.text_dim)
        self.selfatten2 = nn.TransformerEncoder(encoder_layer, num_layers=2)
        opt.d_model = d
        self.dic_mha = nn.ModuleList([MHACrossAtten(opt,opt.text_dim) for _ in range(self.P)])
        self.selfatten3 = nn.TransformerEncoder(encoder_layer, num_layers=2)

    def forward(self, hcond, timemask,condmask,dic_k,dic_mask=None):
        """Fuse tokenized text and action-dictionary features over motion time.

        Args:
            hcond: Floating-point CLIP token features of shape
                ``[B, L_text, text_dim]``.
            timemask: Boolean mask of shape ``[B, T]`` where ``True`` denotes
                a padded motion timestep.
            condmask: Boolean mask of shape ``[B, L_text]`` where ``True``
                denotes a padded text token.
            dic_k: Floating-point action features of shape
                ``[B, L_action, text_dim]``.
            dic_mask: Optional boolean action mask of shape ``[B, L_action]``;
                ``True`` denotes padding.

        Returns:
            Floating-point conditioning tensor of shape ``[B, T, 6 * d]`` on
            the same device as ``timemask``.

        Notes:
            The learned query table supports at most 300 motion timesteps.
        """
        B, T = timemask.shape
        pe = get_sinusoid_encoding_table(T, self.d*self.P)
        pe = pe.to(timemask.device)
        x = self.q_token[:T].unsqueeze(0).repeat(B,1,1).to(timemask.device)  # (B, q_num, 6D)
        x = x + pe
        h = self.selfatten1(x, src_key_padding_mask=timemask)  # (B, T_motion, 6D)
        h = self.txt_mha(h.unsqueeze(2), hcond, time_pad_mask=timemask, key_padding=condmask).squeeze(2)  # (B, T_motion, 6D)
        h = self.selfatten2(h, src_key_padding_mask=timemask)  # (B, T_motion, 6D)
        h = h.reshape(B, T, self.P, self.d)
        h = torch.cat([self.dic_mha[i](h[:,:,i:i+1], dic_k, time_pad_mask=timemask, key_padding=dic_mask).squeeze(2) for i in range(self.P)], dim=-1) # (B, T_motion, D*P)
        h = self.selfatten3(h, src_key_padding_mask=timemask)  # (B, T_motion, 6D)
        return h  # (B, T, 6D)


def get_sinusoid_encoding_table(seq_len, d_model):
    position = torch.arange(seq_len, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
    pe = torch.zeros(seq_len, d_model)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe 
class Dic_ana(nn.Module):

    def __init__(self,indim,D):
        super().__init__()
        self.pe = get_sinusoid_encoding_table(300, D)  # Fixed maximum of 300 timesteps.
        self.proj = nn.Sequential(
            nn.Linear(indim, D*4),
            nn.GELU(),
            nn.Linear(D*4, D)
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=D,
            nhead=4,
            dim_feedforward=D*2,
            dropout=0.1,
            activation="gelu",
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
    def forward(self, x, time_pad_mask):
        """Project one feature vector and repeat it over motion time.

        Args:
            x: Floating-point tensor of shape ``[B, indim]``.
            time_pad_mask: Boolean tensor of shape ``[B, T]``. Its values are
                not consumed here; its time dimension defines the repeat count.

        Returns:
            Floating-point tensor of shape ``[B, T, D]`` on the input device.
        """
        x = self.proj(x)  # [B, out_dim]
        #z = self.t_flat(x, time_pad_mask)  # [B, T, out_dim]
        z = x.unsqueeze(1).repeat(1, time_pad_mask.shape[1], 1)  # [B, T, out_dim]
        return z
        
    def t_flat(self, z, time_pad_mask):
        #z: [B,out_dim]
        B, T = time_pad_mask.shape[:2]
        pe = self.pe[:T, :].unsqueeze(0).to(z.device)  # [1, T, out_dim]
        z = z.unsqueeze(1).repeat(1,T,1)  # [B, T, out_dim]
        z = z + pe  # [B, T, out_dim]
        z = self.transformer(z, src_key_padding_mask=time_pad_mask)  # [B, T, out_dim]
        return z
    
class Textana(nn.Module):
    """Create per-timestep motion conditioning from text and action tokens."""

    def __init__(self,opt):
        super().__init__()
        self.d = opt.d_model
        self.crossattens =  Dic_txt_Atten(opt)
        self.learned_null = nn.Parameter(torch.zeros(1,6*opt.d_model))  # (1, dic_dim)
        # clip model
        clip_model, _ = clip.load("ViT-L/14@336px", device="cpu", jit=False)
        self.token_embedding = clip_model.token_embedding
        self.clip_transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.dtype = clip_model.dtype
        set_requires_grad(self.clip_transformer, False)
        set_requires_grad(self.token_embedding, False)
        set_requires_grad(self.ln_final, False)
        clipTransEncoderLayer = nn.TransformerEncoderLayer(
            d_model=768,
            nhead=8,
            dim_feedforward=2048,
            dropout=0.1,
            activation="gelu",
            batch_first=True)
        self.clipTransEncoder = nn.TransformerEncoder(
            clipTransEncoderLayer,
            num_layers=2)
        self.clip_ln = nn.LayerNorm(768)

    def forward(self, batch,):
        """Attach encoded text conditioning to a training batch.

        Args:
            batch: Mutable mapping containing ``texts`` (a length-``B`` string
                sequence), ``actions`` (float tensor ``[B, L_action, D]``),
                ``act_mask`` (boolean padding mask ``[B, L_action]``), and
                ``kwargs.time_pad_mask`` (boolean padding mask ``[B, T]``).
                Optional ``text_repl_mask`` selects examples whose conditioning
                is replaced by the learned null embedding.

        Returns:
            The same mapping, with floating-point ``kwargs.txt_cond`` of shape
            ``[B, T, 6 * d_model]`` added on the model device.
        """
        texts = batch['texts']
        time_pad_mask = batch['kwargs']['time_pad_mask']  # (B,T)
        actions = batch['actions']  # (B,L, dic_dim)
        act_mask = batch['act_mask']  # (B,L)
        text_drop_mask = batch['text_repl_mask']  if 'text_repl_mask' in batch else None  #(B,)
        hcond,condmask = self.text_process(texts)
        h = self.crossattens( hcond, time_pad_mask,condmask,actions,act_mask)  # (B, T_motion,P, cond_dim)
        if text_drop_mask is not None:
            h[text_drop_mask] = self.learned_null.repeat(time_pad_mask.shape[1],1) # Apply classifier-free null conditioning.
        batch['kwargs']['txt_cond'] = h
        return batch
    
    def text_process(self, texts):
        """Encode raw strings into contextualized CLIP token features.

        Args:
            texts: Sequence of ``B`` strings. CLIP tokenization truncates each
                string to the model's fixed context length.

        Returns:
            A pair ``(features, padding_mask)``. ``features`` is a floating-point
            tensor of shape ``[B, L_clip, 768]``; ``padding_mask`` is boolean
            ``[B, L_clip]`` with ``True`` at zero-token padding positions.
        """
        device = next(self.clip_transformer.parameters()).device
        raw_text = texts
        with torch.no_grad():
            text = clip.tokenize(raw_text, truncate=True).to(device)
            h_pad_mask = (text == 0)  # True marks CLIP padding positions.
            x = self.token_embedding(text).type(self.dtype)  # [batch_size, n_ctx, d_model]
            pe_tokens = x + self.positional_embedding.type(self.dtype)
            x = pe_tokens.permute(1, 0, 2)  # NLD -> LND
            x = self.clip_transformer(x)
            x = x.permute(1, 0, 2)
            clip_out = self.ln_final(x).type(self.dtype)
        out = self.clipTransEncoder(clip_out, src_key_padding_mask=h_pad_mask)
        out = self.clip_ln(out) 
        return out,h_pad_mask


class ControlAdapter(nn.Module):
    def __init__(self, D):

        self.ff1 = nn.Linear(D, 4*D)   # Fourfold expansion used by the adapter FFN.
        self.ff2 = nn.Linear(4*D, D)
        nn.init.zeros_(self.ff2.weight); nn.init.zeros_(self.ff2.bias)
        self.c_proj = nn.Linear(D, D)
        self.t_proj = nn.Linear(D, D)
        self.alpha = nn.Parameter(torch.zeros(1))
        self.g_c = nn.Parameter(torch.zeros(D))
        self.g_t = nn.Parameter(torch.zeros(D))
    def forward(self, z, c, e_t):
        x = z[:,:,:6]
        h = x + self.c_proj(c) * self.g_c + self.t_proj(e_t) * self.g_t
        h = self.ff1(h)
        h = F.gelu(h)
        dx = self.ff2(h)
        z[:,:,:6] = x + self.alpha * dx
        return z
    

class AdaLN_Zero(nn.Module):
    def __init__(self, D,kind='rms', scale=0.1):
        super().__init__()
        g_idx = torch.tensor([0,1,2,3,4,5])
        self.kind, self.scale = kind, scale
        self.norm = NormDict[kind](D,) 
        self.mlp = GroupwiseFFN(D*2, D*2, g_idx=g_idx, mult=2)
        self.timeproj = nn.Linear(D,D)
        #nn.init.zeros_(self.timeproj[-1].weight); nn.init.zeros_(self.timeproj[-1].bias)
    def update_beta_gamma(self, cond,gpmask):
        condout = self.mlp(cond)
        self.dgamma, self.beta = condout.chunk(2, dim=-1)
        self.m = gpmask[:, None, :6, None].to(gpmask.dtype)  # (B,T,6,1)
    def forward(self, x, cond,gpmask,timestep=None):
        #x: (B,T,7,D)  gpmask: (B,6) cond: (B,T,6,D)
        B,T,_,D = x.shape
        t = self.timeproj(timestep).view(B,1,1,D).repeat(1,T,6,1)  #(B,1)
        y = self.norm(x)
        parts = y[:,:,:6,:]
        x = torch.cat([cond, t], dim=-1)
        condout = self.mlp(x)
        self.dgamma, self.beta = condout.chunk(2, dim=-1)
        self.m = gpmask[:, None, :6, None].to(gpmask.dtype)  # (B,T,6,1)
        parts = parts + (self.scale*self.dgamma * parts + self.scale*self.beta) * self.m
        z = torch.cat([parts, y[:,:,6:]], dim=2)
        return z
