"""Joint denoiser for causal, parallel generation of multiple motion events.

The multi-event entry point concatenates per-event text and motion segments,
routes optional verb LoRA adapters by motion segment, and uses global frame
positions for cross-event rotary encoding.  The underlying attention operations
follow the imported MotionLab/diffusers components; this module documents the
event routing and mask behavior added around them.
"""

import rotary_embedding_torch
import math

from typing import Optional
from rotary_embedding_torch import RotaryEmbedding

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import nn

from diffusers.utils import deprecate
from diffusers.models.activations import GEGLU, GELU, ApproximateGELU, SwiGLU
from diffusers.models.normalization import AdaLayerNormContinuous, AdaLayerNormZero
from diffusers.models.embeddings import CombinedTimestepTextProjEmbeddings

from rfmotion.models.operator.position_encoding import build_position_encoding
from rfmotion.models.operator.attention_processor import Attention
from rfmotion.models.architectures.verb_lora import MotionVerbLoRABank, apply_lora_linear, apply_multievent_lora_linear
from rfmotion.utils.temos_utils import lengths_to_mask, lengths_to_query_mask
from rfmotion.models.operator.time_embed import TimestepEmbedderMDM, TimestepEmbedder
from rfmotion.models.tools.tools import split_list


def build_multievent_causal_mask(
    N: int,
    text_max_len: int,
    motion_max_lens: list,
    text_valid_lens: torch.Tensor,
    motion_valid_lens: torch.Tensor,
    num_heads: int,
    seg_starts: torch.Tensor = None,
    is_context_list: list = None,
) -> torch.BoolTensor:
    """Build the structural and padding mask for multi-event joint attention.

    Tokens use the order ``[text_0 | ... | text_N-1 | motion_0 | ... |
    motion_N-1]``. Without ``is_context_list``, an event may attend to itself and
    earlier events. With it, context keys are globally visible, context queries
    see only context events, and generated queries see context plus generated
    events no later than their own.

    Args:
        N: Number of events represented by the concatenated sequence.
        text_max_len: Padded token count allocated to every text event.
        motion_max_lens: Length-``N`` list of padded motion-token counts.
        text_valid_lens: Integer tensor ``[B, N]`` containing valid text-token
            counts.
        motion_valid_lens: Integer tensor ``[B, N]`` containing valid motion
            lengths in frames.
        num_heads: Attention-head count used to expand the mask.
        seg_starts: Optional integer tensor ``[B, N]`` of event start frames in
            the shared global timeline. When supplied, a prior event's motion
            key is visible only if its global frame precedes the query event's
            start; motion tokens within one event remain mutually visible.
        is_context_list: Optional length-``N`` list of booleans. ``True`` marks a
            fixed context event and selects the context/generate visibility mode.

    Returns:
        Contiguous boolean tensor ``[B, H, L, L]``, where ``H=num_heads`` and
        ``L=N*text_max_len + sum(motion_max_lens)``. ``True`` permits attention;
        ``False`` blocks it.

    Note:
        Validity is applied to both queries and keys. The diagonal is then forced
        to ``True``, including at padding positions, to prevent all-``-inf``
        softmax rows; padded outputs are expected to be excluded downstream.
    """
    device = text_valid_lens.device
    B = text_valid_lens.shape[0]
    T_total = N * text_max_len
    motion_cum = [0]
    for l in motion_max_lens:
        motion_cum.append(motion_cum[-1] + l)
    M_total = motion_cum[-1]
    total_len = T_total + M_total

    # --- Per-position metadata (shared across batch) ---
    pos_event = torch.zeros(total_len, dtype=torch.long, device=device)
    pos_is_motion = torch.zeros(total_len, dtype=torch.bool, device=device)
    for i in range(N):
        pos_event[i * text_max_len:(i + 1) * text_max_len] = i
    for i in range(N):
        s, e = T_total + motion_cum[i], T_total + motion_cum[i + 1]
        pos_event[s:e] = i
        pos_is_motion[s:e] = True

    q_event = pos_event.unsqueeze(1)          # [total_len, 1]
    k_event = pos_event.unsqueeze(0)          # [1, total_len]
    q_is_motion = pos_is_motion.unsqueeze(1)  # [total_len, 1]
    k_is_motion = pos_is_motion.unsqueeze(0)  # [1, total_len]

    same_event = (q_event == k_event)         # [total_len, total_len]
    causal_event = (q_event >= k_event)       # [total_len, total_len]

    # --- Context/generate flags for Mode 2 ---
    is_ctx_ev = None
    if is_context_list is not None:
        is_ctx_ev = torch.tensor(is_context_list, device=device, dtype=torch.bool)  # [N]
        is_ctx_q = is_ctx_ev[pos_event].unsqueeze(1)   # [total_len, 1]
        is_ctx_k = is_ctx_ev[pos_event].unsqueeze(0)   # [1, total_len]

    # --- Build event-level structural mask ---
    if is_context_list is None:
        # Mode 1: unified causal — any token at event n sees all j<=n tokens
        struct_mask = causal_event   # [total_len, total_len]
    else:
        # Mode 2: visible = context_key | (generate_q & generate_k & causal)
        struct_mask = is_ctx_k | (~is_ctx_q & ~is_ctx_k & causal_event)

    # --- Optionally overwrite motion×motion block with frame-level causal ---
    if seg_starts is None:
        full_mask_base = struct_mask.unsqueeze(0)  # [1, total_len, total_len]
    else:
        # For motion positions: event index and local (intra-clip) offset
        pos_event_m = torch.zeros(M_total, dtype=torch.long, device=device)
        pos_local_m = torch.zeros(M_total, dtype=torch.long, device=device)
        for i in range(N):
            s, e = motion_cum[i], motion_cum[i + 1]
            pos_event_m[s:e] = i
            pos_local_m[s:e] = torch.arange(e - s, device=device)

        k_global_frame = (
            seg_starts[:, pos_event_m].long()   # [B, M_total]
            + pos_local_m.unsqueeze(0)           # [1, M_total]
        )
        q_event_start = seg_starts[:, pos_event_m].long()   # [B, M_total]

        q_ev_m = pos_event_m.unsqueeze(1)    # [M_total, 1]
        k_ev_m = pos_event_m.unsqueeze(0)    # [1, M_total]
        same_event_mm = (q_ev_m == k_ev_m)  # [M_total, M_total]
        prior_event_mm = (k_ev_m < q_ev_m)  # [M_total, M_total]

        frame_before = (
            k_global_frame.unsqueeze(1) < q_event_start.unsqueeze(2)
        )  # [B, M_total, M_total]

        # Base generate×generate frame-level causal
        gen_gen_mm = (
            same_event_mm.unsqueeze(0)
            | (prior_event_mm.unsqueeze(0) & frame_before)
        )  # [B, M_total, M_total]

        if is_context_list is None:
            # Mode 1: straight frame-level causal
            motion_motion_mm = gen_gen_mm
        else:
            # Mode 2: context key always visible; generate×generate use frame-level causal
            is_ctx_mk = is_ctx_ev[pos_event_m].view(1, 1, M_total)   # [1, 1, M_total]
            is_ctx_mq = is_ctx_ev[pos_event_m].view(1, M_total, 1)   # [1, M_total, 1]
            motion_motion_mm = (
                is_ctx_mk                                      # context key: always visible
                | (~is_ctx_mq & ~is_ctx_mk & gen_gen_mm)      # generate×generate: frame-level
            )  # [B, M_total, M_total]

        # Build per-batch full mask from event-level base, then overwrite motion×motion
        full_mask_base = struct_mask.unsqueeze(0).expand(B, -1, -1).clone()
        q_m_start = T_total
        full_mask_base[:, q_m_start:, q_m_start:] = motion_motion_mm

    # --- Validity mask (per-batch) ---
    valid = torch.zeros(B, total_len, dtype=torch.bool, device=device)
    for b in range(B):
        for i in range(N):
            tv = int(text_valid_lens[b, i].item())
            valid[b, i * text_max_len: i * text_max_len + tv] = True
            mv = int(motion_valid_lens[b, i].item())
            s = T_total + motion_cum[i]
            valid[b, s: s + mv] = True

    q_valid = valid.unsqueeze(2)   # [B, total_len, 1]
    k_valid = valid.unsqueeze(1)   # [B, 1, total_len]
    validity_mask = q_valid & k_valid  # [B, total_len, total_len]

    # --- Combine and expand ---
    full_mask = full_mask_base & validity_mask  # [B, total_len, total_len]

    # --- Self-attention diagonal: ensure every position attends to itself ---
    # This prevents softmax(all -inf) = NaN at padding/overflow positions.
    # Padding positions' outputs are excluded from the loss, but without
    # at least one valid key their softmax is NaN, which propagates to
    # subsequent blocks via Q @ K^T even after mask_fill_(-inf).
    diag = torch.eye(total_len, dtype=torch.bool, device=device)  # [L, L]
    full_mask = full_mask | diag.unsqueeze(0)  # [B, L, L]

    full_mask = full_mask.unsqueeze(1).expand(-1, num_heads, -1, -1)  # [B, H, L, L]
    return full_mask.contiguous()


def compute_boolean_matrix(matrix1, matrix2):
    """Expand token-validity vectors into a diagonal-safe attention mask.

    Args:
        matrix1: Tensor ``[B, L]`` whose nonzero entries mark valid queries.
        matrix2: Tensor ``[B, S]`` whose nonzero entries mark valid keys.

    Returns:
        Boolean tensor ``[B, L, S]``. ``True`` permits attention and ``False``
        blocks it; diagonal entries are forced to ``True`` to avoid NaNs for
        padded queries.
    """
    matrix1 = matrix1.unsqueeze(2).to(torch.float)
    matrix2 = matrix2.unsqueeze(1).to(torch.float)
    attention_mask = torch.matmul(matrix1, matrix2).to(torch.bool)

    matirx3 = torch.eye(attention_mask.size(1), attention_mask.size(2), dtype=attention_mask.dtype, device=attention_mask.device).unsqueeze(0).repeat(attention_mask.shape[0],1,1)
    attention_mask = attention_mask | matirx3
    
    return attention_mask

def _chunked_feed_forward(ff: nn.Module, hidden_states: torch.Tensor, chunk_dim: int, chunk_size: int):
    # "feed_forward_chunk_size" can be used to save memory
    if hidden_states.shape[chunk_dim] % chunk_size != 0:
        raise ValueError(
            f"`hidden_states` dimension to be chunked: {hidden_states.shape[chunk_dim]} has to be divisible by chunk size: {chunk_size}. Make sure to set an appropriate `chunk_size` when calling `unet.enable_forward_chunking`."
        )

    num_chunks = hidden_states.shape[chunk_dim] // chunk_size
    ff_output = torch.cat(
        [ff(hid_slice) for hid_slice in hidden_states.chunk(num_chunks, dim=chunk_dim)],
        dim=chunk_dim,
    )
    return ff_output

def scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0,
        is_causal=False, scale=None, enable_gqa=False) -> torch.Tensor:
    """Evaluate general scaled dot-product attention for a four-dimensional mask.

    Args:
        query: Tensor ``[B, H_q, L, D]``.
        key: Tensor ``[B, H_k, S, D]``.
        value: Tensor ``[B, H_k, S, D_v]``.
        attn_mask: Optional boolean or additive mask broadcastable to
            ``[B, H_q, L, S]``. Boolean ``True`` permits attention; ``False`` is
            converted to ``-inf``.
        dropout_p: Attention-weight dropout probability. The operation is called
            with training mode enabled, so inference callers use ``0.0``.
        is_causal: Accepted for API compatibility; no mask is derived from it.
        scale: Optional query-key scale, defaulting to ``1 / sqrt(D)``.
        enable_gqa: Whether to repeat key/value heads to match query heads.

    Returns:
        Attention result ``[B, H_q, L, D_v]``.

    Note:
        This is a local utility for mask compatibility, not a claim of a new
        attention algorithm.
    """
    B, H, L, S = query.size(0), query.size(1), query.size(-2), key.size(-2)
    scale_factor = 1 / math.sqrt(query.size(-1)) if scale is None else scale
    attn_bias = torch.zeros(B, H, L, S, dtype=query.dtype, device=query.device)

    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            attn_bias.masked_fill_(attn_mask.logical_not(), float("-inf"))
        else:
            attn_bias += attn_mask

    if enable_gqa:
        key = key.repeat_interleave(query.size(-3)//key.size(-3), -3)
        value = value.repeat_interleave(query.size(-3)//value.size(-3), -3)

    attn_weight = query @ key.transpose(-2, -1) * scale_factor
    attn_weight += attn_bias
    attn_weight = torch.softmax(attn_weight, dim=-1)
    attn_weight = torch.dropout(attn_weight, dropout_p, train=True)
    return attn_weight @ value

class FeedForward(nn.Module):
    r"""
    A feed-forward layer.

    Parameters:
        dim (`int`): The number of channels in the input.
        dim_out (`int`, *optional*): The number of channels in the output. If not given, defaults to `dim`.
        mult (`int`, *optional*, defaults to 4): The multiplier to use for the hidden dimension.
        dropout (`float`, *optional*, defaults to 0.0): The dropout probability to use.
        activation_fn (`str`, *optional*, defaults to `"geglu"`): Activation function to be used in feed-forward.
        final_dropout (`bool` *optional*, defaults to False): Apply a final dropout.
        bias (`bool`, defaults to True): Whether to use a bias in the linear layer.
    """

    def __init__(
        self,
        dim: int,
        dim_out: Optional[int] = None,
        mult: int = 4,
        dropout: float = 0.0,
        activation_fn: str = "geglu",
        final_dropout: bool = False,
        inner_dim=None,
        bias: bool = True,
    ):
        super().__init__()
        if inner_dim is None:
            inner_dim = int(dim * mult)
        dim_out = dim_out if dim_out is not None else dim

        if activation_fn == "gelu":
            act_fn = GELU(dim, inner_dim, bias=bias)
        if activation_fn == "gelu-approximate":
            act_fn = GELU(dim, inner_dim, approximate="tanh", bias=bias)
        elif activation_fn == "geglu":
            act_fn = GEGLU(dim, inner_dim, bias=bias)
        elif activation_fn == "geglu-approximate":
            act_fn = ApproximateGELU(dim, inner_dim, bias=bias)
        elif activation_fn == "swiglu":
            act_fn = SwiGLU(dim, inner_dim, bias=bias)

        self.net = nn.ModuleList([])
        # project in
        self.net.append(act_fn)
        # project dropout
        self.net.append(nn.Dropout(dropout))
        # project out
        self.net.append(nn.Linear(inner_dim, dim_out, bias=bias))
        # FF as used in Vision Transformer, MLP-Mixer, etc. have a final dropout
        if final_dropout:
            self.net.append(nn.Dropout(dropout))

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if len(args) > 0 or kwargs.get("scale", None) is not None:
            deprecation_message = "The `scale` argument is deprecated and will be ignored. Please remove it, as passing it will raise an error in the future. `scale` should directly be passed while calling the underlying pipeline component i.e., via `cross_attention_kwargs`."
            deprecate("scale", "1.0.0", deprecation_message)
        for module in self.net:
            hidden_states = module(hidden_states)
        return hidden_states


class JointAttnProcessor2_0:
    """Apply joint attention with single-event or segment-routed motion LoRA.

    Multi-event calls pass motion as ``hidden_states`` and all event texts as
    ``text``, giving the joint order ``[text_0..text_N-1 | motion_0..motion_N-1]``.
    Other optional paths retain the generic prepend order used by the base model.
    """

    def __init__(self):
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError("AttnProcessor2_0 requires PyTorch 2.0, to use it, please upgrade PyTorch to 2.0.")

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.FloatTensor,
        source_motion: torch.FloatTensor = None,
        text: torch.FloatTensor = None,
        hint: torch.FloatTensor = None,
        style: torch.FloatTensor = None,
        content: torch.FloatTensor = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        target_lora=None,
        target_lora_scale: float = 1.0,
        segment_loras: list = None,
        text_chunk_size: Optional[int] = None,
        motion_rope_positions: Optional[torch.Tensor] = None,
        *args,
        **kwargs,
    ) -> torch.FloatTensor:
        """Project and attend jointly over motion and optional condition paths.

        Args:
            attn: Configured joint-attention module.
            hidden_states: Motion tokens ``[B, M_total, D]``.
            source_motion: Optional source-motion tokens ``[B, L_source, D]``.
            text: Optional text tokens ``[B, T_total, D]``.
            hint: Optional hint tokens ``[B, L_hint, D]``.
            style: Optional style tokens ``[B, L_style, D]``.
            content: Optional content tokens ``[B, L_content, D]``.
            attention_mask: Boolean or additive mask broadcastable to
                ``[B, H, L_joint, L_joint]``. Boolean ``True`` permits attention.
            target_lora: Optional Q/K/V LoRA mapping for the entire motion path.
            target_lora_scale: Dimensionless LoRA multiplier.
            segment_loras: Optional list of ``(start, end, lora)`` specifications
                partitioning the concatenated motion axis. When present, it
                supersedes ``target_lora`` and routes one possibly batched verb
                adapter to each event range.
            text_chunk_size: Optional per-event padded text length. Positional
                embeddings restart at zero for every chunk rather than treating
                all event texts as one sentence.
            motion_rope_positions: Optional floating-point tensor
                ``[B, M_total]`` of global frame indices. It replaces default
                local positions for motion Q/K rotary embeddings.
            *args: Extra positional arguments accepted by the processor protocol.
            **kwargs: Extra keyword arguments accepted by the processor protocol.

        Returns:
            Tuple ``(motion, source, hint, text, style, content)``. Present paths
            preserve their batch, sequence, and token-width dimensions; absent
            paths remain ``None``.
        """
        # text_chunk_size: when set (multi-event mode), text pos_embed is applied
        # locally per chunk of this size instead of globally across the full text seq.
        # This keeps each event's text at learned positions 0..chunk_size-1.
        # motion_rope_positions: [B, M_total] float tensor of global frame indices for
        # each motion token.  When provided, ROPE is applied at those positions instead
        # of the default 0..M_total-1, so event_n's tokens carry the real temporal
        # coordinates (e.g. frames 50..149) and can form meaningful relative encodings
        # with adjacent events.
        # segment_loras: list of (seg_start, seg_end, event_lora_or_None) for multi-event
        # per-event LoRA.  Mutually exclusive with target_lora.
        batch_size = hidden_states.shape[0]
        inner_dim = int(hidden_states.shape[-1])
        head_dim = int(inner_dim // attn.heads)

        # `sample` projections — two paths:
        #   segment_loras: multi-event mode, each event's token range gets its own LoRA
        #   target_lora:   single-event batched LoRA (original path)
        if segment_loras is not None:
            query = apply_multievent_lora_linear(hidden_states, attn.to_q, segment_loras, "q", target_lora_scale)
            key   = apply_multievent_lora_linear(hidden_states, attn.to_k, segment_loras, "k", target_lora_scale)
            value = apply_multievent_lora_linear(hidden_states, attn.to_v, segment_loras, "v", target_lora_scale)
        else:
            target_q_lora = target_lora["q"] if target_lora is not None and "q" in target_lora else None
            target_k_lora = target_lora["k"] if target_lora is not None and "k" in target_lora else None
            target_v_lora = target_lora["v"] if target_lora is not None and "v" in target_lora else None
            query = apply_lora_linear(hidden_states, attn.to_q, target_q_lora, target_lora_scale)
            key   = apply_lora_linear(hidden_states, attn.to_k, target_k_lora, target_lora_scale)
            value = apply_lora_linear(hidden_states, attn.to_v, target_v_lora, target_lora_scale)

        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        if motion_rope_positions is not None:
            # Per-batch global-frame ROPE: each batch element may have different
            # seg_starts, so we compute freqs/scale individually then stack.
            from rotary_embedding_torch.rotary_embedding_torch import apply_rotary_emb as _rope_apply
            freqs_list, scale_list = [], []
            for b in range(batch_size):
                f = attn.ROPE.forward(motion_rope_positions[b])       # [M_total, dim]
                s = attn.ROPE.get_scale(motion_rope_positions[b])     # [M_total, dim]
                freqs_list.append(f)
                scale_list.append(s)
            rope_freqs = torch.stack(freqs_list, dim=0).unsqueeze(1)  # [B,1,M,dim]
            rope_scale = torch.stack(scale_list, dim=0).unsqueeze(1).to(query.dtype)
            orig_dtype = query.dtype
            query = _rope_apply(rope_freqs, query.float(), scale=rope_scale,     seq_dim=-2).to(orig_dtype)
            key   = _rope_apply(rope_freqs, key.float(),   scale=rope_scale**-1, seq_dim=-2).to(orig_dtype)
        else:
            query, key = attn.ROPE.rotate_queries_and_keys(query, key)

        # `source_motion` projections.
        if source_motion is not None:
            source_motion_query_proj = attn.source_q_proj(source_motion)
            source_motion_key_proj = attn.source_k_proj(source_motion)
            source_motion_value_proj = attn.source_v_proj(source_motion)

            source_motion_query_proj = source_motion_query_proj.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
            source_motion_key_proj = source_motion_key_proj.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
            source_motion_value_proj = source_motion_value_proj.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

            if attn.norm_source_q is not None:
                source_motion_query_proj = attn.norm_source_q(source_motion_query_proj)
            if attn.norm_source_k is not None:
                source_motion_key_proj = attn.norm_source_k(source_motion_key_proj)
            source_motion_query_proj, source_motion_key_proj = attn.ROPE.rotate_queries_and_keys(source_motion_query_proj, source_motion_key_proj)

            query = torch.cat([source_motion_query_proj, query], dim=2)
            key = torch.cat([source_motion_key_proj, key,], dim=2)
            value = torch.cat([source_motion_value_proj, value], dim=2)
        
        # `hint` projections.
        if hint is not None:
            hint_query_proj = attn.hint_q_proj(hint)
            hint_key_proj = attn.hint_k_proj(hint)
            hint_value_proj = attn.hint_v_proj(hint)

            hint_query_proj = hint_query_proj.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
            hint_key_proj = hint_key_proj.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
            hint_value_proj = hint_value_proj.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

            if attn.norm_hint_q is not None:
                hint_query_proj = attn.norm_hint_q(hint_query_proj)
            if attn.norm_hint_k is not None:
                hint_key_proj = attn.norm_hint_k(hint_key_proj)

            hint_query_proj, hint_key_proj = attn.ROPE.rotate_queries_and_keys(hint_query_proj, hint_key_proj)

            query = torch.cat([hint_query_proj, query], dim=2)
            key = torch.cat([hint_key_proj, key], dim=2)
            value = torch.cat([hint_value_proj, value], dim=2)

        # `text` projections.
        if text is not None:  
            text_query_proj = attn.text_q_proj(text)
            text_key_proj = attn.text_k_proj(text)
            text_value_proj = attn.text_v_proj(text)

            text_query_proj = text_query_proj.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
            text_key_proj = text_key_proj.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
            text_value_proj = text_value_proj.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

            if attn.norm_text_q is not None:
                text_query_proj = attn.norm_text_q(text_query_proj)
            if attn.norm_text_k is not None:
                text_key_proj = attn.norm_text_k(text_key_proj)

            if text_chunk_size is not None:
                # Multi-event: apply local pos_embed per chunk (positions 0..chunk_size-1 repeated).
                # text_query_proj shape: [B, heads, N*chunk_size, head_dim]
                _tq_chunk = text_query_proj[:, :, :text_chunk_size, :]
                _tk_chunk = text_key_proj[:, :, :text_chunk_size, :]
                _pe_q = attn.q_pos_embed(_tq_chunk, batch_first=True)  # [1,1,chunk,d]
                _pe_k = attn.k_pos_embed(_tk_chunk, batch_first=True)
                n_chunks = text_query_proj.shape[2] // text_chunk_size
                text_query_proj = text_query_proj + _pe_q.repeat(1, 1, n_chunks, 1)
                text_key_proj = text_key_proj + _pe_k.repeat(1, 1, n_chunks, 1)
            else:
                text_query_proj = text_query_proj + attn.q_pos_embed(text_query_proj, batch_first=True)
                text_key_proj = text_key_proj + attn.k_pos_embed(text_key_proj, batch_first=True)

            query = torch.cat([text_query_proj, query], dim=2)
            key = torch.cat([text_key_proj, key], dim=2)
            value = torch.cat([text_value_proj, value], dim=2)
        
        if style is not None:
            style_query_proj = attn.style_q_proj(style)
            style_key_proj = attn.style_k_proj(style)
            style_value_proj = attn.style_v_proj(style)

            style_query_proj = style_query_proj.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
            style_key_proj = style_key_proj.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
            style_value_proj = style_value_proj.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

            if attn.norm_style_q is not None:
                style_query_proj = attn.norm_style_q(style_query_proj)
            if attn.norm_style_k is not None:
                style_key_proj = attn.norm_style_k(style_key_proj)

            style_query_proj = style_query_proj + attn.style_q_pos_embed(style_query_proj, batch_first=True)
            style_key_proj = style_key_proj + attn.style_k_pos_embed(style_key_proj, batch_first=True)

            query = torch.cat([style_query_proj, query], dim=2)
            key = torch.cat([style_key_proj, key], dim=2)
            value = torch.cat([style_value_proj, value], dim=2)

        if content is not None:
            content_query_proj = attn.content_q_proj(content)
            content_key_proj = attn.content_k_proj(content)
            content_value_proj = attn.content_v_proj(content)

            content_query_proj = content_query_proj.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
            content_key_proj = content_key_proj.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
            content_value_proj = content_value_proj.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

            if attn.norm_content_q is not None:
                content_query_proj = attn.norm_content_q(content_query_proj)
            if attn.norm_content_k is not None:
                content_key_proj = attn.norm_content_k(content_key_proj)

            content_query_proj = content_query_proj + attn.content_q_pos_embed(content_query_proj, batch_first=True)
            content_key_proj = content_key_proj + attn.content_k_pos_embed(content_key_proj, batch_first=True)

            query = torch.cat([content_query_proj, query], dim=2)
            key = torch.cat([content_key_proj, key], dim=2)
            value = torch.cat([content_value_proj, value], dim=2)

        hidden_states = scaled_dot_product_attention(query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False)
        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = hidden_states.to(query.dtype)

        if content is not None:
            content, hidden_states = torch.split(hidden_states, [content.size(1), hidden_states.size(1) - content.size(1)], dim=1)
        if style is not None:
            style, hidden_states = torch.split(hidden_states, [style.size(1), hidden_states.size(1) - style.size(1)], dim=1)
        if text is not None:
            text, hidden_states = torch.split(hidden_states, [text.size(1), hidden_states.size(1) - text.size(1)], dim=1)
        if hint is not None:
            hint, hidden_states = torch.split(hidden_states, [hint.size(1), hidden_states.size(1) - hint.size(1)], dim=1)
        if source_motion is not None:
            source_motion, hidden_states = torch.split(hidden_states, [source_motion.size(1), hidden_states.size(1) - source_motion.size(1)], dim=1)

        if not attn.context_pre_only:
            if source_motion is not None:
                source_motion = attn.to_source_out(source_motion)
            if text is not None:
                text = attn.to_text_out(text)
            if hint is not None:
                hint = attn.to_hint_out(hint)
            if style is not None:
                style = attn.to_style_out(style)
            if content is not None:
                content = attn.to_content_out(content)

        # linear proj
        hidden_states = attn.to_out[0](hidden_states)
        # dropout
        hidden_states = attn.to_out[1](hidden_states)

        return hidden_states, source_motion, hint, text, style, content

class JointTransformerBlock(nn.Module):
    r"""
    A Transformer block following the MMDiT architecture, introduced in Stable Diffusion 3.

    Reference: https://arxiv.org/abs/2403.03206

    Parameters:
        dim (`int`): The number of channels in the input and output.
        num_attention_heads (`int`): The number of heads to use for multi-head attention.
        attention_head_dim (`int`): The number of channels in each head.
        context_pre_only (`bool`): Boolean to determine if we should add some blocks associated with the
            processing of `context` conditions.
    """

    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        context_pre_only: bool = False,
        qk_norm: Optional[str] = None,
        activation_fn: str = "gelu-approximate",
    ):
        super().__init__()
        self.context_pre_only = context_pre_only
        context_norm_type = "ada_norm_continous" if context_pre_only else "ada_norm_zero"
        self.norm1 = AdaLayerNormZero(dim)

        if context_norm_type == "ada_norm_continous":
            self.norm1_context = AdaLayerNormContinuous(dim, dim, elementwise_affine=False, eps=1e-6, bias=True, norm_type="layer_norm")
            self.norm1_source = AdaLayerNormContinuous(dim, dim, elementwise_affine=False, eps=1e-6, bias=True, norm_type="layer_norm")
            self.norm1_hint = AdaLayerNormContinuous(dim, dim, elementwise_affine=False, eps=1e-6, bias=True, norm_type="layer_norm")
            self.norm1_style = AdaLayerNormContinuous(dim, dim, elementwise_affine=False, eps=1e-6, bias=True, norm_type="layer_norm")
            self.norm1_content = AdaLayerNormContinuous(dim, dim, elementwise_affine=False, eps=1e-6, bias=True, norm_type="layer_norm")
        elif context_norm_type == "ada_norm_zero":
            self.norm1_context = AdaLayerNormZero(dim)
            self.norm1_source = AdaLayerNormZero(dim)
            self.norm1_hint = AdaLayerNormZero(dim)
            self.norm1_style = AdaLayerNormZero(dim)
            self.norm1_content = AdaLayerNormZero(dim)
        else:
            raise ValueError(f"Unknown context_norm_type: {context_norm_type}, currently only support `ada_norm_continous`, `ada_norm_zero`")

        if hasattr(F, "scaled_dot_product_attention"):
            processor = JointAttnProcessor2_0()
        else:
            raise ValueError("The current PyTorch version does not support the `scaled_dot_product_attention` function.")

        self.attn = Attention(
            query_dim=dim,
            cross_attention_dim=None,
            added_kv_proj_dim=dim,
            dim_head=attention_head_dim,
            heads=num_attention_heads,
            out_dim=dim,
            context_pre_only=context_pre_only,
            bias=True,
            processor=processor,
            qk_norm=qk_norm,
            eps=1e-6,
        )
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ff = FeedForward(dim=dim, dim_out=dim, activation_fn=activation_fn)

        if not context_pre_only:
            self.norm2_context = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
            self.ff_context = FeedForward(dim=dim, dim_out=dim, activation_fn=activation_fn)
            self.norm2_source = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
            self.ff_source = FeedForward(dim=dim, dim_out=dim, activation_fn=activation_fn)
            self.norm2_hint = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
            self.ff_hint = FeedForward(dim=dim, dim_out=dim, activation_fn=activation_fn)
            self.norm2_style = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
            self.ff_style = FeedForward(dim=dim, dim_out=dim, activation_fn=activation_fn)
            self.norm2_content = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
            self.ff_content = FeedForward(dim=dim, dim_out=dim, activation_fn=activation_fn)
        else:
            self.norm2_context = None
            self.ff_context = None
            self.norm2_source = None
            self.ff_source = None
            self.norm2_hint = None
            self.ff_hint = None
            self.norm2_style = None
            self.ff_style = None
            self.norm2_content = None
            self.ff_content = None

        # let chunk size default to None
        self._chunk_size = None
        self._chunk_dim = 0

    # Copied from diffusers.models.attention.BasicTransformerBlock.set_chunk_feed_forward
    def set_chunk_feed_forward(self, chunk_size: Optional[int], dim: int = 0):
        # Sets chunk feed-forward
        self._chunk_size = chunk_size
        self._chunk_dim = dim

    def forward(
        self, time: torch.FloatTensor,
        hidden_states: torch.FloatTensor, target_mask: torch.BoolTensor,
        text: torch.FloatTensor=None, text_mask: torch.BoolTensor=None,
        hint: torch.FloatTensor=None, hint_mask: torch.BoolTensor=None,
        style: torch.FloatTensor=None, style_mask: torch.BoolTensor=None,
        content: torch.FloatTensor=None, content_mask: torch.BoolTensor=None,
        source_motion: torch.FloatTensor=None, source_motion_mask: torch.BoolTensor=None,
        target_lora=None, target_lora_scale: float = 1.0,
        segment_loras: list = None,
        precomputed_attention_mask: Optional[torch.BoolTensor] = None,
        text_chunk_size: Optional[int] = None,
        motion_rope_positions: Optional[torch.Tensor] = None,
    ):
        """Update motion and condition paths with optional multi-event routing.

        Args:
            time: Adaptive-normalization embedding ``[B, D]``.
            hidden_states: Motion tokens ``[B, M_total, D]``.
            target_mask: Optional motion-validity mask ``[B, M_total]`` used by
                the single-event path. ``True`` denotes a valid token.
            text: Optional text tokens ``[B, T_total, D]``.
            text_mask: Optional text-validity mask ``[B, T_total]``.
            hint: Optional hint tokens ``[B, L_hint, D]``.
            hint_mask: Optional hint-validity mask ``[B, L_hint]``.
            style: Optional style tokens ``[B, L_style, D]``.
            style_mask: Optional style-validity mask ``[B, L_style]``.
            content: Optional content tokens ``[B, L_content, D]``.
            content_mask: Optional content-validity mask ``[B, L_content]``.
            source_motion: Optional source tokens ``[B, L_source, D]``.
            source_motion_mask: Optional source-validity mask ``[B, L_source]``.
            target_lora: Optional whole-motion Q/K/V LoRA mapping.
            target_lora_scale: Dimensionless LoRA multiplier.
            segment_loras: Optional per-event motion-range LoRA specifications.
            precomputed_attention_mask: Optional boolean mask ``[B, H, L, L]``.
                When given, it bypasses validity-vector mask construction;
                ``True`` permits attention and ``False`` blocks it.
            text_chunk_size: Optional per-event padded text length for restarting
                text positional embeddings.
            motion_rope_positions: Optional global frame indices
                ``[B, M_total]`` for motion ROPE.

        Returns:
            Tuple ``(motion, source, hint, text, style, content)`` with one tensor
            per present path and ``None`` for absent paths.
        """
        norm_hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.norm1(hidden_states, emb=time)
        if self.context_pre_only:
            if text is not None:
                norm_text = self.norm1_context(text, time)
            else:
                norm_text = None
            if hint is not None:
                norm_hint = self.norm1_hint(hint, time)
            else:
                norm_hint = None
            if source_motion is not None:
                norm_source_motion = self.norm1_source(source_motion, time)
            else:
                norm_source_motion = None
            if style is not None:
                norm_style = self.norm1_style(style, time)
            else:
                norm_style = None
            if content is not None:
                norm_content = self.norm1_content(content, time)
            else:
                norm_content = None
        else:
            if text is not None:
                norm_text, t_gate_msa, t_shift_mlp, t_scale_mlp, t_gate_mlp = self.norm1_context(text, emb=time)
            else:
                norm_text = None
            if hint is not None:
                norm_hint, h_gate_msa, h_shift_mlp, h_scale_mlp, h_gate_mlp = self.norm1_hint(hint, emb=time)
            else:
                norm_hint = None
            if source_motion is not None:
                norm_source_motion, s_gate_msa, s_shift_mlp, s_scale_mlp, s_gate_mlp = self.norm1_source(source_motion, emb=time)
            else:
                norm_source_motion = None
            if style is not None:
                norm_style, st_gate_msa, st_shift_mlp, st_scale_mlp, st_gate_mlp = self.norm1_style(style, emb=time)
            else:
                norm_style = None
            if content is not None:
                norm_content, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = self.norm1_content(content, emb=time)
            else:
                norm_content = None

        # Attention.
        if precomputed_attention_mask is not None:
            # Multi-event mode: use the pre-built causal mask directly.
            attention_mask = precomputed_attention_mask
        else:
            attention_mask = target_mask
            if source_motion is not None:
                attention_mask = torch.cat([source_motion_mask, attention_mask], dim=1)
            if hint is not None and hint_mask is not None:
                attention_mask = torch.cat([hint_mask, attention_mask,], dim=1)
            if text is not None and text_mask is not None:
                attention_mask = torch.cat([text_mask, attention_mask], dim=1)
            if style is not None and style_mask is not None:
                attention_mask = torch.cat([style_mask, attention_mask], dim=1)
            if content is not None and content_mask is not None:
                attention_mask = torch.cat([content_mask, attention_mask], dim=1)
            attention_mask = compute_boolean_matrix(attention_mask, attention_mask)
            attention_mask = attention_mask.unsqueeze(1).repeat(1, self.attn.heads, 1, 1)
        attn_output, source_attn_output, hint_attn_output, text_attn_output, style_attn_output, content_attn_output = self.attn(
                                                                      hidden_states=norm_hidden_states,
                                                                      source_motion=norm_source_motion,
                                                                      text=norm_text,
                                                                      hint=norm_hint,
                                                                      style=norm_style,
                                                                      content=norm_content,
                                                                      attention_mask=attention_mask,
                                                                      target_lora=target_lora,
                                                                      target_lora_scale=target_lora_scale,
                                                                      segment_loras=segment_loras,
                                                                      text_chunk_size=text_chunk_size,
                                                                      motion_rope_positions=motion_rope_positions)

        # Process attention outputs for the `hidden_states`.
        attn_output = gate_msa.unsqueeze(1) * attn_output
        attn_output = hidden_states + attn_output
        norm_hidden_states2 = self.norm2(attn_output)
        norm_hidden_states2 = norm_hidden_states2 * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
        if self._chunk_size is not None:
            # "feed_forward_chunk_size" can be used to save memory
            ff_output = _chunked_feed_forward(self.ff, norm_hidden_states2, self._chunk_dim, self._chunk_size)
        else:
            ff_output = self.ff(norm_hidden_states2)
        ff_output = gate_mlp.unsqueeze(1) * ff_output
        hidden_states = hidden_states + ff_output

        # Process attention outputs for the `source_motion`
        if not self.context_pre_only and source_motion is not None:
            source_attn_output = s_gate_msa.unsqueeze(1) * source_attn_output
            source_attn_output = source_motion + source_attn_output

            norm_source_motion2 = self.norm2_source(source_attn_output)
            norm_source_motion2 = norm_source_motion2 * (1 + s_scale_mlp[:, None]) + s_shift_mlp[:, None]
            if self._chunk_size is not None:
                # "feed_forward_chunk_size" can be used to save memory
                source_ff_output = _chunked_feed_forward(
                    self.ff_source, norm_source_motion2, self._chunk_dim, self._chunk_size
                )
            else:
                source_ff_output = self.ff_source(norm_source_motion2)
            source_motion = source_motion + s_gate_mlp.unsqueeze(1) * source_ff_output

        # Process attention outputs for the `text`.
        if not self.context_pre_only and text is not None:
            text_attn_output = t_gate_msa.unsqueeze(1) * text_attn_output
            text_attn_output = text + text_attn_output

            norm_text2 = self.norm2_context(text_attn_output)
            norm_text2 = norm_text2 * (1 + t_scale_mlp[:, None]) + t_shift_mlp[:, None]
            if self._chunk_size is not None:
                # "feed_forward_chunk_size" can be used to save memory
                text_ff_output = _chunked_feed_forward(self.ff_context, norm_text2, self._chunk_dim, self._chunk_size)
            else:
                text_ff_output = self.ff_context(norm_text2)
            text = text + t_gate_mlp.unsqueeze(1) * text_ff_output

        # Process attention outputs for the `hint`.
        if not self.context_pre_only and hint is not None:
            hint_attn_output = h_gate_msa.unsqueeze(1) * hint_attn_output
            hint_attn_output = hint + hint_attn_output

            norm_hint2 = self.norm2_hint(hint_attn_output)
            norm_hint2 = norm_hint2 * (1 + h_scale_mlp[:, None]) + h_shift_mlp[:, None]
            if self._chunk_size is not None:
                # "feed_forward_chunk_size" can be used to save memory
                hint_ff_output = _chunked_feed_forward(self.ff_hint, norm_hint2, self._chunk_dim, self._chunk_size)
            else:
                hint_ff_output = self.ff_hint(norm_hint2)
            hint = hint + h_gate_mlp.unsqueeze(1) * hint_ff_output

        # Process attention outputs for the `style`.
        if not self.context_pre_only and style is not None:
            style_attn_output = st_gate_msa.unsqueeze(1) * style_attn_output
            style_attn_output = style + style_attn_output

            norm_style2 = self.norm2_style(style_attn_output)
            norm_style2 = norm_style2 * (1 + st_scale_mlp[:, None]) + st_shift_mlp[:, None]
            if self._chunk_size is not None:
                # "feed_forward_chunk_size" can be used to save memory
                style_ff_output = _chunked_feed_forward(self.ff_style, norm_style2, self._chunk_dim, self._chunk_size)
            else:
                style_ff_output = self.ff_style(norm_style2)
            style = style + st_gate_mlp.unsqueeze(1) * style_ff_output

        # Process attention outputs for the `content`.
        if not self.context_pre_only and content is not None:
            content_attn_output = c_gate_msa.unsqueeze(1) * content_attn_output
            content_attn_output = content + content_attn_output

            norm_content2 = self.norm2_content(content_attn_output)
            norm_content2 = norm_content2 * (1 + c_scale_mlp[:, None]) + c_shift_mlp[:, None]
            if self._chunk_size is not None:
                # "feed_forward_chunk_size" can be used to save memory
                content_ff_output = _chunked_feed_forward(self.ff_content, norm_content2, self._chunk_dim, self._chunk_size)
            else:
                content_ff_output = self.ff_content(norm_content2)
            content = content + c_gate_mlp.unsqueeze(1) * content_ff_output

        return hidden_states, source_motion, hint, text, style, content


class RFMotionDenoiser(nn.Module):
    """Single-event base denoiser shared by the multi-event model.

    The inherited ``forward`` path embeds motion and optional conditions, applies
    a joint transformer stack, and optionally routes verb LoRA by batch item.
    ``RFMotionMultiEventDenoiser`` adds segment-aware routing without changing
    this interface.
    """

    def __init__(self,
                 ablation,
                 nfeats: int = 207,
                 token_dim: int = 256,
                 num_layers: int = 6,
                 num_heads: int = 4,
                 text_encoded_dim: int = 768,
                 **kwargs) -> None:

        super().__init__()
        self.token_dim = token_dim
        self.num_layers = num_layers
        self.text_encoded_dim = text_encoded_dim
        self.is_vae = ablation.VAE

        if self.is_vae:
            self.source_motion_embed = nn.Linear(self.token_dim, self.token_dim)
            self.noisy_motion_embed = nn.Linear(self.token_dim, self.token_dim)
            self.proj_out = nn.Linear(self.token_dim, self.token_dim, bias=True)
        else:
            self.source_motion_embed = nn.Linear(nfeats, self.token_dim)
            self.noisy_motion_embed = nn.Linear(nfeats, self.token_dim)
            self.proj_out = nn.Linear(self.token_dim, nfeats, bias=True)
        self.time_embed = TimestepEmbedder(self.token_dim)
        self.time_text_embed = CombinedTimestepTextProjEmbeddings(embedding_dim=self.token_dim, pooled_projection_dim=self.text_encoded_dim)

        self.context_embed = nn.Linear(text_encoded_dim, self.token_dim)

        self.hint_embed1 = nn.Linear(66, self.token_dim)
        # self.hint_embed2 = nn.SiLU()
        # self.hint_embed3 = nn.Linear(self.token_dim, self.token_dim)

        self.style_embed = nn.Linear(512, self.token_dim)
        self.content_embed1 = nn.InstanceNorm1d(256, affine=True)
        self.content_embed2 = nn.Linear(256, self.token_dim)

        self.transformer_blocks = nn.ModuleList(
            [
                JointTransformerBlock(
                    dim=self.token_dim,
                    num_attention_heads=num_heads,
                    attention_head_dim=int(self.token_dim/num_heads),
                    context_pre_only = i == num_layers - 1,
                    qk_norm="rms_norm",
                )
                for i in range(num_layers)
            ]
        )
        self.norm_out = AdaLayerNormContinuous(self.token_dim, self.token_dim, elementwise_affine=False, eps=1e-6)
        self.verb_lora_bank = None
        self.active_verb = None
        self.verb_lora_scale = 1.0

    def build_verb_lora_bank(self, verbs, rank: int, init_scale: float = 0.02, scale: float = 1.0):
        """Attach a verb-indexed LoRA bank for motion Q/K/V projections.

        Args:
            verbs: Iterable of verb identifiers.
            rank: LoRA factorization rank.
            init_scale: Adapter initialization scale.
            scale: Dimensionless runtime multiplier for LoRA updates.

        Returns:
            The attached ``MotionVerbLoRABank`` instance.
        """
        self.verb_lora_bank = MotionVerbLoRABank(
            verbs=verbs,
            n_layers=self.num_layers,
            d_model=self.token_dim,
            r=rank,
            init_scale=init_scale,
        )
        self.verb_lora_scale = float(scale)
        return self.verb_lora_bank

    def set_active_verb(self, verb: str | None):
        self.active_verb = None if verb is None else str(verb).strip()

    def get_target_lora_for_layer(self, layer_idx: int, verb_labels=None):
        """Resolve whole-motion LoRA parameters for one transformer layer.

        Args:
            layer_idx: Zero-based transformer layer index.
            verb_labels: Optional batch-length verb-label sequence. If omitted,
                ``active_verb`` selects one adapter for the whole batch.

        Returns:
            Layer-specific Q/K/V adapter mapping, or ``None``.
        """
        if self.verb_lora_bank is None:
            return None
        if verb_labels is not None:
            return self.verb_lora_bank.get_batched_lora_per_layer(verb_labels, layer_idx)
        return self.verb_lora_bank.get_lora_per_layer(self.active_verb, layer_idx)


    def forward(self, instructions, timestep, 
                hidden_states, target_lengths, target_lengths_z,
                source_motion=None, source_lengths=None,  source_lengths_z=None, source_mask=None,
                text=None, text_lengths=None,
                hint=None, hint_lengths=None,
                content=None, content_lengths=None,
                style=None, style_lengths=None, verb_labels=None, **kwargs): 
        """Predict a single-event motion denoising target.

        Args:
            instructions: Optional pooled text embedding ``[B, D_text]`` used in
                timestep conditioning.
            timestep: Scalar or tensor ``[B]`` of diffusion steps.
            hidden_states: Noisy motion ``[B, L_target, F]`` or VAE latent tokens.
            target_lengths: Integer valid motion lengths ``[B]`` in frames.
            target_lengths_z: Integer valid latent lengths ``[B]`` for VAE mode.
            source_motion: Optional source motion ``[B, L_source, F]``.
            source_lengths: Optional source lengths ``[B]`` in frames.
            source_lengths_z: Optional source latent lengths ``[B]``.
            source_mask: Optional boolean mask ``[B, L_source]`` overriding
                source lengths; ``True`` denotes validity.
            text: Optional one- or two-item encoder output whose token tensor is
                ``[B, L_text, D_text]``.
            text_lengths: Integer valid text lengths ``[B]``.
            hint: Optional hint tensor ``[B, L_hint, 66]``.
            hint_lengths: Boolean hint-validity mask ``[B, L_hint]``.
            content: Optional content tensor ``[B, L_content, 256]``.
            content_lengths: Integer content lengths ``[B]``.
            style: Optional style tensor ending in 512 features.
            style_lengths: Integer style lengths ``[B]``.
            verb_labels: Optional batch-length adapter labels.
            **kwargs: Reserved compatibility arguments.

        Returns:
            One-element tuple containing a tensor with the input batch and target
            sequence dimensions and the configured motion output width.

        Raises:
            ValueError: If the number of ``verb_labels`` differs from ``B``.
        """

        # input embedding: time
        if len(timestep.shape) == 0:
            timestep = timestep.unsqueeze(0)
        if instructions is not None:
            temb = self.time_text_embed(timestep, instructions.to(hidden_states.device))
        else:
            temb = self.time_embed(timestep,dtype=hidden_states.dtype)

        # input embedding: text
        if text is not None:
            if len(text) == 2: # input both pooled text embedding and last hidden embedding, for MM-Dit
                text = self.context_embed(text[1])
            elif len(text) == 1: # only input both pooled text embedding
                text = self.context_embed(text[0])
            text_mask = lengths_to_mask(text_lengths, hidden_states.device, max_len=text.size(1)) 
        else:
            text_mask = None

        # input embedding: hint
        if hint is not None:
            hint = self.hint_embed1(hint)
            # hint = self.hint_embed2(hint)
            # hint = self.hint_embed3(hint)
            hint_mask = hint_lengths
        else:
            hint_mask = None  

        # input embedding: source_motion
        if source_motion is not None:
            source_motion = self.source_motion_embed(source_motion)
            if source_mask is not None:
                source_motion_mask = source_mask
            else:
                if not self.is_vae:
                    source_motion_mask = lengths_to_mask(source_lengths, hidden_states.device, max_len=source_motion.size(1))
                else:
                    source_motion_mask = lengths_to_mask(source_lengths_z, hidden_states.device, max_len=source_motion.size(1))
        else:
            source_motion_mask = None

        # input embedding: content
        if content is not None:
            content = self.content_embed1(content.permute(0,2,1)).permute(0,2,1)
            content = self.content_embed2(content)
            content_mask = lengths_to_mask(content_lengths, hidden_states.device, max_len=content.size(1))
        else:
            content_mask = None

        # input embedding: style
        if style is not None:
            style = self.style_embed(style)
            style_mask = lengths_to_mask(style_lengths, hidden_states.device, max_len=1)
        else:
            style_mask = None

        # input embedding: hidden_states
        hidden_states = self.noisy_motion_embed(hidden_states)
        if not self.is_vae:
            target_mask = lengths_to_mask(target_lengths, hidden_states.device, max_len=hidden_states.size(1))
        else:
            target_mask = lengths_to_mask(target_lengths_z, hidden_states.device, max_len=hidden_states.size(1))

        if verb_labels is not None and len(verb_labels) != hidden_states.shape[0]:
            raise ValueError(
                f"verb_labels length {len(verb_labels)} does not match batch size {hidden_states.shape[0]}"
            )

        for i, block in enumerate(self.transformer_blocks):
            target_lora = self.get_target_lora_for_layer(i, verb_labels=verb_labels)
            hidden_states, source_motion, hint, text, style, content, = block(time=temb, hidden_states=hidden_states, target_mask=target_mask, 
                                                                            text=text, text_mask=text_mask,
                                                                            hint=hint, hint_mask=hint_mask,
                                                                            content=content, content_mask=content_mask,
                                                                            style=style, style_mask=style_mask,
                                                                            source_motion=source_motion, source_motion_mask=source_motion_mask,
                                                                            target_lora=target_lora, target_lora_scale=self.verb_lora_scale)

        hidden_states = self.norm_out(hidden_states, temb)
        hidden_states = self.proj_out(hidden_states)

        return (hidden_states,)


# ---------------------------------------------------------------------------
# Multi-event causal joint generation denoiser
# ---------------------------------------------------------------------------

class RFMotionMultiEventDenoiser(RFMotionDenoiser):
    """Extend the base denoiser with parallel causal multi-event routing.

    Event identity embeddings are added to both motion and text. A separate
    context-motion projection and a context/generate embedding distinguish fixed
    events from denoised events. These embeddings start at zero where indicated,
    preserving neutral routing before training. The single-event ``forward`` is
    inherited unchanged.

    Note:
        ``MAX_EVENTS`` is 16 because ``segment_embed`` has 16 entries. Callers
        must keep ``N <= 16``; this method does not perform an explicit bound
        check before indexing the embedding.
    """

    MAX_EVENTS = 16

    def __init__(self, ablation, nfeats=207, token_dim=256, num_layers=6,
                 num_heads=4, text_encoded_dim=768, **kwargs):
        super().__init__(
            ablation=ablation, nfeats=nfeats, token_dim=token_dim,
            num_layers=num_layers, num_heads=num_heads,
            text_encoded_dim=text_encoded_dim, **kwargs,
        )
        self.segment_embed = nn.Embedding(self.MAX_EVENTS, token_dim)
        nn.init.zeros_(self.segment_embed.weight)
        # Context branch: separate embedding for fixed/given events (Mode 2)
        self.context_motion_embed = nn.Linear(nfeats, token_dim)
        # Learnable signal distinguishing context (1) vs generate (0) tokens
        self.is_context_embed = nn.Embedding(2, token_dim)
        nn.init.zeros_(self.is_context_embed.weight)

    def _build_segment_loras(self, verb_labels_list: list, motion_cum: list) -> dict | None:
        """Build layer-indexed LoRA routes over concatenated motion segments.

        Args:
            verb_labels_list: Length-``N`` list whose entries are batch-length
                lists of verb strings or ``None``. Each event can therefore use
                different adapters across batch items.
            motion_cum: Length-``N+1`` cumulative offsets into the concatenated
                motion-token axis.

        Returns:
            Mapping ``{layer_index: [(start, end, batched_lora_or_None), ...]}``,
            or ``None`` when no LoRA bank or labels are available.
        """
        if self.verb_lora_bank is None or verb_labels_list is None:
            return None
        N = len(verb_labels_list)
        result = {}
        for layer_idx in range(self.num_layers):
            segs = []
            for i in range(N):
                start = motion_cum[i]
                end = motion_cum[i + 1]
                lora = self.verb_lora_bank.get_batched_lora_per_layer_nullable(
                    verb_labels_list[i], layer_idx
                )
                segs.append((start, end, lora))
            result[layer_idx] = segs
        return result

    def forward_multievent(
        self,
        timestep: torch.Tensor,
        hidden_states_list: list,
        target_lengths_list: list,
        text_list: list,
        text_lengths_list: list = None,
        verb_labels_list: list = None,
        seg_starts_list: list = None,
        context_mask: list = None,
    ):
        """Denoise ``N`` events together under causal joint attention.

        Args:
            timestep: Scalar or tensor ``[B]`` of diffusion steps.
            hidden_states_list: Length-``N`` list of tensors
                ``[B, L_i, nfeats]``. Generated events contain padded noisy
                motion; entries marked by ``context_mask`` contain clean motion.
            target_lengths_list: Length-``N`` list of integer tensors ``[B]``
                giving valid motion lengths in frames.
            text_list: Length-``N`` list of text tensors or one-/two-item encoder
                outputs. Sequence features are expected as
                ``[B, 77, text_encoded_dim]``.
            text_lengths_list: Optional length-``N`` list of integer tensors
                ``[B]``. If absent, all 77 allocated text tokens are valid.
            verb_labels_list: Optional length-``N`` list of batch-length label
                lists for per-event, per-example LoRA routing.
            seg_starts_list: Optional length-``N`` list of integer tensors ``[B]``
                giving global event start frames. These positions drive both
                frame-level causal masking and global-frame motion ROPE.
            context_mask: Optional length-``N`` boolean list. ``True`` routes a
                clean event through ``context_motion_embed`` and makes it globally
                visible as context; ``False`` selects the generated-motion path.

        Returns:
            Length-``N`` list of prediction tensors ``[B, L_i, nfeats]`` in the
            original event order. The implementation returns entries for context
            events as well as generated events; callers decide which to consume.

        Note:
            Text length 77 is a fixed interface constant matching the expected
            encoder allocation and the restarted per-event positional embedding.
            Inputs are concatenated as ``[all text | all motion]``. With no
            ``seg_starts_list``, masking is event-causal only; with starts, the
            motion×motion block additionally compares global frame positions.
        """
        N = len(hidden_states_list)
        B = hidden_states_list[0].shape[0]
        device = hidden_states_list[0].device
        dtype = hidden_states_list[0].dtype

        # --- Time embedding (no pooled text, just timestep) ---
        if len(timestep.shape) == 0:
            timestep = timestep.unsqueeze(0)
        temb = self.time_embed(timestep, dtype=dtype)

        # --- Embed text for each event ---
        text_max_len = 77
        text_emb_list = []
        for i in range(N):
            t = text_list[i]
            if isinstance(t, (list, tuple)) and len(t) == 2:
                t_seq = self.context_embed(t[1])   # [B, 77, D]
            elif isinstance(t, (list, tuple)) and len(t) == 1:
                t_seq = self.context_embed(t[0])
            else:
                t_seq = self.context_embed(t)
            # Add segment ID embedding to text tokens
            t_seq = t_seq + self.segment_embed(
                torch.tensor(i, device=device)
            ).unsqueeze(0).unsqueeze(0)             # broadcast [1, 1, D]
            text_emb_list.append(t_seq)

        # --- Embed motion for each event ---
        motion_emb_list = []
        motion_max_lens = []
        for i in range(N):
            is_ctx = bool(context_mask[i]) if context_mask is not None else False
            if is_ctx:
                # Context event: encode clean motion via dedicated branch
                h = self.context_motion_embed(hidden_states_list[i])  # [B, L_i, D]
            else:
                h = self.noisy_motion_embed(hidden_states_list[i])    # [B, L_i, D]
            h = h + self.segment_embed(
                torch.tensor(i, device=device)
            ).unsqueeze(0).unsqueeze(0)
            # Explicit context/generate signal (zeros-initialized → neutral at start)
            h = h + self.is_context_embed(
                torch.tensor(int(is_ctx), device=device)
            ).unsqueeze(0).unsqueeze(0)
            motion_emb_list.append(h)
            motion_max_lens.append(h.shape[1])

        # --- Concatenate: [text_0 | ... | text_{N-1} | motion_0 | ... | motion_{N-1}] ---
        text_cat = torch.cat(text_emb_list, dim=1)        # [B, N*77, D]
        motion_cat = torch.cat(motion_emb_list, dim=1)    # [B, M_total, D]

        # --- Build valid-length tensors [B, N] ---
        if text_lengths_list is None:
            text_valid_lens = torch.full((B, N), text_max_len, dtype=torch.long, device=device)
        else:
            text_valid_lens = torch.stack(
                [tl.to(device) for tl in text_lengths_list], dim=1
            )  # [B, N]

        motion_valid_lens = torch.stack(
            [ml.to(device) for ml in target_lengths_list], dim=1
        )  # [B, N]

        # --- Build seg_starts tensor [B, N] if provided ---
        seg_starts = None
        if seg_starts_list is not None:
            seg_starts = torch.stack(
                [s.to(device=device, dtype=torch.long) for s in seg_starts_list], dim=1
            )  # [B, N]

        # --- Build causal attention mask [B, heads, total_L, total_L] ---
        num_heads = self.transformer_blocks[0].attn.heads
        causal_mask = build_multievent_causal_mask(
            N=N,
            text_max_len=text_max_len,
            motion_max_lens=motion_max_lens,
            text_valid_lens=text_valid_lens,
            motion_valid_lens=motion_valid_lens,
            num_heads=num_heads,
            seg_starts=seg_starts,
            is_context_list=context_mask,
        )

        # --- Build global-frame ROPE position indices for motion tokens ---
        # motion_rope_positions[b, p] = global frame index of motion token p in batch b.
        # For event i, tokens map to frames [seg_start_i, seg_start_i+1, ...).
        # This lets ROPE encode actual temporal distance between tokens of different events.
        motion_rope_positions = None
        if seg_starts is not None:
            rope_pos_parts = []
            for i in range(N):
                L_i = motion_max_lens[i]
                local = torch.arange(L_i, device=device, dtype=torch.float)  # [L_i]
                global_pos_i = seg_starts[:, i:i+1].float() + local.unsqueeze(0)  # [B, L_i]
                rope_pos_parts.append(global_pos_i)
            motion_rope_positions = torch.cat(rope_pos_parts, dim=1)  # [B, M_total]

        # --- Per-event LoRA: build segment specs keyed by layer index ---
        # motion_cum[i] = start offset of event i in the concatenated motion tensor
        motion_cum = [0]
        for l in motion_max_lens:
            motion_cum.append(motion_cum[-1] + l)
        segment_loras_per_layer = self._build_segment_loras(verb_labels_list, motion_cum)

        # --- Run transformer blocks ---
        # JointTransformerBlock expects hidden_states = motion, text = text.
        # We pass the concatenated tensors with the precomputed causal mask.
        hidden_states = motion_cat  # [B, M_total, D]
        text = text_cat             # [B, N*77, D]

        for i, block in enumerate(self.transformer_blocks):
            seg_loras_i = segment_loras_per_layer[i] if segment_loras_per_layer is not None else None
            hidden_states, _, _, text, _, _ = block(
                time=temb,
                hidden_states=hidden_states,
                target_mask=None,     # unused; mask comes from precomputed_attention_mask
                text=text,
                text_mask=None,
                precomputed_attention_mask=causal_mask,
                segment_loras=seg_loras_i,
                target_lora_scale=self.verb_lora_scale,
                text_chunk_size=text_max_len,
                motion_rope_positions=motion_rope_positions,
            )

        # --- Output projection ---
        hidden_states = self.norm_out(hidden_states, temb)
        hidden_states = self.proj_out(hidden_states)    # [B, M_total, nfeats]

        # --- Split back into per-event clips ---
        result = []
        offset = 0
        for i in range(N):
            l = motion_max_lens[i]
            result.append(hidden_states[:, offset:offset + l, :])
            offset += l
        return result
