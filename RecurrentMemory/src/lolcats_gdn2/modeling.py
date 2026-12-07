"""Llama with LoLCATs-style hybrid attention whose linear part is GDN-2.

Each attention layer keeps Llama's q/k/v/o projections and replaces softmax
attention with

    y = m * SWA_W(q_rope, k_rope, v) + (1 - m) * GDN2(q, k, v; g, b, w)

  SWA_W   softmax over the last W tokens (default 64), with RoPE, as in LoLCATs
          and Liger.
  GDN2    the GDN-2 recurrence on the same projections without RoPE (as in
          Liger's GLA branch), q and k L2-normalized:
              S_t = Diag(exp g_t) S_{t-1}
              S_t = S_t + k_t (w_t * v_t - S_t^T (b_t * k_t))^T
              o_t = S_t^T q_t / sqrt(d)
          g (decay, per key channel), b (erase, key axis) and w (write, value
          axis) come from new low-rank projections of the layer input.
  m       per-head mix, sigmoid of a learned logit (starts at 0.5, Liger's fixed
          mix).

LoLCATs mixes the two branches inside one softmax normalizer. That needs the
linear branch to be a positive weighting of values with a running key sum; a
delta rule has neither, so the outputs are mixed instead.

With use_sinks=True the layer follows Kuzina et al., "The Key to Going Linear"
(arXiv 2607.07706, Sec. 4, Eq. 14), where every token reaches the output through
exactly one path:

    y_t = GDN2 read of S_{s : t-W} by q_t  +  softmax over {first s tokens, last W tokens}

  sinks   the first s real tokens of the sequence (default 8), kept under exact
          softmax; with left padding these are the first unpadded tokens
  window  the last W tokens including t (the paper uses W = 56, so s + W = 64)
  GDN2    writes only tokens after the sinks, and query t reads the state as it
          was at t - W, so the window's tokens are not counted twice
  sum     the two branches are added; there is no mix parameter

Evaluation-time ablations (config flags, default off; they change no parameters, so a
trained checkpoint loads with them, e.g. from_pretrained(path, ablate_gdn2=True)):

  ablate_sinks  the sink tokens leave the softmax and are written to GDN-2 like any
                other token (sink layout only)
  ablate_gdn2   the GDN-2 branch's output is dropped: softmax over the sinks (if any)
                and the window only

New parameters all have names starting with "gdn2_". They are trained in stage 1
(attention transfer): with output_attentions=True each layer returns
(y_softmax, y_hybrid) per head before o_proj, and the trainer minimizes their MSE.
As in LoLCATs, the layer then passes y_softmax (the teacher's output) forward, so each
layer is trained on the teacher's hidden states; the model's output is the teacher's.

Written for transformers 4.46 (the version Liger pins). Training and full-sequence
evaluation only: incremental decoding with a cache is not implemented.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.models.llama.modeling_llama import (
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaModel,
    LlamaRotaryEmbedding,
    apply_rotary_pos_emb,
    repeat_kv,
)


class LolcatsGDN2Config(LlamaConfig):
    model_type = "lolcats_gdn2"

    def __init__(self, window_size: int = 64, gate_rank: int | None = None, mix_init: float = 0.0,
                 allow_neg_eigval: bool = False, use_sinks: bool = False, sink_size: int = 8,
                 ablate_sinks: bool = False, ablate_gdn2: bool = False, **kwargs):
        if window_size < 1 or (use_sinks and sink_size < 1):
            raise ValueError("window_size and sink_size must be positive")
        self.window_size = window_size
        self.use_sinks = use_sinks  # paper layout: sinks + window under softmax, GDN-2 on the rest, summed
        self.sink_size = sink_size
        self.gate_rank = gate_rank  # rank of the gate projections; None means head_dim
        self.mix_init = mix_init  # initial softmax-window share logit; 0 gives 0.5
        self.allow_neg_eigval = allow_neg_eigval  # erase gate in [0, 2] instead of [0, 1]
        self.ablate_sinks = ablate_sinks  # eval ablation: sinks become ordinary GDN-2 tokens
        self.ablate_gdn2 = ablate_gdn2  # eval ablation: drop the GDN-2 branch's output
        kwargs.setdefault("attn_implementation", "eager")  # always get a 4-D additive mask
        super().__init__(**kwargs)


def l2norm(x: torch.Tensor) -> torch.Tensor:
    """The kernel's normalization: x / sqrt(sum x^2 + 1e-6)."""
    return x * torch.rsqrt(x.float().pow(2).sum(-1, keepdim=True) + 1e-6).to(x.dtype)


def gdn2_reference(q, k, v, g, b, w, scale):
    """GDN-2 token by token in fp32, [B, T, H, D] inputs, q and k already normalized."""
    batch, length, heads, key_dim = q.shape
    state = q.new_zeros(batch, heads, key_dim, v.shape[-1], dtype=torch.float32)
    q, k, v, g, b, w = (x.float() for x in (q, k, v, g, b, w))
    outputs = []
    for t in range(length):
        state = state * g[:, t].exp()[..., None]
        erase = torch.einsum("bhk,bhkv->bhv", b[:, t] * k[:, t], state)
        state = state + k[:, t, ..., None] * (w[:, t] * v[:, t] - erase)[..., None, :]
        outputs.append(scale * torch.einsum("bhk,bhkv->bhv", q[:, t], state))
    return torch.stack(outputs, 1)


def gdn2(q, k, v, g, b, w):
    """GDN-2 on [B, T, H, D]: the Triton kernel on CUDA, the reference elsewhere."""
    scale = q.shape[-1] ** -0.5
    if q.is_cuda:
        from LinearAttn.gdn2_ops.chunk_gdn2 import chunk_gdn2
        output, _ = chunk_gdn2(q=q, k=k, v=v, g=g.float(), b=b, w=w, scale=scale,
                               use_qk_l2norm_in_kernel=True, use_gate_in_kernel=False)
        return output
    return gdn2_reference(l2norm(q), l2norm(k), v, g, b, w, scale).to(v.dtype)


def window_mask(length: int, window: int, device) -> torch.Tensor:
    """True where key j is within the last `window` tokens of query i (j <= i)."""
    i = torch.arange(length, device=device)[:, None]
    j = torch.arange(length, device=device)[None, :]
    return (j <= i) & (j > i - window)


def real_tokens(attention_mask, batch, length, device) -> torch.Tensor:
    """[B, T] True for tokens that are not padding, read from the 4-D additive mask's last row."""
    if attention_mask is not None and attention_mask.dim() == 4:
        return attention_mask[:, 0, -1, :length] == 0
    return torch.ones(batch, length, dtype=torch.bool, device=device)


def sink_tokens(real: torch.Tensor, sinks: int) -> torch.Tensor:
    """[B, T] True for the first `sinks` real tokens of each sequence."""
    return real & (real.long().cumsum(1) <= sinks)


def delayed_read(q, delay: int) -> tuple[torch.Tensor, callable]:
    """Make the kernel's read at position j use the query from position j + delay.

    The kernel returns o_j = S_j^T q'_j. With q'_j = q_{j+delay}, shifting o right by
    `delay` gives o_t = S_{t-delay}^T q_t (zero for t < delay). Returns q' and the shift.
    """
    kept = max(q.shape[1] - delay, 0)  # sequences up to `delay` long read nothing from the state
    shifted = torch.zeros_like(q)
    shifted[:, :kept] = q[:, delay:]

    def unshift(output):
        result = torch.zeros_like(output)
        result[:, delay:] = output[:, :kept]
        return result

    return shifted, unshift


def softmax_attention(q, k, v, additive_mask, allowed=None):
    """softmax(q k^T / sqrt(d) + mask) v in fp32; q, k, v [B, H, T, D]."""
    logits = torch.einsum("bhmd,bhnd->bhmn", q.float(), k.float()) * q.shape[-1] ** -0.5
    if additive_mask is not None:
        logits = logits + additive_mask[..., : k.shape[-2]].float()
    if allowed is not None:
        logits = logits.masked_fill(~allowed, torch.finfo(logits.dtype).min)
    return torch.einsum("bhmn,bhnd->bhmd", logits.softmax(-1), v.float())


class GDN2HybridAttention(nn.Module):
    def __init__(self, config: LolcatsGDN2Config, layer_idx: int):
        super().__init__()
        self.config, self.layer_idx = config, layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", None) or self.hidden_size // self.num_heads
        self.window_size = config.window_size
        rank = config.gate_rank or self.head_dim
        width = self.num_heads * self.head_dim

        # Llama's projections, loaded from the base checkpoint under the same names.
        self.q_proj = nn.Linear(self.hidden_size, width, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(width, self.hidden_size, bias=config.attention_bias)
        self.rotary_emb = LlamaRotaryEmbedding(config=config)

        # New GDN-2 parameters (low-rank gate projections, one value per query-head channel).
        self.gdn2_f_proj = nn.Sequential(nn.Linear(self.hidden_size, rank, bias=False), nn.Linear(rank, width, bias=False))
        self.gdn2_b_proj = nn.Sequential(nn.Linear(self.hidden_size, rank, bias=False), nn.Linear(rank, width, bias=True))
        self.gdn2_w_proj = nn.Sequential(nn.Linear(self.hidden_size, rank, bias=False), nn.Linear(rank, width, bias=True))
        self.gdn2_A_log = nn.Parameter(torch.empty(self.num_heads))
        self.gdn2_dt_bias = nn.Parameter(torch.empty(width))
        # The sink layout adds the branches, so it has no mix.
        self.gdn2_mix = None if config.use_sinks else nn.Parameter(torch.empty(self.num_heads))
        for parameter in (self.gdn2_A_log, self.gdn2_dt_bias, self.gdn2_mix):
            if parameter is not None:
                parameter._no_weight_decay = True
        for projection in (self.gdn2_f_proj, self.gdn2_b_proj, self.gdn2_w_proj):
            for linear in projection:
                linear._gdn2 = True  # LolcatsGDN2ForCausalLM._init_weights leaves these alone
        self.reset_gdn2_parameters()

    @torch.no_grad()
    def reset_gdn2_parameters(self) -> None:
        """GDN-2's own initialization for the new parameters (decay as in gdn2.py, gates at 0.5)."""
        for projection in (self.gdn2_f_proj, self.gdn2_b_proj, self.gdn2_w_proj):
            for linear in projection:
                nn.init.xavier_uniform_(linear.weight, gain=2 ** -2.5)
                if linear.bias is not None:
                    nn.init.zeros_(linear.bias)
        self.gdn2_A_log.copy_(torch.empty_like(self.gdn2_A_log, dtype=torch.float32).uniform_(1, 16).log())
        dt = torch.exp(torch.rand(self.gdn2_dt_bias.shape, device=self.gdn2_dt_bias.device)
                       * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp(min=1e-4)
        self.gdn2_dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        if self.gdn2_mix is not None:
            self.gdn2_mix.fill_(self.config.mix_init)

    def gates(self, hidden_states):
        """Decay g (log, <= 0), erase b and write w, each [B, T, H, D]."""
        batch, length, _ = hidden_states.shape
        shape = (batch, length, self.num_heads, self.head_dim)
        g = -self.gdn2_A_log.float().exp().repeat_interleave(self.head_dim) * F.softplus(
            self.gdn2_f_proj(hidden_states).float() + self.gdn2_dt_bias.float())
        b = self.gdn2_b_proj(hidden_states).sigmoid()
        if self.config.allow_neg_eigval:
            b = 2 * b
        w = self.gdn2_w_proj(hidden_states).sigmoid()
        return g.view(shape), b.view(shape), w.view(shape)

    def forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None,
                output_attentions=False, use_cache=False, cache_position=None, position_embeddings=None, **kwargs):
        batch, length, _ = hidden_states.shape
        if cache_position is not None and int(cache_position[0]) > 0:
            raise NotImplementedError("GDN2HybridAttention has no incremental decoding; run full sequences")

        q = self.q_proj(hidden_states).view(batch, length, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(batch, length, self.num_key_value_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(batch, length, self.num_key_value_heads, self.head_dim)
        k, v = (repeat_kv(x.transpose(1, 2), self.num_key_value_groups) for x in (k, v))  # [B, H, T, D]
        q = q.transpose(1, 2)

        if position_embeddings is None:
            if position_ids is None:
                position_ids = torch.arange(length, device=hidden_states.device)[None]
            position_embeddings = self.rotary_emb(v, position_ids)
        cos, sin = position_embeddings
        q_rope, k_rope = apply_rotary_pos_emb(q, k, cos, sin)

        # Padding (from the additive mask's last row) must not be written to the state.
        real = real_tokens(attention_mask, batch, length, hidden_states.device)  # [B, T]
        allowed = window_mask(length, self.window_size, hidden_states.device)  # [T, T]
        written = real
        if self.config.use_sinks and not self.config.ablate_sinks:
            sinks = sink_tokens(real, self.config.sink_size)
            allowed = allowed[None, None] | (sinks[:, None, None, :] & allowed.new_ones(length, length).tril())
            written = real & ~sinks  # sinks reach the output only through softmax
        y_window = softmax_attention(q_rope, k_rope, v, attention_mask, allowed)  # [B, H, T, D]

        g, b, w = self.gates(hidden_states)
        q_lin, k_lin, v_lin = (x.transpose(1, 2) for x in (q, k, v))  # [B, T, H, D]
        keep = written[:, :, None, None].to(k_lin.dtype)
        k_lin, w = k_lin * keep, w * keep
        unshift = None
        if self.config.use_sinks:
            # Query t reads S_{t-W}: tokens inside the window reach it only through softmax.
            q_lin, unshift = delayed_read(q_lin, self.window_size)
        y_linear = gdn2(q_lin.contiguous(), k_lin.contiguous(), v_lin.contiguous(),
                        g.contiguous(), b.contiguous(), w.contiguous())
        if unshift is not None:
            y_linear = unshift(y_linear)
        y_linear = y_linear.transpose(1, 2).float()  # [B, H, T, D]

        if self.config.ablate_gdn2:
            y_linear = torch.zeros_like(y_linear)
        if self.config.use_sinks:
            y_pred = y_window + y_linear
        else:
            mix = self.gdn2_mix.float().sigmoid()[None, :, None, None]
            y_pred = mix * y_window + (1 - mix) * y_linear

        attn_weights = None
        y_out = y_pred
        if output_attentions:
            with torch.no_grad():
                causal = torch.ones(length, length, dtype=torch.bool, device=hidden_states.device).tril()
                y_true = softmax_attention(q_rope, k_rope, v, attention_mask, causal)
            attn_weights = (y_true, y_pred)
            # Stage 1 (attention transfer), as in LoLCATs' LolcatsAttention: pass the teacher's
            # output forward so every layer's input and target are the teacher's, not hidden
            # states the earlier hybrid layers have already changed.
            y_out = y_true

        output = y_out.to(hidden_states.dtype).transpose(1, 2).reshape(batch, length, -1)
        return self.o_proj(output), attn_weights, past_key_value


class LolcatsGDN2DecoderLayer(LlamaDecoderLayer):
    def __init__(self, config: LolcatsGDN2Config, layer_idx: int):
        super().__init__(config, layer_idx)
        self.self_attn = GDN2HybridAttention(config, layer_idx)


class LolcatsGDN2Model(LlamaModel):
    config_class = LolcatsGDN2Config

    def __init__(self, config: LolcatsGDN2Config):
        super().__init__(config)
        self.layers = nn.ModuleList(LolcatsGDN2DecoderLayer(config, index) for index in range(config.num_hidden_layers))
        self.post_init()


class LolcatsGDN2ForCausalLM(LlamaForCausalLM):
    config_class = LolcatsGDN2Config
    _no_split_modules = ["LolcatsGDN2DecoderLayer"]

    def __init__(self, config: LolcatsGDN2Config):
        super().__init__(config)
        self.model = LolcatsGDN2Model(config)
        self.post_init()

    def _init_weights(self, module):
        # Leave the GDN-2 parameters to reset_gdn2_parameters; Llama's init would
        # overwrite the decay parameterization of the gate projections.
        if isinstance(module, GDN2HybridAttention):
            module.reset_gdn2_parameters()
            return
        if getattr(module, "_gdn2", False):
            return
        super()._init_weights(module)

    def reset_gdn2_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, GDN2HybridAttention):
                module.reset_gdn2_parameters()
