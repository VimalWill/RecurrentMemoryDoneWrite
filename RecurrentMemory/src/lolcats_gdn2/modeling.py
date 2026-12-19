"""Llama with LoLCATs-style hybrid attention whose linear part is GDN-2, GDN or GLA.

Each attention layer keeps Llama's q/k/v/o projections and replaces softmax
attention with

    y = m * SWA_W(q_rope, k_rope, v) + (1 - m) * LIN(q, k, v)

LIN is chosen by config.linear_attn; all three run on the same projections without
RoPE (as in Liger's GLA branch), and the rest of this docstring holds for each:

  gdn2  GDN-2, described below (the default; the package is named after it)
  gdn   Gated DeltaNet (fla's chunk_gated_delta_rule): one decay and one beta per head,
            S_t = a_t (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T,  o_t = S_t^T q_t / sqrt(d)
        q, k L2-normalized; a_t = exp(-exp(A_log) softplus(a_proj x_t + dt_bias)),
        beta_t = sigmoid(b_proj x_t). This is GDN-2 with the decay, erase and write gates
        each one scalar per head (b = w = beta).
  gla   Gated linear attention (fla's chunk_gla): a per-channel decay, no erase,
            S_t = Diag(a_t) S_{t-1} + k_t v_t^T,  o_t = S_t^T q_t
        with log a_t = logsigmoid(gk_proj x_t) / 16 (gk_proj low rank, 16, as in GLA) and
        q, k passed through a softmax over the head dimension with scale 1, Liger's GLA
        feature map, which keeps the unnormalized sum bounded.

The GDN-2 branch:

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

New parameters all have names starting with "<linear_attn>_" (gdn2_, gdn_ or gla_);
ablate_gdn2 drops whichever linear branch is used. They are trained in stage 1
(attention transfer): with output_attentions=True each layer returns
(y_softmax, y_hybrid) per head before o_proj, and the trainer minimizes their MSE.
As in LoLCATs, the layer then passes y_softmax (the teacher's output) forward, so each
layer is trained on the teacher's hidden states; the model's output is the teacher's.

Gated window (swa_gate=True), a sink-free variant of the summed layout:

    y_t = sigmoid(W x_t + c) * SWA_W(t)  +  read of S_{: t-W} by q_t

  the window keeps all W tokens (no sinks), the memory writes every real token and
  query t reads the state as it was at t - W (as with sinks), the branches are added
  (no mix), and a headwise gate from the layer input scales the window output down
  (Qiu et al. style). W starts at 0 and c at swa_gate_init = 3 (gate ≈ 0.95), so
  training starts near a plain sum. The gate can lower the window but not raise the
  memory; evaluate with ablate_gdn2 to see whether the memory is used. With
  use_sinks=True as well, the gate scales the sinks + window softmax.

Attention sink (attn_sink=True), usable with any layout: a learned logit s_h per head
joins the window softmax's denominator only, as a key whose value is zero:

    SWA_W(t) = sum_j exp(l_tj) v_j / (sum_j exp(l_tj) + exp(s_h))

  so a head can put less than all of its weight on the window. s_h starts at
  attn_sink_init = 0 (softmax off by one). With use_sinks=True the sink tokens stay in
  the softmax and the learned sink is added on top.

Blend gate (blend_gate=True), in place of the fixed mix; not with use_sinks or swa_gate:

    y_t = g_t * read of S_{: t} by q_t  +  (1 - g_t) * SWA_W(t),   g_t = sigmoid(W x_t + c)

  g is headwise, from the layer input. As in the mix layout the memory writes every
  real token and is read at t. W starts at 0 and c at blend_gate_init = 0 (g = 0.5,
  like mix_init = 0). With attn_sink=True this is o = g o_mem + (1 - g) o_swa+sink.

Key preconditioning (key_precond=True; gdn2 and gdn only). The delta-rule branch is
given corrected keys in place of k, in both its prediction and its write; the
recurrence and kernel are unchanged:

    k_hat_t ∝ (I - U_r diag(alpha) U_r^T) (k_t - k*_t)

  k_t      the key, normalized to unit length
  k*_t     causal mean of the earlier written unit keys (k*_t = 0 with none); with
           gradients
  U_r      top-r eigenvectors (r = key_precond_rank) of the centered covariance of the
           written unit keys in all completed chunks before t's chunk (chunks of
           key_precond_chunk written tokens; the first chunk gets U_r = 0); detached
  alpha    sigmoid of a learned logit per head and direction; the logit starts at 0
           (alpha = 0.5, key_precond_alpha_init), as in the method
Only written tokens (not padding, not sinks) enter k*, U_r and the chunk count, so
padding and sinks change nothing. Softmax attention is unchanged by a shared shift of
the keys (q.k* is the same for every key); the delta-rule memory is not, and stores it.
key_precond_rank = 0 gives centering only.

Base models: Llama, and Qwen3 dense models (e.g. Qwen3-8B) with qk_norm=True. Qwen3
is Llama plus an RMSNorm over each head of q and k, applied before RoPE
(q_norm / k_norm, loaded from the checkpoint and frozen like q/k/v); both branches use
the normalized q and k, as the base model does. Qwen3's sliding-window layers are not
supported (Qwen3-8B has none).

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
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
    apply_rotary_pos_emb,
    repeat_kv,
)


LINEAR_ATTNS = ("gdn2", "gdn", "gla")
GLA_GATE_RANK = 16  # GLA's low-rank gate width
GLA_GATE_NORMALIZER = 16  # GLA's log-decay divisor
TOP_EIGEN_ITERATIONS = 16  # subspace iterations for the key covariance's top directions


class LolcatsGDN2Config(LlamaConfig):
    model_type = "lolcats_gdn2"

    def __init__(self, window_size: int = 64, gate_rank: int | None = None, mix_init: float = 0.0,
                 allow_neg_eigval: bool = False, use_sinks: bool = False, sink_size: int = 8,
                 ablate_sinks: bool = False, ablate_gdn2: bool = False, linear_attn: str = "gdn2",
                 qk_norm: bool = False, key_precond: bool = False, key_precond_rank: int = 4,
                 key_precond_chunk: int = 64, key_precond_alpha_init: float = 0.5,
                 swa_gate: bool = False, swa_gate_init: float = 3.0, attn_sink: bool = False,
                 attn_sink_init: float = 0.0, blend_gate: bool = False, blend_gate_init: float = 0.0,
                 **kwargs):
        if window_size < 1 or (use_sinks and sink_size < 1):
            raise ValueError("window_size and sink_size must be positive")
        if linear_attn not in LINEAR_ATTNS:
            raise ValueError(f"linear_attn must be one of {LINEAR_ATTNS}, got {linear_attn!r}")
        self.linear_attn = linear_attn  # linear branch: gdn2, gdn or gla
        self.window_size = window_size
        self.use_sinks = use_sinks  # paper layout: sinks + window under softmax, GDN-2 on the rest, summed
        self.sink_size = sink_size
        self.gate_rank = gate_rank  # rank of the gate projections; None means head_dim
        self.mix_init = mix_init  # initial softmax-window share logit; 0 gives 0.5
        self.allow_neg_eigval = allow_neg_eigval  # erase gate in [0, 2] instead of [0, 1]
        self.ablate_sinks = ablate_sinks  # eval ablation: sinks become ordinary GDN-2 tokens
        self.ablate_gdn2 = ablate_gdn2  # eval ablation: drop the linear branch's output (any linear_attn)
        self.qk_norm = qk_norm  # Qwen3: RMSNorm over each head of q and k before RoPE
        if key_precond and linear_attn == "gla":
            raise ValueError("key_precond is for the delta-rule branches (gdn2, gdn), not gla")
        if key_precond_rank < 0 or key_precond_chunk < 1 or not 0 < key_precond_alpha_init < 1:
            raise ValueError("key_precond needs rank >= 0, chunk >= 1 and 0 < alpha_init < 1")
        self.swa_gate = swa_gate  # headwise sigmoid gate on the window output; summed layout, no sinks needed
        self.swa_gate_init = swa_gate_init  # gate bias at the start; sigmoid(3) ≈ 0.95
        if blend_gate and (use_sinks or swa_gate):
            raise ValueError("blend_gate replaces the mix; use_sinks and swa_gate add the branches instead")
        self.attn_sink = attn_sink  # learned per-head logit in the window softmax's denominator
        self.attn_sink_init = attn_sink_init  # its start; 0 gives softmax off by one
        self.blend_gate = blend_gate  # y = g * memory + (1 - g) * window, g headwise from the input
        self.blend_gate_init = blend_gate_init  # gate bias at the start; 0 gives g = 0.5
        self.key_precond = key_precond  # delta-rule keys: centered, top-r directions suppressed
        self.key_precond_rank = key_precond_rank
        self.key_precond_chunk = key_precond_chunk
        self.key_precond_alpha_init = key_precond_alpha_init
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


def expand_heads(x: torch.Tensor, dim: int) -> torch.Tensor:
    """[B, T, H] -> [B, T, H, dim], the same value on every channel."""
    return x[..., None].expand(*x.shape, dim)


def gdn(q, k, v, g, beta):
    """Gated DeltaNet on [B, T, H, D] with g, beta [B, T, H]: fla's kernel on CUDA, the reference elsewhere."""
    scale = q.shape[-1] ** -0.5
    if q.is_cuda:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        output, _ = chunk_gated_delta_rule(q=q, k=k, v=v, g=g.float(), beta=beta, scale=scale,
                                           use_qk_l2norm_in_kernel=True)
        return output
    key_dim, value_dim = q.shape[-1], v.shape[-1]
    return gdn2_reference(l2norm(q), l2norm(k), v, expand_heads(g, key_dim), expand_heads(beta, key_dim),
                          expand_heads(beta, value_dim), scale).to(v.dtype)


def gla(q, k, v, g):
    """GLA on [B, T, H, D] with per-channel log decay g, scale 1 (q, k already feature-mapped)."""
    if q.is_cuda:
        from fla.ops.gla import chunk_gla
        output, _ = chunk_gla(q=q, k=k, v=v, g=g.float(), scale=1.0)
        return output
    return gdn2_reference(q, k, v, g, torch.zeros_like(q), torch.ones_like(v), 1.0).to(v.dtype)


def orthonormalize(x):
    """Orthonormal columns spanning those of x [..., K, p]: Gram-Schmidt, each column projected
    twice (one fp32 pass loses orthogonality). Batched; torch.linalg.qr is not on the GPU."""
    columns = []
    for column in x.unbind(-1):
        column = column[..., None]
        column = column / column.norm(dim=-2, keepdim=True).clamp(min=1e-30)
        if columns:
            previous = torch.cat(columns, -1)
            for _ in range(2):
                column = column - previous @ (previous.mT @ column)
                column = column / column.norm(dim=-2, keepdim=True).clamp(min=1e-30)
        columns.append(column)
    return torch.cat(columns, -1)


def top_eigenvectors(covariance, rank: int, iterations: int = TOP_EIGEN_ITERATIONS):
    """The `rank` largest eigenvalues [..., rank] (descending) and eigenvectors [..., K, rank] of
    symmetric positive semidefinite matrices [..., K, K].

    torch 2.7 batches eigh on the GPU only up to 32 x 32 and solves larger matrices one call at
    a time (480 per layer for 1024 tokens of Llama-3.1-8B). Larger ones therefore use subspace
    iteration on 2 * rank directions from a fixed start, then eigh of the small projected matrix."""
    dim, width = covariance.shape[-1], 2 * rank
    if dim <= 32 or width > 32:
        values, vectors = torch.linalg.eigh(covariance)
    else:
        generator = torch.Generator(device=covariance.device).manual_seed(0)  # global RNG untouched
        start = torch.randn(dim, width, device=covariance.device, dtype=covariance.dtype, generator=generator)
        basis = orthonormalize(covariance @ start)
        for _ in range(iterations):
            basis = orthonormalize(covariance @ basis)
        projected = basis.mT @ covariance @ basis
        values, vectors = torch.linalg.eigh((projected + projected.mT) / 2)
        vectors = basis @ vectors
    return values.flip(-1)[..., :rank], vectors.flip(-1)[..., :rank]


@torch.no_grad()
def causal_key_basis(keys, written, chunk: int, rank: int):
    """U [B, T, H, K, rank] for every token: the top-`rank` eigenvectors (largest first) of
    the centered covariance of the written keys in all completed chunks before the token's
    chunk. Chunks are counted in written tokens; directions with (near) zero variance and
    the first chunk get zero vectors. keys [B, T, H, K] (unit, fp32), written [B, T].

    The written tokens are moved to the front in their original order (a stable sort), so
    chunk c is the contiguous block [c*C, (c+1)*C) and every chunk's moments come from one
    batched matmul over keys reshaped to [B, N, C, H, K]."""
    batch, length, heads, dim = keys.shape
    before = written.long().cumsum(1) - written.long()  # written tokens before t
    token_chunk = before // chunk  # [B, T]
    chunks = -(-length // chunk)
    order = torch.sort((~written).to(torch.uint8), dim=1, stable=True).indices  # written first
    member = written.gather(1, order).to(keys.dtype)
    compact = keys.gather(1, order[:, :, None, None].expand_as(keys)) * member[:, :, None, None]
    padding = chunks * chunk - length
    compact = F.pad(compact, (0, 0, 0, 0, 0, padding)).view(batch, chunks, chunk, heads, dim)
    count = F.pad(member, (0, padding)).view(batch, chunks, chunk).sum(2)  # [B, N]
    first = compact.sum(2)  # [B, N, H, K]
    second = torch.einsum("bnchk,bnchl->bnhkl", compact, compact)  # [B, N, H, K, K]
    # statistics of chunks 0..c-1, for chunks c = 1..N-1 (chunk 0 has none)
    count, first, second = (x.cumsum(1)[:, :-1] for x in (count, first, second))
    n = count[:, :, None, None].clamp(min=1)
    mean = first / n
    covariance = second / n[..., None] - mean[..., :, None] * mean[..., None, :]
    values, vectors = top_eigenvectors(covariance, rank)
    supported = (values > values[..., :1].clamp(min=1e-12) * 1e-6) & (count[:, :, None, None] >= 2)
    basis = vectors * supported[..., None, :]  # [B, N-1, H, K, rank]
    basis = F.pad(basis, (0, 0, 0, 0, 0, 0, 1, 0))  # dim 1 (chunks): zero basis for chunk 0
    return basis[torch.arange(batch, device=keys.device)[:, None], token_chunk]


def precondition_keys(k, written, alpha, chunk: int):
    """k_hat ∝ (I - U diag(alpha) U^T)(unit(k) - k*), k [B, T, H, K], alpha [H, r] in (0, 1).

    k* is the mean of the earlier written unit keys (with gradients); U comes from
    causal_key_basis (detached). Keys of tokens that are not written are returned as is."""
    unit = l2norm(k.float())
    member = written[:, :, None, None].to(unit.dtype)
    previous = (unit * member).cumsum(1) - unit * member
    count = (written.long().cumsum(1) - written.long()).clamp(min=1)[:, :, None, None]
    centered = unit - previous / count
    if alpha.shape[-1]:
        basis = causal_key_basis(unit.detach(), written, chunk, alpha.shape[-1])
        coefficients = torch.einsum("bthkr,bthk->bthr", basis, centered) * alpha.float()
        centered = centered - torch.einsum("bthkr,bthr->bthk", basis, coefficients)
    corrected = l2norm(centered).to(k.dtype)
    return torch.where(member.bool(), corrected, k)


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


def softmax_attention(q, k, v, additive_mask, allowed=None, sink=None):
    """softmax(q k^T / sqrt(d) + mask) v in fp32; q, k, v [B, H, T, D]. sink [H]: a logit per head
    added to the denominator only (a key with a zero value), so the weights sum to less than 1."""
    logits = torch.einsum("bhmd,bhnd->bhmn", q.float(), k.float()) * q.shape[-1] ** -0.5
    if additive_mask is not None:
        logits = logits + additive_mask[..., : k.shape[-2]].float()
    if allowed is not None:
        logits = logits.masked_fill(~allowed, torch.finfo(logits.dtype).min)
    if sink is None:
        weights = logits.softmax(-1)
    else:
        column = sink.float()[None, :, None, None].expand(*logits.shape[:-1], 1)
        weights = torch.cat([logits, column], -1).softmax(-1)[..., :-1]
    return torch.einsum("bhmn,bhnd->bhmd", weights, v.float())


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
        if config.qk_norm:  # Qwen3's q_norm / k_norm, same names as in its checkpoint
            self.q_norm = LlamaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm = LlamaRMSNorm(self.head_dim, eps=config.rms_norm_eps)

        # New parameters of the linear branch, named "<linear_attn>_<name>".
        self.kind = config.linear_attn
        heads, hidden = self.num_heads, self.hidden_size

        def low_rank(width_out, rank_, bias):
            return nn.Sequential(nn.Linear(hidden, rank_, bias=False), nn.Linear(rank_, width_out, bias=bias))

        if self.kind == "gdn2":  # low-rank gate projections, one value per query-head channel
            projections = {"f_proj": low_rank(width, rank, False), "b_proj": low_rank(width, rank, True),
                           "w_proj": low_rank(width, rank, True)}
            vectors = {"A_log": heads, "dt_bias": width}
        elif self.kind == "gdn":  # one decay and one beta per head, as in Gated DeltaNet
            projections = {"a_proj": nn.Linear(hidden, heads, bias=False), "b_proj": nn.Linear(hidden, heads, bias=False)}
            vectors = {"A_log": heads, "dt_bias": heads}
        else:  # gla: per-channel decay from a rank-16 projection, as in GLA
            projections = {"gk_proj": low_rank(width, GLA_GATE_RANK, True)}
            vectors = {}
        # The summed layouts (sinks, gated window) add the branches, so they have no mix.
        self.summed = config.use_sinks or config.swa_gate
        if not self.summed and not config.blend_gate:
            vectors["mix"] = heads
        if config.attn_sink:
            vectors["attn_sink"] = heads
        if config.blend_gate:  # headwise memory share, initialized in reset_new_parameters
            setattr(self, f"{self.kind}_blend_gate", nn.Linear(hidden, heads, bias=True))
            self.new("blend_gate")._lolcats_new = True
        if config.swa_gate:  # headwise gate on the window output, initialized in reset_new_parameters
            setattr(self, f"{self.kind}_swa_gate", nn.Linear(hidden, heads, bias=True))
            self.new("swa_gate")._lolcats_new = True
        for name, module in projections.items():
            setattr(self, f"{self.kind}_{name}", module)
            for linear in module.modules():
                if isinstance(linear, nn.Linear):
                    linear._lolcats_new = True  # LolcatsGDN2ForCausalLM._init_weights leaves these alone
        if config.key_precond:
            if config.key_precond_rank > self.head_dim:
                raise ValueError("key_precond_rank cannot exceed the head dimension")
            if config.key_precond_rank:
                vectors["precond_logit"] = (heads, config.key_precond_rank)
        for name, size in vectors.items():
            setattr(self, f"{self.kind}_{name}", nn.Parameter(torch.empty(size)))
            # Flag after registering: from_pretrained's empty-weight init (accelerate) re-creates
            # each parameter as Parameter(data, **old.__dict__), which rejects extra attributes.
            self.new(name)._no_weight_decay = True
        self.new_projections, self.new_vectors = tuple(projections), tuple(vectors)
        self.reset_new_parameters()

    def new(self, name: str):
        """A new parameter or projection of the linear branch, by its name without the prefix."""
        return getattr(self, f"{self.kind}_{name}")

    @torch.no_grad()
    def reset_new_parameters(self) -> None:
        """Initialization for the new parameters: projections as in fla (xavier, gain 2^-2.5, zero
        bias, so gates start at 0.5), decay as in gdn2.py / Mamba, mix at mix_init."""
        for name in self.new_projections:
            for linear in self.new(name).modules():
                if isinstance(linear, nn.Linear):
                    nn.init.xavier_uniform_(linear.weight, gain=2 ** -2.5)
                    if linear.bias is not None:
                        nn.init.zeros_(linear.bias)
        if "A_log" in self.new_vectors:
            A_log = self.new("A_log")
            A_log.copy_(torch.empty_like(A_log, dtype=torch.float32).uniform_(1, 16).log())
            dt_bias = self.new("dt_bias")
            dt = torch.exp(torch.rand(dt_bias.shape, device=dt_bias.device)
                           * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp(min=1e-4)
            dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        if "precond_logit" in self.new_vectors:
            alpha = self.config.key_precond_alpha_init
            self.new("precond_logit").fill_(math.log(alpha / (1 - alpha)))
        if "mix" in self.new_vectors:
            self.new("mix").fill_(self.config.mix_init)
        if self.config.swa_gate:  # zero weight, bias swa_gate_init: the same gate for every token at the start
            nn.init.zeros_(self.new("swa_gate").weight)
            nn.init.constant_(self.new("swa_gate").bias, self.config.swa_gate_init)
        if "attn_sink" in self.new_vectors:
            self.new("attn_sink").fill_(self.config.attn_sink_init)
        if self.config.blend_gate:  # zero weight, bias blend_gate_init: the same g for every token at the start
            nn.init.zeros_(self.new("blend_gate").weight)
            nn.init.constant_(self.new("blend_gate").bias, self.config.blend_gate_init)

    def gates(self, hidden_states):
        """The linear branch's gates, from the layer input. g is a log decay (<= 0).

        gdn2: (g, b, w), each [B, T, H, D]   gdn: (g, beta), each [B, T, H]   gla: (g,) [B, T, H, D]
        """
        batch, length, _ = hidden_states.shape
        shape = (batch, length, self.num_heads, self.head_dim)
        if self.kind == "gla":
            g = F.logsigmoid(self.new("gk_proj")(hidden_states).float()) / GLA_GATE_NORMALIZER
            return (g.view(shape),)
        decay = "f_proj" if self.kind == "gdn2" else "a_proj"
        g = -self.new("A_log").float().exp().repeat_interleave(shape[-1] if self.kind == "gdn2" else 1) * F.softplus(
            self.new(decay)(hidden_states).float() + self.new("dt_bias").float())
        b = self.new("b_proj")(hidden_states).sigmoid()
        if self.config.allow_neg_eigval:
            b = 2 * b
        if self.kind == "gdn":
            return g, b
        w = self.new("w_proj")(hidden_states).sigmoid()
        return g.view(shape), b.view(shape), w.view(shape)

    def linear_attention(self, hidden_states, q, k, v, written):
        """The linear branch on [B, T, H, D] (q, k without RoPE); tokens not `written` add nothing to the state."""
        keep = written[:, :, None, None].to(k.dtype)
        gates = self.gates(hidden_states)
        if self.kind == "gla":
            q, k = (x.float().softmax(-1).to(x.dtype) for x in (q, k))  # Liger's GLA feature map
        if self.config.key_precond:
            rank = self.config.key_precond_rank
            alpha = self.new("precond_logit").sigmoid() if rank else k.new_zeros(self.num_heads, 0)
            k = precondition_keys(k, written, alpha, self.config.key_precond_chunk)
        k = k * keep
        unshift = None
        if self.summed:
            # Query t reads S_{t-W}: tokens inside the window reach it only through softmax.
            q, unshift = delayed_read(q, self.window_size)
        q, k, v = (x.contiguous() for x in (q, k, v))
        if self.kind == "gdn2":
            g, b, w = gates
            output = gdn2(q, k, v, g.contiguous(), b.contiguous(), (w * keep).contiguous())
        elif self.kind == "gdn":
            g, beta = gates
            output = gdn(q, k, v, g.contiguous(), (beta * keep[..., 0]).contiguous())
        else:
            output = gla(q, k, v, gates[0].contiguous())
        return unshift(output) if unshift is not None else output

    def forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None,
                output_attentions=False, use_cache=False, cache_position=None, position_embeddings=None, **kwargs):
        batch, length, _ = hidden_states.shape
        if cache_position is not None and int(cache_position[0]) > 0:
            raise NotImplementedError("GDN2HybridAttention has no incremental decoding; run full sequences")

        q = self.q_proj(hidden_states).view(batch, length, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(batch, length, self.num_key_value_heads, self.head_dim)
        if self.config.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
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
        sink = self.new("attn_sink") if self.config.attn_sink else None
        y_window = softmax_attention(q_rope, k_rope, v, attention_mask, allowed, sink)  # [B, H, T, D]

        y_linear = self.linear_attention(hidden_states, *(x.transpose(1, 2) for x in (q, k, v)), written)
        y_linear = y_linear.transpose(1, 2).float()  # [B, H, T, D]

        if self.config.ablate_gdn2:
            y_linear = torch.zeros_like(y_linear)
        if self.config.swa_gate:
            gate = self.new("swa_gate")(hidden_states).float().sigmoid()  # [B, T, H]
            y_window = gate.transpose(1, 2)[..., None] * y_window
        if self.summed:
            y_pred = y_window + y_linear
        elif self.config.blend_gate:
            gate = self.new("blend_gate")(hidden_states).float().sigmoid().transpose(1, 2)[..., None]  # [B, H, T, 1]
            y_pred = gate * y_linear + (1 - gate) * y_window
        else:
            mix = self.new("mix").float().sigmoid()[None, :, None, None]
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


class KeepNewInit:
    """Llama's _init_weights for everything except the new parameters, which keep their own
    initialization. Both the inner model and the LM need it: each runs post_init, and
    transformers marks modules initialized after the first pass."""

    def _init_weights(self, module):
        if isinstance(module, GDN2HybridAttention):
            module.reset_new_parameters()
            return
        if getattr(module, "_lolcats_new", False):
            return
        super()._init_weights(module)


class LolcatsGDN2Model(KeepNewInit, LlamaModel):
    config_class = LolcatsGDN2Config

    def __init__(self, config: LolcatsGDN2Config):
        super().__init__(config)
        self.layers = nn.ModuleList(LolcatsGDN2DecoderLayer(config, index) for index in range(config.num_hidden_layers))
        self.post_init()


class LolcatsGDN2ForCausalLM(KeepNewInit, LlamaForCausalLM):
    config_class = LolcatsGDN2Config
    _no_split_modules = ["LolcatsGDN2DecoderLayer"]

    def __init__(self, config: LolcatsGDN2Config):
        super().__init__(config)
        self.model = LolcatsGDN2Model(config)
        self.post_init()

    def reset_new_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, GDN2HybridAttention):
                module.reset_new_parameters()
