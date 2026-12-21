"""Llama/Qwen3 with LoLCATs-style hybrid attention: sliding-window softmax (SWA, last W = 64
tokens, with RoPE) plus a linear memory on the same q/k/v without RoPE.

Memory (linear_attn), q and k L2-normalized:
  gdn2  S_t = Diag(exp g_t) S_{t-1};  S_t += k_t (w_t * v_t - S_t^T (b_t * k_t))^T;  o_t = S_t^T q_t / sqrt(d)
  gdn   GDN-2 with g, b = w = beta one scalar per head (fla's chunk_gated_delta_rule)
  gla   S_t = Diag(a_t) S_{t-1} + k_t v_t^T, softmax feature map on q, k (Liger's GLA)

Layouts:
  default     y = m * SWA + (1 - m) * mem,  m = sigmoid(learned logit per head)
  use_sinks   y = softmax over {first s tokens, last W} + read of S_{s : t-W}  (arXiv 2607.07706, Eq. 14)
  swa_gate    y = sigmoid(W x + c) * SWA + read of S_{: t-W}
  blend_gate  y = g * read of S_{: t} + (1 - g) * SWA,  g = sigmoid(W x + c) per head
  attn_sink   adds a learned logit per head to the SWA denominator (any layout)
  key_precond memory keys k_hat ∝ (I - U_r diag(alpha) U_r^T)(k - k*): k* the causal mean of
              earlier keys, U_r the top-r covariance eigenvectors of earlier chunks (detached)

New parameters are named "<linear_attn>_*" and train in stage 1 (attention transfer): with
output_attentions=True each layer returns (y_softmax, y_hybrid) and passes the teacher's
y_softmax forward. ablate_sinks / ablate_gdn2 are eval-only flags. Written for transformers
4.46; full sequences only (no incremental decoding).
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
GLA_GATE_RANK = 16
GLA_GATE_NORMALIZER = 16
TOP_EIGEN_ITERATIONS = 16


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
        self.linear_attn = linear_attn
        self.window_size = window_size
        self.use_sinks = use_sinks
        self.sink_size = sink_size
        self.gate_rank = gate_rank  # rank of the gate projections; None means head_dim
        self.mix_init = mix_init  # initial softmax-window share logit; 0 gives 0.5
        self.allow_neg_eigval = allow_neg_eigval
        self.ablate_sinks = ablate_sinks
        self.ablate_gdn2 = ablate_gdn2
        self.qk_norm = qk_norm
        if key_precond and linear_attn == "gla":
            raise ValueError("key_precond is for the delta-rule branches (gdn2, gdn), not gla")
        if key_precond_rank < 0 or key_precond_chunk < 1 or not 0 < key_precond_alpha_init < 1:
            raise ValueError("key_precond needs rank >= 0, chunk >= 1 and 0 < alpha_init < 1")
        self.swa_gate = swa_gate
        self.swa_gate_init = swa_gate_init
        if blend_gate and (use_sinks or swa_gate):
            raise ValueError("blend_gate replaces the mix; use_sinks and swa_gate add the branches instead")
        self.attn_sink = attn_sink
        self.attn_sink_init = attn_sink_init
        self.blend_gate = blend_gate
        self.blend_gate_init = blend_gate_init
        self.key_precond = key_precond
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


def orthonormal_basis(covariance, start, iterations: int):
    """Orthonormal basis [M, K, p] after `iterations` + 1 orthonormalized products of covariance
    [M, K, K] with start [K, p]. Orthonormalization is batched Gram-Schmidt, each column
    projected twice (one fp32 pass loses orthogonality); torch.linalg.qr is not batched on the
    GPU. Matmuls and elementwise ops only, so it can be captured as a CUDA graph."""
    basis = covariance @ start
    for step in range(iterations + 1):
        if step:
            basis = covariance @ basis
        columns = []
        for column in basis.unbind(-1):
            column = column[..., None]
            column = column / column.norm(dim=-2, keepdim=True).clamp(min=1e-30)
            if columns:
                previous = torch.cat(columns, -1)
                for _ in range(2):
                    column = column - previous @ (previous.mT @ column)
                    column = column / column.norm(dim=-2, keepdim=True).clamp(min=1e-30)
            columns.append(column)
        basis = torch.cat(columns, -1)
    return basis


def subspace_iteration(covariance, start, iterations: int, basis_fn=orthonormal_basis):
    """Eigenvalues [M, p] (ascending) and Ritz vectors [M, K, p] of covariance [M, K, K] in the
    span of basis_fn(covariance, start, iterations): eigh of the small projected matrix."""
    basis = basis_fn(covariance, start, iterations)
    projected = basis.mT @ covariance @ basis
    values, vectors = torch.linalg.eigh((projected + projected.mT) / 2)
    return values, basis @ vectors


# Eager, the iteration is ~2000 tiny kernels per call, so launches dominate. Compiled once per
# (K, p, iterations); the batch size M is dynamic, so sequence lengths do not recompile.
# reduce-overhead also replays the compiled kernels as a CUDA graph (one recording per distinct
# M). eigh cannot be captured (cuSOLVER checks its result on the host: "operation not permitted
# when stream is capturing"), so only the iteration is compiled and the small eigh runs eagerly.
# The graph's output lives in its memory pool until the next call; subspace_iteration uses it
# right away (basis @ vectors is a new tensor), before the next layer calls this again.
compiled_orthonormal_basis = torch.compile(orthonormal_basis, dynamic=True, mode="reduce-overhead")


def compiled_subspace_iteration(covariance, start, iterations: int):
    return subspace_iteration(covariance, start, iterations, compiled_orthonormal_basis)


def top_eigenvectors(covariance, rank: int, iterations: int = TOP_EIGEN_ITERATIONS):
    """The `rank` largest eigenvalues [..., rank] (descending) and eigenvectors [..., K, rank] of
    symmetric positive semidefinite matrices [..., K, K].

    torch 2.7 batches eigh on the GPU only up to 32 x 32 and solves larger matrices one call at
    a time (480 per layer for 1024 tokens of Llama-3.1-8B). Larger ones therefore use subspace
    iteration on 2 * rank directions from a fixed start, then eigh of the small projected matrix,
    compiled on CUDA."""
    dim, width = covariance.shape[-1], 2 * rank
    if dim <= 32 or width > 32:
        values, vectors = torch.linalg.eigh(covariance)
    else:
        generator = torch.Generator(device=covariance.device).manual_seed(0)
        start = torch.randn(dim, width, device=covariance.device, dtype=covariance.dtype, generator=generator)
        flat = covariance.reshape(-1, dim, dim)
        compiled = covariance.is_cuda and flat.shape[0] > 1  # sizes 0 and 1 would each recompile
        values, vectors = (compiled_subspace_iteration if compiled else subspace_iteration)(flat, start, iterations)
        values = values.view(*covariance.shape[:-2], width)
        vectors = vectors.view(*covariance.shape[:-2], dim, width)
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
    before = written.long().cumsum(1) - written.long()
    token_chunk = before // chunk
    chunks = -(-length // chunk)
    order = torch.sort((~written).to(torch.uint8), dim=1, stable=True).indices
    member = written.gather(1, order).to(keys.dtype)
    compact = keys.gather(1, order[:, :, None, None].expand_as(keys)) * member[:, :, None, None]
    padding = chunks * chunk - length
    compact = F.pad(compact, (0, 0, 0, 0, 0, padding)).view(batch, chunks, chunk, heads, dim)
    count = F.pad(member, (0, padding)).view(batch, chunks, chunk).sum(2)
    first = compact.sum(2)
    second = torch.einsum("bnchk,bnchl->bnhkl", compact, compact)
    # statistics of chunks 0..c-1, for chunks c = 1..N-1 (chunk 0 has none)
    count, first, second = (x.cumsum(1)[:, :-1] for x in (count, first, second))
    n = count[:, :, None, None].clamp(min=1)
    mean = first / n
    covariance = second / n[..., None] - mean[..., :, None] * mean[..., None, :]
    values, vectors = top_eigenvectors(covariance, rank)
    supported = (values > values[..., :1].clamp(min=1e-12) * 1e-6) & (count[:, :, None, None] >= 2)
    basis = vectors * supported[..., None, :]
    basis = F.pad(basis, (0, 0, 0, 0, 0, 0, 1, 0))  # dim 1 (chunks): zero basis for chunk 0
    return basis[torch.arange(batch, device=keys.device)[:, None], token_chunk]


def precondition_keys(k, written, alpha, chunk: int):
    """k_hat ∝ (I - U diag(alpha) U^T)(unit(k) - k*), k [B, T, H, K], alpha [H, r] in (0, 1).

    k* is the mean of the earlier written unit keys (with gradients); U comes from
    causal_key_basis (detached). Keys of tokens that are not written are returned as is.
    On CUDA the forward pass is one Triton kernel (fused_kernel.py)."""
    if k.is_cuda and alpha.shape[-1]:
        from .fused_kernel import precondition_keys_fused, supported
        if supported(k, alpha.shape[-1]):
            return precondition_keys_fused(k, written, alpha, chunk)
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

        self.q_proj = nn.Linear(self.hidden_size, width, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(width, self.hidden_size, bias=config.attention_bias)
        self.rotary_emb = LlamaRotaryEmbedding(config=config)
        if config.qk_norm:
            self.q_norm = LlamaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm = LlamaRMSNorm(self.head_dim, eps=config.rms_norm_eps)

        self.kind = config.linear_attn
        heads, hidden = self.num_heads, self.hidden_size

        def low_rank(width_out, rank_, bias):
            return nn.Sequential(nn.Linear(hidden, rank_, bias=False), nn.Linear(rank_, width_out, bias=bias))

        if self.kind == "gdn2":
            projections = {"f_proj": low_rank(width, rank, False), "b_proj": low_rank(width, rank, True),
                           "w_proj": low_rank(width, rank, True)}
            vectors = {"A_log": heads, "dt_bias": width}
        elif self.kind == "gdn":
            projections = {"a_proj": nn.Linear(hidden, heads, bias=False), "b_proj": nn.Linear(hidden, heads, bias=False)}
            vectors = {"A_log": heads, "dt_bias": heads}
        else:
            projections = {"gk_proj": low_rank(width, GLA_GATE_RANK, True)}
            vectors = {}
        self.summed = config.use_sinks or config.swa_gate
        if not self.summed and not config.blend_gate:
            vectors["mix"] = heads
        if config.attn_sink:
            vectors["attn_sink"] = heads
        if config.blend_gate:
            setattr(self, f"{self.kind}_blend_gate", nn.Linear(hidden, heads, bias=True))
            self.new("blend_gate")._lolcats_new = True
        if config.swa_gate:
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
        if self.config.swa_gate:
            nn.init.zeros_(self.new("swa_gate").weight)
            nn.init.constant_(self.new("swa_gate").bias, self.config.swa_gate_init)
        if "attn_sink" in self.new_vectors:
            self.new("attn_sink").fill_(self.config.attn_sink_init)
        if self.config.blend_gate:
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
        k, v = (repeat_kv(x.transpose(1, 2), self.num_key_value_groups) for x in (k, v))
        q = q.transpose(1, 2)

        if position_embeddings is None:
            if position_ids is None:
                position_ids = torch.arange(length, device=hidden_states.device)[None]
            position_embeddings = self.rotary_emb(v, position_ids)
        cos, sin = position_embeddings
        q_rope, k_rope = apply_rotary_pos_emb(q, k, cos, sin)

        # Padding (from the additive mask's last row) must not be written to the state.
        real = real_tokens(attention_mask, batch, length, hidden_states.device)
        allowed = window_mask(length, self.window_size, hidden_states.device)
        written = real
        if self.config.use_sinks and not self.config.ablate_sinks:
            sinks = sink_tokens(real, self.config.sink_size)
            allowed = allowed[None, None] | (sinks[:, None, None, :] & allowed.new_ones(length, length).tril())
            written = real & ~sinks  # sinks reach the output only through softmax
        sink = self.new("attn_sink") if self.config.attn_sink else None
        y_window = softmax_attention(q_rope, k_rope, v, attention_mask, allowed, sink)

        y_linear = self.linear_attention(hidden_states, *(x.transpose(1, 2) for x in (q, k, v)), written)
        y_linear = y_linear.transpose(1, 2).float()

        if self.config.ablate_gdn2:
            y_linear = torch.zeros_like(y_linear)
        if self.config.swa_gate:
            swa_gate = self.new("swa_gate")  # fp32 when trained in stage 2, else the model's dtype
            gate = swa_gate(hidden_states.to(swa_gate.weight.dtype)).float().sigmoid()
            y_window = gate.transpose(1, 2)[..., None] * y_window
        if self.summed:
            y_pred = y_window + y_linear
        elif self.config.blend_gate:
            gate = self.new("blend_gate")(hidden_states).float().sigmoid().transpose(1, 2)[..., None]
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
