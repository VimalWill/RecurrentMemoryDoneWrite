"""Causal key centering and the top-r key transform for linear-attention memories.

Centering. Each key is L2-normalized, then the mean of the *earlier* normalized
keys in the same sequence and head is subtracted:

    k_hat_t = k_t / ||k_t||,    k_bar_t = k_hat_t - mean(k_hat_1 .. k_hat_{t-1})

The first token has no history and is left unchanged. Only past tokens are used,
so the operation is causal. Gradients flow through the running mean.

Top-r transform, on top of centering:

    k_tilde_t = U_r D U_r^T k_bar_t + (I - U_r U_r^T) k_bar_t

U_r holds the top-r eigenvectors of sum_s k_bar_s k_bar_s^T over every token
*before* the current chunk, per example and head. It is held fixed within a
chunk (so the memory stays chunk-parallel) and gets no gradient. In the first
chunk there is no history, U_r is zero and k_tilde = k_bar. Direction i of D
is the i-th largest eigenvector.

    center   D = I            (k_tilde = k_bar)
    remove   D = 0
    shrink   D = (1/x) I
    damp     D = diag(x^tanh(theta)), theta learned per head and direction,
             initialized at 0 so D starts at I; bounded in [1/x, x]
    suppress D = I - diag(sigmoid(theta)), the paper's Eq. 6 with alpha in [0, 1]^r:
             learned suppression only, starting at alpha = alpha0 (default 0.02, near
             centering; 0.5 starts at shrink, where sigmoid's gradient is largest)

Every kernel L2-normalizes the key again (diag_kdn's caller does it here), so
only the direction of k_tilde reaches the memory, the same way in every arm.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

TOP_R_MODES = ("remove", "shrink", "damp", "suppress")
# Default start of the learned suppression alpha = sigmoid(theta): close to 0, i.e. close to plain centering.
SUPPRESS_INIT_ALPHA = 0.02


def center_keys(k: torch.Tensor) -> torch.Tensor:
    """k: [B, T, H, D]. Returns centered keys with k's dtype."""
    return _center(k).to(k.dtype)


def _center(k: torch.Tensor) -> torch.Tensor:
    if k.ndim != 4:
        raise ValueError(f"center_keys expects [B,T,H,D], got {tuple(k.shape)}")
    unit = F.normalize(k.float(), dim=-1)
    previous_sum = unit.cumsum(dim=1) - unit
    count = torch.arange(k.shape[1], device=k.device, dtype=unit.dtype).clamp_min(1)
    mean = previous_sum / count[None, :, None, None]
    return unit - mean


# Top-r eigenvectors by block subspace iteration with a Rayleigh-Ritz step. Exact
# eigh on a batch of head_dim x head_dim matrices runs one matrix at a time on CUDA
# (about 400x slower than the memory kernel at training size); this uses only
# batched matmuls, a CholeskyQR of a [D, rank + OVERSAMPLE] block and a small eigh.
# Each chunk starts from the previous chunk's subspace, whose history differs by
# one chunk of keys. Test: Expr/test_top_r.py compares it with exact eigh.
OVERSAMPLE = 12
ITERS_FIRST = 24
ITERS_NEXT = 6


def _orthonormalize(q: torch.Tensor) -> torch.Tensor:
    """Orthonormal basis of q's columns [..., D, k] by CholeskyQR2 in float64.

    Batched torch.linalg.qr also runs one matrix at a time on CUDA (about 50 ms
    for 2048 blocks); Cholesky and triangular solves of k x k blocks are batched.
    """
    q = q.double()
    q = q / q.norm(dim=-2, keepdim=True).clamp_min(1e-300)
    eye = torch.eye(q.shape[-1], device=q.device, dtype=q.dtype)
    for _ in range(2):
        gram = q.mT @ q
        jitter = gram.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None] * 1e-12
        lower, _ = torch.linalg.cholesky_ex(gram + jitter * eye)
        q = torch.linalg.solve_triangular(lower, q.mT, upper=False).mT
    return q.float()


def _top_eigvecs(moment: torch.Tensor, rank: int, start: torch.Tensor, iters: int):
    """moment [..., D, D] PSD, start [..., D, k]. Returns (vectors [..., D, rank] largest first,
    values [..., rank], subspace [..., D, k] for the next warm start)."""
    q = _orthonormalize(start)
    for _ in range(iters):
        q = _orthonormalize(moment @ q)
    values, vectors = torch.linalg.eigh(q.mT @ moment @ q)  # k x k, batched on CUDA for k <= 32
    ritz = q @ vectors.flip(-1)  # largest first
    return ritz[..., :rank], values.flip(-1)[..., :rank], ritz


@torch.no_grad()
def past_chunk_basis(keys: torch.Tensor, rank: int, chunk: int, exact: bool = False) -> torch.Tensor:
    """keys [B, T, H, D] float. Returns U [B, N, H, D, rank], N = ceil(T / chunk).

    U[:, n] are the top-rank eigenvectors (largest first) of the summed outer
    products of the keys in chunks 0..n-1. Chunk 0 and unsupported directions
    (eigenvalue below 1e-6 of the largest) get zero columns, so they are left
    unchanged by the transform. exact=True uses torch.linalg.eigh (slow; for tests).
    """
    batch, length, heads, dim = keys.shape
    chunks = math.ceil(length / chunk)
    padded = F.pad(keys.float(), (0, 0, 0, 0, 0, chunks * chunk - length))
    x = padded.view(batch, chunks, chunk, heads, dim)
    basis = keys.new_zeros(batch, chunks, heads, dim, rank, dtype=torch.float32)
    if chunks == 1:
        return basis
    moment = torch.einsum("bnchd,bnche->bnhde", x[:, :-1], x[:, :-1]).cumsum(1)  # history of chunks 1..N-1
    if exact:
        values, vectors = torch.linalg.eigh(moment)
        top_values, top = values[..., -rank:].flip(-1), vectors[..., -rank:].flip(-1)
        largest = values[..., -1:]
    else:
        width = min(rank + OVERSAMPLE, dim)
        # Fixed start (own generator: the global RNG stream is not touched).
        generator = torch.Generator(device=keys.device).manual_seed(0)
        subspace = torch.randn(dim, width, generator=generator, device=keys.device).expand(batch, heads, dim, width)
        tops, values_list = [], []
        for n in range(chunks - 1):
            top, top_values, subspace = _top_eigvecs(moment[:, n], rank, subspace,
                                                     ITERS_FIRST if n == 0 else ITERS_NEXT)
            tops.append(top)
            values_list.append(top_values)
        top, top_values = torch.stack(tops, 1), torch.stack(values_list, 1)
        largest = top_values[..., :1]
    supported = top_values > largest.clamp_min(1e-12) * 1e-6
    basis[:, 1:] = top * supported.unsqueeze(-2)
    return basis


class KeyTransform(nn.Module):
    """Centering, optionally followed by the top-r transform. Input and output [B, T, H, D]."""

    def __init__(self, num_heads: int, head_dim: int, mode: str | None = None,
                 rank: int = 4, x: float = 2.0, chunk: int = 64,
                 alpha0: float = SUPPRESS_INIT_ALPHA) -> None:
        super().__init__()
        if mode is not None and mode not in TOP_R_MODES:
            raise ValueError(f"top-r mode must be one of {TOP_R_MODES} or None, got {mode!r}")
        if mode is not None:
            if not 1 <= rank <= head_dim:
                raise ValueError(f"top-r rank must be in [1, {head_dim}], got {rank}")
            if not (math.isfinite(x) and x > 1):
                raise ValueError(f"top-r bound x must be > 1, got {x}")
            if chunk < 1:
                raise ValueError(f"top-r chunk must be positive, got {chunk}")
            if not 0 < alpha0 < 1:
                raise ValueError(f"suppress alpha0 must be in (0, 1), got {alpha0}")
        self.mode, self.rank, self.x, self.chunk = mode, rank, float(x), chunk
        if mode == "damp":
            self.damp_theta = nn.Parameter(torch.zeros(num_heads, rank))
            self.damp_theta._no_weight_decay = True  # decay would pull D towards I
        if mode == "suppress":
            # Eq. 6 of the paper: k_tilde = (I - U_r diag(alpha) U_r^T) k_bar, alpha in [0, 1]^r,
            # i.e. D = I - diag(alpha) in [0, 1]: suppression only, never amplification.
            init = math.log(alpha0 / (1 - alpha0))
            self.suppress_theta = nn.Parameter(torch.full((num_heads, rank), init))
            self.suppress_theta._no_weight_decay = True

    def diagonal(self) -> torch.Tensor | float | None:
        """D's diagonal: [H, rank] for damp, a float for remove/shrink, None for centering."""
        if self.mode is None:
            return None
        if self.mode == "remove":
            return 0.0
        if self.mode == "shrink":
            return 1.0 / self.x
        if self.mode == "suppress":
            return 1.0 - torch.sigmoid(self.suppress_theta.float())
        return self.x ** torch.tanh(self.damp_theta.float())

    def forward(self, k: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=k.device.type, enabled=False):
            centered = _center(k)
            if self.mode is None:
                return centered.to(k.dtype).contiguous()
            batch, length, heads, dim = centered.shape
            basis = past_chunk_basis(centered.detach(), self.rank, self.chunk)  # [B, N, H, D, r]
            chunks = basis.shape[1]
            pad = chunks * self.chunk - length
            x = F.pad(centered, (0, 0, 0, 0, 0, pad)).view(batch, chunks, self.chunk, heads, dim)
            coefficients = torch.einsum("bnchd,bnhdr->bnchr", x, basis)
            scale = self.diagonal() - 1.0  # D - I, broadcast over [B, N, C, H, r]
            x = x + torch.einsum("bnchr,bnhdr->bnchd", coefficients * scale, basis)
            out = x.reshape(batch, chunks * self.chunk, heads, dim)[:, :length]
        return out.to(k.dtype).contiguous()

    def extra_repr(self) -> str:
        return f"mode={self.mode}, rank={self.rank}, x={self.x}, chunk={self.chunk}"


def build_key_transform(num_heads: int, head_dim: int, center_keys: bool = False,
                        top_r_mode: str | None = None, top_r_rank: int = 4,
                        top_r_x: float = 2.0, top_r_chunk: int = 64,
                        top_r_alpha0: float = SUPPRESS_INIT_ALPHA) -> KeyTransform | None:
    """None without centering. The top-r arms are defined on top of centering only."""
    if top_r_mode is not None and not center_keys:
        raise ValueError("top_r_mode requires center_keys=True")
    if not center_keys:
        return None
    return KeyTransform(num_heads, head_dim, top_r_mode, top_r_rank, top_r_x, top_r_chunk, top_r_alpha0)


__all__ = ("TOP_R_MODES", "KeyTransform", "build_key_transform", "center_keys", "past_chunk_basis")
