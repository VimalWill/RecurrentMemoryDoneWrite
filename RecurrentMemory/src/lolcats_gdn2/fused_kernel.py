"""Key preconditioning (modeling.precondition_keys) as one Triton kernel, tuned for GH200 (Hopper).

    k_hat = l2norm((I - U diag(alpha) U^T)(unit(k) - k*))   for written tokens, k otherwise

One program per (batch, head, chunk) does everything for that chunk's tokens: it streams the
earlier keys to build the chunk's history moments (tensor-core dots), forms the centered
covariance, finds its top-r eigenvectors (subspace iteration on ACTIVE = 8 of a W = 16 column
tile with batched Gram-Schmidt, then a Jacobi eigensolve for the Rayleigh-Ritz step, all in registers),
and writes the corrected keys and the chunk's basis. Programs are independent, so the grid
B * H * N fills the 132 SMs; the heaviest (latest) chunks launch first.

The backward pass recomputes the differentiable part in PyTorch from the saved basis (U is
detached, so no eigensolve is needed there).
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

WIDTH = 16  # tile width of the subspace basis: the smallest tl.dot size
ITERATIONS = 16
# Tuning knobs, read at call time (Expr/profile_precond.py sweeps them). The defaults were picked by
# Expr/results/precond_variants (GH200, Llama-3.1-8B shapes, rank 4): forward 5.13 -> 1.58 ms with the
# max error against exact float64 eigh 7.0e-7 -> 1.4e-6. The first settings were 16 / 8 / ieee / ieee.
# Plain tf32 is only 0.3 ms faster still, with 2.9e-3 error: don't use it.
ACTIVE = 8  # basis columns actually iterated (2 * rank <= ACTIVE <= WIDTH; the rest stay zero).
            # Gram-Schmidt costs ~ACTIVE and Jacobi ~ACTIVE^2 serial steps per sweep.
SWEEPS = 4  # cyclic Jacobi sweeps on the Rayleigh-Ritz matrix
PRECISION = "tf32x3"  # tl.dot input precision in the eigensolver (iteration, Rayleigh-Ritz): ieee, tf32x3, tf32
MOMENT_PRECISION = "tf32x3"  # ... for the history moments and the projection of the keys
BLOCK_T = 32


@triton.jit
def _orthonormalize(z, W: tl.constexpr, A: tl.constexpr):
    """Columns 0..A-1 of z [K, W] made orthonormal by Gram-Schmidt, each column projected twice;
    columns A..W-1 come back zero."""
    cols = tl.arange(0, W)[None, :]
    q = tl.zeros_like(z)
    for j in tl.static_range(A):
        v = tl.sum(tl.where(cols == j, z, 0.0), axis=1)
        v = v / tl.maximum(tl.sqrt(tl.sum(v * v, axis=0)), 1e-30)
        for _ in tl.static_range(2):
            v = v - tl.sum(q * tl.sum(q * v[:, None], axis=0)[None, :], axis=1)
            v = v / tl.maximum(tl.sqrt(tl.sum(v * v, axis=0)), 1e-30)
        q = tl.where(cols == j, v[:, None], q)
    return q


@triton.jit
def _rotate_columns(a, p, q, cs, sn, cols):
    column_p = tl.sum(tl.where(cols == p, a, 0.0), axis=1)
    column_q = tl.sum(tl.where(cols == q, a, 0.0), axis=1)
    a = tl.where(cols == p, (cs * column_p - sn * column_q)[:, None], a)
    return tl.where(cols == q, (sn * column_p + cs * column_q)[:, None], a)


@triton.jit
def _jacobi(a, W: tl.constexpr, A: tl.constexpr, SWEEPS: tl.constexpr):
    """Eigenvalues (diagonal) and eigenvectors (columns of v) of symmetric a [W, W] whose rows and
    columns A..W-1 are zero: only the leading A x A block is rotated."""
    rows = tl.arange(0, W)[:, None]
    cols = tl.arange(0, W)[None, :]
    v = tl.where(rows == cols, 1.0, 0.0)
    for _ in range(SWEEPS):
        for p in range(A - 1):
            for q in range(p + 1, A):
                app = tl.sum(tl.sum(tl.where((rows == p) & (cols == p), a, 0.0), axis=1), axis=0)
                aqq = tl.sum(tl.sum(tl.where((rows == q) & (cols == q), a, 0.0), axis=1), axis=0)
                apq = tl.sum(tl.sum(tl.where((rows == p) & (cols == q), a, 0.0), axis=1), axis=0)
                d = 0.5 * (aqq - app)
                den = tl.abs(d) + tl.sqrt(d * d + apq * apq)
                t = tl.where(den > 0, tl.where(d >= 0, 1.0, -1.0) * apq / den, 0.0)
                cs = 1.0 / tl.sqrt(1.0 + t * t)
                sn = t * cs
                a = _rotate_columns(a, p, q, cs, sn, cols)
                a = tl.trans(_rotate_columns(tl.trans(a), p, q, cs, sn, cols))
                v = _rotate_columns(v, p, q, cs, sn, cols)
    return tl.sum(tl.where(rows == cols, a, 0.0), axis=0), v


@triton.jit
def _precondition_kernel(
    k_ptr, written_ptr, alpha_ptr, start_ptr, out_ptr, basis_ptr,
    T, H, N, C,
    s_kb, s_kt, s_kh, s_kd,
    s_wb, s_wt,
    s_ob, s_ot, s_oh, s_od,
    K: tl.constexpr, R: tl.constexpr, W: tl.constexpr, BT: tl.constexpr,
    ITERATIONS: tl.constexpr, SWEEPS: tl.constexpr, PRECISION: tl.constexpr,
    A: tl.constexpr, MOMENT_PRECISION: tl.constexpr,
):
    pid = tl.program_id(0)
    heads = tl.num_programs(0) // N
    c = N - 1 - pid // heads  # latest chunks (longest history) first
    b = (pid % heads) // H
    h = pid % H
    lo = c * C  # this chunk's written tokens have ranks [lo, lo + C)
    hi = lo + C

    d_idx = tl.arange(0, K)
    t_idx = tl.arange(0, BT)
    w_idx = tl.arange(0, W)
    k_base = k_ptr + b * s_kb + h * s_kh
    w_base = written_ptr + b * s_wb

    # History moments: written unit keys with rank < lo.
    first = tl.zeros([K], tl.float32)
    second = tl.zeros([K, K], tl.float32)
    count = tl.full([], 0, tl.int32)
    pos = tl.full([], 0, tl.int32)
    block_pos = pos
    block_count = count
    while (count < lo) & (pos < T):
        block_pos = pos
        block_count = count
        t = pos + t_idx
        inside = t < T
        written = tl.load(w_base + t * s_wt, mask=inside, other=0).to(tl.int32)
        before = count + tl.cumsum(written, axis=0) - written
        x = tl.load(k_base + t[:, None] * s_kt + d_idx[None, :] * s_kd, mask=inside[:, None], other=0.0)
        x = x.to(tl.float32)
        unit = x * tl.rsqrt(tl.sum(x * x, axis=1) + 1e-6)[:, None]
        unit = tl.where(((written == 1) & (before < lo))[:, None], unit, 0.0)
        first += tl.sum(unit, axis=0)
        second += tl.dot(tl.trans(unit), unit, input_precision=MOMENT_PRECISION)
        count += tl.sum(written, axis=0)
        pos += BT
    history = tl.minimum(count, lo)
    n = tl.maximum(history, 1).to(tl.float32)
    mean = first / n
    covariance = second / n - mean[:, None] * mean[None, :]

    # Top-R eigenvectors: subspace iteration, then Rayleigh-Ritz with a Jacobi eigensolve.
    basis = tl.load(start_ptr + d_idx[:, None] * W + w_idx[None, :])
    basis = tl.where(w_idx[None, :] < A, basis, 0.0)
    for _ in range(ITERATIONS + 1):
        basis = _orthonormalize(tl.dot(covariance, basis, input_precision=PRECISION), W, A)
    projected = tl.dot(tl.trans(basis), tl.dot(covariance, basis, input_precision=PRECISION),
                       input_precision=PRECISION)
    values, vectors = _jacobi(0.5 * (projected + tl.trans(projected)), W, A, SWEEPS)

    top = tl.zeros([K, W], tl.float32)  # U in columns 0..R-1, zero elsewhere
    alpha = tl.zeros([W], tl.float32)
    remaining = tl.where(w_idx < A, values, -float("inf"))  # the zero columns are not candidates
    largest = tl.max(remaining, axis=0)
    basis_out = basis_ptr + ((b * N + c) * H + h) * K * R
    for i in tl.static_range(R):
        j = tl.argmax(remaining, axis=0)
        value = tl.max(remaining, axis=0)
        remaining = tl.where(w_idx == j, -float("inf"), remaining)
        ritz = tl.sum(basis * tl.sum(tl.where(w_idx[None, :] == j, vectors, 0.0), axis=1)[None, :], axis=1)
        supported = (value > tl.maximum(largest, 1e-12) * 1e-6) & (history >= 2)
        ritz = tl.where(supported, ritz, 0.0)
        tl.store(basis_out + d_idx * R + i, ritz)
        top = tl.where(w_idx[None, :] == i, ritz[:, None], top)
        alpha = tl.where(w_idx == i, tl.load(alpha_ptr + h * R + i), alpha)

    # This chunk's tokens: written ranks in [lo, hi), and unwritten tokens with lo <= before < hi.
    pos = block_pos
    count = block_count
    running = tl.zeros([K], tl.float32)  # written unit keys with rank >= lo seen so far
    out_base = out_ptr + b * s_ob + h * s_oh
    while (count < hi) & (pos < T):
        t = pos + t_idx
        inside = t < T
        written = tl.load(w_base + t * s_wt, mask=inside, other=0).to(tl.int32)
        before = count + tl.cumsum(written, axis=0) - written
        mine = (written == 1) & (before >= lo) & (before < hi)
        x = tl.load(k_base + t[:, None] * s_kt + d_idx[None, :] * s_kd, mask=inside[:, None], other=0.0)
        xf = x.to(tl.float32)
        unit = xf * tl.rsqrt(tl.sum(xf * xf, axis=1) + 1e-6)[:, None]
        contribution = tl.where(((written == 1) & (before >= lo))[:, None], unit, 0.0)
        earlier = first[None, :] + running[None, :] + tl.cumsum(contribution, axis=0) - contribution
        centered = unit - earlier / tl.maximum(before, 1).to(tl.float32)[:, None]
        coefficients = tl.dot(centered, top, input_precision=MOMENT_PRECISION) * alpha[None, :]
        centered = centered - tl.dot(coefficients, tl.trans(top), input_precision=MOMENT_PRECISION)
        corrected = centered * tl.rsqrt(tl.sum(centered * centered, axis=1) + 1e-6)[:, None]
        copy = (written == 0) & (before >= lo) & (before < hi)
        result = tl.where(mine[:, None], corrected, xf).to(out_ptr.dtype.element_ty)
        tl.store(out_base + t[:, None] * s_ot + d_idx[None, :] * s_od, result,
                 mask=(inside & (mine | copy))[:, None])
        running += tl.sum(contribution, axis=0)
        count += tl.sum(written, axis=0)
        pos += BT


_starts: dict = {}


def _start(dim: int, device) -> torch.Tensor:
    key = (dim, str(device))
    if key not in _starts:
        generator = torch.Generator(device=device).manual_seed(0)
        _starts[key] = torch.randn(dim, WIDTH, device=device, generator=generator)
    return _starts[key]


def supported(k: torch.Tensor, rank: int) -> bool:
    dim = k.shape[-1]
    return 16 <= dim <= 128 and dim & (dim - 1) == 0 and 1 <= rank and 2 * rank <= min(ACTIVE, WIDTH)


def precondition_forward(k, written, alpha, chunk: int, precision: str | None = None):
    """(k_hat [B, T, H, K] in k's dtype, basis [B, N, H, K, R] fp32) for k [B, T, H, K]."""
    batch, length, heads, dim = k.shape
    rank = alpha.shape[-1]
    if not supported(k, rank):
        raise ValueError(f"fused preconditioning needs a power-of-2 head dim in [16, 128] and 1 <= rank <= "
                         f"{min(ACTIVE, WIDTH) // 2}, got {dim} and {rank}")
    chunks = math.ceil(length / chunk)
    out = torch.empty(batch, length, heads, dim, device=k.device, dtype=k.dtype)
    basis = torch.empty(batch, chunks, heads, dim, rank, device=k.device, dtype=torch.float32)
    flags = written.to(torch.int8).contiguous()
    alpha = alpha.detach().float().contiguous()
    _precondition_kernel[(batch * heads * chunks,)](
        k, flags, alpha, _start(dim, k.device), out, basis,
        length, heads, chunks, chunk,
        *k.stride(), *flags.stride(), *out.stride(),
        K=dim, R=rank, W=WIDTH, BT=BLOCK_T, ITERATIONS=ITERATIONS, SWEEPS=SWEEPS,
        PRECISION=precision or PRECISION, A=ACTIVE, MOMENT_PRECISION=precision or MOMENT_PRECISION,
        num_warps=8 if dim == 128 else 4, num_stages=1,
    )
    return out, basis


def _l2norm(x):
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + 1e-6)


def precondition_with_basis(k, written, alpha, basis, chunk: int):
    """The differentiable part of precondition_keys, with the per-chunk basis given."""
    unit = _l2norm(k.float())
    member = written[:, :, None, None].to(unit.dtype)
    before = written.long().cumsum(1) - written.long()
    previous = (unit * member).cumsum(1) - unit * member
    centered = unit - previous / before.clamp(min=1)[:, :, None, None]
    per_token = basis[torch.arange(k.shape[0], device=k.device)[:, None], before // chunk]  # [B, T, H, K, R]
    coefficients = torch.einsum("bthkr,bthk->bthr", per_token, centered) * alpha.float()
    centered = centered - torch.einsum("bthkr,bthr->bthk", per_token, coefficients)
    return torch.where(member.bool(), _l2norm(centered).to(k.dtype), k)


class _FusedPrecondition(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k, written, alpha, chunk):
        out, basis = precondition_forward(k, written, alpha, chunk)
        ctx.save_for_backward(k, written, alpha, basis)
        ctx.chunk = chunk
        return out

    @staticmethod
    def backward(ctx, grad):
        k, written, alpha, basis = ctx.saved_tensors
        with torch.enable_grad():
            k_, alpha_ = k.detach().requires_grad_(), alpha.detach().requires_grad_()
            out = precondition_with_basis(k_, written, alpha_, basis, ctx.chunk)
            grad_k, grad_alpha = torch.autograd.grad(out, (k_, alpha_), grad)
        return grad_k, None, grad_alpha, None


def precondition_keys_fused(k, written, alpha, chunk: int):
    """modeling.precondition_keys with the forward pass in one kernel; alpha [H, R], R >= 1."""
    return _FusedPrecondition.apply(k, written, alpha, chunk)
