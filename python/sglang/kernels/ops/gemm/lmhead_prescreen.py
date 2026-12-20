# SPDX-License-Identifier: Apache-2.0
"""Exact greedy lm_head via an INT8 pre-screen (SGLANG_VERIFY_LMHEAD_PRESCREEN).

For a vocab-sharded greedy verify only each row's argmax matters. An INT8 (symmetric, group 128)
copy of the bf16 head gives l8 with a rigorous per-logit bound
    |l - l8| <= 0.5 * sum_g ||h_g||_1 * s_g   (+ fp32 accumulation slack),
so every token whose upper bound is below the row's best lower bound cannot be the argmax.
The remaining candidates (a few per row) are rescored exactly from the bf16 rows; all other
outputs are -inf. Reads half the bytes of the bf16 head. A device-side overflow flag (more than
CAP candidates in a row) triggers a full bf16 recompute, so the whole path is CUDA-graph safe.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

GROUP = 128
CAP = 256
MAX_ROWS = 16


@triton.jit
def _prescreen_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    l8_ptr,
    bnd_ptr,
    rowmax_ptr,
    M,
    N,
    K,
    sxm,
    sqn,
    ssn,
    sl,
    BLOCK_N: tl.constexpr,
    GK: tl.constexpr,
):
    pid = tl.program_id(0)
    rn = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    rm = tl.arange(0, 16)
    rk = tl.arange(0, GK)
    nmask = rn < N
    mmask = rm < M
    acc = tl.zeros((16, BLOCK_N), tl.float32)
    bnd = tl.zeros((16, BLOCK_N), tl.float32)
    for g in range(0, K // GK):
        k0 = g * GK
        w = tl.load(
            q_ptr + rn[:, None] * sqn + (k0 + rk)[None, :],
            mask=nmask[:, None],
            other=128,
        )
        qb = (w.to(tl.int32) - 128).to(tl.bfloat16)  # |q| <= 127: exact in bf16
        x = tl.load(
            x_ptr + rm[:, None] * sxm + (k0 + rk)[None, :],
            mask=mmask[:, None],
            other=0.0,
        )
        d = tl.dot(x, tl.trans(qb))  # fp32 accumulate of exact bf16 products
        s = tl.load(s_ptr + rn * ssn + g, mask=nmask, other=0.0).to(tl.float32)
        acc += d * s[None, :]
        hn = tl.sum(tl.abs(x.to(tl.float32)), 1)
        bnd += hn[:, None] * s[None, :]
    # 0.5 * s per weight from rounding; x1.15 covers both this and the reference GEMM's fp32
    # accumulation error (<= K * 2^-24 * sum|x||w| with |w| <= 127.5 s); +1e-3 absolute slack.
    bnd = bnd * (0.5 * 1.15) + 1e-3
    omask = mmask[:, None] & nmask[None, :]
    offs = rm[:, None] * sl + rn[None, :]
    tl.store(l8_ptr + offs, acc, mask=omask)
    tl.store(bnd_ptr + offs, bnd, mask=omask)
    lo = tl.where(omask, acc - bnd, float("-inf"))
    tl.atomic_max(rowmax_ptr + rm, tl.max(lo, 1), mask=mmask)


@triton.jit
def _select_kernel(
    l8_ptr,
    bnd_ptr,
    rowmax_ptr,
    cnt_ptr,
    ids_ptr,
    out_ptr,
    N,
    sl,
    so,
    CAPC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(1)
    rn = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    nmask = rn < N
    l8 = tl.load(l8_ptr + row * sl + rn, mask=nmask, other=float("-inf"))
    b = tl.load(bnd_ptr + row * sl + rn, mask=nmask, other=0.0)
    best = tl.load(rowmax_ptr + row)
    cand = nmask & (l8 + b >= best)
    tl.store(
        out_ptr + row * so + rn,
        tl.full((BLOCK,), float("-inf"), tl.float32).to(out_ptr.dtype.element_ty),
        mask=nmask,
    )
    slot = tl.atomic_add(cnt_ptr + row + tl.zeros((BLOCK,), tl.int32), 1, mask=cand)
    tl.store(ids_ptr + row * CAPC + slot, rn, mask=cand & (slot < CAPC))


@triton.jit
def _rescore_kernel(
    x_ptr,
    w_ptr,
    cnt_ptr,
    ids_ptr,
    out_ptr,
    K,
    sxm,
    swn,
    so,
    CAPC: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(1)
    slot = tl.program_id(0)
    if slot < tl.minimum(tl.load(cnt_ptr + row), CAPC):
        n = tl.load(ids_ptr + row * CAPC + slot).to(tl.int64)
        acc = tl.zeros((BK,), tl.float32)
        for k0 in range(0, K, BK):
            rk = k0 + tl.arange(0, BK)
            acc += tl.load(w_ptr + n * swn + rk).to(tl.float32) * tl.load(
                x_ptr + row * sxm + rk
            ).to(tl.float32)
        tl.store(out_ptr + row * so + n, tl.sum(acc, 0).to(out_ptr.dtype.element_ty))


@triton.jit
def _fallback_kernel(
    x_ptr,
    w_ptr,
    cnt_ptr,
    out_ptr,
    M,
    N,
    K,
    sxm,
    swn,
    so,
    CAPC: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    rm = tl.arange(0, 16)
    over = tl.max(tl.where(rm < M, tl.load(cnt_ptr + rm, mask=rm < M, other=0), 0), 0)
    if over > CAPC:
        rn = tl.program_id(0) * BN + tl.arange(0, BN)
        nm = rn < N
        rk = tl.arange(0, BK)
        acc = tl.zeros((16, BN), tl.float32)
        for k0 in range(0, K, BK):
            w = tl.load(
                w_ptr + rn[:, None] * swn + (k0 + rk)[None, :],
                mask=nm[:, None],
                other=0.0,
            )
            x = tl.load(
                x_ptr + rm[:, None] * sxm + (k0 + rk)[None, :],
                mask=(rm < M)[:, None],
                other=0.0,
            )
            acc += tl.dot(x, tl.trans(w))
        tl.store(
            out_ptr + rm[:, None] * so + rn[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask=(rm < M)[:, None] & nm[None, :],
        )


def quantize(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """uint8 codes (offset 128) and bf16 scales, rounded up so |w - q*s| <= s/2 holds exactly."""
    n, k = weight.shape
    codes = torch.empty((n, k), dtype=torch.uint8, device=weight.device)
    scales = torch.empty((n, k // GROUP), dtype=torch.bfloat16, device=weight.device)
    for r0 in range(0, n, 8192):
        g = weight[r0 : r0 + 8192].float().view(-1, k // GROUP, GROUP)
        amax = g.abs().amax(-1)
        s = (amax / 127.0).clamp_min(1e-30).bfloat16()
        s = torch.where(
            amax / s.float() > 127.0,
            torch.nextafter(s, torch.full_like(s, float("inf"))),
            s,
        )
        q = torch.round(g / s.float()[..., None]).clamp_(-127, 127)
        codes[r0 : r0 + 8192] = (q.to(torch.int16) + 128).to(torch.uint8).view(-1, k)
        scales[r0 : r0 + 8192] = s
    return codes, scales


def supports(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and x.dim() == 2
        and 1 <= x.shape[0] <= MAX_ROWS
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.shape[1] % GROUP == 0
        and weight.stride(1) == 1
    )


def greedy_lm_head(
    x: torch.Tensor,
    weight: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """[M, N] logits whose per-row argmax equals that of x @ weight.T: exact at every candidate, -inf elsewhere."""
    x = x.contiguous()
    m, k = x.shape
    n = weight.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=weight.dtype, device=x.device)
    l8 = torch.empty((m, n), dtype=torch.float32, device=x.device)
    bnd = torch.empty((m, n), dtype=torch.float32, device=x.device)
    rowmax = torch.full((m,), float("-inf"), dtype=torch.float32, device=x.device)
    cnt = torch.zeros((m,), dtype=torch.int32, device=x.device)
    ids = torch.empty((m, CAP), dtype=torch.int32, device=x.device)
    _prescreen_kernel[(triton.cdiv(n, 32),)](
        x,
        codes,
        scales,
        l8,
        bnd,
        rowmax,
        m,
        n,
        k,
        x.stride(0),
        codes.stride(0),
        scales.stride(0),
        l8.stride(0),
        BLOCK_N=32,
        GK=GROUP,
        num_warps=4,
        num_stages=3,
    )
    _select_kernel[(triton.cdiv(n, 1024), m)](
        l8,
        bnd,
        rowmax,
        cnt,
        ids,
        out,
        n,
        l8.stride(0),
        out.stride(0),
        CAPC=CAP,
        BLOCK=1024,
        num_warps=4,
    )
    _rescore_kernel[(CAP, m)](
        x,
        weight,
        cnt,
        ids,
        out,
        k,
        x.stride(0),
        weight.stride(0),
        out.stride(0),
        CAPC=CAP,
        BK=512,
        num_warps=4,
    )
    _fallback_kernel[(triton.cdiv(n, 32),)](
        x,
        weight,
        cnt,
        out,
        m,
        n,
        k,
        x.stride(0),
        weight.stride(0),
        out.stride(0),
        CAPC=CAP,
        BN=32,
        BK=128,
        num_warps=4,
        num_stages=3,
    )
    return out


CAP_TOPK = 1024


@triton.jit
def _prescreen_topk_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    lo_ptr,
    hi_ptr,
    out_ptr,
    M,
    N,
    K,
    sxm,
    sqn,
    ssn,
    sl,
    so,
    BLOCK_N: tl.constexpr,
    GK: tl.constexpr,
):
    pid = tl.program_id(0)
    rn = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    rm = tl.arange(0, 16)
    rk = tl.arange(0, GK)
    nmask = rn < N
    mmask = rm < M
    acc = tl.zeros((16, BLOCK_N), tl.float32)
    bnd = tl.zeros((16, BLOCK_N), tl.float32)
    for g in range(0, K // GK):
        k0 = g * GK
        w = tl.load(
            q_ptr + rn[:, None] * sqn + (k0 + rk)[None, :],
            mask=nmask[:, None],
            other=128,
        )
        qb = (w.to(tl.int32) - 128).to(tl.bfloat16)
        x = tl.load(
            x_ptr + rm[:, None] * sxm + (k0 + rk)[None, :],
            mask=mmask[:, None],
            other=0.0,
        )
        d = tl.dot(x, tl.trans(qb))
        s = tl.load(s_ptr + rn * ssn + g, mask=nmask, other=0.0).to(tl.float32)
        acc += d * s[None, :]
        hn = tl.sum(tl.abs(x.to(tl.float32)), 1)
        bnd += hn[:, None] * s[None, :]
    bnd = bnd * (0.5 * 1.15) + 1e-3
    omask = mmask[:, None] & nmask[None, :]
    offs = rm[:, None] * sl + rn[None, :]
    tl.store(
        out_ptr + rm[:, None] * so + rn[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=omask,
    )
    tl.store(lo_ptr + offs, acc - bnd, mask=omask)
    tl.store(hi_ptr + offs, acc + bnd, mask=omask)


@triton.jit
def _select_topk_kernel(
    hi_ptr,
    tau_ptr,
    cnt_ptr,
    ids_ptr,
    N,
    sl,
    stau,
    K_IDX,
    CAPC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(1)
    rn = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    nmask = rn < N
    hi = tl.load(hi_ptr + row * sl + rn, mask=nmask, other=float("-inf"))
    tau = tl.load(tau_ptr + row * stau + K_IDX)
    cand = nmask & (hi >= tau)
    slot = tl.atomic_add(cnt_ptr + row + tl.zeros((BLOCK,), tl.int32), 1, mask=cand)
    tl.store(ids_ptr + row * CAPC + slot, rn, mask=cand & (slot < CAPC))


def topk_lm_head(
    x: torch.Tensor,
    weight: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    top_k: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """[M, N] logits whose per-row top-k tokens and values are exact bf16 (from rescoring every
    candidate whose rigorous upper bound reaches the row's K-th largest lower bound); non-candidate
    tail logits hold the INT8 approximation l8 so full-vocab top-p normalization stays accurate.
    Under vocab-parallel TP, every global top-k token is also in its owning shard's local top-k,
    so per-shard invocation preserves the exact global top-k without cross-rank sync."""
    from flashinfer import top_k as flashinfer_top_k

    x = x.contiguous()
    m, k = x.shape
    n = weight.shape[0]
    k_eff = min(int(top_k), n)
    if out is None:
        out = torch.empty((m, n), dtype=weight.dtype, device=x.device)
    lo = torch.empty((m, n), dtype=torch.float32, device=x.device)
    hi = torch.empty((m, n), dtype=torch.float32, device=x.device)
    cnt = torch.zeros((m,), dtype=torch.int32, device=x.device)
    ids = torch.empty((m, CAP_TOPK), dtype=torch.int32, device=x.device)
    _prescreen_topk_kernel[(triton.cdiv(n, 32),)](
        x,
        codes,
        scales,
        lo,
        hi,
        out,
        m,
        n,
        k,
        x.stride(0),
        codes.stride(0),
        scales.stride(0),
        lo.stride(0),
        out.stride(0),
        BLOCK_N=32,
        GK=GROUP,
        num_warps=4,
        num_stages=3,
    )
    tau_vals, _ = flashinfer_top_k(lo, k_eff, sorted=True, deterministic=False)
    _select_topk_kernel[(triton.cdiv(n, 1024), m)](
        hi,
        tau_vals,
        cnt,
        ids,
        n,
        hi.stride(0),
        tau_vals.stride(0),
        k_eff - 1,
        CAPC=CAP_TOPK,
        BLOCK=1024,
        num_warps=4,
    )
    _rescore_kernel[(CAP_TOPK, m)](
        x,
        weight,
        cnt,
        ids,
        out,
        k,
        x.stride(0),
        weight.stride(0),
        out.stride(0),
        CAPC=CAP_TOPK,
        BK=512,
        num_warps=4,
    )
    _fallback_kernel[(triton.cdiv(n, 32),)](
        x,
        weight,
        cnt,
        out,
        m,
        n,
        k,
        x.stride(0),
        weight.stride(0),
        out.stride(0),
        CAPC=CAP_TOPK,
        BN=32,
        BK=128,
        num_warps=4,
        num_stages=3,
    )
    return out
