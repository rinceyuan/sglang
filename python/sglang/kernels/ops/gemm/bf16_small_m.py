# SPDX-License-Identifier: Apache-2.0
"""Small-M (<= 16 rows) bf16 GEMM in Triton for SM86 decode/verify batches.

cuBLAS picks latency-bound kernels for these shapes on Ampere (e.g. 12.7 us for a
[3, 2048] x [32, 2048]^T projection, 64 us for N = 4, K = 8192); the CUDA-core FMA
and tensor-core variants here run 1.1-6x faster in A6000 microbenchmarks.
Accumulation is fp32 in both.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

MAX_ROWS = 16
# Leave lm_head-sized weights (already bandwidth-bound in cuBLAS) alone.
MAX_WEIGHT_ELEMS = 32 * 1024 * 1024


@triton.jit
def _bf16_fma_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    N,
    K,
    sxm,
    swn,
    sym,
    M: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    nm = rn < N
    rk = tl.arange(0, BK)
    a0 = tl.zeros((BN,), tl.float32)
    a1 = tl.zeros((BN,), tl.float32)
    a2 = tl.zeros((BN,), tl.float32)
    a3 = tl.zeros((BN,), tl.float32)
    for k0 in range(0, K, BK):
        km = (k0 + rk) < K
        w = tl.load(
            w_ptr + rn[:, None] * swn + (k0 + rk)[None, :],
            mask=nm[:, None] & km[None, :],
            other=0.0,
        ).to(tl.float32)
        a0 += tl.sum(
            w * tl.load(x_ptr + k0 + rk, mask=km, other=0.0).to(tl.float32)[None, :], 1
        )
        if M > 1:
            a1 += tl.sum(
                w
                * tl.load(x_ptr + sxm + k0 + rk, mask=km, other=0.0).to(tl.float32)[
                    None, :
                ],
                1,
            )
        if M > 2:
            a2 += tl.sum(
                w
                * tl.load(x_ptr + 2 * sxm + k0 + rk, mask=km, other=0.0).to(tl.float32)[
                    None, :
                ],
                1,
            )
        if M > 3:
            a3 += tl.sum(
                w
                * tl.load(x_ptr + 3 * sxm + k0 + rk, mask=km, other=0.0).to(tl.float32)[
                    None, :
                ],
                1,
            )
    tl.store(y_ptr + rn, a0.to(y_ptr.dtype.element_ty), mask=nm)
    if M > 1:
        tl.store(y_ptr + sym + rn, a1.to(y_ptr.dtype.element_ty), mask=nm)
    if M > 2:
        tl.store(y_ptr + 2 * sym + rn, a2.to(y_ptr.dtype.element_ty), mask=nm)
    if M > 3:
        tl.store(y_ptr + 3 * sym + rn, a3.to(y_ptr.dtype.element_ty), mask=nm)


@triton.jit
def _bf16_dot_kernel(
    x_ptr, w_ptr, y_ptr, M, N, K, sxm, swn, sym, BN: tl.constexpr, BK: tl.constexpr
):
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    nm = rn < N
    rm = tl.arange(0, 16)
    rk = tl.arange(0, BK)
    acc = tl.zeros((16, BN), tl.float32)
    for k0 in range(0, K, BK):
        km = (k0 + rk) < K
        w = tl.load(
            w_ptr + rn[:, None] * swn + (k0 + rk)[None, :],
            mask=nm[:, None] & km[None, :],
            other=0.0,
        )
        x = tl.load(
            x_ptr + rm[:, None] * sxm + (k0 + rk)[None, :],
            mask=(rm < M)[:, None] & km[None, :],
            other=0.0,
        )
        acc += tl.dot(x, tl.trans(w))
    tl.store(
        y_ptr + rm[:, None] * sym + rn[None, :],
        acc.to(y_ptr.dtype.element_ty),
        mask=(rm < M)[:, None] & nm[None, :],
    )


def applies(x: torch.Tensor, weight: torch.Tensor) -> bool:
    if not (x.is_cuda and x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16):
        return False
    n, k = weight.shape
    m = x.numel() // x.shape[-1] if x.shape[-1] else 0
    return (
        1 <= m <= MAX_ROWS
        and x.shape[-1] == k
        and k % 64 == 0
        and n * k <= MAX_WEIGHT_ELEMS
        and weight.stride(1) == 1
        and x.stride(-1) == 1
        and (x.dim() <= 2 or x.is_contiguous())
        and not weight.requires_grad
    )


def gemm(
    x: torch.Tensor, weight: torch.Tensor, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """y = x @ weight.T for 1 <= rows(x) <= 16."""
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    m, k = x2.shape
    n = weight.shape[0]
    y = out if out is not None else torch.empty((m, n), dtype=x.dtype, device=x.device)
    if m <= 4 and k > 256 and (n <= 1024 or m == 1):
        bn = 1 if n <= 1024 else 2
        bk = 1024 if k >= 1024 else k
        _bf16_fma_kernel[(triton.cdiv(n, bn),)](
            x2,
            weight,
            y,
            n,
            k,
            x2.stride(0),
            weight.stride(0),
            y.stride(0),
            M=m,
            BN=bn,
            BK=bk,
            num_warps=4 if n <= 128 else 2,
        )
    else:
        bn, bk = (64, 256) if k <= 256 else ((16, 256) if k >= 4096 else (32, 128))
        _bf16_dot_kernel[(triton.cdiv(n, bn),)](
            x2,
            weight,
            y,
            m,
            n,
            k,
            x2.stride(0),
            weight.stride(0),
            y.stride(0),
            BN=bn,
            BK=bk,
            num_warps=4,
            num_stages=3,
        )
    return y if out is not None else y.view(*lead, n)
