# SPDX-License-Identifier: Apache-2.0
"""Small-M W8A16 GEMM for compressed-tensors int8 (symmetric, group 128) weights.

Decode and speculative-verify batches carry a handful of rows, where Marlin's tiled
GEMM is latency-bound on SM86. These Triton kernels read the checkpoint's
[N, K] uint8 codes (offset 128) and [N, K / 128] scales directly:
- a tensor-core variant (rows padded to 16) for the larger projections, and
- a CUDA-core FMA variant for small weights at up to 4 rows.
Both accumulate in fp32.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

MAX_ROWS = 16
GROUP = 128


@triton.jit
def _w8a16_dot_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    y_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_wn,
    stride_sn,
    stride_ym,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_K: tl.constexpr,
):
    pid = tl.program_id(0)
    rn = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    rm = tl.arange(0, 16)
    rk = tl.arange(0, BLOCK_K)
    G: tl.constexpr = BLOCK_K // GROUP_K
    nmask = rn < N
    acc = tl.zeros((16, BLOCK_N), tl.float32)
    for k0 in range(0, K, BLOCK_K):
        w = tl.load(
            w_ptr + rn[:, None] * stride_wn + (k0 + rk)[None, :],
            mask=nmask[:, None],
            other=128,
        )
        s = tl.load(
            s_ptr
            + rn[:, None] * stride_sn
            + (k0 // GROUP_K + tl.arange(0, G))[None, :],
            mask=nmask[:, None],
            other=0.0,
        )
        wf = (w.to(tl.int32) - 128).to(tl.float32)
        wb = tl.reshape(
            tl.reshape(wf, (BLOCK_N, G, GROUP_K)) * s.to(tl.float32)[:, :, None],
            (BLOCK_N, BLOCK_K),
        ).to(tl.bfloat16)
        x = tl.load(
            x_ptr + rm[:, None] * stride_xm + (k0 + rk)[None, :],
            mask=(rm < M)[:, None],
            other=0.0,
        )
        acc += tl.dot(x, tl.trans(wb))
    tl.store(
        y_ptr + rm[:, None] * stride_ym + rn[None, :],
        acc.to(y_ptr.dtype.element_ty),
        mask=(rm < M)[:, None] & nmask[None, :],
    )


@triton.jit
def _w8a16_fma_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    y_ptr,
    N,
    K,
    stride_xm,
    stride_wn,
    stride_sn,
    stride_ym,
    M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_K: tl.constexpr,
):
    pid = tl.program_id(0)
    rn = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    nmask = rn < N
    rk = tl.arange(0, BLOCK_K)
    G: tl.constexpr = BLOCK_K // GROUP_K
    acc0 = tl.zeros((BLOCK_N,), tl.float32)
    acc1 = tl.zeros((BLOCK_N,), tl.float32)
    acc2 = tl.zeros((BLOCK_N,), tl.float32)
    acc3 = tl.zeros((BLOCK_N,), tl.float32)
    for k0 in range(0, K, BLOCK_K):
        w = tl.load(
            w_ptr + rn[:, None] * stride_wn + (k0 + rk)[None, :],
            mask=nmask[:, None],
            other=128,
        )
        s = tl.load(
            s_ptr
            + rn[:, None] * stride_sn
            + (k0 // GROUP_K + tl.arange(0, G))[None, :],
            mask=nmask[:, None],
            other=0.0,
        )
        wf = (w.to(tl.int32) - 128).to(tl.float32)
        wf = tl.reshape(
            tl.reshape(wf, (BLOCK_N, G, GROUP_K)) * s.to(tl.float32)[:, :, None],
            (BLOCK_N, BLOCK_K),
        )
        acc0 += tl.sum(wf * tl.load(x_ptr + k0 + rk).to(tl.float32)[None, :], 1)
        if M > 1:
            acc1 += tl.sum(
                wf * tl.load(x_ptr + stride_xm + k0 + rk).to(tl.float32)[None, :], 1
            )
        if M > 2:
            acc2 += tl.sum(
                wf * tl.load(x_ptr + 2 * stride_xm + k0 + rk).to(tl.float32)[None, :], 1
            )
        if M > 3:
            acc3 += tl.sum(
                wf * tl.load(x_ptr + 3 * stride_xm + k0 + rk).to(tl.float32)[None, :], 1
            )
    tl.store(y_ptr + rn, acc0.to(y_ptr.dtype.element_ty), mask=nmask)
    if M > 1:
        tl.store(y_ptr + stride_ym + rn, acc1.to(y_ptr.dtype.element_ty), mask=nmask)
    if M > 2:
        tl.store(
            y_ptr + 2 * stride_ym + rn, acc2.to(y_ptr.dtype.element_ty), mask=nmask
        )
    if M > 3:
        tl.store(
            y_ptr + 3 * stride_ym + rn, acc3.to(y_ptr.dtype.element_ty), mask=nmask
        )


def quantize_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric int8 group-128 codes (uint8, offset 128) and bf16 scales of a [N, K] weight."""
    n, k = weight.shape
    groups = weight.float().view(n, k // GROUP, GROUP)
    scales = (groups.abs().amax(-1) / 127.0).clamp_min(1e-12).to(torch.bfloat16)
    q = torch.round(groups / scales.float().unsqueeze(-1)).clamp_(-127, 127)
    codes = (q.to(torch.int16) + 128).to(torch.uint8).view(n, k).contiguous()
    return codes, scales.contiguous()


def supports(codes: torch.Tensor, scales: torch.Tensor) -> bool:
    n, k = codes.shape
    return (
        codes.is_cuda
        and codes.dtype == torch.uint8
        and codes.is_contiguous()
        and scales.dtype == torch.bfloat16
        and scales.shape == (n, k // GROUP)
        and k % GROUP == 0
    )


def w8a16_small_m_gemm(
    x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    """y[M, N] = x[M, K] @ dequant(codes, scales).T for 1 <= M <= 16 (bf16 x, contiguous rows)."""
    m, k = x.shape
    n = codes.shape[0]
    y = torch.empty((m, n), dtype=x.dtype, device=x.device)
    if m <= 4 and n * k <= (1 << 20) and k % 512 == 0:
        # Small weights: CUDA-core FMA over 4-row tiles (microbenchmarked on A6000).
        # Its K loop is unmasked, so K must be a multiple of BLOCK_K.
        _w8a16_fma_kernel[(triton.cdiv(n, 4),)](
            x,
            codes,
            scales,
            y,
            n,
            k,
            x.stride(0),
            codes.stride(0),
            scales.stride(0),
            y.stride(0),
            M=m,
            BLOCK_N=4,
            BLOCK_K=512,
            GROUP_K=GROUP,
            num_warps=4,
        )
    else:
        block_n, warps = (64, 8) if k <= 512 else (32, 4)
        _w8a16_dot_kernel[(triton.cdiv(n, block_n),)](
            x,
            codes,
            scales,
            y,
            m,
            n,
            k,
            x.stride(0),
            codes.stride(0),
            scales.stride(0),
            y.stride(0),
            BLOCK_N=block_n,
            BLOCK_K=128,
            GROUP_K=GROUP,
            num_warps=warps,
            num_stages=3,
        )
    return y
