# SPDX-License-Identifier: Apache-2.0
"""Small-M (<= 16 rows) W4A16 (symmetric INT4, group 64) Triton GEMM for SM86 draft lm_head.

Each 64-element group stores 32 packed uint8 bytes: byte j holds (q[j] + 8) in the low nibble
and (q[32 + j] + 8) in the high nibble, with q in [-7, 7] and one bf16 scale per 64 weights.
For M <= 4 (decode / spec-verify single-request), a CUDA-core FMA kernel reads half the bytes of
W8A16 (~2x faster on 48K-row hot-vocab draft heads); M = 5..16 uses a tensor-core dot kernel.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

MAX_ROWS = 16
GROUP = 64


@triton.jit
def _w4a16_fma_kernel(
    x_ptr,
    p_ptr,
    s_ptr,
    y_ptr,
    N,
    K,
    stride_xm,
    stride_pn,
    stride_sn,
    stride_ym,
    M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_K: tl.constexpr,
    GROUPS_PER_IT: tl.constexpr,
):
    pid = tl.program_id(0)
    rn = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    nmask = rn < N
    HALF_G: tl.constexpr = GROUP_K // 2
    rg = tl.arange(0, GROUPS_PER_IT)
    rj = tl.arange(0, HALF_G)
    off_p = (rg[:, None] * HALF_G + rj[None, :]).reshape(GROUPS_PER_IT * HALF_G)
    off_x_lo = (rg[:, None] * GROUP_K + rj[None, :]).reshape(GROUPS_PER_IT * HALF_G)
    off_x_hi = off_x_lo + HALF_G

    a0 = tl.zeros((BLOCK_N,), tl.float32)
    a1 = tl.zeros((BLOCK_N,), tl.float32)
    a2 = tl.zeros((BLOCK_N,), tl.float32)
    a3 = tl.zeros((BLOCK_N,), tl.float32)

    STEP_K: tl.constexpr = GROUPS_PER_IT * GROUP_K
    STEP_P: tl.constexpr = GROUPS_PER_IT * HALF_G
    for it in range(0, K // STEP_K):
        p0 = it * STEP_P
        k0 = it * STEP_K
        g0 = it * GROUPS_PER_IT
        packed = tl.load(
            p_ptr + rn[:, None] * stride_pn + (p0 + off_p)[None, :],
            mask=nmask[:, None],
            other=0x88,
        )
        s = tl.load(
            s_ptr + rn[:, None] * stride_sn + (g0 + rg)[None, :],
            mask=nmask[:, None],
            other=0.0,
        ).to(tl.float32)
        lo = ((packed & 0x0F).to(tl.int32) - 8).to(tl.float32)
        hi = ((packed >> 4).to(tl.int32) - 8).to(tl.float32)
        lo = (lo.reshape(BLOCK_N, GROUPS_PER_IT, HALF_G) * s[:, :, None]).reshape(
            BLOCK_N, STEP_P
        )
        hi = (hi.reshape(BLOCK_N, GROUPS_PER_IT, HALF_G) * s[:, :, None]).reshape(
            BLOCK_N, STEP_P
        )

        xl0 = tl.load(x_ptr + k0 + off_x_lo).to(tl.float32)
        xh0 = tl.load(x_ptr + k0 + off_x_hi).to(tl.float32)
        a0 += tl.sum(lo * xl0[None, :] + hi * xh0[None, :], 1)
        if M > 1:
            xl1 = tl.load(x_ptr + stride_xm + k0 + off_x_lo).to(tl.float32)
            xh1 = tl.load(x_ptr + stride_xm + k0 + off_x_hi).to(tl.float32)
            a1 += tl.sum(lo * xl1[None, :] + hi * xh1[None, :], 1)
        if M > 2:
            xl2 = tl.load(x_ptr + 2 * stride_xm + k0 + off_x_lo).to(tl.float32)
            xh2 = tl.load(x_ptr + 2 * stride_xm + k0 + off_x_hi).to(tl.float32)
            a2 += tl.sum(lo * xl2[None, :] + hi * xh2[None, :], 1)
        if M > 3:
            xl3 = tl.load(x_ptr + 3 * stride_xm + k0 + off_x_lo).to(tl.float32)
            xh3 = tl.load(x_ptr + 3 * stride_xm + k0 + off_x_hi).to(tl.float32)
            a3 += tl.sum(lo * xl3[None, :] + hi * xh3[None, :], 1)

    tl.store(y_ptr + rn, a0.to(y_ptr.dtype.element_ty), mask=nmask)
    if M > 1:
        tl.store(y_ptr + stride_ym + rn, a1.to(y_ptr.dtype.element_ty), mask=nmask)
    if M > 2:
        tl.store(y_ptr + 2 * stride_ym + rn, a2.to(y_ptr.dtype.element_ty), mask=nmask)
    if M > 3:
        tl.store(y_ptr + 3 * stride_ym + rn, a3.to(y_ptr.dtype.element_ty), mask=nmask)


@triton.jit
def _w4a16_dot_kernel(
    x_ptr,
    p_ptr,
    s_ptr,
    y_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_pn,
    stride_sn,
    stride_ym,
    BLOCK_N: tl.constexpr,
    GROUP_K: tl.constexpr,
    GROUPS_PER_IT: tl.constexpr,
):
    pid = tl.program_id(0)
    rn = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    rm = tl.arange(0, 16)
    nmask = rn < N
    mmask = rm < M
    HALF_G: tl.constexpr = GROUP_K // 2
    rg = tl.arange(0, GROUPS_PER_IT)
    rj = tl.arange(0, HALF_G)
    off_p = (rg[:, None] * HALF_G + rj[None, :]).reshape(GROUPS_PER_IT * HALF_G)
    off_x_lo = (rg[:, None] * GROUP_K + rj[None, :]).reshape(GROUPS_PER_IT * HALF_G)
    off_x_hi = off_x_lo + HALF_G

    STEP_K: tl.constexpr = GROUPS_PER_IT * GROUP_K
    STEP_P: tl.constexpr = GROUPS_PER_IT * HALF_G
    acc = tl.zeros((16, BLOCK_N), tl.float32)
    for it in range(0, K // STEP_K):
        p0 = it * STEP_P
        k0 = it * STEP_K
        g0 = it * GROUPS_PER_IT
        packed = tl.load(
            p_ptr + rn[:, None] * stride_pn + (p0 + off_p)[None, :],
            mask=nmask[:, None],
            other=0x88,
        )
        s = tl.load(
            s_ptr + rn[:, None] * stride_sn + (g0 + rg)[None, :],
            mask=nmask[:, None],
            other=0.0,
        ).to(tl.float32)
        lo = ((packed & 0x0F).to(tl.int32) - 8).to(tl.float32)
        hi = ((packed >> 4).to(tl.int32) - 8).to(tl.float32)
        lo_b = (
            (lo.reshape(BLOCK_N, GROUPS_PER_IT, HALF_G) * s[:, :, None])
            .reshape(BLOCK_N, STEP_P)
            .to(tl.bfloat16)
        )
        hi_b = (
            (hi.reshape(BLOCK_N, GROUPS_PER_IT, HALF_G) * s[:, :, None])
            .reshape(BLOCK_N, STEP_P)
            .to(tl.bfloat16)
        )
        x_lo = tl.load(
            x_ptr + rm[:, None] * stride_xm + (k0 + off_x_lo)[None, :],
            mask=mmask[:, None],
            other=0.0,
        )
        x_hi = tl.load(
            x_ptr + rm[:, None] * stride_xm + (k0 + off_x_hi)[None, :],
            mask=mmask[:, None],
            other=0.0,
        )
        acc += tl.dot(x_lo, tl.trans(lo_b))
        acc += tl.dot(x_hi, tl.trans(hi_b))
    tl.store(
        y_ptr + rm[:, None] * stride_ym + rn[None, :],
        acc.to(y_ptr.dtype.element_ty),
        mask=mmask[:, None] & nmask[None, :],
    )


def quantize_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric int4 group-64 packed codes ([N, K // 2] uint8) and bf16 scales ([N, K // 64])."""
    n, k = weight.shape
    assert k % GROUP == 0
    g = weight.float().view(n, k // GROUP, GROUP)
    scales = (g.abs().amax(-1) / 7.0).clamp_min(1e-12).to(torch.bfloat16)
    q = (
        torch.round(g / scales.float().unsqueeze(-1)).clamp_(-7, 7).to(torch.int16) + 8
    ).to(torch.uint8)
    half = GROUP // 2
    packed = (q[:, :, :half] | (q[:, :, half:] << 4)).reshape(n, k // 2).contiguous()
    return packed, scales.contiguous()


def supports(packed: torch.Tensor, scales: torch.Tensor) -> bool:
    n, half_k = packed.shape
    k = half_k * 2
    return (
        packed.is_cuda
        and packed.dtype == torch.uint8
        and packed.is_contiguous()
        and scales.dtype == torch.bfloat16
        and scales.is_contiguous()
        and k % (GROUP * 2) == 0
        and scales.shape == (n, k // GROUP)
    )


def w4a16_small_m_gemm(
    x: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    """y[M, N] = x[M, K] @ dequant(packed, scales).T for 1 <= M <= 16 (bf16 x, contiguous rows)."""
    m, k = x.shape
    n = packed.shape[0]
    y = torch.empty((m, n), dtype=x.dtype, device=x.device)
    if m <= 4:
        gpi = 8 if k % (GROUP * 8) == 0 else (4 if k % (GROUP * 4) == 0 else 2)
        bn = 4
        _w4a16_fma_kernel[(triton.cdiv(n, bn),)](
            x,
            packed,
            scales,
            y,
            n,
            k,
            x.stride(0),
            packed.stride(0),
            scales.stride(0),
            y.stride(0),
            M=m,
            BLOCK_N=bn,
            GROUP_K=GROUP,
            GROUPS_PER_IT=gpi,
            num_warps=4,
        )
    else:
        gpi = 2
        bn = 32
        _w4a16_dot_kernel[(triton.cdiv(n, bn),)](
            x,
            packed,
            scales,
            y,
            m,
            n,
            k,
            x.stride(0),
            packed.stride(0),
            scales.stride(0),
            y.stride(0),
            BLOCK_N=bn,
            GROUP_K=GROUP,
            GROUPS_PER_IT=gpi,
            num_warps=4,
            num_stages=3,
        )
    return y
