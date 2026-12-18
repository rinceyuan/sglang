# SPDX-License-Identifier: Apache-2.0
"""Fused FP4 compressed-KV fake quantization for GPUs without native FP8 conversion (e.g. SM86).

Bit-exact with sglang.kernels.ops.quantization.fp4_fake_quant.fake_quant_compressed_kv:
per-16 block amax / 6 clamped to [2**-9, 448] and rounded to E4M3FN (ties to even,
emulated on the fp32 bits), IEEE-rounded division, E2M1 rounding with ties to even.
One kernel replaces the ~20 elementwise launches of the torch version.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _e4m3_round(s):
    # s in [2**-9, 448], fp32. Normals (>= 2**-6): keep 3 mantissa bits, ties to even.
    bits = s.to(tl.int32, bitcast=True)
    lsb = (bits >> 20) & 1
    normal = ((bits + 0x7FFFF + lsb) & ~0xFFFFF).to(tl.float32, bitcast=True)
    # Subnormals: multiples of 2**-9.
    sub = libdevice.rint(s * 512.0) * (1.0 / 512.0)
    return tl.where(s >= 0.015625, normal, sub)


@triton.jit
def _fp4_kv_kernel(x_ptr, y_ptr, n_blocks, BLOCKS: tl.constexpr):
    pid = tl.program_id(0)
    rb = pid * BLOCKS + tl.arange(0, BLOCKS)
    re = tl.arange(0, 16)
    bm = rb < n_blocks
    offs = rb[:, None] * 16 + re[None, :]
    x = tl.load(x_ptr + offs, mask=bm[:, None], other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)
    scale = tl.minimum(tl.maximum(amax * (1.0 / 6.0), 0.001953125), 448.0)
    scale = _e4m3_round(scale)
    scaled = libdevice.div_rn(x, scale[:, None])
    scaled = tl.minimum(tl.maximum(scaled, -6.0), 6.0)
    mag = tl.abs(scaled)
    step = tl.where(mag < 2.0, 0.5, tl.where(mag < 4.0, 1.0, 2.0))
    sign = tl.where(scaled > 0, 1.0, tl.where(scaled < 0, -1.0, 0.0))
    deq = libdevice.rint(mag / step) * step * sign * scale[:, None]
    tl.store(y_ptr + offs, deq.to(y_ptr.dtype.element_ty), mask=bm[:, None])


def supported(x: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and x.dim() >= 1
        and x.shape[-1] % 16 == 0
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
    )


def fake_quant_compressed_kv_fused(x: torch.Tensor) -> torch.Tensor:
    # The torch reference returns a fresh contiguous tensor; a strided view is copied once first.
    x = x.contiguous()
    y = torch.empty_like(x)
    n_blocks = x.numel() // 16
    if n_blocks:
        blocks = 64
        _fp4_kv_kernel[(triton.cdiv(n_blocks, blocks),)](
            x, y, n_blocks, BLOCKS=blocks, num_warps=4
        )
    return y
