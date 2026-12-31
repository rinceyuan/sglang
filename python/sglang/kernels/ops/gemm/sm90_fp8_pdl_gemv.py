# SPDX-License-Identifier: Apache-2.0
"""PDL-launched low-M W8A16 GEMV with 128x128 block-FP8 weights (M = 1..16, K in {512, 1024, 2048, 4096})."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_M = 16
_SUPPORTED_K = (512, 1024, 2048, 4096)


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "sm90_fp8_pdl_gemv",
        cuda_files=["gemm/sm90_fp8_pdl_gemv.cuh"],
        cuda_wrappers=[("pdl_gemv_fp8", "sglang::sm90_fp8_pdl_gemv::pdl_gemv_fp8")],
    )


def use_sm90_fp8_pdl_gemv(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> bool:
    """Whether sm90_fp8_pdl_gemv takes these operands: BF16 x[..., K] of 1..MAX_M rows (32-byte
    aligned rows), a contiguous e4m3 weight[N, K] with N % 128 == 0 and fp32 scales [N/128, K/128]."""
    if not (
        x.is_cuda
        and x.ndim >= 2
        and x.dtype == torch.bfloat16
        and weight.dim() == 2
        and weight.dtype == torch.float8_e4m3fn
        and weight.device == x.device
        and weight.shape[1] in _SUPPORTED_K
        and weight.shape[0] % 128 == 0
        and x.shape[-1] == weight.shape[1]
        and weight.is_contiguous()
        and weight.data_ptr() % 16 == 0
        and scale.dtype == torch.float32
        and scale.is_contiguous()
        and tuple(scale.shape) == (weight.shape[0] // 128, weight.shape[1] // 128)
        and x.stride(-1) == 1
        and x.data_ptr() % 32 == 0
        and current_arch().is_sm(9, 0)
    ):
        return False
    m = x.numel() // x.shape[-1]
    if not 1 <= m <= MAX_M:
        return False
    if x.ndim == 2:
        return m == 1 or x.stride(0) % 16 == 0
    return x.is_contiguous()


def sm90_fp8_pdl_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    pdl: bool = True,
    variant: int = 0,
) -> torch.Tensor:
    """x[..., K] @ (weight * block scale)[N, K]^T in BF16 out with FP32 accumulation, into out (an
    [M, N] view with unit column stride) when given.

    ``variant`` bit 0 picks fewer warps with more chunks each; bit 1 (K = 2048) a persistent
    kernel that copies its whole weight share into shared memory before the PDL wait, for
    projections behind a latency-bound producer (same results)."""
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    n = weight.shape[0]
    if x2.shape[0] == 1 and x2.stride(0) % 16:
        x2 = x2.as_strided(x2.shape, (x2.shape[1], 1))
    if out is None:
        out = torch.empty((x2.shape[0], n), device=x.device, dtype=x.dtype)
    _jit_module().pdl_gemv_fp8(x2, weight, scale, out, int(pdl), int(variant))
    return out.view(*lead, n)
