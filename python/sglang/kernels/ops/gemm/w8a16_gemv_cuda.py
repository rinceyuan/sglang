# SPDX-License-Identifier: Apache-2.0
"""CUDA small-M W8A16 GEMV (jit/csrc/gemm/w8a16_small_m_gemv.cuh) for compressed-tensors int8 group-128
weights: y[M, N] = x[M, K] @ ((codes - 128) * scale).T, fp32 accumulation, weights never rounded to bf16.
silu_mul=True takes x = [M, 2K] gate_up and applies act_and_mul's bf16(silu(gate) * up) in the prologue."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _module(tpr: int, rows: int, chunks: int, threads: int, silu_mul: bool) -> Module:
    args = make_cpp_args(tpr, rows, chunks, threads, silu_mul)
    return load_jit(
        "w8a16_small_m_gemv",
        *args,
        cuda_files=["gemm/w8a16_small_m_gemv.cuh"],
        cuda_wrappers=[("run", f"sglang::W8A16SmallMGemv<{args}>::run")],
    )


def gemv(
    x: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    *,
    tpr: int = 8,
    rows: int = 2,
    chunks: int = 2,
    threads: int = 256,
    silu_mul: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    m = x.shape[0]
    n = codes.shape[0]
    y = (
        out
        if out is not None
        else torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    )
    _module(tpr, rows, chunks, threads, silu_mul).run(x, codes, scales, y)
    return y
