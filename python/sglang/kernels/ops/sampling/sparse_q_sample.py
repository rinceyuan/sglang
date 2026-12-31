# SPDX-License-Identifier: Apache-2.0
"""Fused sparse draft proposal over each row's top-64 logits (one launch per call)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

K = 64


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "sparse_q_sample",
        cuda_files=["sampling/sparse_q_sample.cuh"],
        cuda_wrappers=[("sparse_q_sample", "sglang::sparse_q_sample::sparse_q_sample")],
    )


def can_sparse_q_sample(
    logits: torch.Tensor,
    k: int,
    temperatures: torch.Tensor,
    top_ks: Optional[torch.Tensor],
    top_ps: Optional[torch.Tensor],
) -> bool:
    """CUDA [rows, vocab] logits with k = 64, one fp32 temperature per row, and an int32 /
    int64 top_k and an fp32 top_p per row when given."""
    rows = logits.shape[0] if logits.dim() == 2 else -1
    return (
        logits.is_cuda
        and logits.dim() == 2
        and k == K
        and logits.shape[1] >= K
        and temperatures.dtype == torch.float32
        and temperatures.numel() == rows
        and (
            top_ks is None
            or (top_ks.dtype in (torch.int32, torch.int64) and top_ks.numel() == rows)
        )
        and (
            top_ps is None or (top_ps.dtype == torch.float32 and top_ps.numel() == rows)
        )
    )


def sparse_q_sample(
    values: torch.Tensor,
    ids: torch.Tensor,
    temperatures: torch.Tensor,
    sharpen: float,
    top_ks: Optional[torch.Tensor],
    top_ps: Optional[torch.Tensor],
    noise: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(packed [rows, 128] = q | ids as fp32, q(X) [rows, 1], X [rows, 1] int64).

    ``values`` / ``ids``: each row's top-64 logits (largest first) and their int64 ids;
    ``noise``: [rows, 64] fp32 Exp(1) draws. q is softmax(values / (T * sharpen)) restricted
    to the row's top_k and top_p nucleus and renormalized; X is the exponential race
    argmax_j q_j / max(noise_j, FLT_MIN), or the first column for a top_k <= 1 row.
    """
    rows = values.shape[0]
    packed = torch.empty((rows, 2 * K), dtype=torch.float32, device=values.device)
    sample_p = torch.empty((rows, 1), dtype=torch.float32, device=values.device)
    sample_id = torch.empty((rows, 1), dtype=torch.int64, device=values.device)
    _jit_module().sparse_q_sample(
        values.contiguous(),
        ids.contiguous(),
        temperatures.reshape(rows).contiguous(),
        values if top_ks is None else top_ks.reshape(rows).contiguous(),
        values if top_ps is None else top_ps.reshape(rows).contiguous(),
        noise,
        packed,
        sample_p.view(rows),
        sample_id.view(rows),
        float(sharpen),
        int(top_ks is not None),
        int(top_ps is not None),
        int(is_arch_support_pdl()),
    )
    return packed, sample_p, sample_id
