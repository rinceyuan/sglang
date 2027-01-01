# SPDX-License-Identifier: Apache-2.0
"""Exact sorted top-k (k <= 64) of a few long fp32 rows, split over the whole GPU."""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_K = 64
MAX_COLUMNS = 128 * 2048
_CHUNK = 2048


# Rows and columns the sorting-network kernels take (small_row_topk_sort.cuh): 1 x 64K
# k = 64 on H20 8.0 vs 18.8 us (radix), 4 rows 14.8 vs 19.4; more rows saturate its ALU-bound
# chunk sort and keep the radix kernels.
_SORT_MAX_ROWS = 4
_SORT_MAX_COLUMNS = 64 * _CHUNK


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "small_row_topk",
        cuda_files=["sampling/small_row_topk.cuh"],
        cuda_wrappers=[("small_row_topk", "sglang::small_row_topk::small_row_topk")],
    )


@cache_once
def _sort_jit_module() -> Module:
    return load_jit(
        "small_row_topk_sort",
        cuda_files=["sampling/small_row_topk_sort.cuh"],
        cuda_wrappers=[
            (
                "small_row_topk_sort",
                "sglang::small_row_topk_sort::small_row_topk_sort",
            )
        ],
    )


def can_small_row_topk(x: torch.Tensor, k: int, max_rows: int = 16) -> bool:
    """CUDA fp32 [rows, n] with unit column stride, rows <= max_rows (where a row-per-CTA
    top-k leaves the GPU idle), 1 <= k <= min(64, n) and n <= 262144."""
    return (
        x.is_cuda
        and x.dtype == torch.float32
        and x.dim() == 2
        and 1 <= x.shape[0] <= max_rows
        and 1 <= k <= min(MAX_K, x.shape[1])
        and x.shape[1] <= MAX_COLUMNS
        and x.stride(1) == 1
    )


def small_row_topk(
    x: torch.Tensor, k: int, ids_dtype: torch.dtype = torch.int64
) -> Tuple[torch.Tensor, torch.Tensor]:
    """(values fp32 [rows, k], ids [rows, k] int64 or int32): each row's k largest values, largest
    first; among equal values the lower column ranks first (the selection is exact and
    deterministic). A drop-in for `flashinfer.top_k(x, k, sorted=True)` on such rows."""
    rows, n = x.shape
    chunks = (n + _CHUNK - 1) // _CHUNK
    if rows <= _SORT_MAX_ROWS and n <= _SORT_MAX_COLUMNS:
        cand = torch.empty((rows, chunks, MAX_K), dtype=torch.int64, device=x.device)
        values = torch.empty((rows, k), dtype=torch.float32, device=x.device)
        ids = torch.empty((rows, k), dtype=ids_dtype, device=x.device)
        _sort_jit_module().small_row_topk_sort(
            x, cand, values, ids, int(is_arch_support_pdl())
        )
        return values, ids
    cand_key = torch.empty((rows, chunks, MAX_K), dtype=torch.uint32, device=x.device)
    cand_idx = torch.empty((rows, chunks, MAX_K), dtype=torch.int32, device=x.device)
    values = torch.empty((rows, k), dtype=torch.float32, device=x.device)
    ids = torch.empty((rows, k), dtype=ids_dtype, device=x.device)
    _jit_module().small_row_topk(
        x, cand_key, cand_idx, values, ids, int(is_arch_support_pdl())
    )
    return values, ids
