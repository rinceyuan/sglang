# SPDX-License-Identifier: Apache-2.0
"""QSA MTP shared sparse indices: the draft decode lookup and the draft-extend capture, one launch each."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_INDEX_DTYPES = (torch.int32, torch.int64)


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "qsa_mtp_indices",
        cuda_files=["attention/qsa_mtp_indices.cuh"],
        cuda_wrappers=[
            ("lookup", "sglang::qsa_mtp_indices::lookup"),
            ("capture", "sglang::qsa_mtp_indices::capture"),
        ],
    )


def is_index_vector(t: torch.Tensor) -> bool:
    """A contiguous 1-D int32 / int64 CUDA tensor."""
    return (
        isinstance(t, torch.Tensor)
        and t.is_cuda
        and t.dim() == 1
        and t.dtype in _INDEX_DTYPES
        and t.is_contiguous()
    )


def qsa_mtp_lookup(
    indices: torch.Tensor,
    captured_len: torch.Tensor,
    rows: torch.Tensor,
    positions: torch.Tensor,
    slot: int,
    tail_width: int,
) -> torch.Tensor:
    """QSAMTPSharedSparseIndices.lookup for layer ``slot``: [bs, width] int32."""
    out = torch.empty(
        (rows.shape[0], indices.shape[2]), dtype=torch.int32, device=indices.device
    )
    _jit_module().lookup(
        indices, captured_len, rows, positions, out, int(slot), int(tail_width)
    )
    return out


def qsa_mtp_capture(
    topk: torch.Tensor,
    extend_lens: torch.Tensor,
    accept: torch.Tensor | None,
    req_pool: torch.Tensor,
    row_to_seq: torch.Tensor,
    seqlens: torch.Tensor,
    indices: torch.Tensor,
    captured_len: torch.Tensor,
    bs: int,
    slot: int,
    trash_row: int,
    front_tokens: int,
) -> None:
    """Seed ``indices[slot]`` / ``captured_len[slot]`` from each of the ``bs`` requests' last
    accepted draft-extend row (its block end minus ``len - front_tokens - accept``, or the
    block end without accept counts), clamped to the rows; requests with no rows or pool row
    0 write ``trash_row``."""
    _jit_module().capture(
        topk,
        extend_lens,
        extend_lens if accept is None else accept,
        req_pool,
        row_to_seq,
        seqlens,
        indices,
        captured_len,
        int(bs),
        int(slot),
        int(trash_row),
        int(front_tokens),
        int(accept is not None),
    )
