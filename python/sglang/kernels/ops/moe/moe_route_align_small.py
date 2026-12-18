"""Fused MoE router + moe_align for 2..8-token decode batches (one launch).

Replaces ``moe_route_warp`` followed by ``moe_align_small_numel``: one CTA runs
the route_warp scoring / top-k / renormalize per warp (bit-identical weights
and ids) and then the single-CTA moe_align over the CTA's own ids. The align
buffers follow ``moe_align_block_size``'s layout and the small-numel kernel's
contract (identical values below ``num_tokens_post_pad``).
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.ops.moe import moe_route_warp

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_TOKENS = 8


@cache_once
def _jit_route_align_small_module(
    num_experts: int,
    topk: int,
    scoring_func: str,
    dtype: torch.dtype,
    bias_dtype: torch.dtype,
    has_bias: bool,
    write_inactive_prefix_count: bool,
) -> Module:
    args = make_cpp_args(
        num_experts,
        topk,
        moe_route_warp.Scoring(scoring_func).cpp_name,
        dtype,
        bias_dtype,
        has_bias,
        write_inactive_prefix_count,
    )
    return load_jit(
        "moe_route_align_small",
        *args,
        cuda_files=["moe/route_align_small.cuh"],
        cuda_wrappers=[
            ("run", f"moe::route_warp::RouteAlignSmallKernel<{args}>::run")
        ],
    )


@functools.cache
def covered(scores_dtype: torch.dtype, num_experts: int, topk: int, scoring_func: str) -> bool:
    """Static facts: the route_warp configs without groups or shared slots."""
    return scoring_func in ("softmax", "sigmoid") and moe_route_warp.covered(
        scores_dtype, num_experts, topk, scoring_func
    )


def align_buffer_sizes(numel: int, num_experts: int, block_size: int) -> Tuple[int, int]:
    """(sorted_ids, expert_ids) lengths, as ``moe_align_block_size`` allocates."""
    if numel < num_experts + 1:
        max_num_tokens_padded = numel * block_size
    else:
        max_num_tokens_padded = numel + (num_experts + 1) * (block_size - 1)
    max_num_tokens_padded = (max_num_tokens_padded + 3) // 4 * 4
    max_num_m_blocks = (max_num_tokens_padded + block_size - 1) // block_size
    return max_num_tokens_padded, max_num_m_blocks


def moe_route_align_small(
    scores: torch.Tensor,
    topk: int,
    block_size: int,
    *,
    scoring_func: str = "softmax",
    bias: Optional[torch.Tensor] = None,
    renormalize: bool = True,
    routed_scaling_factor: Optional[float] = 1.0,
    apply_routed_scaling_factor_on_output: bool = False,
    write_inactive_prefix_count: bool = True,
):
    """Returns (topk_weights fp32 [T, topk], topk_ids int32 [T, topk],
    sorted_token_ids, expert_ids, num_tokens_post_padded). Caller checks
    :func:`covered`, ``1 <= T <= MAX_TOKENS`` and a contiguous-row layout."""
    num_tokens, num_experts = scores.shape
    assert 1 <= num_tokens <= MAX_TOKENS
    if routed_scaling_factor is None:
        routed_scaling_factor = 1.0
    module = _jit_route_align_small_module(
        num_experts,
        topk,
        scoring_func,
        scores.dtype,
        torch.float32 if bias is None else bias.dtype,
        bias is not None,
        write_inactive_prefix_count,
    )
    device = scores.device
    n_sorted, n_blocks = align_buffer_sizes(num_tokens * topk, num_experts, block_size)
    out_w = torch.empty((num_tokens, topk), dtype=torch.float32, device=device)
    out_i = torch.empty((num_tokens, topk), dtype=torch.int32, device=device)
    sorted_ids = torch.empty((n_sorted,), dtype=torch.int32, device=device)
    expert_ids = torch.empty((n_blocks,), dtype=torch.int32, device=device)
    num_post = torch.empty(
        (2 if write_inactive_prefix_count else 1,), dtype=torch.int32, device=device
    )
    module.run(
        scores,
        bias,
        out_w,
        out_i,
        sorted_ids,
        expert_ids,
        num_post,
        int(block_size),
        float(routed_scaling_factor),
        bool(renormalize),
        bool(apply_routed_scaling_factor_on_output),
    )
    return out_w, out_i, sorted_ids, expert_ids, num_post
