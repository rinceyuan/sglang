"""Per-call hand-offs from a Qwen MoE block to ``fused_marlin_moe``.

Two decode fast paths remove small kernels from the routed-experts critical path
(SGLANG_MOE_FUSED_ROUTE_ALIGN / SGLANG_MOE_FUSED_SHARED_COMBINE):

- a precomputed moe_align (from the fused router + align launch) that
  ``fused_marlin_moe`` uses instead of aligning ``topk_ids`` itself;
- a shared-expert combine: ``fused_marlin_moe`` folds the sigmoid-gated
  shared-expert add into its top-k sum instead of running ``moe_sum_reduce``.

Both are offered for exactly one call and only taken when they match it; an
untaken offer leaves the original path in place (the producer then falls back).
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Iterator, Optional

import torch


@dataclass
class PrecomputedAlign:
    topk_ids: torch.Tensor
    block_size: int
    num_experts: int
    sorted_token_ids: torch.Tensor
    expert_ids: torch.Tensor
    num_tokens_post_padded: torch.Tensor  # int32 [padded tokens, inactive blocks]


@dataclass
class SharedGateCombine:
    shared_output: torch.Tensor  # [M, D] ungated shared-expert output
    gate: torch.Tensor  # [M] fp32 sigmoid gate
    ready: Optional[torch.cuda.Event]  # recorded after both were produced
    consumed: bool = False


_align: Optional[PrecomputedAlign] = None
_combine: Optional[SharedGateCombine] = None


@contextlib.contextmanager
def provide_align(align: Optional[PrecomputedAlign]) -> Iterator[None]:
    global _align
    old, _align = _align, align
    try:
        yield
    finally:
        _align = old


@contextlib.contextmanager
def provide_combine(combine: Optional[SharedGateCombine]) -> Iterator[None]:
    global _combine
    old, _combine = _combine, combine
    try:
        yield
    finally:
        _combine = old


def take_align(
    topk_ids: torch.Tensor, block_size: int, num_experts: int
) -> Optional[PrecomputedAlign]:
    global _align
    a = _align
    if (
        a is None
        or a.topk_ids is not topk_ids
        or a.block_size != block_size
        or a.num_experts != num_experts
    ):
        return None
    _align = None
    return a


def take_combine(output: torch.Tensor) -> Optional[SharedGateCombine]:
    global _combine
    c = _combine
    if (
        c is None
        or c.consumed
        or c.shared_output.shape != output.shape
        or c.shared_output.dtype != output.dtype
        or c.shared_output.device != output.device
    ):
        return None
    _combine = None
    c.consumed = True
    return c
