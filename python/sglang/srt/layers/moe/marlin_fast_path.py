"""Per-call hand-offs from a Qwen MoE block to ``fused_marlin_moe``.

Two decode fast paths remove small kernels from the routed-experts critical path
(SGLANG_MOE_FUSED_ROUTE_ALIGN / SGLANG_MOE_FUSED_SHARED_COMBINE):

- a precomputed moe_align (from the fused router + align launch) that
  ``fused_marlin_moe`` uses instead of aligning ``topk_ids`` itself;
- a shared-expert combine: ``fused_marlin_moe`` folds the sigmoid-gated
  shared-expert add into its top-k sum instead of running ``moe_sum_reduce``;
- a deferred route (SM90 small-M FP8 MoE on the Triton path): the routed-experts
  kernel runs the softmax top-k itself from the router logits.

All are offered for exactly one call and only taken when they match it; an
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


@dataclass
class DeferredRoute:
    """Softmax top-k routing left to the routed-experts kernel (SGLANG_SM90_SMALL_M_FP8_MOE).

    ``topk_ids`` / ``topk_weights`` are unwritten placeholders: the consumer either routes
    inside its kernel (which fills them) or calls :meth:`materialize` before reading them.
    """

    router_logits: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    renormalize: bool
    consumed: bool = False

    def materialize(self) -> None:
        from sglang.kernels.ops.moe.moe_route_align_small import moe_route_align_small

        topk_weights, topk_ids, *_ = moe_route_align_small(
            self.router_logits,
            self.topk_ids.shape[1],
            16,
            scoring_func="softmax",
            renormalize=self.renormalize,
            write_inactive_prefix_count=False,
        )
        self.topk_ids.copy_(topk_ids)
        self.topk_weights.copy_(topk_weights)


_align: Optional[PrecomputedAlign] = None
_combine: Optional[SharedGateCombine] = None
_route: Optional[DeferredRoute] = None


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


@contextlib.contextmanager
def provide_route(route: Optional[DeferredRoute]) -> Iterator[None]:
    global _route
    old, _route = _route, route
    try:
        yield
    finally:
        _route = old


def take_route(topk_ids: torch.Tensor) -> Optional[DeferredRoute]:
    """The deferred route whose placeholders are ``topk_ids``; the taker must route or
    materialize it."""
    global _route
    r = _route
    if r is None or r.topk_ids is not topk_ids:
        return None
    _route = None
    r.consumed = True
    return r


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
