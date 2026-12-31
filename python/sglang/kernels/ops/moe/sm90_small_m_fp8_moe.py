# SPDX-License-Identifier: Apache-2.0
"""Persistent block-FP8 MoE for a few routed tokens on SM90 (gate-up + SwiGLU + down in one launch)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_TOKENS = 8
MAX_PAIRS = 64
_SYNC_WORDS = 2 + MAX_PAIRS
# One workspace per device: MoE layers of one device run one at a time (the kernel's last CTA
# leaves the counters zeroed for the next launch).
_workspaces: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "sm90_small_m_fp8_moe",
        cuda_files=["moe/sm90_small_m_fp8_moe.cuh"],
        cuda_wrappers=[
            ("small_m_fp8_moe", "sglang::sm90_small_m_fp8_moe::small_m_fp8_moe"),
            (
                "small_m_fp8_moe_route",
                "sglang::sm90_small_m_fp8_moe::small_m_fp8_moe_route",
            ),
        ],
    )


@cache_once
def _num_sms(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


def use_sm90_small_m_fp8_moe(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: Optional[torch.Tensor],
    w2_scale: Optional[torch.Tensor],
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> bool:
    """Whether the kernel takes this MoE call: <= 8 BF16 tokens, <= 64 (token, expert) pairs,
    contiguous e4m3 w1 [E, 512, 2048] / w2 [E, 2048, 256] with fp32 128x128 block scales."""
    if w1_scale is None or w2_scale is None:
        return False
    m = x.shape[0]
    return (
        x.is_cuda
        and x.dim() == 2
        and x.dtype == torch.bfloat16
        and 1 <= m <= MAX_TOKENS
        and m * topk_ids.shape[-1] <= MAX_PAIRS
        and tuple(w1.shape[1:]) == (512, 2048)
        and tuple(w2.shape[1:]) == (2048, 256)
        and w1.dtype == torch.float8_e4m3fn
        and w2.dtype == torch.float8_e4m3fn
        and w1.is_contiguous()
        and w2.is_contiguous()
        and w1_scale.dtype == torch.float32
        and w2_scale.dtype == torch.float32
        and w1_scale.is_contiguous()
        and w2_scale.is_contiguous()
        and tuple(w1_scale.shape) == (w1.shape[0], 4, 16)
        and tuple(w2_scale.shape) == (w2.shape[0], 16, 2)
        and topk_ids.dtype == torch.int32
        and topk_ids.is_contiguous()
        and topk_weights.dtype == torch.float32
        and topk_weights.is_contiguous()
        and x.stride(-1) == 1
        and x.stride(0) % 8 == 0
        and x.data_ptr() % 16 == 0
        and all(t.data_ptr() % 16 == 0 for t in (w1, w2, w1_scale, w2_scale))
        and current_arch().is_sm(9, 0)
        and _num_sms(x.device.index) >= MAX_PAIRS
        # The zeroed sync workspace cannot be created inside a CUDA graph capture.
        and (
            x.device.index in _workspaces
            or not torch.cuda.is_current_stream_capturing()
        )
    )


def _workspace(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    key = device.index
    ws = _workspaces.get(key)
    if ws is None:
        assert not torch.cuda.is_current_stream_capturing(), (
            "sm90_small_m_fp8_moe: run once eagerly on this device before graph capture"
        )
        ws = (
            torch.zeros(_SYNC_WORDS, dtype=torch.int32, device=device),
            torch.empty(
                (MAX_PAIRS * MAX_TOKENS, 256), dtype=torch.bfloat16, device=device
            ),
        )
        _workspaces[key] = ws
    return ws


def sm90_small_m_fp8_moe(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    grid: Optional[int] = None,
    pdl: bool = True,
    router_logits: Optional[torch.Tensor] = None,
    renormalize: bool = True,
) -> torch.Tensor:
    """Per-pair routed expert outputs ``out[t * topk + j] = topk_weights[t, j] * expert(x[t])``
    for ``expert = topk_ids[t, j]`` (zero rows for negative ids), BF16 [M * topk, H]; the
    caller sums over top-k. Matches the Triton block-FP8 fused MoE numerics.

    With `router_logits` (BF16 [M, 256], top 8), the kernel routes itself (softmax top-k,
    bit-identical to `moe_route_align_small`) and writes the ids / weights it used into
    `topk_ids` / `topk_weights`."""
    pairs = topk_ids.numel()
    if out is None:
        out = torch.empty((pairs, w2.shape[1]), device=x.device, dtype=torch.bfloat16)
    sync, act = _workspace(x.device)
    # The CTAs synchronize through global memory, so all of them must be resident at once.
    grid = grid or _num_sms(x.device.index)
    assert MAX_PAIRS <= grid <= _num_sms(x.device.index), grid
    if router_logits is not None:
        _jit_module().small_m_fp8_moe_route(
            x,
            router_logits,
            topk_ids,
            topk_weights,
            w1,
            w1_scale,
            w2,
            w2_scale,
            out,
            act,
            sync,
            int(grid),
            int(pdl),
            bool(renormalize),
        )
        return out
    _jit_module().small_m_fp8_moe(
        x,
        topk_ids,
        topk_weights,
        w1,
        w1_scale,
        w2,
        w2_scale,
        out,
        act,
        sync,
        int(grid),
        int(pdl),
    )
    return out
