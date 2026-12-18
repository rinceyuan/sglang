# SPDX-License-Identifier: Apache-2.0
"""The fused router + moe_align launch must reproduce moe_route_warp bit for bit, and
its alignment must be moe_align_small_numel's below num_tokens_post_padded (stable
pair-index order within a bucket). moe_align_block_size, which fused_marlin_moe runs
otherwise, may order a bucket's pairs differently, so against it every block must
hold the same pairs for the same expert."""

import sys

import pytest
import torch

from sglang.kernels.ops.moe.moe_align_small_numel import moe_align_small_numel
from sglang.kernels.ops.moe.moe_route_align_small import (
    MAX_TOKENS,
    align_buffer_sizes,
    covered,
    moe_route_align_small,
)
from sglang.kernels.ops.moe.moe_route_warp import moe_route_warp
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import (
    marlin_moe_block_size_m,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=40, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

# (experts, topk): Qwen3 MoE, Qwen3.5 / Qwen4 MoE, Qwen3-Next.
EXPERT_CONFIGS = [(128, 8), (256, 8), (512, 10)]


def _small_numel_align(ids, num_experts, block_size):
    n_sorted, n_blocks = align_buffer_sizes(ids.numel(), num_experts, block_size)
    sorted_ids = torch.empty(n_sorted, dtype=torch.int32, device=ids.device)
    expert_ids = torch.empty(n_blocks, dtype=torch.int32, device=ids.device)
    num_post = torch.empty(2, dtype=torch.int32, device=ids.device)
    moe_align_small_numel(
        ids,
        num_experts + 1,
        block_size,
        sorted_ids,
        expert_ids,
        num_post,
        write_inactive_prefix_count=True,
    )
    return sorted_ids, expert_ids, num_post


def _check(logits, topk, block_size, renormalize):
    num_tokens, num_experts = logits.shape
    if not covered(logits.dtype, num_experts, topk, "softmax"):
        pytest.skip("route_warp does not cover this config on this device")
    w, ids, sorted_ids, expert_ids, num_post = moe_route_align_small(
        logits, topk, block_size, renormalize=renormalize
    )
    rw, rids = moe_route_warp(
        logits, None, topk, scoring_func="softmax", renormalize=renormalize
    )
    assert torch.equal(w, rw)
    assert torch.equal(ids, rids.to(ids.dtype))

    total = num_post[0].item()
    blocks = total // block_size
    assert num_post[1].item() == 0

    ssorted, sexpert, spost = _small_numel_align(ids, num_experts, block_size)
    assert torch.equal(num_post, spost)
    assert torch.equal(sorted_ids[:total], ssorted[:total])
    assert torch.equal(expert_ids[:blocks], sexpert[:blocks])

    bsorted, bexpert, bpost = moe_align_block_size(
        ids, block_size, num_experts, return_inactive_prefix_count=True
    )
    assert sorted_ids.shape == bsorted.shape and expert_ids.shape == bexpert.shape
    assert torch.equal(num_post, bpost)
    assert torch.equal(expert_ids[:blocks], bexpert[:blocks])
    assert torch.equal(
        sorted_ids[:total].view(blocks, block_size).sort(-1).values,
        bsorted[:total].view(blocks, block_size).sort(-1).values,
    )


@pytest.mark.parametrize("renormalize", [True, False])
@pytest.mark.parametrize("experts,topk", EXPERT_CONFIGS)
@pytest.mark.parametrize("num_tokens", range(1, MAX_TOKENS + 1))
@torch.inference_mode()
def test_matches_route_warp_then_align(num_tokens, experts, topk, renormalize):
    gen = torch.Generator(device="cuda").manual_seed(num_tokens * 1000 + experts)
    logits = torch.randn((num_tokens, experts), device="cuda", generator=gen).bfloat16()
    block_size = marlin_moe_block_size_m(num_tokens, topk, experts)
    _check(logits, topk, block_size, renormalize)


@pytest.mark.parametrize("block_size", [8, 16, 64])
@torch.inference_mode()
def test_block_sizes_and_shared_experts_across_tokens(block_size):
    # Coarse logits make most tokens pick the same experts (many-token buckets) and
    # create exact ties (lowest expert id wins in both paths).
    gen = torch.Generator(device="cuda").manual_seed(block_size)
    logits = torch.randint(
        -2, 3, (MAX_TOKENS, 128), device="cuda", generator=gen
    ).bfloat16()
    _check(logits, 8, block_size, True)


@torch.inference_mode()
def test_strided_rows():
    gen = torch.Generator(device="cuda").manual_seed(5)
    wide = torch.randn((4, 384), device="cuda", generator=gen).bfloat16()
    _check(wide[:, 128:384], 8, 16, True)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
