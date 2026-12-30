"""The Qwen MoE decode fast paths (marlin_fast_path) on the Triton fused MoE: a
precomputed router + align and the folded shared-expert combine reproduce the
plain path."""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import publish_build_topology

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

# A marker, not pytest.skip(): the suite runs this file as a script.
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

NUM_EXPERTS = 256
TOP_K = 8
HIDDEN = 512
INTER = 256


@pytest.fixture(scope="module", autouse=True)
def _runtime_scaffolding():
    """`fused_experts` needs global server args and a single-rank TP group."""
    import os

    from sglang.srt.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
        model_parallel_is_initialized,
    )
    from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29643")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    if not torch.distributed.is_initialized():
        init_distributed_environment(world_size=1, rank=0, local_rank=0, backend="gloo")
    if not model_parallel_is_initialized():
        publish_build_topology(tp_size=1, ep_size=1, pp_size=1)
        initialize_model_parallel(backend="gloo")


def _case(num_tokens):
    from sglang.kernels.ops.moe import moe_route_align_small as route_align
    from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo
    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
        triton_moe_block_size_m,
    )

    torch.manual_seed(num_tokens)
    dtype = torch.bfloat16
    x = torch.randn(num_tokens, HIDDEN, dtype=dtype, device="cuda")
    w13 = torch.randn(NUM_EXPERTS, 2 * INTER, HIDDEN, dtype=dtype, device="cuda") / 16
    w2 = torch.randn(NUM_EXPERTS, HIDDEN, INTER, dtype=dtype, device="cuda") / 16
    logits = torch.randn(num_tokens, NUM_EXPERTS, dtype=dtype, device="cuda")
    block = triton_moe_block_size_m(
        TritonMoeQuantInfo(w13_weight=w13, w2_weight=w2), TOP_K, num_tokens, dtype
    )
    routed = route_align.moe_route_align_small(
        logits,
        TOP_K,
        block,
        scoring_func="softmax",
        renormalize=True,
        write_inactive_prefix_count=False,
    )
    return x, w13, w2, logits, block, routed


def _run(x, w13, w2, logits, topk_weights, topk_ids):
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_experts
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    config = MoeRunnerConfig(
        num_experts=NUM_EXPERTS,
        top_k=TOP_K,
        hidden_size=HIDDEN,
        intermediate_size_per_partition=INTER,
        params_dtype=x.dtype,
        activation="silu",
        inplace=False,
    )
    return fused_experts(
        x.clone(), w13, w2, StandardTopKOutput(topk_weights, topk_ids, logits), config
    )


@pytest.mark.parametrize("num_tokens", [1, 4, 8])
@torch.inference_mode()
def test_precomputed_align_is_taken_and_matches(num_tokens):
    from sglang.srt.layers.moe import marlin_fast_path as fp

    x, w13, w2, logits, block, (w, ids, sorted_ids, expert_ids, num_post) = _case(
        num_tokens
    )
    ref = _run(x, w13, w2, logits, w, ids.clone())
    align = fp.PrecomputedAlign(
        ids, block, NUM_EXPERTS, sorted_ids, expert_ids, num_post
    )
    with fp.provide_align(align):
        out = _run(x, w13, w2, logits, w, ids)
        assert fp.take_align(ids, block, NUM_EXPERTS) is None  # consumed
    assert torch.equal(out, ref)


@pytest.mark.parametrize("num_tokens", [1, 4, 8])
@torch.inference_mode()
def test_shared_combine_matches_gate_add(num_tokens):
    from sglang.kernels.ops.elementwise.elementwise import fused_gate_sigmoid_mul_add
    from sglang.kernels.ops.moe.moe_sum_shared_gate import shared_expert_gate_fp32
    from sglang.srt.layers.moe import marlin_fast_path as fp

    x, w13, w2, logits, _, (w, ids, *_) = _case(num_tokens)
    shared = torch.randn_like(x)
    gate_w = torch.randn(HIDDEN, dtype=x.dtype, device="cuda") / 16
    ref = _run(x, w13, w2, logits, w, ids)
    fused_gate_sigmoid_mul_add(x, gate_w, shared, ref)

    combine = fp.SharedGateCombine(shared, shared_expert_gate_fp32(x, gate_w), None)
    with fp.provide_combine(combine):
        out = _run(x, w13, w2, logits, w, ids)
    assert combine.consumed
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)
    assert (out != ref).float().mean().item() < 0.01


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
