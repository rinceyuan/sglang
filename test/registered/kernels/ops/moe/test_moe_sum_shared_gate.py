# SPDX-License-Identifier: Apache-2.0
"""MoE top-k sum fused with the sigmoid-gated shared-expert add must be bit-identical to
moe_sum_reduce followed by fused_gate_sigmoid_mul_add."""

import sys

import pytest
import torch

from sglang.kernels.ops.elementwise.elementwise import fused_gate_sigmoid_mul_add
from sglang.kernels.ops.moe.moe_sum_shared_gate import (
    moe_sum_shared_gate,
    shared_expert_gate_fp32,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _operands(num_tokens, topk, hidden, gen):
    def rnd(*shape, scale=1.0):
        return (torch.randn(shape, device="cuda", generator=gen) * scale).bfloat16()

    return (
        rnd(num_tokens, topk, hidden, scale=0.5),  # routed outputs (weights applied)
        rnd(num_tokens, hidden),  # hidden states
        rnd(hidden, scale=0.05),  # shared_expert_gate weight
        rnd(num_tokens, hidden, scale=0.5),  # ungated shared-expert output
    )


@pytest.mark.parametrize("scale", [1.0, 2.5])
@pytest.mark.parametrize("hidden", [2048, 4096])
@pytest.mark.parametrize("num_tokens", [1, 2, 3, 8, 64])
@torch.inference_mode()
def test_bit_identical_to_sum_reduce_then_gated_add(num_tokens, hidden, scale):
    from sgl_kernel import moe_sum_reduce

    gen = torch.Generator(device="cuda").manual_seed(num_tokens * 10 + hidden)
    routed, hidden_states, gate_w, shared = _operands(num_tokens, 8, hidden, gen)

    ref = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")
    moe_sum_reduce(routed, ref, scale)
    fused_gate_sigmoid_mul_add(hidden_states, gate_w, shared, ref)

    gate = shared_expert_gate_fp32(hidden_states, gate_w)
    assert gate.dtype == torch.float32 and gate.shape == (num_tokens,)
    out = torch.empty_like(ref)
    assert moe_sum_shared_gate(routed, shared, gate, out, scale) is out
    assert torch.equal(out, ref)


@torch.inference_mode()
def test_gate_is_the_sigmoid_of_the_gate_dot():
    gen = torch.Generator(device="cuda").manual_seed(0)
    _, hidden_states, gate_w, _ = _operands(4, 8, 2048, gen)
    gate = shared_expert_gate_fp32(hidden_states, gate_w)
    ref = torch.sigmoid(hidden_states.float() @ gate_w.float())
    torch.testing.assert_close(gate, ref, atol=1e-5, rtol=1e-4)


@torch.inference_mode()
def test_empty_batch_is_a_no_op():
    routed = torch.empty((0, 8, 2048), dtype=torch.bfloat16, device="cuda")
    out = torch.empty((0, 2048), dtype=torch.bfloat16, device="cuda")
    gate = torch.empty((0,), dtype=torch.float32, device="cuda")
    assert moe_sum_shared_gate(routed, out, gate, out) is out


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
