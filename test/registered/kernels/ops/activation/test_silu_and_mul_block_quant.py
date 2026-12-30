"""Fused SwiGLU + two-group block-FP8 quantization (MoE down input)."""

import sys

import pytest
import torch

from sglang.kernels.ops.activation.silu_and_mul_block_quant import (
    silu_and_mul_block_quant_two_group,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")

if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)


# 192: partial second group; 256: two full groups (Qwen4 MoE at TP2).
@pytest.mark.parametrize("k", [192, 256])
@pytest.mark.parametrize("rows", [1, 32, 300])
@torch.inference_mode()
def test_two_group_quant_matches_reference(k: int, rows: int):
    torch.manual_seed(k + rows)
    x = (torch.randn(rows, 2 * k, device="cuda") * 3).bfloat16()
    q, scales = silu_and_mul_block_quant_two_group(x)
    assert q.shape == (rows, k) and scales.shape == (rows, 2)

    gate, up = x.float().chunk(2, dim=-1)
    act = (torch.nn.functional.silu(gate) * up).bfloat16().float()
    groups = torch.nn.functional.pad(act, (0, 256 - k)).view(rows, 2, 128)
    ref_scales = groups.abs().amax(dim=-1).clamp(min=1e-10) / 448.0
    torch.testing.assert_close(scales, ref_scales, rtol=1e-6, atol=0)
    deq = torch.nn.functional.pad(q.float(), (0, 256 - k)).view(rows, 2, 128) * scales[..., None]
    # e4m3 keeps 3 mantissa bits: relative step 2^-3 near the group max.
    assert ((deq - groups).abs() <= groups.abs() * 2**-4 + scales[..., None] * 2**-6).all()


def test_rejects_more_than_two_groups():
    with pytest.raises(AssertionError):
        silu_and_mul_block_quant_two_group(torch.zeros(4, 2 * 384, device="cuda", dtype=torch.bfloat16))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
