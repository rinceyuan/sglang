# SPDX-License-Identifier: Apache-2.0
"""The one-kernel Triton FP4 compressed-KV fake quant must be bit-exact with the torch
reference fake_quant_compressed_kv, including E4M3 / E2M1 ties and scale clamping."""

import sys

import pytest
import torch

from sglang.kernels.ops.quantization.fp4_fake_quant import fake_quant_compressed_kv
from sglang.kernels.ops.quantization.fp4_kv_fused_sm86 import (
    fake_quant_compressed_kv_fused,
    supported,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _assert_bit_exact(x):
    assert supported(x)
    out = fake_quant_compressed_kv_fused(x)
    ref = fake_quant_compressed_kv(x)
    assert out.dtype == ref.dtype and out.shape == ref.shape and out.is_contiguous()
    assert torch.equal(out.view(torch.uint8), ref.contiguous().view(torch.uint8))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("shape", [(1, 16), (7, 512), (3, 5, 448), (4096, 128)])
@torch.inference_mode()
def test_random_inputs(shape, dtype):
    gen = torch.Generator(device="cuda").manual_seed(sum(shape))
    x = torch.randn(shape, device="cuda", generator=gen)
    # Spread block magnitudes over the whole scale range, clamps included.
    x = x * torch.exp2(
        torch.randint(-14, 12, (*shape[:-1], shape[-1] // 16, 1), device="cuda")
    ).repeat_interleave(16, -1).view(shape)
    _assert_bit_exact(x.to(dtype))


@torch.inference_mode()
def test_ties_zero_blocks_and_clamps():
    grid = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -2.5, -5.0])
    rows = [
        # Scale exactly 1: every element sits on an E2M1 tie.
        torch.cat([torch.tensor([6.0]), grid, torch.zeros(5)]),
        # amax / 6 halfway between two E4M3 normals (1.0 and 1.125).
        torch.cat([torch.tensor([6.375]), grid, torch.zeros(5)]),
        # Subnormal-range scale halfway between multiples of 2**-9.
        torch.cat([torch.tensor([6 * 1.5 * 2.0**-9]), grid * 2.0**-9, torch.zeros(5)]),
        torch.zeros(16),  # zero block stays zero
        torch.full((16,), 1e-12),  # scale clamped up to 2**-9
        torch.full((16,), 1e4),  # scale clamped down to 448
    ]
    x = torch.stack(rows).cuda()
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        _assert_bit_exact(x.to(dtype))


@torch.inference_mode()
def test_strided_input_is_copied_once():
    gen = torch.Generator(device="cuda").manual_seed(1)
    wide = torch.randn((8, 1024), device="cuda", generator=gen).bfloat16()
    view = wide[:, 512:]
    assert not view.is_contiguous()
    _assert_bit_exact(view)


def test_supported_requires_16_wide_float_rows():
    x = torch.empty((4, 64), device="cuda")
    assert supported(x) and supported(x.bfloat16()) and supported(x.half())
    assert not supported(x[:, :40])
    assert not supported(x.to(torch.int32))
    assert not supported(x.cpu())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
