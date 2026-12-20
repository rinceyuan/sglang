# SPDX-License-Identifier: Apache-2.0
"""Small-M (<= 16 rows) W4A16 (symmetric INT4, group 64) Triton GEMM for SM86 draft lm_head."""

import sys

import pytest
import torch

from sglang.kernels.ops.gemm.w4a16_small_m import (
    GROUP,
    quantize_weight,
    supports,
    w4a16_small_m_gemm,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _dequant(packed, scales):
    n, half_k = packed.shape
    k = half_k * 2
    p = packed.view(n, k // GROUP, GROUP // 2)
    lo = (p & 0x0F).int() - 8
    hi = (p >> 4).int() - 8
    q = torch.cat([lo, hi], dim=-1).float()
    return (q * scales.float().unsqueeze(-1)).reshape(n, k)


def test_w4_quantize_rounding_error_bounded():
    gen = torch.Generator().manual_seed(0)
    w = (torch.randn((64, 1024), generator=gen) * 0.05).bfloat16()
    w[3, :GROUP] = 0
    packed, scales = quantize_weight(w)
    assert packed.dtype == torch.uint8 and packed.shape == (64, 512)
    assert scales.dtype == torch.bfloat16 and scales.shape == (64, 1024 // GROUP)
    assert (packed[3, : GROUP // 2] == 0x88).all()
    deq = _dequant(packed, scales)
    s = scales.float().repeat_interleave(GROUP, dim=1)
    bound = 0.5 * s + w.float().abs() * 2.0**-7 + 1e-12
    assert ((w.float() - deq).abs() <= bound).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("n,k", [(256, 512), (1000, 1024), (8192, 2048)])
@pytest.mark.parametrize("m", [1, 2, 4, 5, 8, 16])
@torch.inference_mode()
def test_w4a16_small_m_matches_dequant_reference(m, n, k):
    gen = torch.Generator(device="cuda").manual_seed(100 * m + n + k)
    w = (torch.randn((n, k), device="cuda", generator=gen) * 0.03).bfloat16()
    x = torch.randn((m, k), device="cuda", generator=gen).bfloat16()
    packed, scales = quantize_weight(w)
    assert supports(packed, scales)

    out = w4a16_small_m_gemm(x, packed, scales)
    ref = x.float() @ _dequant(packed, scales).T
    assert out.shape == (m, n) and out.dtype == torch.bfloat16
    torch.testing.assert_close(
        out.float(), ref, atol=max(3e-2, 0.02 * ref.std().item()), rtol=1e-2
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
