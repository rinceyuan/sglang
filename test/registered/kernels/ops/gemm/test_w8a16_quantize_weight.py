# SPDX-License-Identifier: Apache-2.0
"""INT8 group-128 copy of a bf16 weight (the SGLANG_DRAFT_LM_HEAD_INT8 draft head):
per-weight rounding error bound, and small-M logits close to the bf16 head's."""

import sys

import pytest
import torch

from sglang.kernels.ops.gemm.w8a16_small_m import (
    GROUP,
    quantize_weight,
    supports,
    w8a16_small_m_gemm,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _dequant(codes, scales):
    return (codes.int() - 128).float() * scales.float().repeat_interleave(GROUP, dim=1)


def test_rounding_error_is_bounded_per_group():
    gen = torch.Generator().manual_seed(0)
    w = (torch.randn((64, 1024), generator=gen) * 0.05).bfloat16()
    w[3, :GROUP] = 0  # an all-zero group
    w[5, 7] = 3.0  # an outlier only inflates its own group's scale
    codes, scales = quantize_weight(w)

    assert codes.dtype == torch.uint8 and codes.shape == w.shape
    assert scales.dtype == torch.bfloat16 and scales.shape == (64, 1024 // GROUP)
    assert torch.isfinite(scales.float()).all() and (scales.float() > 0).all()
    assert codes.min() >= 1 and codes.max() <= 255  # symmetric: codes in 128 +- 127
    assert (codes[3, :GROUP] == 128).all()

    groups = w.float().view(64, -1, GROUP)
    amax = groups.abs().amax(-1, keepdim=True)
    s = scales.float().unsqueeze(-1)
    # Half a step from rounding, plus the clamp when the bf16 scale rounded down.
    bound = 0.5 * s + amax * 2.0**-8 + 1e-12
    err = (groups - _dequant(codes, scales).view_as(groups)).abs()
    assert (err <= bound).all()
    assert scales[5, 0].float() > 10 * scales[5, 1].float()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("m", [1, 3, 8, 16])
@torch.inference_mode()
def test_small_m_logits_track_the_bf16_head(m):
    gen = torch.Generator(device="cuda").manual_seed(m)
    head = (torch.randn((8192, 2048), device="cuda", generator=gen) * 0.02).bfloat16()
    hidden = torch.randn((m, 2048), device="cuda", generator=gen).bfloat16()
    codes, scales = quantize_weight(head)
    assert supports(codes, scales)

    logits = w8a16_small_m_gemm(hidden, codes, scales).float()
    ref = hidden.float() @ head.float().T
    # Draft-only approximation: errors stay well below the logit spread.
    assert (logits - ref).abs().max() < 0.1 * ref.std()
    top_ref = ref.topk(8, dim=-1).indices
    assert (logits.argmax(-1, keepdim=True) == top_ref).any(-1).all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
