# SPDX-License-Identifier: Apache-2.0
"""CUDA small-M W8A16 GEMV: fp32-accumulated result for every row count and tile config,
and the fused SiLU-mul prologue bit-identical to silu_and_mul followed by the GEMV."""

import sys

import pytest
import torch

from sglang.kernels.ops.activation import silu_and_mul
from sglang.kernels.ops.gemm.w8a16_gemv_cuda import gemv
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=40, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

GROUP = 128
# (tpr, rows, chunks, threads): the default and the shared-expert down_proj config.
CONFIGS = [(8, 2, 2, 256), (16, 1, 1, 128)]


def _operands(m, n, k, gen):
    codes = torch.randint(
        0, 256, (n, k), dtype=torch.uint8, device="cuda", generator=gen
    )
    scales = (
        torch.rand((n, k // GROUP), device="cuda", generator=gen) * 2e-3 + 1e-3
    ).to(torch.bfloat16)
    x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda", generator=gen)
    return x, codes, scales


def _reference(x, codes, scales):
    w = (codes.double() - 128) * scales.double().repeat_interleave(GROUP, dim=1)
    return (x.double() @ w.T).float()


@pytest.mark.parametrize("config", CONFIGS)
@pytest.mark.parametrize("n,k", [(2048, 2048), (1001, 512), (64, 4096)])
@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 6, 7, 8])
@torch.inference_mode()
def test_gemv_matches_fp64_reference(m, n, k, config):
    tpr, rows, chunks, threads = config
    gen = torch.Generator(device="cuda").manual_seed(100 * m + n + k)
    x, codes, scales = _operands(m, n, k, gen)
    out = gemv(x, codes, scales, tpr=tpr, rows=rows, chunks=chunks, threads=threads)
    assert out.shape == (m, n) and out.dtype == torch.bfloat16
    # Weights are never rounded to bf16: only the fp32 sum and the output rounding remain.
    torch.testing.assert_close(
        out.float(), _reference(x, codes, scales), atol=1e-2, rtol=8e-3
    )


@torch.inference_mode()
def test_gemv_strided_rows_and_out():
    gen = torch.Generator(device="cuda").manual_seed(3)
    x, codes, scales = _operands(4, 512, 1024, gen)
    wide = torch.zeros((4, 1536), dtype=torch.bfloat16, device="cuda")
    wide[:, 256:1280] = x
    out = torch.full((4, 640), float("nan"), dtype=torch.bfloat16, device="cuda")
    gemv(wide[:, 256:1280], codes, scales, out=out[:, :512])
    assert torch.equal(out[:, :512], gemv(x, codes, scales))
    assert out[:, 512:].isnan().all()


@pytest.mark.parametrize("m", [1, 2, 5, 8])
@torch.inference_mode()
def test_fused_silu_mul_bit_identical_to_silu_and_mul_then_gemv(m):
    # Qwen shared-expert down_proj per TP rank: K = 256, launched with K == the pass span.
    gen = torch.Generator(device="cuda").manual_seed(m)
    k, n = 256, 2048
    gate_up = (
        torch.randn((m, 2 * k), dtype=torch.bfloat16, device="cuda", generator=gen) * 4
    )
    _, codes, scales = _operands(m, n, k, gen)
    cfg = dict(tpr=16, rows=1, chunks=1, threads=128)

    fused = gemv(gate_up, codes, scales, silu_mul=True, **cfg)
    unfused = gemv(silu_and_mul(gate_up), codes, scales, **cfg)
    assert torch.equal(fused, unfused)


@torch.inference_mode()
def test_gemv_rejects_unsupported_shapes():
    gen = torch.Generator(device="cuda").manual_seed(0)
    x, codes, scales = _operands(9, 256, 512, gen)
    with pytest.raises(Exception):
        gemv(x, codes, scales)  # more than 8 rows
    x, codes, scales = _operands(2, 256, 384, gen)
    with pytest.raises(Exception):
        gemv(x, codes, scales)  # K not a multiple of the 256-wide pass
    x, codes, scales = _operands(2, 256, 512, gen)
    with pytest.raises(Exception):
        gemv(torch.cat([x, x], 1), codes, scales, silu_mul=True)  # K != pass span


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
