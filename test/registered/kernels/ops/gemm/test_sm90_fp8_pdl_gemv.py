# SPDX-License-Identifier: Apache-2.0
"""Parity, row independence, CUDA graph and dispatch tests for the SM90 block-FP8 PDL GEMV."""

import sys

import pytest
import torch

from sglang.kernels.ops.gemm.sm90_fp8_pdl_gemv import sm90_fp8_pdl_gemv, use_sm90_fp8_pdl_gemv
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

if not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)):
    pytest.skip("SM90 required", allow_module_level=True)


def _quant(n, k, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn((n, k), device="cuda", generator=gen) * 0.02
    blocks = w.view(n // 128, 128, k // 128, 128)
    scale = blocks.abs().amax(dim=(1, 3), keepdim=True) / 448.0
    q = (blocks / scale).to(torch.float8_e4m3fn).view(n, k)
    return q, scale.view(n // 128, k // 128).contiguous()


def _dequant(q, scale):
    n, k = q.shape
    return (q.float().view(n // 128, 128, k // 128, 128) * scale[:, None, :, None]).view(n, k)


# Qwen4 decode shapes: GDN in_proj_qkvz, attention qkv, a K = 4096 projection, out_proj.
@pytest.mark.parametrize("n,k", [(6144, 2048), (4608, 2048), (2048, 4096), (2048, 2048), (1024, 512)])
@pytest.mark.parametrize("rows", [1, 4, 9, 16])
@torch.inference_mode()
def test_fp8_gemv_parity_and_row_independence(n: int, k: int, rows: int):
    q, scale = _quant(n, k, n + k)
    x = torch.randn((rows, k), dtype=torch.bfloat16, device="cuda")
    assert use_sm90_fp8_pdl_gemv(x, q, scale)
    out = sm90_fp8_pdl_gemv(x, q, scale)
    ref = x.float() @ _dequant(q, scale).t()
    torch.testing.assert_close(out.float(), ref, rtol=1e-2, atol=2e-3)
    # A row's output does not depend on the other rows.
    assert torch.equal(sm90_fp8_pdl_gemv(x[:1], q, scale), out[:1])


@pytest.mark.parametrize("rows", [1, 4])
@torch.inference_mode()
def test_fp8_gemv_cuda_graph(rows: int):
    q, scale = _quant(6144, 2048, 7)
    x = torch.randn((rows, 2048), dtype=torch.bfloat16, device="cuda")
    out = torch.empty((rows, 6144), dtype=torch.bfloat16, device="cuda")
    expected = sm90_fp8_pdl_gemv(x, q, scale)
    sm90_fp8_pdl_gemv(x, q, scale, out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sm90_fp8_pdl_gemv(x, q, scale, out)
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, expected)


# The staged variant (whole weight share in shared memory before the PDL wait) computes each tile
# like the tiled kernel; 8192 rows exceed its per-SM tiles and fall back.
@pytest.mark.parametrize("n", [6144, 4608, 2048, 8192])
@pytest.mark.parametrize("rows", [1, 4, 9, 16])
@torch.inference_mode()
def test_fp8_gemv_staged_matches_tiled(n: int, rows: int):
    q, scale = _quant(n, 2048, n + rows)
    x = torch.randn((rows, 2048), dtype=torch.bfloat16, device="cuda")
    expected = sm90_fp8_pdl_gemv(x, q, scale)
    out = torch.empty_like(expected)
    sm90_fp8_pdl_gemv(x, q, scale, out, variant=2)
    torch.cuda.synchronize()
    assert torch.equal(out, expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sm90_fp8_pdl_gemv(x, q, scale, out, variant=2)
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, expected)


def test_fp8_gemv_rejects_unsupported_operands():
    q, scale = _quant(256, 2048, 1)
    x = torch.randn((4, 2048), dtype=torch.bfloat16, device="cuda")
    assert not use_sm90_fp8_pdl_gemv(x.float(), q, scale)
    assert not use_sm90_fp8_pdl_gemv(torch.randn((17, 2048), dtype=torch.bfloat16, device="cuda"), q, scale)
    assert not use_sm90_fp8_pdl_gemv(x, q, scale.t().contiguous())
    q3, s3 = _quant(256, 384, 1)
    assert not use_sm90_fp8_pdl_gemv(torch.randn((4, 384), dtype=torch.bfloat16, device="cuda"), q3, s3)


@torch.inference_mode()
def test_decode_dispatch_takes_wide_layers_only(monkeypatch):
    from sglang.srt.environ import envs
    from sglang.srt.layers.quantization import unquant

    def layer(n):
        mod = torch.nn.Module()
        mod.weight = torch.nn.Parameter(torch.empty((n, 2048), dtype=torch.bfloat16, device="cuda"), requires_grad=False)
        mod.prefill_fp8_weight = _quant(n, 2048, n)
        return mod

    x = torch.randn((4, 2048), dtype=torch.bfloat16, device="cuda")
    monkeypatch.setattr(unquant, "_sm90_pdl_gemv_rows", 4)
    assert unquant._decode_fp8_gemv_eligible(layer(4608), x)
    assert not unquant._decode_fp8_gemv_eligible(layer(2048), x)  # stays on the BF16 PDL GEMV
    assert not unquant._decode_fp8_gemv_eligible(layer(4608), torch.randn((8, 2048), dtype=torch.bfloat16, device="cuda"))
    with envs.SGLANG_SM90_FP8_DECODE_GEMV.override(False):
        assert not unquant._decode_fp8_gemv_eligible(layer(4608), x)
    monkeypatch.setattr(unquant, "_sm90_pdl_gemv_rows", 0)
    assert not unquant._decode_fp8_gemv_eligible(layer(4608), x)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
