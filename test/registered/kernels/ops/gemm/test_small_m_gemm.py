# SPDX-License-Identifier: Apache-2.0
"""Small-M (<= 16 rows) Triton GEMMs for decode / spec-verify batches: compressed-tensors
W8A16 (int8, group 128) and bf16, on both the CUDA-core FMA and tensor-core variants."""

import sys

import pytest
import torch

from sglang.kernels.ops.gemm import bf16_small_m
from sglang.kernels.ops.gemm.w8a16_small_m import GROUP, supports, w8a16_small_m_gemm
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _w8a16_operands(n: int, k: int, gen: torch.Generator, device="cuda"):
    codes = torch.randint(
        0, 256, (n, k), dtype=torch.uint8, device=device, generator=gen
    )
    scales = (
        torch.rand((n, k // GROUP), device=device, generator=gen) * 2e-3 + 1e-3
    ).to(torch.bfloat16)
    return codes, scales


def _w8a16_reference(x, codes, scales):
    w = (codes.int() - 128).float() * scales.float().repeat_interleave(GROUP, dim=1)
    return x.float() @ w.T


def test_checkpoint_int32_words_view_as_codes():
    # compressed-tensors packs four 8-bit codes (offset 128) into each int32, lowest
    # byte first (what CompressedTensorsWNA16.dequantize_weight decodes); the small-M
    # path reads the same storage as [N, K] uint8 codes.
    gen = torch.Generator().manual_seed(0)
    codes = torch.randint(0, 256, (8, 256), dtype=torch.int64, generator=gen)
    words = (codes.view(8, 64, 4) << torch.arange(0, 32, 8)).sum(-1)
    packed = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)

    shifts = torch.arange(0, 32, 8, dtype=torch.int32)
    decoded = ((packed.unsqueeze(-1) >> shifts) & 0xFF).reshape(8, 256)
    assert torch.equal(decoded.long(), codes)
    assert torch.equal(packed.view(torch.uint8).long(), codes)


@needs_cuda
@pytest.mark.parametrize(
    "n,k",
    [
        (256, 2048),  # FMA variant (<= 4 rows, small weight)
        (250, 1024),  # FMA variant, N not a multiple of its 4-row tile
        (512, 640),  # K not a multiple of the FMA K tile: tensor-core variant
        (1024, 256),  # tensor-core variant, K <= 512
        (4096, 2048),  # tensor-core variant, large weight
    ],
)
@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 8, 16])
@torch.inference_mode()
def test_w8a16_small_m_matches_reference(m: int, n: int, k: int):
    gen = torch.Generator(device="cuda").manual_seed(1000 * m + n + k)
    codes, scales = _w8a16_operands(n, k, gen)
    assert supports(codes, scales)
    x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda", generator=gen)

    out = w8a16_small_m_gemm(x, codes, scales)

    assert out.shape == (m, n) and out.dtype == torch.bfloat16
    ref = _w8a16_reference(x, codes, scales)
    # The tensor-core variant rounds the dequantized weights to bf16 before the dot.
    torch.testing.assert_close(
        out.float(), ref, atol=0.015 * ref.std().item(), rtol=1e-2
    )


@needs_cuda
def test_w8a16_supports_rejects_unsupported_layouts():
    gen = torch.Generator(device="cuda").manual_seed(0)
    codes, scales = _w8a16_operands(64, 256, gen)
    assert not supports(codes[:, :192], scales[:, :1])  # strided codes
    assert not supports(codes, scales.float())
    assert not supports(codes, scales[:, :1])
    assert not supports(codes.view(torch.int8), scales)


@needs_cuda
@pytest.mark.parametrize(
    "n,k",
    [
        (512, 2048),  # FMA variant
        (4, 8192),  # FMA variant, tiny N
        (4096, 1024),  # FMA variant at one row, tensor-core variant otherwise
        (2048, 256),  # tensor-core variant, K <= 256
        (1024, 4096),  # tensor-core variant, K >= 4096
        (1000, 1024),  # N not a multiple of any tile
    ],
)
@pytest.mark.parametrize("m", [1, 2, 4, 5, 8, 16])
@torch.inference_mode()
def test_bf16_small_m_matches_reference(m: int, n: int, k: int):
    gen = torch.Generator(device="cuda").manual_seed(1000 * m + n + k)
    x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda", generator=gen)
    w = torch.randn((n, k), dtype=torch.bfloat16, device="cuda", generator=gen) * 0.05
    assert bf16_small_m.applies(x, w)

    ref = x.float() @ w.float().T
    torch.testing.assert_close(
        bf16_small_m.gemm(x, w).float(), ref, atol=3e-2, rtol=1e-2
    )

    out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    assert bf16_small_m.gemm(x, w, out=out) is out
    torch.testing.assert_close(out.float(), ref, atol=3e-2, rtol=1e-2)


@needs_cuda
@torch.inference_mode()
def test_bf16_small_m_keeps_leading_dims():
    gen = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn((2, 3, 512), dtype=torch.bfloat16, device="cuda", generator=gen)
    w = torch.randn((256, 512), dtype=torch.bfloat16, device="cuda", generator=gen)
    assert bf16_small_m.applies(x, w)
    out = bf16_small_m.gemm(x, w)
    assert out.shape == (2, 3, 256)
    torch.testing.assert_close(
        out.float(), x.float() @ w.float().T, atol=1e-1, rtol=1e-2
    )


@needs_cuda
def test_bf16_small_m_applies_only_to_small_bf16_batches():
    w = torch.empty((256, 512), dtype=torch.bfloat16, device="cuda")
    x = torch.empty((4, 512), dtype=torch.bfloat16, device="cuda")
    assert bf16_small_m.applies(x, w)
    assert not bf16_small_m.applies(torch.empty_like(x).repeat(5, 1), w)  # 20 rows
    assert not bf16_small_m.applies(x.half(), w.half())
    assert not bf16_small_m.applies(x[:, :480], w[:, :480])  # K % 64 != 0
    assert not bf16_small_m.applies(x, w.t().contiguous().t())  # column-major weight
    big = torch.empty((32768, 2048), dtype=torch.bfloat16, device="cuda")
    assert not bf16_small_m.applies(
        torch.empty((1, 2048), dtype=torch.bfloat16, device="cuda"), big
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
