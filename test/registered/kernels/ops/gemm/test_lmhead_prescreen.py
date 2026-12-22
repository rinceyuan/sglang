# SPDX-License-Identifier: Apache-2.0
"""Exact greedy lm_head via the INT8 pre-screen: the quantization bound the screen relies
on, exact rescoring of every candidate, and the full-recompute fallback on overflow."""

import sys

import pytest
import torch

from sglang.kernels.ops.gemm.lmhead_prescreen import (
    CAP,
    CAP_TOPK,
    GROUP,
    greedy_lm_head,
    quantize,
    supports,
    topk_lm_head,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _head(n, k, gen):
    w = torch.randn((n, k), device="cuda", generator=gen) * 0.02
    w[:, :GROUP] *= 10  # uneven group magnitudes
    return w.bfloat16()


@torch.inference_mode()
def test_quantize_error_is_at_most_half_a_step():
    gen = torch.Generator(device="cuda").manual_seed(0)
    w = _head(4096, 1024, gen)
    w[1, :GROUP] = 0
    codes, scales = quantize(w)
    assert codes.dtype == torch.uint8 and scales.dtype == torch.bfloat16
    assert codes.min() >= 1 and codes.max() <= 255
    s = scales.float().repeat_interleave(GROUP, dim=1)
    deq = (codes.int() - 128).float() * s
    assert ((w.float() - deq).abs() <= 0.5 * s).all()


@pytest.mark.parametrize("n", [1000, 8192])
@pytest.mark.parametrize("m", [1, 3, 8, 16])
@torch.inference_mode()
def test_candidates_are_rescored_exactly_and_hold_the_argmax(m, n):
    gen = torch.Generator(device="cuda").manual_seed(m * n)
    k = 2048
    w = _head(n, k, gen)
    x = torch.randn((m, k), device="cuda", generator=gen).bfloat16()
    codes, scales = quantize(w)
    assert supports(x, w)

    out = greedy_lm_head(x, w, codes, scales)
    ref = x.double() @ w.double().T

    cand = torch.isfinite(out.float())
    assert out.dtype == torch.bfloat16 and out.shape == (m, n)
    assert (cand.sum(-1) >= 1).all() and (cand.sum(-1) <= CAP).all()
    assert (out.float()[~cand] == float("-inf")).all()
    # Candidates hold the bf16 rounding of their exact logit (fp32 sum order aside).
    torch.testing.assert_close(
        out.float()[cand], ref.float()[cand], atol=1e-3, rtol=8e-3
    )
    # Every token at the reference maximum survives the screen ...
    best = ref.argmax(-1, keepdim=True)
    assert cand.gather(1, best).all()
    # ... so the greedy pick is the reference argmax up to bf16 output rounding.
    pick = out.float().argmax(-1, keepdim=True)
    gap = ref.gather(1, best) - ref.gather(1, pick)
    assert (gap <= ref.abs().amax(-1, keepdim=True) * 2.0**-7).all()


@torch.inference_mode()
def test_writes_into_a_strided_out_buffer():
    gen = torch.Generator(device="cuda").manual_seed(2)
    w = _head(2048, 1024, gen)
    x = torch.randn((4, 1024), device="cuda", generator=gen).bfloat16()
    codes, scales = quantize(w)
    buf = torch.zeros((4, 3000), dtype=torch.bfloat16, device="cuda")
    out = greedy_lm_head(x, w, codes, scales, out=buf[:, :2048])
    assert out.data_ptr() == buf.data_ptr()
    assert torch.equal(buf[:, :2048], greedy_lm_head(x, w, codes, scales))
    assert (buf[:, 2048:] == 0).all()


@torch.inference_mode()
def test_more_than_cap_candidates_falls_back_to_the_full_head():
    # Identical rows tie everywhere: every token is a candidate.
    gen = torch.Generator(device="cuda").manual_seed(3)
    n, k = 4 * CAP, 1024
    w = _head(1, k, gen).expand(n, k).contiguous()
    w[: n // 2] += _head(n // 2, k, gen) * 1e-3
    x = torch.randn((2, k), device="cuda", generator=gen).bfloat16()
    codes, scales = quantize(w)

    out = greedy_lm_head(x, w, codes, scales)
    assert torch.isfinite(out.float()).all()
    torch.testing.assert_close(
        out.float(), (x.float() @ w.float().T), atol=2e-2, rtol=8e-3
    )


def test_supports():
    w = torch.empty((512, 256), dtype=torch.bfloat16, device="cuda")
    x = torch.empty((4, 256), dtype=torch.bfloat16, device="cuda")
    assert supports(x, w)
    assert not supports(torch.empty((17, 256), dtype=torch.bfloat16, device="cuda"), w)
    assert not supports(x.half(), w.half())
    assert not supports(x[:, :192], w[:, :192])  # K % 128 != 0
    assert not supports(x.cpu(), w.cpu())


@pytest.mark.parametrize("top_k", [1, 20, 64])
@pytest.mark.parametrize("m", [1, 4, 16])
@torch.inference_mode()
def test_topk_lm_head_exact_top_k_and_finite_tail(m, top_k):
    gen = torch.Generator(device="cuda").manual_seed(100 * m + top_k)
    n, k = 8192, 2048
    w = _head(n, k, gen)
    # Mix random noise with head-row directions to produce realistic sharp logits.
    dirs = w[torch.randint(0, n, (m, 4), device="cuda", generator=gen)].float().mean(1)
    x = (
        torch.randn((m, k), device="cuda", generator=gen) * 0.5
        + dirs / dirs.norm(dim=-1, keepdim=True) * (k**0.5) * 0.5
    )
    x = (x / x.pow(2).mean(-1, keepdim=True).sqrt() * 2.0).bfloat16()
    codes, scales = quantize(w)

    out = topk_lm_head(x, w, codes, scales, top_k=top_k)
    ref = (x @ w.T).float()

    assert out.dtype == torch.bfloat16 and out.shape == (m, n)
    assert torch.isfinite(out.float()).all()
    ref_v, ref_i = ref.topk(top_k, dim=-1)
    out_v, out_i = out.float().topk(top_k, dim=-1)
    # Every top-k value matches the bf16 reference within 1 bf16 ulp (fp32 sum order).
    torch.testing.assert_close(out_v, ref_v, atol=2e-2, rtol=8e-3)
    # Tail preserves the INT8 approximation (within the quantization bound), not -inf.
    assert (out.float() - ref).abs().max() < 2.0


@torch.inference_mode()
def test_topk_lm_head_tp2_shards_preserve_global_top_k():
    gen = torch.Generator(device="cuda").manual_seed(7)
    n, k, top_k = 16384, 2048, 32
    w = _head(n, k, gen)
    dirs = w[torch.randint(0, n, (4, 6), device="cuda", generator=gen)].float().mean(1)
    x = (
        torch.randn((4, k), device="cuda", generator=gen) * 0.4
        + dirs / dirs.norm(dim=-1, keepdim=True) * (k**0.5) * 0.6
    )
    x = (x / x.pow(2).mean(-1, keepdim=True).sqrt() * 2.5).bfloat16()
    shards = w.chunk(2, dim=0)
    outs = []
    for sh in shards:
        sh = sh.contiguous()
        c, s = quantize(sh)
        outs.append(topk_lm_head(x, sh, c, s, top_k=top_k))
    combined = torch.cat(outs, dim=-1).float()
    ref = (x @ w.T).float()
    torch.testing.assert_close(
        combined.topk(top_k, dim=-1).values,
        ref.topk(top_k, dim=-1).values,
        atol=2e-2,
        rtol=8e-3,
    )


@torch.inference_mode()
def test_topk_lm_head_overflow_falls_back_to_full_bf16():
    gen = torch.Generator(device="cuda").manual_seed(9)
    n, k = 2 * CAP_TOPK, 1024
    w = _head(1, k, gen).expand(n, k).contiguous()
    w[: n // 2] += _head(n // 2, k, gen) * 1e-3
    x = torch.randn((2, k), device="cuda", generator=gen).bfloat16()
    codes, scales = quantize(w)

    out = topk_lm_head(x, w, codes, scales, top_k=20)
    assert torch.isfinite(out.float()).all()
    torch.testing.assert_close(out.float(), (x @ w.T).float(), atol=2e-2, rtol=8e-3)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


@pytest.mark.parametrize("m", [1, 4, 8])
@torch.inference_mode()
def test_draft_proposal_unchanged_by_topk_prescreen(m, monkeypatch):
    """SGLANG_DRAFT_LM_HEAD_PRESCREEN: a chain draft reads only the top-64 logits (argmax, or
    the sparse q), so the pre-screened head must propose what the bf16 head proposes."""
    from sglang.srt.environ import envs
    from sglang.srt.speculative.spec_utils import _DRAFT_Q_KMAX, _sample_sparse_draft_q

    monkeypatch.setattr(envs.SGLANG_DRAFT_Q_SHARPEN, "get", lambda: 0.8)
    gen = torch.Generator(device="cuda").manual_seed(100 + m)
    n, k = 12288, 2048
    w = _head(n, k, gen)
    x = torch.randn((m, k), device="cuda", generator=gen).bfloat16()
    codes, scales = quantize(w)
    ref = torch.nn.functional.linear(x, w)
    out = topk_lm_head(x, w, codes, scales, _DRAFT_Q_KMAX)

    assert torch.equal(out.float().argmax(-1), ref.float().argmax(-1))
    temps = torch.full((m,), 0.9, device="cuda")
    top_ks = torch.full((m,), 20, dtype=torch.int32, device="cuda")
    top_ps = torch.full((m,), 0.95, device="cuda")
    seeds = torch.arange(m, device="cuda", dtype=torch.int64) + 7
    pos = torch.arange(m, device="cuda", dtype=torch.int64) + 100
    q_ref, _, x_ref = _sample_sparse_draft_q(
        ref, temps, top_ks, top_ps, sampling_seeds=seeds, positions=pos, draft_step=1
    )
    q_out, _, x_out = _sample_sparse_draft_q(
        out, temps, top_ks, top_ps, sampling_seeds=seeds, positions=pos, draft_step=1
    )
    kmax = _DRAFT_Q_KMAX

    def dense(q):  # order-free: ties in the top-64 may sort either way
        d = torch.zeros((m, n), device="cuda")
        return d.scatter_add_(1, q[:, kmax:].long(), q[:, :kmax])

    torch.testing.assert_close(dense(q_out), dense(q_ref), rtol=0, atol=2e-3)
    for xo in (
        x_out,
        x_ref,
    ):  # both proposals are draws with q > 0 from the same support
        assert (dense(q_ref).gather(1, xo.long()) > 0).all()
