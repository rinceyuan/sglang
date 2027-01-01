"""small_row_topk: exact, sorted top-k of a few long rows, ties broken toward the lower column."""

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _reference(x, k):
    """Sort by (value desc, column asc) on the order-preserving bit pattern."""
    u = x.contiguous().view(torch.int32).long() & 0xFFFFFFFF
    key = torch.where(u >= 0x80000000, u ^ 0xFFFFFFFF, u | 0x80000000)
    col = torch.arange(x.shape[1], device=x.device).expand_as(key)
    order = (key * (1 << 20) - col).argsort(dim=-1, descending=True)[:, :k]
    return x.gather(1, order), order


@pytest.mark.parametrize("rows", [1, 4, 9])
@pytest.mark.parametrize("n", [64, 2047, 65536, 124160, 248320])
@pytest.mark.parametrize("k", [1, 20, 64])
def test_matches_total_order(rows, n, k):
    from sglang.kernels.ops.sampling.small_row_topk import (
        can_small_row_topk,
        small_row_topk,
    )

    gen = torch.Generator(device="cuda").manual_seed(rows * n + k)
    # bf16-rounded logits: many exact ties, also at the k-th place
    x = (
        (torch.randn(rows, n + 3, device="cuda", generator=gen) * 4)
        .bfloat16()
        .float()[:, :n]
    )
    x[0, :5] = float("-inf")
    assert can_small_row_topk(x, k)
    vals, ids = small_row_topk(x, k)  # int64 ids, like flashinfer.top_k
    ref_v, ref_i = _reference(x, k)
    assert torch.equal(vals, ref_v)
    assert torch.equal(ids, ref_i)


@pytest.mark.parametrize("n,k", [(2049, 7), (4097, 64), (5000, 20)])
def test_short_last_chunk(n, k):
    """A last 2048-column chunk with fewer than k columns (the sorting-network rows)."""
    from sglang.kernels.ops.sampling.small_row_topk import small_row_topk

    gen = torch.Generator(device="cuda").manual_seed(n + k)
    x = (torch.randn(2, n, device="cuda", generator=gen) * 4).bfloat16().float()
    x[1, -1] = 100.0
    vals, ids = small_row_topk(x, k)
    ref_v, ref_i = _reference(x, k)
    assert torch.equal(vals, ref_v)
    assert torch.equal(ids, ref_i)


def test_all_equal_row_and_graph_replay():
    from sglang.kernels.ops.sampling.small_row_topk import small_row_topk

    x = torch.zeros(2, 70000, device="cuda")
    x[1, 12345] = 1.0
    out = small_row_topk(x, 64, ids_dtype=torch.int32)
    assert torch.equal(out[1][0], torch.arange(64, device="cuda", dtype=torch.int32))
    assert out[1][1, 0].item() == 12345 and torch.equal(
        out[1][1, 1:].long(), torch.arange(63, device="cuda")
    )
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        res = small_row_topk(x, 64, ids_dtype=torch.int32)
    x.copy_(torch.randn_like(x))
    g.replay()
    torch.cuda.synchronize()
    ref_v, ref_i = _reference(x, 64)
    assert torch.equal(res[0], ref_v) and torch.equal(res[1].long(), ref_i)
