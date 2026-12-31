"""sparse_q_sample: the fused sparse draft proposal agrees with the PyTorch expression it replaces."""

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _reference(v, ids, temperatures, sharpen, top_ks, top_ps, noise):
    kmax = v.shape[1]
    probs = torch.softmax(v / (temperatures.view(-1, 1) * sharpen), dim=-1)
    if top_ks is not None:
        keep = torch.arange(kmax, device=v.device).view(1, -1) < top_ks.view(
            -1, 1
        ).clamp(1, kmax)
        probs = torch.where(keep, probs, torch.zeros_like(probs))
    if top_ps is not None:
        pn = probs / probs.sum(-1, keepdim=True).clamp_min(1e-20)
        keep = (pn.cumsum(-1) - pn) < top_ps.view(-1, 1)
        probs = torch.where(keep, probs, torch.zeros_like(probs))
    probs = probs / probs.sum(-1, keepdim=True).clamp_min(1e-20)
    off = (probs / noise.clamp_min(torch.finfo(torch.float32).tiny)).argmax(
        -1, keepdim=True
    )
    if top_ks is not None:
        off = torch.where((top_ks <= 1).view(-1, 1), torch.zeros_like(off), off)
    return probs, probs.gather(1, off), ids.gather(1, off)


@pytest.mark.parametrize("rows", [1, 4, 9])
@pytest.mark.parametrize("top_k", [None, "int32", "int64"])
@pytest.mark.parametrize("top_p", [None, 0.95, 0.3])
@pytest.mark.parametrize("sharpen", [0.8, 1.0])
def test_matches_reference(rows, top_k, top_p, sharpen):
    from sglang.kernels.ops.sampling.sparse_q_sample import sparse_q_sample

    gen = torch.Generator(device="cuda").manual_seed(rows * 7 + len(str(top_k)))
    v = (torch.randn(rows, 64, device="cuda", generator=gen) * 3).sort(
        -1, descending=True
    )[0]
    ids = torch.randperm(65536, device="cuda", generator=gen)[: rows * 64].view(
        rows, 64
    )
    temperatures = torch.rand(rows, device="cuda", generator=gen) + 0.3
    ks = None
    if top_k is not None:
        dtype = torch.int32 if top_k == "int32" else torch.int64
        ks = torch.tensor([1, 20, 64, 100, 0, 7, 2, 40, 3][:rows], dtype=dtype)
        ks = ks.cuda()
    ps = None if top_p is None else torch.full((rows,), top_p, device="cuda")
    for trial in range(20):
        noise = torch.empty(rows, 64, device="cuda").exponential_(1.0, generator=gen)
        packed, q_x, x = sparse_q_sample(v, ids, temperatures, sharpen, ks, ps, noise)
        probs, ref_q_x, ref_x = _reference(v, ids, temperatures, sharpen, ks, ps, noise)
        torch.testing.assert_close(packed[:, :64], probs, rtol=2e-6, atol=1e-9)
        assert torch.equal(packed[:, 64:], ids.float())
        assert torch.equal(x, ref_x), trial
        torch.testing.assert_close(q_x, ref_q_x, rtol=2e-6, atol=1e-9)


def test_draft_proposal_unchanged(monkeypatch):
    """_sample_sparse_draft_q draws the same proposal as the unfused expression from the same RNG state."""
    import sglang.kernels.ops.sampling.sparse_q_sample as fused
    from sglang.srt.speculative import spec_utils

    gen = torch.Generator(device="cuda").manual_seed(3)
    rows = 4
    logits = torch.randn(rows, 65536, device="cuda", generator=gen) * 4
    temperatures = torch.full((rows, 1), 0.7, device="cuda")
    ks = torch.tensor([20, 1, 64, 5], dtype=torch.int32, device="cuda")
    ps = torch.tensor([0.95, 1.0, 0.8, 0.5], device="cuda")

    def run():
        torch.manual_seed(11)
        return spec_utils._sample_sparse_draft_q(
            logits,
            temperatures,
            ks,
            ps,
            sampling_seeds=None,
            positions=None,
            draft_step=0,
        )

    packed, q_x, x = run()
    monkeypatch.setattr(fused, "can_sparse_q_sample", lambda *a, **k: False)
    ref_packed, ref_q_x, ref_x = run()
    torch.testing.assert_close(packed, ref_packed, rtol=2e-6, atol=1e-9)
    assert torch.equal(x, ref_x)
    torch.testing.assert_close(q_x, ref_q_x, rtol=2e-6, atol=1e-9)


def test_graphed_wrapper_runs_the_fused_proposal_directly():
    """The fused proposal skips the per-shape graph (its input copies and output clones cost more)."""
    from sglang.srt.speculative import spec_utils

    rows = 2
    logits = torch.randn(rows, 4096, device="cuda")
    temperatures = torch.ones(rows, 1, device="cuda")
    ks = torch.full((rows,), 20, dtype=torch.int32, device="cuda")
    spec_utils._SPARSE_Q_GRAPHS.clear()
    for _ in range(4):
        torch.manual_seed(5)
        packed, q_x, x = spec_utils._sample_sparse_draft_q_graphed(
            logits,
            temperatures,
            ks,
            None,
            sampling_seeds=None,
            positions=None,
            draft_step=0,
        )
    assert not spec_utils._SPARSE_Q_GRAPHS
    torch.manual_seed(5)
    ref = spec_utils._sample_sparse_draft_q(
        logits,
        temperatures,
        ks,
        None,
        sampling_seeds=None,
        positions=None,
        draft_step=0,
    )
    assert torch.equal(packed, ref[0]) and torch.equal(x, ref[2])
