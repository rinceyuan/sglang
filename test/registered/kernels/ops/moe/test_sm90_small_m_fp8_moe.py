"""sm90_small_m_fp8_moe: the persistent block-FP8 MoE for a few tokens.

Outputs must match an FP32 reference with the Triton path's quantization points (including pairs
routed to no expert), be run-to-run identical, and survive CUDA graph replay.
"""

import random

import pytest
import torch

from sglang.srt.utils import is_sm90_supported
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    not is_sm90_supported() or torch.cuda.get_device_properties(0).multi_processor_count < 64,
    reason="SM90 with >= 64 SMs",
)

E, H, I, T = 64, 2048, 256, 8


def _fp8_weight(e, n, k, gen):
    w = torch.randn(e, n, k, device="cuda", generator=gen) * 0.05
    s = w.view(e, n // 128, 128, k // 128, 128).abs().amax(dim=(2, 4)) / 448.0
    q = (w.view(e, n // 128, 128, k // 128, 128) / s[:, :, None, :, None]).to(torch.float8_e4m3fn).view(e, n, k)
    return q, s.float().contiguous()


def _deq(q, s):
    e, n, k = q.shape
    return (q.float().view(e, n // 128, 128, k // 128, 128) * s[:, :, None, :, None]).view(e, n, k)


def _reference(x, w1, s1, w2, s2, ids, wts):
    """Block-FP8 MoE with the Triton path's quantization points, in FP32."""
    W1, W2 = _deq(w1, s1), _deq(w2, s2)

    def quant(v):  # per 128 group, e4m3
        g = v.view(-1, 128)
        sc = g.abs().amax(-1, keepdim=True).clamp_min(1e-10) / 448.0
        return ((g / sc).clamp(-448, 448).to(torch.float8_e4m3fn).float() * sc).view(v.shape)

    out = torch.zeros(x.shape[0], T, H, device="cuda")
    for m in range(x.shape[0]):
        xq = quant(x[m].float())
        for j in range(T):
            e = ids[m, j].item()
            if e < 0:
                continue
            h = (W1[e] @ xq).bfloat16().float()
            a = (torch.nn.functional.silu(h[:I]) * h[I:]).bfloat16().float()
            out[m, j] = wts[m, j] * (W2[e] @ quant(a))
    return out


@pytest.mark.parametrize("m", [1, 2, 4, 8])
def test_matches_reference_and_is_deterministic(m):
    from sglang.kernels.ops.moe.sm90_small_m_fp8_moe import sm90_small_m_fp8_moe

    gen = torch.Generator(device="cuda").manual_seed(m)
    random.seed(m)
    (w1, s1), (w2, s2) = _fp8_weight(E, 2 * I, H, gen), _fp8_weight(E, H, I, gen)
    x = (torch.randn(m, H, device="cuda", generator=gen) * 0.5).bfloat16()
    pool = random.sample(range(E), 12)  # verify rows share experts
    ids = torch.tensor([random.sample(pool, T) for _ in range(m)], device="cuda", dtype=torch.int32)
    if m > 1:
        ids[1, 3] = -1  # a pair routed to no local expert
    wts = torch.softmax(torch.randn(m, T, device="cuda", generator=gen), -1).float()

    out = sm90_small_m_fp8_moe(x, w1, w2, s1, s2, ids, wts).view(m, T, H).float()
    ref = _reference(x, w1, s1, w2, s2, ids, wts)
    rel = ((out - ref).norm() / ref.norm()).item()
    assert rel < 1e-2, rel
    if m > 1:
        assert out[1, 3].abs().max().item() == 0.0
    for _ in range(5):
        assert torch.equal(sm90_small_m_fp8_moe(x, w1, w2, s1, s2, ids, wts).view(m, T, H).float(), out)


def test_graph_replay_and_repeated_experts():
    from sglang.kernels.ops.moe.sm90_small_m_fp8_moe import sm90_small_m_fp8_moe

    gen = torch.Generator(device="cuda").manual_seed(7)
    layers = [(_fp8_weight(E, 2 * I, H, gen), _fp8_weight(E, H, I, gen)) for _ in range(3)]
    x = (torch.randn(4, H, device="cuda", generator=gen) * 0.5).bfloat16()
    # Random routing: a token may hit one expert twice, which must still give every pair its row.
    ids = torch.randint(0, E, (4, T), device="cuda", dtype=torch.int32, generator=gen)
    ids[0, 1] = ids[0, 0]
    wts = torch.softmax(torch.randn(4, T, device="cuda", generator=gen), -1).float()
    run = lambda: [sm90_small_m_fp8_moe(x, w1, w2, s1, s2, ids, wts) for (w1, s1), (w2, s2) in layers]
    eager = [o.clone() for o in run()]
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        outs = run()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    for a, b in zip(outs, eager):
        assert torch.equal(a, b)
    (w1, s1), (w2, s2) = layers[0]
    ref = _reference(x, w1, s1, w2, s2, ids, wts)
    rel = ((eager[0].view(4, T, H).float() - ref).norm() / ref.norm()).item()
    assert rel < 1e-2, rel
