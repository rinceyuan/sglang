"""QSA decode-side sparse attention through FA3 paged attention on SM90.

The FA3 path must attend exactly the valid entries of each top-k row, survive CUDA
graph replay with new inputs, and be taken only on SM90 with a bf16 KV pool.
"""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa_backend_module
from sglang.srt.layers.attention.qsa.kernel import triton_expand_qsa_block_indices
from sglang.srt.layers.attention.qsa.sparse_attn import (
    qwen_sparse_fa3_page_table_from_blocks_triton,
    qwen_sparse_fa3_page_table_triton,
)
from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
from sglang.srt.utils import is_sm90_supported
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.mem_cache_utils import routed

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(not is_sm90_supported(), reason="SM90-only path")

TOPK = 2051  # 512 blocks x compress ratio 4, plus the 3-token uncompressed tail
DRAFT_TOPK = TOPK + 4  # MTP draft decode: frozen selection + steps + 1 drafted slots
Q_HEADS, KV_HEADS, HEAD_DIM = 16, 2, 256
POOL_SLOTS = 1 << 16
MAX_CONTEXT = 40000


@pytest.fixture(autouse=True)
def _fresh_resolver():
    # SM90 defaults to split-K decode; these tests pin the FA3 path.
    from sglang.srt.environ import envs

    qsa_backend_module._resolve_fa3_sparse_decode.cache_clear()
    qsa_backend_module._splitk_sparse_decode.cache_clear()
    with envs.SGLANG_QSA_SM90_SPLITK_DECODE.override(False):
        yield
    qsa_backend_module._resolve_fa3_sparse_decode.cache_clear()
    qsa_backend_module._splitk_sparse_decode.cache_clear()


def _make_backend(k_pool, v_pool, req_to_token, graph_rows=0):
    backend = QwenSparseAttnBackend.__new__(QwenSparseAttnBackend)
    backend.token_to_kv_pool = routed(
        SimpleNamespace(
            get_key_buffer=lambda _: k_pool, get_value_buffer=lambda _: v_pool
        )
    )
    backend.req_to_token_pool = SimpleNamespace(req_to_token=req_to_token)
    backend.qsa_profile = None
    backend.forward_metadata = None
    backend._cuda_graph_max_tokens = graph_rows
    backend._fa2_scratch = {}
    backend._fa2_graph_scratch = {}
    backend._fa3_page_tables = {}
    backend._fa3_scheduler_cache = None
    return backend


def _metadata(seq_lens, row_req, is_cuda_graph=False):
    rows = seq_lens.numel()
    device = seq_lens.device
    return SimpleNamespace(
        sequence_lengths=seq_lens,
        row_req_pool_indices=row_req,
        is_cuda_graph=is_cuda_graph,
        topk_valid_counts=torch.zeros(rows, dtype=torch.int32, device=device),
        fa2_cu_seqlens_k=torch.zeros(rows + 1, dtype=torch.int32, device=device),
        fa2_cu_seqlens_q=torch.arange(rows + 1, dtype=torch.int32, device=device),
    )


def _layer(layer_id=0):
    return SimpleNamespace(
        layer_id=layer_id,
        tp_q_head_num=Q_HEADS,
        head_dim=HEAD_DIM,
        scaling=HEAD_DIM**-0.5,
    )


def _pool(seed, dtype=torch.bfloat16):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    shape = (POOL_SLOTS, KV_HEADS, HEAD_DIM)
    k = torch.randn(shape, generator=gen, device="cuda").to(dtype)
    v = torch.randn(shape, generator=gen, device="cuda").to(dtype)
    return k, v


def _req_to_token(num_reqs, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return (
        torch.randperm(POOL_SLOTS, generator=gen, device="cuda")[
            : num_reqs * MAX_CONTEXT // 8
        ]
        .repeat(8)
        .reshape(num_reqs, MAX_CONTEXT)
        .to(torch.int32)
    )


def _selection(context, width, gen):
    """Valid-first row of a QSA selection: sorted positions below ``context``, -1 after."""
    row = torch.full((width,), -1, dtype=torch.int32)
    n = min(context, TOPK)
    row[:n] = torch.randperm(context, generator=gen)[:n].sort().values
    return row


def _decode_rows(contexts, rows_per_req, seed):
    """Decode (1 row per request) or verify (4 causal rows per request) layout."""
    gen = torch.Generator().manual_seed(seed)
    indices, seq_lens, row_req = [], [], []
    for req, context in enumerate(contexts):
        for r in range(rows_per_req):
            length = context - rows_per_req + 1 + r
            indices.append(_selection(length, TOPK, gen))
            seq_lens.append(length)
            row_req.append(req + 1)
    return (
        torch.stack(indices).cuda(),
        torch.tensor(seq_lens, dtype=torch.int32, device="cuda"),
        torch.tensor(row_req, dtype=torch.int32, device="cuda"),
    )


def _draft_decode_rows(contexts, seed):
    """MTP draft decode rows: the draft-extend selection of the capture position
    (valid first, then -1) followed by the drafted positions, -1 past the query."""
    gen = torch.Generator().manual_seed(seed)
    indices, seq_lens, row_req = [], [], []
    for req, context in enumerate(contexts):
        row = _selection(context, DRAFT_TOPK, gen)
        drafted = 2  # tokens drafted since the capture, including the query
        row[TOPK : TOPK + drafted] = torch.arange(context, context + drafted)
        indices.append(row)
        seq_lens.append(context + drafted)
        row_req.append(req + 1)
    return (
        torch.stack(indices).cuda(),
        torch.tensor(seq_lens, dtype=torch.int32, device="cuda"),
        torch.tensor(row_req, dtype=torch.int32, device="cuda"),
    )


def _reference(q, k_pool, v_pool, req_to_token, indices, seq_lens, row_req, scale):
    """fp32 attention of each row over its valid entries."""
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    group = Q_HEADS // KV_HEADS
    for row in range(indices.shape[0]):
        pos = indices[row].long()
        pos = pos[(pos >= 0) & (pos < seq_lens[row])]
        slots = req_to_token[row_req[row].long(), pos].long()
        k = k_pool[slots].float().repeat_interleave(group, dim=1)
        v = v_pool[slots].float().repeat_interleave(group, dim=1)
        scores = torch.einsum("hd,khd->hk", q[row].float(), k) * scale
        out[row] = torch.einsum("hk,khd->hd", scores.softmax(-1), v)
    return out


def _run(backend, q, indices, seq_lens, row_req, is_cuda_graph=False):
    backend.forward_metadata = _metadata(seq_lens, row_req, is_cuda_graph)
    batch = SimpleNamespace(req_pool_indices=None)
    out = backend._forward_paged_attention(q, _layer(), batch, indices)
    return out.view(q.shape)


def _check(out, ref):
    # FA3 rounds the softmax weights to bf16 before P @ V; measured on H200, that
    # costs up to ~2.6e-3 on outputs near zero, so atol keeps a 2x margin.
    torch.testing.assert_close(out.float(), ref, atol=5e-3, rtol=2e-2)


@pytest.mark.parametrize(
    "layout,contexts",
    [
        ("decode", [7, 900, 2051, 2052, 5000, 33000]),
        ("draft_decode", [40, 1500, 2049, 30000]),
    ],
)
def test_fa3_paged_matches_reference(layout, contexts):
    k_pool, v_pool = _pool(seed=1)
    req_to_token = _req_to_token(len(contexts) + 1, seed=2)
    if layout == "draft_decode":
        indices, seq_lens, row_req = _draft_decode_rows(contexts, seed=3)
    else:
        indices, seq_lens, row_req = _decode_rows(contexts, 1, seed=3)
    gen = torch.Generator(device="cuda").manual_seed(4)
    q = torch.randn(indices.shape[0], Q_HEADS, HEAD_DIM, generator=gen, device="cuda")
    q = (q * 4).bfloat16()  # sharp softmax, so a dropped key shows
    backend = _make_backend(k_pool, v_pool, req_to_token)
    out = _run(backend, q, indices, seq_lens, row_req)
    ref = _reference(
        q, k_pool, v_pool, req_to_token, indices, seq_lens, row_req, HEAD_DIM**-0.5
    )
    _check(out, ref)


def test_fa3_page_table_compacts_valid_entries():
    topk = DRAFT_TOPK
    gen = torch.Generator().manual_seed(7)
    rows, num_reqs = 37, 5
    req_to_token = _req_to_token(num_reqs, seed=8)
    seq_lens = torch.randint(1, 3000, (rows,), generator=gen, dtype=torch.int32)
    indices = torch.randint(-1, 3500, (rows, topk), generator=gen, dtype=torch.int32)
    indices[0] = -1  # a padding row with nothing to attend
    indices[1, :] = torch.arange(topk) % 3  # every entry valid
    row_req = torch.randint(0, num_reqs, (rows,), generator=gen, dtype=torch.int32)
    indices, seq_lens, row_req = indices.cuda(), seq_lens.cuda(), row_req.cuda()
    width = 2112
    page_table = torch.full((rows, width), -7, dtype=torch.int32, device="cuda")
    cache_seqlens = torch.full((rows,), -7, dtype=torch.int32, device="cuda")
    qwen_sparse_fa3_page_table_triton(
        req_to_token=req_to_token,
        req_indices=row_req,
        indices=indices,
        seq_lens=seq_lens,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
    )
    for row in range(rows):
        pos = indices[row].long()
        pos = pos[(pos >= 0) & (pos < seq_lens[row])]
        expected = torch.zeros(width, dtype=torch.int32, device="cuda")
        expected[: pos.numel()] = req_to_token[row_req[row].long(), pos]
        assert cache_seqlens[row].item() == pos.numel()
        torch.testing.assert_close(page_table[row], expected, rtol=0, atol=0)


def test_fa3_paged_graph_replay_matches_eager():
    """A captured call must read the indices, lengths and request table of each replay."""
    k_pool, v_pool = _pool(seed=9)
    req_to_token = _req_to_token(9, seed=10)
    indices, seq_lens, row_req = _decode_rows([1000] * 8, 4, seed=11)
    q = torch.randn(indices.shape[0], Q_HEADS, HEAD_DIM, device="cuda").bfloat16()
    rows = indices.shape[0]
    backend = _make_backend(k_pool, v_pool, req_to_token, graph_rows=64)
    backend.forward_metadata = _metadata(seq_lens, row_req, is_cuda_graph=True)
    layer, batch = _layer(), SimpleNamespace(req_pool_indices=None)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        backend._forward_paged_attention(q, layer, batch, indices)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = backend._forward_paged_attention(q, layer, batch, indices)

    new_indices, new_seq_lens, new_row_req = _decode_rows(
        [3, 2051, 600, 30000, 17, 1500, 2600, 900], 4, seed=12
    )
    indices.copy_(new_indices)
    seq_lens.copy_(new_seq_lens)
    row_req.copy_(new_row_req.flip(0))
    req_to_token.copy_(_req_to_token(9, seed=13))
    q.copy_(torch.randn(rows, Q_HEADS, HEAD_DIM, device="cuda").bfloat16())
    graph.replay()
    torch.cuda.synchronize()
    eager_backend = _make_backend(k_pool, v_pool, req_to_token)
    eager = _run(eager_backend, q, indices, seq_lens, row_req)
    torch.testing.assert_close(captured.view(q.shape), eager, rtol=0, atol=0)


def test_fa3_page_table_from_blocks_matches_expand_then_table():
    """The fused block expansion + page table equals the two launches it replaces."""
    ratio, token_topk, block_topk = 4, 2048, 512
    gen = torch.Generator().manual_seed(25)
    rows, num_reqs = 29, 4
    req_to_token = _req_to_token(num_reqs, seed=26)
    positions = torch.randint(0, 30000, (rows,), generator=gen)
    positions[:4] = torch.tensor([0, 2, 2050, 8191])
    blocks = torch.full((rows, block_topk), -1, dtype=torch.int32)
    for row in range(rows):
        available = (positions[row].item() + 1) // ratio
        count = min(available, block_topk)
        blocks[row, :count] = torch.randperm(max(available, 1), generator=gen)[:count]
    expand_lens = (positions + 1).to(torch.int32)
    # Page-table lengths may cut into the selection as well.
    seq_lens = expand_lens - torch.randint(0, 3, (rows,), generator=gen).to(torch.int32)
    row_req = torch.randint(0, num_reqs, (rows,), generator=gen, dtype=torch.int32)
    blocks, positions, expand_lens, seq_lens, row_req = (
        t.cuda() for t in (blocks, positions, expand_lens, seq_lens, row_req)
    )
    width = 2112
    tables = [
        torch.full((rows, width), -7, dtype=torch.int32, device="cuda")
        for _ in range(2)
    ]
    counts = [
        torch.full((rows,), -7, dtype=torch.int32, device="cuda") for _ in range(2)
    ]
    expanded = triton_expand_qsa_block_indices(
        blocks, positions, expand_lens, ratio, token_topk
    )
    qwen_sparse_fa3_page_table_triton(
        req_to_token, row_req, expanded, seq_lens, tables[0], counts[0]
    )
    qwen_sparse_fa3_page_table_from_blocks_triton(
        req_to_token,
        row_req,
        blocks,
        positions,
        expand_lens,
        seq_lens,
        tables[1],
        counts[1],
        ratio,
        token_topk,
    )
    assert torch.equal(counts[1], counts[0]) and torch.equal(tables[1], tables[0])


@pytest.mark.parametrize("rows", [1, 4, 16])
def test_fa3_scheduler_metadata_matches_per_call_scheduling(rows):
    """Precomputed FA3 tile scheduling gives the same bits as the per-call one."""
    from sglang.kernels.ops.attention.flash_attention_v3 import (
        fa3_scheduler_metadata_fn,
        flash_attn_with_kvcache,
    )

    get_scheduler_metadata = fa3_scheduler_metadata_fn()
    if get_scheduler_metadata is None:
        pytest.skip("FA3 build has no get_scheduler_metadata")
    k_pool, v_pool = _pool(seed=27)
    gen = torch.Generator(device="cuda").manual_seed(28)
    width = 2112
    lengths = torch.randint(1, TOPK + 1, (rows,), generator=gen, device="cuda")
    lengths[0] = TOPK
    cache_seqlens = lengths.to(torch.int32)
    page_table = torch.randint(
        0, POOL_SLOTS, (rows, width), generator=gen, device="cuda", dtype=torch.int32
    )
    q = torch.randn(rows, 1, Q_HEADS, HEAD_DIM, generator=gen, device="cuda").bfloat16()
    kwargs = dict(
        q=q,
        k_cache=k_pool.view(-1, 1, KV_HEADS, HEAD_DIM),
        v_cache=v_pool.view(-1, 1, KV_HEADS, HEAD_DIM),
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        softmax_scale=HEAD_DIM**-0.5,
        causal=False,
        num_splits=0,
    )
    scheduler_metadata = get_scheduler_metadata(
        batch_size=rows,
        max_seqlen_q=1,
        max_seqlen_k=width,
        num_heads=Q_HEADS,
        num_heads_k=KV_HEADS,
        headdim=HEAD_DIM,
        cache_seqlens=cache_seqlens,
        qkv_dtype=torch.bfloat16,
        page_size=1,
        causal=False,
    )
    expected = flash_attn_with_kvcache(**kwargs)
    shared = flash_attn_with_kvcache(**kwargs, scheduler_metadata=scheduler_metadata)
    assert torch.equal(shared, expected)


def test_fa3_graph_layers_share_scheduler_metadata():
    """Later sparse layers of a captured forward reuse the first layer's FA3
    scheduling; every replay recomputes it from the new lengths."""
    k_pool, v_pool = _pool(seed=29)
    req_to_token = _req_to_token(9, seed=30)
    indices, seq_lens, row_req = _decode_rows([1000] * 2, 4, seed=31)
    q = torch.randn(indices.shape[0], Q_HEADS, HEAD_DIM, device="cuda").bfloat16()
    backend = _make_backend(k_pool, v_pool, req_to_token, graph_rows=64)
    backend.forward_metadata = _metadata(seq_lens, row_req, is_cuda_graph=True)
    batch = SimpleNamespace(req_pool_indices=None)

    def forward():
        return [
            backend._forward_paged_attention(q, _layer(layer_id), batch, indices)
            for layer_id in (3, 7)
        ]

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        forward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = forward()
    assert backend._fa3_scheduler_cache[1] == 7

    for seed, contexts in ((32, [5000, 2051]), (33, [40, 30000])):
        new_indices, new_seq_lens, new_row_req = _decode_rows(contexts, 4, seed=seed)
        indices.copy_(new_indices)
        seq_lens.copy_(new_seq_lens)
        row_req.copy_(new_row_req)
        q.copy_(torch.randn_like(q))
        graph.replay()
        torch.cuda.synchronize()
        eager = _run(
            _make_backend(k_pool, v_pool, req_to_token), q, indices, seq_lens, row_req
        )
        for out in captured:
            torch.testing.assert_close(out.view(q.shape), eager, rtol=0, atol=0)


@pytest.mark.parametrize("fa3_packed", [True, False])
def test_fp8_kv_packed_decode_matches_reference(fa3_packed):
    """An FP8 pool takes the packed scratch; FA3 paged decode over it (or the varlen
    kernel when disabled) must attend exactly each row's valid entries."""
    from sglang.srt.environ import envs

    k_pool, v_pool = _pool(seed=17, dtype=torch.float8_e4m3fn)
    contexts = [7, 900, 2051, 5000, 33000]
    req_to_token = _req_to_token(len(contexts) + 1, seed=18)
    indices, seq_lens, row_req = _decode_rows(contexts, 4, seed=19)
    gen = torch.Generator(device="cuda").manual_seed(20)
    q = torch.randn(indices.shape[0], Q_HEADS, HEAD_DIM, generator=gen, device="cuda")
    q = (q * 4).bfloat16()
    with envs.SGLANG_QSA_FA3_PACKED_DECODE.override(fa3_packed):
        out = _run(_make_backend(k_pool, v_pool, req_to_token), q, indices, seq_lens, row_req)
    ref = _reference(
        q, k_pool, v_pool, req_to_token, indices, seq_lens, row_req, HEAD_DIM**-0.5
    )
    _check(out, ref)


def test_fp8_kv_packed_graph_replay_matches_eager():
    k_pool, v_pool = _pool(seed=21, dtype=torch.float8_e4m3fn)
    req_to_token = _req_to_token(9, seed=22)
    indices, seq_lens, row_req = _decode_rows([1000] * 8, 4, seed=23)
    q = torch.randn(indices.shape[0], Q_HEADS, HEAD_DIM, device="cuda").bfloat16()
    rows = indices.shape[0]
    backend = _make_backend(k_pool, v_pool, req_to_token, graph_rows=64)
    metadata = _metadata(seq_lens, row_req, is_cuda_graph=True)
    backend.forward_metadata = metadata
    layer, batch = _layer(), SimpleNamespace(req_pool_indices=None)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = backend._forward_paged_attention(q, layer, batch, indices)

    new_indices, new_seq_lens, new_row_req = _decode_rows(
        [3, 2051, 600, 30000, 17, 1500, 2600, 900], 4, seed=24
    )
    indices.copy_(new_indices)
    seq_lens.copy_(new_seq_lens)
    row_req.copy_(new_row_req.flip(0))
    q.copy_(torch.randn(rows, Q_HEADS, HEAD_DIM, device="cuda").bfloat16())
    graph.replay()
    torch.cuda.synchronize()
    eager = _run(_make_backend(k_pool, v_pool, req_to_token), q, indices, seq_lens, row_req)
    torch.testing.assert_close(captured.view(q.shape), eager, rtol=0, atol=0)


def _spy_paths(monkeypatch):
    calls = {"fa3": 0, "packed": 0, "splitk": 0}

    def spy(name, key):
        original = getattr(qsa_backend_module, name)

        def wrapper(*args, **kwargs):
            calls[key] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(qsa_backend_module, name, wrapper)

    spy("qwen_sparse_fa3_page_table_triton", "fa3")
    spy("qwen_sparse_kv_extraction_compact_triton", "packed")
    spy("sparse_gqa_decode_splitk_triton", "splitk")
    return calls


@pytest.mark.parametrize(
    "case,expected",
    [
        ("bf16", "fa3"),
        ("fp8_kv", "packed"),
        ("bf16_splitk", "splitk"),
    ],
)
def test_fa3_paged_gate(monkeypatch, case, expected):
    from sglang.srt.environ import envs

    calls = _spy_paths(monkeypatch)
    kv_dtype = torch.float8_e4m3fn if case == "fp8_kv" else torch.bfloat16
    k_pool, v_pool = _pool(seed=14, dtype=kv_dtype)
    req_to_token = _req_to_token(3, seed=15)
    indices, seq_lens, row_req = _decode_rows([500, 3000], 1, seed=16)
    q = torch.randn(2, Q_HEADS, HEAD_DIM, device="cuda").bfloat16()
    with envs.SGLANG_QSA_SM90_SPLITK_DECODE.override(case == "bf16_splitk"):
        qsa_backend_module._splitk_sparse_decode.cache_clear()
        _run(_make_backend(k_pool, v_pool, req_to_token), q, indices, seq_lens, row_req)
    qsa_backend_module._splitk_sparse_decode.cache_clear()
    assert calls[expected] == 1 and sum(calls.values()) == 1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
