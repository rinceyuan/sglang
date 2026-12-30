import pytest
import torch
import torch.nn.functional as F

from sglang.srt.environ import envs
from sglang.srt.layers.quantization.unquant import (
    UnquantizedLinearMethod,
    _prefill_fp8_eligible,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-small")

# A marker, not pytest.skip(): the suite runs this file as a script.
pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)),
    reason="SM90 required",
)


def _layer(n=1024, k=2048, prefix="model.layers.0.self_attn.o_proj", router=False):
    layer = torch.nn.Module()
    weight = (torch.randn(n, k, device="cuda") * 0.02).bfloat16()
    layer.weight = torch.nn.Parameter(weight, requires_grad=False)
    layer.prefix = prefix
    if router:
        layer.is_moe_router = True
    return layer


@torch.inference_mode()
def test_prefill_rows_use_block_fp8_copy():
    torch.manual_seed(0)
    layer = _layer()
    method = UnquantizedLinearMethod()
    with envs.SGLANG_PREFILL_FP8_DENSE.override(True):
        method.process_weights_after_loading(layer)
    fp8, scale = layer.prefill_fp8_weight
    assert fp8.dtype == torch.float8_e4m3fn and scale.shape == (
        1024 // 128,
        2048 // 128,
    )

    x = torch.randn(2048, 2048, device="cuda").bfloat16()
    assert _prefill_fp8_eligible(layer, x)
    out = method.apply(layer, x)
    ref = F.linear(x.float(), layer.weight.float())
    rel = ((out.float() - ref).norm() / ref.norm()).item()
    assert 0 < rel < 0.06

    small = torch.randn(4, 2048, device="cuda").bfloat16()
    with envs.SGLANG_PREFILL_FP8_DENSE_MIN_TOKENS.override(1024):
        assert not _prefill_fp8_eligible(layer, small)


@pytest.mark.parametrize(
    "enabled,kwargs",
    [
        (False, {}),
        (True, {"router": True}),
        (True, {"prefix": "visual.blocks.0.attn.qkv"}),
        (True, {"n": 1000}),
    ],
)
def test_prefill_fp8_copy_skipped(enabled, kwargs):
    layer = _layer(**kwargs)
    with envs.SGLANG_PREFILL_FP8_DENSE.override(enabled):
        UnquantizedLinearMethod().process_weights_after_loading(layer)
    assert layer.prefill_fp8_weight is None


@pytest.mark.parametrize("qwen_default", [True, False])
def test_prefill_fp8_unset_follows_the_model_default(monkeypatch, qwen_default):
    from sglang.srt.layers.quantization import unquant

    monkeypatch.delenv("SGLANG_PREFILL_FP8_DENSE", raising=False)
    monkeypatch.setattr(unquant, "_prefill_fp8_dense_default", qwen_default)
    assert not envs.SGLANG_PREFILL_FP8_DENSE.is_set()
    layer = _layer()
    UnquantizedLinearMethod().process_weights_after_loading(layer)
    assert (layer.prefill_fp8_weight is not None) == qwen_default


@pytest.mark.parametrize("jit_deep_gemm", [True, False])
def test_prefill_fp8_copy_warms_deep_gemm_shape(monkeypatch, jit_deep_gemm):
    # The copy first runs inside prefill graph capture, where a first-seen DeepGEMM shape faults.
    from contextlib import nullcontext

    from sglang.srt.layers import deep_gemm_wrapper
    from sglang.srt.layers.deep_gemm_wrapper import compile_utils

    calls = []

    def hook(m, n, k, num_groups, kernel_type):
        calls.append((n, k, num_groups, kernel_type))
        return nullcontext()

    monkeypatch.setattr(deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", jit_deep_gemm)
    monkeypatch.setattr(compile_utils, "deep_gemm_execution_hook", hook)
    layer = _layer()
    with envs.SGLANG_PREFILL_FP8_DENSE.override(True):
        UnquantizedLinearMethod().process_weights_after_loading(layer)
    expected = [(1024, 2048, 1, compile_utils.DeepGemmKernelType.GEMM_NT_F8F8BF16)]
    assert calls == (expected if jit_deep_gemm else [])
