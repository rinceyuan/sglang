"""MoE top-k sum fused with the sigmoid-gated shared-expert add.

Replaces the decode tail ``moe_sum_reduce`` (sgl_kernel) followed by
``_fused_gate_sigmoid_mul_add_kernel`` with one launch. The gate dot product
``sigmoid(hidden . w_gate)`` is computed earlier, off the routed critical path,
by the very same Triton kernel in GATE_ONLY mode (same launch config, hence the
same reduction order), and stored in fp32. The combine then reproduces both
original kernels' arithmetic exactly:

    f   = bf16(fp32 sum_k x[t, k, :] (sequential in k, from 0) [* scale])
    out = bf16(gate[t] * fp32(shared[t, :]) + fp32(f))     (mul+add contracted
                                                            like the original)
"""

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.kernels.ops.elementwise.elementwise import (
    _fused_gate_sigmoid_mul_add_kernel,
    fused_gate_sigmoid_config,
)


@triton.jit
def _moe_sum_shared_gate_kernel(
    x_ptr,  # [T, TOPK, D] routed per-expert outputs (router weights applied)
    shared_ptr,  # [T, D] ungated shared-expert output
    gate_ptr,  # [T] fp32 sigmoid gate
    out_ptr,  # [T, D]
    hidden_dim,
    stride_xt,
    stride_xk,
    stride_st,
    stride_ot,
    scale,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
    APPLY_SCALE: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < hidden_dim

    x_row = x_ptr + t * stride_xt + offs
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        acc += tl.load(x_row + k * stride_xk, mask=mask, other=0.0).to(tl.float32)
    if APPLY_SCALE:
        acc = acc * scale
    # moe_sum_reduce's output rounding: the routed sum is materialized in the
    # output dtype before the shared add reads it back.
    f = acc.to(out_ptr.dtype.element_ty).to(tl.float32)

    s = tl.load(shared_ptr + t * stride_st + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + t)
    result = g * s
    result += f
    tl.store(out_ptr + t * stride_ot + offs, result, mask=mask)


def shared_expert_gate_fp32(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """fp32 ``sigmoid(hidden_states @ gate_weight)`` per token, bit-identical to
    the gate inside ``fused_gate_sigmoid_mul_add``."""
    assert hidden_states.is_contiguous() and gate_weight.is_contiguous()
    num_tokens, hidden_dim = hidden_states.shape
    assert gate_weight.shape == (hidden_dim,)
    if out is None:
        out = torch.empty(
            (num_tokens,), dtype=torch.float32, device=hidden_states.device
        )
    use_pdl = is_arch_support_pdl()
    pdl_kwargs = {"launch_pdl": True} if use_pdl else {}
    _fused_gate_sigmoid_mul_add_kernel[(num_tokens,)](
        hidden_states,
        gate_weight,
        None,
        out,
        hidden_dim=hidden_dim,
        DO_ADD=False,
        USE_PDL=use_pdl,
        GATE_ONLY=True,
        **fused_gate_sigmoid_config(num_tokens, hidden_dim),
        **pdl_kwargs,
    )
    return out


def moe_sum_shared_gate(
    x: torch.Tensor,
    shared_output: torch.Tensor,
    gate: torch.Tensor,
    output: torch.Tensor,
    routed_scaling_factor: float = 1.0,
) -> torch.Tensor:
    """output = moe_sum_reduce(x, scale) then += gate[:, None] * shared_output,
    in one launch with the original rounding."""
    num_tokens, topk, hidden_dim = x.shape
    assert x.stride(2) == 1 and shared_output.stride(1) == 1 and output.stride(1) == 1
    assert shared_output.shape == (num_tokens, hidden_dim)
    assert output.shape == (num_tokens, hidden_dim)
    assert gate.shape == (num_tokens,) and gate.dtype == torch.float32
    assert x.dtype == output.dtype
    if num_tokens == 0:
        return output
    block = min(512, triton.next_power_of_2(hidden_dim))
    grid = (num_tokens, triton.cdiv(hidden_dim, block))
    _moe_sum_shared_gate_kernel[grid](
        x,
        shared_output,
        gate,
        output,
        hidden_dim,
        x.stride(0),
        x.stride(1),
        shared_output.stride(0),
        output.stride(0),
        float(routed_scaling_factor),
        TOPK=topk,
        BLOCK=block,
        APPLY_SCALE=float(routed_scaling_factor) != 1.0,
        num_warps=4,
    )
    return output
