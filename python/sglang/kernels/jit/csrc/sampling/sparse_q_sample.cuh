// SPDX-License-Identifier: Apache-2.0
// Sparse draft proposal over each row's top-64 logits in one launch (one warp per row):
//   x      = values / (T * sharpen)
//   q      = softmax(x), then the request's top_k mask, top_p nucleus and renormalization
//   X      = argmax_j q_j / max(E_j, FLT_MIN)   (E ~ Exp(1): the exponential race draws X ~ q)
//   X      = 0 for a greedy row (top_k <= 1)
// and writes packed = [q | ids as fp32], q(X) and ids[X]. It replaces ~30 small launches of
// the eager PyTorch expression; the softmax keeps PyTorch's warp softmax order, and the q
// handed back is exactly the distribution X was drawn from.

#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cfloat>
#include <cstdint>
#include <cuda_runtime.h>
#include <type_traits>

namespace sglang::sparse_q_sample {

namespace {

constexpr int kK = 64;
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
constexpr uint32_t kFull = 0xffffffffu;
constexpr float kMinMass = 1e-20f;

struct Params {
  float const* values;        // [rows, 64]
  int64_t const* ids;         // [rows, 64]
  float const* temperatures;  // [rows]
  void const* top_ks;         // [rows] int32 / int64
  float const* top_ps;        // [rows]
  float const* noise;         // [rows, 64]
  float* packed;              // [rows, 128]
  float* sample_p;            // [rows]
  int64_t* sample_id;         // [rows]
  float sharpen;
  int rows;
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = __fadd_rn(v, __shfl_xor_sync(kFull, v, offset));
  }
  return v;
}

__device__ __forceinline__ float warp_inclusive_scan(float v, int lane) {
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    float const up = __shfl_up_sync(kFull, v, offset);
    if (lane >= offset) v = __fadd_rn(v, up);
  }
  return v;
}

template <bool PDL, bool TOPK, bool TOPP, typename KT>
__global__ void __launch_bounds__(kThreads) sparse_q_sample_kernel(Params const p) {
  int const lane = threadIdx.x & 31;
  int const row = blockIdx.x * kWarps + (threadIdx.x >> 5);
  device::PDLWaitPrimary<PDL>();
  device::PDLTriggerSecondary<PDL>();
  if (row >= p.rows) return;

  // Lane l holds columns l and l + 32, the layout of PyTorch's softmax_warp_forward.
  int64_t const base = static_cast<int64_t>(row) * kK;
  float const t = __fmul_rn(p.temperatures[row], p.sharpen);
  float const x0 = __fdiv_rn(p.values[base + lane], t);
  float const x1 = __fdiv_rn(p.values[base + lane + 32], t);
  float m = (x0 > x1) ? x0 : x1;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    float const b = __shfl_xor_sync(kFull, m, offset);
    m = (m < b) ? b : m;
  }
  float const e0 = expf(__fsub_rn(x0, m));
  float const e1 = expf(__fsub_rn(x1, m));
  float const total = warp_sum(__fadd_rn(__fadd_rn(0.0f, e0), e1));
  float q0 = __fdiv_rn(e0, total);
  float q1 = __fdiv_rn(e1, total);

  bool greedy = false;
  if constexpr (TOPK) {
    int64_t const k_raw = static_cast<int64_t>(static_cast<KT const*>(p.top_ks)[row]);
    int64_t const k = k_raw < 1 ? 1 : (k_raw > kK ? kK : k_raw);
    greedy = k_raw <= 1;
    if (lane >= k) q0 = 0.0f;
    if (lane + 32 >= k) q1 = 0.0f;
  }
  if constexpr (TOPP) {
    float const mass = fmaxf(warp_sum(__fadd_rn(q0, q1)), kMinMass);
    float const n0 = __fdiv_rn(q0, mass);
    float const n1 = __fdiv_rn(q1, mass);
    float const c0 = warp_inclusive_scan(n0, lane);
    float const c1 = __fadd_rn(__shfl_sync(kFull, c0, 31), warp_inclusive_scan(n1, lane));
    float const top_p = p.top_ps[row];
    if (!(__fsub_rn(c0, n0) < top_p)) q0 = 0.0f;
    if (!(__fsub_rn(c1, n1) < top_p)) q1 = 0.0f;
  }
  float const mass = fmaxf(warp_sum(__fadd_rn(q0, q1)), kMinMass);
  q0 = __fdiv_rn(q0, mass);
  q1 = __fdiv_rn(q1, mass);

  // Exponential race; a tie takes the lower column.
  float const s0 = __fdiv_rn(q0, fmaxf(p.noise[base + lane], FLT_MIN));
  float const s1 = __fdiv_rn(q1, fmaxf(p.noise[base + lane + 32], FLT_MIN));
  float best = s0;
  int arg = lane;
  if (s1 > best) {
    best = s1;
    arg = lane + 32;
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    float const ob = __shfl_xor_sync(kFull, best, offset);
    int const oa = __shfl_xor_sync(kFull, arg, offset);
    if (ob > best || (ob == best && oa < arg)) {
      best = ob;
      arg = oa;
    }
  }
  if (greedy) arg = 0;

  int64_t const id0 = p.ids[base + lane];
  int64_t const id1 = p.ids[base + lane + 32];
  float* out = p.packed + static_cast<int64_t>(row) * (2 * kK);
  out[lane] = q0;
  out[lane + 32] = q1;
  out[kK + lane] = static_cast<float>(id0);
  out[kK + lane + 32] = static_cast<float>(id1);
  float const chosen_q = __shfl_sync(kFull, arg < 32 ? q0 : q1, arg & 31);
  int64_t const chosen_id = __shfl_sync(kFull, static_cast<long long>(arg < 32 ? id0 : id1), arg & 31);
  if (lane == 0) {
    p.sample_p[row] = chosen_q;
    p.sample_id[row] = chosen_id;
  }
}

}  // namespace

// values / noise: [rows, 64] fp32; ids: [rows, 64] int64; temperatures / top_ps: [rows] fp32;
// top_ks: [rows] int32 or int64 (unused without has_top_k, likewise top_ps without has_top_p);
// packed: [rows, 128] fp32; sample_p: [rows] fp32; sample_id: [rows] int64.
inline void sparse_q_sample(
    tvm::ffi::TensorView values,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView temperatures,
    tvm::ffi::TensorView top_ks,
    tvm::ffi::TensorView top_ps,
    tvm::ffi::TensorView noise,
    tvm::ffi::TensorView packed,
    tvm::ffi::TensorView sample_p,
    tvm::ffi::TensorView sample_id,
    double sharpen,
    int64_t has_top_k,
    int64_t has_top_p,
    int64_t pdl) {
  using namespace host;
  auto R = SymbolicSize{"rows"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({R, kK}).with_dtype<float>().with_device(device).verify(values).verify(noise);
  TensorMatcher({R, kK}).with_dtype<int64_t>().with_device(device).verify(ids);
  TensorMatcher({R}).with_dtype<float>().with_device(device).verify(temperatures).verify(sample_p);
  TensorMatcher({R}).with_dtype<int64_t>().with_device(device).verify(sample_id);
  TensorMatcher({R, 2 * kK}).with_dtype<float>().with_device(device).verify(packed);
  bool const k64 = has_top_k && top_ks.dtype().bits == 64;
  if (has_top_k) TensorMatcher({R}).with_dtype<int32_t, int64_t>().with_device(device).verify(top_ks);
  if (has_top_p) TensorMatcher({R}).with_dtype<float>().with_device(device).verify(top_ps);
  int const rows = static_cast<int>(R.unwrap());
  if (rows == 0) return;
  Params const prm{
      static_cast<float const*>(values.data_ptr()),
      static_cast<int64_t const*>(ids.data_ptr()),
      static_cast<float const*>(temperatures.data_ptr()),
      has_top_k ? top_ks.data_ptr() : nullptr,
      has_top_p ? static_cast<float const*>(top_ps.data_ptr()) : nullptr,
      static_cast<float const*>(noise.data_ptr()),
      static_cast<float*>(packed.data_ptr()),
      static_cast<float*>(sample_p.data_ptr()),
      static_cast<int64_t*>(sample_id.data_ptr()),
      static_cast<float>(sharpen),
      rows,
  };
  auto const blocks = static_cast<unsigned>((rows + kWarps - 1) / kWarps);
  auto launch = [&](auto kernel) { LaunchKernel(blocks, kThreads, device.unwrap()).enable_pdl(pdl != 0)(kernel, prm); };
  auto with_flags = [&](auto pdl_c) {
    constexpr bool P = decltype(pdl_c)::value;
    if (!has_top_k) {
      has_top_p ? launch(sparse_q_sample_kernel<P, false, true, int32_t>)
                : launch(sparse_q_sample_kernel<P, false, false, int32_t>);
    } else if (k64) {
      has_top_p ? launch(sparse_q_sample_kernel<P, true, true, int64_t>)
                : launch(sparse_q_sample_kernel<P, true, false, int64_t>);
    } else {
      has_top_p ? launch(sparse_q_sample_kernel<P, true, true, int32_t>)
                : launch(sparse_q_sample_kernel<P, true, false, int32_t>);
    }
  };
  pdl != 0 ? with_flags(std::true_type{}) : with_flags(std::false_type{});
}

}  // namespace sglang::sparse_q_sample
