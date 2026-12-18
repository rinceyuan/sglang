// SPDX-License-Identifier: Apache-2.0
// One-launch hyper-connection layer boundary for M = 1..4 rows: the same math as
// hc_boundary (combine -> norm -> down + inject dots -> up mix), bit for bit, in
// one persistent cooperative grid with a single grid-wide barrier.
//
// Without programmatic dependent launch (pre-Hopper, e.g. SM86) hc_boundary's
// three kernels run strictly back to back, so the down and up weights only start
// streaming once the previous kernel has drained. Here:
//   * 64 CTAs own 4 rank rows each and one CTA the 4 inject rows. Each stages x
//     (and y) in shared memory with cp.async, issues its down/inject weight
//     loads, recomputes combine + norm for all rows (as boundary_down_kernel),
//     and does its dots exactly like boundary_down_tile_kernel.
//   * The remaining SMs run helper CTAs that only issue linear L2 prefetches of
//     the down then up weights: the working SMs' loads are capped by their
//     outstanding-miss slots, the helpers' fire-and-forget prefetches are not.
//   * Each working CTA then loads its up rows (L2 hits by then) and meets the
//     others at the barrier that publishes t; each warp mixes 2 output columns
//     exactly like up_mix_tile_kernel, with t and normed read from shared memory.
//
// All CTAs are co-resident (cooperative launch, one CTA per SM). The barrier
// counter is a module-level device variable that only grows, by the fixed
// number of working CTAs per launch, so it never needs a reset; launches on one
// device must not run concurrently (one stream, as in decode).

#pragma once

#include "hc_boundary_sm120.cuh"

namespace sglang::hc_boundary_sm120 {

namespace {

constexpr int kPersistDownBlocks = kRank / kTileRankRows;
constexpr int kPersistBlocks = kPersistDownBlocks + 1;
constexpr int kPersistMaxRows = 4;
constexpr int kUpTasks = kHidden / 2;
static_assert(kPersistDownBlocks * kSlices == kUpTasks, "one 2-column up task per down warp");
// Each down CTA writes its share of x_out / normed: 8 threads x 16 values.
constexpr int kWriterThreads = kWidth / kVector / kPersistDownBlocks;
constexpr int kHelperStep = 256;
#ifndef HCB_PF_UP
#define HCB_PF_UP prefetch_l2_last
#endif

__device__ unsigned long long g_persist_arrivals;

#ifdef HCB_PERSIST_TRACE
__device__ unsigned long long g_trace[kPersistBlocks][8];
#define TRACE(i)                                                    \
  do {                                                              \
    if (threadIdx.x == 0) {                                         \
      unsigned long long ts_;                                       \
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ts_));       \
      g_trace[blockIdx.x][i] = ts_;                                 \
    }                                                               \
  } while (0)
#define TRACE_ALL(i) \
  do {               \
    __syncthreads(); \
    TRACE(i);        \
  } while (0)
#else
#define TRACE(i)
#define TRACE_ALL(i)
#endif

__device__ __forceinline__ unsigned long long load_acquire(unsigned long long const* ptr) {
  unsigned long long value;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(value) : "l"(ptr) : "memory");
  return value;
}

__device__ __forceinline__ void prefetch_l2_last(void const* ptr) {
  asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(ptr) : "memory");
}

__device__ __forceinline__ void copy_async_32(void* dst, void const* src) {
  uint32_t const s = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16;\n\t"
      "cp.async.cg.shared.global [%2], [%3], 16;" ::"r"(s),
      "l"(src),
      "r"(s + 16),
      "l"(static_cast<char const*>(src) + 16)
      : "memory");
}

__device__ __forceinline__ void persist_grid_barrier() {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    unsigned long long const arrived = atomicAdd(&g_persist_arrivals, 1ull);
    unsigned long long const target = (arrived / kPersistBlocks + 1) * kPersistBlocks;
    while (load_acquire(&g_persist_arrivals) < target) {
    }
    __threadfence();
  }
  __syncthreads();
}

}  // namespace

template <int M, bool COMBINE>
__global__ void __launch_bounds__(kDownThreads, 1) boundary_persistent_kernel(
    bf16 const* __restrict__ x,
    bf16 const* __restrict__ y,
    float const* __restrict__ gate_in,
    bf16* __restrict__ x_out,
    bf16 const* __restrict__ norm_w,
    bf16 const* __restrict__ down,
    bf16 const* __restrict__ up,
    bf16 const* __restrict__ inject,
    bf16* __restrict__ normed,
    bf16* __restrict__ t,
    float* __restrict__ gate_out,
    bf16* __restrict__ out,
    float eps) {
  constexpr int R = kTileRankRows;
  constexpr int kRowVectors = kWidth / kVector;
  // [M][kRowVectors] x, then normed; with COMBINE followed by [M][kStreamThreads] y.
  extern __shared__ u32x8 s_value[];
  __shared__ float s_square[M][kSlices];
  __shared__ float2 s_part[kSlices][M][R / 2];
  __shared__ uint4 s_t[M * kRank / 8];

  int const tid = threadIdx.x;

  if (blockIdx.x >= kPersistBlocks) {
#ifndef HCB_NO_HELPERS
    // Helper CTA: stream the weights into L2 in address order, down first.
    int const helpers = gridDim.x - kPersistBlocks;
    int const stride = helpers * kDownThreads * kHelperStep;
    int const begin = ((blockIdx.x - kPersistBlocks) * kDownThreads + tid) * kHelperStep;
    for (int at = begin; at < kWeightBytes; at += stride) {
      prefetch_l2(reinterpret_cast<char const*>(down) + at);
    }
    for (int at = begin; at < kWeightBytes; at += stride) {
      HCB_PF_UP(reinterpret_cast<char const*>(up) + at);
    }
#endif
    return;
  }

  int const lane = tid & 31;
  int const warp = tid >> 5;
  int const group = lane >> 2;
  int const quarter = lane & 3;
  bool const is_inject = blockIdx.x == kPersistDownBlocks;
  bool const has_dots = !is_inject || inject != nullptr;
  int const first = is_inject ? 0 : blockIdx.x * R;
  bool const writer = tid / kWriterThreads == static_cast<int>(blockIdx.x);
  u32x8* const s_y = s_value + M * kRowVectors;
  TRACE(0);

  device::PDLWaitPrimary<true>();
  // Activations first, without registers, so they do not queue behind the weights.
  if (has_dots) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
      copy_async_32(s_value + m * kRowVectors + tid, x + static_cast<int64_t>(m) * kWidth + tid * kVector);
    }
    if constexpr (COMBINE) {
      if (tid < M * kStreamThreads) {
        copy_async_32(s_y + tid, y + static_cast<int64_t>(tid) * kVector);
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }

  u32x8 w[kDownChunks];
  int const column = warp * (kDownChunks * kSpan) + quarter * kVector;
  if (has_dots) {
    bf16 const* w_ptr = (is_inject ? inject : down) + static_cast<int64_t>(first + group) * kWidth + column;
#pragma unroll
    for (int c = 0; c < kDownChunks; ++c) {
      w[c] = group < R ? load_weight_now(w_ptr + c * kSpan) : u32x8{};
    }
  }
  TRACE(1);

  if (has_dots) {
    u32x8 const scale = load_weight_now(norm_w + tid * kVector);
    int const stream = tid / kStreamThreads;
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
    TRACE(2);
#pragma unroll
    for (int m = 0; m < M; ++m) {
      u32x8 value = s_value[m * kRowVectors + tid];
      if constexpr (COMBINE) {
        u32x8 const block = s_y[m * kStreamThreads + tid % kStreamThreads];
        float const a = gate_scale(gate_in[m * kInject + stream]);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          uint32_t const r = value.v[i];
          uint32_t const b = block.v[i];
          __nv_bfloat162 const rounded =
              __floats2bfloat162_rn(low_value(r) + a * low_value(b), high_value(r) + a * high_value(b));
          __nv_bfloat162_raw const raw = rounded;
          value.v[i] = (uint32_t{raw.y} << 16) | raw.x;
        }
        if (writer) {
          store_value(x_out + static_cast<int64_t>(m) * kWidth + tid * kVector, value);
        }
      }
      float sum = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float const a = low_value(value.v[i]);
        float const b = high_value(value.v[i]);
        sum = __fadd_rn(sum, __fadd_rn(__fmul_rn(a, a), __fmul_rn(b, b)));
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        sum = __fadd_rn(sum, __shfl_xor_sync(kFull, sum, offset));
      }
      if (lane == 0) s_square[m][warp] = sum;
      s_value[m * kRowVectors + tid] = value;
    }
    __syncthreads();
#pragma unroll
    for (int m = 0; m < M; ++m) {
      float const* part = s_square[m] + (warp & ~3);
      float const total = __fadd_rn(__fadd_rn(part[0], part[2]), __fadd_rn(part[1], part[3]));
      float const factor = rsqrtf(__fadd_rn(__fmul_rn(total, kInvHidden), eps));
      u32x8 value = s_value[m * kRowVectors + tid];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        uint32_t const pair = value.v[i];
        __nv_bfloat162 const rounded = __floats2bfloat162_rn(
            __fmul_rn(__fmul_rn(low_value(pair), factor), __fadd_rn(1.0f, low_value(scale.v[i]))),
            __fmul_rn(__fmul_rn(high_value(pair), factor), __fadd_rn(1.0f, high_value(scale.v[i]))));
        __nv_bfloat162_raw const raw = rounded;
        value.v[i] = (uint32_t{raw.y} << 16) | raw.x;
      }
      if (writer) {
        store_value(normed + static_cast<int64_t>(m) * kWidth + tid * kVector, value);
      }
      s_value[m * kRowVectors + tid] = value;
    }
    __syncthreads();
    TRACE(3);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int const a_offset = group * kRowVectors + warp * (kDownChunks * 4) + quarter;
#pragma unroll
    for (int c = 0; c < kDownChunks; ++c) {
      u32x8 const a = group < M ? s_value[a_offset + c * 4] : u32x8{};
      mma16_low(acc, a, w[c]);
    }
    if (group < M && 2 * quarter < R) s_part[warp][group][quarter] = make_float2(acc[0], acc[1]);
    __syncthreads();
    TRACE(4);

    if (tid < M * (R / 2)) {
      int const row = tid / (R / 2);
      int const pair = tid % (R / 2);
      float2 sum[kSlices];
#pragma unroll
      for (int s = 0; s < kSlices; ++s) {
        sum[s] = s_part[s][row][pair];
      }
#pragma unroll
      for (int width = kSlices; width > 1; width >>= 1) {
#pragma unroll
        for (int s = 0; s < width / 2; ++s) {
          sum[s] = make_float2(__fadd_rn(sum[2 * s].x, sum[2 * s + 1].x), __fadd_rn(sum[2 * s].y, sum[2 * s + 1].y));
        }
      }
      if (is_inject) {
        gate_out[row * kInject + 2 * pair] = sum[0].x;
        gate_out[row * kInject + 2 * pair + 1] = sum[0].y;
      } else {
        float const a = __fmul_rn(sum[0].x, kInvStreams);
        float const b = __fmul_rn(sum[0].y, kInvStreams);
        __nv_bfloat162 const rounded = __floats2bfloat162_rn(__fmul_rn(a, sigmoid(a)), __fmul_rn(b, sigmoid(b)));
        *reinterpret_cast<__nv_bfloat162*>(t + row * kRank + first + 2 * pair) = rounded;
      }
    }
  }

  // Up rows of this warp's 2 output columns, in flight across the barrier.
  int const base = (blockIdx.x * kSlices + warp) * 2;
  bool const has_up = blockIdx.x < kPersistDownBlocks;
  u32x8 wu[kUpChunks];
  if (has_up) {
    int const source = (group & 3) * kHidden + base + (group >> 2);
    bf16 const* up_ptr = up + static_cast<int64_t>(source) * kRank + quarter * kVector;
#pragma unroll
    for (int c = 0; c < kUpChunks; ++c) {
      wu[c] = load_weight_now(up_ptr + c * kSpan);
    }
  }
  TRACE_ALL(5);
  persist_grid_barrier();
  TRACE(6);
  device::PDLTriggerSecondary<true>();
  if (!has_up) return;

  // Every warp reads all of t: stage it once per CTA rather than hammer its few L2 lines.
  if (tid < M * (kRank / 8)) {
    s_t[tid] = __ldcg(reinterpret_cast<uint4 const*>(t) + tid);
  }
  __syncthreads();

  bool const active = group < M;
  int const out_column = base + (quarter >> 1);
  int const stream = (quarter & 1) * 2;
  float value[2] = {0.0f, 0.0f};
  if (active) {
    bf16 const* row = reinterpret_cast<bf16 const*>(s_value) + group * kWidth + out_column;
    value[0] = __bfloat162float(row[stream * kHidden]);
    value[1] = __bfloat162float(row[(stream + 1) * kHidden]);
  }
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int c = 0; c < kUpChunks; ++c) {
    u32x8 const a = active ? reinterpret_cast<u32x8 const*>(s_t)[group * (kRank / kVector) + c * 4 + quarter] : u32x8{};
    mma16_low(acc, a, wu[c]);
  }
  float mixed = __fadd_rn(__fmul_rn(sigmoid(acc[0]), value[0]), __fmul_rn(sigmoid(acc[1]), value[1]));
  mixed = __fadd_rn(mixed, __shfl_xor_sync(kFull, mixed, 1));
  if (active && (quarter & 1) == 0) {
    out[group * kHidden + out_column] = __float2bfloat16_rn(__fmul_rn(mixed, kInvStreams));
  }
  TRACE_ALL(7);
}

#ifdef HCB_PERSIST_TRACE
inline void hc_persist_trace(tvm::ffi::TensorView dst) {
  host::RuntimeDeviceCheck(::cudaMemcpyFromSymbol(dst.data_ptr(), g_trace, sizeof(g_trace)));
}
#endif

namespace {

inline int persistent_grid(DLDevice device) {
  static int grids[64] = {};
  int& grid = grids[device.device_id & 63];
  if (grid == 0) {
    int sms = 0;
    host::RuntimeDeviceCheck(::cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device.device_id));
#ifdef HCB_NO_HELPERS
    sms = kPersistBlocks;
#endif
    grid = sms > kPersistBlocks ? sms : kPersistBlocks;
  }
  return grid;
}

template <int M, bool COMBINE>
inline void launch_boundary_persistent(BoundaryOperands const& o) {
  auto const fn = boundary_persistent_kernel<M, COMBINE>;
  int const shared = (M * kWidth + (COMBINE ? M * kHidden : 0)) * static_cast<int>(sizeof(bf16));
  host::RuntimeDeviceCheck(::cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
  host::LaunchKernel(persistent_grid(o.device), kDownThreads, o.device, shared)
      .enable_cooperative(true)(
          fn, o.x, o.y, o.gate_in, o.x_out, o.norm_w, o.down, o.up, o.inject, o.normed, o.t, o.gate_out, o.out, o.eps);
}

template <bool COMBINE>
inline void dispatch_boundary_persistent(int m, BoundaryOperands const& o) {
  switch (m) {
    case 1:
      return launch_boundary_persistent<1, COMBINE>(o);
    case 2:
      return launch_boundary_persistent<2, COMBINE>(o);
    case 3:
      return launch_boundary_persistent<3, COMBINE>(o);
    default:
      return launch_boundary_persistent<4, COMBINE>(o);
  }
}

}  // namespace

// hc_boundary with the same operands and bit-identical outputs; 1..4 rows take the
// single persistent launch, more rows the regular hc_boundary path.
inline void hc_boundary_persistent(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView y,
    tvm::ffi::TensorView gate_in,
    tvm::ffi::TensorView x_out,
    tvm::ffi::TensorView norm_w,
    tvm::ffi::TensorView down,
    tvm::ffi::TensorView up,
    tvm::ffi::TensorView inject,
    tvm::ffi::TensorView normed,
    tvm::ffi::TensorView t,
    tvm::ffi::TensorView gate_out,
    tvm::ffi::TensorView out,
    double eps,
    int64_t combine,
    int64_t has_inject) {
  if (x.size(0) > kPersistMaxRows) {
    return hc_boundary(x, y, gate_in, x_out, norm_w, down, up, inject, normed, t, gate_out, out, eps, combine, has_inject);
  }
  using host::TensorMatcher;
  host::SymbolicSize rows{"rows"};
  host::SymbolicDevice device;
  device.set_options<kDLCUDA>();
  TensorMatcher({rows, kWidth})
      .with_dtype<bf16>()
      .with_device(device)
      .ensure_alignment(32)
      .verify(x)
      .verify(normed)
      .verify(x_out);
  int const m = static_cast<int>(rows.unwrap());
  host::RuntimeCheck(m >= 1 && m <= kPersistMaxRows, "hc_boundary_persistent: unsupported row count");
  TensorMatcher({kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(norm_w);
  TensorMatcher({kRank, kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(down);
  TensorMatcher({kWidth, kRank}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(up);
  TensorMatcher({rows, kRank}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(t);
  TensorMatcher({rows, kHidden}).with_dtype<bf16>().with_device(device).verify(out);
  if (combine) {
    TensorMatcher({rows, kHidden}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(y);
    TensorMatcher({rows, kInject}).with_dtype<float>().with_device(device).verify(gate_in);
  }
  if (has_inject) {
    TensorMatcher({kInject, kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(inject);
    TensorMatcher({rows, kInject}).with_dtype<float>().with_device(device).verify(gate_out);
  }
  BoundaryOperands const o{
      static_cast<bf16 const*>(x.data_ptr()),
      combine ? static_cast<bf16 const*>(y.data_ptr()) : nullptr,
      combine ? static_cast<float const*>(gate_in.data_ptr()) : nullptr,
      static_cast<bf16*>(x_out.data_ptr()),
      static_cast<bf16 const*>(norm_w.data_ptr()),
      static_cast<bf16 const*>(down.data_ptr()),
      static_cast<bf16 const*>(up.data_ptr()),
      has_inject ? static_cast<bf16 const*>(inject.data_ptr()) : nullptr,
      static_cast<bf16*>(normed.data_ptr()),
      static_cast<bf16*>(t.data_ptr()),
      has_inject ? static_cast<float*>(gate_out.data_ptr()) : nullptr,
      static_cast<bf16*>(out.data_ptr()),
      static_cast<float>(eps),
      m,
      x.device(),
  };
  combine ? dispatch_boundary_persistent<true>(m, o) : dispatch_boundary_persistent<false>(m, o);
}

}  // namespace sglang::hc_boundary_sm120
