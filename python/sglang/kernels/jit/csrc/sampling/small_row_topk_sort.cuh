// SPDX-License-Identifier: Apache-2.0
// Exact sorted top-k (k <= 64) of a few fp32 rows of at most 64 x 2048 columns, with sorting
// networks instead of radix passes (small_row_topk.cuh's order and output, bit for bit):
//   1. grid (chunks, rows): each warp bitonic-sorts 256 columns in registers, and the CTA merges its
//      8 warps' top-64 lists into the chunk's sorted top-64 (candidates, 64-bit keys);
//   2. grid (rows), PDL: a tree of bitonic merges of the chunk lists; the first k are the result.
// A key is the order-preserving fp32 bit pattern above the inverted column, so a larger key is a
// larger value, then the lower column; padding (key 0, column 0x7fffffff) loses to every column.

#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cuda_runtime.h>

namespace sglang::small_row_topk_sort {

namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kList = 64;      // sorted list length (max k)
constexpr int kItems = 8;      // columns per lane in phase 1
constexpr int kChunk = kThreads * kItems;
constexpr int kMaxChunks = 64;
constexpr uint32_t kFull = 0xffffffffu;

__device__ __forceinline__ uint32_t order_key(float x) {
  uint32_t const u = __float_as_uint(x);
  return u ^ (static_cast<uint32_t>(static_cast<int32_t>(u) >> 31) | 0x80000000u);
}

__device__ __forceinline__ float key_value(uint32_t k) {
  return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

__device__ __forceinline__ uint64_t pack(uint32_t key, uint32_t column) {
  return (static_cast<uint64_t>(key) << 32) | (0xffffffffu - column);
}

__device__ __forceinline__ uint64_t shfl_xor64(uint64_t v, int d) {
  uint32_t const lo = __shfl_xor_sync(kFull, static_cast<uint32_t>(v), d);
  uint32_t const hi = __shfl_xor_sync(kFull, static_cast<uint32_t>(v >> 32), d);
  return (static_cast<uint64_t>(hi) << 32) | lo;
}

// Bitonic sort, descending, of the warp's 32 * E keys: key j of lane l is element j * 32 + l.
template <int E>
__device__ __forceinline__ void warp_sort_desc(uint64_t (&v)[E]) {
  int const lane = threadIdx.x & 31;
#pragma unroll
  for (int k = 2; k <= 32 * E; k <<= 1) {
#pragma unroll
    for (int d = k >> 1; d > 0; d >>= 1) {
      if (d >= 32) {
#pragma unroll
        for (int j = 0; j < E; ++j) {
          int const pj = j ^ (d / 32);
          if (pj > j) {
            bool const desc = ((j * 32 + lane) & k) == 0;
            uint64_t const a = v[j], b = v[pj];
            bool const swap = desc ? a < b : a > b;
            v[j] = swap ? b : a;
            v[pj] = swap ? a : b;
          }
        }
      } else {
        bool const lower = (lane & d) == 0;
#pragma unroll
        for (int j = 0; j < E; ++j) {
          bool const desc = ((j * 32 + lane) & k) == 0;
          uint64_t const o = shfl_xor64(v[j], d);
          uint64_t const mx = v[j] > o ? v[j] : o;
          uint64_t const mn = v[j] > o ? o : v[j];
          v[j] = lower == desc ? mx : mn;
        }
      }
    }
  }
}

// Top 64 of two descending 64-lists, descending, as lane l's elements l and l + 32.
__device__ __forceinline__ void warp_merge64(uint64_t const* a, uint64_t const* b, uint64_t (&v)[2]) {
  int const lane = threadIdx.x & 31;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    int const i = j * 32 + lane;
    uint64_t const x = a[i], y = b[kList - 1 - i];
    v[j] = x > y ? x : y;
  }
  // v is bitonic: half-cleaners down to distance 1
  {
    uint64_t const x = v[0], y = v[1];
    v[0] = x > y ? x : y;
    v[1] = x > y ? y : x;
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    bool const lower = (lane & d) == 0;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      uint64_t const o = shfl_xor64(v[j], d);
      uint64_t const mx = v[j] > o ? v[j] : o;
      uint64_t const mn = v[j] > o ? o : v[j];
      v[j] = lower ? mx : mn;
    }
  }
}

struct Params {
  float const* x;
  uint64_t* cand;  // [rows, chunks, 64]
  float* values;   // [rows, k]
  void* indices;   // [rows, k]
  int64_t x_stride;
  int n;
  int k;
  int chunks;
};

template <bool kPDL>
__global__ void __launch_bounds__(kThreads) chunk_kernel(const __grid_constant__ Params p) {
  __shared__ uint64_t lists[2][kWarps][kList];
  int const chunk = blockIdx.x;
  int const row = blockIdx.y;
  int const warp = threadIdx.x >> 5;
  int const lane = threadIdx.x & 31;
  device::PDLWaitPrimary<kPDL>();
  float const* xr = p.x + static_cast<int64_t>(row) * p.x_stride;
  int const base = chunk * kChunk + warp * (32 * kItems);
  uint64_t v[kItems];
#pragma unroll
  for (int j = 0; j < kItems; ++j) {
    int const c = base + j * 32 + lane;
    v[j] = c < p.n ? pack(order_key(xr[c]), static_cast<uint32_t>(c)) : pack(0u, 0x7fffffffu);
  }
  device::PDLTriggerSecondary<kPDL>();
  warp_sort_desc<kItems>(v);
  lists[0][warp][lane] = v[0];
  lists[0][warp][lane + 32] = v[1];
  int src = 0;
#pragma unroll
  for (int count = kWarps; count > 1; count >>= 1) {
    __syncthreads();
    if (warp < count / 2) {
      uint64_t m[2];
      warp_merge64(lists[src][2 * warp], lists[src][2 * warp + 1], m);
      lists[src ^ 1][warp][lane] = m[0];
      lists[src ^ 1][warp][lane + 32] = m[1];
    }
    src ^= 1;
  }
  __syncthreads();
  if (threadIdx.x < kList) {
    p.cand[(static_cast<int64_t>(row) * p.chunks + chunk) * kList + threadIdx.x] = lists[src][0][threadIdx.x];
  }
}

template <bool kPDL, typename TIdx>
__global__ void __launch_bounds__(kThreads) merge_kernel(const __grid_constant__ Params p) {
  __shared__ uint64_t lists[2][kMaxChunks / 2][kList];
  int const row = blockIdx.x;
  int const warp = threadIdx.x >> 5;
  int const lane = threadIdx.x & 31;
  device::PDLWaitPrimary<kPDL>();
  uint64_t const* cand = p.cand + static_cast<int64_t>(row) * p.chunks * kList;
  // level 1 from the chunk lists; an odd last list is copied
  int count = p.chunks;
  int next = (count + 1) / 2;
  for (int m = warp; m < next; m += kWarps) {
    uint64_t v[2];
    if (2 * m + 1 < count) {
      warp_merge64(cand + 2 * m * kList, cand + (2 * m + 1) * kList, v);
    } else {
      v[0] = cand[2 * m * kList + lane];
      v[1] = cand[2 * m * kList + lane + 32];
    }
    lists[0][m][lane] = v[0];
    lists[0][m][lane + 32] = v[1];
  }
  device::PDLTriggerSecondary<kPDL>();
  int src = 0;
  count = next;
  while (count > 1) {
    __syncthreads();
    next = (count + 1) / 2;
    for (int m = warp; m < next; m += kWarps) {
      uint64_t v[2];
      if (2 * m + 1 < count) {
        warp_merge64(lists[src][2 * m], lists[src][2 * m + 1], v);
      } else {
        v[0] = lists[src][2 * m][lane];
        v[1] = lists[src][2 * m][lane + 32];
      }
      lists[src ^ 1][m][lane] = v[0];
      lists[src ^ 1][m][lane + 32] = v[1];
    }
    src ^= 1;
    count = next;
  }
  __syncthreads();
  int const t = threadIdx.x;
  if (t < p.k) {
    uint64_t const key = lists[src][0][t];
    p.values[static_cast<int64_t>(row) * p.k + t] = key_value(static_cast<uint32_t>(key >> 32));
    static_cast<TIdx*>(p.indices)[static_cast<int64_t>(row) * p.k + t] =
        static_cast<TIdx>(0xffffffffu - static_cast<uint32_t>(key));
  }
}

}  // namespace

inline void small_row_topk_sort(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView cand,
    tvm::ffi::TensorView values,
    tvm::ffi::TensorView indices,
    int64_t pdl) {
  using namespace host;
  auto R = SymbolicSize{"rows"};
  auto N = SymbolicSize{"n"};
  auto S = SymbolicSize{"x_stride"};
  auto C = SymbolicSize{"chunks"};
  auto K = SymbolicSize{"k"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({R, N}).with_strides({S, 1}).with_dtype<float>().with_device(device).verify(x);
  TensorMatcher({R, C, kList}).with_dtype<int64_t>().with_device(device).verify(cand);
  TensorMatcher({R, K}).with_dtype<float>().with_device(device).verify(values);
  TensorMatcher({R, K}).with_dtype<int32_t, int64_t>().with_device(device).verify(indices);
  int const n = static_cast<int>(N.unwrap());
  int const k = static_cast<int>(K.unwrap());
  int const chunks = static_cast<int>(C.unwrap());
  RuntimeCheck(k >= 1 && k <= kList && k <= n, "small_row_topk_sort: 1 <= k <= min(64, n)");
  RuntimeCheck(chunks == (n + kChunk - 1) / kChunk, "small_row_topk_sort: chunks = ceil(n / 2048)");
  RuntimeCheck(chunks <= kMaxChunks, "small_row_topk_sort: n <= 131072");
  Params const prm{
      static_cast<float const*>(x.data_ptr()),
      static_cast<uint64_t*>(cand.data_ptr()),
      static_cast<float*>(values.data_ptr()),
      indices.data_ptr(),
      S.unwrap(),
      n,
      k,
      chunks,
  };
  DLDevice const dev = device.unwrap();
  auto const rows = static_cast<unsigned>(R.unwrap());
  if (pdl != 0) {
    LaunchKernel(dim3(chunks, rows), kThreads, dev).enable_pdl(true)(chunk_kernel<true>, prm);
  } else {
    LaunchKernel(dim3(chunks, rows), kThreads, dev)(chunk_kernel<false>, prm);
  }
  auto merge = [&](auto kernel) { LaunchKernel(rows, kThreads, dev).enable_pdl(pdl != 0)(kernel, prm); };
  if (indices.dtype().bits == 64) {
    pdl != 0 ? merge(merge_kernel<true, int64_t>) : merge(merge_kernel<false, int64_t>);
  } else {
    pdl != 0 ? merge(merge_kernel<true, int32_t>) : merge(merge_kernel<false, int32_t>);
  }
}

}  // namespace sglang::small_row_topk_sort
