// SPDX-License-Identifier: Apache-2.0
// Exact top-k (k <= 64) of a few long fp32 rows, sorted, in two launches (small_row_topk.py
// sends up to 4 rows of at most 64 chunks to the sorting networks of small_row_topk_sort.cuh):
//   1. grid (chunks, rows): each CTA radix-selects the top-k of its 2048 contiguous columns;
//   2. grid (rows), PDL: one CTA radix-selects the top-k of the chunk candidates and sorts them.
// A single long row otherwise lands on one or a few CTAs (flashinfer.top_k: ~40 us for 64K
// columns on H20); here every chunk reads its 8 KB once with the whole GPU in flight.
//
// The order is total: larger value first, the lower column first among equal values (values
// compare as fp32 bit patterns made order-preserving, so -0 < +0 and NaNs rank by their bits).
// A chunk's top-k under this order holds every member of the row's top-k in that chunk, so
// the result is the exact, deterministic top-k.

#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cuda_runtime.h>
#include <type_traits>

namespace sglang::small_row_topk {

namespace {

constexpr int kThreads = 256;
constexpr int kMaxK = 64;
constexpr int kChunkItems = 8;  // columns per thread in phase 1
constexpr int kChunk = kThreads * kChunkItems;
constexpr uint32_t kPadKey = 0u;         // below every real value (-inf is 0x007fffff)
constexpr int32_t kPadIdx = 0x7fffffff;  // loses every tie

__device__ __forceinline__ uint32_t order_key(float x) {
  uint32_t const u = __float_as_uint(x);
  return u ^ (static_cast<uint32_t>(static_cast<int32_t>(u) >> 31) | 0x80000000u);
}

__device__ __forceinline__ float key_value(uint32_t k) {
  return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

struct Smem {
  int hist[256];
  int count;
  int ties;
  int bin;
  int above;
  uint32_t out_key[kMaxK];
  int32_t out_idx[kMaxK];
};

// Radix-selects, among the items with take[j], the `want` largest `sel` values (sel distinct or
// not); returns the threshold t and sets *rest to how many items equal to t are still wanted.
template <int ITEMS>
__device__ uint32_t
radix_threshold(uint32_t const (&sel)[ITEMS], bool const (&take)[ITEMS], int want, int* rest, Smem& sm) {
  int const tid = threadIdx.x;
  int const lane = tid & 31;
  uint32_t prefix = 0, mask = 0;
#pragma unroll 1
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = tid; i < 256; i += kThreads)
      sm.hist[i] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
      if (take[j] && (sel[j] & mask) == prefix) atomicAdd(&sm.hist[(sel[j] >> shift) & 255u], 1);
    }
    __syncthreads();
    if (tid < 32) {
      // lane l owns bins 255 - 8l .. 248 - 8l, scanned from the top
      int c[8], s = 0;
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        c[b] = sm.hist[255 - 8 * lane - b];
        s += c[b];
      }
      int incl = s;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        int const v = __shfl_up_sync(0xffffffffu, incl, off);
        if (lane >= off) incl += v;
      }
      int acc = incl - s;
      if (acc < want && want <= incl) {
#pragma unroll
        for (int b = 0; b < 8; ++b) {
          if (acc + c[b] >= want) {
            sm.bin = 255 - 8 * lane - b;
            sm.above = acc;
            break;
          }
          acc += c[b];
        }
      }
    }
    __syncthreads();
    prefix |= static_cast<uint32_t>(sm.bin) << shift;
    mask |= 255u << shift;
    want -= sm.above;
    __syncthreads();
  }
  *rest = want;
  return prefix;
}

// The k largest (key, idx) items of the block under the total order, written unsorted to
// sm.out_key / sm.out_idx [0, k). Needs at least k items.
template <int ITEMS>
__device__ void block_select(uint32_t const (&key)[ITEMS], int32_t const (&idx)[ITEMS], int k, Smem& sm) {
  bool all[ITEMS];
#pragma unroll
  for (int j = 0; j < ITEMS; ++j)
    all[j] = true;
  int rest;
  uint32_t const t = radix_threshold(key, all, k, &rest, sm);
  // Ties at t: the `rest` lowest columns (largest ~idx). Usually every tie is taken.
  bool tie[ITEMS];
  uint32_t inv[ITEMS];
  int ties = 0;
#pragma unroll
  for (int j = 0; j < ITEMS; ++j) {
    tie[j] = key[j] == t;
    inv[j] = ~static_cast<uint32_t>(idx[j]);
    ties += tie[j];
  }
  if (threadIdx.x == 0) {
    sm.count = 0;
    sm.ties = 0;
  }
  __syncthreads();
  if (ties) atomicAdd(&sm.ties, ties);
  __syncthreads();
  uint32_t inv_t = 0;
  bool const cut = sm.ties > rest;
  if (cut) {
    int unused;
    inv_t = radix_threshold(inv, tie, rest, &unused, sm);
  }
#pragma unroll
  for (int j = 0; j < ITEMS; ++j) {
    bool const keep = key[j] > t || (tie[j] && (!cut || inv[j] >= inv_t));
    if (keep) {
      int const p = atomicAdd(&sm.count, 1);
      sm.out_key[p] = key[j];
      sm.out_idx[p] = idx[j];
    }
  }
  __syncthreads();
}

struct Params {
  float const* __restrict__ x;      // [rows, n], row stride x_stride
  uint32_t* __restrict__ cand_key;  // [rows, chunks, kMaxK]
  int32_t* __restrict__ cand_idx;   // [rows, chunks, kMaxK]
  float* __restrict__ values;       // [rows, k]
  void* __restrict__ indices;       // [rows, k], int32 or int64
  int64_t x_stride;
  int n;
  int k;
  int chunks;
};

template <bool kPDL>
__global__ void __launch_bounds__(kThreads) chunk_kernel(const __grid_constant__ Params p) {
  __shared__ Smem sm;
  int const row = blockIdx.y;
  int const base = blockIdx.x * kChunk;
  float const* x = p.x + row * p.x_stride;
  device::PDLWaitPrimary<kPDL>();
  uint32_t key[kChunkItems];
  int32_t idx[kChunkItems];
#pragma unroll
  for (int j = 0; j < kChunkItems; ++j) {
    int const c = base + j * kThreads + static_cast<int>(threadIdx.x);
    bool const ok = c < p.n;
    key[j] = ok ? order_key(__ldg(x + c)) : kPadKey;
    idx[j] = ok ? c : kPadIdx;
  }
  device::PDLTriggerSecondary<kPDL>();
  block_select(key, idx, p.k, sm);
  int64_t const o = (static_cast<int64_t>(row) * p.chunks + blockIdx.x) * kMaxK;
  for (int i = threadIdx.x; i < p.k; i += kThreads) {
    p.cand_key[o + i] = sm.out_key[i];
    p.cand_idx[o + i] = sm.out_idx[i];
  }
}

template <int ITEMS, bool kPDL, typename TIdx>
__global__ void __launch_bounds__(kThreads) merge_kernel(const __grid_constant__ Params p) {
  __shared__ Smem sm;
  int const row = blockIdx.x;
  int const m = p.chunks * p.k;  // the first k slots of every chunk
  int64_t const o = static_cast<int64_t>(row) * p.chunks * kMaxK;
  device::PDLWaitPrimary<kPDL>();
  uint32_t key[ITEMS];
  int32_t idx[ITEMS];
#pragma unroll
  for (int j = 0; j < ITEMS; ++j) {
    int const c = j * kThreads + static_cast<int>(threadIdx.x);
    bool const ok = c < m;
    int64_t const at = o + (c / p.k) * kMaxK + c % p.k;
    key[j] = ok ? p.cand_key[at] : kPadKey;
    idx[j] = ok ? p.cand_idx[at] : kPadIdx;
  }
  device::PDLTriggerSecondary<kPDL>();
  block_select(key, idx, p.k, sm);
  // Rank sort of the k winners: larger key first, then the lower column.
  int const t = threadIdx.x;
  if (t < p.k) {
    uint32_t const kt = sm.out_key[t];
    int32_t const it = sm.out_idx[t];
    int rank = 0;
    for (int s = 0; s < p.k; ++s) {
      uint32_t const ks = sm.out_key[s];
      rank += ks > kt || (ks == kt && sm.out_idx[s] < it);
    }
    p.values[static_cast<int64_t>(row) * p.k + rank] = key_value(kt);
    static_cast<TIdx*>(p.indices)[static_cast<int64_t>(row) * p.k + rank] = static_cast<TIdx>(it);
  }
}

}  // namespace

inline void small_row_topk(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView cand_key,
    tvm::ffi::TensorView cand_idx,
    tvm::ffi::TensorView values,
    tvm::ffi::TensorView indices,
    int64_t pdl) {
  using namespace host;
  auto R = SymbolicSize{"rows"};
  auto N = SymbolicSize{"n"};
  auto S = SymbolicSize{"x_stride"};
  auto C = SymbolicSize{"chunks"};
  auto K = SymbolicSize{"k"};
  auto MK = SymbolicSize{"max_k"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({R, N}).with_strides({S, 1}).with_dtype<float>().with_device(device).verify(x);
  TensorMatcher({R, C, MK}).with_dtype<uint32_t>().with_device(device).verify(cand_key);
  TensorMatcher({R, C, MK}).with_dtype<int32_t>().with_device(device).verify(cand_idx);
  TensorMatcher({R, K}).with_dtype<float>().with_device(device).verify(values);
  TensorMatcher({R, K}).with_dtype<int32_t, int64_t>().with_device(device).verify(indices);
  int const n = static_cast<int>(N.unwrap());
  int const k = static_cast<int>(K.unwrap());
  int const chunks = static_cast<int>(C.unwrap());
  RuntimeCheck(MK.unwrap() == kMaxK, "small_row_topk: candidate buffers hold 64 per chunk");
  RuntimeCheck(k >= 1 && k <= kMaxK && k <= n, "small_row_topk: 1 <= k <= min(64, n)");
  RuntimeCheck(chunks == (n + kChunk - 1) / kChunk, "small_row_topk: chunks = ceil(n / 2048)");
  RuntimeCheck(chunks <= 128, "small_row_topk: n <= 262144");
  Params const prm{
      static_cast<float const*>(x.data_ptr()),
      static_cast<uint32_t*>(cand_key.data_ptr()),
      static_cast<int32_t*>(cand_idx.data_ptr()),
      static_cast<float*>(values.data_ptr()),
      indices.data_ptr(),
      S.unwrap(),
      n,
      k,
      chunks,
  };
  DLDevice const dev = device.unwrap();
  auto const rows = static_cast<unsigned>(R.unwrap());
  auto merge = [&](auto kernel) { LaunchKernel(rows, kThreads, dev).enable_pdl(pdl != 0)(kernel, prm); };
  if (pdl != 0) {
    LaunchKernel(dim3(chunks, rows), kThreads, dev).enable_pdl(true)(chunk_kernel<true>, prm);
  } else {
    LaunchKernel(dim3(chunks, rows), kThreads, dev)(chunk_kernel<false>, prm);
  }
  int const m = chunks * k;  // candidates per row
  auto by_index = [&](auto items) {
    constexpr int I = decltype(items)::value;
    if (indices.dtype().bits == 64) {
      pdl != 0 ? merge(merge_kernel<I, true, int64_t>) : merge(merge_kernel<I, false, int64_t>);
    } else {
      pdl != 0 ? merge(merge_kernel<I, true, int32_t>) : merge(merge_kernel<I, false, int32_t>);
    }
  };
  if (m <= 4 * kThreads) {
    by_index(std::integral_constant<int, 4>{});
  } else if (m <= 8 * kThreads) {
    by_index(std::integral_constant<int, 8>{});
  } else if (m <= 16 * kThreads) {
    by_index(std::integral_constant<int, 16>{});
  } else {
    by_index(std::integral_constant<int, 32>{});
  }
}

}  // namespace sglang::small_row_topk
