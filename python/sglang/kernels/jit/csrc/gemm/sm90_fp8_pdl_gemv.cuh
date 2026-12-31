// SPDX-License-Identifier: Apache-2.0
// PDL-launched low-M W8A16 projection with 128x128 block-FP8 weights for M = 1..16 rows:
//   out[m, n] = bf16(sum_k x[m, k] * w[n, k] * s[n / 128, k / 128])   (FP32 accumulation)
//
// Same tiling as sm120_pdl_gemv: one CTA owns 16 consecutive weight rows and the full K, its KS
// warps split K into contiguous slices of KC x 64 columns, the weight tile is the m16n8k16 A operand
// and x the B operand, with the same lane-to-K mapping on both. Each lane loads 16 contiguous e4m3
// weights (16 bytes, half the BF16 bytes) and converts them exactly to BF16 (e4m3 is a subset of
// BF16). A 64-column fragment never crosses a 128-wide scale group and the 16 rows of a CTA share
// one 128-row group, so each fragment's MMA partial is scaled once in FP32. Warp partials are summed
// in shared memory in a fixed order: deterministic, and an output row depends only on its x row.

#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace sglang::sm90_fp8_pdl_gemv {

namespace {

using bf16 = __nv_bfloat16;

constexpr int kTileRows = 16;
constexpr int kVector = 16;         // values per lane load
constexpr int kSpan = 4 * kVector;  // K columns per fragment
constexpr int kMaxRows = 16;

using u32x4 = device::AlignedStorage<uint32_t, 4>;
using u32x8 = device::AlignedStorage<uint32_t, 8>;

#define SM90_FP8_GEMV_LOAD16(QUAL, r, ptr)                       \
  asm volatile("ld.global" QUAL ".v4.b32 {%0, %1, %2, %3}, [%4];" \
               : "=r"(r.data[0]), "=r"(r.data[1]), "=r"(r.data[2]), "=r"(r.data[3]) \
               : "l"(ptr)                                         \
               : "memory")

#define SM90_FP8_GEMV_LOAD32(QUAL, r, ptr)                            \
  asm volatile("ld.global" QUAL                                      \
               ".v4.b32 {%0, %1, %2, %3}, [%8];\n\t"                 \
               "ld.global" QUAL ".v4.b32 {%4, %5, %6, %7}, [%8+16];" \
               : "=r"(r.data[0]), "=r"(r.data[1]), "=r"(r.data[2]), "=r"(r.data[3]), \
                 "=r"(r.data[4]), "=r"(r.data[5]), "=r"(r.data[6]), "=r"(r.data[7])  \
               : "l"(ptr)                                            \
               : "memory")

__device__ __forceinline__ u32x4 load_weight(void const* ptr) {
  u32x4 r;
  SM90_FP8_GEMV_LOAD16(".nc.L1::no_allocate.L2::256B", r, ptr);
  return r;
}

// Coherent variant issued before the PDL wait so ptxas keeps it ahead of it.
__device__ __forceinline__ u32x4 load_weight_now(void const* ptr) {
  u32x4 r;
  SM90_FP8_GEMV_LOAD16(".L1::no_allocate.L2::256B", r, ptr);
  return r;
}

__device__ __forceinline__ u32x8 load_value(void const* ptr) {
  u32x8 r;
  SM90_FP8_GEMV_LOAD32("", r, ptr);
  return r;
}

#undef SM90_FP8_GEMV_LOAD16
#undef SM90_FP8_GEMV_LOAD32

__device__ __forceinline__ uint32_t fp8x2_to_bf16x2(uint32_t pair) {
  __half2_raw const h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(pair), __NV_E4M3);
  float2 const f = __half22float2(__half2(h));
  __nv_bfloat162 const b = __floats2bfloat162_rn(f.x, f.y);
  return *reinterpret_cast<uint32_t const*>(&b);
}

// 16 e4m3 values -> 16 BF16 values in load order (word j holds values 2j, 2j + 1).
__device__ __forceinline__ u32x8 widen(u32x4 const& v) {
  u32x8 r;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    r.data[2 * i] = fp8x2_to_bf16x2(v.data[i] & 0xffffu);
    r.data[2 * i + 1] = fp8x2_to_bf16x2(v.data[i] >> 16);
  }
  return r;
}

__device__ __forceinline__ void mma_step(float (&acc)[4], u32x8 const& lo, u32x8 const& hi, u32x8 const& b) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(lo.data[2 * i]),
          "r"(hi.data[2 * i]),
          "r"(lo.data[2 * i + 1]),
          "r"(hi.data[2 * i + 1]),
          "r"(b.data[2 * i]),
          "r"(b.data[2 * i + 1]));
  }
}

}  // namespace

template <int KS, int KC, int NB, int EARLY, bool PDL>
__global__ void __launch_bounds__(KS * 32) pdl_gemv_fp8_kernel(
    bf16 const* __restrict__ x,
    uint8_t const* __restrict__ w,
    float const* __restrict__ scale,
    bf16* __restrict__ out,
    int64_t x_stride,
    int64_t out_stride,
    int rows,
    int n) {
  constexpr int K = KS * KC * kSpan;
  constexpr int KG = K / 128;
  __shared__ float s_part[KS][NB * 8][kTileRows + 1];

  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const warp = tid >> 5;
  int const group = lane >> 2;
  int const quarter = lane & 3;
  int const n0 = blockIdx.x * kTileRows;
  bool const lo_ok = n0 + group < n;
  bool const hi_ok = n0 + group + 8 < n;
  int const column = warp * (KC * kSpan) + quarter * kVector;

  uint8_t const* lo_ptr = w + static_cast<int64_t>(lo_ok ? n0 + group : 0) * K + column;
  uint8_t const* hi_ptr = w + static_cast<int64_t>(hi_ok ? n0 + group + 8 : 0) * K + column;
  float const* s_row = scale + static_cast<int64_t>(n0 / 128) * KG;

  u32x4 wl[KC], wh[KC];
  float sc[KC];
#pragma unroll
  for (int c = 0; c < EARLY; ++c) {
    wl[c] = lo_ok ? load_weight_now(lo_ptr + c * kSpan) : u32x4{};
    wh[c] = hi_ok ? load_weight_now(hi_ptr + c * kSpan) : u32x4{};
  }
#pragma unroll
  for (int c = 0; c < KC; ++c) {
    sc[c] = s_row[(warp * (KC * kSpan) + c * kSpan) / 128];
  }
  device::PDLTriggerSecondary<PDL>();
  device::PDLWaitPrimary<PDL>();
#pragma unroll
  for (int c = EARLY; c < KC; ++c) {
    wl[c] = lo_ok ? load_weight(lo_ptr + c * kSpan) : u32x4{};
    wh[c] = hi_ok ? load_weight(hi_ptr + c * kSpan) : u32x4{};
  }

  u32x8 xv[NB][KC];
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    int const row = group + 8 * b;
    bool const ok = row < rows;
    bf16 const* x_ptr = x + static_cast<int64_t>(ok ? row : 0) * x_stride + column;
#pragma unroll
    for (int c = 0; c < KC; ++c) {
      xv[b][c] = ok ? load_value(x_ptr + c * kSpan) : u32x8{};
    }
  }

  float acc[NB][4];
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.0f;
  }
#pragma unroll
  for (int c = 0; c < KC; ++c) {
    u32x8 const lo = widen(wl[c]);
    u32x8 const hi = widen(wh[c]);
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      mma_step(part, lo, hi, xv[b][c]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc[b][i] = fmaf(sc[c], part[i], acc[b][i]);
      }
    }
  }

  // acc[b] = {(row g, batch 2q), (row g, batch 2q+1), (row g+8, batch 2q), (row g+8, batch 2q+1)}
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    int const col = b * 8 + quarter * 2;
    s_part[warp][col][group] = acc[b][0];
    s_part[warp][col + 1][group] = acc[b][1];
    s_part[warp][col][group + 8] = acc[b][2];
    s_part[warp][col + 1][group + 8] = acc[b][3];
  }
  __syncthreads();

  if (tid < NB * 8 * kTileRows) {
    int const batch = tid / kTileRows;
    int const r = tid % kTileRows;
    if (batch < rows && n0 + r < n) {
      float sum = s_part[0][batch][r];
#pragma unroll
      for (int s = 1; s < KS; ++s) {
        sum = __fadd_rn(sum, s_part[s][batch][r]);
      }
      out[static_cast<int64_t>(batch) * out_stride + n0 + r] = __float2bfloat16_rn(sum);
    }
  }
}

// ---- Staged persistent variant: one CTA per SM owns up to kMaxStagedTiles 16-row tiles and copies
// all of their weights into shared memory before the PDL wait, so the weight stream overlaps the
// producer; each tile is then computed exactly as in pdl_gemv_fp8_kernel (same bits).
constexpr int kMaxStagedTiles = 5;

__device__ __forceinline__ void cp_async16(void* smem, void const* gmem, int src_bytes) {
  uint32_t const s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;" ::"r"(s), "l"(gmem), "r"(src_bytes) : "memory");
}

template <int KS, int KC, int NB, bool PDL>
__global__ void __launch_bounds__(KS * 32, 1) pdl_gemv_fp8_staged_kernel(
    bf16 const* __restrict__ x,
    uint8_t const* __restrict__ w,
    float const* __restrict__ scale,
    bf16* __restrict__ out,
    int64_t x_stride,
    int64_t out_stride,
    int rows,
    int n) {
  constexpr int K = KS * KC * kSpan;
  constexpr int KG = K / 128;
  constexpr int kThreads = KS * 32;
  extern __shared__ __align__(16) u32x4 s_w[];  // [tile][chunk][lo/hi][thread]
  __shared__ float s_part[KS][NB * 8][kTileRows + 1];

  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const warp = tid >> 5;
  int const group = lane >> 2;
  int const quarter = lane & 3;
  int const column = warp * (KC * kSpan) + quarter * kVector;
  int const tiles = n / kTileRows;

  int owned = 0;
#pragma unroll
  for (int j = 0; j < kMaxStagedTiles; ++j) {
    int const tile = blockIdx.x + j * gridDim.x;
    if (tile < tiles) {
      int const n0 = tile * kTileRows;
      uint8_t const* lo_ptr = w + static_cast<int64_t>(n0 + group) * K + column;
      uint8_t const* hi_ptr = w + static_cast<int64_t>(n0 + group + 8) * K + column;
#pragma unroll
      for (int c = 0; c < KC; ++c) {
        cp_async16(&s_w[((j * KC + c) * 2 + 0) * kThreads + tid], lo_ptr + c * kSpan, 16);
        cp_async16(&s_w[((j * KC + c) * 2 + 1) * kThreads + tid], hi_ptr + c * kSpan, 16);
      }
      owned = j + 1;
    }
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  device::PDLTriggerSecondary<PDL>();
  device::PDLWaitPrimary<PDL>();

  u32x8 xv[NB][KC];
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    int const row = group + 8 * b;
    bool const ok = row < rows;
    bf16 const* x_ptr = x + static_cast<int64_t>(ok ? row : 0) * x_stride + column;
#pragma unroll
    for (int c = 0; c < KC; ++c) {
      xv[b][c] = ok ? load_value(x_ptr + c * kSpan) : u32x8{};
    }
  }
  // Each thread reads back only the stages it issued.
  asm volatile("cp.async.wait_all;" ::: "memory");

  for (int j = 0; j < owned; ++j) {
    int const n0 = (blockIdx.x + j * gridDim.x) * kTileRows;
    float const* s_row = scale + static_cast<int64_t>(n0 / 128) * KG;
    float acc[NB][4];
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.0f;
    }
#pragma unroll
    for (int c = 0; c < KC; ++c) {
      float const sc = s_row[(warp * (KC * kSpan) + c * kSpan) / 128];
      u32x8 const lo = widen(s_w[((j * KC + c) * 2 + 0) * kThreads + tid]);
      u32x8 const hi = widen(s_w[((j * KC + c) * 2 + 1) * kThreads + tid]);
#pragma unroll
      for (int b = 0; b < NB; ++b) {
        float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_step(part, lo, hi, xv[b][c]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          acc[b][i] = fmaf(sc, part[i], acc[b][i]);
        }
      }
    }
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      int const col = b * 8 + quarter * 2;
      s_part[warp][col][group] = acc[b][0];
      s_part[warp][col + 1][group] = acc[b][1];
      s_part[warp][col][group + 8] = acc[b][2];
      s_part[warp][col + 1][group + 8] = acc[b][3];
    }
    __syncthreads();
    if (tid < NB * 8 * kTileRows) {
      int const batch = tid / kTileRows;
      int const r = tid % kTileRows;
      if (batch < rows) {
        float sum = s_part[0][batch][r];
#pragma unroll
        for (int s = 1; s < KS; ++s) {
          sum = __fadd_rn(sum, s_part[s][batch][r]);
        }
        out[static_cast<int64_t>(batch) * out_stride + n0 + r] = __float2bfloat16_rn(sum);
      }
    }
    __syncthreads();
  }
}
namespace {

struct Operands {
  bf16 const* x;
  uint8_t const* w;
  float const* scale;
  bf16* out;
  int64_t x_stride;
  int64_t out_stride;
  int rows;
  int n;
  DLDevice device;
};

template <int KS, int KC, int NB, int EARLY, bool PDL>
inline void launch(Operands const& o) {
  int const blocks = (o.n + kTileRows - 1) / kTileRows;
  host::LaunchKernel(blocks, KS * 32, o.device)
      .enable_pdl(PDL)(
          pdl_gemv_fp8_kernel<KS, KC, NB, EARLY, PDL>, o.x, o.w, o.scale, o.out, o.x_stride, o.out_stride, o.rows, o.n);
}

template <int KS, int KC, int NB>
inline void launch_early(Operands const& o, bool pdl) {
  if (pdl) {
    launch<KS, KC, NB, KC, true>(o);
  } else {
    launch<KS, KC, NB, KC, false>(o);
  }
}

// The staged kernel's grid: one CTA per SM, or 0 when its tiles do not fit kMaxStagedTiles per CTA.
inline int staged_grid(Operands const& o) {
  int const sms = static_cast<int>(host::runtime::get_sm_count(o.device.device_id));
  int const tiles = o.n / kTileRows;
  return tiles > kMaxStagedTiles * sms ? 0 : (tiles < sms ? tiles : sms);
}

template <int KS, int KC, int NB, bool PDL>
inline void launch_staged(Operands const& o, int grid) {
  constexpr int smem = kMaxStagedTiles * KC * 2 * KS * 32 * static_cast<int>(sizeof(u32x4));
  auto const kernel = pdl_gemv_fp8_staged_kernel<KS, KC, NB, PDL>;
  host::RuntimeDeviceCheck(::cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  host::LaunchKernel(grid, KS * 32, o.device, smem)
      .enable_pdl(PDL)(kernel, o.x, o.w, o.scale, o.out, o.x_stride, o.out_stride, o.rows, o.n);
}

template <int KS, int KC, int NB>
inline void launch_staged_pdl(Operands const& o, bool pdl, int grid) {
  pdl ? launch_staged<KS, KC, NB, true>(o, grid) : launch_staged<KS, KC, NB, false>(o, grid);
}

template <int KS, int KC>
inline void launch_nb(Operands const& o, bool pdl) {
  if (o.rows <= 8) {
    launch_early<KS, KC, 1>(o, pdl);
  } else {
    launch_early<KS, KC, 2>(o, pdl);
  }
}

}  // namespace

// variant bit 0 selects fewer warps with more chunks each; bit 1 the staged persistent kernel for
// K = 2048 (at most kMaxStagedTiles 16-row tiles per SM), which pays off behind a latency-bound
// producer; other shapes ignore it.
inline void pdl_gemv_fp8(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView scale,
    tvm::ffi::TensorView out,
    int64_t pdl,
    int64_t variant) {
  using namespace host;
  auto M = SymbolicSize{"rows"};
  auto K = SymbolicSize{"k"};
  auto N = SymbolicSize{"n"};
  auto NG = SymbolicSize{"n_groups"};
  auto KG = SymbolicSize{"k_groups"};
  auto SX = SymbolicSize{"x_stride"};
  auto SO = SymbolicSize{"out_stride"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({M, K}).with_strides({SX, 1}).with_dtype<bf16>().with_device(device).verify(x);
  TensorMatcher({N, K}).with_dtype<fp8_e4m3_t>().with_device(device).verify(w);
  TensorMatcher({NG, KG}).with_strides({KG, 1}).with_dtype<float>().with_device(device).verify(scale);
  TensorMatcher({M, N}).with_strides({SO, 1}).with_dtype<bf16>().with_device(device).verify(out);
  int const rows = static_cast<int>(M.unwrap());
  int const k = static_cast<int>(K.unwrap());
  int const n = static_cast<int>(N.unwrap());
  RuntimeCheck(rows >= 1 && rows <= kMaxRows, "sm90_fp8_pdl_gemv: rows must be 1..16");
  RuntimeCheck(n % 128 == 0 && NG.unwrap() * 128 == n && KG.unwrap() * 128 == k, "sm90_fp8_pdl_gemv: 128x128 scales");
  RuntimeCheck(SX.unwrap() % 16 == 0, "sm90_fp8_pdl_gemv: x row stride must be a multiple of 16");
  RuntimeCheck(reinterpret_cast<uintptr_t>(x.data_ptr()) % 32 == 0, "sm90_fp8_pdl_gemv: x must be 32-byte aligned");
  RuntimeCheck(reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0, "sm90_fp8_pdl_gemv: w must be 16-byte aligned");
  Operands const o{
      static_cast<bf16 const*>(x.data_ptr()),
      static_cast<uint8_t const*>(w.data_ptr()),
      static_cast<float const*>(scale.data_ptr()),
      static_cast<bf16*>(out.data_ptr()),
      SX.unwrap(),
      SO.unwrap(),
      rows,
      n,
      x.device(),
  };
  bool const use_pdl = pdl != 0;
  bool const alt = (variant & 1) != 0;
  if (k == 512) {
    launch_nb<8, 1>(o, use_pdl);
  } else if (k == 1024) {
    launch_nb<8, 2>(o, use_pdl);
  } else if (k == 2048) {
    int const grid = (variant & 2) != 0 ? staged_grid(o) : 0;
    if (grid > 0) {
      rows <= 8 ? launch_staged_pdl<16, 2, 1>(o, use_pdl, grid) : launch_staged_pdl<16, 2, 2>(o, use_pdl, grid);
    } else if (alt) {
      launch_nb<8, 4>(o, use_pdl);
    } else {
      launch_nb<16, 2>(o, use_pdl);
    }
  } else if (k == 4096) {
    if (alt) {
      launch_nb<16, 4>(o, use_pdl);
    } else {
      launch_nb<32, 2>(o, use_pdl);
    }
  } else {
    RuntimeCheck(false, "sm90_fp8_pdl_gemv: K must be 512, 1024, 2048 or 4096");
  }
}

}  // namespace sglang::sm90_fp8_pdl_gemv
