#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

// Small-M (decode / spec-verify) W8A16 GEMV for compressed-tensors int8 weights:
//   y[M, N] = x[M, K] @ ((codes - 128) * scale).T
// codes [N, K] uint8 (offset 128), scale [N, K / 128] bf16, x / y bf16, fp32 accumulation.
//
// kTPR threads share one weight row and read it with 16-byte loads; each thread owns kRows rows and
// kChunks 16-byte chunks per row per pass, all issued before the first FMA so a CTA keeps
// kRows * kChunks * 16 bytes per thread in flight. Codes become floats with the 2^23 magic-number
// trick (one PRMT + one FADD, exact), the 16 products of a chunk are summed in fp32 and scaled
// once (a chunk never crosses a 128-wide group), and the kTPR partial sums are reduced with
// shuffles. The weights are never rounded to bf16, so the error vs an fp32 reference is at most
// that of the tensor-core path.
//
// kSiluMul: x is the [M, 2K] gate_up output; the CTA first computes act = bf16(silu(gate) * up)
// into shared memory with the same device function and rounding as act_and_mul_kernel
// (fast-math SiLU, fp32 product, one round to bf16), so the fused result is bit-identical to
// silu_and_mul followed by this GEMV.

struct W8A16GemvParams {
  void* __restrict__ y;
  const void* __restrict__ x;
  const uint8_t* __restrict__ w;
  const void* __restrict__ s;
  uint32_t n;
  uint32_t k;
  uint32_t x_stride;
  uint32_t y_stride;
  uint32_t s_stride;
};

namespace w8a16_gemv {

__device__ __forceinline__ void load_bf16x16(const bf16_t* p, float (&v)[16]) {
  using namespace device;
  const uint4* q = reinterpret_cast<const uint4*>(p);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint4 u = q[h];
    const bf16x2_t* b = reinterpret_cast<const bf16x2_t*>(&u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const auto [lo, hi] = cast<fp32x2_t>(b[i]);
      v[8 * h + 2 * i] = lo;
      v[8 * h + 2 * i + 1] = hi;
    }
  }
}

// (code - 128) as fp32: bits 0x4B0000cc are 2^23 + cc exactly.
__device__ __forceinline__ float code_to_float(uint32_t word, uint32_t byte) {
  return __uint_as_float(__byte_perm(word, 0x4B000000u, 0x7540u + byte)) - 8388736.0f;
}

}  // namespace w8a16_gemv

template <uint32_t kM, uint32_t kTPR, uint32_t kRows, uint32_t kChunks, uint32_t kThreads, bool kSiluMul>
__global__ void __launch_bounds__(kThreads) w8a16_small_m_gemv_kernel(const __grid_constant__ W8A16GemvParams p) {
  using namespace device;
  static_assert(kTPR >= 1 && kTPR <= 32 && (kTPR & (kTPR - 1)) == 0, "kTPR must be a power of two <= 32");
  static_assert(kThreads % kTPR == 0, "kThreads must be a multiple of kTPR");
  constexpr uint32_t kSpan = kChunks * kTPR * 16;  // K covered per pass

  const uint32_t lane = threadIdx.x % kTPR;
  const uint32_t slot = (blockIdx.x * kThreads + threadIdx.x) / kTPR;
  const uint32_t row0 = slot * kRows;
  const auto* __restrict__ x = static_cast<const bf16_t*>(p.x);
  const auto* __restrict__ s = static_cast<const bf16_t*>(p.s);

  __shared__ alignas(16) bf16_t act[kSiluMul ? kM * kSpan : 8];
  if constexpr (kSiluMul) {
    // Host-checked: K == kSpan.
    for (uint32_t i = threadIdx.x; i < kM * kSpan; i += kThreads) {
      const uint32_t m = i / kSpan;
      const uint32_t kk = i % kSpan;
      const float gate = cast<fp32_t>(x[m * p.x_stride + kk]);
      const float up = cast<fp32_t>(x[m * p.x_stride + kSpan + kk]);
      act[i] = cast<bf16_t>(activation::silu<true>(gate) * up);
    }
    __syncthreads();
  }

  uint32_t rows[kRows];
#pragma unroll
  for (uint32_t r = 0; r < kRows; ++r) {
    rows[r] = min(row0 + r, p.n - 1);
  }
  float acc[kRows][kM];
#pragma unroll
  for (uint32_t r = 0; r < kRows; ++r) {
#pragma unroll
    for (uint32_t m = 0; m < kM; ++m) {
      acc[r][m] = 0.0f;
    }
  }

  for (uint32_t kb = 0; kb < p.k; kb += kSpan) {
    uint4 wv[kRows][kChunks];
    float sc[kRows][kChunks];
#pragma unroll
    for (uint32_t r = 0; r < kRows; ++r) {
#pragma unroll
      for (uint32_t c = 0; c < kChunks; ++c) {
        const uint32_t k = kb + (c * kTPR + lane) * 16;
        wv[r][c] = __ldcs(reinterpret_cast<const uint4*>(p.w + static_cast<size_t>(rows[r]) * p.k + k));
      }
    }
#pragma unroll
    for (uint32_t r = 0; r < kRows; ++r) {
#pragma unroll
      for (uint32_t c = 0; c < kChunks; ++c) {
        const uint32_t k = kb + (c * kTPR + lane) * 16;
        sc[r][c] = cast<fp32_t>(s[static_cast<size_t>(rows[r]) * p.s_stride + k / 128]);
      }
    }
#pragma unroll
    for (uint32_t c = 0; c < kChunks; ++c) {
      const uint32_t k = kb + (c * kTPR + lane) * 16;
      float q[kRows][16];
#pragma unroll
      for (uint32_t r = 0; r < kRows; ++r) {
        const uint32_t words[4] = {wv[r][c].x, wv[r][c].y, wv[r][c].z, wv[r][c].w};
#pragma unroll
        for (uint32_t i = 0; i < 16; ++i) {
          q[r][i] = w8a16_gemv::code_to_float(words[i / 4], i % 4);
        }
      }
#pragma unroll
      for (uint32_t m = 0; m < kM; ++m) {
        float xv[16];
        if constexpr (kSiluMul) {
          w8a16_gemv::load_bf16x16(act + m * kSpan + (k - kb), xv);
        } else {
          w8a16_gemv::load_bf16x16(x + static_cast<size_t>(m) * p.x_stride + k, xv);
        }
#pragma unroll
        for (uint32_t r = 0; r < kRows; ++r) {
          float part = 0.0f;
#pragma unroll
          for (uint32_t i = 0; i < 16; ++i) {
            part = fmaf(q[r][i], xv[i], part);
          }
          acc[r][m] = fmaf(sc[r][c], part, acc[r][m]);
        }
      }
    }
  }

#pragma unroll
  for (uint32_t r = 0; r < kRows; ++r) {
#pragma unroll
    for (uint32_t m = 0; m < kM; ++m) {
#pragma unroll
      for (uint32_t off = kTPR / 2; off > 0; off >>= 1) {
        acc[r][m] += __shfl_xor_sync(0xffffffffu, acc[r][m], off);
      }
    }
  }
  auto* __restrict__ y = static_cast<bf16_t*>(p.y);
#pragma unroll
  for (uint32_t r = 0; r < kRows; ++r) {
    const uint32_t row = row0 + r;
    if (lane == r % kTPR && row < p.n) {
#pragma unroll
      for (uint32_t m = 0; m < kM; ++m) {
        y[static_cast<size_t>(m) * p.y_stride + row] = cast<bf16_t>(acc[r][m]);
      }
    }
  }
}

template <uint32_t kTPR, uint32_t kRows, uint32_t kChunks, uint32_t kThreads, bool kSiluMul>
struct W8A16SmallMGemv {
  static constexpr uint32_t kSpan = kChunks * kTPR * 16;
  static constexpr uint32_t kMaxM = 8;

  template <uint32_t kM>
  static void launch(const W8A16GemvParams& params, uint32_t blocks, DLDevice device) {
    host::LaunchKernel(blocks, kThreads, device)(
        w8a16_small_m_gemv_kernel<kM, kTPR, kRows, kChunks, kThreads, kSiluMul>, params);
  }

  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView s,
      const tvm::ffi::TensorView y) {
    using namespace host;

    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto M = SymbolicSize{"M"};
    auto N = SymbolicSize{"N"};
    auto K = SymbolicSize{"K"};
    auto KX = SymbolicSize{"KX"};
    auto G = SymbolicSize{"G"};
    auto XS = SymbolicSize{"x_stride"};
    auto YS = SymbolicSize{"y_stride"};
    auto SS = SymbolicSize{"s_stride"};
    TensorMatcher({M, KX}).with_strides({XS, 1}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({N, K}).with_strides({K, 1}).with_dtype<uint8_t>().with_device(device).verify(w);
    TensorMatcher({N, G}).with_strides({SS, 1}).with_dtype<bf16_t>().with_device(device).verify(s);
    TensorMatcher({M, N}).with_strides({YS, 1}).with_dtype<bf16_t>().with_device(device).verify(y);

    const auto m = static_cast<uint32_t>(M.unwrap());
    const auto n = static_cast<uint32_t>(N.unwrap());
    const auto k = static_cast<uint32_t>(K.unwrap());
    const auto xs = static_cast<uint32_t>(XS.unwrap());
    RuntimeCheck(m >= 1 && m <= kMaxM, "M must be in [1, 8]");
    RuntimeCheck(
        k % kSpan == 0 && static_cast<uint32_t>(G.unwrap()) * 128 == k, "K must be a multiple of the pass span");
    RuntimeCheck(static_cast<uint32_t>(KX.unwrap()) == (kSiluMul ? 2 * k : k), "x width mismatch");
    RuntimeCheck(!kSiluMul || k == kSpan, "fused SiLU needs K == pass span");
    RuntimeCheck(xs % 8 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "x must be 16-byte aligned");
    RuntimeCheck(reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0, "codes must be 16-byte aligned");

    const W8A16GemvParams params{
        y.data_ptr(),
        x.data_ptr(),
        static_cast<const uint8_t*>(w.data_ptr()),
        s.data_ptr(),
        n,
        k,
        xs,
        static_cast<uint32_t>(YS.unwrap()),
        static_cast<uint32_t>(SS.unwrap())};
    const uint32_t slots = (n + kRows - 1) / kRows;
    const uint32_t blocks = (slots * kTPR + kThreads - 1) / kThreads;
    const auto dev = device.unwrap();
    switch (m) {
      case 1:
        launch<1>(params, blocks, dev);
        break;
      case 2:
        launch<2>(params, blocks, dev);
        break;
      case 3:
        launch<3>(params, blocks, dev);
        break;
      case 4:
        launch<4>(params, blocks, dev);
        break;
      case 5:
        launch<5>(params, blocks, dev);
        break;
      case 6:
        launch<6>(params, blocks, dev);
        break;
      case 7:
        launch<7>(params, blocks, dev);
        break;
      default:
        launch<8>(params, blocks, dev);
        break;
    }
  }
};

}  // namespace sglang
