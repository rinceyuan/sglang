// Fused all-reduce + Qwen4 gated hyper-connection boundary (HC = 4, hidden 2048, rank 256), rows 1..16.
//
// Replaces the 1-shot push all-reduce of a block output and the first kernel of the SM120 HC boundary tile path
// (boundary_norm_tile_kernel<true>): the epilogue combines the reduced block output `y` into the previous residual
// streams, x_s = bf16(R_s + 2 * sigmoid(g_s / 4) * y), and normalizes every stream,
// normed_s = bf16(x_s * rsqrt(mean(x_s^2) + eps) * (1 + w_s)); the down (+ inject dots) and up + mix kernels follow
// as in the unfused path. Bit-identical to it: a cluster of 4 CTAs x 64 threads holds a row, so CTA c has the 64
// threads that replace warp c of the norm kernel's (row, stream) CTA (128 threads x 16 values), and the sum of
// squares runs in that kernel's order (16 values per thread in sequence, the warp's xor butterfly, then
// (w0 + w2) + (w1 + w3)).
#include <sgl_kernel/distributed/push/prologue/load.cuh>

#include "../../../gemm/hc_boundary_sm120.cuh"
#include "launch.cuh"
#include <cstdint>

namespace sglang::device::distributed::push {

constexpr uint32_t kHcStreams = 4;
constexpr uint32_t kHcHidden = 2048;
constexpr uint32_t kHcCluster = 4;

/// Per-stream sums of squares of a row held by kHcCluster CTAs of 2 warps, in the norm tile kernel's order.
template <uint32_t kClusterSize, uint32_t kNumWarps>
struct HcNormSums {
  // Launched as 4 CTAs of 2 warps (the host entry asserts the geometry); the Epilogue concept also instantiates
  // <1, 1>, which never runs.

  SGL_DEVICE void init() {
    if (threadIdx.x == 0) {
      ptx::mbar_init(&m_full, 1);
      ptx::mbar_arrive_expect_tx(&m_full, kClusterSize * kHcStreams * sizeof(float));
      ptx::fence_barrier_init();
    }
    ptx::bar_cluster_arrive_relaxed();
  }

  SGL_DEVICE void wait_peers() const {
    ptx::bar_cluster_wait_acquire();
  }

  /// An odd thread's sum of stream s: one norm-kernel thread's 16 values in sequence.
  SGL_DEVICE void put(uint32_t s, float value) {
    m_thread[s][threadIdx.x / 2] = value;
  }

  /// The row's sum of squares per stream, every thread the same bits.
  SGL_DEVICE void reduce(float (&total)[kHcStreams]) {
    __syncthreads();
    if (threadIdx.x < kWarpThreads) {
      float sum[kHcStreams];
#pragma unroll
      for (uint32_t s = 0; s < kHcStreams; ++s) {
        sum[s] = m_thread[s][threadIdx.x];
      }
#pragma unroll
      for (int distance = 16; distance > 0; distance >>= 1) {
#pragma unroll
        for (uint32_t s = 0; s < kHcStreams; ++s) {
          sum[s] = __fadd_rn(sum[s], __shfl_xor_sync(0xffffffffu, sum[s], distance));
        }
      }
      if (threadIdx.x < kClusterSize * kHcStreams) {
        const uint32_t peer = threadIdx.x / kHcStreams;
        const uint32_t s = threadIdx.x % kHcStreams;
        float value = sum[0];
#pragma unroll
        for (uint32_t i = 1; i < kHcStreams; ++i) {
          if (s == i) value = sum[i];
        }
        const auto dst = ptx::mapa_shared(&m_cta[s][ptx::cluster_ctarank()], peer);
        const auto bar = ptx::mapa_shared(&m_full, peer);
        ptx::st_async_4B(dst, value, bar);
      }
    }
    ptx::mbar_wait_parity(&m_full, 0);
#pragma unroll
    for (uint32_t s = 0; s < kHcStreams; ++s) {
      total[s] = __fadd_rn(__fadd_rn(m_cta[s][0], m_cta[s][2]), __fadd_rn(m_cta[s][1], m_cta[s][3]));
    }
  }

 private:
  alignas(16) float m_thread[kHcStreams][kWarpThreads];
  alignas(16) float m_cta[kHcStreams][kClusterSize];
  uint64_t m_full;
};

struct HcBoundaryNorm {
 public:
  using Vec = VecStorage<bf16_t>;
  template <uint32_t kClusterSize, uint32_t kNumWarps>
  using Smem = HcNormSums<kClusterSize, kNumWarps>;
  static constexpr uint32_t kStreamVecs = kHcHidden / 8;

  struct Params {
    const bf16_t* residual;  // [rows, 4 * 2048], the previous streams
    const float* gate_in;    // [rows, 4] raw inject dots of the previous boundary
    const bf16_t* norm_w;    // [4 * 2048]
    bf16_t* x_out;           // [rows, 4 * 2048], the combined streams (may alias residual)
    bf16_t* normed;          // [rows, 4 * 2048]
    float eps;
  };

  SGL_DEVICE HcBoundaryNorm(const Params& p, uint32_t row, uint32_t col, uint32_t /*vid*/)
      : m_params(p), m_row(row), m_col(col) {
#pragma unroll
    for (uint32_t s = 0; s < kHcStreams; ++s) {
      m_residual[s].load(assume_global(p.residual), (row * kHcStreams + s) * kStreamVecs + col);
      m_weight[s].load(assume_global(p.norm_w), s * kStreamVecs + col);
      const float dot = p.gate_in[row * kHcStreams + s];
      m_gate[s] = 2.0f / (1.0f + expf(-dot / static_cast<float>(kHcStreams)));
    }
  }

  template <typename SmemT>
  SGL_DEVICE void store(const Vec& y, SmemT& smem) const {
    smem.wait_peers();
    Vec x[kHcStreams];
#pragma unroll
    for (uint32_t s = 0; s < kHcStreams; ++s) {
      const float a = m_gate[s];
      float squares[kVecPairs<bf16_t>];
#pragma unroll
      for (uint32_t j = 0; j < kVecPairs<bf16_t>; ++j) {
        const auto r = cast<fp32x2_t>(m_residual[s][j]);
        const auto b = cast<fp32x2_t>(y[j]);
        // as boundary_norm_tile_kernel writes it (contracted to fma(a, b, r))
        x[s][j] = cast<bf16x2_t>(fp32x2_t{r.x + a * b.x, r.y + a * b.y});
        const auto v = cast<fp32x2_t>(x[s][j]);
        squares[j] = __fadd_rn(__fmul_rn(v.x, v.x), __fmul_rn(v.y, v.y));
      }
      x[s].store(assume_global(m_params.x_out), (m_row * kHcStreams + s) * kStreamVecs + m_col);
      float sum = 0.0f;
#pragma unroll
      for (uint32_t j = 0; j < kVecPairs<bf16_t>; ++j) {
        sum = __fadd_rn(sum, squares[j]);
      }
      // the odd thread continues its even neighbour's sequence
      float cont = __shfl_up_sync(0xffffffffu, sum, 1);
#pragma unroll
      for (uint32_t j = 0; j < kVecPairs<bf16_t>; ++j) {
        cont = __fadd_rn(cont, squares[j]);
      }
      if (threadIdx.x & 1) smem.put(s, cont);
    }
    float total[kHcStreams];
    smem.reduce(total);
#pragma unroll
    for (uint32_t s = 0; s < kHcStreams; ++s) {
      const float factor = rsqrtf(__fadd_rn(__fmul_rn(total[s], 1.0f / static_cast<float>(kHcHidden)), m_params.eps));
      Vec out;
#pragma unroll
      for (uint32_t j = 0; j < kVecPairs<bf16_t>; ++j) {
        const auto v = cast<fp32x2_t>(x[s][j]);
        const auto w = cast<fp32x2_t>(m_weight[s][j]);
        out[j] = cast<bf16x2_t>(fp32x2_t{
            __fmul_rn(__fmul_rn(v.x, factor), __fadd_rn(1.0f, w.x)),
            __fmul_rn(__fmul_rn(v.y, factor), __fadd_rn(1.0f, w.y))});
      }
      out.store(assume_global(m_params.normed), (m_row * kHcStreams + s) * kStreamVecs + m_col);
    }
  }

 private:
  const Params& m_params;
  uint32_t m_row;
  uint32_t m_col;
  Vec m_residual[kHcStreams];
  Vec m_weight[kHcStreams];
  float m_gate[kHcStreams];
};

static_assert(Epilogue<HcBoundaryNorm>);

}  // namespace sglang::device::distributed::push

namespace sglang::host::distributed::push {

template <uint32_t kWorldSize, uint32_t kHiddenSize, uint32_t kClusterSize, bool kUsePDL>
void all_reduce_hc_boundary(
    CommunicatorRef comm,
    TensorView partial,
    TensorView residual,
    TensorView gate_in,
    TensorView x_out,
    TensorView norm_weight,
    TensorView normed,
    TensorView down,
    TensorView up,
    TensorView inject,
    TensorView t,
    TensorView gate_out,
    TensorView mixed,
    float eps) {
  namespace hcb = sglang::hc_boundary_sm120;
  using device::distributed::push::kHcCluster;
  using device::distributed::push::kHcHidden;
  static_assert(kHiddenSize == kHcHidden && kClusterSize == kHcCluster);
  using Launcher = PushLauncher<kWorldSize, kHiddenSize, kClusterSize, kUsePDL, /*kTwoShot=*/false>;
  using Pro = Load;
  using Epi = device::distributed::push::HcBoundaryNorm;
  using host::TensorMatcher;
  CallShape shape;
  const auto pro = Pro::make_params(shape, partial, kHiddenSize);
  auto& T = shape.m_tokens;
  auto& device = shape.m_device;
  constexpr int64_t kWidth = 4 * kHiddenSize;
  TensorMatcher({T, kWidth})
      .with_dtype<bf16_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(residual)
      .verify(x_out)
      .verify(normed);
  TensorMatcher({T, 4}).with_dtype<fp32_t>().with_device(device).verify(gate_in).verify(gate_out);
  TensorMatcher({kWidth}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(norm_weight);
  TensorMatcher({256, kWidth}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(down);
  TensorMatcher({kWidth, 256}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(up);
  TensorMatcher({4, kWidth}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(inject);
  TensorMatcher({T, 256}).with_dtype<bf16_t>().with_device(device).verify(t);
  TensorMatcher({T, kHiddenSize}).with_dtype<bf16_t>().with_device(device).verify(mixed);
  const int64_t rows = shape.get_num_tokens();
  CHECK_HOST(rows >= 1 && rows <= 16) << "HC boundary fusion takes 1..16 rows, got " << rows;
  const Epi::Params epi{
      .residual = get_pointer<const bf16_t>(residual),
      .gate_in = get_pointer<const float>(gate_in),
      .norm_w = get_pointer<const bf16_t>(norm_weight),
      .x_out = get_pointer<bf16_t>(x_out),
      .normed = get_pointer<bf16_t>(normed),
      .eps = eps,
  };
  // Release the down kernel after the push, as the unfused norm kernel releases it at its start: it loads its
  // weights while this kernel polls (its PDL wait still covers the whole of this grid).
  Launcher::template launch<TRIGGER_AFTER_PUSH, Pro, Epi>(comm, shape, pro, epi);

  hcb::BoundaryOperands o{};
  o.down = static_cast<hcb::bf16 const*>(down.data_ptr());
  o.up = static_cast<hcb::bf16 const*>(up.data_ptr());
  o.inject = static_cast<hcb::bf16 const*>(inject.data_ptr());
  o.normed = static_cast<hcb::bf16*>(normed.data_ptr());
  o.t = static_cast<hcb::bf16*>(t.data_ptr());
  o.gate_out = static_cast<float*>(gate_out.data_ptr());
  o.out = static_cast<hcb::bf16*>(mixed.data_ptr());
  o.eps = eps;
  o.rows = static_cast<int>(rows);
  o.device = shape.get_device();
  if (rows < 8) return hcb::launch_boundary_tile_down_up<false, false>(o);
  if (rows == 8) return hcb::launch_boundary_tile_down_up<true, false>(o);
  return hcb::launch_boundary_tile_down_up<true, true>(o);
}

}  // namespace sglang::host::distributed::push
