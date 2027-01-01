// SPDX-License-Identifier: Apache-2.0
// Persistent block-FP8 MoE (gate_up -> SiLU*up -> down) for a few tokens on SM90, one launch.
//
// Replaces the gate-up input quant, gate-up GEMM, SwiGLU + FP8 quant and down GEMM of the Triton
// fused MoE when at most kTok tokens are routed (H = 2048, I = 256, 128x128 block scales).
// One CTA per SM (all CTAs must be resident: grid <= SMs): a producer lane streams 8 KB weight
// tiles with 128B-swizzled TMA into one ring per consumer warpgroup, and the two warpgroups run
// FP8 wgmma with the weights as A (M = 64) and the tokens as B (N = 8 / 16) from swizzled shared
// memory, so no operand is converted or reloaded.
//   - Every CTA derives the routed experts (slots: expert x occurrence within a token, in
//     first-use order) and quantizes x per (token, 128) group like per_token_group_quant_fp8.
//   - Gate-up items (slot, 16 act columns) are striped over the CTAs: tile rows 0-31 are the 16
//     gate + 16 up rows at K block kb, rows 32-63 the same rows at kb + 8 (one 5D TMA box),
//     against N = 16 (tokens at kb | kb + 8); warpgroup w takes kb = 4w .. 4w + 3. The four
//     partials are summed in a fixed order, rounded to BF16 like the GEMM output, and
//     SiLU(gate) * up is stored as BF16 rows per slot; each CTA then publishes once.
//   - Down items (slot, 64 output rows) are split into contiguous ranges, so a CTA needs at most
//     two slots: once every CTA has published, each warpgroup quantizes those rows per 128 group
//     (like silu_and_mul_block_quant) and runs every other item of the range. Weighted BF16
//     results are written per (token, expert) pair for the usual top-k combine.
// Numerics follow the Triton block-FP8 path: per 128-K block one wgmma chain, scaled by
// x_scale * w_scale into an FP32 accumulator; reductions run in a fixed order (deterministic).
//
// The sync workspace (int32, [kSyncWords]) must be zero before the first launch; the last CTA to
// finish leaves it zeroed. Launches sharing a workspace must not overlap.

#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>

#include "route_warp.cuh"
#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace sglang::sm90_small_m_fp8_moe {

constexpr int kTok = 8;
constexpr int kMaxSlots = 64;
constexpr int kH = 2048;
constexpr int kI = 256;
constexpr int kKb = kH / 128;      // K blocks of the gate-up GEMM
constexpr int kGuItems = kI / 16;  // gate-up items per slot
constexpr int kDnTiles = kH / 64;  // down items (64 output rows) per slot
constexpr int kStageBytes = 8192;  // 64 rows x 128 B
constexpr int kStages = 9;         // per warpgroup ring
constexpr int kConsumerThreads = 256;
constexpr int kProducerWarp = 8;
constexpr int kScaleWarp = 9;
constexpr int kThreads = 320;
constexpr float kFp8Max = 448.0f;
constexpr float kMinAbsMax = 1e-10f;
constexpr int kSyncWords = 2 + kMaxSlots;
constexpr int kGridCounter = 1 + kMaxSlots;

struct alignas(64) Params {
  CUtensorMap w1_map;      // w1 bytes as 5D [half][gate | up x E][row][K block][128 B], 128B swizzle
  CUtensorMap w2_map;      // [E * H, I] e4m3 bytes, box 64 rows x 128 B, 128B swizzle
  const __nv_bfloat16* x;  // [M, H]
  const int32_t* ids;      // [M, topk] (kRoute: written by CTA 0)
  const float* topk_w;     // [M, topk] (kRoute: written by CTA 0)
  const void* logits;      // kRoute: router logits [M, E]
  int64_t logits_stride;
  bool renormalize;
  const float* s1;     // [E, 2I/128, H/128]
  const float* s2;     // [E, H/128, I/128]
  __nv_bfloat16* out;  // [M * topk, H]
  __nv_bfloat16* act;  // [kMaxSlots * kTok, I] scratch, slot-major, zero rows for absent tokens
  int* sync;           // [kSyncWords]
  int64_t x_stride;
  int m;
  int topk;
};

struct Smem {
  alignas(1024) uint8_t stage[2][kStages][kStageBytes];
  alignas(1024) uint8_t xq[kKb / 2][2 * kTok * 128];  // pair p: n-rows 0-7 = K block p, 8-15 = K block p + 8
  alignas(1024) uint8_t actq[2][2][2][kTok * 128];    // [warpgroup][slot sa | sb][K block]
  float red[2][4][32][kTok];
  alignas(16) float s1s[kMaxSlots * 4 * kKb];
  alignas(16) float s2s[kMaxSlots * kKb * 2];
  float xs[kTok][kKb];
  float actsc[2][2][kTok][2];
  alignas(16) __nv_bfloat16 otile[8][kTok * 16];
  float tw[kMaxSlots];
  int slot_e[kMaxSlots];
  int pair_of[kMaxSlots * kTok];
  int slot_of_pair[kMaxSlots];
  int ids[kMaxSlots];
  int rank[kMaxSlots];
  unsigned leader_mask[2];
  uint64_t full[2][kStages];
  uint64_t empty[2][kStages];
  uint64_t scales;
};

namespace {

__device__ __forceinline__ uint64_t sw128_desc(const void* p) {
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  return static_cast<uint64_t>((a & 0x3FFFFu) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}

__device__ __forceinline__ void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
template <int kPending>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(kPending) : "memory");
}
template <int kN>
__device__ __forceinline__ void pin(float (&x)[kN]) {
#pragma unroll
  for (int i = 0; i < kN; ++i)
    asm volatile("" : "+f"(x[i])::"memory");
}

template <int kAcc>
__device__ __forceinline__ void wgmma_n8(float (&d)[4], uint64_t a, uint64_t b) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "l"(a), "l"(b), "n"(kAcc));
}

template <int kAcc>
__device__ __forceinline__ void wgmma_n16(float (&d)[8], uint64_t a, uint64_t b) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "l"(a), "l"(b), "n"(kAcc));
}

__device__ __forceinline__ void
tma_5d(void* dst, const CUtensorMap* map, int c0, int c1, int c2, int c3, int c4, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5, "
      "%6}], [%7];" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))),
      "l"(map),
      "r"(c0),
      "r"(c1),
      "r"(c2),
      "r"(c3),
      "r"(c4),
      "r"(static_cast<uint32_t>(__cvta_generic_to_shared(bar)))
      : "memory");
}

__device__ __forceinline__ void fence_async_smem() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

// Triton's fp32 `/` (div.full.f32).
__device__ __forceinline__ float fdiv_full(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ uint32_t quant_e4m3x4(const float* v, float scale) {
  float q[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    q[i] = fminf(fmaxf(fdiv_full(v[i], scale), -kFp8Max), kFp8Max);
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(q[0], q[1]), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(q[2], q[3]), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}

__device__ __forceinline__ void bf16x8_to_float(const uint4& u, float* f) {
  const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 v = __bfloat1622float2(b[i]);
    f[2 * i] = v.x;
    f[2 * i + 1] = v.y;
  }
}

__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ float round_bf16(float v) {
  return __bfloat162float(__float2bfloat16(v));
}

// Byte offset of (row, 16-byte chunk) in a 128B-swizzled tile of 128-byte rows (1024-byte aligned).
__device__ __forceinline__ int sw128(int row, int chunk) {
  return row * 128 + ((chunk ^ (row & 7)) << 4);
}

// kRoute: route the tokens here from the router logits (softmax top-k, the route_warp kernel's
// code, so the ids and weights are bit-identical to it) instead of reading topk ids / weights.
template <bool kPDL, int kE, typename TLogit>
__global__ void __launch_bounds__(kThreads, 1) small_m_moe_kernel(const __grid_constant__ Params p) {
  constexpr bool kRoute = !std::is_void_v<TLogit>;
  constexpr uint32_t kRouteK = 8;  // the host checks topk == kRouteK
  extern __shared__ uint8_t smem_raw[];
  Smem& sm = *reinterpret_cast<Smem*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t{1023});
  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int pairs = p.m * p.topk;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(&p.w1_map) : "memory");
    asm volatile("prefetch.tensormap [%0];" ::"l"(&p.w2_map) : "memory");
#pragma unroll
    for (int w = 0; w < 2; ++w) {
#pragma unroll
      for (int s = 0; s < kStages; ++s) {
        device::ptx::mbar_init(&sm.full[w][s], 1);
        device::ptx::mbar_init(&sm.empty[w][s], 4);
      }
    }
    device::ptx::mbar_init(&sm.scales, 1);
    device::ptx::fence_barrier_init();
  }

  device::PDLWaitPrimary<kPDL>();
  // The combine kernel after us waits for our completion; let it launch next to our CTAs.
  device::PDLTriggerSecondary<kPDL>();
  // Consumer warp w loads token w's row now so the load overlaps the routing below.
  uint4 xraw[kH / 256];
#pragma unroll
  for (int i = 0; i < kH / 256; ++i) {
    xraw[i] = warp < p.m ? __ldg(reinterpret_cast<const uint4*>(p.x + warp * p.x_stride) + i * 32 + lane)
                         : make_uint4(0, 0, 0, 0);
  }

  // ---- routing: slots in first-use order (identical in every CTA)
  for (int i = tid; i < kMaxSlots * kTok; i += kThreads)
    sm.pair_of[i] = -1;
  // kRoute: a token's top-k experts are distinct, so a pair's slot leader is the first pair
  // routed to its expert.
  __shared__ int first_of[kRoute ? kE : 1];
  if constexpr (kRoute) {
    for (int i = tid; i < kE; i += kThreads)
      first_of[i] = kMaxSlots;
  }
  // A slot is (expert, occurrence within the token): a token routed twice to one expert gets two
  // slots, so every (slot, token) maps to at most one pair.
  if constexpr (kRoute) {
    // Warp t routes token t; its scratch is ring stage memory no TMA has written yet.
    namespace rw = moe::route_warp;
    constexpr uint32_t kPitch = rw::smem_pitch(kE / 32);
    static_assert(2 * kTok * 32 * kPitch * 4 <= kStages * kStageBytes, "routing scratch");
    if (tid < kMaxSlots && tid >= pairs) {
      sm.ids[tid] = -1;
      sm.rank[tid] = 0;
      sm.tw[tid] = 0.0f;
    }
    if (warp < p.m) {
      rw::Params rp{};
      rp.logits = p.logits;
      rp.logits_stride = p.logits_stride;
      rp.num_tokens = p.m;
      rp.scale = 1.0f;
      rp.renormalize = p.renormalize;
      float* s_val = reinterpret_cast<float*>(sm.stage[0][0]) + warp * 2 * 32 * kPitch;
      uint32_t* s_key = reinterpret_cast<uint32_t*>(s_val + 32 * kPitch);
      const rw::RouteSlot r =
          rw::route_warp_token<kE, kRouteK, 1, 1, rw::Scoring::SOFTMAX, TLogit, float, false, false>(
              rp, nullptr, warp, lane, s_val, s_key);
      if (lane < p.topk) {
        const int pair = warp * p.topk + lane;
        sm.ids[pair] = static_cast<int>(r.expert);
        sm.rank[pair] = 0;  // a token's top-k experts are distinct
        sm.tw[pair] = r.w;
        if (blockIdx.x == 0) {
          const_cast<int32_t*>(p.ids)[pair] = static_cast<int32_t>(r.expert);
          const_cast<float*>(p.topk_w)[pair] = r.w;
        }
      }
    }
    fence_async_smem();  // TMA overwrites the scratch later
  } else if (tid < kMaxSlots) {
    int e = -1, rank = 0;
    if (tid < pairs) {
      e = p.ids[tid];
      for (int q = tid - tid % p.topk; q < tid; ++q)
        rank += p.ids[q] == e;
    }
    sm.ids[tid] = e;
    sm.rank[tid] = rank;
    sm.tw[tid] = tid < pairs ? p.topk_w[tid] : 0.0f;
  }
  __syncthreads();
  bool leader = false;
  int first = tid;
  if constexpr (kRoute) {
    const bool routed = tid < pairs && sm.ids[tid] >= 0;
    if (routed) atomicMin(&first_of[sm.ids[tid]], tid);
    __syncthreads();
    if (routed) {
      first = first_of[sm.ids[tid]];
      leader = first == tid;
    }
  } else if (tid < pairs) {
    const int e = sm.ids[tid], rank = sm.rank[tid];
#pragma unroll
    for (int q = kMaxSlots - 1; q >= 0; --q) {
      if (q < tid && sm.ids[q] == e && sm.rank[q] == rank) first = q;
    }
    leader = e >= 0 && first == tid;
  }
  if (warp < 2) {
    const unsigned mask = __ballot_sync(0xffffffffu, leader);
    if (lane == 0) sm.leader_mask[warp] = mask;
  }
  __syncthreads();
  const unsigned m0 = sm.leader_mask[0];
  const int n_slots = __popc(m0) + __popc(sm.leader_mask[1]);
  if (leader) {
    const int slot =
        tid < 32 ? __popc(m0 & ((1u << tid) - 1u)) : __popc(m0) + __popc(sm.leader_mask[1] & ((1u << (tid - 32)) - 1u));
    sm.slot_of_pair[tid] = slot;
    sm.slot_e[slot] = sm.ids[tid];
  }
  __syncthreads();
  if (tid < pairs && sm.ids[tid] >= 0) {
    sm.pair_of[sm.slot_of_pair[first] * kTok + tid / p.topk] = tid;
  }
  __syncthreads();

  const int n_gu = n_slots * kGuItems;
  const int n_dn = n_slots * kDnTiles;

  if (warp == kProducerWarp) {
    // ---- producer: lane 0 streams the weight tiles of each item
    if (lane == 0) {
      int q[2] = {0, 0};  // stages issued per ring
      auto next_stage = [&](int w) {
        const int st = q[w] % kStages;
        device::ptx::mbar_wait_parity(&sm.empty[w][st], ((q[w] / kStages) & 1) ^ 1);
        ++q[w];
        device::ptx::mbar_arrive_expect_tx(&sm.full[w][st], kStageBytes);
        return st;
      };
      for (int item = blockIdx.x; item < n_gu; item += gridDim.x) {
        const int slot = item / kGuItems, j = item % kGuItems;
        const int e = sm.slot_e[slot];
        for (int s = 0; s < 4; ++s) {
#pragma unroll
          for (int w = 0; w < 2; ++w) {
            const int st = next_stage(w);
            // One box: [K half][gate | up][16 rows][128 B] = tile rows 0-31 at K block kp, 32-63 at kp + 8.
            tma_5d(sm.stage[w][st], &p.w1_map, 0, 4 * w + s, 16 * j, 2 * e, 0, &sm.full[w][st]);
          }
        }
      }
      const int c0 = static_cast<int>(static_cast<int64_t>(blockIdx.x) * n_dn / gridDim.x);
      const int c1 = static_cast<int>(static_cast<int64_t>(blockIdx.x + 1) * n_dn / gridDim.x);
      for (int it = c0; it < c1; ++it) {
        const int w = (it - c0) & 1;
        const int slot = it / kDnTiles, tile = it % kDnTiles;
        const int e = sm.slot_e[slot];
        for (int kb = 0; kb < 2; ++kb) {
          const int st = next_stage(w);
          device::ptx::cp_async_bulk_tensor_2d(
              sm.stage[w][st], &p.w2_map, kb * 128, e * kH + 64 * tile, &sm.full[w][st]);
        }
      }
    }
  } else if (warp == kScaleWarp) {
    // ---- every slot's weight scales (a separate warp: the producer lane blocks on the ring)
    constexpr int kS1 = 4 * kKb, kS2 = kKb * 2;
    if (lane == 0) device::ptx::mbar_arrive_expect_tx(&sm.scales, n_slots * (kS1 + kS2) * 4);
    __syncwarp();
    for (int s = lane; s < n_slots; s += 32) {
      const int64_t e = sm.slot_e[s];
      device::ptx::cp_async_bulk_g2s(sm.s1s + s * kS1, p.s1 + e * kS1, kS1 * 4, &sm.scales);
      device::ptx::cp_async_bulk_g2s(sm.s2s + s * kS2, p.s2 + e * kS2, kS2 * 4, &sm.scales);
    }
  } else {
    // ---- consumer warpgroups
    const int wg = warp / 4;
    const int wl = warp % 4;
    const int g = lane >> 2;
    const int t = lane & 3;
    // Pairs routed to no expert (negative ids) get zero rows.
    if (blockIdx.x == 0) {
      for (int pr = 0; pr < pairs; ++pr) {
        if (sm.ids[pr] >= 0) continue;
        for (int c = tid; c < kH; c += kConsumerThreads)
          p.out[static_cast<int64_t>(pr) * kH + c] = __float2bfloat16(0.0f);
      }
    }
    // Quantize x per (token, 128) group into the swizzled B tiles: warp w owns token w.
    {
      const int m = warp;
#pragma unroll
      for (int i = 0; i < kH / 256; ++i) {
        const int c = i * 32 + lane;  // 8 values; lanes 0-15 / 16-31 hold K blocks 2i / 2i+1
        float v[8];
        bf16x8_to_float(xraw[i], v);
        float amax = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k)
          amax = fmaxf(amax, fabsf(v[k]));
#pragma unroll
        for (int off = 8; off > 0; off >>= 1)
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float scale = fdiv_full(fmaxf(amax, kMinAbsMax), kFp8Max);
        const int kb = c / 16;
        const int n = m + kTok * (kb / 8);
        *reinterpret_cast<uint2*>(sm.xq[kb % 8] + sw128(n, (c % 16) / 2) + (c % 2) * 8) =
            make_uint2(quant_e4m3x4(v, scale), quant_e4m3x4(v + 4, scale));
        if ((lane & 15) == 0) sm.xs[m][kb] = scale;
      }
    }
    fence_async_smem();
    device::ptx::bar_sync(1, kConsumerThreads);
    device::ptx::mbar_wait_parity(&sm.scales, 0);

    const int tok0 = 2 * t, tok1 = 2 * t + 1;
    int q = 0;   // ring position of this warpgroup
    int ri = 0;  // gate-up items done
    // ---- gate-up items, striped over the CTAs; both warpgroups share each item
    for (int item = blockIdx.x; item < n_gu; item += gridDim.x) {
      const int slot = item / kGuItems;
      const int j = item % kGuItems;
      // Warp wl holds tile rows 16 wl ..: gate / up at kb (wl 0 / 1), gate / up at kb + 8 (wl 2 / 3).
      const bool hi_k = wl >= 2;
      const int nblk = ((wl & 1) ? 2 : 0) + j / 8;
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float dd[2][8] = {};
      // Stage s's wgmma chain overlaps the wait for stage s + 1; one chain stays in flight.
      auto finish = [&](int s, const float (&r)[8]) {
        __syncwarp();
        if (lane == 0) device::ptx::mbar_arrive(&sm.empty[wg][(q + s) % kStages]);
        const int kp = 4 * wg + s;
        const int kb = hi_k ? kp + 8 : kp;
        const float wsc = sm.s1s[(slot * 4 + nblk) * kKb + kb];
        const float x0 = sm.xs[tok0][kb] * wsc, x1 = sm.xs[tok1][kb] * wsc;
        acc[0] += (hi_k ? r[4] : r[0]) * x0;
        acc[1] += (hi_k ? r[5] : r[1]) * x1;
        acc[2] += (hi_k ? r[6] : r[2]) * x0;
        acc[3] += (hi_k ? r[7] : r[3]) * x1;
      };
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int st = (q + s) % kStages;
        device::ptx::mbar_wait_parity(&sm.full[wg][st], ((q + s) / kStages) & 1);
        const uint64_t da = sw128_desc(sm.stage[wg][st]);
        const uint64_t db = sw128_desc(sm.xq[4 * wg + s]);
        wg_fence();
        wgmma_n16<0>(dd[s & 1], da, db);
        wgmma_n16<1>(dd[s & 1], da + 2, db + 2);
        wgmma_n16<1>(dd[s & 1], da + 4, db + 4);
        wgmma_n16<1>(dd[s & 1], da + 6, db + 6);
        wg_commit();
        if (s > 0) {
          wg_wait<1>();
          pin(dd[(s - 1) & 1]);
          finish(s - 1, dd[(s - 1) & 1]);
        }
      }
      wg_wait<0>();
      pin(dd[1]);
      finish(3, dd[1]);
      q += 4;
      const int b = ri & 1;
      float (*red)[kTok] = sm.red[b][wg * 2 + (hi_k ? 1 : 0)];
      const int row = (wl & 1) * 16 + g;
      red[row][tok0] = acc[0];
      red[row][tok1] = acc[1];
      red[row + 8][tok0] = acc[2];
      red[row + 8][tok1] = acc[3];
      device::ptx::bar_sync(1, kConsumerThreads);
      if (tid < 16 * kTok) {
        const int col = tid >> 3, m = tid & 7;
        float gs = 0.0f, us = 0.0f;
#pragma unroll
        for (int pp = 0; pp < 4; ++pp) {
          gs += sm.red[b][pp][col][m];
          us += sm.red[b][pp][16 + col][m];
        }
        const float gb = round_bf16(gs), ub = round_bf16(us);
        const float a = sm.pair_of[slot * kTok + m] >= 0 ? gb * fdiv_full(1.0f, 1.0f + __expf(-gb)) * ub : 0.0f;
        p.act[(slot * kTok + m) * kI + 16 * j + col] = __float2bfloat16(a);
      }
      ++ri;
    }
    // Publish this CTA's activation rows (the barrier orders every consumer thread's stores).
    device::ptx::bar_sync(1, kConsumerThreads);
    if (tid == 0) {
      asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.sync + kGridCounter) : "memory");
    }

    // ---- down items: a contiguous range per CTA (at most two slots), items alternating warpgroups
    const int c0 = static_cast<int>(static_cast<int64_t>(blockIdx.x) * n_dn / gridDim.x);
    const int c1 = static_cast<int>(static_cast<int64_t>(blockIdx.x + 1) * n_dn / gridDim.x);
    if (c0 + wg < c1) {
      const int sa = c0 / kDnTiles, sb = (c1 - 1) / kDnTiles;
      if (lane == 0) {
        while (ld_acquire(p.sync + kGridCounter) < static_cast<int>(gridDim.x))
          __nanosleep(32);
      }
      __syncwarp();
      // Quantize this warpgroup's copy of slot sa / sb (buffers 0 / 1): warp wl owns tokens 2 wl, 2 wl + 1.
      uint4 raw[2][2];
#pragma unroll
      for (int ss = 0; ss < 2; ++ss) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const int slot = ss ? sb : sa;
          raw[ss][r] = __ldcg(reinterpret_cast<const uint4*>(p.act + (slot * kTok + 2 * wl + r) * kI) + lane);
        }
      }
#pragma unroll
      for (int ss = 0; ss < 2; ++ss) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const int m = 2 * wl + r;
          float v[8];
          bf16x8_to_float(raw[ss][r], v);
          float amax = 0.0f;
#pragma unroll
          for (int k = 0; k < 8; ++k)
            amax = fmaxf(amax, fabsf(v[k]));
#pragma unroll
          for (int off = 8; off > 0; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
          const float scale = fdiv_full(fmaxf(amax, kMinAbsMax), kFp8Max);
          *reinterpret_cast<uint2*>(sm.actq[wg][ss][lane / 16] + sw128(m, (lane % 16) / 2) + (lane % 2) * 8) =
              make_uint2(quant_e4m3x4(v, scale), quant_e4m3x4(v + 4, scale));
          if ((lane & 15) == 0) sm.actsc[wg][ss][m][lane / 16] = scale;
        }
      }
      fence_async_smem();
      device::ptx::bar_sync(2 + wg, 128);
      for (int it = c0 + wg; it < c1; it += 2) {
        const int slot = it / kDnTiles;
        const int tile = it % kDnTiles;  // 64 output rows
        const int ss = slot == sa ? 0 : 1;
        float dd[2][4] = {};
        const uint64_t db0 = sw128_desc(sm.actq[wg][ss][0]), db1 = sw128_desc(sm.actq[wg][ss][1]);
        const int st0 = q % kStages, st1 = (q + 1) % kStages;
        device::ptx::mbar_wait_parity(&sm.full[wg][st0], (q / kStages) & 1);
        device::ptx::mbar_wait_parity(&sm.full[wg][st1], ((q + 1) / kStages) & 1);
        const uint64_t da0 = sw128_desc(sm.stage[wg][st0]), da1 = sw128_desc(sm.stage[wg][st1]);
        wg_fence();
        wgmma_n8<0>(dd[0], da0, db0);
        wgmma_n8<1>(dd[0], da0 + 2, db0 + 2);
        wgmma_n8<1>(dd[0], da0 + 4, db0 + 4);
        wgmma_n8<1>(dd[0], da0 + 6, db0 + 6);
        wgmma_n8<0>(dd[1], da1, db1);
        wgmma_n8<1>(dd[1], da1 + 2, db1 + 2);
        wgmma_n8<1>(dd[1], da1 + 4, db1 + 4);
        wgmma_n8<1>(dd[1], da1 + 6, db1 + 6);
        wg_commit();
        wg_wait<0>();
        pin(dd[0]);
        pin(dd[1]);
        __syncwarp();
        if (lane == 0) {
          device::ptx::mbar_arrive(&sm.empty[wg][st0]);
          device::ptx::mbar_arrive(&sm.empty[wg][st1]);
        }
        q += 2;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
          const float wsc = sm.s2s[(slot * kKb + tile / 2) * 2 + kb];
          const float x0 = sm.actsc[wg][ss][tok0][kb] * wsc, x1 = sm.actsc[wg][ss][tok1][kb] * wsc;
          acc[0] += dd[kb][0] * x0;
          acc[1] += dd[kb][1] * x1;
          acc[2] += dd[kb][2] * x0;
          acc[3] += dd[kb][3] * x1;
        }
        // Stage the warp's 16 rows x 8 tokens; store each token's rows as two 16-byte chunks.
        __nv_bfloat16* ot = sm.otile[warp];
        const float tw0 = sm.tw[max(sm.pair_of[slot * kTok + tok0], 0)];
        const float tw1 = sm.tw[max(sm.pair_of[slot * kTok + tok1], 0)];
        ot[tok0 * 16 + g] = __float2bfloat16(acc[0] * tw0);
        ot[tok1 * 16 + g] = __float2bfloat16(acc[1] * tw1);
        ot[tok0 * 16 + g + 8] = __float2bfloat16(acc[2] * tw0);
        ot[tok1 * 16 + g + 8] = __float2bfloat16(acc[3] * tw1);
        __syncwarp();
        if (lane < 2 * kTok) {
          const int pr = sm.pair_of[slot * kTok + lane / 2];
          if (pr >= 0) {
            *reinterpret_cast<uint4*>(p.out + static_cast<int64_t>(pr) * kH + 64 * tile + 16 * wl + (lane & 1) * 8) =
                reinterpret_cast<const uint4*>(ot)[lane];
          }
        }
        __syncwarp();
      }
    }
  }
  // ---- the last CTA leaves the grid counter zeroed for the next launch
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    const int done = atomicAdd(p.sync, 1);
    if (done == static_cast<int>(gridDim.x) - 1) {
      __threadfence();
      p.sync[kGridCounter] = 0;
      __threadfence();
      atomicExch(p.sync, 0);
    }
  }
}

}  // namespace

// x [M, H] bf16 (M <= 8), topk_ids [M, topk] int32, topk_weights [M, topk] fp32, w1 [E, 2I, H] /
// w2 [E, H, I] e4m3 with fp32 128x128 block scales, out [M * topk, H] bf16, act [>= 64 * 8, I] bf16,
// sync [kSyncWords] int32 (zeroed once).
inline void small_m_fp8_moe_impl(
    tvm::ffi::TensorView x,
    const tvm::ffi::TensorView* logits,
    bool renormalize,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView topk_weights,
    tvm::ffi::TensorView w1,
    tvm::ffi::TensorView s1,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView s2,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView act,
    tvm::ffi::TensorView sync,
    int64_t grid,
    int64_t pdl) {
  using namespace host;
  auto M = SymbolicSize{"m"};
  auto H = SymbolicSize{"hidden"};
  auto E = SymbolicSize{"experts"};
  auto N1 = SymbolicSize{"gate_up"};
  auto I = SymbolicSize{"inter"};
  auto T = SymbolicSize{"topk"};
  auto P = SymbolicSize{"pairs"};
  auto A = SymbolicSize{"act_rows"};
  auto G1 = SymbolicSize{"s1_n"};
  auto GH = SymbolicSize{"s_h"};
  auto GI = SymbolicSize{"s2_k"};
  auto SX = SymbolicSize{"x_stride"};
  auto Y = SymbolicSize{"sync"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({M, H}).with_strides({SX, 1}).with_dtype<bf16_t>().with_device(device).verify(x);
  TensorMatcher({M, T}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
  TensorMatcher({M, T}).with_dtype<float>().with_device(device).verify(topk_weights);
  TensorMatcher({E, N1, H}).with_dtype<fp8_e4m3_t>().with_device(device).verify(w1);
  TensorMatcher({E, G1, GH}).with_dtype<float>().with_device(device).verify(s1);
  TensorMatcher({E, H, I}).with_dtype<fp8_e4m3_t>().with_device(device).verify(w2);
  TensorMatcher({E, GH, GI}).with_dtype<float>().with_device(device).verify(s2);
  TensorMatcher({P, H}).with_dtype<bf16_t>().with_device(device).verify(out);
  TensorMatcher({A, I}).with_dtype<bf16_t>().with_device(device).verify(act);
  TensorMatcher({Y}).with_dtype<int32_t>().with_device(device).verify(sync);
  const int m = static_cast<int>(M.unwrap());
  const int topk = static_cast<int>(T.unwrap());
  const int64_t experts = E.unwrap();
  RuntimeCheck(
      H.unwrap() == kH && I.unwrap() == kI && N1.unwrap() == 2 * kI, "small_m_fp8_moe: only H = 2048, I = 256");
  RuntimeCheck(G1.unwrap() == 4 && GH.unwrap() == kKb && GI.unwrap() == 2, "small_m_fp8_moe: 128x128 block scales");
  RuntimeCheck(grid >= kMaxSlots, "small_m_fp8_moe: a CTA's down range must span at most two slots");
  RuntimeCheck(m >= 1 && m <= kTok && m * topk <= kMaxSlots, "small_m_fp8_moe: at most 8 tokens and 64 pairs");
  RuntimeCheck(P.unwrap() == m * topk && A.unwrap() >= kMaxSlots * kTok, "small_m_fp8_moe: out/act rows");
  RuntimeCheck(Y.unwrap() >= kSyncWords, "small_m_fp8_moe: sync workspace");
  RuntimeCheck(
      SX.unwrap() % 8 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "small_m_fp8_moe: x alignment");
  RuntimeCheck(
      reinterpret_cast<uintptr_t>(act.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
      "small_m_fp8_moe: act/out alignment");
  RuntimeCheck(
      reinterpret_cast<uintptr_t>(s1.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(s2.data_ptr()) % 16 == 0,
      "small_m_fp8_moe: scale alignment");
  RuntimeCheck(
      reinterpret_cast<uintptr_t>(w1.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w2.data_ptr()) % 16 == 0,
      "small_m_fp8_moe: weight alignment");
  Params p{};
  const tma::TensorMapParams sw{.swizzle = CU_TENSOR_MAP_SWIZZLE_128B};
  // w1 bytes as [half 2][gate/up x expert 2E][row 256][K block 8][128 B] (innermost first below).
  p.w1_map = tma::make_map(
      w1.data_ptr(),
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      {128, 8, static_cast<cuuint64_t>(kI), static_cast<cuuint64_t>(experts * 2), 2},
      {128, static_cast<cuuint64_t>(kH), static_cast<cuuint64_t>(kI) * kH, 1024},
      {128, 1, 16, 2, 2},
      sw);
  p.w2_map = tma::make_map(
      w2.data_ptr(),
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      {static_cast<cuuint64_t>(kI), static_cast<cuuint64_t>(experts * kH)},
      {static_cast<cuuint64_t>(kI)},
      {128, 64},
      sw);
  p.x = static_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ids = static_cast<const int32_t*>(topk_ids.data_ptr());
  p.topk_w = static_cast<const float*>(topk_weights.data_ptr());
  p.s1 = static_cast<const float*>(s1.data_ptr());
  p.s2 = static_cast<const float*>(s2.data_ptr());
  p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  p.act = static_cast<__nv_bfloat16*>(act.data_ptr());
  p.sync = static_cast<int*>(sync.data_ptr());
  p.x_stride = SX.unwrap();
  p.m = m;
  p.topk = topk;
  const size_t smem = sizeof(Smem) + 1024;
  const DLDevice dev = device.unwrap();
  const int g = static_cast<int>(grid);
  auto run = [&](auto kernel) {
    RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    LaunchKernel(g, kThreads, dev, smem).enable_pdl(pdl != 0)(kernel, p);
  };
  if (logits != nullptr) {
    auto L = SymbolicSize{"logits_stride"};
    TensorMatcher({M, E}).with_strides({L, 1}).with_dtype<bf16_t>().with_device(device).verify(*logits);
    RuntimeCheck(experts == 256 && topk == 8, "small_m_fp8_moe: routing needs 256 experts, top 8");
    RuntimeCheck(
        L.unwrap() % 8 == 0 && reinterpret_cast<uintptr_t>(logits->data_ptr()) % 16 == 0,
        "small_m_fp8_moe: logits alignment");
    p.logits = logits->data_ptr();
    p.logits_stride = L.unwrap();
    p.renormalize = renormalize;
    if (pdl != 0)
      run(small_m_moe_kernel<true, 256, bf16_t>);
    else
      run(small_m_moe_kernel<false, 256, bf16_t>);
  } else if (pdl != 0) {
    run(small_m_moe_kernel<true, 0, void>);
  } else {
    run(small_m_moe_kernel<false, 0, void>);
  }
}

inline void small_m_fp8_moe(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView topk_weights,
    tvm::ffi::TensorView w1,
    tvm::ffi::TensorView s1,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView s2,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView act,
    tvm::ffi::TensorView sync,
    int64_t grid,
    int64_t pdl) {
  small_m_fp8_moe_impl(x, nullptr, false, topk_ids, topk_weights, w1, s1, w2, s2, out, act, sync, grid, pdl);
}

// Routes from logits (softmax top 8 of 256, optionally renormalized) and writes the topk ids /
// weights it used into 	opk_ids / 	opk_weights.
inline void small_m_fp8_moe_route(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView logits,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView topk_weights,
    tvm::ffi::TensorView w1,
    tvm::ffi::TensorView s1,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView s2,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView act,
    tvm::ffi::TensorView sync,
    int64_t grid,
    int64_t pdl,
    bool renormalize) {
  small_m_fp8_moe_impl(x, &logits, renormalize, topk_ids, topk_weights, w1, s1, w2, s2, out, act, sync, grid, pdl);
}

}  // namespace sglang::sm90_small_m_fp8_moe
