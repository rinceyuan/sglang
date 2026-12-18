// Fused MoE router + moe_align for tiny decode batches (2..8 tokens).
//
// One CTA, one warp per token. Each warp runs the route_warp scoring / top-k /
// renormalize code unchanged (same helpers, same instruction sequence), so the
// weights and ids are bit-identical to route_warp_kernel. After a CTA barrier
// the same CTA performs the single-CTA moe_align of moe_align_small_numel
// (Triton): "+1 offset" buckets, stable intra-bucket order by pair index,
// bucket-ordered block-padded offsets, pad slots = numel inside
// [0, num_tokens_post_pad), expert_ids for the used blocks and the optional
// inactive-prefix block count. This removes one launch (and its tail) from the
// routed-experts critical path.

#pragma once

#include "route_warp.cuh"

namespace sglang {
namespace moe::route_warp {

struct RouteAlignParams {
  const void* __restrict__ logits;  // [T, E]
  const void* __restrict__ bias;    // [E], optional for softmax
  float* __restrict__ out_w;        // [T, K]
  int32_t* __restrict__ out_i;      // [T, K]
  int32_t* __restrict__ sorted_ids;
  int32_t* __restrict__ expert_ids;
  int32_t* __restrict__ num_post;  // [1] or [2]
  int64_t logits_stride;
  uint32_t num_tokens;
  uint32_t block_size;
  float scale;
  bool renormalize;
  bool apply_scale;
};

inline constexpr uint32_t kRouteAlignMaxWarps = 8;

template <uint32_t E, uint32_t K, Scoring kScoring, typename T, typename TB, bool kBias, bool kWriteInactive>
__global__ __launch_bounds__(kRouteAlignMaxWarps * 32) void route_align_small_kernel(
    const __grid_constant__ RouteAlignParams p) {
  using namespace device;
  constexpr uint32_t kNumWarps = kRouteAlignMaxWarps;
  constexpr bool kSoftmax = kScoring == Scoring::SOFTMAX;
  constexpr uint32_t L = E / 32;
  constexpr uint32_t M = std::min(L, K);
  constexpr uint32_t V = kVecSize<T, L>;
  constexpr uint32_t VB = kVecSize<TB, L>;
  static_assert(E % 32 == 0 && L <= 16 && K >= 1 && K <= 32);
  static_assert(kBias || kSoftmax);

  constexpr uint32_t kPitch = smem_pitch(L);
  __shared__ float s_val[kNumWarps][32 * kPitch];
  __shared__ uint32_t s_key[kNumWarps][32 * kPitch];
  // Align state. A token's top-k ids are distinct, so a bucket (expert + 1) holds at
  // most one pair per token: s_tokens[bucket] is the mask of tokens routed to it
  // and s_used the set of non-empty buckets.
  constexpr uint32_t kBuckets = E + 1;
  constexpr uint32_t kWords = (kBuckets + 31) / 32;
  __shared__ uint32_t s_tokens[kBuckets];
  __shared__ uint32_t s_used[kWords];
  __shared__ int32_t s_bucket[kNumWarps * K];

  const uint32_t lane_id = threadIdx.x % 32;
  const uint32_t warp_id = threadIdx.x / 32;
  const uint32_t token = warp_id;
  const uint32_t base = lane_id * L;
  const uint32_t numel = p.num_tokens * K;
  for (uint32_t i = threadIdx.x; i < kBuckets; i += blockDim.x) {
    s_tokens[i] = 0;
    if (i < kWords) s_used[i] = 0;
  }

  // The launch has exactly one warp per token.
  {
    // ---- route_warp_kernel body (G == 1, no MuseSpark / token bias / padding / shared slots) ----
    const auto bias = static_cast<const TB*>(p.bias);
    const auto out_w = p.out_w + static_cast<int64_t>(token) * K;
    const auto out_i = p.out_i + static_cast<int64_t>(token) * K;

    const auto row =
        assume_global(static_cast<const T*>(p.logits) + static_cast<int64_t>(token) * p.logits_stride + base);
    AlignedVector<T, V> xv[L / V];
#pragma unroll
    for (uint32_t i = 0; i < L / V; ++i) {
      xv[i].load(row, i);
    }
    AlignedVector<TB, VB> bv[L / VB];
    if constexpr (kBias) {
#pragma unroll
      for (uint32_t i = 0; i < L / VB; ++i) {
        bv[i].load(assume_global(bias + base), i);
      }
    }

    float val[L];
    float biased[L];
    uint32_t key[L];
#pragma unroll
    for (uint32_t j = 0; j < L; ++j) {
      auto x = cast<float>(xv[j / V][j % V]);
      if constexpr (kSoftmax) {
        val[j] = kBias ? x + cast<float>(bv[j / VB][j % VB]) : x;
        biased[j] = val[j];
      } else {
        val[j] = kScoring == Scoring::SIGMOID ? activation::sigmoid(x) : activation::sqrt_softplus(x);
        biased[j] = val[j] + cast<float>(bv[j / VB][j % VB]);
      }
      biased[j] = (biased[j] == biased[j]) ? biased[j] + 0.0f : -1e30f;
      key[j] = order_key(biased[j]);
      s_val[warp_id][lane_id * kPitch + j] = val[j];
    }

#pragma unroll
    for (uint32_t j = 0; j < L; ++j) {
      s_key[warp_id][lane_id * kPitch + j] = key[j];
    }
    merge_sort(key);
    uint32_t my_key = 0, my_lane = 0, my_run = 0;
    uint32_t top_key = 0, prev_key = 0, prev_lane = 32, run = 0;
#pragma unroll
    for (uint32_t k = 0; k < K; ++k) {
      const auto m = warp::reduce_max(key[0]);
      const auto winner = warp::reduce_min(key[0] == m ? lane_id : 32u);
      const bool pop = lane_id == winner;
#pragma unroll
      for (uint32_t i = 0; i + 1 < M; ++i) {
        key[i] = pop ? key[i + 1] : key[i];
      }
      key[M - 1] = pop ? kKeyTaken : key[M - 1];
      run = (m == prev_key && winner == prev_lane) ? run + 1 : 0;
      prev_key = m;
      prev_lane = winner;
      my_key = (lane_id == k) ? m : my_key;
      my_lane = (lane_id == k) ? winner : my_lane;
      my_run = (lane_id == k) ? run : my_run;
      if (k == 0) top_key = m;
    }

    __syncwarp();
    uint32_t expert = 0;
    float w = 0.0f;
    if (lane_id < K) {
      uint32_t hits = 0;
#pragma unroll
      for (uint32_t j = 0; j < L; ++j) {
        hits |= (s_key[warp_id][my_lane * kPitch + j] == my_key ? 1u : 0u) << j;
      }
      for (uint32_t r = 0; r < my_run; ++r) {
        hits &= hits - 1;
      }
      const uint32_t j = __ffs(hits) - 1;
      expert = my_lane * L + j;
      w = s_val[warp_id][my_lane * kPitch + j];
    }

    if constexpr (kSoftmax) {
      const auto mx = key_to_float(top_key);
      if (lane_id < K) w = softmax_exp(w, mx);
      if (!p.renormalize) {
        float part = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < L; ++j) {
          part += softmax_exp(val[j], mx);
        }
        w = ptx::div_full(w, warp::reduce_sum(part));
      }
    }
    if (p.renormalize) {
      const auto sum = warp::reduce_sum<1, std::bit_ceil(K)>(w);
      const auto norm = sum > 0.0f ? sum : 1.0f;
      w = ptx::div_full(w, norm);
    }
    if (p.apply_scale) w *= p.scale;
    // Orders the zeroing above before the atomics below.
    __syncthreads();
    if (lane_id < K) {
      out_w[lane_id] = w;
      out_i[lane_id] = static_cast<int32_t>(expert);
      const uint32_t bucket = expert + 1;
      s_bucket[token * K + lane_id] = static_cast<int32_t>(bucket);
      atomicOr(&s_tokens[bucket], 1u << token);
      atomicOr(&s_used[bucket / 32], 1u << (bucket % 32));
    }
  }
  __syncthreads();

  // ---- moe_align_small_numel ----
  // Every non-empty bucket pads to exactly one block (its <= num_tokens <= block_size
  // pairs), so a bucket's offset is block_size x the non-empty buckets before it and
  // a pair's rank is the number of earlier tokens in its bucket: the pair-index
  // order moe_align_small_numel uses.
  const uint32_t tid = threadIdx.x;
  const uint32_t bs = p.block_size;
  uint32_t used_total = 0, used_before = 0;
  int32_t bucket = 0;
  if (tid < numel) bucket = s_bucket[tid];
#pragma unroll
  for (uint32_t w = 0; w < kWords; ++w) {
    const uint32_t bits = s_used[w];
    used_total += __popc(bits);
    const uint32_t below = static_cast<uint32_t>(bucket) / 32 > w ? bits
                           : static_cast<uint32_t>(bucket) / 32 == w ? bits & ((1u << (bucket % 32)) - 1u)
                                                                    : 0u;
    used_before += __popc(below);
  }
  const uint32_t total = used_total * bs;
  for (uint32_t pos = tid; pos < total; pos += blockDim.x) {
    p.sorted_ids[pos] = static_cast<int32_t>(numel);
  }
  // The scatter below must land after every fill store of this CTA.
  __syncthreads();
  if (tid < numel) {
    const uint32_t token = tid / K;
    const uint32_t rank = __popc(s_tokens[bucket] & ((1u << token) - 1u));
    p.sorted_ids[used_before * bs + rank] = static_cast<int32_t>(tid);
    if (rank == 0) p.expert_ids[used_before] = bucket - 1;
  }
  if (tid == 0) {
    p.num_post[0] = static_cast<int32_t>(total);
    // Bucket 0 (expert -1) is never produced by the router.
    if constexpr (kWriteInactive) p.num_post[1] = 0;
  }
}

template <uint32_t E, uint32_t K, Scoring kScoring, typename T, typename TB, bool kBias, bool kWriteInactive>
struct RouteAlignSmallKernel {
  static void
  run(const tvm::ffi::TensorView logits,
      const tvm::ffi::Optional<tvm::ffi::TensorView> bias,
      const tvm::ffi::TensorView out_w,
      const tvm::ffi::TensorView out_i,
      const tvm::ffi::TensorView sorted_ids,
      const tvm::ffi::TensorView expert_ids,
      const tvm::ffi::TensorView num_post,
      const int64_t block_size,
      const float scale,
      const bool renormalize,
      const bool apply_scale) {
    using namespace host;
    constexpr uint32_t L = E / 32;
    auto N_ = SymbolicSize{"num_tokens"};
    auto device_sym = SymbolicDevice{};
    device_sym.set_options<kDLCUDA>();
    TensorMatcher({N_, E})  //
        .with_strides({-1, 1})
        .with_dtype<T>()
        .with_device(device_sym)
        .ensure_alignment(kVecSize<T, L> * sizeof(T))
        .verify(logits);
    TensorMatcher({N_, K}).with_dtype<float>().with_device(device_sym).verify(out_w);
    TensorMatcher({N_, K}).with_dtype<int32_t>().with_device(device_sym).verify(out_i);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device_sym).verify(sorted_ids);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device_sym).verify(expert_ids);
    TensorMatcher({kWriteInactive ? 2 : 1}).with_dtype<int32_t>().with_device(device_sym).verify(num_post);

    auto p = RouteAlignParams{};
    if constexpr (kBias) {
      CHECK_HOST(bias.has_value()) << "route_align_small: the biased instantiation needs a bias";
      TensorMatcher({E})  //
          .with_dtype<TB>()
          .with_device(device_sym)
          .ensure_alignment(kVecSize<TB, L> * sizeof(TB))
          .verify(bias.value());
      p.bias = bias.value().data_ptr();
    } else {
      CHECK_HOST(!bias.has_value()) << "route_align_small: a bias needs the biased instantiation";
    }
    const auto num_tokens = static_cast<uint32_t>(N_.unwrap());
    CHECK_HOST(num_tokens >= 1 && num_tokens <= kRouteAlignMaxWarps) << "route_align_small: 1..8 tokens";
    // A bucket holds at most one pair per token, so it must fit one block.
    CHECK_HOST(block_size >= num_tokens) << "route_align_small: block_size must be >= num_tokens";
    const int64_t numel = static_cast<int64_t>(num_tokens) * K;
    // Worst case every pair alone in its bucket: numel * block_size slots.
    CHECK_HOST(sorted_ids.size(0) >= std::min<int64_t>(numel * block_size, numel + (E + 1) * (block_size - 1)))
        << "route_align_small: sorted_ids too small";
    p.logits = logits.data_ptr();
    p.out_w = static_cast<float*>(out_w.data_ptr());
    p.out_i = static_cast<int32_t*>(out_i.data_ptr());
    p.sorted_ids = static_cast<int32_t*>(sorted_ids.data_ptr());
    p.expert_ids = static_cast<int32_t*>(expert_ids.data_ptr());
    p.num_post = static_cast<int32_t*>(num_post.data_ptr());
    p.logits_stride = logits.stride(0);
    p.num_tokens = num_tokens;
    p.block_size = static_cast<uint32_t>(block_size);
    p.scale = scale;
    p.renormalize = renormalize;
    p.apply_scale = apply_scale;
    const auto kernel = route_align_small_kernel<E, K, kScoring, T, TB, kBias, kWriteInactive>;
    LaunchKernel(1, 32 * num_tokens, device_sym.unwrap())(kernel, p);
  }
};

}  // namespace moe::route_warp
}  // namespace sglang
