// SPDX-License-Identifier: Apache-2.0
// QSA MTP shared sparse indices (QSAMTPSharedSparseIndices) in one launch each, one CTA per request:
//   lookup:  out[b] = indices[slot, rows[b]] with the tail [frozen, width) set to -1, then the
//            tail_width positions captured_len + t (or -1 past the current position) written
//            after the frozen selection's valid entries;
//   capture: seed indices[slot, req_row] / captured_len[slot, req_row] from each request's
//            last accepted draft-extend row (block_end - (len - front - accept)).
// They replace ~13 and ~18 small PyTorch launches that sit on the draft attention's
// critical path. Integer index tensors may be int32 or int64.

#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cuda_runtime.h>

namespace sglang::qsa_mtp_indices {

namespace {

constexpr int kThreads = 256;

struct IntRef {
  void const* ptr;
  bool is64;
  __device__ __forceinline__ int64_t operator[](int64_t i) const {
    return is64 ? static_cast<int64_t const*>(ptr)[i] : static_cast<int64_t>(static_cast<int32_t const*>(ptr)[i]);
  }
};

struct LookupParams {
  int32_t const* indices;       // [layers, slots, width]
  int32_t const* captured_len;  // [layers, slots]
  IntRef rows;                  // [bs]
  IntRef positions;             // [bs]
  int32_t* out;                 // [bs, width]
  int64_t layer_offset;         // slot * slots
  int width;
  int frozen;
  int tail;
};

__global__ void __launch_bounds__(kThreads) lookup_kernel(LookupParams const p) {
  int const b = blockIdx.x;
  int64_t const row = p.layer_offset + p.rows[b];
  int32_t const* src = p.indices + row * p.width;
  int count = 0;
  for (int j0 = 0; j0 < p.frozen; j0 += kThreads) {
    int const j = j0 + static_cast<int>(threadIdx.x);
    count += __syncthreads_count(j < p.frozen && src[j] >= 0);
  }
  int64_t const base = p.captured_len[row];
  int64_t const current = p.positions[b];
  int32_t* dst = p.out + static_cast<int64_t>(b) * p.width;
  for (int j = threadIdx.x; j < p.width; j += kThreads) {
    int32_t v = j < p.frozen ? src[j] : -1;
    int const t = j - count;
    if (t >= 0 && t < p.tail) {
      int64_t const pos = base + t;
      v = static_cast<int32_t>(pos <= current ? pos : -1);
    }
    dst[j] = v;
  }
}

struct CaptureParams {
  void const* topk;  // [num_rows, columns] (row stride topk_stride)
  bool topk64;
  int64_t topk_stride;
  int num_rows;
  int columns;
  IntRef extend_lens;  // [>= bs]
  IntRef accept;       // [>= bs], when has_accept
  bool has_accept;
  int64_t front_tokens;
  IntRef req_pool;        // [>= bs]
  IntRef row_to_seq;      // [>= num_rows]
  IntRef seqlens;         // [>= max(row_to_seq) + 1]
  int32_t* indices;       // [layers, slots, width]
  int32_t* captured_len;  // [layers, slots]
  int64_t layer_offset;   // slot * slots
  int64_t trash_row;
  int width;
};

__global__ void __launch_bounds__(kThreads) capture_kernel(CaptureParams const p) {
  __shared__ int64_t s_sum[kThreads / 32];
  __shared__ int64_t s_anchor;
  __shared__ int64_t s_dest;
  int const b = blockIdx.x;
  int64_t part = 0;
  for (int i = threadIdx.x; i <= b; i += kThreads)
    part += p.extend_lens[i];
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    part += __shfl_xor_sync(0xffffffffu, part, offset);
  if ((threadIdx.x & 31) == 0) s_sum[threadIdx.x >> 5] = part;
  __syncthreads();
  if (threadIdx.x == 0) {
    int64_t total = 0;
    for (int w = 0; w < kThreads / 32; ++w)
      total += s_sum[w];
    int64_t const len = p.extend_lens[b];
    int64_t const block_end = total - 1;
    int64_t anchor = p.has_accept ? block_end - (len - p.front_tokens - p.accept[b]) : block_end;
    anchor = anchor < 0 ? 0 : (anchor > p.num_rows - 1 ? p.num_rows - 1 : anchor);
    int64_t const pool_row = p.req_pool[b];
    int64_t const dest = p.layer_offset + ((len > 0 && pool_row > 0) ? pool_row : p.trash_row);
    p.captured_len[dest] = static_cast<int32_t>(p.seqlens[p.row_to_seq[anchor]]);
    s_anchor = anchor;
    s_dest = dest;
  }
  __syncthreads();
  int32_t* dst = p.indices + s_dest * p.width;
  int64_t const src = s_anchor * p.topk_stride;
  for (int j = threadIdx.x; j < p.columns; j += kThreads) {
    dst[j] = p.topk64 ? static_cast<int32_t>(static_cast<int64_t const*>(p.topk)[src + j])
                      : static_cast<int32_t const*>(p.topk)[src + j];
  }
}

inline IntRef int_ref(tvm::ffi::TensorView t) {
  return IntRef{t.data_ptr(), t.dtype().bits == 64};
}

}  // namespace

// indices: [layers, slots, width] int32; captured_len: [layers, slots] int32;
// rows / positions: [bs] int32 / int64; out: [bs, width] int32.
inline void lookup(
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView captured_len,
    tvm::ffi::TensorView rows,
    tvm::ffi::TensorView positions,
    tvm::ffi::TensorView out,
    int64_t slot,
    int64_t tail) {
  using namespace host;
  auto L = SymbolicSize{"layers"};
  auto S = SymbolicSize{"slots"};
  auto W = SymbolicSize{"width"};
  auto B = SymbolicSize{"bs"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({L, S, W}).with_dtype<int32_t>().with_device(device).verify(indices);
  TensorMatcher({L, S}).with_dtype<int32_t>().with_device(device).verify(captured_len);
  TensorMatcher({B}).with_dtype<int32_t, int64_t>().with_device(device).verify(rows);
  TensorMatcher({B}).with_dtype<int32_t, int64_t>().with_device(device).verify(positions);
  TensorMatcher({B, W}).with_dtype<int32_t>().with_device(device).verify(out);
  int const width = static_cast<int>(W.unwrap());
  RuntimeCheck(slot >= 0 && slot < L.unwrap(), "qsa_mtp_indices.lookup: slot out of range");
  RuntimeCheck(tail >= 0 && tail <= width, "qsa_mtp_indices.lookup: tail_width > width");
  auto const bs = static_cast<unsigned>(B.unwrap());
  if (bs == 0) return;
  LookupParams const prm{
      static_cast<int32_t const*>(indices.data_ptr()),
      static_cast<int32_t const*>(captured_len.data_ptr()),
      int_ref(rows),
      int_ref(positions),
      static_cast<int32_t*>(out.data_ptr()),
      slot * S.unwrap(),
      width,
      width - static_cast<int>(tail),
      static_cast<int>(tail),
  };
  LaunchKernel(bs, kThreads, device.unwrap())(lookup_kernel, prm);
}

// topk: [num_rows, columns] int32 / int64 (unit column stride); extend_lens / accept /
// req_pool: [>= bs]; row_to_seq: [>= num_rows] (a row's sequence_lengths entry); seqlens:
// the sequence lengths; indices / captured_len as for lookup.
inline void capture(
    tvm::ffi::TensorView topk,
    tvm::ffi::TensorView extend_lens,
    tvm::ffi::TensorView accept,
    tvm::ffi::TensorView req_pool,
    tvm::ffi::TensorView row_to_seq,
    tvm::ffi::TensorView seqlens,
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView captured_len,
    int64_t bs,
    int64_t slot,
    int64_t trash_row,
    int64_t front_tokens,
    int64_t has_accept) {
  using namespace host;
  auto R = SymbolicSize{"num_rows"};
  auto C = SymbolicSize{"columns"};
  auto TS = SymbolicSize{"topk_stride"};
  auto L = SymbolicSize{"layers"};
  auto S = SymbolicSize{"slots"};
  auto W = SymbolicSize{"width"};
  auto N1 = SymbolicSize{"extend_lens"};
  auto N2 = SymbolicSize{"accept"};
  auto N3 = SymbolicSize{"req_pool"};
  auto N4 = SymbolicSize{"row_to_seq"};
  auto N5 = SymbolicSize{"seqlens"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({R, C}).with_strides({TS, 1}).with_dtype<int32_t, int64_t>().with_device(device).verify(topk);
  TensorMatcher({N1}).with_dtype<int32_t, int64_t>().with_device(device).verify(extend_lens);
  TensorMatcher({N2}).with_dtype<int32_t, int64_t>().with_device(device).verify(accept);
  TensorMatcher({N3}).with_dtype<int32_t, int64_t>().with_device(device).verify(req_pool);
  TensorMatcher({N4}).with_dtype<int32_t, int64_t>().with_device(device).verify(row_to_seq);
  TensorMatcher({N5}).with_dtype<int32_t, int64_t>().with_device(device).verify(seqlens);
  TensorMatcher({L, S, W}).with_dtype<int32_t>().with_device(device).verify(indices);
  TensorMatcher({L, S}).with_dtype<int32_t>().with_device(device).verify(captured_len);
  RuntimeCheck(bs >= 1 && bs <= N1.unwrap() && bs <= N3.unwrap(), "qsa_mtp_indices.capture: bs exceeds inputs");
  RuntimeCheck(!has_accept || bs <= N2.unwrap(), "qsa_mtp_indices.capture: bs exceeds accept counts");
  RuntimeCheck(R.unwrap() >= 1 && R.unwrap() <= N4.unwrap(), "qsa_mtp_indices.capture: row_to_seq shorter than rows");
  RuntimeCheck(C.unwrap() <= W.unwrap(), "qsa_mtp_indices.capture: topk wider than the state");
  RuntimeCheck(
      slot >= 0 && slot < L.unwrap() && trash_row >= 0 && trash_row < S.unwrap(),
      "qsa_mtp_indices.capture: slot / trash row out of range");
  CaptureParams const prm{
      topk.data_ptr(),
      topk.dtype().bits == 64,
      TS.unwrap(),
      static_cast<int>(R.unwrap()),
      static_cast<int>(C.unwrap()),
      int_ref(extend_lens),
      int_ref(accept),
      has_accept != 0,
      front_tokens,
      int_ref(req_pool),
      int_ref(row_to_seq),
      int_ref(seqlens),
      static_cast<int32_t*>(indices.data_ptr()),
      static_cast<int32_t*>(captured_len.data_ptr()),
      slot * S.unwrap(),
      trash_row,
      static_cast<int>(W.unwrap()),
  };
  LaunchKernel(static_cast<unsigned>(bs), kThreads, device.unwrap())(capture_kernel, prm);
}

}  // namespace sglang::qsa_mtp_indices
