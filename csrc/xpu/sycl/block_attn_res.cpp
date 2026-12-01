// SPDX-License-Identifier: Apache-2.0
//
// Fused SYCL kernel for Inkling-2 Depth-wise Block Attention Residual
// (Inkling2BlockAttentionResidual in HuggingFace transformers):
//   stacked = cat([block_states, partial_state.unsqueeze(-2)], dim=-2) [T,S,D]
//   normed  = rms_norm(stacked, eps)
//   scores  = einsum("qd,tsd->tqs", query, normed) * rsqrt(D)
//   probs   = softmax(scores, dim=-1)
//   out     = einsum("tqs,tsd->tqd", probs, normed)  -> [T, Q, D]
//
// Note: This implements the Inkling-2 BlockAttentionResidual formulation
// (unweighted RMSNorm on keys AND values, 1/sqrt(D) attention scaling), which
// differs from Kimi-K3 / AliceAI AttnRes (weighted RMSNorm on keys only, raw
// unnormalized values, no 1/sqrt(D) scaling).
//
// Fuses RMSNorm, query dot products, softmax, and weighted reduction into a
// single XPU-graph-safe kernel launch (1 workgroup per token). All arithmetic
// runs in FP32 regardless of input/output dtype (fp32/bf16/fp16).

#include <climits>
#include <cmath>
#include <sycl/sycl.hpp>

#include "utils.h"
#include "xpu/ops.h"

namespace {

constexpr int kSubGroupSize = 16;
constexpr int kWgSize = 256;
constexpr int kNumSgs = kWgSize / kSubGroupSize;
constexpr int kMaxS = 16;
constexpr int kMaxQ = 8;
constexpr int kSlmFloats = 2 * kNumSgs + kMaxS + kMaxQ * kMaxS;

template <typename T>
inline float to_f32(T v) {
  return static_cast<float>(v);
}

template <typename T>
inline T from_f32(float v) {
  return static_cast<T>(v);
}

// One workgroup (256 threads = 16 subgroups) per token t.
// Pass 1: single read of each state s to accumulate sum_sq[s] and dot[q][s]
//         into dedicated SLM slots via double-buffered workgroup reductions.
// Softmax: lane 0 computes inv_rms[s], scaled scores, softmax probs, and
//          effective weights eff_w[q, s] = probs[q, s] * inv_rms[s] in SLM.
// Pass 2: weighted sum directly into out[t, q, d] using L1-hot states.
template <typename StateT, typename QueryT, typename OutT>
struct BlockAttnResKernel {
  const QueryT* Query;         // [Q, D]
  const StateT* BlockStates;   // [T, B, D] (may be nullptr if B == 0)
  const StateT* PartialState;  // [T, D]
  OutT* Out;                   // [T, Q, D]
  int T, B, Q, D;
  float eps;
  float inv_sqrt_d;
  sycl::local_accessor<float, 1> slm;  // kSlmFloats

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<kSubGroupSize>};
  }

  void operator()(sycl::nd_item<1> it) const {
    auto sg = it.get_sub_group();
    const int t = static_cast<int>(it.get_group(0));
    const int wi = static_cast<int>(it.get_local_id(0));
    const int sgid = static_cast<int>(sg.get_group_linear_id());
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int S = B + 1;

    float* sg_buf = &slm[0];                   // [2 * kNumSgs]
    float* inv_rms_slm = &slm[2 * kNumSgs];    // [kMaxS]
    float* eff_w = &slm[2 * kNumSgs + kMaxS];  // [kMaxQ * kMaxS]
    int bank = 0;

    // Double-buffered workgroup sum that writes the total directly to *dst
    // (only written by wi == 0, never read by other work-items before the
    // post-softmax barrier). Alternating banks guarantees subgroup 0 finishes
    // reading bank b before the barrier of call (k + 1), which happens-before
    // any subgroup writes bank b again in call (k + 2).
    auto wg_reduce_to_slot = [&](float val, float* dst) {
      float* buf = sg_buf + bank * kNumSgs;
      bank ^= 1;
      float s = sycl::reduce_over_group(sg, val, sycl::plus<float>());
      if (lane == 0) {
        buf[sgid] = s;
      }
      sycl::group_barrier(it.get_group());
      if (sgid == 0) {
        float v = (lane < kNumSgs) ? buf[lane] : 0.0f;
        float tot = sycl::reduce_over_group(sg, v, sycl::plus<float>());
        if (lane == 0) {
          *dst = tot;
        }
      }
    };

    // Pass 1: accumulate sum_sq and Q dot products for each state s in [0..S-1]
    for (int s = 0; s < S; ++s) {
      const StateT* x_ptr =
          (s < B) ? (BlockStates + (static_cast<int64_t>(t) * B + s) * D)
                  : (PartialState + static_cast<int64_t>(t) * D);

      float l_sq = 0.0f;
      float l_dot[kMaxQ];
#pragma unroll
      for (int q = 0; q < kMaxQ; ++q) {
        l_dot[q] = 0.0f;
      }

      for (int d = wi; d < D; d += kWgSize) {
        const float xv = to_f32(x_ptr[d]);
        l_sq += xv * xv;
        for (int q = 0; q < Q; ++q) {
          l_dot[q] += xv * to_f32(Query[static_cast<int64_t>(q) * D + d]);
        }
      }

      wg_reduce_to_slot(l_sq, &inv_rms_slm[s]);
      for (int q = 0; q < Q; ++q) {
        wg_reduce_to_slot(l_dot[q], &eff_w[q * S + s]);
      }
    }

    // Softmax per query q and fold inv_rms[s] into effective weight eff_w[q, s]
    if (wi == 0) {
      for (int s = 0; s < S; ++s) {
        inv_rms_slm[s] =
            sycl::rsqrt(inv_rms_slm[s] / static_cast<float>(D) + eps);
      }
      for (int q = 0; q < Q; ++q) {
        float m = eff_w[q * S + 0] * inv_rms_slm[0] * inv_sqrt_d;
        for (int s = 1; s < S; ++s) {
          const float sc = eff_w[q * S + s] * inv_rms_slm[s] * inv_sqrt_d;
          m = sycl::fmax(m, sc);
        }
        float denom = 0.0f;
        for (int s = 0; s < S; ++s) {
          const float sc = eff_w[q * S + s] * inv_rms_slm[s] * inv_sqrt_d;
          const float e = sycl::exp(sc - m);
          eff_w[q * S + s] = e;
          denom += e;
        }
        const float inv_denom = 1.0f / denom;
        for (int s = 0; s < S; ++s) {
          eff_w[q * S + s] = (eff_w[q * S + s] * inv_denom) * inv_rms_slm[s];
        }
      }
    }
    sycl::group_barrier(it.get_group());

    // Pass 2: weighted sum into out[t, q, d] (states remain hot in L1)
    for (int d = wi; d < D; d += kWgSize) {
      float acc[kMaxQ];
#pragma unroll
      for (int q = 0; q < kMaxQ; ++q) {
        acc[q] = 0.0f;
      }

      for (int s = 0; s < S; ++s) {
        const StateT* x_ptr =
            (s < B) ? (BlockStates + (static_cast<int64_t>(t) * B + s) * D)
                    : (PartialState + static_cast<int64_t>(t) * D);
        const float xv = to_f32(x_ptr[d]);
        for (int q = 0; q < Q; ++q) {
          acc[q] += eff_w[q * S + s] * xv;
        }
      }

      for (int q = 0; q < Q; ++q) {
        Out[(static_cast<int64_t>(t) * Q + q) * D + d] = from_f32<OutT>(acc[q]);
      }
    }
  }
};

template <typename StateT, typename QueryT, typename OutT>
void launch_block_attn_res(
    sycl::queue& q,
    const torch::Tensor& query,
    const torch::Tensor& block_states,
    const torch::Tensor& partial_state,
    torch::Tensor& out,
    int64_t T,
    int64_t B,
    int64_t Q,
    int64_t D,
    double eps) {
  const sycl::range<1> local(kWgSize);
  const sycl::range<1> global(static_cast<size_t>(T) * kWgSize);
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));

  const QueryT* q_ptr = reinterpret_cast<const QueryT*>(query.data_ptr());
  const StateT* bs_ptr =
      (B > 0) ? reinterpret_cast<const StateT*>(block_states.data_ptr())
              : nullptr;
  const StateT* ps_ptr =
      reinterpret_cast<const StateT*>(partial_state.data_ptr());
  OutT* o_ptr = reinterpret_cast<OutT*>(out.data_ptr());

  q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 1> slm(sycl::range<1>(kSlmFloats), cgh);
    cgh.parallel_for(
        sycl::nd_range<1>(global, local),
        BlockAttnResKernel<StateT, QueryT, OutT>{
            q_ptr,
            bs_ptr,
            ps_ptr,
            o_ptr,
            static_cast<int>(T),
            static_cast<int>(B),
            static_cast<int>(Q),
            static_cast<int>(D),
            static_cast<float>(eps),
            inv_sqrt_d,
            slm});
  });
}

template <typename StateT>
void dispatch_query_out(
    sycl::queue& q,
    const torch::Tensor& query,
    const torch::Tensor& block_states,
    const torch::Tensor& partial_state,
    torch::Tensor& out,
    int64_t T,
    int64_t B,
    int64_t Q,
    int64_t D,
    double eps) {
  const auto qdt = query.scalar_type();
  const auto odt = out.scalar_type();
  if (qdt == at::kFloat && odt == at::kFloat) {
    launch_block_attn_res<StateT, float, float>(
        q, query, block_states, partial_state, out, T, B, Q, D, eps);
  } else if (qdt == at::kFloat && odt == at::kBFloat16) {
    launch_block_attn_res<StateT, float, sycl::ext::oneapi::bfloat16>(
        q, query, block_states, partial_state, out, T, B, Q, D, eps);
  } else if (qdt == at::kBFloat16 && odt == at::kBFloat16) {
    launch_block_attn_res<
        StateT,
        sycl::ext::oneapi::bfloat16,
        sycl::ext::oneapi::bfloat16>(
        q, query, block_states, partial_state, out, T, B, Q, D, eps);
  } else if (qdt == at::kFloat && odt == at::kHalf) {
    launch_block_attn_res<StateT, float, sycl::half>(
        q, query, block_states, partial_state, out, T, B, Q, D, eps);
  } else if (qdt == at::kHalf && odt == at::kHalf) {
    launch_block_attn_res<StateT, sycl::half, sycl::half>(
        q, query, block_states, partial_state, out, T, B, Q, D, eps);
  } else {
    TORCH_CHECK(
        false,
        "block_attn_res: unsupported (query, out) dtype pair; supported: "
        "(f32, f32/bf16/fp16), (bf16, bf16), (fp16, fp16)");
  }
}

}  // namespace

void block_attn_res(
    torch::Tensor& out,
    const torch::Tensor& query,
    const torch::Tensor& block_states,
    const torch::Tensor& partial_state,
    double eps) {
  TORCH_CHECK(
      query.is_xpu() && block_states.is_xpu() && partial_state.is_xpu() &&
          out.is_xpu(),
      "block_attn_res: all tensors must be on XPU");
  TORCH_CHECK(
      query.get_device() == partial_state.get_device() &&
          block_states.get_device() == partial_state.get_device() &&
          out.get_device() == partial_state.get_device(),
      "block_attn_res: all tensors must be on the same XPU device");
  TORCH_CHECK(
      query.is_contiguous() && block_states.is_contiguous() &&
          partial_state.is_contiguous() && out.is_contiguous(),
      "block_attn_res: all tensors must be contiguous");
  TORCH_CHECK(
      block_states.dim() == 3 && partial_state.dim() == 2,
      "block_attn_res: expected block_states [T, B, D] and partial [T, D]");
  TORCH_CHECK(
      block_states.scalar_type() == partial_state.scalar_type(),
      "block_attn_res: block_states and partial_state must share dtype");
  TORCH_CHECK(
      std::isfinite(eps) && eps >= 0.0,
      "block_attn_res: eps must be finite and non-negative");

  const int64_t T = partial_state.size(0);
  const int64_t D = partial_state.size(1);
  const int64_t B = block_states.size(1);
  TORCH_CHECK(
      T <= INT_MAX && D <= INT_MAX,
      "block_attn_res: T and D must fit in 32-bit int");
  TORCH_CHECK(
      block_states.size(0) == T && block_states.size(2) == D,
      "block_attn_res: block_states shape mismatch");
  TORCH_CHECK(
      B >= 0 && B + 1 <= kMaxS,
      "block_attn_res: B + 1 must be in [1, ",
      kMaxS,
      "]");

  const bool q_is_1d = (query.dim() == 1);
  TORCH_CHECK(
      q_is_1d || query.dim() == 2,
      "block_attn_res: query must be [D] or [Q, D]");
  const int64_t Q = q_is_1d ? 1 : query.size(0);
  TORCH_CHECK(
      query.size(-1) == D && Q >= 1 && Q <= kMaxQ,
      "block_attn_res: query trailing dim must be D and Q in [1, ",
      kMaxQ,
      "]");
  if (q_is_1d) {
    TORCH_CHECK(
        out.dim() == 2 && out.size(0) == T && out.size(1) == D,
        "block_attn_res: out must be [T, D] when query is 1D");
  } else {
    TORCH_CHECK(
        out.dim() == 3 && out.size(0) == T && out.size(1) == Q &&
            out.size(2) == D,
        "block_attn_res: out must be [T, Q, D] when query is 2D");
  }
  if (T == 0 || D == 0) {
    return;
  }

  const at::DeviceGuard device_guard(partial_state.device());
  auto& q = vllm::xpu::vllmGetQueue(partial_state.get_device());
  const auto sdt = partial_state.scalar_type();
  if (sdt == at::kFloat) {
    dispatch_query_out<float>(
        q, query, block_states, partial_state, out, T, B, Q, D, eps);
  } else if (sdt == at::kBFloat16) {
    dispatch_query_out<sycl::ext::oneapi::bfloat16>(
        q, query, block_states, partial_state, out, T, B, Q, D, eps);
  } else if (sdt == at::kHalf) {
    dispatch_query_out<sycl::half>(
        q, query, block_states, partial_state, out, T, B, Q, D, eps);
  } else {
    TORCH_CHECK(
        false,
        "block_attn_res: state dtype must be float32, bfloat16, or float16");
  }
}
