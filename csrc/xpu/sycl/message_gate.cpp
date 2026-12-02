// SPDX-License-Identifier: Apache-2.0
//
// Fused SYCL kernels for Inkling-2 MessageGate (Inkling2LoopMessageGate in
// HuggingFace transformers / Inkling2MessageController in vLLM):
//   hn     = rms_norm(h, eps)                                  [T, D]
//   mn     = rms_norm(msg, eps)                                [T, D]
//   z      = [hn, mn] @ down_w.T                               [T, R]
//   forget = tanh(z @ forget_w.T)                              [T, D]
//   gain   = tanh(z @ gain_w.T)                                [T, D]
//   out    = (1 - forget) * h + gain * msg                     [T, D]
//
// Executed as two XPU-graph-safe SYCL kernels with only a tiny [T, R] FP32
// intermediate (zero [T, 2*D] concat buffer and zero [T, D] forget/gain
// buffers):
//   1. MessageGateDownKernel: fuses dual RMSNorm with down_w projection by
//      factoring inv_rms_h and inv_rms_m out of the dot products (single
//      workgroup barrier per (t, r_tile)).
//   2. MessageGateUpKernel: fuses forget_w + gain_w projections, tanh, and
//      gated residual update (pure subgroup reductions, zero SLM barriers).
//
// Precision note: All intermediates (normalized inputs, z, forget, gain) stay
// in FP32 throughout (matching an FP64 reference to ~1e-5). Upstream HF / vLLM
// reference implementations round the normalized inputs and z to bf16 before
// the projections, which can differ by up to ~2e-2 * (|h| + |msg|).
//
// Aliasing & strides: Supports 2D row-strided h/msg/out (unit inner stride or
// D == 1) so callers can pass slices like `qkv[:, 1, :]` or
// `messages.unbind(-2)` without `.contiguous()` copies. Exact in-place
// aliasing (`out` sharing storage identically with `h` or `msg`) is safe;
// partial overlap between `out` and any input or weight is rejected.

#include <ATen/DeviceGuard.h>
#include <ATen/MemoryOverlap.h>

#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <sycl/sycl.hpp>

#include "utils.h"
#include "xpu/ops.h"

namespace {

constexpr int kSubGroupSize = 16;
constexpr int kWgSize = 256;
constexpr int kNumSgs = kWgSize / kSubGroupSize;
static_assert(
    kNumSgs <= kSubGroupSize,
    "Subgroup 0 final reduction assumes kNumSgs <= kSubGroupSize");
constexpr int kRn = 4;
constexpr int kDownSlots =
    2 + 2 * kRn;  // sum_sq_h, sum_sq_m, dot_h[4], dot_m[4]
constexpr int kMt = 4;

// Bit-level finite check that cannot be folded away by -ffinite-math-only.
inline bool is_finite_double_bits(double v) {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return ((bits >> 52) & 0x7FFu) != 0x7FFu;
}

template <typename T>
inline float to_f32(T v) {
  return static_cast<float>(v);
}

template <typename T>
inline T from_f32(float v) {
  return static_cast<T>(v);
}

// Kernel 1: fused dual RMSNorm + down_w projection -> Z [T, R] (fp32).
// Grid: (ceil(R / kRn), T), Local: kWgSize (256 threads = 16 subgroups).
template <typename StateT, typename WeightT>
struct MessageGateDownKernel {
  const StateT* H;       // [T, D] with row stride h_stride
  const StateT* Msg;     // [T, D] with row stride m_stride
  const WeightT* DownW;  // [R, 2*D] contiguous
  float* Z;              // [T, R] contiguous
  int64_t h_stride;
  int64_t m_stride;
  int T, D, R;
  float eps;
  sycl::local_accessor<float, 1> slm;  // [kDownSlots * kNumSgs]

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<kSubGroupSize>};
  }

  void operator()(sycl::nd_item<2> it) const {
    auto sg = it.get_sub_group();
    const int r0 = static_cast<int>(it.get_group(0)) * kRn;
    const int t = static_cast<int>(it.get_group(1));
    const int wi = static_cast<int>(it.get_local_id(0));
    const int sgid = static_cast<int>(sg.get_group_linear_id());
    const int lane = static_cast<int>(sg.get_local_linear_id());

    const int rn = (r0 + kRn <= R) ? kRn : (R - r0);
    const int64_t d64 = static_cast<int64_t>(D);
    const int64_t d2 = d64 * 2;
    const StateT* h_row = H + static_cast<int64_t>(t) * h_stride;
    const StateT* m_row = Msg + static_cast<int64_t>(t) * m_stride;

    float l_sq_h = 0.0f;
    float l_sq_m = 0.0f;
    float l_dh[kRn];
    float l_dm[kRn];
#pragma unroll
    for (int i = 0; i < kRn; ++i) {
      l_dh[i] = 0.0f;
      l_dm[i] = 0.0f;
    }

    for (int64_t d = wi; d < d64; d += kWgSize) {
      const float hv = to_f32(h_row[d]);
      const float mv = to_f32(m_row[d]);
      l_sq_h += hv * hv;
      l_sq_m += mv * mv;
#pragma unroll
      for (int i = 0; i < kRn; ++i) {
        if (i < rn) {
          const WeightT* w_row = DownW + static_cast<int64_t>(r0 + i) * d2;
          l_dh[i] += hv * to_f32(w_row[d]);
          l_dm[i] += mv * to_f32(w_row[d64 + d]);
        }
      }
    }

    // Reduce across each subgroup and deposit into disjoint SLM slots.
    const float sg_sq_h =
        sycl::reduce_over_group(sg, l_sq_h, sycl::plus<float>());
    const float sg_sq_m =
        sycl::reduce_over_group(sg, l_sq_m, sycl::plus<float>());
    if (lane == 0) {
      slm[0 * kNumSgs + sgid] = sg_sq_h;
      slm[1 * kNumSgs + sgid] = sg_sq_m;
    }
#pragma unroll
    for (int i = 0; i < kRn; ++i) {
      const float sh =
          sycl::reduce_over_group(sg, l_dh[i], sycl::plus<float>());
      const float sm =
          sycl::reduce_over_group(sg, l_dm[i], sycl::plus<float>());
      if (lane == 0) {
        slm[(2 + i) * kNumSgs + sgid] = sh;
        slm[(2 + kRn + i) * kNumSgs + sgid] = sm;
      }
    }

    sycl::group_barrier(it.get_group());

    // Subgroup 0 finishes all 10 reductions; lane 0 writes Z[t, r0..r0+rn-1].
    if (sgid == 0) {
      const float tot_sq_h = sycl::reduce_over_group(
          sg,
          (lane < kNumSgs) ? slm[0 * kNumSgs + lane] : 0.0f,
          sycl::plus<float>());
      const float tot_sq_m = sycl::reduce_over_group(
          sg,
          (lane < kNumSgs) ? slm[1 * kNumSgs + lane] : 0.0f,
          sycl::plus<float>());
      const float inv_rms_h =
          sycl::rsqrt(tot_sq_h / static_cast<float>(D) + eps);
      const float inv_rms_m =
          sycl::rsqrt(tot_sq_m / static_cast<float>(D) + eps);
#pragma unroll
      for (int i = 0; i < kRn; ++i) {
        if (i < rn) {
          const float tot_dh = sycl::reduce_over_group(
              sg,
              (lane < kNumSgs) ? slm[(2 + i) * kNumSgs + lane] : 0.0f,
              sycl::plus<float>());
          const float tot_dm = sycl::reduce_over_group(
              sg,
              (lane < kNumSgs) ? slm[(2 + kRn + i) * kNumSgs + lane] : 0.0f,
              sycl::plus<float>());
          if (lane == 0) {
            Z[static_cast<int64_t>(t) * R + (r0 + i)] =
                inv_rms_h * tot_dh + inv_rms_m * tot_dm;
          }
        }
      }
    }
  }
};

// Kernel 2: fused forget_w + gain_w projections, tanh, and gated residual.
// Grid: (ceil(D / kNumSgs), ceil(T / kMt)), Local: kWgSize (16 subgroups/WG).
// Each subgroup owns 1 output column d and up to kMt tokens, streaming
// ForgetW[d, :] and GainW[d, :] with 100% coalesced 16-lane reads.
template <typename StateT, typename WeightT, typename OutT>
struct MessageGateUpKernel {
  const float* Z;          // [T, R] contiguous
  const WeightT* ForgetW;  // [D, R] contiguous
  const WeightT* GainW;    // [D, R] contiguous
  const StateT* H;         // [T, D] with row stride h_stride
  const StateT* Msg;       // [T, D] with row stride m_stride
  OutT* Out;               // [T, D] with row stride out_stride
  int64_t h_stride;
  int64_t m_stride;
  int64_t out_stride;
  int T, D, R;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<kSubGroupSize>};
  }

  void operator()(sycl::nd_item<2> it) const {
    auto sg = it.get_sub_group();
    const int sgid = static_cast<int>(sg.get_group_linear_id());
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int d = static_cast<int>(it.get_group(0)) * kNumSgs + sgid;
    const int t0 = static_cast<int>(it.get_group(1)) * kMt;
    if (d >= D) {
      return;
    }

    const int mt = (t0 + kMt <= T) ? kMt : (T - t0);
    const int64_t r64 = static_cast<int64_t>(R);
    const WeightT* fw_row = ForgetW + static_cast<int64_t>(d) * r64;
    const WeightT* gw_row = GainW + static_cast<int64_t>(d) * r64;

    float acc_f[kMt];
    float acc_g[kMt];
#pragma unroll
    for (int m = 0; m < kMt; ++m) {
      acc_f[m] = 0.0f;
      acc_g[m] = 0.0f;
    }

    for (int64_t r = lane; r < r64; r += kSubGroupSize) {
      const float fw = to_f32(fw_row[r]);
      const float gw = to_f32(gw_row[r]);
#pragma unroll
      for (int m = 0; m < kMt; ++m) {
        if (m < mt) {
          const float zv = Z[static_cast<int64_t>(t0 + m) * r64 + r];
          acc_f[m] += zv * fw;
          acc_g[m] += zv * gw;
        }
      }
    }

#pragma unroll
    for (int m = 0; m < kMt; ++m) {
      if (m < mt) {
        const float sf =
            sycl::reduce_over_group(sg, acc_f[m], sycl::plus<float>());
        const float sg_v =
            sycl::reduce_over_group(sg, acc_g[m], sycl::plus<float>());
        if (lane == 0) {
          const float f = sycl::tanh(sf);
          const float g = sycl::tanh(sg_v);
          const int64_t tm = static_cast<int64_t>(t0 + m);
          const float hv = to_f32(H[tm * h_stride + d]);
          const float mv = to_f32(Msg[tm * m_stride + d]);
          Out[tm * out_stride + d] = from_f32<OutT>((1.0f - f) * hv + g * mv);
        }
      }
    }
  }
};

template <typename StateT, typename WeightT, typename OutT>
void launch_message_gate(
    sycl::queue& q,
    torch::Tensor& out,
    const torch::Tensor& h,
    const torch::Tensor& msg,
    const torch::Tensor& down_w,
    const torch::Tensor& forget_w,
    const torch::Tensor& gain_w,
    int64_t T,
    int64_t D,
    int64_t R,
    double eps) {
  auto z = torch::empty({T, R}, h.options().dtype(at::kFloat));

  const StateT* h_ptr = reinterpret_cast<const StateT*>(h.data_ptr());
  const StateT* m_ptr = reinterpret_cast<const StateT*>(msg.data_ptr());
  const WeightT* dw_ptr = reinterpret_cast<const WeightT*>(down_w.data_ptr());
  const WeightT* fw_ptr = reinterpret_cast<const WeightT*>(forget_w.data_ptr());
  const WeightT* gw_ptr = reinterpret_cast<const WeightT*>(gain_w.data_ptr());
  float* z_ptr = z.data_ptr<float>();
  OutT* o_ptr = reinterpret_cast<OutT*>(out.data_ptr());

  const int64_t h_stride = h.stride(0);
  const int64_t m_stride = msg.stride(0);
  const int64_t o_stride = out.stride(0);

  const size_t r_tiles = static_cast<size_t>((R + kRn - 1) / kRn);
  const sycl::range<2> down_local(kWgSize, 1);
  const sycl::range<2> down_global(r_tiles * kWgSize, static_cast<size_t>(T));

  q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 1> slm(
        sycl::range<1>(kDownSlots * kNumSgs), cgh);
    cgh.parallel_for(
        sycl::nd_range<2>(down_global, down_local),
        MessageGateDownKernel<StateT, WeightT>{
            h_ptr,
            m_ptr,
            dw_ptr,
            z_ptr,
            h_stride,
            m_stride,
            static_cast<int>(T),
            static_cast<int>(D),
            static_cast<int>(R),
            static_cast<float>(eps),
            slm});
  });

  const size_t d_tiles = static_cast<size_t>((D + kNumSgs - 1) / kNumSgs);
  const size_t t_tiles = static_cast<size_t>((T + kMt - 1) / kMt);
  const sycl::range<2> up_local(kWgSize, 1);
  const sycl::range<2> up_global(d_tiles * kWgSize, t_tiles);

  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(
        sycl::nd_range<2>(up_global, up_local),
        MessageGateUpKernel<StateT, WeightT, OutT>{
            z_ptr,
            fw_ptr,
            gw_ptr,
            h_ptr,
            m_ptr,
            o_ptr,
            h_stride,
            m_stride,
            o_stride,
            static_cast<int>(T),
            static_cast<int>(D),
            static_cast<int>(R)});
  });
}

}  // namespace

void message_gate(
    torch::Tensor& out,
    const torch::Tensor& h,
    const torch::Tensor& msg,
    const torch::Tensor& down_w,
    const torch::Tensor& forget_w,
    const torch::Tensor& gain_w,
    double eps) {
  TORCH_CHECK(
      h.is_xpu() && msg.is_xpu() && down_w.is_xpu() && forget_w.is_xpu() &&
          gain_w.is_xpu() && out.is_xpu(),
      "message_gate: all tensors must be on XPU");
  const auto dev = h.get_device();
  TORCH_CHECK(
      msg.get_device() == dev && down_w.get_device() == dev &&
          forget_w.get_device() == dev && gain_w.get_device() == dev &&
          out.get_device() == dev,
      "message_gate: all tensors must be on the same XPU device");
  TORCH_CHECK(
      h.dim() == 2 && msg.dim() == 2 && out.dim() == 2,
      "message_gate: h, msg, and out must be 2D [T, D]");
  TORCH_CHECK(
      down_w.dim() == 2 && forget_w.dim() == 2 && gain_w.dim() == 2,
      "message_gate: down_w [R, 2*D], forget_w [D, R], gain_w [D, R] must be "
      "2D");
  TORCH_CHECK(
      down_w.is_contiguous() && forget_w.is_contiguous() &&
          gain_w.is_contiguous(),
      "message_gate: weights must be contiguous");
  TORCH_CHECK(
      (h.size(1) == 1 || h.stride(1) == 1) &&
          (msg.size(1) == 1 || msg.stride(1) == 1) &&
          (out.size(1) == 1 || out.stride(1) == 1),
      "message_gate: h, msg, and out must have unit inner stride");
  TORCH_CHECK(
      h.scalar_type() == msg.scalar_type(),
      "message_gate: h and msg must share dtype");
  TORCH_CHECK(
      down_w.scalar_type() == forget_w.scalar_type() &&
          down_w.scalar_type() == gain_w.scalar_type(),
      "message_gate: down_w, forget_w, and gain_w must share dtype");
  TORCH_CHECK(
      is_finite_double_bits(eps) && eps >= 0.0 &&
          eps <= static_cast<double>(FLT_MAX),
      "message_gate: eps must be finite, non-negative, and <= FLT_MAX");

  const int64_t T = h.size(0);
  const int64_t D = h.size(1);
  const int64_t R = down_w.size(0);
  TORCH_CHECK(
      T <= INT_MAX && D <= INT_MAX / 2 && R <= INT_MAX,
      "message_gate: T, 2*D, and R must fit in 32-bit int");
  TORCH_CHECK(
      msg.size(0) == T && msg.size(1) == D && out.size(0) == T &&
          out.size(1) == D,
      "message_gate: h, msg, and out shapes must match [T, D]");
  TORCH_CHECK(
      R >= 1 && down_w.size(1) == 2 * D && forget_w.size(0) == D &&
          forget_w.size(1) == R && gain_w.size(0) == D && gain_w.size(1) == R,
      "message_gate: weight shape mismatch (expected down_w [R, 2*D], "
      "forget_w [D, R], gain_w [D, R] with R >= 1)");

  at::assert_no_internal_overlap(out);
  at::assert_no_partial_overlap(out, h);
  at::assert_no_partial_overlap(out, msg);
  at::assert_no_overlap(out, down_w);
  at::assert_no_overlap(out, forget_w);
  at::assert_no_overlap(out, gain_w);

  if (T == 0 || D == 0) {
    return;
  }

  const at::DeviceGuard device_guard(h.device());
  auto& q = vllm::xpu::vllmGetQueue(dev);
  const auto sdt = h.scalar_type();
  const auto wdt = down_w.scalar_type();
  const auto odt = out.scalar_type();

  using bf16_t = sycl::ext::oneapi::bfloat16;
  using fp16_t = sycl::half;

  if (sdt == at::kFloat && odt == at::kFloat) {
    if (wdt == at::kBFloat16) {
      launch_message_gate<float, bf16_t, float>(
          q, out, h, msg, down_w, forget_w, gain_w, T, D, R, eps);
    } else if (wdt == at::kHalf) {
      launch_message_gate<float, fp16_t, float>(
          q, out, h, msg, down_w, forget_w, gain_w, T, D, R, eps);
    } else if (wdt == at::kFloat) {
      launch_message_gate<float, float, float>(
          q, out, h, msg, down_w, forget_w, gain_w, T, D, R, eps);
    } else {
      TORCH_CHECK(false, "message_gate: unsupported weight dtype");
    }
  } else if (sdt == at::kBFloat16 && odt == at::kBFloat16) {
    if (wdt == at::kBFloat16) {
      launch_message_gate<bf16_t, bf16_t, bf16_t>(
          q, out, h, msg, down_w, forget_w, gain_w, T, D, R, eps);
    } else if (wdt == at::kFloat) {
      launch_message_gate<bf16_t, float, bf16_t>(
          q, out, h, msg, down_w, forget_w, gain_w, T, D, R, eps);
    } else {
      TORCH_CHECK(false, "message_gate: unsupported weight dtype for bf16");
    }
  } else if (sdt == at::kBFloat16 && odt == at::kFloat) {
    if (wdt == at::kBFloat16) {
      launch_message_gate<bf16_t, bf16_t, float>(
          q, out, h, msg, down_w, forget_w, gain_w, T, D, R, eps);
    } else if (wdt == at::kFloat) {
      launch_message_gate<bf16_t, float, float>(
          q, out, h, msg, down_w, forget_w, gain_w, T, D, R, eps);
    } else {
      TORCH_CHECK(
          false, "message_gate: unsupported weight dtype for bf16->f32");
    }
  } else if (sdt == at::kHalf && odt == at::kHalf) {
    if (wdt == at::kHalf) {
      launch_message_gate<fp16_t, fp16_t, fp16_t>(
          q, out, h, msg, down_w, forget_w, gain_w, T, D, R, eps);
    } else if (wdt == at::kFloat) {
      launch_message_gate<fp16_t, float, fp16_t>(
          q, out, h, msg, down_w, forget_w, gain_w, T, D, R, eps);
    } else {
      TORCH_CHECK(false, "message_gate: unsupported weight dtype for fp16");
    }
  } else if (sdt == at::kHalf && odt == at::kFloat) {
    if (wdt == at::kHalf) {
      launch_message_gate<fp16_t, fp16_t, float>(
          q, out, h, msg, down_w, forget_w, gain_w, T, D, R, eps);
    } else if (wdt == at::kFloat) {
      launch_message_gate<fp16_t, float, float>(
          q, out, h, msg, down_w, forget_w, gain_w, T, D, R, eps);
    } else {
      TORCH_CHECK(
          false, "message_gate: unsupported weight dtype for fp16->f32");
    }
  } else {
    TORCH_CHECK(
        false,
        "message_gate: unsupported (state, weight, out) dtype combination");
  }
}
