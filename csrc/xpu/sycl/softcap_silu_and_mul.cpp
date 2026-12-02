// Fused SYCL dual-softcap SwiGLU activation supporting both interleaved
// ([g0, u0, g1, u1, ...]) and split ([g0..g_{I-1}, u0..u_{I-1}]) layouts:
//   g_eff = (gate_cap > 0) ? (gate_cap * tanh(g / gate_cap)) : g
//   u_eff = (up_cap > 0)   ? (up_cap * tanh(u / up_cap))     : u
//   out   = g_eff * sigmoid(g) * u_eff
//
// All arithmetic runs in FP32 for numerical parity with reference PyTorch.
// Supports bf16, fp16, and fp32, XPU-graph safe, zero allocations.

#include <sycl/sycl.hpp>

#include "utils.h"
#include "xpu/ops.h"

namespace {

constexpr int kWgSize = 256;

template <typename T, bool INTERLEAVED>
struct SoftcapSiluAndMulKernel {
  const T* Input;
  T* Out;
  int64_t M, I;
  float gate_cap, inv_gate_cap;
  float up_cap, inv_up_cap;

  void operator()(sycl::nd_item<1> it) const {
    const int64_t tid = static_cast<int64_t>(it.get_global_linear_id());
    const int64_t total = M * I;
    if (tid >= total) return;

    const int64_t m = tid / I;
    const int64_t i = tid % I;
    const int64_t row_off = m * (2 * I);

    float g, u;
    if constexpr (INTERLEAVED) {
      g = static_cast<float>(Input[row_off + 2 * i]);
      u = static_cast<float>(Input[row_off + 2 * i + 1]);
    } else {
      g = static_cast<float>(Input[row_off + i]);
      u = static_cast<float>(Input[row_off + I + i]);
    }

    const float g_cap =
        (gate_cap > 0.0f) ? (sycl::tanh(g * inv_gate_cap) * gate_cap) : g;
    const float sig_g = 1.0f / (1.0f + sycl::exp(-g));
    const float u_cap =
        (up_cap > 0.0f) ? (sycl::tanh(u * inv_up_cap) * up_cap) : u;
    Out[tid] = static_cast<T>(g_cap * sig_g * u_cap);
  }
};

template <typename T, bool INTERLEAVED>
void launch_softcap(
    sycl::queue& q,
    const torch::Tensor& input,
    torch::Tensor& out,
    int64_t M,
    int64_t I,
    double gate_cap,
    double up_cap) {
  const int64_t total = M * I;
  const int64_t nblocks = (total + kWgSize - 1) / kWgSize;
  const sycl::range<1> local(kWgSize);
  const sycl::range<1> global(static_cast<size_t>(nblocks) * kWgSize);

  const float gc = static_cast<float>(gate_cap);
  const float inv_gc = (gc > 0.0f) ? (1.0f / gc) : 0.0f;
  const float uc = static_cast<float>(up_cap);
  const float inv_uc = (uc > 0.0f) ? (1.0f / uc) : 0.0f;

  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(
        sycl::nd_range<1>(global, local),
        SoftcapSiluAndMulKernel<T, INTERLEAVED>{
            reinterpret_cast<const T*>(input.data_ptr()),
            reinterpret_cast<T*>(out.data_ptr()),
            M,
            I,
            gc,
            inv_gc,
            uc,
            inv_uc});
  });
}

template <typename T>
void dispatch_layout(
    sycl::queue& q,
    const torch::Tensor& input,
    torch::Tensor& out,
    int64_t M,
    int64_t I,
    bool interleaved,
    double gate_cap,
    double up_cap) {
  if (interleaved) {
    launch_softcap<T, true>(q, input, out, M, I, gate_cap, up_cap);
  } else {
    launch_softcap<T, false>(q, input, out, M, I, gate_cap, up_cap);
  }
}

}  // namespace

void softcap_silu_and_mul(
    torch::Tensor& out,
    const torch::Tensor& input,
    double gate_cap,
    double up_cap,
    bool interleaved) {
  TORCH_CHECK(
      input.is_xpu() && out.is_xpu(),
      "softcap_silu_and_mul: input and out must be XPU tensors");
  TORCH_CHECK(
      input.get_device() == out.get_device(),
      "softcap_silu_and_mul: input and out must be on the same XPU device");
  TORCH_CHECK(
      input.is_contiguous() && out.is_contiguous(),
      "softcap_silu_and_mul: input and out must be contiguous");
  TORCH_CHECK(
      input.dim() == 2 && out.dim() == 2,
      "softcap_silu_and_mul: input [M, 2*I] and out [M, I] must be 2D");
  TORCH_CHECK(
      input.scalar_type() == out.scalar_type(),
      "softcap_silu_and_mul: input and out must share dtype");

  const int64_t M = input.size(0);
  const int64_t D2 = input.size(1);
  TORCH_CHECK(D2 % 2 == 0, "softcap_silu_and_mul: input last dim must be even");
  const int64_t I = D2 / 2;
  TORCH_CHECK(
      out.size(0) == M && out.size(1) == I,
      "softcap_silu_and_mul: out shape must be [M, D/2]");
  if (M == 0 || I == 0) return;

  const at::DeviceGuard device_guard(input.device());
  auto& q = vllm::xpu::vllmGetQueue(input.get_device());
  const auto dt = input.scalar_type();
  if (dt == at::kBFloat16) {
    dispatch_layout<sycl::ext::oneapi::bfloat16>(
        q, input, out, M, I, interleaved, gate_cap, up_cap);
  } else if (dt == at::kHalf) {
    dispatch_layout<sycl::half>(
        q, input, out, M, I, interleaved, gate_cap, up_cap);
  } else if (dt == at::kFloat) {
    dispatch_layout<float>(q, input, out, M, I, interleaved, gate_cap, up_cap);
  } else {
    TORCH_CHECK(
        false, "softcap_silu_and_mul: dtype must be bf16, fp16, or fp32");
  }
}
