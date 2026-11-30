// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <torch/all.h>
#include <tuple>

std::tuple<at::Tensor, at::Tensor> inkling2_fused_route_xe2(
    const at::Tensor& x,
    const at::Tensor& gate_weight,
    const at::Tensor& bias,
    int64_t topk,
    double route_scale,
    int64_t expert_lo,
    int64_t expert_hi,
    const c10::optional<at::Tensor>& is_padding);

at::Tensor inkling2_nvfp4_w13_swiglu_xe2(
    const at::Tensor& x,
    const at::Tensor& ids,
    const at::Tensor& weights,
    const at::Tensor& w13_packed,
    const at::Tensor& w13_scale,
    const at::Tensor& w13_outer,
    double gate_cap,
    double up_cap);

at::Tensor inkling2_nvfp4_w2_combine_xe2(
    const at::Tensor& act,
    const at::Tensor& ids,
    const at::Tensor& w2_packed,
    const at::Tensor& w2_scale,
    const at::Tensor& w2_outer);

at::Tensor inkling2_nvfp4_moe_grouped_xe2(
    const at::Tensor& x,
    const at::Tensor& ids,
    const at::Tensor& weights,
    const at::Tensor& w13_packed,
    const at::Tensor& w13_scale,
    const at::Tensor& w13_outer,
    const at::Tensor& w2_packed,
    const at::Tensor& w2_scale,
    const at::Tensor& w2_outer,
    double gate_cap,
    double up_cap);

at::Tensor inkling2_mxfp8_w13_swiglu_xe2(
    const at::Tensor& x,
    const at::Tensor& ids,
    const at::Tensor& weights,
    const at::Tensor& w13_fp8,
    const at::Tensor& w13_scale,
    double gate_cap,
    double up_cap);

at::Tensor inkling2_mxfp8_w2_combine_xe2(
    const at::Tensor& act,
    const at::Tensor& ids,
    const at::Tensor& w2_fp8,
    const at::Tensor& w2_scale);

at::Tensor inkling2_mxfp8_moe_grouped_xe2(
    const at::Tensor& x,
    const at::Tensor& ids,
    const at::Tensor& weights,
    const at::Tensor& w13_fp8,
    const at::Tensor& w13_scale,
    const at::Tensor& w2_fp8,
    const at::Tensor& w2_scale,
    double gate_cap,
    double up_cap);

at::Tensor inkling2_bf16_gemv_xe2(const at::Tensor& x, const at::Tensor& w);

at::Tensor inkling2_conv_mix_xe2(
    const at::Tensor& x,
    const at::Tensor& conv_weight,
    at::Tensor& cache,
    const at::Tensor& positions,
    const at::Tensor& block_table,
    const at::Tensor& seq_idx,
    const at::Tensor& slot_mapping,
    const at::Tensor& query_start,
    int64_t stream_offset,
    int64_t stream_width,
    at::Tensor& conv_out,
    const c10::optional<at::Tensor>& residual,
    const c10::optional<at::Tensor>& addend,
    const at::Tensor& stack,
    const c10::optional<at::Tensor>& last,
    const at::Tensor& queries,
    const c10::optional<at::Tensor>& norm_weight,
    double norm_eps,
    double eps);
