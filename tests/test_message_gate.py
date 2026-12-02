# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch
import torch.nn.functional as F

import vllm_xpu_kernels._xpu_C  # noqa: F401

XPU_DEVICES = [
    f"xpu:{i}" for i in range(1 if torch.xpu.device_count() == 1 else 2)
]

DTYPE_COMBOS = [
    (torch.float32, torch.bfloat16, torch.float32),
    (torch.float32, torch.float16, torch.float32),
    (torch.float32, torch.float32, torch.float32),
    (torch.bfloat16, torch.bfloat16, torch.bfloat16),
    (torch.bfloat16, torch.float32, torch.bfloat16),
    (torch.bfloat16, torch.bfloat16, torch.float32),
    (torch.bfloat16, torch.float32, torch.float32),
    (torch.float16, torch.float16, torch.float16),
    (torch.float16, torch.float32, torch.float16),
    (torch.float16, torch.float16, torch.float32),
    (torch.float16, torch.float32, torch.float32),
]

# override pytest parameters when enable mini pytest
MINI_PYTEST_PARAMS = {
    "default": {
        "t_len,d_dim,r_dim": [(1, 257, 17)],
    },
}


def _ref_message_gate_fp32(h, msg, down_w, forget_w, gain_w, eps=1e-6):
    hf, mf = h.float(), msg.float()
    hn = hf * torch.rsqrt(hf.square().mean(-1, keepdim=True) + eps)
    mn = mf * torch.rsqrt(mf.square().mean(-1, keepdim=True) + eps)
    gin = torch.cat([hn, mn], dim=-1)
    z = F.linear(gin, down_w.float())
    forget = torch.tanh(F.linear(z, forget_w.float()))
    gain = torch.tanh(F.linear(z, gain_w.float()))
    return (1.0 - forget) * hf + gain * mf


def _ref_message_gate_hf_bf16(h, msg, down_w, forget_w, gain_w, eps=1e-6):
    """HF Inkling2LoopMessageGate reference (rounds norm inputs & z to bf16)."""
    hf, mf = h.float(), msg.float()
    hn = hf * torch.rsqrt(hf.square().mean(-1, keepdim=True) + eps)
    mn = mf * torch.rsqrt(mf.square().mean(-1, keepdim=True) + eps)
    gin = torch.cat([hn, mn], dim=-1).to(down_w.dtype)
    z = F.linear(gin, down_w).float()
    forget = torch.tanh(F.linear(z, forget_w.float()))
    gain = torch.tanh(F.linear(z, gain_w.float()))
    return (1.0 - forget) * hf + gain * mf


def _tol_for_dtypes(state_dtype, weight_dtype, out_dtype):
    if out_dtype == torch.bfloat16:
        return dict(rtol=2e-2, atol=2e-2)
    if out_dtype == torch.float16:
        return dict(rtol=5e-3, atol=5e-3)
    if weight_dtype == torch.bfloat16 or state_dtype == torch.bfloat16:
        return dict(rtol=2e-3, atol=2e-3)
    if weight_dtype == torch.float16 or state_dtype == torch.float16:
        return dict(rtol=1e-3, atol=1e-3)
    return dict(rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("state_dtype,weight_dtype,out_dtype", DTYPE_COMBOS)
@pytest.mark.parametrize(
    "t_len,d_dim,r_dim",
    [
        (1, 2304, 64),
        (16, 2304, 64),
        (7, 257, 17),
        (5, 4608, 64),
        (128, 7, 3),
    ],
)
@pytest.mark.parametrize("device", XPU_DEVICES)
def test_message_gate_parity(
    state_dtype,
    weight_dtype,
    out_dtype,
    t_len,
    d_dim,
    r_dim,
    device,
):
    if not torch.xpu.is_available():
        pytest.skip("XPU required")
    torch.manual_seed(7)
    scale = d_dim**-0.5
    h = torch.randn((t_len, d_dim), dtype=state_dtype, device=device)
    msg = torch.randn((t_len, d_dim), dtype=state_dtype, device=device)
    down_w = (torch.randn(
        (r_dim, 2 * d_dim), dtype=torch.float32, device=device) *
              scale).to(weight_dtype)
    forget_w = (torch.randn(
        (d_dim, r_dim), dtype=torch.float32, device=device) *
                (r_dim**-0.5)).to(weight_dtype)
    gain_w = (torch.randn(
        (d_dim, r_dim), dtype=torch.float32, device=device) *
              (r_dim**-0.5)).to(weight_dtype)
    out = torch.full((t_len, d_dim),
                     float("nan"),
                     dtype=out_dtype,
                     device=device)

    torch.ops._xpu_C.message_gate(out, h, msg, down_w, forget_w, gain_w, 1e-6)
    ref = _ref_message_gate_fp32(h, msg, down_w, forget_w, gain_w,
                                 1e-6).to(out_dtype)
    torch.testing.assert_close(
        out, ref, **_tol_for_dtypes(state_dtype, weight_dtype, out_dtype))


@pytest.mark.parametrize("device", XPU_DEVICES)
def test_message_gate_vs_hf_bf16_reference(device):
    """Verify bounded delta against HF bf16-rounded intermediate reference."""
    if not torch.xpu.is_available():
        pytest.skip("XPU required")
    torch.manual_seed(19)
    t_len, d_dim, r_dim = 8, 2304, 64
    h = torch.randn((t_len, d_dim), dtype=torch.float32, device=device)
    msg = torch.randn((t_len, d_dim), dtype=torch.float32, device=device)
    dw = (torch.randn((r_dim, 2 * d_dim), device=device) *
          (d_dim**-0.5)).to(torch.bfloat16)
    fw = (torch.randn((d_dim, r_dim), device=device) *
          (r_dim**-0.5)).to(torch.bfloat16)
    gw = (torch.randn((d_dim, r_dim), device=device) *
          (r_dim**-0.5)).to(torch.bfloat16)
    out = torch.full((t_len, d_dim),
                     float("nan"),
                     dtype=torch.float32,
                     device=device)
    torch.ops._xpu_C.message_gate(out, h, msg, dw, fw, gw, 1e-6)
    ref_hf = _ref_message_gate_hf_bf16(h, msg, dw, fw, gw, 1e-6)
    rel = (out - ref_hf).abs() / (h.abs() + msg.abs() + 1e-6)
    assert rel.max().item() < 3e-2


@pytest.mark.parametrize("device", XPU_DEVICES)
def test_message_gate_strided_aliasing_and_edges(device):
    if not torch.xpu.is_available():
        pytest.skip("XPU required")
    torch.manual_seed(13)
    t_len, d_dim, r_dim = 9, 257, 1
    # Non-contiguous row-strided inputs (as produced by unbind(-2))
    qkv = torch.randn((t_len, 3, d_dim), dtype=torch.float32, device=device)
    msgs = torch.randn((t_len, 4, d_dim), dtype=torch.float32, device=device)
    h = qkv[:, 1, :]
    msg = msgs[:, 2, :]
    assert not h.is_contiguous() and not msg.is_contiguous()
    down_w = (torch.randn((r_dim, 2 * d_dim), device=device) *
              (d_dim**-0.5)).to(torch.bfloat16)
    forget_w = (torch.randn((d_dim, r_dim), device=device) *
                (r_dim**-0.5)).to(torch.bfloat16)
    gain_w = (torch.randn((d_dim, r_dim), device=device) *
              (r_dim**-0.5)).to(torch.bfloat16)
    sentinel = torch.randn((t_len, d_dim), dtype=torch.float32, device=device)
    out_buf = torch.full((t_len, 2, d_dim),
                         float("nan"),
                         dtype=torch.float32,
                         device=device)
    out_buf[:, 0, :].copy_(sentinel)
    out = out_buf[:, 1, :]
    torch.ops._xpu_C.message_gate(out, h, msg, down_w, forget_w, gain_w, 1e-6)
    ref = _ref_message_gate_fp32(h, msg, down_w, forget_w, gain_w, 1e-6)
    torch.testing.assert_close(out, ref, rtol=2e-3, atol=2e-3)
    assert torch.equal(out_buf[:, 0, :], sentinel)

    # Exact in-place aliasing (out is h)
    h_inplace = h.contiguous().clone()
    torch.ops._xpu_C.message_gate(h_inplace, h_inplace, msg, down_w, forget_w,
                                  gain_w, 1e-6)
    torch.testing.assert_close(h_inplace, ref, rtol=2e-3, atol=2e-3)

    # Broadcast input (stride 0 on h) and large h/msg scale ratio
    h_bcast = torch.randn((1, d_dim), dtype=torch.float32,
                          device=device).expand(t_len, d_dim)
    msg_scaled = msg.contiguous() * 1e4
    out_b = torch.full((t_len, d_dim),
                       float("nan"),
                       dtype=torch.float32,
                       device=device)
    torch.ops._xpu_C.message_gate(out_b, h_bcast, msg_scaled, down_w, forget_w,
                                  gain_w, 1e-6)
    ref_b = _ref_message_gate_fp32(h_bcast, msg_scaled, down_w, forget_w,
                                   gain_w, 1e-6)
    torch.testing.assert_close(out_b, ref_b, rtol=2e-3, atol=2e-3)

    # T = 0 early return
    h0 = torch.empty((0, 64), dtype=torch.float32, device=device)
    m0 = torch.empty((0, 64), dtype=torch.float32, device=device)
    dw0 = torch.randn((8, 128), dtype=torch.bfloat16, device=device)
    fw0 = torch.randn((64, 8), dtype=torch.bfloat16, device=device)
    gw0 = torch.randn((64, 8), dtype=torch.bfloat16, device=device)
    o0 = torch.empty((0, 64), dtype=torch.float32, device=device)
    torch.ops._xpu_C.message_gate(o0, h0, m0, dw0, fw0, gw0, 1e-6)

    # eps = 0 and NaN isolation across tokens
    hc = h.contiguous()
    mc = msg.contiguous()
    oc = torch.full_like(hc, float("nan"))
    torch.ops._xpu_C.message_gate(oc, hc, mc, down_w, forget_w, gain_w, 0.0)
    ref0 = _ref_message_gate_fp32(hc, mc, down_w, forget_w, gain_w, 0.0)
    torch.testing.assert_close(oc, ref0, rtol=2e-3, atol=2e-3)

    hc_nan = hc.clone()
    hc_nan[1, 3] = float("nan")
    oc_nan = torch.full_like(hc, float("nan"))
    torch.ops._xpu_C.message_gate(oc_nan, hc_nan, mc, down_w, forget_w, gain_w,
                                  1e-6)
    assert torch.isnan(oc_nan[1]).all()
    torch.testing.assert_close(oc_nan[0], ref0[0], rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(oc_nan[2], ref0[2], rtol=2e-3, atol=2e-3)


def test_message_gate_validation():
    if not torch.xpu.is_available():
        pytest.skip("XPU required")
    device = "xpu:0"
    h = torch.randn((4, 64), dtype=torch.float32, device=device)
    msg = torch.randn((4, 64), dtype=torch.float32, device=device)
    dw = torch.randn((8, 128), dtype=torch.bfloat16, device=device)
    fw = torch.randn((64, 8), dtype=torch.bfloat16, device=device)
    gw = torch.randn((64, 8), dtype=torch.bfloat16, device=device)
    out = torch.empty((4, 64), dtype=torch.float32, device=device)

    with pytest.raises(RuntimeError, match="must be on XPU"):
        torch.ops._xpu_C.message_gate(out, h.cpu(), msg, dw, fw, gw, 1e-6)
    # Non-unit inner stride with matching shape [4, 64]
    h_bad_stride = torch.randn((64, 4), dtype=torch.float32, device=device).t()
    with pytest.raises(RuntimeError, match="unit inner stride"):
        torch.ops._xpu_C.message_gate(out, h_bad_stride, msg, dw, fw, gw, 1e-6)
    with pytest.raises(RuntimeError, match="weights must be contiguous"):
        torch.ops._xpu_C.message_gate(out, h, msg, dw.t(), fw, gw, 1e-6)
    with pytest.raises(RuntimeError, match="must share dtype"):
        torch.ops._xpu_C.message_gate(out, h, msg.bfloat16(), dw, fw, gw, 1e-6)
    with pytest.raises(RuntimeError, match="unsupported"):
        torch.ops._xpu_C.message_gate(out, h.bfloat16(), msg.bfloat16(),
                                      dw.half(), fw.half(), gw.half(), 1e-6)
    with pytest.raises(RuntimeError, match="weight shape mismatch"):
        torch.ops._xpu_C.message_gate(out, h, msg, dw[:, :64].contiguous(), fw,
                                      gw, 1e-6)
    with pytest.raises(RuntimeError, match="weight shape mismatch"):
        torch.ops._xpu_C.message_gate(
            out,
            h,
            msg,
            torch.empty((0, 128), dtype=torch.bfloat16, device=device),
            torch.empty((64, 0), dtype=torch.bfloat16, device=device),
            torch.empty((64, 0), dtype=torch.bfloat16, device=device),
            1e-6,
        )
    with pytest.raises(RuntimeError, match="eps"):
        torch.ops._xpu_C.message_gate(out, h, msg, dw, fw, gw, -1e-6)
    with pytest.raises(RuntimeError, match="eps"):
        torch.ops._xpu_C.message_gate(out, h, msg, dw, fw, gw, float("inf"))
    # Internal overlap on out
    out_overlap = torch.empty((1, 64), dtype=torch.float32,
                              device=device).expand(4, 64)
    with pytest.raises(RuntimeError, match="unsupported operation"):
        torch.ops._xpu_C.message_gate(out_overlap, h, msg, dw, fw, gw, 1e-6)
    # Partial shifted overlap between out and h
    buf = torch.randn((5, 64), dtype=torch.float32, device=device)
    with pytest.raises(RuntimeError, match="unsupported operation"):
        torch.ops._xpu_C.message_gate(buf[1:], buf[:-1], msg, dw, fw, gw, 1e-6)


def test_message_gate_xpu_graph_replay():
    if not torch.xpu.is_available() or not hasattr(torch.xpu, "XPUGraph"):
        pytest.skip("XPU Graph required")
    device = "xpu:0"
    torch.manual_seed(11)
    t_len, d_dim, r_dim = 16, 2304, 64
    h = torch.randn((t_len, d_dim), dtype=torch.float32, device=device)
    msg = torch.randn((t_len, d_dim), dtype=torch.float32, device=device)
    dw = (torch.randn((r_dim, 2 * d_dim), device=device) *
          (d_dim**-0.5)).to(torch.bfloat16)
    fw = (torch.randn((d_dim, r_dim), device=device) *
          (r_dim**-0.5)).to(torch.bfloat16)
    gw = (torch.randn((d_dim, r_dim), device=device) *
          (r_dim**-0.5)).to(torch.bfloat16)
    out_g = torch.full((t_len, d_dim),
                       float("nan"),
                       dtype=torch.float32,
                       device=device)

    torch.ops._xpu_C.message_gate(out_g, h, msg, dw, fw, gw, 1e-6)
    torch.xpu.synchronize()
    g = torch.xpu.XPUGraph()
    with torch.xpu.graph(g):
        torch.ops._xpu_C.message_gate(out_g, h, msg, dw, fw, gw, 1e-6)

    h.copy_(torch.randn((t_len, d_dim), dtype=torch.float32, device=device))
    msg.copy_(torch.randn((t_len, d_dim), dtype=torch.float32, device=device))
    g.replay()
    torch.xpu.synchronize()

    out_e = torch.full_like(out_g, float("nan"))
    torch.ops._xpu_C.message_gate(out_e, h, msg, dw, fw, gw, 1e-6)
    torch.xpu.synchronize()
    assert torch.equal(out_g, out_e)
