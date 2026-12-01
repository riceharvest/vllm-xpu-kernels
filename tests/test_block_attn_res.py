# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
import torch.nn.functional as F

import vllm_xpu_kernels._xpu_C  # noqa: F401

XPU_DEVICES = [
    f"xpu:{i}" for i in range(1 if torch.xpu.device_count() == 1 else 2)
]

STATE_DTYPES = [torch.float32, torch.bfloat16, torch.float16]
QUERY_OUT_DTYPES = [
    (torch.float32, torch.float32),
    (torch.float32, torch.bfloat16),
    (torch.bfloat16, torch.bfloat16),
    (torch.float32, torch.float16),
    (torch.float16, torch.float16),
]

# override pytest parameters when enable mini pytest
MINI_PYTEST_PARAMS = {
    "default": {
        "b_blocks": [0, 3],
        "q_heads": [0, 3],
        "t_len,d_dim": [(1, 257)],
    },
}


def _ref_block_attn_res(query, block_states, partial_state, eps=1e-6):
    stacked = torch.cat(
        [block_states.float(),
         partial_state.float().unsqueeze(-2)], dim=-2)
    stacked = stacked * torch.rsqrt(
        stacked.square().mean(-1, keepdim=True) + eps)
    d = stacked.shape[-1]
    is_1d = query.ndim == 1
    q = query.float().unsqueeze(0) if is_1d else query.float()
    scores = torch.einsum("qd,tsd->tqs", q, stacked) * (d**-0.5)
    probs = F.softmax(scores, dim=-1)
    out = torch.einsum("tqs,tsd->tqd", probs, stacked)
    return out[:, 0, :] if is_1d else out


def _tol_for_dtype(dtype):
    if dtype == torch.float32:
        return dict(rtol=1e-4, atol=1e-4)
    if dtype == torch.float16:
        return dict(rtol=2e-3, atol=2e-3)
    return dict(rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
@pytest.mark.parametrize("query_dtype,out_dtype", QUERY_OUT_DTYPES)
@pytest.mark.parametrize("b_blocks", [0, 1, 3, 15])
@pytest.mark.parametrize("q_heads", [0, 1, 3, 8])  # 0 => 1D query
@pytest.mark.parametrize("t_len,d_dim", [(1, 2304), (16, 4608), (7, 257)])
@pytest.mark.parametrize("device", XPU_DEVICES)
def test_block_attn_res_parity(
    state_dtype,
    query_dtype,
    out_dtype,
    b_blocks,
    q_heads,
    t_len,
    d_dim,
    device,
):
    if not torch.xpu.is_available():
        pytest.skip("XPU required")
    torch.manual_seed(7)
    bs = torch.randn((t_len, b_blocks, d_dim),
                     dtype=state_dtype,
                     device=device)
    ps = torch.randn((t_len, d_dim), dtype=state_dtype, device=device)
    q = torch.randn((d_dim, ) if q_heads == 0 else (q_heads, d_dim),
                    dtype=query_dtype,
                    device=device)
    out = torch.empty((t_len, d_dim) if q_heads == 0 else
                      (t_len, q_heads, d_dim),
                      dtype=out_dtype,
                      device=device)

    torch.ops._xpu_C.block_attn_res(out, q, bs, ps, 1e-6)
    ref = _ref_block_attn_res(q, bs, ps, 1e-6).to(out_dtype)
    torch.testing.assert_close(out, ref, **_tol_for_dtype(out_dtype))


@pytest.mark.parametrize("device", XPU_DEVICES)
def test_block_attn_res_edge_cases(device):
    if not torch.xpu.is_available():
        pytest.skip("XPU required")
    # T = 0 early return
    bs0 = torch.empty((0, 3, 64), dtype=torch.bfloat16, device=device)
    ps0 = torch.empty((0, 64), dtype=torch.bfloat16, device=device)
    q0 = torch.randn((2, 64), dtype=torch.float32, device=device)
    out0 = torch.empty((0, 2, 64), dtype=torch.float32, device=device)
    torch.ops._xpu_C.block_attn_res(out0, q0, bs0, ps0, 1e-6)

    # eps = 0 with non-zero states
    torch.manual_seed(13)
    bs = torch.randn((4, 2, 131), dtype=torch.float32, device=device)
    ps = torch.randn((4, 131), dtype=torch.float32, device=device)
    q = torch.randn((3, 131), dtype=torch.float32, device=device)
    out = torch.empty((4, 3, 131), dtype=torch.float32, device=device)
    torch.ops._xpu_C.block_attn_res(out, q, bs, ps, 0.0)
    ref = _ref_block_attn_res(q, bs, ps, 0.0)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)

    # NaN in one token does not leak into other tokens
    ps_nan = ps.clone()
    ps_nan[1, 5] = float("nan")
    out_nan = torch.empty_like(out)
    torch.ops._xpu_C.block_attn_res(out_nan, q, bs, ps_nan, 1e-6)
    assert torch.isnan(out_nan[1]).all()
    torch.testing.assert_close(out_nan[0], ref[0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out_nan[2], ref[2], rtol=1e-4, atol=1e-4)


def test_block_attn_res_validation():
    if not torch.xpu.is_available():
        pytest.skip("XPU required")
    device = "xpu:0"
    bs = torch.randn((4, 2, 64), dtype=torch.bfloat16, device=device)
    ps = torch.randn((4, 64), dtype=torch.bfloat16, device=device)
    q = torch.randn((3, 64), dtype=torch.float32, device=device)
    out = torch.empty((4, 3, 64), dtype=torch.float32, device=device)

    # B > 15 (S > 16)
    bs_big = torch.randn((4, 16, 64), dtype=torch.bfloat16, device=device)
    with pytest.raises(RuntimeError):
        torch.ops._xpu_C.block_attn_res(out, q, bs_big, ps, 1e-6)

    # Q == 0 or Q > 8
    q_zero = torch.empty((0, 64), dtype=torch.float32, device=device)
    out_zero = torch.empty((4, 0, 64), dtype=torch.float32, device=device)
    with pytest.raises(RuntimeError):
        torch.ops._xpu_C.block_attn_res(out_zero, q_zero, bs, ps, 1e-6)
    q_big = torch.randn((9, 64), dtype=torch.float32, device=device)
    out_big = torch.empty((4, 9, 64), dtype=torch.float32, device=device)
    with pytest.raises(RuntimeError):
        torch.ops._xpu_C.block_attn_res(out_big, q_big, bs, ps, 1e-6)

    # Unsupported (query, out) dtype combo
    q_bf16 = q.to(torch.bfloat16)
    with pytest.raises(RuntimeError):
        torch.ops._xpu_C.block_attn_res(out, q_bf16, bs, ps, 1e-6)

    # Mismatched state dtypes
    with pytest.raises(RuntimeError):
        torch.ops._xpu_C.block_attn_res(out, q, bs.float(), ps, 1e-6)

    # Non-contiguous tensor
    with pytest.raises(RuntimeError):
        torch.ops._xpu_C.block_attn_res(out, q, bs.transpose(0, 1), ps, 1e-6)

    # CPU tensor
    with pytest.raises(RuntimeError):
        torch.ops._xpu_C.block_attn_res(out, q.cpu(), bs, ps, 1e-6)

    # Wrong out shape for 1D query
    with pytest.raises(RuntimeError):
        torch.ops._xpu_C.block_attn_res(out, q[0], bs, ps, 1e-6)

    # Negative eps
    with pytest.raises(RuntimeError):
        torch.ops._xpu_C.block_attn_res(out, q, bs, ps, -1e-6)


def test_block_attn_res_xpu_graph_replay():
    if not torch.xpu.is_available() or not hasattr(torch.xpu, "XPUGraph"):
        pytest.skip("XPU Graph required")
    device = "xpu:0"
    torch.manual_seed(11)
    t_len, b_blocks, q_heads, d_dim = 16, 3, 3, 2304
    bs = torch.randn((t_len, b_blocks, d_dim),
                     dtype=torch.float32,
                     device=device)
    ps = torch.randn((t_len, d_dim), dtype=torch.float32, device=device)
    q = torch.randn((q_heads, d_dim), dtype=torch.float32, device=device)
    out_g = torch.empty((t_len, q_heads, d_dim),
                        dtype=torch.float32,
                        device=device)

    torch.ops._xpu_C.block_attn_res(out_g, q, bs, ps, 1e-6)
    torch.xpu.synchronize()
    g = torch.xpu.XPUGraph()
    with torch.xpu.graph(g):
        torch.ops._xpu_C.block_attn_res(out_g, q, bs, ps, 1e-6)

    ps.copy_(torch.randn((t_len, d_dim), dtype=torch.float32, device=device))
    g.replay()
    torch.xpu.synchronize()

    out_e = torch.empty_like(out_g)
    torch.ops._xpu_C.block_attn_res(out_e, q, bs, ps, 1e-6)
    torch.xpu.synchronize()
    assert torch.equal(out_g, out_e)
