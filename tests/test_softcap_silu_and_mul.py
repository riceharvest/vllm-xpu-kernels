# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

import vllm_xpu_kernels._xpu_C  # noqa: F401

DEVICE = "xpu"


def _ref_softcap_silu_and_mul(x, gate_cap, up_cap, interleaved):
    if interleaved:
        g = x[:, 0::2].float()
        u = x[:, 1::2].float()
    else:
        half = x.shape[1] // 2
        g = x[:, :half].float()
        u = x[:, half:].float()
    g_eff = (torch.tanh(g / gate_cap) * gate_cap) if gate_cap > 0 else g
    u_eff = (torch.tanh(u / up_cap) * up_cap) if up_cap > 0 else u
    return (g_eff * torch.sigmoid(g) * u_eff).to(x.dtype)


@pytest.mark.parametrize("dtype",
                         [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("interleaved", [True, False])
@pytest.mark.parametrize("caps", [(4.0, 25.0), (0.0, 0.0), (4.0, 0.0)])
@pytest.mark.parametrize("m,inter", [(8, 1152), (128, 1152), (7, 131),
                                     (0, 64)])
def test_softcap_silu_and_mul_parity(dtype, interleaved, caps, m, inter):
    if not torch.xpu.is_available():
        pytest.skip("XPU required")
    torch.manual_seed(7)
    x = torch.randn((m, 2 * inter), dtype=dtype, device=DEVICE) * 3.0
    out = torch.empty((m, inter), dtype=dtype, device=DEVICE)
    torch.ops._xpu_C.softcap_silu_and_mul(out, x, caps[0], caps[1],
                                          interleaved)
    ref = _ref_softcap_silu_and_mul(x, caps[0], caps[1], interleaved)
    atol = 2e-2 if dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(out, ref, rtol=atol, atol=atol)
