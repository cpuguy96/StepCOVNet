"""Public-API tests for ``stepcovnet.selection.k4_itgpt_rope``."""

from __future__ import annotations

import torch

from stepcovnet.selection import k4_itgpt_rope


def test_public_all_exports_only() -> None:
    """``k4_itgpt_rope.__all__`` exports public symbols only."""
    assert k4_itgpt_rope.__all__
    assert all(not s.startswith("_") for s in k4_itgpt_rope.__all__)
    for sym in k4_itgpt_rope.__all__:
        assert hasattr(k4_itgpt_rope, sym), sym


def test_rope_primitives_and_static_kv_step_parity() -> None:
    """Full-sequence RoPE causal attention matches incremental static KV step output."""
    torch.manual_seed(0)
    ln = k4_itgpt_rope.Bf16SafeLayerNorm(16)
    x_bf = torch.randn(2, 4, 16)
    assert ln(x_bf).dtype == x_bf.dtype

    attn = k4_itgpt_rope.K4RoPECausalSelfAttention(16, 4, dropout=0.0).eval()
    assert (
        k4_itgpt_rope.build_rope_cos_sin(0, attn.inv_freq, torch.device("cpu")) is None
    )
    cs = k4_itgpt_rope.build_rope_cos_sin(5, attn.inv_freq, torch.device("cpu"))
    assert cs is not None

    x = torch.randn(2, 5, 16)
    full_out = attn(x, rope_cos_sin=cs)
    kv_buf = attn.init_static_kv(2, 5, device=x.device, dtype=x.dtype)
    step_outs = []
    for t in range(5):
        y_t, kv_buf = attn.forward_step(x[:, t : t + 1], kv_buf, pos_idx=t)
        step_outs.append(y_t)
    cat_out = torch.cat(step_outs, dim=1)
    assert torch.allclose(full_out, cat_out, atol=1e-5, rtol=1e-5)
