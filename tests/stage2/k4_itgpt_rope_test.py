from __future__ import annotations

import torch

from stepcovnet.stage2.models.families import k4_itgpt_rope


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

    # Precomputed slot_idx / kv_valid_mask path matches default static_kv_step_attention.
    kv_shared = attn.init_static_kv(2, 5, device=x.device, dtype=x.dtype)
    step_shared = []
    step_of_slot = kv_shared["step_of_slot"]
    cap = 5
    for t in range(5):
        pos_t = torch.tensor(t, device=x.device, dtype=torch.long)
        slot_idx = (pos_t % cap).view(1)
        step_of_slot.index_copy_(0, slot_idx, pos_t.view(1))
        vm = (
            (step_of_slot >= 0)
            & (step_of_slot <= pos_t)
            & (step_of_slot > (pos_t - cap))
        )
        y_t, kv_shared = attn.forward_step(
            x[:, t : t + 1], kv_shared, pos_idx=t, slot_idx=slot_idx, kv_valid_mask=vm
        )
        step_shared.append(y_t)
    assert torch.equal(cat_out, torch.cat(step_shared, dim=1))
