from __future__ import annotations

import torch

from stepcovnet.stage2.models.families import k4_ddcl_blocks


def test_public_all_exports_only() -> None:
    """``k4_ddcl_blocks.__all__`` exports strictly public symbols."""
    assert k4_ddcl_blocks.__all__
    assert all(not s.startswith("_") for s in k4_ddcl_blocks.__all__)
    for sym in k4_ddcl_blocks.__all__:
        assert hasattr(k4_ddcl_blocks, sym), sym


def test_causal_attn_block_static_kv_and_step_parity() -> None:
    """Verify ``K4DdclCausalAttnBlock`` static circular KV matches prefill + step."""
    torch.manual_seed(0)
    blk = k4_ddcl_blocks.K4DdclCausalAttnBlock(16, 4, dropout=0.0).eval()
    bsz, steps = 2, 4
    x = torch.randn(bsz * 4, steps, 16)
    full_out = blk(x, batch_size=bsz)

    kv_buf = blk.init_static_kv(bsz * 4, steps, device=x.device, dtype=x.dtype)
    step_ys = []
    for t in range(steps):
        y_t, kv_buf = blk.forward_step(
            x[:, t : t + 1], kv_buf, batch_size=bsz, pos_idx=t
        )
        step_ys.append(y_t)
    assert torch.allclose(full_out, torch.cat(step_ys, dim=1), atol=1e-5, rtol=1e-5)


def test_causal_attn_block_non_mult8_head_dim_parity() -> None:
    """Verify ``K4DdclCausalAttnBlock`` matches step decoding for head_dim % 8 != 0."""
    torch.manual_seed(1)
    blk = k4_ddcl_blocks.K4DdclCausalAttnBlock(20, 4, dropout=0.0).eval()
    bsz, steps = 2, 5
    x = torch.randn(bsz * 4, steps, 20)
    full_out = blk(x, batch_size=bsz)

    kv_buf: tuple[torch.Tensor, torch.Tensor] | dict[str, torch.Tensor] | None = None
    step_ys = []
    for t in range(steps):
        y_t, kv_buf = blk.forward_step(
            x[:, t : t + 1], kv_buf, batch_size=bsz, pos_idx=t
        )
        step_ys.append(y_t)
    assert torch.allclose(full_out, torch.cat(step_ys, dim=1), atol=1e-5, rtol=1e-5)
