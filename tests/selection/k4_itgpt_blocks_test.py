"""Public-API tests for ``stepcovnet.selection.k4_itgpt_blocks``."""

from __future__ import annotations

import torch

from stepcovnet.selection import k4_itgpt_blocks


def test_public_all_exports_only() -> None:
    """``k4_itgpt_blocks.__all__`` exports public symbols only."""
    assert k4_itgpt_blocks.__all__
    assert all(not s.startswith("_") for s in k4_itgpt_blocks.__all__)
    for sym in k4_itgpt_blocks.__all__:
        assert hasattr(k4_itgpt_blocks, sym), sym


def test_self_and_cross_blocks_full_and_step_parity() -> None:
    """Verify full-sequence and cached single-step outputs match for self and cross blocks."""
    torch.manual_seed(1)
    self_blk = k4_itgpt_blocks.K4ItgptSelfBlock(16, 4, dropout=0.0).eval()
    x = torch.randn(2, 4, 4, 16)
    cond = torch.randn(2, 4, 4, 16)
    y_full = self_blk(x, cond)
    kv = None
    step_ys = []
    for t in range(4):
        yt, kv = self_blk.forward_step(
            x[:, t : t + 1], cond[:, t : t + 1], kv, pos_idx=t
        )
        step_ys.append(yt)
    assert torch.allclose(y_full, torch.cat(step_ys, dim=1), atol=1e-5, rtol=1e-5)

    cross_blk = k4_itgpt_blocks.K4ItgptCrossBlock(
        16, 4, dropout=0.0, use_rel_pos_bias=True
    ).eval()
    kv_audio = torch.randn(2, 6, 16)
    q_seq = torch.randn(2, 4, 4, 16)
    c_full = cross_blk(q_seq, kv_audio)
    cached_kv = cross_blk.precompute_kv(kv_audio)
    rel_tbl = cross_blk.precompute_rel_bias_table(
        4, 6, device=q_seq.device, dtype=q_seq.dtype
    )
    c_steps = [
        cross_blk.forward_step(
            q_seq[:, t : t + 1], cached_kv, pos_idx=t, rel_bias_table=rel_tbl
        )
        for t in range(4)
    ]
    assert torch.allclose(c_full, torch.cat(c_steps, dim=1), atol=1e-5, rtol=1e-5)
