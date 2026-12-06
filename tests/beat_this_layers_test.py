"""Public-API tests for ``stepcovnet.beat_this_layers``."""

from __future__ import annotations

import torch

from stepcovnet import beat_this_layers


def test_public_all_exports_only() -> None:
    """``beat_this_layers.__all__`` exports strictly public symbols."""
    assert beat_this_layers.__all__
    assert all(not s.startswith("_") for s in beat_this_layers.__all__)
    for sym in beat_this_layers.__all__:
        assert hasattr(beat_this_layers, sym), sym


def test_transformer_partial_ft_and_heads() -> None:
    """Run ``PartialFTTransformer``, ``Transformer``, ``SumHead``, and ``Head``."""
    rope = beat_this_layers.RotaryEmbedding(8)
    ft = beat_this_layers.PartialFTTransformer(16, 8, 2, rope, dropout=0.0)
    out_ft = ft(torch.randn(1, 16, 4, 6))
    assert out_ft.shape == (1, 16, 4, 6)

    tf = beat_this_layers.Transformer(
        dim=16, depth=1, dim_head=8, heads=2, rotary_embed=rope
    )
    h = tf(torch.randn(1, 6, 16))
    assert h.shape == (1, 6, 16)

    sum_out = beat_this_layers.SumHead(16)(h)
    ind_out = beat_this_layers.Head(16)(h)
    assert sum_out["beat"].shape == (1, 6)
    assert ind_out["downbeat"].shape == (1, 6)
