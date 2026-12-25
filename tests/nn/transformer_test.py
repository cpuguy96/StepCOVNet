from __future__ import annotations

import torch

from stepcovnet.nn import transformer


def test_itgpt_encoder_and_normless_blocks_preserve_shape() -> None:
    torch.manual_seed(3)
    x = torch.randn(2, 6, 16)
    enc = transformer.ItgptEncoderBlock(d_model=16, n_heads=4, dropout=0.0).eval()
    normless = transformer.ItgptNormlessEncoderBlock(
        d_model=16, n_heads=4, dropout=0.0
    ).eval()
    ffn = transformer.ItgptFFN(d_model=16, dropout=0.0).eval()

    assert enc(x).shape == x.shape
    assert normless(x).shape == x.shape
    assert ffn(x).shape == x.shape
