from __future__ import annotations

import torch

from stepcovnet.core import convlstm


def test_convlstm2d_forward_and_backward_shapes() -> None:
    torch.manual_seed(0)
    layer_fwd = convlstm.ConvLSTM2d(3, 8, (3, 3), go_backwards=False)
    layer_bwd = convlstm.ConvLSTM2d(3, 8, (3, 3), go_backwards=True)
    x = torch.randn(2, 4, 3, 7, 11)
    out_fwd = layer_fwd(x)
    out_bwd = layer_bwd(x)
    assert out_fwd.shape == (2, 4, 8, 5, 9)
    assert out_bwd.shape == (2, 4, 8, 5, 9)
    assert torch.isfinite(out_fwd).all()
    assert torch.isfinite(out_bwd).all()
