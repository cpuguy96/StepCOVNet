from __future__ import annotations

import pytest
import torch

from stepcovnet.nn import gla


def test_chunked_gla_matches_recurrent_and_step() -> None:
    torch.manual_seed(7)
    layer = gla.ChunkedGatedLinearAttention(d_model=16, n_heads=4, chunk_size=4).eval()
    x = torch.randn(2, 9, 16)
    valid_mask = torch.ones((2, 9), dtype=torch.bool)
    valid_mask[1, -2:] = False

    out_chunk = layer(x, valid_mask=valid_mask)
    out_rec = layer.forward_recurrent(x, valid_mask=valid_mask)
    assert torch.allclose(out_chunk, out_rec, atol=1e-4)

    # Single-step recurrence matches unmasked chunked output.
    state = layer.init_static_state(2, device=x.device)
    step_outs = []
    for t in range(x.shape[1]):
        y_t, state = layer.forward_step(x[:, t : t + 1, :], state)
        step_outs.append(y_t)
    assert torch.allclose(torch.cat(step_outs, dim=1), layer(x), atol=1e-4)


def test_bidirectional_chunked_gla_matches_separate_branches() -> None:
    torch.manual_seed(11)
    fwd = gla.ChunkedGatedLinearAttention(d_model=16, n_heads=4, chunk_size=4).eval()
    bwd = gla.ChunkedGatedLinearAttention(d_model=16, n_heads=4, chunk_size=4).eval()
    x = torch.randn(2, 7, 16)
    mask = torch.ones((2, 7), dtype=torch.bool)
    mask[0, -1] = False

    yf, yb = gla.bidirectional_chunked_gla_forward(fwd, bwd, x, valid_mask=mask)
    assert torch.allclose(yf, fwd(x, valid_mask=mask), atol=1e-4)
    ref_b = torch.flip(
        bwd(torch.flip(x, dims=[1]), valid_mask=torch.flip(mask, dims=[1])), dims=[1]
    )
    assert torch.allclose(yb, ref_b, atol=1e-4)


def test_chunked_gla_rejects_indivisible_heads() -> None:
    with pytest.raises(ValueError, match="divisible"):
        gla.ChunkedGatedLinearAttention(d_model=10, n_heads=4)
