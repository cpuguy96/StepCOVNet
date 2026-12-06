"""Public-API tests for ``stepcovnet.selection.k4_itgpt_freerun``."""

from __future__ import annotations

import torch

from stepcovnet.selection import constants, k4_itgpt_freerun, k4_itgpt_model


def test_public_all_exports_only() -> None:
    """``k4_itgpt_freerun.__all__`` exports public symbols only."""
    assert k4_itgpt_freerun.__all__
    assert all(not s.startswith("_") for s in k4_itgpt_freerun.__all__)
    for sym in k4_itgpt_freerun.__all__:
        assert hasattr(k4_itgpt_freerun, sym), sym


def test_freerun_cache_init_slice_and_step_parity() -> None:
    """Verify ``init_k4_itgpt_freerun_cache``, slicing, and ``forward_k4_itgpt_step``."""
    torch.manual_seed(2)
    mdl = k4_itgpt_model.K4StreamItgptSelectionModel(
        aux_dim=8,
        audio_feature_type=constants.AUDIO_TYPE_NONE,
        context_len=8,
        d_model=32,
        n_heads=4,
        stream_heads=2,
        n_pre_cross_layers=1,
        n_cross_layers=0,
        n_post_cross_layers=1,
        dropout=0.0,
    ).eval()
    bsz, steps = 2, 4
    prev_tokens = torch.full((bsz, steps), constants.START_TOKEN_ID, dtype=torch.long)
    aux = torch.randn(bsz, steps, 8)
    full_logits = mdl(prev_tokens, aux)["logits"]

    cache = k4_itgpt_freerun.init_k4_itgpt_freerun_cache(
        mdl, aux, max_steps=steps, static_cache=True
    )
    sliced = k4_itgpt_freerun.slice_k4_itgpt_freerun_cache(mdl, cache, 1)
    assert sliced["pre_states"][0]["k"].shape[0] == 4

    step_logits = []
    for t in range(steps):
        out_t, cache = k4_itgpt_freerun.forward_k4_itgpt_step(
            mdl, prev_tokens[:, t : t + 1], aux[:, t : t + 1], cache, step_idx=t
        )
        step_logits.append(out_t["logits"])
    cat_logits = torch.cat(step_logits, dim=1)
    assert torch.allclose(full_logits, cat_logits, atol=1e-5, rtol=1e-5)
