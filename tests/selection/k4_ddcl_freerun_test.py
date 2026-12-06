"""Public-API tests for ``stepcovnet.selection.k4_ddcl_freerun``."""

from __future__ import annotations

import torch

from stepcovnet.selection import constants, k4_ddcl_freerun, k4_ddcl_model


def test_public_all_exports_only() -> None:
    """``k4_ddcl_freerun.__all__`` exports strictly public symbols."""
    assert k4_ddcl_freerun.__all__
    assert all(not s.startswith("_") for s in k4_ddcl_freerun.__all__)
    for sym in k4_ddcl_freerun.__all__:
        assert hasattr(k4_ddcl_freerun, sym), sym


def test_init_slice_and_forward_step_parity() -> None:
    """Incremental ``k4_ddcl_freerun`` matches trailing-step full forward logits."""
    torch.manual_seed(1)
    mdl = k4_ddcl_model.K4StreamDdclSelectionModel(
        aux_dim=8,
        audio_feature_type=constants.AUDIO_TYPE_NONE,
        lstm_units=32,
        lstm_layers=1,
        lstm_dropout=0.0,
        fc_dims=(32, 32),
        fc_dropout=0.0,
        ddcl_attn_layers=1,
        ddcl_attn_heads=4,
    ).eval()
    bsz, steps = 2, 4
    prev_toks = torch.full((bsz, steps), constants.START_TOKEN_ID, dtype=torch.long)
    aux = torch.randn(bsz, steps, 8)
    full_logits = mdl(prev_toks, aux, target_steps=steps)["logits"]

    cache = k4_ddcl_freerun.init_k4_ddcl_freerun_cache(
        mdl,
        bsz,
        max_cache_len=steps,
        max_steps=steps,
        static_cache=True,
        prefill_blank_prefix=False,
    )
    sliced = k4_ddcl_freerun.slice_k4_ddcl_freerun_cache(cache, 1)
    assert sliced["lstm_hidden"][0].shape[1] == 4

    step_logits = []
    for t in range(steps):
        out_t, cache = k4_ddcl_freerun.forward_k4_ddcl_step(
            mdl, prev_toks[:, t], aux[:, t], cache, step_idx=t
        )
        step_logits.append(out_t["logits"])
    assert torch.allclose(
        full_logits, torch.stack(step_logits, dim=1), atol=1e-5, rtol=1e-5
    )
