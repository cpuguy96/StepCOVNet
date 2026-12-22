from __future__ import annotations

import torch

from stepcovnet.stage2 import constants
from stepcovnet.stage2.models.families import k4_itgpt_freerun, k4_itgpt_model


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


def test_k4_itgpt_freerun_heads_no_align_no_cross_and_no_layers() -> None:
    """Cover valid_mask fallback, unfactored input, hold/roll heads, empty inv_freq, no layers."""
    torch.manual_seed(3)
    mdl_heads = k4_itgpt_model.K4StreamItgptSelectionModel(
        aux_dim=6,
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        context_len=8,
        audio_radius=2,
        d_model=16,
        n_heads=2,
        stream_heads=4,
        n_audio_layers=1,
        n_pre_cross_layers=1,
        n_cross_layers=0,
        n_post_cross_layers=0,
        cnn_hidden=8,
        dropout=0.0,
        audio_dropout=0.0,
        use_rvq=False,
        use_aligned_audio_fusion=False,
        use_factored_step_input=False,
        mert_dim=8,
        use_hold_duration_head=True,
        use_roll_head=True,
    ).eval()
    aux = torch.randn(1, 3, 6)
    vm = torch.tensor([[True, True, False]])
    cache = k4_itgpt_freerun.init_k4_itgpt_freerun_cache(
        mdl_heads,
        aux,
        step_audio=torch.randn(1, 3, 5, 8),
        valid_mask=vm,
        max_steps=3,
    )
    out_t, _ = k4_itgpt_freerun.forward_k4_itgpt_step(
        mdl_heads,
        torch.full((1, 1), constants.START_TOKEN_ID, dtype=torch.long),
        aux[:, 0:1],
        cache,
        step_idx=0,
    )
    assert "hold_dur_logits" in out_t
    assert "roll_logits" in out_t

    # valid_mask fallback inside init_k4_itgpt_freerun_cache when n_cross_layers > 0.
    mdl_cross = k4_itgpt_model.K4StreamItgptSelectionModel(
        aux_dim=6,
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        context_len=8,
        audio_radius=2,
        d_model=16,
        n_heads=2,
        stream_heads=2,
        n_audio_layers=1,
        n_pre_cross_layers=0,
        n_cross_layers=1,
        n_post_cross_layers=0,
        cnn_hidden=8,
        dropout=0.0,
        audio_dropout=0.0,
        use_rvq=False,
        mert_dim=8,
    ).eval()
    cache_c = k4_itgpt_freerun.init_k4_itgpt_freerun_cache(
        mdl_cross,
        aux,
        step_audio=torch.randn(1, 3, 5, 8),
        valid_mask=vm,
        max_steps=3,
    )
    assert cache_c["mem_mask_streams"] is not None

    # No self-attention layers at all (ref_blk is None).
    mdl_empty = k4_itgpt_model.K4StreamItgptSelectionModel(
        aux_dim=6,
        audio_feature_type=constants.AUDIO_TYPE_NONE,
        context_len=8,
        d_model=16,
        n_heads=2,
        stream_heads=2,
        n_pre_cross_layers=0,
        n_cross_layers=0,
        n_post_cross_layers=0,
        dropout=0.0,
    ).eval()
    cache_e = k4_itgpt_freerun.init_k4_itgpt_freerun_cache(mdl_empty, aux, max_steps=3)
    out_e, _ = k4_itgpt_freerun.forward_k4_itgpt_step(
        mdl_empty,
        torch.full((1, 1), constants.START_TOKEN_ID, dtype=torch.long),
        aux[:, 0:1],
        cache_e,
        step_idx=0,
    )
    assert out_e["logits"].shape == (1, 1, constants.N_ARROW_CLASSES)
