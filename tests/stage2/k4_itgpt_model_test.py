from __future__ import annotations

import pytest
import torch

from stepcovnet.stage2 import constants
from stepcovnet.stage2.models.families import k4_itgpt_model


def test_public_all_exports_only() -> None:
    """``k4_itgpt_model.__all__`` exports public symbols only."""
    assert k4_itgpt_model.__all__
    assert all(not s.startswith("_") for s in k4_itgpt_model.__all__)
    for sym in k4_itgpt_model.__all__:
        assert hasattr(k4_itgpt_model, sym), sym


def test_k4_itgpt_model_forward_and_validation() -> None:
    """Construct ``K4StreamItgptSelectionModel``, verify validation and forward."""
    with pytest.raises(ValueError, match="divisible by 4"):
        k4_itgpt_model.K4StreamItgptSelectionModel(
            aux_dim=6, audio_feature_type=constants.AUDIO_TYPE_NONE, d_model=14
        )

    mdl = k4_itgpt_model.K4StreamItgptSelectionModel(
        aux_dim=6,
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
    prev_toks = torch.full((1, 3), constants.START_TOKEN_ID, dtype=torch.long)
    aux = torch.zeros(1, 3, 6)
    out = mdl(prev_toks, aux)
    assert out["logits"].shape == (1, 3, constants.N_ARROW_CLASSES)

    # Empty sequence bypasses self-attention mask build.
    out_empty = mdl(
        torch.empty((1, 0), dtype=torch.long),
        torch.empty((1, 0, 6)),
    )
    assert out_empty["logits"].shape == (1, 0, constants.N_ARROW_CLASSES)

    # TPU path without valid_mask builds invalid-is-True causal mask.
    from unittest import mock

    with mock.patch.object(
        k4_itgpt_model.runtime, "is_tpu_device", return_value=True, autospec=True
    ):
        out_tpu = mdl(prev_toks, aux)
        assert out_tpu["logits"].shape == (1, 3, constants.N_ARROW_CLASSES)

    # Unfactored input + hold_dur_head + roll_head + audio without aligned fusion or cross layers.
    mdl_opt = k4_itgpt_model.K4StreamItgptSelectionModel(
        aux_dim=6,
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        context_len=8,
        audio_radius=2,
        d_model=16,
        n_heads=2,
        stream_heads=2,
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
    out_opt = mdl_opt(prev_toks, aux, step_audio=torch.randn(1, 3, 5, 8))
    assert "hold_dur_logits" in out_opt
    assert "roll_logits" in out_opt

    # Audio with cross layers and use_aligned_audio_fusion=False (no rel_pos_bias).
    mdl_cross_nr = k4_itgpt_model.K4StreamItgptSelectionModel(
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
        use_aligned_audio_fusion=False,
        mert_dim=8,
    ).eval()
    out_cnr = mdl_cross_nr(prev_toks, aux, step_audio=torch.randn(1, 3, 5, 8))
    assert out_cnr["logits"].shape == (1, 3, constants.N_ARROW_CLASSES)
