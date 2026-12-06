"""Public-API tests for ``stepcovnet.selection.k4_itgpt_model``."""

from __future__ import annotations

import pytest
import torch

from stepcovnet.selection import constants, k4_itgpt_model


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
