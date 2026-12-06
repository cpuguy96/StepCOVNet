"""Public-API tests for ``stepcovnet.selection.k4_ddcl_model``."""

from __future__ import annotations

import pytest
import torch

from stepcovnet.selection import constants, k4_ddcl_model


def test_public_all_exports_only() -> None:
    """``k4_ddcl_model.__all__`` exports strictly public symbols."""
    assert k4_ddcl_model.__all__
    assert all(not s.startswith("_") for s in k4_ddcl_model.__all__)
    for sym in k4_ddcl_model.__all__:
        assert hasattr(k4_ddcl_model, sym), sym


def test_k4_ddcl_model_validation_and_forward() -> None:
    """Construct ``K4StreamDdclSelectionModel``, check validation, and run forward."""
    with pytest.raises(ValueError, match="divisible by 4"):
        k4_ddcl_model.K4StreamDdclSelectionModel(
            aux_dim=6, audio_feature_type=constants.AUDIO_TYPE_NONE, lstm_units=14
        )

    mdl = k4_ddcl_model.K4StreamDdclSelectionModel(
        aux_dim=6,
        audio_feature_type=constants.AUDIO_TYPE_NONE,
        lstm_units=32,
        lstm_layers=1,
        lstm_dropout=0.0,
        fc_dims=(32, 32),
        fc_dropout=0.0,
    ).eval()
    assert mdl.supports_freerun_cache
    prev_toks = torch.full((1, 4), constants.START_TOKEN_ID, dtype=torch.long)
    aux = torch.zeros(1, 4, 6)
    out = mdl(prev_toks, aux)
    assert out["logits"].shape == (1, constants.N_ARROW_CLASSES)
