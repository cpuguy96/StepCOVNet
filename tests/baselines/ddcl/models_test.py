from __future__ import annotations

import pytest
import torch

from stepcovnet.baselines.ddcl import models
from stepcovnet.slot48 import constants


def test_canonical_ddcl_convlstm_forward() -> None:
    memlen = 1
    seq = memlen + 1
    model = models.build_convlstm_placement_model(
        memlen=memlen,
        n_frames=12,
        lstm_units=8,
        dropout_rate=0.0,
        dense_sizes=(16,),
    )
    model.eval()
    inputs = {
        "audio_fwd": torch.randn(2, seq, 12, constants.N_MELS, constants.N_CHANNELS),
        "audio_bwd": torch.randn(2, seq, 12, constants.N_MELS, constants.N_CHANNELS),
        "stream_fwd": torch.randn(2, seq, constants.STREAM_DIM),
        "stream_bwd": torch.randn(2, seq, constants.STREAM_DIM),
    }
    with torch.no_grad():
        out = model(inputs)
    assert tuple(out.shape) == (2, constants.N_SLOTS)
    assert bool((out >= 0.0).all() and (out <= 1.0).all())


def test_canonical_ddcl_mert_forward() -> None:
    memlen = 1
    seq = memlen + 1
    model = models.build_mert_placement_model(
        memlen=memlen,
        n_frames=8,
        feature_dim=32,
        proj_dim=16,
        conv_filters=16,
        lstm_units=8,
        dropout_rate=0.0,
        dense_sizes=(16,),
    )
    model.eval()
    inputs = {
        "audio_fwd": torch.randn(2, seq, 8, 32),
        "audio_bwd": torch.randn(2, seq, 8, 32),
        "stream_fwd": torch.randn(2, seq, constants.STREAM_DIM),
        "stream_bwd": torch.randn(2, seq, constants.STREAM_DIM),
    }
    with torch.no_grad():
        out = model(inputs)
    assert tuple(out.shape) == (2, constants.N_SLOTS)
    assert bool((out >= 0.0).all() and (out <= 1.0).all())


def test_ddcl_model_validation_and_single_frame_mert() -> None:
    with pytest.raises(ValueError):
        models.build_convlstm_placement_model(memlen=-1)
    with pytest.raises(ValueError):
        models.build_convlstm_placement_model(n_frames=8)
    with pytest.raises(ValueError):
        models.build_convlstm_placement_model(lstm_units=0)

    with pytest.raises(ValueError):
        models.build_mert_placement_model(memlen=-1)
    with pytest.raises(ValueError):
        models.build_mert_placement_model(n_frames=0)
    with pytest.raises(ValueError):
        models.build_mert_placement_model(feature_dim=0)
    with pytest.raises(ValueError):
        models.build_mert_placement_model(proj_dim=0)
    with pytest.raises(ValueError):
        models.build_mert_placement_model(conv_filters=0)
    with pytest.raises(ValueError):
        models.build_mert_placement_model(noise_std=-0.1)
    with pytest.raises(ValueError):
        models.build_mert_placement_model(lstm_units=0)

    model = models.build_mert_placement_model(
        memlen=1,
        n_frames=1,
        feature_dim=8,
        proj_dim=4,
        conv_filters=4,
        lstm_units=4,
        dropout_rate=0.0,
        dense_sizes=(4,),
    )
    assert model.mert_pool is None
    model.eval()
    inputs = {
        "audio_fwd": torch.randn(1, 2, 1, 8),
        "audio_bwd": torch.randn(1, 2, 1, 8),
        "stream_fwd": torch.randn(1, 2, constants.STREAM_DIM),
        "stream_bwd": torch.randn(1, 2, constants.STREAM_DIM),
    }
    with torch.no_grad():
        out = model(inputs)
    assert tuple(out.shape) == (1, constants.N_SLOTS)
