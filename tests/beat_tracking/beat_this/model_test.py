from __future__ import annotations

import pathlib
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet.beat_tracking.beat_this import model as beat_this_model


def test_public_all_exports_only() -> None:
    """``beat_this_model.__all__`` exports strictly public symbols."""
    assert beat_this_model.__all__
    assert all(not s.startswith("_") for s in beat_this_model.__all__)
    for sym in beat_this_model.__all__:
        assert hasattr(beat_this_model, sym), sym


def test_clean_state_dict_checkpoint_roundtrip_and_prediction(
    tmp_path: pathlib.Path,
) -> None:
    """Test ``clean_state_dict``, local checkpoint loading, and waveform prediction."""
    cleaned = beat_this_model.clean_state_dict(
        {"model._orig_mod.frontend.linear.weight": torch.zeros(1)}
    )
    assert "frontend.linear.weight" in cleaned

    hparams = {
        "spect_dim": 128,
        "transformer_dim": 16,
        "ff_mult": 2,
        "n_layers": 1,
        "head_dim": 8,
        "stem_dim": 8,
        "sum_head": True,
        "partial_transformers": False,
    }
    tiny = beat_this_model.BeatThis(**hparams).eval()
    ckpt_path = tmp_path / "tiny_beat.ckpt"
    torch.save(
        {"state_dict": tiny.state_dict(), "hyper_parameters": hparams},
        ckpt_path,
    )

    beat_this_model.load_cached_bundle.cache_clear()
    try:
        loaded = beat_this_model.load_beat_this_model(str(ckpt_path), device="cpu")
        assert isinstance(loaded, beat_this_model.BeatThis)
        wav = np.zeros((beat_this_model.BEAT_THIS_SR // 2,), dtype=np.float32)
        probs = beat_this_model.predict_frame_activations_from_waveform(
            wav,
            beat_this_model.BEAT_THIS_SR,
            checkpoint_path=str(ckpt_path),
            device="cpu",
        )
        assert probs.ndim == 2 and probs.shape[1] == 2
    finally:
        beat_this_model.load_cached_bundle.cache_clear()

    with (
        mock.patch(
            "torch.hub.load_state_dict_from_url",
            side_effect=OSError("offline"),
            autospec=True,
        ),
        pytest.raises(beat_this_model.BeatThisCheckpointError),
    ):
        beat_this_model.load_checkpoint("missing_ckpt", device="cpu")
