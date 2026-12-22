from __future__ import annotations

from unittest import mock

import librosa
import numpy as np
import pytest
import torch

from stepcovnet import runtime
from stepcovnet.beat_tracking import beat_grid
from stepcovnet.beat_tracking.beat_this import model as beat_this_model
from stepcovnet.beat_tracking.regularize import backends
from stepcovnet.core import audio_cache


def test_beat_this_available_returns_true() -> None:
    assert backends.beat_this_available() is True


def test_estimate_beats_beat_this_phase1_cache_branches() -> None:
    sr = beat_this_model.BEAT_THIS_SR
    beat_logits = torch.full((100,), -2.0)
    beat_logits[10] = 4.0
    beat_logits[35] = 4.0
    beat_logits[60] = 4.0
    db_logits = torch.full((100,), -2.0)
    db_logits[10] = 4.0

    with (
        mock.patch.object(
            runtime,
            "load_mono_audio_cached",
            return_value=(np.zeros(sr * 2, dtype=np.float32), sr),
            autospec=True,
        ),
        mock.patch.object(
            beat_this_model,
            "predict_logits_from_waveform",
            return_value=(beat_logits, db_logits),
            autospec=True,
        ),
        audio_cache.song_phase1_cache_scope(),
    ):
        grid_def = backends.estimate_beats_beat_this(
            "song.wav", device="cpu", checkpoint_path=beat_this_model.DEFAULT_CHECKPOINT
        )
        assert grid_def.tracker == beat_grid.TRACKER_BEAT_THIS
        cache = audio_cache.get_active_phase1_audio_cache()
        assert cache is not None and "song.wav" in cache["beat_this_act"]

        grid_custom = backends.estimate_beats_beat_this(
            "other.wav", device="cpu", checkpoint_path="custom.ckpt"
        )
        assert grid_custom.n_beats >= 2
        assert "other.wav" not in cache["beat_this_act"]


def test_estimate_beats_librosa_raises_when_too_few_beats() -> None:
    with (
        mock.patch.object(
            beat_grid,
            "load_mono_audio_cached",
            return_value=(np.zeros(2205, dtype=np.float32), 22050),
            autospec=True,
        ),
        mock.patch.object(
            librosa.beat,
            "beat_track",
            return_value=(0.0, np.zeros(0, dtype=np.float64)),
            autospec=True,
        ),
        pytest.raises(ValueError, match="librosa"),
    ):
        backends.estimate_beats_librosa("silent.wav")
