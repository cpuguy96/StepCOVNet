from __future__ import annotations

import warnings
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


def test_estimate_beats_fallback_grid_branches() -> None:
    sr = 22050
    # Too-short audio raises ValueError.
    with (
        mock.patch.object(
            beat_grid,
            "load_mono_audio_cached",
            return_value=(np.zeros(100, dtype=np.float32), sr),
            autospec=True,
        ),
        pytest.raises(ValueError, match="too short"),
    ):
        backends.estimate_beats_fallback_grid("tiny.wav")

    # Explicit valid fallback_bpm + audible onset peak anchors first beat > 0.
    t = np.arange(sr * 6, dtype=np.float32) / sr
    y_onset = np.zeros_like(t)
    y_onset[sr * 2 :] = 0.8 * np.sin(2.0 * np.pi * 440.0 * t[sr * 2 :])
    with mock.patch.object(
        beat_grid,
        "load_mono_audio_cached",
        return_value=(y_onset, sr),
        autospec=True,
    ):
        g_manual = backends.estimate_beats_fallback_grid(
            "manual.wav", fallback_bpm=135.0
        )
    assert g_manual.tracker == beat_grid.TRACKER_FALLBACK
    assert np.isclose(g_manual.bpm, 135.0)
    assert g_manual.beat_times[0] > 0.5
    assert g_manual.n_beats >= 8
    assert g_manual.downbeat_times.size >= 2

    # Out-of-range / NaN / inf / negative fallback_bpm & unmocked silent audio yield 120.0 BPM.
    silent = np.zeros(sr * 2, dtype=np.float32)
    with mock.patch.object(
        beat_grid,
        "load_mono_audio_cached",
        return_value=(silent, sr),
        autospec=True,
    ):
        for bad_bpm in (999.0, -10.0, float("nan"), float("inf"), None):
            g_oob = backends.estimate_beats_fallback_grid(
                "silent.wav", fallback_bpm=bad_bpm
            )
            assert np.isclose(g_oob.bpm, backends.DEFAULT_FALLBACK_BPM)
            assert np.isclose(g_oob.beat_times[0], 0.0)

    # Exact 0.25s boundary succeeds with >= 2 beats.
    exact_min = np.zeros(int(sr * 0.25) + 1, dtype=np.float32)
    with mock.patch.object(
        beat_grid,
        "load_mono_audio_cached",
        return_value=(exact_min, sr),
        autospec=True,
    ):
        g_min = backends.estimate_beats_fallback_grid("min.wav")
    assert g_min.n_beats >= 2

    # Auto tempo estimation via librosa.feature.tempo (valid, out-of-range, and error)
    # plus empty onset_env, late onset past duration-ibi, and onset_strength error.
    with (
        mock.patch.object(
            beat_grid,
            "load_mono_audio_cached",
            return_value=(silent, sr),
            autospec=True,
        ),
        mock.patch.object(
            librosa.onset,
            "onset_strength",
            return_value=np.array([0.0, 1.0, 0.0], dtype=np.float64),
            autospec=True,
        ),
        mock.patch.object(
            librosa.feature,
            "tempo",
            return_value=np.array([112.0]),
            autospec=True,
        ),
    ):
        g_auto = backends.estimate_beats_fallback_grid("auto.wav")
    assert np.isclose(g_auto.bpm, 112.0)

    with (
        mock.patch.object(
            beat_grid,
            "load_mono_audio_cached",
            return_value=(silent, sr),
            autospec=True,
        ),
        mock.patch.object(
            librosa.onset,
            "onset_strength",
            return_value=np.zeros(0, dtype=np.float64),
            autospec=True,
        ),
    ):
        g_empty_env = backends.estimate_beats_fallback_grid("empty_env.wav")
    assert np.isclose(g_empty_env.bpm, backends.DEFAULT_FALLBACK_BPM)
    assert np.isclose(g_empty_env.beat_times[0], 0.0)

    with (
        mock.patch.object(
            beat_grid,
            "load_mono_audio_cached",
            return_value=(silent, sr),
            autospec=True,
        ),
        mock.patch.object(
            librosa.feature,
            "tempo",
            return_value=np.array([500.0]),
            autospec=True,
        ),
        mock.patch.object(
            librosa.onset,
            "onset_strength",
            return_value=np.array([0.0, 0.0, 1.0], dtype=np.float64),
            autospec=True,
        ),
        mock.patch.object(
            librosa,
            "frames_to_time",
            return_value=1.9,
            autospec=True,
        ),
    ):
        g_late = backends.estimate_beats_fallback_grid("late.wav")
    assert np.isclose(g_late.bpm, backends.DEFAULT_FALLBACK_BPM)
    assert np.isclose(g_late.beat_times[0], 0.0)

    with (
        mock.patch.object(
            beat_grid,
            "load_mono_audio_cached",
            return_value=(silent, sr),
            autospec=True,
        ),
        mock.patch.object(
            librosa.onset,
            "onset_strength",
            return_value=np.array([0.0, 1.0], dtype=np.float64),
            autospec=True,
        ),
        mock.patch.object(
            librosa.feature,
            "tempo",
            side_effect=RuntimeError("tempo failed"),
            autospec=True,
        ),
    ):
        g_tempo_err = backends.estimate_beats_fallback_grid("tempo_err.wav")
    assert np.isclose(g_tempo_err.bpm, backends.DEFAULT_FALLBACK_BPM)

    with (
        mock.patch.object(
            beat_grid,
            "load_mono_audio_cached",
            return_value=(silent, sr),
            autospec=True,
        ),
        mock.patch.object(
            librosa.onset,
            "onset_strength",
            side_effect=RuntimeError("onset failed"),
            autospec=True,
        ),
    ):
        g_err = backends.estimate_beats_fallback_grid("err.wav")
    assert np.isclose(g_err.bpm, backends.DEFAULT_FALLBACK_BPM)
    assert np.isclose(g_err.beat_times[0], 0.0)


def test_predict_logits_fp16_nonfinite_retries_in_fp32() -> None:
    nan_logits = (torch.full((10,), float("nan")), torch.zeros(10))
    ok_logits = (torch.full((10,), 2.0), torch.full((10,), -1.0))
    fake_model = torch.nn.Identity()
    autocast_states: list[bool] = []

    def _recording_split(
        *_args: object, **_kwargs: object
    ) -> tuple[torch.Tensor, torch.Tensor]:
        autocast_states.append(bool(torch.is_autocast_enabled("cpu")))
        return nan_logits if len(autocast_states) == 1 else ok_logits

    with (
        mock.patch.object(
            beat_this_model,
            "load_cached_bundle",
            return_value=(fake_model, lambda _wav: torch.zeros((10, 128))),
            autospec=True,
        ),
        mock.patch.object(
            beat_this_model,
            "split_predict_aggregate",
            side_effect=_recording_split,
            autospec=True,
        ),
        warnings.catch_warnings(record=True) as caught,
        # Nested outer autocast must be explicitly disabled on the float32 retry.
        torch.autocast(device_type="cpu", enabled=True),
    ):
        warnings.simplefilter("always")
        b_out, db_out = beat_this_model.predict_logits_from_waveform(
            np.zeros(2205, dtype=np.float32),
            sr=beat_this_model.BEAT_THIS_SR,
            device="cpu",
            float16=True,
        )
    assert autocast_states == [True, False]
    assert torch.isfinite(b_out).all()
    assert torch.isfinite(db_out).all()
    assert any(
        w.category is RuntimeWarning and "non-finite" in str(w.message) for w in caught
    )

    # Non-finite input spectrogram skips redundant fp32 retry.
    with (
        mock.patch.object(
            beat_this_model,
            "load_cached_bundle",
            return_value=(fake_model, lambda _wav: torch.full((10, 128), float("nan"))),
            autospec=True,
        ),
        mock.patch.object(
            beat_this_model,
            "split_predict_aggregate",
            return_value=nan_logits,
            autospec=True,
        ) as m_no_retry,
    ):
        b_nan, _ = beat_this_model.predict_logits_from_waveform(
            np.zeros(2205, dtype=np.float32),
            sr=beat_this_model.BEAT_THIS_SR,
            device="cpu",
            float16=True,
        )
    assert m_no_retry.call_count == 1
    assert not torch.isfinite(b_nan).all()


def test_estimate_beats_auto_falls_back_on_value_error_and_librosa_failure() -> None:
    from stepcovnet.beat_tracking import lattice
    from stepcovnet.beat_tracking.regularize import grid as reg_grid

    lib_grid = beat_grid.BeatGrid(
        beat_times=np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64),
        downbeat_times=np.zeros(0, dtype=np.float64),
        bpm=120.0,
        tracker=beat_grid.TRACKER_LIBROSA,
    )
    with (
        mock.patch.object(
            backends,
            "estimate_beats_beat_this",
            side_effect=ValueError("beat_this detected fewer than 2 beats (got 0)."),
            autospec=True,
        ),
        mock.patch.object(
            backends,
            "estimate_beats_librosa",
            return_value=lib_grid,
            autospec=True,
        ),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always")
        out = reg_grid.estimate_beats(
            "soft.mp3", tracker=beat_grid.TRACKER_AUTO, regularize_tempo=False
        )
        # Explicit tracker="beat_this" must NOT fall back.
        with pytest.raises(ValueError, match="fewer than 2 beats"):
            reg_grid.estimate_beats("soft.mp3", tracker=beat_grid.TRACKER_BEAT_THIS)
    assert out.tracker == beat_grid.TRACKER_LIBROSA
    assert any(
        w.category is RuntimeWarning
        and "could not track enough beats" in str(w.message)
        for w in caught
    )

    fb_grid = beat_grid.BeatGrid(
        beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=130.0,
        tracker=beat_grid.TRACKER_FALLBACK,
    )
    with (
        mock.patch.object(
            backends,
            "estimate_beats_beat_this",
            side_effect=ValueError("got 0"),
            autospec=True,
        ),
        mock.patch.object(
            backends,
            "estimate_beats_librosa",
            side_effect=librosa.util.exceptions.ParameterError("bad audio"),
            autospec=True,
        ),
        mock.patch.object(
            backends,
            "estimate_beats_fallback_grid",
            return_value=fb_grid,
            autospec=True,
        ) as m_fb,
        mock.patch.object(
            lattice,
            "snap_beats_to_onsets",
            autospec=True,
        ) as m_snap,
        warnings.catch_warnings(record=True) as caught_fb,
    ):
        warnings.simplefilter("always")
        out_fb = reg_grid.estimate_beats(
            "ambient.mp3",
            tracker=beat_grid.TRACKER_AUTO,
            regularize_tempo=True,
            snap_to_onsets=True,
            fallback_bpm=130.0,
        )
        # Explicit tracker="librosa" must NOT fall back.
        with pytest.raises(librosa.util.exceptions.ParameterError):
            reg_grid.estimate_beats("ambient.mp3", tracker=beat_grid.TRACKER_LIBROSA)
    assert out_fb.tracker == beat_grid.TRACKER_FALLBACK
    m_fb.assert_called_once_with("ambient.mp3", fallback_bpm=130.0)
    m_snap.assert_not_called()
    assert any(
        w.category is RuntimeWarning and "steady tempo beat grid" in str(w.message)
        for w in caught_fb
    )
