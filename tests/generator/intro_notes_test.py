from __future__ import annotations

from unittest import mock

import numpy as np
import pytest

from stepcovnet import beat_tracking, generator
from stepcovnet.beat_tracking import onset_envelope
from stepcovnet.generator import intro_notes


def _make_grid(
    n_beats: int = 32, bpm: float = 80.0, offset: float = 0.04
) -> beat_tracking.BeatGrid:
    ibi = 60.0 / bpm
    beats = np.array([offset + i * ibi for i in range(n_beats)], dtype=np.float64)
    return beat_tracking.BeatGrid(
        beat_times=beats,
        downbeat_times=beats[::4],
        bpm=bpm,
        tracker="oracle",
    )


def _make_synth_intro_audio(
    grid: beat_tracking.BeatGrid,
    peak_beats: list[tuple[float, float]],
    *,
    silent_intro: bool = False,
) -> tuple[tuple[np.ndarray, np.ndarray, float], tuple[np.ndarray, np.ndarray]]:
    t_rms = np.linspace(0.0, 24.0, 2400)
    if silent_intro:
        rms = np.where(t_rms < 11.8, 0.005, 0.40).astype(np.float32)
    else:
        rms = np.where(t_rms < 11.8, 0.16, 0.40).astype(np.float32)

    t_env = np.linspace(0.0, 12.2, 1221, dtype=np.float64)
    oenv = np.full(t_env.shape, 0.2, dtype=np.float32)
    for beat, strength in peak_beats:
        t_pk = float(grid.beat_times[0]) + beat * (60.0 / grid.bpm)
        idx = int(np.argmin(np.abs(t_env - t_pk)))
        oenv[idx] = float(strength)
        if idx > 0:
            oenv[idx - 1] = max(float(oenv[idx - 1]), float(strength) * 0.4)
        if idx + 1 < oenv.size:
            oenv[idx + 1] = max(float(oenv[idx + 1]), float(strength) * 0.4)
    return (rms, t_rms, 0.40), (oenv, t_env)


def test_public_only_all_exports() -> None:
    expected = {
        "detect_intro_onset_times",
        "prepend_intro_onsets_to_pack",
    }
    assert expected.issubset(set(intro_notes.__all__))
    assert expected.issubset(set(generator.__all__))
    assert all(not sym.startswith("_") for sym in intro_notes.__all__)


def test_noop_for_short_or_silent_intros() -> None:
    grid = _make_grid()
    rms_loud, oenv = _make_synth_intro_audio(grid, [(0.0, 10.0), (1.0, 9.0)])

    # First Stage-1 onset at beat 4 < min_empty_beats (6.0) -> empty
    short_existing = np.array([float(grid.beat_times[4])], dtype=np.float64)
    t_short, hs_short, sp_short = intro_notes.detect_intro_onset_times(
        "song.wav",
        beat_grid=grid,
        difficulty="Challenge",
        existing_onset_times=short_existing,
        rms_env=rms_loud,
        onset_env=oenv,
    )
    assert t_short.size == 0
    assert hs_short.size == 0
    assert sp_short.size == 0

    # First onset at beat 16, but audio RMS in intro is -38 dB -> empty
    rms_silent, oenv_silent = _make_synth_intro_audio(
        grid, [(0.0, 10.0), (4.0, 9.0)], silent_intro=True
    )
    drop_existing = np.array([float(grid.beat_times[16])], dtype=np.float64)
    t_sil, _, _ = intro_notes.detect_intro_onset_times(
        "song.wav",
        beat_grid=grid,
        difficulty="Challenge",
        existing_onset_times=drop_existing,
        rms_env=rms_silent,
        onset_env=oenv_silent,
    )
    assert t_sil.size == 0


def test_detects_rhythmic_and_sustained_intro_notes_across_difficulties() -> None:
    grid = _make_grid()
    # Bar 0: rhythmic motif (0.0, 0.5, 1.0, 2.5, 2.75); Bar 1..2: held notes (4.0, 8.0)
    peaks = [
        (0.0, 11.0),
        (0.5, 9.5),
        (1.0, 10.0),
        (2.5, 9.0),
        (2.75, 6.0),
        (4.0, 12.0),
        (8.0, 12.0),
    ]
    rms_env, oenv = _make_synth_intro_audio(grid, peaks)
    existing = np.array([float(grid.beat_times[16])], dtype=np.float64)

    t_beg, _, _ = intro_notes.detect_intro_onset_times(
        "song.wav",
        beat_grid=grid,
        difficulty="Beginner",
        existing_onset_times=existing,
        rms_env=rms_env,
        onset_env=oenv,
    )
    t_chal, hs_chal, sp_chal = intro_notes.detect_intro_onset_times(
        "song.wav",
        beat_grid=grid,
        difficulty="Challenge",
        existing_onset_times=existing,
        rms_env=rms_env,
        onset_env=oenv,
    )
    assert 0 < t_beg.size < t_chal.size
    assert t_chal.size == 7
    assert np.all(t_chal < existing[0])
    assert np.all(sp_chal == pytest.approx(0.90))
    # Rapid 0.5-beat taps at start stay low hold prob; sustained gaps (>=1.5b) get 0.65
    assert hs_chal[0] == pytest.approx(0.05)
    assert hs_chal[-1] == pytest.approx(0.65)
    assert hs_chal[-2] == pytest.approx(0.65)


def test_prepend_intro_onsets_to_pack_keeps_all_arrays_aligned() -> None:
    grid = _make_grid()
    peaks = [(0.0, 10.0), (1.0, 9.0), (4.0, 11.0)]
    rms_env, oenv = _make_synth_intro_audio(grid, peaks)

    base_onsets = np.array([grid.beat_times[16], grid.beat_times[17]], dtype=np.float64)
    onsets_by_diff = {"Beginner": base_onsets.copy(), "Challenge": base_onsets.copy()}
    hold_probs = {
        "Beginner": np.array([0.1, 0.2], dtype=np.float32),
        "Challenge": np.array([0.3, 0.4], dtype=np.float32),
    }
    hold_end_probs = {
        "Beginner": np.array([0.5, 0.6], dtype=np.float32),
        "Challenge": np.array([0.7, 0.8], dtype=np.float32),
    }
    slot_probs = {
        "Beginner": np.array([0.95, 0.96], dtype=np.float32),
        "Challenge": np.array([0.97, 0.98], dtype=np.float32),
    }

    with (
        mock.patch.object(
            onset_envelope,
            "load_audio_rms_envelope",
            return_value=rms_env,
            autospec=True,
        ),
        mock.patch.object(
            intro_notes, "_load_intro_onset_envelope", return_value=oenv, autospec=True
        ),
    ):
        intro_notes.prepend_intro_onsets_to_pack(
            "song.wav",
            beat_grid=grid,
            onsets_by_diff=onsets_by_diff,
            hold_probs_by_diff=hold_probs,
            hold_end_probs_by_diff=hold_end_probs,
            slot_probs_by_diff=slot_probs,
        )

    for diff in ("Beginner", "Challenge"):
        n_tot = onsets_by_diff[diff].size
        assert n_tot > 2
        assert np.all(np.diff(onsets_by_diff[diff]) > 0.0)
        assert hold_probs[diff].size == n_tot
        assert hold_end_probs[diff].size == n_tot
        assert slot_probs[diff].size == n_tot
