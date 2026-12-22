from __future__ import annotations

from unittest import mock

import librosa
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


def test_intro_notes_edge_and_loader_branches() -> None:
    grid = _make_grid()
    rms_env, oenv = _make_synth_intro_audio(grid, [(0.0, 10.0), (4.0, 10.0)])
    drop = np.array([float(grid.beat_times[16])], dtype=np.float64)

    # Empty existing onsets.
    assert (
        intro_notes.detect_intro_onset_times(
            "s.wav",
            beat_grid=grid,
            difficulty="Easy",
            existing_onset_times=np.zeros(0),
            rms_env=rms_env,
            onset_env=oenv,
        )[0].size
        == 0
    )
    # max_beat < 0.0 (margin larger than first_beat).
    assert (
        intro_notes.detect_intro_onset_times(
            "s.wav",
            beat_grid=grid,
            difficulty="Easy",
            existing_onset_times=drop,
            rms_env=rms_env,
            onset_env=oenv,
            margin_beats=50.0,
        )[0].size
        == 0
    )
    # rms_env loader returns None.
    with mock.patch.object(
        onset_envelope, "load_audio_rms_envelope", return_value=None, autospec=True
    ):
        assert (
            intro_notes.detect_intro_onset_times(
                "s.wav",
                beat_grid=grid,
                difficulty="Easy",
                existing_onset_times=drop,
            )[0].size
            == 0
        )
    # onset_env loader with empty audio and non-empty audio.
    with (
        mock.patch.object(
            librosa,
            "load",
            return_value=(np.zeros(0, dtype=np.float32), 22050),
            autospec=True,
        ),
        mock.patch.object(
            onset_envelope,
            "load_audio_rms_envelope",
            return_value=rms_env,
            autospec=True,
        ),
    ):
        assert (
            intro_notes.detect_intro_onset_times(
                "s.wav",
                beat_grid=grid,
                difficulty="Easy",
                existing_onset_times=drop,
            )[0].size
            == 0
        )
    # Non-empty librosa.load exercises onset_strength path.
    wav = np.zeros(22050 * 4, dtype=np.float32)
    wav[1000:1200] = 0.9
    with (
        mock.patch.object(librosa, "load", return_value=(wav, 22050), autospec=True),
        mock.patch.object(
            onset_envelope,
            "load_audio_rms_envelope",
            return_value=rms_env,
            autospec=True,
        ),
    ):
        t_ld, _, _ = intro_notes.detect_intro_onset_times(
            "s.wav",
            beat_grid=grid,
            difficulty="Easy",
            existing_onset_times=drop,
        )
        assert t_ld.ndim == 1

    # No frames inside [0, first_time_sec).
    assert (
        intro_notes.detect_intro_onset_times(
            "s.wav",
            beat_grid=grid,
            difficulty="Easy",
            existing_onset_times=drop,
            rms_env=rms_env,
            onset_env=(np.ones(10, dtype=np.float32), np.linspace(50.0, 60.0, 10)),
        )[0].size
        == 0
    )
    # Flat envelope -> no peaks.
    assert (
        intro_notes.detect_intro_onset_times(
            "s.wav",
            beat_grid=grid,
            difficulty="Easy",
            existing_onset_times=drop,
            rms_env=rms_env,
            onset_env=(np.full(50, 0.1, dtype=np.float32), np.linspace(0.0, 12.0, 50)),
        )[0].size
        == 0
    )
    # Peak outside [-0.15, max_beat] and snapped > max_beat (grid_step=1.0, max_beat=15.5).
    _, oenv_out = _make_synth_intro_audio(grid, [(15.6, 12.0), (16.5, 12.0)])
    assert (
        intro_notes.detect_intro_onset_times(
            "s.wav",
            beat_grid=grid,
            difficulty="Beginner",
            existing_onset_times=drop,
            rms_env=rms_env,
            onset_env=oenv_out,
        )[0].size
        == 0
    )
    # Peak at 15.49 with grid_step=1.0 snaps to 15.0; with max_beat=14.9 it skips.
    # For snapped > max_beat (180): peak at 15.55 with margin=0.0? No: b_raw=14.6
    # is <= max_beat=14.9 with margin=1.1, and rounds to 15.0 > 14.9!
    _, oenv_rnd = _make_synth_intro_audio(grid, [(14.6, 12.0)])
    assert (
        intro_notes.detect_intro_onset_times(
            "s.wav",
            beat_grid=grid,
            difficulty="Beginner",
            existing_onset_times=drop,
            rms_env=rms_env,
            onset_env=oenv_rnd,
            margin_beats=1.1,
        )[0].size
        == 0
    )
    # margin_beats=0.0 with peak just under first_beat snaps onto first_beat (183).
    _, oenv_snap = _make_synth_intro_audio(grid, [(15.9, 12.0)])
    assert (
        intro_notes.detect_intro_onset_times(
            "s.wav",
            beat_grid=grid,
            difficulty="Beginner",
            existing_onset_times=drop,
            rms_env=rms_env,
            onset_env=oenv_snap,
            margin_beats=0.0,
        )[0].size
        == 0
    )
    # Gap >= 1.5 beats where midpoint RMS is quiet keeps hold_start_prob=0.05 (234->230).
    t_r = np.linspace(0.0, 24.0, 2400)
    r_gap = np.where(t_r >= 12.0, 0.40, 0.005).astype(np.float32)
    r_gap = np.where((t_r >= 0.0) & (t_r <= 0.35), 0.20, r_gap)
    _, oenv_g = _make_synth_intro_audio(grid, [(0.0, 12.0)])
    _, hs_g, _ = intro_notes.detect_intro_onset_times(
        "s.wav",
        beat_grid=grid,
        difficulty="Challenge",
        existing_onset_times=drop,
        rms_env=(r_gap, t_r, 0.40),
        onset_env=oenv_g,
    )
    assert hs_g.size == 1 and hs_g[0] == pytest.approx(0.05)

    # Pack prepend: no eligible diffs, empty times, and jump_probs_by_diff aligned.
    empty_pack: dict[str, np.ndarray] = {"Easy": np.zeros(0, dtype=np.float64)}
    intro_notes.prepend_intro_onsets_to_pack(
        "s.wav", beat_grid=grid, onsets_by_diff=empty_pack
    )
    assert empty_pack["Easy"].size == 0

    pack_ok = {
        "Easy": drop.copy(),
        "Hard": np.zeros(0, dtype=np.float64),
        "Medium": np.array([float(grid.beat_times[1])], dtype=np.float64),
    }
    jump_probs = {"Easy": np.array([0.4], dtype=np.float32)}
    with (
        mock.patch.object(
            onset_envelope,
            "load_audio_rms_envelope",
            return_value=rms_env,
            autospec=True,
        ),
        mock.patch.object(librosa, "load", return_value=(wav, 22050), autospec=True),
    ):
        # n_intro == 0 skips update cleanly.
        intro_notes.prepend_intro_onsets_to_pack(
            "s.wav",
            beat_grid=grid,
            onsets_by_diff=pack_ok,
            jump_probs_by_diff=jump_probs,
            min_rel_db=100.0,
        )
    assert pack_ok["Easy"].size == 1

    # Non-zero n_intro updates jump_probs_by_diff.
    pack_j = {"Easy": drop.copy()}
    jp_j = {"Easy": np.array([0.4], dtype=np.float32)}
    with (
        mock.patch.object(
            onset_envelope,
            "load_audio_rms_envelope",
            return_value=rms_env,
            autospec=True,
        ),
        mock.patch.object(
            librosa,
            "load",
            return_value=(np.zeros(0, dtype=np.float32), 22050),
            autospec=True,
        ),
    ):
        # Verify loader path returns empty safely inside pack too.
        intro_notes.prepend_intro_onsets_to_pack(
            "s.wav", beat_grid=grid, onsets_by_diff=pack_j, jump_probs_by_diff=jp_j
        )
    with (
        mock.patch.object(
            onset_envelope,
            "load_audio_rms_envelope",
            return_value=rms_env,
            autospec=True,
        ),
        mock.patch.object(
            intro_notes,
            "detect_intro_onset_times",
            return_value=(
                np.array([0.04], dtype=np.float64),
                np.array([0.5], dtype=np.float32),
                np.array([0.9], dtype=np.float32),
            ),
            autospec=True,
        ),
        mock.patch.object(librosa, "load", return_value=(wav, 22050), autospec=True),
    ):
        intro_notes.prepend_intro_onsets_to_pack(
            "s.wav", beat_grid=grid, onsets_by_diff=pack_j, jump_probs_by_diff=jp_j
        )
    assert jp_j["Easy"].size == 2
