from __future__ import annotations

import pathlib
from unittest import mock

import librosa
import numpy as np
import pytest
import torch

from stepcovnet import beat_tracking
from stepcovnet.beat_tracking import beat_grid, lattice_halftime, stops
from stepcovnet.beat_tracking.beat_this import model as beat_this_model
from stepcovnet.beat_tracking.regularize import backends
from stepcovnet.beat_tracking.regularize import grid as reg_grid
from stepcovnet.stage1.inference import loaders


def _pulse_env(
    env_times: np.ndarray,
    pulses: list[tuple[np.ndarray, float]],
    *,
    sigma: float = 0.008,
) -> np.ndarray:
    env = np.zeros_like(env_times, dtype=np.float64)
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)
    for ts, amp in pulses:
        for t0 in ts:
            env += amp * np.exp(-((env_times - float(t0)) ** 2) * inv_2s2)
    return env


def test_sm_bpm_segments_filters_transient_spikes_and_preserves_multi_tempo() -> None:
    # 120 BPM steady (12 beats), 2-beat extreme spike (~300 BPM / 0.2s IBI), then 120 BPM (12 beats).
    seg1 = np.arange(12, dtype=np.float64) * 0.5
    spike = seg1[-1] + np.array([0.2, 0.4], dtype=np.float64)
    seg2 = spike[-1] + np.arange(1, 13, dtype=np.float64) * 0.5
    bt = np.concatenate([seg1, spike, seg2])
    g = beat_grid.BeatGrid(
        beat_times=bt,
        downbeat_times=np.zeros(0, dtype=np.float64),
        bpm=120.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    segs, _ = g.sm_bpm_segments(max_drift_sec=0.025)
    assert all(b <= 250.0 for _, b in segs)
    assert all(b >= 90.0 for _, b in segs)

    # Leading 2-beat extreme spike followed by steady 120 BPM plateau.
    lead_bt = np.concatenate(
        [np.array([0.0, 0.18, 0.36]), 0.36 + np.arange(1, 13) * 0.5]
    )
    g_lead = beat_grid.BeatGrid(
        beat_times=lead_bt,
        downbeat_times=np.zeros(0, dtype=np.float64),
        bpm=120.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    lead_segs, _ = g_lead.sm_bpm_segments(max_drift_sec=0.025)
    assert len(lead_segs) == 1
    assert np.isclose(lead_segs[0][1], 120.0, atol=1.0)

    # Genuine >= 4-beat multi-tempo transition (120 -> 180 BPM) is preserved.
    mt_bt = np.concatenate(
        [
            np.arange(10, dtype=np.float64) * 0.5,
            4.5 + np.arange(1, 11, dtype=np.float64) * (60.0 / 180.0),
        ]
    )
    g_mt = beat_grid.BeatGrid(
        beat_times=mt_bt,
        downbeat_times=np.zeros(0, dtype=np.float64),
        bpm=120.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    mt_segs, _ = g_mt.sm_bpm_segments(max_drift_sec=0.025)
    assert len(mt_segs) >= 2
    assert np.isclose(mt_segs[0][1], 120.0, atol=1.0)
    assert np.isclose(mt_segs[-1][1], 180.0, atol=1.0)

    # All-spike edge case & single-segment fallback inside internal helper.
    assert beat_grid._weighted_median_bpm([(0, 1, 120.0), (1, 1, 130.0)]) >= 120.0
    assert len(beat_grid._filter_transient_bpm_spikes([(0, 2, 300.0)])) == 1
    phases = g.beat_phase_for_times(np.array([0.0, 0.25, 0.5]))
    assert phases.shape == (3,)


def test_has_sustained_local_drift_and_regularize_preservation() -> None:
    assert not reg_grid.has_sustained_local_drift(np.array([0.05, 0.05]))
    assert not reg_grid.has_sustained_local_drift(
        np.array([0.05, -0.05, 0.05, -0.05, 0.01])
    )
    assert reg_grid.has_sustained_local_drift(
        np.array([0.0, 0.05, 0.06, 0.05, 0.07, 0.0])
    )
    assert reg_grid.has_sustained_local_drift(
        np.array([0.0, -0.05, -0.06, -0.05, -0.07, 0.0])
    )

    # 80-beat 120 BPM track with a 6-beat sustained +80 ms shift (92.5% inliers).
    # Global static lattice must NOT flatten the sustained local drift.
    bt = np.arange(80, dtype=np.float64) * 0.5
    bt[30:36] += 0.08
    g_drift = beat_grid.BeatGrid(
        beat_times=bt,
        downbeat_times=bt[::4],
        bpm=120.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    reg = reg_grid.regularize_beat_grid(
        g_drift, inlier_tol_sec=0.035, min_inlier_fraction=0.85
    )
    # Sustained drift beats are preserved (not flattened onto the 0.5s grid).
    assert np.max(np.abs(reg.beat_times[30:36] - bt[30:36])) < 0.05


def test_halftime_sixteenth_pulse_guard_blocks_95bpm_groove() -> None:
    # 95 BPM groove with strong uniform 16th-note pulse (quarter, 16th, 8th, 16th).
    ibi_95 = 60.0 / 95.0
    env_t = np.arange(0.0, 32.0, 0.005, dtype=np.float64)
    beats = 0.1 + np.arange(int(31.0 / ibi_95), dtype=np.float64) * ibi_95
    env_16th = _pulse_env(
        env_t,
        [
            (beats, 1.0),
            (beats[:-1] + 0.25 * ibi_95, 0.85),
            (beats[:-1] + 0.50 * ibi_95, 0.95),
            (beats[:-1] + 0.75 * ibi_95, 0.85),
        ],
    )
    assert not lattice_halftime.should_double_halftime_window(
        95.0, env_16th, env_t, [], None, None
    )

    # True halftime 95 BPM (strong 8th half-beat, quiet 16th quarter-beats) still doubles.
    env_half = _pulse_env(
        env_t,
        [
            (beats, 1.0),
            (beats[:-1] + 0.50 * ibi_95, 0.95),
        ],
    )
    assert lattice_halftime.should_double_halftime_window(
        95.0, env_half, env_t, [], None, None
    )

    # Below 85 BPM (e.g. 76 BPM), 16th guard does not suppress doubling.
    ibi_76 = 60.0 / 76.0
    beats_76 = 0.1 + np.arange(int(31.0 / ibi_76), dtype=np.float64) * ibi_76
    env_76 = _pulse_env(
        env_t,
        [
            (beats_76, 1.0),
            (beats_76[:-1] + 0.25 * ibi_76, 0.85),
            (beats_76[:-1] + 0.50 * ibi_76, 0.95),
            (beats_76[:-1] + 0.75 * ibi_76, 0.85),
        ],
    )
    assert lattice_halftime.should_double_halftime_window(
        76.0, env_76, env_t, [], None, None
    )
    # Short beat grid (< 16 beats) returns input unchanged.
    short_bt = np.arange(8, dtype=np.float64) * 0.5
    short_grid = beat_grid.BeatGrid(
        beat_times=short_bt,
        downbeat_times=np.zeros(0, dtype=np.float64),
        bpm=120.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    assert (
        lattice_halftime.maybe_double_halftime_from_onset_envelope(
            short_grid, env_half, env_t
        )
        is short_grid
    )


def test_octave_invariant_density_and_density_bpm_override() -> None:
    assert np.isclose(
        loaders.fold_bpm_to_octave(95.0, ref_bpm=140.0),
        loaders.fold_bpm_to_octave(190.0, ref_bpm=140.0),
    )
    assert np.isclose(
        loaders.fold_bpm_to_octave(280.0, ref_bpm=140.0),
        loaders.fold_bpm_to_octave(140.0, ref_bpm=140.0),
    )

    for dp in loaders.DEFAULT_DIFFICULTY_PACK:
        spb_95 = dp.resolve_target_density(95.0, octave_invariant=True)
        spb_190 = dp.resolve_target_density(190.0, octave_invariant=True)
        nps_95 = spb_95 * 95.0 / 60.0
        nps_190 = spb_190 * 190.0 / 60.0
        assert np.isclose(nps_95, nps_190, rtol=1e-6)

        # Explicit pre-doubling density_bpm preserves original physical NPS at 2x BPM
        # (subject to each preset's [min_density, max_density] clamp, e.g. Challenge 1.30).
        spb_orig = dp.resolve_target_density(95.0)
        spb_doubled = dp.resolve_target_density(190.0, density_bpm=95.0)
        expected = float(np.clip(spb_orig * 0.5, dp.min_density, dp.max_density))
        assert np.isclose(spb_doubled, expected, rtol=1e-6)


def test_detect_acoustic_stops_and_format_sm_stops() -> None:
    g = beat_grid.BeatGrid(
        beat_times=np.arange(20, dtype=np.float64) * 0.5,
        downbeat_times=np.arange(0, 20, 4, dtype=np.float64) * 0.5,
        bpm=120.0,
        tracker="oracle",
    )
    # Empty / mismatched / all-silent / all-active edge cases.
    assert stops.detect_acoustic_stops(np.zeros(2), np.zeros(2), g) == []
    assert stops.detect_acoustic_stops(np.ones(10), np.ones(8), g) == []
    assert stops.detect_acoustic_stops(np.zeros(20), np.arange(20) * 0.1, g) == []
    assert stops.detect_acoustic_stops(np.ones(20), np.arange(20) * 0.1, g) == []
    assert stops.format_sm_stops([]) == ""

    times = np.arange(0.0, 10.0, 0.05, dtype=np.float64)
    env = np.ones_like(times, dtype=np.float64)
    # Leading and trailing silences (must be ignored).
    env[times < 0.5] = 0.0
    env[times > 9.0] = 0.0
    # Valid 0.50s interior stop at t=3.00..3.50 (beat 6.0).
    env[(times >= 3.0) & (times <= 3.5)] = 0.0
    # Too-short pause (0.05s) ignored.
    env[(times >= 5.0) & (times <= 5.05)] = 0.0
    # Too-long pause (1.80s) ignored.
    env[(times >= 6.0) & (times <= 7.8)] = 0.0
    # Weak-flank pause ignored.
    env[(times >= 2.0) & (times <= 2.3)] = 0.0
    env[(times >= 1.5) & (times < 2.0)] = 0.2

    found = stops.detect_acoustic_stops(env, times, g)
    assert len(found) == 1
    assert np.isclose(found[0][0], 6.0, atol=0.25)
    assert 0.45 <= found[0][1] <= 0.55
    formatted = stops.format_sm_stops(found)
    assert formatted.startswith("6.000=")

    # Duplicate snapped beat deduplication and missing post/pre flank guard.
    # Both pauses sit within the same 1/4-beat window around t=0.50 (beat 1.0).
    t2 = np.array([0.0, 0.45, 0.48, 0.51, 0.53, 0.56, 0.59, 0.9], dtype=np.float64)
    e2 = np.array([1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0], dtype=np.float64)
    dup_stops = stops.detect_acoustic_stops(
        e2, t2, g, min_stop_sec=0.02, active_flank_sec=0.4
    )
    assert len(dup_stops) == 1
    assert (
        stops.detect_acoustic_stops(
            np.array([1.0, 0.0, 0.0, 1.0]),
            np.array([0.0, 1.0, 1.5, 3.0]),
            g,
            active_flank_sec=0.2,
        )
        == []
    )
    # Weak post-flank guard (pre-flank active, post-flank weak).
    env_wp = np.ones_like(times, dtype=np.float64)
    env_wp[(times >= 3.0) & (times <= 3.4)] = 0.0
    env_wp[(times > 3.4) & (times <= 3.9)] = 0.2
    assert stops.detect_acoustic_stops(env_wp, times, g) == []


def test_beat_grid_estimate_beats_and_jump_weight_norm_coverage(
    tmp_path: pathlib.Path,
) -> None:
    # beat_grid.py lines 145, 149, 151 validation branches.
    with pytest.raises(ValueError, match="at least 2 beats"):
        beat_grid.BeatGrid(np.array([0.0]), np.zeros(0), 120.0, "oracle")
    with pytest.raises(ValueError, match="strictly increasing"):
        beat_grid.BeatGrid(np.array([0.5, 0.5]), np.zeros(0), 120.0, "oracle")
    with pytest.raises(ValueError, match="positive finite"):
        beat_grid.BeatGrid(np.array([0.0, 0.5]), np.zeros(0), 0.0, "oracle")

    # regularize/grid.py lines 552, 559-573, 577->582.
    fake_grid = beat_grid.BeatGrid(
        beat_times=np.arange(16, dtype=np.float64) * 0.5,
        downbeat_times=np.arange(0, 16, 4, dtype=np.float64) * 0.5,
        bpm=120.0,
        tracker=beat_grid.TRACKER_LIBROSA,
    )
    with pytest.raises(ValueError, match="beat tracker must be one of"):
        reg_grid.estimate_beats("missing.ogg", tracker="bad")

    audio_f = tmp_path / "song.ogg"
    audio_f.write_bytes(b"OggS")
    with (
        mock.patch.object(
            backends, "beat_this_available", return_value=True, autospec=True
        ),
        mock.patch.object(
            backends, "estimate_beats_beat_this", return_value=fake_grid, autospec=True
        ),
        mock.patch.object(librosa, "get_duration", return_value=8.0, autospec=True),
    ):
        assert reg_grid.estimate_beats(str(audio_f), tracker="auto").bpm == 120.0

    with (
        mock.patch.object(
            backends, "beat_this_available", return_value=True, autospec=True
        ),
        mock.patch.object(
            backends,
            "estimate_beats_beat_this",
            side_effect=beat_this_model.BeatThisCheckpointError("offline"),
            autospec=True,
        ),
        mock.patch.object(
            backends, "estimate_beats_librosa", return_value=fake_grid, autospec=True
        ),
        pytest.warns(RuntimeWarning, match="Falling back to librosa"),
    ):
        assert reg_grid.estimate_beats("missing.ogg", tracker="auto").bpm == 120.0

    with (
        mock.patch.object(
            beat_tracking, "beat_this_available", return_value=False, autospec=True
        ),
        mock.patch.object(
            backends, "estimate_beats_librosa", return_value=fake_grid, autospec=True
        ),
    ):
        assert reg_grid.estimate_beats("missing.ogg", tracker="auto").bpm == 120.0

    # loaders.py line 431: jump-weight normalization with mixed jump-capable models.
    class _JumpMod(torch.nn.Module):
        jump_event_head = True

    class _PlainMod(torch.nn.Module):
        jump_event_head = False

    w = loaders.normalize_onset_jump_weights([_JumpMod(), _PlainMod()], [0.3, 0.7])
    assert w == (1.0, 0.0)
