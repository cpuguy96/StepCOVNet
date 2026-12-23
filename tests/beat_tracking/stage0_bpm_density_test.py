from __future__ import annotations

import pathlib
from unittest import mock

import librosa
import numpy as np
import pytest
import torch

from stepcovnet import beat_tracking
from stepcovnet.beat_tracking import beat_grid, lattice_halftime, onset_envelope, stops
from stepcovnet.beat_tracking.beat_this import model as beat_this_model
from stepcovnet.beat_tracking.regularize import backends, drift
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


def _sm_beat_time(
    beat: float,
    segs: list[tuple[float, float]],
    sm_offset_sec: float,
) -> float:
    t = -float(sm_offset_sec)
    for idx, (s_beat, s_bpm) in enumerate(segs):
        if beat <= s_beat:
            break
        next_beat = segs[idx + 1][0] if idx + 1 < len(segs) else beat
        end_beat = min(beat, next_beat)
        t += (end_beat - s_beat) * (60.0 / float(s_bpm))
    return t


def _add_kick(y: np.ndarray, ts: np.ndarray, sr: int, amp: float = 0.9) -> None:
    length = int(0.08 * sr)
    lt = np.arange(length, dtype=np.float32) / sr
    wave = (
        amp
        * np.sin(2.0 * np.pi * (55.0 + 120.0 * np.exp(-lt * 40.0)) * lt)
        * np.exp(-lt * 30.0)
    )
    for t0 in ts:
        i = int(float(t0) * sr)
        if i >= 0 and i + length < y.size:
            y[i : i + length] += wave


def _add_snare(
    y: np.ndarray, ts: np.ndarray, sr: int, amp: float = 0.5, seed: int = 9
) -> None:
    rng = np.random.default_rng(seed)
    length = int(0.07 * sr)
    lt = np.arange(length, dtype=np.float32) / sr
    body = np.sin(2.0 * np.pi * 180.0 * lt) * np.exp(-lt * 40.0)
    noise = rng.standard_normal(length).astype(np.float32) * np.exp(-lt * 35.0)
    wave = amp * (0.5 * body + 0.5 * noise)
    for t0 in ts:
        i = int(float(t0) * sr)
        if i >= 0 and i + length < y.size:
            y[i : i + length] += wave


def _add_hat(
    y: np.ndarray, ts: np.ndarray, sr: int, amp: float = 0.25, seed: int = 1
) -> None:
    rng = np.random.default_rng(seed)
    length = int(0.03 * sr)
    lt = np.arange(length, dtype=np.float32) / sr
    noise = rng.standard_normal(length).astype(np.float32)
    noise = noise - np.convolve(noise, np.ones(5) / 5.0, mode="same")
    wave = amp * noise * np.exp(-lt * 90.0)
    for t0 in ts:
        i = int(float(t0) * sr)
        if i >= 0 and i + length < y.size:
            y[i : i + length] += wave


def _add_synth(y: np.ndarray, ts: np.ndarray, sr: int, amp: float = 0.6) -> None:
    length = int(0.09 * sr)
    lt = np.arange(length, dtype=np.float32) / sr
    wave = (
        amp
        * (np.sin(2.0 * np.pi * 440.0 * lt) + 0.5 * np.sin(2.0 * np.pi * 880.0 * lt))
        * np.exp(-lt * 28.0)
    )
    for t0 in ts:
        i = int(float(t0) * sr)
        if i >= 0 and i + length < y.size:
            y[i : i + length] += wave


def test_sm_bpm_segments_preserves_beat_sync_across_spikes_and_ping_pongs() -> None:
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
    segs, offset = g.sm_bpm_segments(max_drift_sec=0.025)
    assert all(b <= 250.0 for _, b in segs)
    assert all(b >= 90.0 for _, b in segs)
    # Every post-spike beat after the absorbed transition stays synced within < 5 ms.
    for b_idx in range(16, bt.size):
        assert abs(_sm_beat_time(float(b_idx), segs, offset) - bt[b_idx]) < 0.005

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
    lead_segs, lead_offset = g_lead.sm_bpm_segments(max_drift_sec=0.025)
    assert len(lead_segs) == 1
    assert np.isclose(lead_segs[0][1], 120.0, atol=1.0)
    # All plateau beats (index >= 2) match lead_bt to < 5 ms (0.0 ms exact).
    for b_idx in range(2, lead_bt.size):
        assert (
            abs(_sm_beat_time(float(b_idx), lead_segs, lead_offset) - lead_bt[b_idx])
            < 0.005
        )

    # Trailing 2-beat extreme spike expands left into preceding plateau.
    trail_bt = np.concatenate(
        [np.arange(13, dtype=np.float64) * 0.5, np.array([6.2, 6.4])]
    )
    g_trail = beat_grid.BeatGrid(
        beat_times=trail_bt,
        downbeat_times=np.zeros(0, dtype=np.float64),
        bpm=120.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    trail_segs, trail_offset = g_trail.sm_bpm_segments(max_drift_sec=0.025)
    assert all(b <= 250.0 for _, b in trail_segs)
    assert (
        abs(
            _sm_beat_time(float(trail_bt.size - 1), trail_segs, trail_offset)
            - trail_bt[-1]
        )
        < 0.005
    )

    # 370-heavy 77<->370 ping-pong (all short segments) collapses without extreme BPM.
    pp_ibis = np.array(
        [60.0 / 77.0] * 2 + [60.0 / 370.0] * 3 + [60.0 / 77.0] * 2 + [60.0 / 370.0] * 3
    )
    pp_bt = np.concatenate([[0.0], np.cumsum(pp_ibis)])
    g_pp = beat_grid.BeatGrid(
        beat_times=pp_bt,
        downbeat_times=np.zeros(0, dtype=np.float64),
        bpm=145.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    pp_segs, pp_offset = g_pp.sm_bpm_segments(max_drift_sec=0.025)
    assert all(b <= 250.0 for _, b in pp_segs)
    assert (
        abs(_sm_beat_time(float(pp_bt.size - 1), pp_segs, pp_offset) - pp_bt[-1])
        < 0.005
    )

    # 1-beat 77<->370 ping-pong cases (interior, leading, trailing, all-alternating)
    # must leave zero >250 BPM segments and preserve exact post-spike beat sync.
    def _bt_from_bpms(bpms: list[float]) -> np.ndarray:
        return np.concatenate([[0.0], np.cumsum([60.0 / b for b in bpms])])

    pp_int_segs = [
        (0, 12, 120.0),
        (12, 13, 77.0),
        (13, 15, 370.0),
        (15, 16, 77.0),
        (16, 28, 120.0),
    ]
    pp_int_bt = _bt_from_bpms(
        [120.0] * 12 + [77.0] + [370.0] * 2 + [77.0] + [120.0] * 12
    )
    pp_int_out = beat_grid._filter_transient_bpm_spikes(pp_int_segs, pp_int_bt)
    assert all(b <= 250.0 for _, _, b in pp_int_out)

    pp_lead_segs = [(0, 1, 370.0), (1, 2, 77.0), (2, 14, 120.0)]
    pp_lead_bt = _bt_from_bpms([370.0, 77.0] + [120.0] * 12)
    pp_lead_out = beat_grid._filter_transient_bpm_spikes(pp_lead_segs, pp_lead_bt)
    assert all(b <= 250.0 for _, _, b in pp_lead_out)

    pp_alt_segs = [(0, 1, 77.0), (1, 2, 370.0), (2, 3, 77.0), (3, 4, 370.0)]
    pp_alt_bt = _bt_from_bpms([77.0, 370.0, 77.0, 370.0])
    pp_alt_out = beat_grid._filter_transient_bpm_spikes(pp_alt_segs, pp_alt_bt)
    assert all(b <= 250.0 for _, _, b in pp_alt_out)
    assert pp_alt_out[-1][1] == 4

    # Interior spike peeling 1 beat from a long right plateau (>= 4 beats).
    peel_segs = [(0, 1, 370.0), (1, 2, 77.0), (2, 3, 370.0), (3, 15, 120.0)]
    peel_bt = _bt_from_bpms([370.0, 77.0, 370.0] + [120.0] * 12)
    peel_out = beat_grid._filter_transient_bpm_spikes(peel_segs, peel_bt)
    assert all(b <= 250.0 for _, _, b in peel_out)

    # Trailing spike peeling 1 beat from a long left plateau (>= 4 beats).
    tr_segs = [(0, 12, 120.0), (12, 14, 370.0)]
    tr_bt = _bt_from_bpms([120.0] * 12 + [370.0] * 2)
    tr_out = beat_grid._filter_transient_bpm_spikes(tr_segs, tr_bt)
    assert all(b <= 250.0 for _, _, b in tr_out)

    # Leading + trailing spikes around a >= 4-beat plateau preserve projected
    # plateau BPM and keep every opening plateau beat synced to < 5 ms.
    lt_bt = _bt_from_bpms([370.0] * 2 + [120.0] * 12 + [370.0] * 2)
    g_lt = beat_grid.BeatGrid(
        beat_times=lt_bt,
        downbeat_times=np.zeros(0, dtype=np.float64),
        bpm=120.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    lt_segs, lt_offset = g_lt.sm_bpm_segments(max_drift_sec=0.025)
    assert all(b <= 250.0 for _, b in lt_segs)
    assert np.isclose(lt_segs[0][1], 120.0, atol=1.0)
    for b_idx in range(2, 14):
        assert (
            abs(_sm_beat_time(float(b_idx), lt_segs, lt_offset) - lt_bt[b_idx]) < 0.005
        )
    assert (
        abs(_sm_beat_time(float(lt_bt.size - 1), lt_segs, lt_offset) - lt_bt[-1])
        < 0.005
    )

    # Trailing spike absorbing a short left neighbor (< 4 beats) in full.
    tr_short_segs = [(0, 12, 120.0), (12, 13, 77.0), (13, 15, 370.0)]
    tr_short_bt = _bt_from_bpms([120.0] * 12 + [77.0] + [370.0] * 2)
    tr_short_out = beat_grid._filter_transient_bpm_spikes(tr_short_segs, tr_short_bt)
    assert all(b <= 250.0 for _, _, b in tr_short_out)

    # Unexpandable all-spike short run (med_bpm <= 250 with elapsed > 250) hits
    # safe break without looping.
    tiny_bt = _bt_from_bpms([240.0, 240.0, 400.0, 400.0])
    tiny_out = beat_grid._filter_transient_bpm_spikes(
        [(0, 2, 240.0), (2, 3, 400.0), (3, 4, 400.0)], tiny_bt
    )
    assert len(tiny_out) == 1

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

    # Single-segment fallback and phase helper coverage.
    assert beat_grid._weighted_median_bpm([(0, 1, 120.0), (1, 1, 130.0)]) >= 120.0
    assert len(beat_grid._filter_transient_bpm_spikes([(0, 2, 300.0)], tiny_bt)) == 1
    phases = g.beat_phase_for_times(np.array([0.0, 0.25, 0.5]))
    assert phases.shape == (3,)


def test_has_sustained_local_drift_and_regularize_preservation() -> None:
    with pytest.raises(ValueError, match="min_run_beats must be >= 1"):
        drift.has_sustained_local_drift(np.zeros(4), min_run_beats=0)

    assert not reg_grid.has_sustained_local_drift(np.array([0.08, 0.08, 0.08]))
    assert not drift.has_sustained_local_drift(np.full(6, float("nan")))
    assert not reg_grid.has_sustained_local_drift(
        np.array([0.08, -0.08, 0.08, -0.08, 0.01, 0.02])
    )
    assert reg_grid.has_sustained_local_drift(
        np.array([0.0, 0.07, 0.08, 0.07, 0.09, 0.08, 0.07, 0.0])
    )
    assert reg_grid.has_sustained_local_drift(
        np.array([0.0, -0.07, -0.08, -0.07, -0.09, -0.08, -0.07, 0.0])
    )
    # Rapid ritardando crossing ±0.5*ibi wraps raw residuals, yet smooth step keeps run alive.
    rit_resid = np.array([0.0, 0.12, 0.18, 0.24, -0.20, -0.14, -0.08], dtype=np.float64)
    assert not drift.has_sustained_local_drift(rit_resid, ibi_sec=None)
    assert drift.has_sustained_local_drift(rit_resid, ibi_sec=0.5)
    # Sign flip caused by zero-crossing jitter (not a wrap boundary) resets run.
    assert not drift.has_sustained_local_drift(
        np.array([0.08, 0.08, 0.08, -0.08, -0.08, -0.08], dtype=np.float64),
        ibi_sec=0.5,
    )

    # Single spurious half-beat in a steady 80-beat song (+15 ms jitter) must NOT latch
    # drift detection and must still regularize cleanly to 120 BPM.
    rng = np.random.default_rng(7)
    bt_spur = np.arange(80, dtype=np.float64) * 0.5 + rng.uniform(-0.015, 0.015, 80)
    bt_spur = np.sort(np.insert(bt_spur, 40, 40 * 0.5 + 0.26))
    g_spur = beat_grid.BeatGrid(
        beat_times=bt_spur,
        downbeat_times=bt_spur[::4],
        bpm=120.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    reg_spur = reg_grid.regularize_beat_grid(
        g_spur, inlier_tol_sec=0.035, min_inlier_fraction=0.85
    )
    assert reg_spur is not g_spur
    assert np.isclose(reg_spur.bpm, 120.0, atol=0.5)

    # Minor 4-beat +45 ms jitter on a 95%-inlier constant-tempo song STILL regularizes.
    bt_jitter = np.arange(80, dtype=np.float64) * 0.5
    bt_jitter[30:34] += 0.045
    g_jitter = beat_grid.BeatGrid(
        beat_times=bt_jitter,
        downbeat_times=bt_jitter[::4],
        bpm=120.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    reg_jitter = reg_grid.regularize_beat_grid(
        g_jitter, inlier_tol_sec=0.035, min_inlier_fraction=0.85
    )
    assert reg_jitter is not g_jitter
    assert np.max(np.abs(np.diff(reg_jitter.beat_times) - 0.5)) < 1e-4

    # Constant-tempo half-beat offbeat slip (2452_08 / xhroria pattern) must NOT
    # shatter steady tracks — it still regularizes cleanly to 120.0 BPM.
    bt_offbeat = np.arange(80, dtype=np.float64) * 0.5
    bt_offbeat[30:42] += 0.24
    g_offbeat = beat_grid.BeatGrid(
        beat_times=bt_offbeat,
        downbeat_times=bt_offbeat[::4],
        bpm=120.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    reg_off = reg_grid.regularize_beat_grid(
        g_offbeat, inlier_tol_sec=0.035, min_inlier_fraction=0.85
    )
    assert np.isclose(reg_off.bpm, 120.0, atol=0.1)
    assert np.max(np.abs(np.diff(reg_off.beat_times) - 0.5)) < 1e-4


def test_halftime_sixteenth_pulse_guard_real_audio_and_edge_cases() -> None:
    ibi_95 = 60.0 / 95.0
    env_t = np.arange(0.0, 32.0, 0.005, dtype=np.float64)
    beats = 0.1 + np.arange(int(31.0 / ibi_95), dtype=np.float64) * ibi_95

    # 95 BPM groove with strong uniform 16th-note pulse blocks doubling.
    env_16th = _pulse_env(
        env_t,
        [
            (beats, 1.0),
            (beats[:-1] + 0.25 * ibi_95, 0.90),
            (beats[:-1] + 0.50 * ibi_95, 0.95),
            (beats[:-1] + 0.75 * ibi_95, 0.90),
        ],
    )
    assert not lattice_halftime.should_double_halftime_window(
        95.0, env_16th, env_t, [], None, None
    )

    # 87.5 BPM groove where both 16th-note quarters exceed the half-beat
    # (q_min/main >= 0.40 and q_min >= half_rel, Love Is War pattern) blocks doubling.
    ibi_875 = 60.0 / 87.5
    beats_875 = 0.1 + np.arange(int(31.0 / ibi_875), dtype=np.float64) * ibi_875
    env_875 = _pulse_env(
        env_t,
        [
            (beats_875, 1.0),
            (beats_875[:-1] + 0.25 * ibi_875, 0.50),
            (beats_875[:-1] + 0.50 * ibi_875, 0.42),
            (beats_875[:-1] + 0.75 * ibi_875, 0.55),
        ],
    )
    assert not lattice_halftime.should_double_halftime_window(
        87.5, env_875, env_t, [], None, None
    )
    # Near-boundary halftime track where q_min stays below half_rel still doubles.
    env_875_ht = _pulse_env(
        env_t,
        [
            (beats_875, 1.0),
            (beats_875[:-1] + 0.25 * ibi_875, 0.45),
            (beats_875[:-1] + 0.50 * ibi_875, 0.95),
            (beats_875[:-1] + 0.75 * ibi_875, 0.45),
        ],
    )
    assert lattice_halftime.should_double_halftime_window(
        87.5, env_875_ht, env_t, [], None, None
    )
    # Guard handles small bin counts (< 12) and non-finite profiles safely.
    assert not lattice_halftime._has_strong_sixteenth_pulse(np.ones(8), 0, 8)
    assert not lattice_halftime._has_strong_sixteenth_pulse(
        np.array([float("nan")] + [1.0] * 15, dtype=np.float64), 0, 16
    )

    # DC baseline must NOT falsely trip the 16th guard on a halftime track.
    env_dc = 10.0 + _pulse_env(
        env_t, [(beats, 1.0), (beats[:-1] + 0.50 * ibi_95, 0.95)]
    )
    assert lattice_halftime.should_double_halftime_window(
        95.0, env_dc, env_t, [], None, None
    )

    # One-sided upbeat (strong q1, absent q3) must NOT falsely block doubling.
    env_onesided = _pulse_env(
        env_t,
        [
            (beats, 1.0),
            (beats[:-1] + 0.25 * ibi_95, 0.90),
            (beats[:-1] + 0.50 * ibi_95, 0.95),
        ],
    )
    assert lattice_halftime.should_double_halftime_window(
        95.0, env_onesided, env_t, [], None, None
    )

    # Below 85 BPM (e.g. 76 BPM), 16th guard does not suppress doubling.
    ibi_76 = 60.0 / 76.0
    beats_76 = 0.1 + np.arange(int(31.0 / ibi_76), dtype=np.float64) * ibi_76
    env_76 = _pulse_env(
        env_t,
        [
            (beats_76, 1.0),
            (beats_76[:-1] + 0.25 * ibi_76, 0.90),
            (beats_76[:-1] + 0.50 * ibi_76, 0.95),
            (beats_76[:-1] + 0.75 * ibi_76, 0.90),
        ],
    )
    assert lattice_halftime.should_double_halftime_window(
        76.0, env_76, env_t, [], None, None
    )

    # Real compute_attack_onset_envelope: 190 BPM 4-on-the-floor + softer 8th hats
    # tracked at 95 BPM MUST still double cleanly (via high-band or full-band).
    sr = 44100
    dur = 25.0
    n_samples = int(sr * dur)
    beats_a = 0.2 + np.arange(int((dur - 1.0) / ibi_95), dtype=np.float64) * ibi_95

    y_190 = np.zeros(n_samples, dtype=np.float32)
    _add_kick(y_190, beats_a, sr, 0.9)
    _add_kick(y_190, beats_a[:-1] + 0.50 * ibi_95, sr, 0.9)
    _add_hat(y_190, beats_a[:-1] + 0.25 * ibi_95, sr, 0.28, seed=1)
    _add_hat(y_190, beats_a[:-1] + 0.75 * ibi_95, sr, 0.28, seed=2)
    env_190, et_190 = onset_envelope.compute_attack_onset_envelope(y_190, sr)
    assert lattice_halftime.should_double_halftime_window(
        95.0, env_190, et_190, [], y_190, sr
    )

    # Also verify kick+snare+medium 8th-hat does not trip the 16th guard.
    y_190_sn = np.zeros(n_samples, dtype=np.float32)
    _add_kick(y_190_sn, beats_a, sr, 0.9)
    _add_kick(y_190_sn, beats_a[:-1] + 0.50 * ibi_95, sr, 0.9)
    _add_snare(y_190_sn, beats_a[:-1] + 0.50 * ibi_95, sr, 0.5)
    _add_hat(y_190_sn, beats_a[:-1] + 0.25 * ibi_95, sr, 0.55, seed=1)
    _add_hat(y_190_sn, beats_a[:-1] + 0.75 * ibi_95, sr, 0.55, seed=2)
    env_sn, et_sn = onset_envelope.compute_attack_onset_envelope(y_190_sn, sr)
    acc_sn, _ = lattice_halftime.lattice_core.onset_comb_profile(
        env_sn, et_sn, float(et_sn[1] - et_sn[0]), 95.0
    )
    assert not lattice_halftime._has_strong_sixteenth_pulse(
        acc_sn, int(np.argmax(acc_sn)), acc_sn.size
    )

    # Real compute_attack_onset_envelope: 95 BPM kick+snare + uniform 16th synth groove
    # MUST be blocked from doubling.
    y_95 = np.zeros(n_samples, dtype=np.float32)
    _add_kick(y_95, beats_a, sr, 0.9)
    _add_snare(y_95, beats_a[:-1] + 0.50 * ibi_95, sr, 0.7)
    for frac in (0.0, 0.25, 0.50, 0.75):
        _add_synth(y_95, beats_a[:-1] + frac * ibi_95, sr, 0.6)
    env_95, et_95 = onset_envelope.compute_attack_onset_envelope(y_95, sr)
    assert not lattice_halftime.should_double_halftime_window(
        95.0, env_95, et_95, [], y_95, sr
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
            short_grid, env_dc, env_t
        )
        is short_grid
    )


def test_octave_invariant_density_and_density_bpm_override() -> None:
    for bad in (0.0, -90.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="bpm must be positive finite"):
            loaders.fold_bpm_to_octave(bad)
        with pytest.raises(ValueError, match="ref_bpm must be positive finite"):
            loaders.fold_bpm_to_octave(120.0, ref_bpm=bad)
        with pytest.raises(ValueError, match="density_bpm must be positive finite"):
            loaders.DEFAULT_DIFFICULTY_PACK[0].resolve_target_density(
                120.0, density_bpm=bad
            )
    for bad_ref in (1.5e308, 5e-324):
        with pytest.raises(ValueError, match="out of finite octave range"):
            loaders.fold_bpm_to_octave(120.0, ref_bpm=bad_ref)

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
    # Empty / mismatched / non-decreasing / all-silent / all-active edge cases.
    assert stops.detect_acoustic_stops(np.zeros(2), np.zeros(2), g) == []
    assert stops.detect_acoustic_stops(np.ones(10), np.ones(8), g) == []
    with pytest.raises(ValueError, match="finite and non-decreasing"):
        stops.detect_acoustic_stops(np.ones(4), np.array([0.0, 0.2, 0.1, 0.3]), g)
    with pytest.raises(ValueError, match="finite and non-decreasing"):
        stops.detect_acoustic_stops(
            np.ones(4), np.array([0.0, float("nan"), 0.2, 0.3]), g
        )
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

    # NaN in pre- or post-flank safely disqualifies the pause.
    env_nan_pre = np.ones_like(times, dtype=np.float64)
    env_nan_pre[(times >= 3.0) & (times <= 3.4)] = 0.0
    env_nan_pre[np.argmin(np.abs(times - 2.8))] = float("nan")
    assert stops.detect_acoustic_stops(env_nan_pre, times, g) == []

    env_nan_post = np.ones_like(times, dtype=np.float64)
    env_nan_post[(times >= 3.0) & (times <= 3.4)] = 0.0
    env_nan_post[np.argmin(np.abs(times - 3.6))] = float("nan")
    assert stops.detect_acoustic_stops(env_nan_post, times, g) == []

    # Negative snapped beat is ignored (StepMania #STOPS beats are non-negative).
    assert (
        stops.detect_acoustic_stops(
            env_nan_pre * 0.0 + env, times, g, shift_beats=-10.0
        )
        == []
    )

    # Duplicate snapped beat deduplication and missing post/pre flank guard.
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
    with pytest.raises(ValueError, match="at least 2 beats"):
        beat_grid.BeatGrid(np.array([0.0]), np.zeros(0), 120.0, "oracle")
    with pytest.raises(ValueError, match="strictly increasing"):
        beat_grid.BeatGrid(np.array([0.5, 0.5]), np.zeros(0), 120.0, "oracle")
    with pytest.raises(ValueError, match="positive finite"):
        beat_grid.BeatGrid(np.array([0.0, 0.5]), np.zeros(0), 0.0, "oracle")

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

    with mock.patch.object(
        backends, "estimate_beats_beat_this", return_value=fake_grid, autospec=True
    ):
        assert (
            reg_grid.estimate_beats(
                "missing.ogg", tracker=beat_grid.TRACKER_BEAT_THIS
            ).bpm
            == 120.0
        )

    with (
        mock.patch.object(
            beat_tracking, "beat_this_available", return_value=False, autospec=True
        ),
        mock.patch.object(
            backends, "estimate_beats_librosa", return_value=fake_grid, autospec=True
        ),
    ):
        assert reg_grid.estimate_beats("missing.ogg", tracker="auto").bpm == 120.0

    class _JumpMod(torch.nn.Module):
        jump_event_head = True

    class _PlainMod(torch.nn.Module):
        jump_event_head = False

    w = loaders.normalize_onset_jump_weights([_JumpMod(), _PlainMod()], [0.3, 0.7])
    assert w == (1.0, 0.0)
