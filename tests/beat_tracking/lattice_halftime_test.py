from __future__ import annotations

import unittest

import numpy as np

from stepcovnet.beat_tracking import (
    beat_grid,
    lattice_core,
    lattice_halftime,
    onset_envelope,
)

_EXPECTED_HALFTIME_ALL = frozenset(
    {
        "align_section_downbeats",
        "maybe_double_halftime_from_onset_envelope",
        "maybe_halve_doubletime_from_onset_envelope",
        "should_double_halftime_track",
        "should_double_halftime_window",
        "two_beat_highband_symmetry",
    }
)


def _add_kick_and_hat(
    y: np.ndarray,
    sr: int,
    times: np.ndarray,
    *,
    kick_amp: float = 0.0,
    hat_amp: float = 0.0,
    hat_amps: np.ndarray | None = None,
    hat_freq: float = 4500.0,
    hat_tau: float = 0.006,
) -> None:
    tk = np.arange(800, dtype=np.float32) / float(sr)
    th = np.arange(400, dtype=np.float32) / float(sr)
    kick = np.sin(2.0 * np.pi * 80.0 * tk) * np.exp(-tk / 0.02)
    hat = np.sin(2.0 * np.pi * hat_freq * th) * np.exp(-th / hat_tau)
    n_samp = y.size
    for idx, t in enumerate(times):
        i0 = int(round(float(t) * sr))
        if kick_amp > 0.0 and i0 + 800 < n_samp:
            y[i0 : i0 + 800] += float(kick_amp) * kick
        amp_h = float(hat_amps[idx]) if hat_amps is not None else hat_amp
        if amp_h > 0.0 and i0 + 400 < n_samp:
            y[i0 : i0 + 400] += amp_h * hat


def _gaussian_env(
    env_times: np.ndarray,
    pulses: list[tuple[np.ndarray, float]],
    *,
    sigma: float = 0.003,
) -> np.ndarray:
    env = np.zeros_like(env_times)
    for ts, amp in pulses:
        for t in ts:
            env += amp * np.exp(-0.5 * ((env_times - float(t)) / sigma) ** 2)
    return env


def _highband_peak_ratio(y: np.ndarray, sr: int, bpm: float) -> tuple[float, float]:
    env_s, t_s = onset_envelope.compute_attack_onset_envelope(y, sr)
    ehi, thi = onset_envelope.compute_highband_onset_envelope(y, sr)
    acc_s, _ = lattice_core.onset_comb_profile(env_s, t_s, float(t_s[1] - t_s[0]), bpm)
    b0 = int(np.argmax(acc_s))
    acc_hi, _ = lattice_core.onset_comb_profile(ehi, thi, float(thi[1] - thi[0]), bpm)
    bh_hi = (int(round(b0 * acc_hi.size / acc_s.size)) + acc_hi.size // 2) % (
        acc_hi.size
    )
    h_bh = max(float(acc_hi[(bh_hi + d) % acc_hi.size]) for d in (-2, -1, 0, 1, 2))
    return h_bh / float(np.max(acc_hi)), h_bh / max(float(np.median(acc_hi)), 1e-12)


class LatticeHalftimeTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in lattice_halftime.__all__))
        self.assertEqual(frozenset(lattice_halftime.__all__), _EXPECTED_HALFTIME_ALL)
        for sym in lattice_halftime.__all__:
            self.assertTrue(hasattr(lattice_halftime, sym), sym)

    def test_two_beat_highband_symmetry_and_direct_track_window_apis(self) -> None:
        sr = 22050
        ibi_100 = 60.0 / 100.0
        ibi_200 = 60.0 / 200.0
        dur = 36.0
        n_samp = int(round(dur * sr))
        bt = 0.1 + np.arange(int((dur - 0.5) / ibi_100), dtype=np.float64) * ibi_100

        # Symmetric 197-like groove vs alternating 4/4 kick-snare groove.
        y_sym = np.zeros(n_samp, dtype=np.float32)
        _add_kick_and_hat(y_sym, sr, bt, kick_amp=0.9, hat_amp=0.5)
        _add_kick_and_hat(y_sym, sr, bt[:-1] + ibi_200, hat_amp=0.45)
        ehi_s, thi_s = onset_envelope.compute_highband_onset_envelope(y_sym, sr)
        env_s, t_s = onset_envelope.compute_attack_onset_envelope(y_sym, sr)
        acc_s, _ = lattice_core.onset_comb_profile(
            env_s, t_s, float(t_s[1] - t_s[0]), 100.0
        )
        sym_val = lattice_halftime.two_beat_highband_symmetry(
            ehi_s,
            thi_s,
            float(thi_s[1] - thi_s[0]),
            100.0,
            int(np.argmax(acc_s)),
            acc_s.size,
        )
        self.assertGreaterEqual(sym_val, 0.90)
        cache_sym: list[tuple[np.ndarray, np.ndarray]] = []
        self.assertTrue(
            lattice_halftime.should_double_halftime_window(
                100.0, env_s, t_s, cache_sym, y_sym, sr
            )
        )
        self.assertTrue(
            lattice_halftime.should_double_halftime_track(
                100.0, env_s, t_s, cache_sym, y_sym, sr
            )
        )

        # Short envelope (<16 comb bins) yields 0.0 symmetry safely.
        self.assertEqual(
            lattice_halftime.two_beat_highband_symmetry(
                ehi_s[:10], thi_s[:10], float(thi_s[1] - thi_s[0]), 100.0, 0, 32
            ),
            0.0,
        )

        # Alternating even/odd high-band levels break 2-beat bar symmetry.
        y_asym = np.zeros(n_samp, dtype=np.float32)
        alt_amps = np.where(np.arange(bt.size) % 2 == 0, 0.25, 0.75)
        _add_kick_and_hat(y_asym, sr, bt, kick_amp=0.9, hat_amps=alt_amps)
        _add_kick_and_hat(
            y_asym, sr, bt[:-1] + ibi_200, hat_amp=0.30, hat_freq=5500.0, hat_tau=0.005
        )
        ehi_a, thi_a = onset_envelope.compute_highband_onset_envelope(y_asym, sr)
        env_a, t_a = onset_envelope.compute_attack_onset_envelope(y_asym, sr)
        acc_a, _ = lattice_core.onset_comb_profile(
            env_a, t_a, float(t_a[1] - t_a[0]), 100.0
        )
        asym_val = lattice_halftime.two_beat_highband_symmetry(
            ehi_a,
            thi_a,
            float(thi_a[1] - thi_a[0]),
            100.0,
            int(np.argmax(acc_a)),
            acc_a.size,
        )
        self.assertLess(asym_val, 0.80)
        cache_asym: list[tuple[np.ndarray, np.ndarray]] = []
        self.assertFalse(
            lattice_halftime.should_double_halftime_window(
                100.0, env_a, t_a, cache_asym, y_asym, sr
            )
        )
        self.assertFalse(
            lattice_halftime.should_double_halftime_track(
                100.0, env_a, t_a, cache_asym, y_asym, sr
            )
        )

        # High full-band half-beat ratio (>= 0.90) in 95..110 BPM still requires
        # 2-beat high-band bar symmetry >= 0.80 when audio is available.
        y_asym_hi_half = np.zeros(n_samp, dtype=np.float32)
        alt_main_amps = np.where(np.arange(bt.size) % 2 == 0, 0.25, 0.80)
        _add_kick_and_hat(y_asym_hi_half, sr, bt, kick_amp=0.9, hat_amps=alt_main_amps)
        _add_kick_and_hat(
            y_asym_hi_half, sr, bt[:-1] + ibi_200, kick_amp=0.88, hat_amp=0.50
        )
        env_ah, t_ah = onset_envelope.compute_attack_onset_envelope(y_asym_hi_half, sr)
        acc_ah, _ = lattice_core.onset_comb_profile(
            env_ah, t_ah, float(t_ah[1] - t_ah[0]), 100.0
        )
        b0_ah = int(np.argmax(acc_ah))
        bh_ah = (b0_ah + acc_ah.size // 2) % acc_ah.size
        fr_ah = max(
            float(acc_ah[(bh_ah + d) % acc_ah.size]) for d in (-2, -1, 0, 1, 2)
        ) / max(float(acc_ah[b0_ah]), 1e-6)
        self.assertGreaterEqual(fr_ah, 0.90)
        ehi_ah, thi_ah = onset_envelope.compute_highband_onset_envelope(
            y_asym_hi_half, sr
        )
        sym_ah = lattice_halftime.two_beat_highband_symmetry(
            ehi_ah, thi_ah, float(thi_ah[1] - thi_ah[0]), 100.0, b0_ah, acc_ah.size
        )
        self.assertLess(sym_ah, 0.80)
        self.assertFalse(
            lattice_halftime.should_double_halftime_window(
                100.0, env_ah, t_ah, [], y_asym_hi_half, sr
            )
        )
        # Without audio (y=None), high full-band ratio still doubles.
        self.assertTrue(
            lattice_halftime.should_double_halftime_window(
                100.0, env_ah, t_ah, [], None, None
            )
        )

    def test_maybe_halve_doubletime_halves_asymmetric_210_to_105(self) -> None:
        sr = 22050
        dur = 40.0
        n_samp = int(round(dur * sr))
        ibi_210 = 60.0 / 210.0
        bt = 0.05 + np.arange(int((dur - 0.5) / ibi_210), dtype=np.float64) * ibi_210
        for dom_parity in (0, 1):
            y = np.zeros(n_samp, dtype=np.float32)
            strong_bt = bt[dom_parity::2]
            weak_bt = bt[(1 - dom_parity) :: 2]
            _add_kick_and_hat(y, sr, strong_bt, kick_amp=0.95, hat_amp=0.45)
            _add_kick_and_hat(y, sr, weak_bt, kick_amp=0.0, hat_amp=0.04)
            env, t_env = onset_envelope.compute_attack_onset_envelope(y, sr)
            grid = beat_grid.BeatGrid(
                beat_times=bt,
                downbeat_times=bt[dom_parity::8],
                bpm=210.0,
                tracker=beat_grid.TRACKER_BEAT_THIS,
            )
            halved = lattice_halftime.maybe_halve_doubletime_from_onset_envelope(
                grid, env, t_env, y=y, sr=sr
            )
            self.assertAlmostEqual(float(halved.bpm), 105.0, places=3)
            self.assertEqual(halved.beat_times.size, strong_bt.size)
            self.assertTrue(np.allclose(halved.beat_times, strong_bt))
            self.assertGreater(halved.downbeat_times.size, 0)
            self.assertTrue(
                np.allclose(halved.downbeat_times, bt[dom_parity::8], atol=1e-6)
            )

    def test_maybe_halve_doubletime_blocks_symmetric_and_mismatched_grids(
        self,
    ) -> None:
        sr = 22050
        dur = 40.0
        n_samp = int(round(dur * sr))
        ibi_200 = 60.0 / 200.0
        bt = 0.05 + np.arange(int((dur - 0.5) / ibi_200), dtype=np.float64) * ibi_200

        # 1. Symmetric true 200 BPM groove must NOT halve.
        y_sym = np.zeros(n_samp, dtype=np.float32)
        _add_kick_and_hat(y_sym, sr, bt, kick_amp=0.9, hat_amp=0.4)
        env_sym, t_sym = onset_envelope.compute_attack_onset_envelope(y_sym, sr)
        grid_sym = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=bt[::4],
            bpm=200.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        self.assertIs(
            lattice_halftime.maybe_halve_doubletime_from_onset_envelope(
                grid_sym, env_sym, t_sym, y=y_sym, sr=sr
            ),
            grid_sym,
        )

        # 2. Full-band strong on even beats but low-band kicks strong on ALL beats
        # (e.g. genuine 200 BPM track with alternating clap/hat) must NOT halve.
        y_lo = np.zeros(n_samp, dtype=np.float32)
        _add_kick_and_hat(y_lo, sr, bt[0::2], kick_amp=0.85, hat_amp=0.75)
        _add_kick_and_hat(y_lo, sr, bt[1::2], kick_amp=0.85, hat_amp=0.0)
        env_lo, t_lo = onset_envelope.compute_attack_onset_envelope(y_lo, sr)
        grid_lo = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=bt[::4],
            bpm=200.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        self.assertIs(
            lattice_halftime.maybe_halve_doubletime_from_onset_envelope(
                grid_lo, env_lo, t_lo, y=y_lo, sr=sr
            ),
            grid_lo,
        )

        # 3. Half-half flipped dominant parity across song quarters must NOT halve.
        y_flip = np.zeros(n_samp, dtype=np.float32)
        mid = dur * 0.5
        ev_first = bt[0::2][bt[0::2] < mid]
        od_second = bt[1::2][bt[1::2] >= mid]
        _add_kick_and_hat(y_flip, sr, ev_first, kick_amp=0.95, hat_amp=0.45)
        _add_kick_and_hat(y_flip, sr, od_second, kick_amp=0.95, hat_amp=0.45)
        env_flip, t_flip = onset_envelope.compute_attack_onset_envelope(y_flip, sr)
        grid_flip = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=bt[::4],
            bpm=200.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        self.assertIs(
            lattice_halftime.maybe_halve_doubletime_from_onset_envelope(
                grid_flip, env_flip, t_flip, y=y_flip, sr=sr
            ),
            grid_flip,
        )

        # 4. Out-of-range tempo (160 BPM -> 80 BPM) must NOT halve.
        ibi_160 = 60.0 / 160.0
        bt_160 = (
            0.05 + np.arange(int((dur - 0.5) / ibi_160), dtype=np.float64) * ibi_160
        )
        env_160 = _gaussian_env(t_sym, [(bt_160[0::2], 1.0), (bt_160[1::2], 0.1)])
        grid_160 = beat_grid.BeatGrid(
            beat_times=bt_160,
            downbeat_times=bt_160[::4],
            bpm=160.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        self.assertIs(
            lattice_halftime.maybe_halve_doubletime_from_onset_envelope(
                grid_160, env_160, t_sym
            ),
            grid_160,
        )

        # 5. Variable-tempo grid must NOT halve.
        bt_var = bt.copy()
        bt_var[bt_var.size // 2 :] += (
            np.arange(bt_var.size - bt_var.size // 2, dtype=np.float64) * 0.02
        )
        grid_var = beat_grid.BeatGrid(
            beat_times=bt_var,
            downbeat_times=bt_var[::4],
            bpm=200.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        self.assertIs(
            lattice_halftime.maybe_halve_doubletime_from_onset_envelope(
                grid_var, env_sym, t_sym
            ),
            grid_var,
        )

    def test_align_section_downbeats_preserves_phase_and_handles_empty(self) -> None:
        doubled_bt = np.arange(0.1, 10.0, 0.25, dtype=np.float64)
        aligned = lattice_halftime.align_section_downbeats(doubled_bt, doubled_bt[2::4])
        np.testing.assert_allclose(aligned, doubled_bt[2::4], atol=1e-9)

        fallback = lattice_halftime.align_section_downbeats(
            doubled_bt, np.zeros(0, dtype=np.float64)
        )
        np.testing.assert_array_equal(fallback, doubled_bt[::4])

    def test_multisection_halftime_doubles_only_halftime_section_fullband(self) -> None:
        sec1_bt = 0.1 + np.arange(80, dtype=np.float64) * (60.0 / 200.0)
        sec2_start = float(sec1_bt[-1]) + (60.0 / 200.0)
        sec2_bt = sec2_start + np.arange(32, dtype=np.float64) * (60.0 / 80.0)
        bt = np.concatenate([sec1_bt, sec2_bt])
        db = np.concatenate([sec1_bt[::4], sec2_bt[1::4]])
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=db,
            bpm=beat_grid.robust_bpm_from_beats(bt),
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )

        env_times = np.arange(0.0, float(sec2_bt[-1]) + 1.0, 0.002, dtype=np.float64)
        ibi_160 = 60.0 / 160.0
        env = _gaussian_env(
            env_times,
            [(sec1_bt, 1.0), (sec2_bt, 1.0), (sec2_bt[:-1] + ibi_160, 0.96)],
            sigma=0.005,
        )

        out = lattice_halftime.maybe_double_halftime_from_onset_envelope(
            grid, env, env_times
        )
        self.assertTrue(np.all(np.diff(out.beat_times) > 0.0))
        boundary = 0.5 * (float(sec1_bt[-1]) + float(sec2_bt[0]))
        out_sec1 = out.beat_times[out.beat_times < boundary]
        out_sec2 = out.beat_times[out.beat_times >= boundary]
        np.testing.assert_allclose(out_sec1, sec1_bt, atol=1e-9)
        self.assertEqual(out_sec2.size, 2 * sec2_bt.size - 1)
        np.testing.assert_allclose(np.diff(out_sec2), ibi_160, atol=1e-6)
        np.testing.assert_allclose(
            out.downbeat_times[out.downbeat_times < boundary], sec1_bt[::4], atol=1e-9
        )
        np.testing.assert_allclose(
            out.downbeat_times[out.downbeat_times >= boundary],
            out_sec2[2::4],
            atol=1e-9,
        )

    def test_multisection_halftime_doubles_via_highband_backbeat(self) -> None:
        sr = 22050
        ibi_200 = 60.0 / 200.0
        ibi_80 = 60.0 / 80.0
        ibi_160 = 60.0 / 160.0
        sec1_bt = 0.1 + np.arange(65, dtype=np.float64) * ibi_200
        sec2_bt = (
            float(sec1_bt[-1]) + ibi_200 + np.arange(30, dtype=np.float64) * ibi_80
        )
        bt = np.concatenate([sec1_bt, sec2_bt])
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=np.concatenate([sec1_bt[::4], sec2_bt[::4]]),
            bpm=beat_grid.robust_bpm_from_beats(bt),
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )

        y = np.zeros(int(round((float(sec2_bt[-1]) + 1.0) * sr)), dtype=np.float32)
        _add_kick_and_hat(y, sr, sec1_bt, kick_amp=0.9)
        _add_kick_and_hat(y, sr, sec2_bt, kick_amp=0.9)
        _add_kick_and_hat(y, sr, sec2_bt[:-1] + ibi_160, hat_amp=0.45)

        env, env_times = onset_envelope.compute_attack_onset_envelope(y, sr)
        out = lattice_halftime.maybe_double_halftime_from_onset_envelope(
            grid, env, env_times, y=y, sr=sr
        )
        boundary = 0.5 * (float(sec1_bt[-1]) + float(sec2_bt[0]))
        np.testing.assert_allclose(
            out.beat_times[out.beat_times < boundary], sec1_bt, atol=1e-9
        )
        out_sec2 = out.beat_times[out.beat_times >= boundary]
        self.assertEqual(out_sec2.size, 2 * sec2_bt.size - 1)
        np.testing.assert_allclose(np.diff(out_sec2), ibi_160, atol=1e-6)

    def test_multisection_negative_control_140_to_100_and_short_section(self) -> None:
        sec1_bt = 0.1 + np.arange(55, dtype=np.float64) * (60.0 / 140.0)
        sec2_bt = float(sec1_bt[-1]) + 0.60 + np.arange(35, dtype=np.float64) * 0.60
        bt = np.concatenate([sec1_bt, sec2_bt])
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=np.concatenate([sec1_bt[::4], sec2_bt[::4]]),
            bpm=beat_grid.robust_bpm_from_beats(bt),
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        env_times = np.arange(0.0, float(sec2_bt[-1]) + 1.0, 0.002, dtype=np.float64)
        env = _gaussian_env(
            env_times,
            [(sec1_bt, 1.0), (sec2_bt, 1.0), (sec2_bt[:-1] + (60.0 / 200.0), 0.50)],
        )
        self.assertIs(
            lattice_halftime.maybe_double_halftime_from_onset_envelope(
                grid, env, env_times
            ),
            grid,
        )

        # Short (<15 s) 80 BPM section with strong half-beats must not double.
        short_sec2 = float(sec1_bt[-1]) + 0.75 + np.arange(18, dtype=np.float64) * 0.75
        bt_short = np.concatenate([sec1_bt, short_sec2])
        grid_short = beat_grid.BeatGrid(
            beat_times=bt_short,
            downbeat_times=bt_short[::4],
            bpm=beat_grid.robust_bpm_from_beats(bt_short),
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        env_short = _gaussian_env(
            env_times, [(short_sec2, 1.0), (short_sec2[:-1] + 0.375, 1.0)]
        )
        self.assertIs(
            lattice_halftime.maybe_double_halftime_from_onset_envelope(
                grid_short, env_short, env_times
            ),
            grid_short,
        )

    def test_constant_tempo_halftime_parity_unchanged(self) -> None:
        ibi_80 = 60.0 / 80.0
        ibi_160 = 60.0 / 160.0
        bt_80 = 0.2 + np.arange(32, dtype=np.float64) * ibi_80
        grid_80 = beat_grid.BeatGrid(
            beat_times=bt_80,
            downbeat_times=bt_80[1::4],
            bpm=80.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        env_times = np.arange(0.0, float(bt_80[-1]) + 1.0, 0.002, dtype=np.float64)

        env_strong = _gaussian_env(
            env_times, [(bt_80, 1.0), (bt_80[:-1] + ibi_160, 0.95)]
        )
        doubled = lattice_halftime.maybe_double_halftime_from_onset_envelope(
            grid_80, env_strong, env_times
        )
        expected = lattice_core.build_regularized_beat_grid(
            grid_80, ibi_160, float(bt_80[0]), audio_duration_sec=float(env_times[-1])
        )
        np.testing.assert_array_equal(doubled.beat_times, expected.beat_times)
        np.testing.assert_array_equal(doubled.downbeat_times, expected.downbeat_times)
        self.assertEqual(doubled.bpm, expected.bpm)

        env_weak = _gaussian_env(env_times, [(bt_80, 1.0)])
        self.assertIs(
            lattice_halftime.maybe_double_halftime_from_onset_envelope(
                grid_80, env_weak, env_times
            ),
            grid_80,
        )

    def test_halftime_98_5_bpm_highband_backbeat_and_breakdown_resilience(
        self,
    ) -> None:
        sr = 22050
        ibi_98_5 = 60.0 / 98.5
        ibi_197 = 60.0 / 197.0
        dur = 52.0
        bt = 0.1 + np.arange(int((dur - 0.5) / ibi_98_5), dtype=np.float64) * ibi_98_5
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=bt[::4],
            bpm=98.5,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )

        in_bd = (bt >= 20.0) & (bt <= 32.0)
        y = np.zeros(int(round(dur * sr)), dtype=np.float32)
        _add_kick_and_hat(
            y, sr, bt[in_bd], hat_amp=0.25, hat_freq=3500.0, hat_tau=0.008
        )
        _add_kick_and_hat(y, sr, bt[~in_bd], kick_amp=0.95)
        _add_kick_and_hat(y, sr, bt[~in_bd] + ibi_197, hat_amp=0.50)

        env, env_times = onset_envelope.compute_attack_onset_envelope(y, sr)
        doubled = lattice_halftime.maybe_double_halftime_from_onset_envelope(
            grid, env, env_times, y=y, sr=sr
        )
        self.assertAlmostEqual(float(doubled.bpm), 197.0, delta=0.5)
        self.assertLess(float(np.std(np.diff(doubled.beat_times))), 1e-6)

    def test_true_100_bpm_without_halftime_backbeat_does_not_double(self) -> None:
        sr = 22050
        ibi_100 = 60.0 / 100.0
        ibi_200 = 60.0 / 200.0
        dur = 36.0
        n_samp = int(round(dur * sr))
        bt = 0.1 + np.arange(int((dur - 0.5) / ibi_100), dtype=np.float64) * ibi_100
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=bt[::4],
            bpm=100.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )

        y_beats_only = np.zeros(n_samp, dtype=np.float32)
        _add_kick_and_hat(y_beats_only, sr, bt, kick_amp=0.9, hat_amp=0.4)
        env1, t1 = onset_envelope.compute_attack_onset_envelope(y_beats_only, sr)
        self.assertIs(
            lattice_halftime.maybe_double_halftime_from_onset_envelope(
                grid, env1, t1, y=y_beats_only, sr=sr
            ),
            grid,
        )

        y_hats = y_beats_only.copy()
        _add_kick_and_hat(
            y_hats, sr, bt[:-1] + ibi_200, hat_amp=0.08, hat_freq=5500.0, hat_tau=0.005
        )
        env2, t2 = onset_envelope.compute_attack_onset_envelope(y_hats, sr)
        self.assertIs(
            lattice_halftime.maybe_double_halftime_from_onset_envelope(
                grid, env2, t2, y=y_hats, sr=sr
            ),
            grid,
        )

    def test_halftime_100_bpm_subpeak_highband_doubles_vs_4_4_non_halftime(
        self,
    ) -> None:
        sr = 22050
        ibi_100 = 60.0 / 100.0
        ibi_200 = 60.0 / 200.0
        dur = 36.0
        n_samp = int(round(dur * sr))
        bt = 0.1 + np.arange(int((dur - 0.5) / ibi_100), dtype=np.float64) * ibi_100
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=bt[::4],
            bpm=100.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )

        y_half = np.zeros(n_samp, dtype=np.float32)
        _add_kick_and_hat(y_half, sr, bt, kick_amp=0.9, hat_amp=0.50)
        _add_kick_and_hat(y_half, sr, bt[:-1] + ibi_200, hat_amp=0.32)
        h_ratio, h_prom = _highband_peak_ratio(y_half, sr, 100.0)
        self.assertGreaterEqual(h_ratio, 0.78)
        self.assertLess(h_ratio, 0.95)
        self.assertGreaterEqual(h_prom, 1.8)
        env_h, t_h = onset_envelope.compute_attack_onset_envelope(y_half, sr)
        doubled = lattice_halftime.maybe_double_halftime_from_onset_envelope(
            grid, env_h, t_h, y=y_half, sr=sr
        )
        self.assertAlmostEqual(float(doubled.bpm), 200.0, delta=0.5)

        y_true = np.zeros(n_samp, dtype=np.float32)
        alt_amps = np.where(np.arange(bt.size) % 2 == 0, 0.25, 0.75)
        _add_kick_and_hat(y_true, sr, bt, kick_amp=0.9, hat_amps=alt_amps)
        _add_kick_and_hat(
            y_true, sr, bt[:-1] + ibi_200, hat_amp=0.35, hat_freq=5500.0, hat_tau=0.005
        )
        env_t, t_t = onset_envelope.compute_attack_onset_envelope(y_true, sr)
        self.assertIs(
            lattice_halftime.maybe_double_halftime_from_onset_envelope(
                grid, env_t, t_t, y=y_true, sr=sr
            ),
            grid,
        )

    def test_multisection_halftime_doubles_with_single_outlier_ibi_via_mad(
        self,
    ) -> None:
        sec1_bt = 0.1 + np.arange(70, dtype=np.float64) * (60.0 / 160.0)
        sec2_start = float(sec1_bt[-1]) + (60.0 / 160.0)
        ibi_80 = 60.0 / 80.0
        ibi_160 = 60.0 / 160.0
        sec2_bt = sec2_start + np.arange(30, dtype=np.float64) * ibi_80
        sec2_bt[10] += 0.012
        self.assertGreater(
            float(np.max(np.diff(sec2_bt)) - np.min(np.diff(sec2_bt))), 0.005
        )
        bt = np.concatenate([sec1_bt, sec2_bt])
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=np.concatenate([sec1_bt[::4], sec2_bt[::4]]),
            bpm=beat_grid.robust_bpm_from_beats(bt),
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        env_times = np.arange(0.0, float(sec2_bt[-1]) + 1.0, 0.002, dtype=np.float64)
        env = _gaussian_env(
            env_times,
            [(sec1_bt, 1.0), (sec2_bt, 1.0), (sec2_bt[:-1] + ibi_160, 0.96)],
            sigma=0.005,
        )
        out = lattice_halftime.maybe_double_halftime_from_onset_envelope(
            grid, env, env_times
        )
        boundary = 0.5 * (float(sec1_bt[-1]) + float(sec2_bt[0]))
        out_sec2 = out.beat_times[out.beat_times >= boundary]
        self.assertEqual(out_sec2.size, 2 * sec2_bt.size - 1)

    def test_should_double_halftime_high_symmetry_companion(self) -> None:
        sr = 22050
        ibi_98_5 = 60.0 / 98.5
        ibi_197 = 60.0 / 197.0
        dur = 36.0
        n_samp = int(round(dur * sr))
        bt = 0.1 + np.arange(int((dur - 0.5) / ibi_98_5), dtype=np.float64) * ibi_98_5
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=bt[::4],
            bpm=98.5,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )

        y_sym = np.zeros(n_samp, dtype=np.float32)
        _add_kick_and_hat(y_sym, sr, bt, kick_amp=0.9, hat_amp=0.65)
        _add_kick_and_hat(y_sym, sr, bt[:-1] + ibi_197, kick_amp=0.45, hat_amp=0.26)
        h_ratio, _ = _highband_peak_ratio(y_sym, sr, 98.5)
        self.assertGreaterEqual(h_ratio, 0.64)
        self.assertLess(h_ratio, 0.78)
        env_s, t_s = onset_envelope.compute_attack_onset_envelope(y_sym, sr)
        doubled = lattice_halftime.maybe_double_halftime_from_onset_envelope(
            grid, env_s, t_s, y=y_sym, sr=sr
        )
        self.assertAlmostEqual(float(doubled.bpm), 197.0, delta=0.5)

        ibi_100 = 60.0 / 100.0
        ibi_200 = 60.0 / 200.0
        bt100 = 0.1 + np.arange(int((dur - 0.5) / ibi_100), dtype=np.float64) * ibi_100
        grid100 = beat_grid.BeatGrid(
            beat_times=bt100,
            downbeat_times=bt100[::4],
            bpm=100.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        y_asym = np.zeros(n_samp, dtype=np.float32)
        alt_amps = np.where(np.arange(bt100.size) % 2 == 0, 0.25, 0.75)
        _add_kick_and_hat(y_asym, sr, bt100, kick_amp=0.9, hat_amps=alt_amps)
        _add_kick_and_hat(
            y_asym,
            sr,
            bt100[:-1] + ibi_200,
            hat_amp=0.30,
            hat_freq=5500.0,
            hat_tau=0.005,
        )
        env_a, t_a = onset_envelope.compute_attack_onset_envelope(y_asym, sr)
        self.assertIs(
            lattice_halftime.maybe_double_halftime_from_onset_envelope(
                grid100, env_a, t_a, y=y_asym, sr=sr
            ),
            grid100,
        )

    def test_halftime_window_track_and_single_section_edge_branches(self) -> None:
        # Short slice (< 64 samples) and non-positive dt.
        env_t = np.arange(0.0, 40.0, 0.01, dtype=np.float64)
        env = np.zeros_like(env_t)
        self.assertFalse(
            lattice_halftime.should_double_halftime_window(
                90.0, env[:20], env_t[:20], [], None, None
            )
        )
        self.assertFalse(
            lattice_halftime.should_double_halftime_window(
                90.0, env[:80], np.zeros(80), [], None, None
            )
        )

        # Highband cache with < 64 frames and with dt_hi == 0.
        ibi_90 = 60.0 / 90.0
        bt_90 = 0.1 + np.arange(40, dtype=np.float64) * ibi_90
        env_hb = _gaussian_env(
            env_t, [(bt_90, 1.0), (bt_90[:-1] + 0.5 * ibi_90, 0.50)], sigma=0.01
        )
        dummy_y = np.zeros(16, dtype=np.float32)
        self.assertFalse(
            lattice_halftime.should_double_halftime_window(
                90.0,
                env_hb,
                env_t,
                [(np.zeros(10), np.linspace(0, 1, 10))],
                dummy_y,
                22050,
            )
        )
        self.assertFalse(
            lattice_halftime.should_double_halftime_window(
                90.0,
                env_hb,
                env_t,
                [(np.zeros(80), np.zeros(80))],
                dummy_y,
                22050,
            )
        )

        # Track checks: empty span mask, zero envelope, active windows rescue.
        self.assertFalse(
            lattice_halftime.should_double_halftime_track(
                90.0, env, env_t, [], None, None, t_lo=100.0, t_hi=200.0
            )
        )
        self.assertFalse(
            lattice_halftime.should_double_halftime_track(
                90.0, env, env_t, [], None, None
            )
        )

        # Build a 60s track where global full-band ratio < 0.90 because 0..10s
        # is silent and 10..20s has strong main beats only, while 20..60s has
        # strong symmetric double-pulses so >=60% of active windows pass.
        env_t60 = np.arange(0.0, 80.0, 0.005, dtype=np.float64)
        bt_60 = 0.1 + np.arange(int(79.0 / ibi_90), dtype=np.float64) * ibi_90
        main_only = bt_60[(bt_60 >= 0.0) & (bt_60 < 14.0)]
        both_zone = bt_60[(bt_60 >= 14.0) & (bt_60 < 60.0)]
        env_win = _gaussian_env(
            env_t60,
            [
                (main_only, 2.0),
                (both_zone, 0.9),
                (both_zone[:-1] + 0.5 * ibi_90, 0.88),
            ],
            sigma=0.008,
        )
        # Put a 20s silent gap at 60..80s so the final [60, 80] window is skipped.
        env_win[env_t60 >= 60.0] = 0.0
        self.assertFalse(
            lattice_halftime.should_double_halftime_window(
                90.0, env_win, env_t60, [], None, None
            )
        )
        self.assertTrue(
            lattice_halftime.should_double_halftime_track(
                90.0, env_win, env_t60, [], None, None
            )
        )

        # Constant-tempo out of BPM range returns input unchanged.
        bt_fast = np.arange(0.1, 25.0, 0.4, dtype=np.float64)
        grid_fast = beat_grid.BeatGrid(
            beat_times=bt_fast,
            downbeat_times=np.zeros(0, dtype=np.float64),
            bpm=150.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        self.assertIs(
            lattice_halftime.maybe_double_halftime_from_onset_envelope(
                grid_fast, env_win, env_t60
            ),
            grid_fast,
        )

        # Variable-tempo grid collapsing to a single section (one outlier beat):
        # both doubled and non-doubled paths.
        ibi_80 = 60.0 / 80.0
        bt_jit = 0.1 + np.arange(36, dtype=np.float64) * ibi_80
        bt_jit[5] += 0.015  # single outlier makes max(ibi)-min(ibi) > 0.005
        grid_jit = beat_grid.BeatGrid(
            beat_times=bt_jit,
            downbeat_times=np.zeros(0, dtype=np.float64),
            bpm=80.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        env_t30 = np.arange(0.0, 30.0, 0.005, dtype=np.float64)
        env_dbl = _gaussian_env(
            env_t30, [(bt_jit, 1.0), (bt_jit[:-1] + 0.5 * ibi_80, 0.96)], sigma=0.008
        )
        out_dbl = lattice_halftime.maybe_double_halftime_from_onset_envelope(
            grid_jit, env_dbl, env_t30
        )
        self.assertAlmostEqual(float(out_dbl.bpm), 160.0, delta=1.0)
        self.assertIs(
            lattice_halftime.maybe_double_halftime_from_onset_envelope(
                grid_jit, np.zeros_like(env_t30), env_t30
            ),
            grid_jit,
        )

        # Multi-section with empty downbeats (both doubled & undoubled sections).
        sec1 = 0.1 + np.arange(65, dtype=np.float64) * (60.0 / 200.0)
        sec2 = float(sec1[-1]) + 0.3 + np.arange(32, dtype=np.float64) * ibi_80
        bt_ms = np.concatenate([sec1, sec2])
        grid_ms = beat_grid.BeatGrid(
            beat_times=bt_ms,
            downbeat_times=np.zeros(0, dtype=np.float64),
            bpm=beat_grid.robust_bpm_from_beats(bt_ms),
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        env_tms = np.arange(0.0, float(sec2[-1]) + 1.0, 0.005, dtype=np.float64)
        env_ms = _gaussian_env(
            env_tms,
            [(sec1, 1.0), (sec2, 1.0), (sec2[:-1] + 0.5 * ibi_80, 0.96)],
            sigma=0.008,
        )
        out_ms = lattice_halftime.maybe_double_halftime_from_onset_envelope(
            grid_ms, env_ms, env_tms
        )
        self.assertEqual(out_ms.downbeat_times.size, 0)
        self.assertGreater(out_ms.n_beats, grid_ms.n_beats)

        # Multi-section with all-negative beat times triggers merged_bt.size < 2 guard.
        sec1_neg = -60.0 + np.arange(65, dtype=np.float64) * (60.0 / 200.0)
        sec2_neg = float(sec1_neg[-1]) + 0.3 + np.arange(32, dtype=np.float64) * ibi_80
        bt_neg = np.concatenate([sec1_neg, sec2_neg])
        grid_neg = beat_grid.BeatGrid(
            beat_times=bt_neg,
            downbeat_times=np.zeros(0, dtype=np.float64),
            bpm=beat_grid.robust_bpm_from_beats(bt_neg),
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        env_tneg = np.arange(-61.0, float(sec2_neg[-1]) + 1.0, 0.005, dtype=np.float64)
        env_neg = _gaussian_env(
            env_tneg,
            [(sec1_neg, 1.0), (sec2_neg, 1.0), (sec2_neg[:-1] + 0.5 * ibi_80, 0.96)],
            sigma=0.008,
        )
        self.assertIs(
            lattice_halftime.maybe_double_halftime_from_onset_envelope(
                grid_neg, env_neg, env_tneg
            ),
            grid_neg,
        )

    def test_above_100_bpm_blocks_low_full_ratio_pop_and_allows_strong_210_halftime(
        self,
    ) -> None:
        sr = 22050
        ibi_108 = 60.0 / 108.0
        ibi_216 = 60.0 / 216.0
        dur = 36.0
        n_samp = int(round(dur * sr))
        bt = 0.1 + np.arange(int((dur - 0.5) / ibi_108), dtype=np.float64) * ibi_108
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=bt[::4],
            bpm=108.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )

        # Pop/duet 108 BPM with moderate half-beat hi-hats (full_ratio < 0.88) must NOT
        # double to 216 BPM even when high-band symmetry is high.
        y_pop = np.zeros(n_samp, dtype=np.float32)
        _add_kick_and_hat(y_pop, sr, bt, kick_amp=0.95, hat_amp=0.45)
        _add_kick_and_hat(y_pop, sr, bt[:-1] + ibi_216, hat_amp=0.38)
        env_p, t_p = onset_envelope.compute_attack_onset_envelope(y_pop, sr)
        self.assertIs(
            lattice_halftime.maybe_double_halftime_from_onset_envelope(
                grid, env_p, t_p, y=y_pop, sr=sr
            ),
            grid,
        )

        # True 216 BPM halftime with near-equal full-band and high-band half-beat
        # pulse (0.88 <= full_ratio < 0.90, h_ratio >= 0.88, sym >= 0.80) still doubles.
        env_t = np.arange(0.0, dur, 0.005, dtype=np.float64)
        env_strong = _gaussian_env(
            env_t, [(bt, 1.0), (bt[:-1] + ibi_216, 0.885)], sigma=0.008
        )
        y_hi = np.zeros(n_samp, dtype=np.float32)
        _add_kick_and_hat(y_hi, sr, bt, hat_amp=0.50)
        _add_kick_and_hat(y_hi, sr, bt[:-1] + ibi_216, hat_amp=0.50)
        self.assertTrue(
            lattice_halftime.should_double_halftime_window(
                108.0, env_strong, env_t, [], y_hi, sr
            )
        )

    def test_doubletime_halving_edge_guards_and_downbeat_fallback(self) -> None:
        # _align_halved_downbeats empty inputs and far-away downbeats fallback.
        halved_bt = np.arange(0.5, 10.5, 0.5, dtype=np.float64)
        self.assertEqual(
            lattice_halftime._align_halved_downbeats(
                halved_bt, np.zeros(0, dtype=np.float64)
            ).size,
            0,
        )
        far_db = lattice_halftime._align_halved_downbeats(
            halved_bt, np.array([0.25, 0.75], dtype=np.float64), inlier_tol_sec=0.01
        )
        np.testing.assert_array_equal(far_db, halved_bt[::4])

        dur = 40.0
        dt = 0.005
        env_t = np.arange(0.0, dur, dt, dtype=np.float64)
        ibi_200 = 60.0 / 200.0
        bt = 0.05 + np.arange(int((dur - 0.5) / ibi_200), dtype=np.float64) * ibi_200
        env_clean = _gaussian_env(env_t, [(bt[0::2], 1.0), (bt[1::2], 0.05)])
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=bt[::8],
            bpm=200.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )

        # 1. Non-positive dt guard (env_times[1] == env_times[0]).
        bad_t = env_t.copy()
        bad_t[1] = bad_t[0]
        self.assertIs(
            lattice_halftime.maybe_halve_doubletime_from_onset_envelope(
                grid, env_clean, bad_t
            ),
            grid,
        )

        # 2. Strong half-beat sub-peak shifted +10ms inside +-2-bin half_win
        #    passes half-tempo comb gain check, then rejects on full_comb_ratio > 0.55.
        env_sub = _gaussian_env(
            env_t, [(bt[0::2], 1.0), (bt[0::2] + ibi_200 + 0.010, 0.70)], sigma=0.004
        )
        self.assertIs(
            lattice_halftime.maybe_halve_doubletime_from_onset_envelope(
                grid, env_sub, env_t
            ),
            grid,
        )

        # 3. Fewer than 12 beats inside [env_times[0], dur] returns unchanged.
        bt_late = 38.0 + np.arange(20, dtype=np.float64) * ibi_200
        grid_late = beat_grid.BeatGrid(
            beat_times=bt_late,
            downbeat_times=bt_late[::4],
            bpm=200.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        self.assertIs(
            lattice_halftime.maybe_halve_doubletime_from_onset_envelope(
                grid_late, env_clean, env_t
            ),
            grid_late,
        )

        # 4. Beats shifted 0.15s off attacks onto uniform floor -> comb passes,
        #    but even/odd samples are equal (parity_ratio ~= 1.0 > 0.45) -> rejects.
        env_floor = 0.05 + env_clean
        bt_off = bt + 0.15
        grid_off = beat_grid.BeatGrid(
            beat_times=bt_off,
            downbeat_times=bt_off[::4],
            bpm=200.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        self.assertIs(
            lattice_halftime.maybe_halve_doubletime_from_onset_envelope(
                grid_off, env_floor, env_t
            ),
            grid_off,
        )

        # 5. Opposite low-band kick parity (kicks on odd beats while full-band env
        #    peaks on even beats) rejects at the low-band verification guard.
        sr = 22050
        y_opp = np.zeros(int(round(dur * sr)), dtype=np.float32)
        _add_kick_and_hat(y_opp, sr, bt[1::2], kick_amp=0.95, hat_amp=0.0)
        self.assertIs(
            lattice_halftime.maybe_halve_doubletime_from_onset_envelope(
                grid, env_clean, env_t, y=y_opp, sr=sr
            ),
            grid,
        )

        # 6. Without audio (y=None), with short audio (t_lo.size < 64), and with
        #    audio covering < 12 beats (bt_lo.size < 12), halving still succeeds
        #    when full-band + quarter checks pass.
        res_no_y = lattice_halftime.maybe_halve_doubletime_from_onset_envelope(
            grid, env_clean, env_t
        )
        self.assertAlmostEqual(float(res_no_y.bpm), 100.0, places=2)

        res_short_y = lattice_halftime.maybe_halve_doubletime_from_onset_envelope(
            grid, env_clean, env_t, y=np.zeros(2048, dtype=np.float32), sr=sr
        )
        self.assertAlmostEqual(float(res_short_y.bpm), 100.0, places=2)

        res_few_lo = lattice_halftime.maybe_halve_doubletime_from_onset_envelope(
            grid, env_clean, env_t, y=np.zeros(sr * 2, dtype=np.float32), sr=sr
        )
        self.assertAlmostEqual(float(res_few_lo.bpm), 100.0, places=2)

        # 6. Quarter checks: empty quarter mask (env_times starts after dur/4),
        #    quiet quarter (< 0.15 * mean_env), quarter with < 2 beats, and
        #    1 disagreeing quarter out of 4 (3/4 = 75% passes) vs 2/4 (fails).
        # 6a. Empty Q0 mask (starting before even beat bt[36]=10.85) + 3 agreeing
        #     quarters (Q1, Q2, Q3) -> skips Q0 and halves cleanly.
        mask_no_q0 = env_t >= 10.80
        res_no_q0 = lattice_halftime.maybe_halve_doubletime_from_onset_envelope(
            grid, env_clean[mask_no_q0], env_t[mask_no_q0]
        )
        self.assertAlmostEqual(float(res_no_q0.bpm), 100.0, places=2)

        # 6b. Quiet Q0 (< 0.15 * mean_env) + 3 agreeing quarters -> skips Q0, halves.
        env_quiet_q0 = env_clean.copy()
        env_quiet_q0[env_t < 10.0] = 0.0
        res_quiet = lattice_halftime.maybe_halve_doubletime_from_onset_envelope(
            grid, env_quiet_q0, env_t
        )
        self.assertAlmostEqual(float(res_quiet.bpm), 100.0, places=2)

        # 6c. 1 disagreeing quarter (Q3 flipped to odd) + 3 agreeing -> 3/4 passes.
        env_q3_flip = env_clean.copy()
        q3_mask = env_t >= 30.0
        bt_q3_odd = bt[1::2][bt[1::2] >= 30.0]
        bt_q3_even = bt[0::2][bt[0::2] >= 30.0]
        env_q3_flip[q3_mask] = _gaussian_env(
            env_t[q3_mask], [(bt_q3_odd, 0.8), (bt_q3_even, 0.05)]
        )
        res_q3 = lattice_halftime.maybe_halve_doubletime_from_onset_envelope(
            grid, env_q3_flip, env_t
        )
        self.assertAlmostEqual(float(res_q3.bpm), 100.0, places=2)

        # 6d. Grid starts at 29.9s (so Q0..Q2 have < 2 beats and Q3 alone has active
        #     beats -> n_active_q < 3 -> rejects).
        bt_q3_only = 29.9 + np.arange(32, dtype=np.float64) * ibi_200
        grid_q3_only = beat_grid.BeatGrid(
            beat_times=bt_q3_only,
            downbeat_times=bt_q3_only[::4],
            bpm=200.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        self.assertIs(
            lattice_halftime.maybe_halve_doubletime_from_onset_envelope(
                grid_q3_only, env_clean, env_t
            ),
            grid_q3_only,
        )


if __name__ == "__main__":
    unittest.main()
