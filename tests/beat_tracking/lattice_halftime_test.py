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


if __name__ == "__main__":
    unittest.main()
