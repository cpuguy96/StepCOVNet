from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np
import soundfile as sf

from stepcovnet.beat_tracking import (
    beat_grid,
    lattice,
    lattice_core,
    lattice_halftime,
)


class LatticeTest(unittest.TestCase):
    def test_public_only_all_exports_and_facade_reexports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in lattice.__all__))
        for sym in lattice.__all__:
            self.assertTrue(hasattr(lattice, sym), sym)
        for mod in (lattice_core, lattice_halftime):
            for sym in mod.__all__:
                if sym in lattice.__all__:
                    self.assertIs(getattr(lattice, sym), getattr(mod, sym), sym)

    def test_snap_beats_to_onsets(self) -> None:
        bt = np.arange(0.0, 4.0, 0.5, dtype=np.float64)
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )
        with tempfile.TemporaryDirectory() as tmp:
            wav = pathlib.Path(tmp) / "snap.wav"
            sf.write(str(wav), np.zeros(22050 * 4, dtype=np.float32), 22050)
            snapped = lattice.snap_beats_to_onsets(grid, str(wav))
            self.assertEqual(snapped.n_beats, grid.n_beats)

    def test_refine_constant_bpm_handles_silent_breakdown_quarter_and_jitter(
        self,
    ) -> None:
        rng = np.random.default_rng(7)
        dur = 40.0
        dt = 0.005
        env_times = np.arange(0.0, dur, dt, dtype=np.float64)
        ibi_150 = 60.0 / 150.0
        dist = np.abs(((env_times - 0.1 + 0.5 * ibi_150) % ibi_150) - 0.5 * ibi_150)
        env = 0.05 + 4.0 * np.exp(-((dist / 0.006) ** 2))
        # Silent 10s breakdown occupying all of quarter 2 (10s..20s).
        env[(env_times >= 10.0) & (env_times < 20.0)] = 0.0

        true_bt = np.arange(0.1, dur - 0.2, ibi_150, dtype=np.float64)
        jittered_bt = np.sort(true_bt + rng.uniform(-0.035, 0.035, size=true_bt.size))
        jittered_grid = beat_grid.BeatGrid(
            beat_times=jittered_bt,
            downbeat_times=true_bt[::4],
            bpm=150.01,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        refined = lattice.refine_constant_bpm_from_onset_envelope(
            jittered_grid, env, env_times
        )
        self.assertAlmostEqual(float(refined.bpm), 150.0, delta=0.05)
        self.assertLess(float(np.std(np.diff(refined.beat_times))), 1e-9)

    def test_refine_recovers_shattered_multioctave_grid_and_tail(self) -> None:
        rng = np.random.default_rng(11)
        dur = 120.0
        dt = 0.005
        env_times = np.arange(0.0, dur, dt, dtype=np.float64)
        ibi_250 = 60.0 / 250.0
        ibi_16th = ibi_250 / 4.0
        dist_b = np.abs(((env_times - 0.005 + 0.5 * ibi_250) % ibi_250) - 0.5 * ibi_250)
        dist_16 = np.abs(
            ((env_times - 0.005 + 0.5 * ibi_16th) % ibi_16th) - 0.5 * ibi_16th
        )
        env = (
            0.25
            + 1.6 * np.exp(-((dist_b / 0.006) ** 2))
            + 0.4 * np.exp(-((dist_16 / 0.005) ** 2))
        )

        # Construct shattered 3-octave BeatGrid (120/240/480ms + break-gaps) ending at 110s.
        bt_list = [0.05]
        cur = 0.05
        pattern = [0.120, 0.240, 0.480, 0.240, 0.120, 0.480]
        idx = 0
        while cur < 110.0:
            step = 1.2 if idx % 29 == 14 else pattern[idx % len(pattern)]
            cur += step + float(rng.uniform(-0.004, 0.004))
            if cur <= 110.0:
                bt_list.append(cur)
            idx += 1
        bt = np.asarray(bt_list, dtype=np.float64)
        shattered = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=bt[::4],
            bpm=127.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )

        refined = lattice.refine_constant_bpm_from_onset_envelope(
            shattered, env, env_times
        )
        self.assertAlmostEqual(float(refined.bpm), 250.0, delta=0.1)
        self.assertGreater(float(refined.beat_times[-1]), 119.0)

    def test_refine_preserves_multitempo_grid_with_unaligned_quarters(self) -> None:
        dur = 80.0
        dt = 0.005
        env_times = np.arange(0.0, dur, dt, dtype=np.float64)
        ibi1 = 60.0 / 108.0
        ibi2 = 60.0 / 170.4
        bt1 = np.arange(0.1, 40.0, ibi1, dtype=np.float64)
        bt2 = np.arange(float(bt1[-1]) + ibi2, 78.0, ibi2, dtype=np.float64)
        bt = np.concatenate([bt1, bt2])
        env = np.full_like(env_times, 0.1)
        for t in bt:
            env += 2.0 * np.exp(-0.5 * ((env_times - t) / 0.005) ** 2)
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=bt[::4],
            bpm=170.4,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        out = lattice.refine_constant_bpm_from_onset_envelope(grid, env, env_times)
        self.assertIs(out, grid)

    def test_refine_snaps_drifted_constant_grid_to_integer_bpm_with_weak_quarter(
        self,
    ) -> None:
        dur = 120.0
        dt = 0.005
        env_times = np.arange(0.0, dur, dt, dtype=np.float64)
        ibi_128 = 60.0 / 128.0
        dist = np.abs(((env_times - 0.10 + 0.5 * ibi_128) % ibi_128) - 0.5 * ibi_128)
        # Moderate comb contrast (< 3.0) with a low-contrast breakdown quarter.
        env = 0.35 + 1.85 * np.exp(-((dist / 0.010) ** 2))
        env[(env_times >= 60.0) & (env_times < 90.0)] = 0.35

        drifted_bpm = 127.972
        drifted_ibi = 60.0 / drifted_bpm
        bt = np.arange(0.10, dur - 0.5, drifted_ibi, dtype=np.float64)
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=bt[::4],
            bpm=drifted_bpm,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        refined = lattice.refine_constant_bpm_from_onset_envelope(grid, env, env_times)
        self.assertAlmostEqual(float(refined.bpm), 128.0, places=6)
        self.assertLess(float(np.std(np.diff(refined.beat_times))), 1e-9)

    def test_refine_does_not_nudge_exact_integer_or_genuine_fractional_constant_grid(
        self,
    ) -> None:
        dur = 120.0
        dt = 0.005
        env_times = np.arange(0.0, dur, dt, dtype=np.float64)

        # Case 1: genuine fractional constant tempo (128.05 BPM) stays fractional.
        frac_bpm = 128.05
        frac_ibi = 60.0 / frac_bpm
        dist_f = np.abs(
            ((env_times - 0.10 + 0.5 * frac_ibi) % frac_ibi) - 0.5 * frac_ibi
        )
        env_f = 0.35 + 1.65 * np.exp(-((dist_f / 0.010) ** 2))
        bt_f = np.arange(0.10, dur - 0.5, frac_ibi, dtype=np.float64)
        frac_grid = beat_grid.BeatGrid(
            beat_times=bt_f,
            downbeat_times=bt_f[::4],
            bpm=frac_bpm,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        out_f = lattice.refine_constant_bpm_from_onset_envelope(
            frac_grid, env_f, env_times
        )
        self.assertIs(out_f, frac_grid)

        # Case 2: already-integer grid (128.0 BPM) is never nudged off integer by micro-snap.
        int_ibi = 60.0 / 128.0
        bt_i = np.arange(0.10, dur - 0.5, int_ibi, dtype=np.float64)
        dist_off = np.abs(
            ((env_times - 0.10 + 0.5 * (60.0 / 127.985)) % (60.0 / 127.985))
            - 0.5 * (60.0 / 127.985)
        )
        env_i = 0.50 + 1.10 * np.exp(-((dist_off / 0.012) ** 2))
        int_grid = beat_grid.BeatGrid(
            beat_times=bt_i,
            downbeat_times=bt_i[::4],
            bpm=128.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        out_i = lattice.refine_constant_bpm_from_onset_envelope(
            int_grid, env_i, env_times
        )
        self.assertIs(out_i, int_grid)

        # Case 3a: > 0.04 BPM offset (e.g. 148.055 stop-bridge / 150.066) stays untouched.
        far_bpm = 148.055
        far_ibi = 60.0 / far_bpm
        bt_far = np.arange(0.10, dur - 0.5, far_ibi, dtype=np.float64)
        dist_148 = np.abs(
            ((env_times - 0.10 + 0.5 * (60.0 / 148.0)) % (60.0 / 148.0))
            - 0.5 * (60.0 / 148.0)
        )
        env_148 = 0.50 + 1.40 * np.exp(-((dist_148 / 0.010) ** 2))
        env_148[(env_times >= 60.0) & (env_times < 90.0)] = 0.50
        far_grid = beat_grid.BeatGrid(
            beat_times=bt_far,
            downbeat_times=bt_far[::4],
            bpm=far_bpm,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        self.assertIs(
            lattice.refine_constant_bpm_from_onset_envelope(
                far_grid, env_148, env_times
            ),
            far_grid,
        )

        # Case 3b: only 2/4 aligned quarters stays untouched even when ratio/peak/phase pass.
        dist_150 = np.abs(
            ((env_times - 0.1025 + 0.5 * (60.0 / 150.0)) % (60.0 / 150.0))
            - 0.5 * (60.0 / 150.0)
        )
        bt_2q = np.arange(0.1025, dur - 0.5, 60.0 / 150.035, dtype=np.float64)
        env_2q = 0.20 + 2.50 * np.exp(-((dist_150 / 0.010) ** 2))
        env_2q[(env_times >= 30.0) & (env_times < 90.0)] = 0.20
        grid_2q = beat_grid.BeatGrid(
            beat_times=bt_2q,
            downbeat_times=bt_2q[::4],
            bpm=150.035,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        self.assertIs(
            lattice.refine_constant_bpm_from_onset_envelope(grid_2q, env_2q, env_times),
            grid_2q,
        )

        # Case 3c: flat non-silent breakdown quarters near phase=0 must NOT count as
        # aligned quarters (q_ratio == 1.0 < min_q_ratio=1.50).
        ibi_128_flat = 60.0 / 128.0
        dist_flat = np.abs(
            ((env_times - 0.002 + 0.5 * ibi_128_flat) % ibi_128_flat)
            - 0.5 * ibi_128_flat
        )
        env_flat = 0.50 + 4.00 * np.exp(-((dist_flat / 0.010) ** 2))
        env_flat[(env_times >= 30.0) & (env_times < 90.0)] = 0.50
        bt_flat = np.arange(0.002, dur - 0.5, 60.0 / 127.97, dtype=np.float64)
        grid_flat = beat_grid.BeatGrid(
            beat_times=bt_flat,
            downbeat_times=bt_flat[::4],
            bpm=127.97,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        self.assertIs(
            lattice.refine_constant_bpm_from_onset_envelope(
                grid_flat, env_flat, env_times
            ),
            grid_flat,
        )

    def test_refine_blocks_half_beat_flip_boundary_clamp_and_handles_exact_120bpm(
        self,
    ) -> None:
        dur = 120.0
        dt = 0.005
        env_times = np.arange(0.0, dur, dt, dtype=np.float64)

        # 1. Half-beat flip straddling +-0.5*ibi branch cut (signed median ~= 0,
        #    median(|resid|) ~= 0.48*ibi, while ratio/peak/quarters all pass).
        ibi_128 = 60.0 / 128.0
        dist_128 = np.abs(
            ((env_times - 0.10 + 0.5 * ibi_128) % ibi_128) - 0.5 * ibi_128
        )
        env_128 = 0.25 + 2.25 * np.exp(-((dist_128 / 0.010) ** 2))
        env_128[(env_times >= 60.0) & (env_times < 90.0)] = 0.25
        _, int_anchor_128, _, _ = lattice_core.onset_comb_score(
            env_128, env_times, dt, 128.0, dur, check_quarters=False
        )
        ibi_dr = 60.0 / 127.96
        n_beats = int((dur - 1.0) / ibi_dr)
        if n_beats % 2 == 1:
            n_beats -= 1
        k_mid = n_beats // 2
        t_prev = int_anchor_128 + (k_mid + 0.5) * ibi_128 - 0.5 * (ibi_dr - ibi_128)
        bt_half = (
            t_prev
            - (k_mid - 1) * ibi_dr
            + np.arange(n_beats, dtype=np.float64) * ibi_dr
        )
        phase_resid = bt_half - (
            int_anchor_128 + np.rint((bt_half - int_anchor_128) / ibi_128) * ibi_128
        )
        self.assertLess(abs(float(np.median(phase_resid))), 0.02 * ibi_128)
        self.assertGreater(float(np.median(np.abs(phase_resid))), 0.45 * ibi_128)
        half_grid = beat_grid.BeatGrid(
            beat_times=bt_half,
            downbeat_times=bt_half[::4],
            bpm=127.96,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        self.assertIs(
            lattice.refine_constant_bpm_from_onset_envelope(
                half_grid, env_128, env_times
            ),
            half_grid,
        )

        # 2. Boundary near 250 BPM: true audio at 250.025 BPM (where 250.0 passes
        #    ratio/quarters/phase under a [60, 250] clamp) must NOT clamp to 250.0.
        dur_b = 110.0
        env_times_b = np.arange(0.0, dur_b, dt, dtype=np.float64)
        ibi_250_025 = 60.0 / 250.025
        dist_250 = np.abs(
            ((env_times_b - 0.10 + 0.5 * ibi_250_025) % ibi_250_025) - 0.5 * ibi_250_025
        )
        env_250 = 0.20 + 2.50 * np.exp(-((dist_250 / 0.008) ** 2))
        env_250[(env_times_b >= 55.0) & (env_times_b < 82.5)] = 0.20
        bt_249 = np.arange(0.10, dur_b - 0.5, 60.0 / 249.965, dtype=np.float64)
        bnd_grid = beat_grid.BeatGrid(
            beat_times=bt_249,
            downbeat_times=bt_249[::4],
            bpm=249.965,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        self.assertIs(
            lattice.refine_constant_bpm_from_onset_envelope(
                bnd_grid, env_250, env_times_b
            ),
            bnd_grid,
        )

        # 3. Exact dt=0.005 multiples (120.0 & 240.0 BPM) near phase=0 must snap
        #    without IEEE-754 modulo binning aliasing, and IEEE-754 lower boundary
        #    150.015 (abs diff 0.014999999999986) must snap.
        for exact_bpm, drifted_bpm, phase in (
            (120.0, 119.96, 0.0),
            (120.0, 119.96, 0.0025),
            (240.0, 239.96, 0.0),
        ):
            ibi_ex = 60.0 / exact_bpm
            dist_ex = np.abs(
                ((env_times - phase + 0.5 * ibi_ex) % ibi_ex) - 0.5 * ibi_ex
            )
            env_ex = 0.30 + 2.00 * np.exp(-((dist_ex / 0.006) ** 2))
            env_ex[(env_times >= 60.0) & (env_times < 90.0)] = 0.30
            bt_dr = np.arange(phase, dur - 0.5, 60.0 / drifted_bpm, dtype=np.float64)
            grid_ex = beat_grid.BeatGrid(
                beat_times=bt_dr,
                downbeat_times=bt_dr[::4],
                bpm=drifted_bpm,
                tracker=beat_grid.TRACKER_BEAT_THIS,
            )
            out_ex = lattice.refine_constant_bpm_from_onset_envelope(
                grid_ex, env_ex, env_times
            )
            self.assertAlmostEqual(float(out_ex.bpm), exact_bpm, places=6)

        dur_low = 180.0
        env_times_low = np.arange(0.0, dur_low, dt, dtype=np.float64)
        ibi_150 = 60.0 / 150.0
        dist_150_low = np.abs(
            ((env_times_low - 0.10 + 0.5 * ibi_150) % ibi_150) - 0.5 * ibi_150
        )
        env_150_low = 0.30 + 2.20 * np.exp(-((dist_150_low / 0.010) ** 2))
        env_150_low[(env_times_low >= 90.0) & (env_times_low < 135.0)] = 0.30
        bt_150_015 = np.arange(0.10, dur_low - 0.5, 60.0 / 150.015, dtype=np.float64)
        grid_150_low = beat_grid.BeatGrid(
            beat_times=bt_150_015,
            downbeat_times=bt_150_015[::4],
            bpm=150.015,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        out_150_low = lattice.refine_constant_bpm_from_onset_envelope(
            grid_150_low, env_150_low, env_times_low
        )
        self.assertAlmostEqual(float(out_150_low.bpm), 150.0, places=6)


if __name__ == "__main__":
    unittest.main()
