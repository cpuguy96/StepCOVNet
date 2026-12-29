from __future__ import annotations

import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import soundfile as sf

from stepcovnet import beat_tracking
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

    def test_refine_snaps_decisive_integer_bpm_with_soft_quarter_and_offbeat_intro(
        self,
    ) -> None:
        dur = 120.0
        dt = 0.002
        env_times = np.arange(0.0, dur, dt, dtype=np.float64)
        ibi_128 = 60.0 / 128.0
        d_on = np.abs(((env_times - 0.31 + 0.5 * ibi_128) % ibi_128) - 0.5 * ibi_128)
        d_off = np.abs(
            ((env_times - (0.31 + 0.5 * ibi_128) + 0.5 * ibi_128) % ibi_128)
            - 0.5 * ibi_128
        )
        # Q3 & Q4 sharp on-beat (> 3.0 ratio); Q1 offbeat-dominant; Q2 soft breakdown.
        env = 0.25 + 4.5 * np.exp(-((d_on / 0.008) ** 2))
        q1 = env_times < 30.0
        env[q1] = (
            0.25
            + 1.0 * np.exp(-((d_on[q1] / 0.008) ** 2))
            + 1.6 * np.exp(-((d_off[q1] / 0.008) ** 2))
        )
        q2 = (env_times >= 30.0) & (env_times < 60.0)
        # Calibrate Q2 so its peak-to-mean contrast sits in [1.35, 1.50).
        env[q2] = 0.80 + 0.42 * np.exp(-((d_on[q2] / 0.025) ** 2))

        drifted_bpm = 127.962
        drifted_ibi = 60.0 / drifted_bpm
        bt = np.arange(0.282, dur - 0.5, drifted_ibi, dtype=np.float64)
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

    def test_refine_and_shattered_recovery_edge_branches(self) -> None:
        dur = 40.0
        dt = 0.005
        env_times = np.arange(0.0, dur, dt, dtype=np.float64)
        flat_env = np.full_like(env_times, 0.5)

        # Short env / non-positive dt / out-of-range duration or BPM.
        bt_16 = np.arange(0.1, 8.1, 0.5, dtype=np.float64)
        grid_16 = beat_grid.BeatGrid(
            beat_times=bt_16,
            downbeat_times=bt_16[::4],
            bpm=120.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        self.assertIs(
            lattice.refine_constant_bpm_from_onset_envelope(
                grid_16, flat_env, env_times[:20]
            ),
            grid_16,
        )
        self.assertIs(
            lattice.refine_constant_bpm_from_onset_envelope(
                grid_16, flat_env, env_times[:100]
            ),
            grid_16,
        )
        self.assertIs(
            lattice.refine_constant_bpm_from_onset_envelope(
                grid_16, flat_env, np.full(100, 30.0)
            ),
            grid_16,
        )
        # 16 beats -> ibis.size == 15 < 16 triggers early return in shattered recovery.
        self.assertIs(
            lattice.refine_constant_bpm_from_onset_envelope(
                grid_16, flat_env, env_times
            ),
            grid_16,
        )

        # Out-of-range int_bpm (> 250) in _maybe_snap_constant_grid_integer_bpm.
        bt_250 = np.arange(0.1, 30.0, 60.0 / 249.98, dtype=np.float64)
        grid_250_5 = beat_grid.BeatGrid(
            beat_times=bt_250,
            downbeat_times=bt_250[::4],
            bpm=250.5,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        self.assertIs(
            lattice.refine_constant_bpm_from_onset_envelope(
                grid_250_5, flat_env, env_times
            ),
            grid_250_5,
        )

        # Constant grid with bpm=249.97 where peak is 250.0 with ratio < 2.40 (line 184).
        grid_249 = beat_grid.BeatGrid(
            beat_times=bt_250,
            downbeat_times=bt_250[::4],
            bpm=249.97,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        with mock.patch.object(
            lattice_core,
            "onset_comb_score",
            side_effect=lambda _env, _t, _dt, bpm, _d, check_quarters=True: (
                (2.0, 0.1, 4, 2.0) if abs(bpm - 250.0) < 1e-3 else (1.5, 0.1, 4, 1.5)
            ),
            autospec=True,
        ):
            self.assertIs(
                lattice.refine_constant_bpm_from_onset_envelope(
                    grid_249, flat_env, env_times
                ),
                grid_249,
            )

        # Shattered grid with med_ibi <= 1e-6 (synthetic manual BeatGrid).
        tiny_bt = np.arange(0.0, 20.0 * 5e-7, 5e-7, dtype=np.float64)
        grid_tiny_ibi = beat_grid.BeatGrid(
            beat_times=tiny_bt,
            downbeat_times=np.zeros(0, dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        self.assertIs(
            lattice.refine_constant_bpm_from_onset_envelope(
                grid_tiny_ibi, flat_env, env_times
            ),
            grid_tiny_ibi,
        )

        # Shattered grid at cur_bpm=125.0 (mult=2.0 -> 250.0 in range) with a
        # fractional true BPM (125.4) so int snapping is skipped and mult=2.0
        # is evaluated after mult=1.0.
        rng = np.random.default_rng(19)
        dur_s = 60.0
        et_s = np.arange(0.0, dur_s, dt, dtype=np.float64)
        ibi_true = 60.0 / 125.4
        dist_s = np.abs(((et_s - 0.1 + 0.5 * ibi_true) % ibi_true) - 0.5 * ibi_true)
        env_s = 0.20 + 2.0 * np.exp(-((dist_s / 0.006) ** 2))
        pat = [0.15, 0.48, 0.96, 0.24, 0.15, 0.96]
        bt_list = [0.05]
        cur = 0.05
        idx = 0
        while cur < 55.0:
            cur += pat[idx % len(pat)] + float(rng.uniform(-0.005, 0.005))
            bt_list.append(cur)
            idx += 1
        bt_s = np.asarray(bt_list, dtype=np.float64)
        grid_s = beat_grid.BeatGrid(
            beat_times=bt_s,
            downbeat_times=bt_s[::4],
            bpm=125.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        # Also test non-recoverable shattered grid with flat envelope -> unchanged.
        self.assertIs(
            lattice.refine_constant_bpm_from_onset_envelope(
                grid_s, np.full_like(et_s, 0.5), et_s
            ),
            grid_s,
        )
        # Recover fractional tempo (skips integer snap branch 95->102).
        rec = lattice.refine_constant_bpm_from_onset_envelope(grid_s, env_s, et_s)
        self.assertAlmostEqual(float(rec.bpm), 125.4, delta=0.2)

        # Trigger int_bpm candidate near b_fine whose score is < 0.97 * r_fine.
        with mock.patch.object(
            lattice_core,
            "onset_comb_score",
            side_effect=lambda _env, _t, _dt, bpm, _d, check_quarters=True: (
                (1.0, 0.1, 1, 1.0)
                if abs(bpm - 125.0) < 1e-6
                else (
                    (2.5, 0.1, 4, 2.0)
                    if abs(bpm - 125.025) < 0.012
                    else (
                        (2.0, 0.1, 1, 1.0)
                        if abs(bpm - 125.05) < 0.012
                        else (1.0, 0.1, 1, 1.0)
                    )
                )
            ),
            autospec=True,
        ):
            rec_mock = lattice.refine_constant_bpm_from_onset_envelope(
                grid_s, env_s, et_s
            )
            self.assertIsNot(rec_mock, grid_s)

        # Shattered grid with cur_bpm=150.0 (mult=2.0 -> 300 > 260 is skipped, line 73;
        # no candidate passes -> returns beat_grid unchanged, line 111).
        grid_s150 = beat_grid.BeatGrid(
            beat_times=bt_s,
            downbeat_times=bt_s[::4],
            bpm=150.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        with mock.patch.object(
            lattice_core,
            "onset_comb_score",
            return_value=(1.0, 0.1, 0, 0.0),
            autospec=True,
        ):
            self.assertIs(
                lattice.refine_constant_bpm_from_onset_envelope(
                    grid_s150, np.full_like(et_s, 0.5), et_s
                ),
                grid_s150,
            )

        # Trigger shattered recovery with mult=1.0 and mult=2.0 both passing where
        # mult=2.0 does NOT beat mult=1.0 (107->70).
        with mock.patch.object(
            lattice_core,
            "onset_comb_score",
            side_effect=lambda _env, _t, _dt, bpm, _d, check_quarters=True: (
                (1.0, 0.1, 1, 1.0)
                if abs(bpm - 125.0) < 1e-6
                else (
                    (2.6, 0.1, 4, 2.0)
                    if abs(bpm - 125.025) < 0.012
                    else (
                        (2.0, 0.1, 1, 1.0)
                        if abs(bpm - 125.05) < 0.012
                        else (
                            (2.2, 0.1, 4, 1.5)
                            if abs(bpm - 250.0) < 1.0
                            else (1.0, 0.1, 1, 1.0)
                        )
                    )
                )
            ),
            autospec=True,
        ):
            rec_m1 = lattice.refine_constant_bpm_from_onset_envelope(
                grid_s, env_s, et_s
            )
            self.assertAlmostEqual(float(rec_m1.bpm), 125.025, delta=0.1)

    def test_snap_beats_to_onsets_sections_flags_and_shift_floor(self) -> None:
        # max_shift_ms <= 0 returns input unchanged.
        bt_simple = np.arange(0.1, 4.1, 0.5, dtype=np.float64)
        grid_s = beat_grid.BeatGrid(
            beat_times=bt_simple,
            downbeat_times=bt_simple[::4],
            bpm=120.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        self.assertIs(
            lattice.snap_beats_to_onsets(grid_s, "unused.wav", max_shift_ms=0.0),
            grid_s,
        )

        # Build a two-section variable-tempo beat grid with opposing phase offsets.
        sec1 = 0.2 + np.arange(20, dtype=np.float64) * 0.50
        sec2 = float(sec1[-1]) + 0.35 + np.arange(20, dtype=np.float64) * 0.35
        bt_var = np.concatenate([sec1, sec2])
        db_var = np.concatenate([sec1[::4], sec2[::4]])
        grid_var = beat_grid.BeatGrid(
            beat_times=bt_var,
            downbeat_times=db_var,
            bpm=beat_grid.robust_bpm_from_beats(bt_var),
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        env_t = np.arange(0.0, float(sec2[-1]) + 1.0, 0.001, dtype=np.float64)
        env = np.zeros_like(env_t)
        for t in sec1:
            env += np.exp(-0.5 * ((env_t - (t + 0.015)) / 0.002) ** 2)
        for t in sec2:
            env += np.exp(-0.5 * ((env_t - (t - 0.015)) / 0.002) ** 2)

        env_zero = np.zeros_like(env_t)
        for t in bt_var:
            env_zero += np.exp(-0.5 * ((env_t - t) / 0.002) ** 2)

        with mock.patch.object(
            beat_grid,
            "load_mono_audio_cached",
            return_value=(np.zeros(22050, dtype=np.float32), 22050),
            autospec=True,
        ):
            with mock.patch.object(
                beat_tracking,
                "compute_attack_onset_envelope",
                return_value=(env, env_t),
                autospec=True,
            ):
                # per_section=True shifts each section independently (with downbeats).
                snapped_sec = lattice.snap_beats_to_onsets(
                    grid_var, "var.wav", per_section=True, refine_tempo=False
                )
                self.assertAlmostEqual(
                    float(snapped_sec.beat_times[0] - sec1[0]), 0.015, delta=0.002
                )
                self.assertAlmostEqual(
                    float(snapped_sec.beat_times[20] - sec2[0]), -0.015, delta=0.002
                )

                # per_section=True with empty downbeats still succeeds.
                grid_var_nodb = beat_grid.BeatGrid(
                    beat_times=bt_var,
                    downbeat_times=np.zeros(0, dtype=np.float64),
                    bpm=grid_var.bpm,
                    tracker=beat_grid.TRACKER_BEAT_THIS,
                )
                snapped_nodb = lattice.snap_beats_to_onsets(
                    grid_var_nodb, "var.wav", per_section=True, refine_tempo=False
                )
                self.assertEqual(snapped_nodb.downbeat_times.size, 0)

                # per_section=True with downbeats only in section 1 (section 2 empty).
                grid_var_db1 = beat_grid.BeatGrid(
                    beat_times=bt_var,
                    downbeat_times=sec1[::4],
                    bpm=grid_var.bpm,
                    tracker=beat_grid.TRACKER_BEAT_THIS,
                )
                snapped_db1 = lattice.snap_beats_to_onsets(
                    grid_var_db1, "var.wav", per_section=True, refine_tempo=False
                )
                self.assertGreater(snapped_db1.downbeat_times.size, 0)

                # per_section=True on variable grid that collapses to 1 section.
                bt_1sec = np.arange(0.2, 10.2, 0.5, dtype=np.float64)
                bt_1sec[5] += 0.015
                grid_1sec = beat_grid.BeatGrid(
                    beat_times=bt_1sec,
                    downbeat_times=bt_1sec[::4],
                    bpm=120.0,
                    tracker=beat_grid.TRACKER_BEAT_THIS,
                )
                snapped_1sec = lattice.snap_beats_to_onsets(
                    grid_1sec, "1sec.wav", per_section=True, refine_tempo=False
                )
                self.assertEqual(snapped_1sec.n_beats, grid_1sec.n_beats)

                # per_section=False skips per-section path and runs global snap.
                snapped_glob = lattice.snap_beats_to_onsets(
                    grid_var, "var.wav", per_section=False, refine_tempo=False
                )
                self.assertEqual(snapped_glob.n_beats, grid_var.n_beats)

            # per_section=True and global with zero shift return input unchanged.
            grid_s_zero = beat_grid.BeatGrid(
                beat_times=bt_var[:8],
                downbeat_times=bt_var[:8:4],
                bpm=120.0,
                tracker=beat_grid.TRACKER_BEAT_THIS,
            )
            with mock.patch.object(
                beat_tracking,
                "compute_attack_onset_envelope",
                return_value=(env_zero, env_t),
                autospec=True,
            ):
                self.assertIs(
                    lattice.snap_beats_to_onsets(
                        grid_var, "var.wav", per_section=True, refine_tempo=False
                    ),
                    grid_var,
                )
                self.assertIs(
                    lattice.snap_beats_to_onsets(
                        grid_s_zero, "s.wav", refine_tempo=False
                    ),
                    grid_s_zero,
                )

            # Shift floor: 2 beats at 0.008 and 0.015 shifted by -0.030 -> both < -0.005.
            bt_edge = np.array([0.008, 0.015], dtype=np.float64)
            env_edge = np.exp(-0.5 * ((env_t - 0.0) / 0.001) ** 2)
            with mock.patch.object(
                beat_tracking,
                "compute_attack_onset_envelope",
                return_value=(env_edge, env_t),
                autospec=True,
            ):
                for db_edge in (
                    np.array([0.008], dtype=np.float64),
                    np.zeros(0, dtype=np.float64),
                ):
                    grid_edge = beat_grid.BeatGrid(
                        beat_times=bt_edge,
                        downbeat_times=db_edge,
                        bpm=120.0,
                        tracker=beat_grid.TRACKER_BEAT_THIS,
                    )
                    snapped_edge = lattice.snap_beats_to_onsets(
                        grid_edge, "edge.wav", refine_tempo=False
                    )
                    self.assertEqual(snapped_edge.n_beats, 2)
                    self.assertGreaterEqual(float(snapped_edge.beat_times[0]), 0.0)

            # per_section=True when cleaned_bt drops below 2 beats falls through.
            bt_var_neg = bt_var - 20.0
            grid_var_neg = beat_grid.BeatGrid(
                beat_times=bt_var_neg,
                downbeat_times=np.zeros(0, dtype=np.float64),
                bpm=grid_var.bpm,
                tracker=beat_grid.TRACKER_BEAT_THIS,
            )
            env_t_neg = np.arange(-21.0, float(bt_var_neg[-1]) + 1.0, 0.001)
            env_neg = np.zeros_like(env_t_neg)
            for t in bt_var_neg:
                env_neg += np.exp(-0.5 * ((env_t_neg - (t + 0.015)) / 0.002) ** 2)
            with mock.patch.object(
                beat_tracking,
                "compute_attack_onset_envelope",
                return_value=(env_neg, env_t_neg),
                autospec=True,
            ):
                snapped_neg = lattice.snap_beats_to_onsets(
                    grid_var_neg, "neg.wav", per_section=True, refine_tempo=False
                )
                self.assertEqual(snapped_neg.n_beats, grid_var_neg.n_beats)

            # per_section=True where sec_db shifts negative (sec_db = sec_db[>=0]).
            bt_var_0 = bt_var - float(bt_var[0])
            db_var_0 = np.array([0.0], dtype=np.float64)
            grid_var_0 = beat_grid.BeatGrid(
                beat_times=bt_var_0,
                downbeat_times=db_var_0,
                bpm=grid_var.bpm,
                tracker=beat_grid.TRACKER_BEAT_THIS,
            )
            env_t0 = np.arange(0.0, float(bt_var_0[-1]) + 1.0, 0.001)
            env_0 = np.zeros_like(env_t0)
            for t in bt_var_0[:20]:
                env_0 += np.exp(-0.5 * ((env_t0 - (t - 0.015)) / 0.002) ** 2)
            for t in bt_var_0[20:]:
                env_0 += np.exp(-0.5 * ((env_t0 - (t + 0.015)) / 0.002) ** 2)
            with mock.patch.object(
                beat_tracking,
                "compute_attack_onset_envelope",
                return_value=(env_0, env_t0),
                autospec=True,
            ):
                snapped_0 = lattice.snap_beats_to_onsets(
                    grid_var_0, "zero.wav", per_section=True, refine_tempo=False
                )
                # Beat 0 at 0.0 shifted to -0.015 is dropped; parity-preserving
                # downbeats anchor onto original Beat 4 (index 3 of kept beats).
                self.assertGreater(snapped_0.downbeat_times.size, 0)
                self.assertAlmostEqual(
                    float(snapped_0.anchor_time_sec),
                    float(snapped_0.beat_times[3]),
                    places=9,
                )

    def test_snap_beats_to_onsets_preserves_beat_zero_parity_on_dropped_leading_beats(
        self,
    ) -> None:
        # 196 BPM half-note chart with negative oracle leading beat (-0.14 s),
        # modeling tijdmachine: omitting Beat 0 must NOT flip odd/even parity.
        ibi_196 = 60.0 / 196.0
        bt_neg = -0.14 + np.arange(24, dtype=np.float64) * ibi_196
        env_t = np.arange(-0.2, float(bt_neg[-1]) + 0.5, 0.001, dtype=np.float64)
        env_m4 = np.zeros_like(env_t)
        for t in bt_neg:
            env_m4 += np.exp(-0.5 * ((env_t - (t - 0.004)) / 0.0015) ** 2)

        with mock.patch.object(
            beat_grid,
            "load_mono_audio_cached",
            return_value=(np.zeros(22050, dtype=np.float32), 22050),
            autospec=True,
        ):
            with mock.patch.object(
                beat_tracking,
                "compute_attack_onset_envelope",
                return_value=(env_m4, env_t),
                autospec=True,
            ):
                # Case 1: Empty downbeats + 1 dropped negative beat -> anchor on Beat 4.
                grid_neg_nodb = beat_grid.BeatGrid(
                    beat_times=bt_neg,
                    downbeat_times=np.zeros(0, dtype=np.float64),
                    bpm=196.0,
                    tracker=beat_grid.TRACKER_BEAT_THIS,
                )
                snapped = lattice.snap_beats_to_onsets(
                    grid_neg_nodb, "tijd.wav", refine_tempo=False
                )
                self.assertGreaterEqual(float(snapped.beat_times[0]), 0.0)
                self.assertAlmostEqual(
                    float(snapped.anchor_time_sec),
                    float(bt_neg[4] - 0.004),
                    delta=0.001,
                )
                # Every even original beat (0, 2, 4, ...) maps to an even beat index.
                mapped_even = snapped.times_to_beats(bt_neg[4::2] - 0.004)
                np.testing.assert_allclose(
                    np.mod(np.rint(mapped_even), 2), 0.0, atol=1e-9
                )

                # Case 2: Only Beat 0 in downbeats (dropped) -> reconstructed mod-4 phase.
                grid_neg_db0 = beat_grid.BeatGrid(
                    beat_times=bt_neg,
                    downbeat_times=np.array([bt_neg[0]], dtype=np.float64),
                    bpm=196.0,
                    tracker=beat_grid.TRACKER_BEAT_THIS,
                )
                snapped_db0 = lattice.snap_beats_to_onsets(
                    grid_neg_db0, "tijd_db0.wav", refine_tempo=False
                )
                self.assertAlmostEqual(
                    float(snapped_db0.anchor_time_sec),
                    float(bt_neg[4] - 0.004),
                    delta=0.001,
                )

            # Case 3: Beat 0 sits at +0.002 s and shifts -0.004 s -> clamped to 0.0.
            bt_near0 = 0.002 + np.arange(16, dtype=np.float64) * ibi_196
            env_near0 = np.zeros_like(env_t)
            for t in bt_near0:
                env_near0 += np.exp(-0.5 * ((env_t - (t - 0.004)) / 0.0015) ** 2)
            with mock.patch.object(
                beat_tracking,
                "compute_attack_onset_envelope",
                return_value=(env_near0, env_t),
                autospec=True,
            ):
                grid_near0 = beat_grid.BeatGrid(
                    beat_times=bt_near0,
                    downbeat_times=bt_near0[::4],
                    bpm=196.0,
                    tracker=beat_grid.TRACKER_BEAT_THIS,
                )
                snapped_near0 = lattice.snap_beats_to_onsets(
                    grid_near0, "near0.wav", refine_tempo=False
                )
                self.assertEqual(snapped_near0.n_beats, grid_near0.n_beats)
                self.assertEqual(float(snapped_near0.beat_times[0]), 0.0)
                self.assertEqual(float(snapped_near0.downbeat_times[0]), 0.0)
                # Uniform lift preserves exact ibi[0] across the whole grid.
                np.testing.assert_allclose(
                    np.diff(snapped_near0.beat_times), ibi_196, atol=1e-12
                )

            # Case 3b: Constant 120.000 BPM with Beat 0 shifted into [-tol, 0) keeps
            # exact 0.500 s IBIs and [(0.0, 120.0)] in sm_bpm_segments() (no 120.031 drift).
            bt_120 = 0.002 + np.arange(16, dtype=np.float64) * 0.5
            env_120 = np.zeros_like(env_t)
            for t in bt_120:
                env_120 += np.exp(-0.5 * ((env_t - (t - 0.004)) / 0.0015) ** 2)
            with mock.patch.object(
                beat_tracking,
                "compute_attack_onset_envelope",
                return_value=(env_120, env_t),
                autospec=True,
            ):
                grid_120 = beat_grid.BeatGrid(
                    beat_times=bt_120,
                    downbeat_times=bt_120[::4],
                    bpm=120.0,
                    tracker=beat_grid.TRACKER_BEAT_THIS,
                )
                snapped_120 = lattice.snap_beats_to_onsets(
                    grid_120, "const120.wav", refine_tempo=False
                )
                self.assertEqual(float(snapped_120.beat_times[0]), 0.0)
                np.testing.assert_allclose(
                    np.diff(snapped_120.beat_times), 0.5, atol=1e-12
                )
                segs, _offset = snapped_120.sm_bpm_segments()
                self.assertEqual(len(segs), 1)
                self.assertAlmostEqual(segs[0][1], 120.0, places=6)

            # Case 3c: Global snap path cleans near-duplicate beats (< 50 ms spacing).
            bt_dup = np.array([0.10, 0.12, 0.60, 1.10, 1.60], dtype=np.float64)
            env_dup = np.zeros_like(env_t)
            for t in bt_dup:
                env_dup += np.exp(-0.5 * ((env_t - (t + 0.005)) / 0.0015) ** 2)
            with mock.patch.object(
                beat_tracking,
                "compute_attack_onset_envelope",
                return_value=(env_dup, env_t),
                autospec=True,
            ):
                grid_dup = beat_grid.BeatGrid(
                    beat_times=bt_dup,
                    downbeat_times=np.array([0.10], dtype=np.float64),
                    bpm=120.0,
                    tracker=beat_grid.TRACKER_BEAT_THIS,
                )
                snapped_dup = lattice.snap_beats_to_onsets(
                    grid_dup, "dup.wav", refine_tempo=False
                )
                self.assertEqual(snapped_dup.n_beats, 4)
                self.assertTrue(np.all(np.diff(snapped_dup.beat_times) > 0.05))

            # Case 3d: Stray negative pre-beat before a near-zero Beat 0 drops the
            # stray beat while lifting Beat 0 uniformly to 0.0 with exact IBI.
            bt_stray = -0.498 + np.arange(10, dtype=np.float64) * 0.5
            env_stray = np.zeros_like(env_t)
            for t in bt_stray[1:]:
                env_stray += np.exp(-0.5 * ((env_t - (t - 0.004)) / 0.0015) ** 2)
            with mock.patch.object(
                beat_tracking,
                "compute_attack_onset_envelope",
                return_value=(env_stray, env_t),
                autospec=True,
            ):
                grid_stray = beat_grid.BeatGrid(
                    beat_times=bt_stray,
                    downbeat_times=np.zeros(0, dtype=np.float64),
                    bpm=120.0,
                    tracker=beat_grid.TRACKER_BEAT_THIS,
                )
                snapped_stray = lattice.snap_beats_to_onsets(
                    grid_stray, "stray.wav", refine_tempo=False
                )
                self.assertEqual(float(snapped_stray.beat_times[0]), 0.0)
                np.testing.assert_allclose(
                    np.diff(snapped_stray.beat_times), 0.5, atol=1e-12
                )

            # Case 4: 4 dropped leading beats (0 mod 4) preserves parity with no DBs.
            bt_drop4 = -1.6 + np.arange(12, dtype=np.float64) * 0.5
            env_d4 = np.zeros_like(env_t)
            for t in bt_drop4[4:]:
                env_d4 += np.exp(-0.5 * ((env_t - (t - 0.004)) / 0.0015) ** 2)
            with mock.patch.object(
                beat_tracking,
                "compute_attack_onset_envelope",
                return_value=(env_d4, env_t),
                autospec=True,
            ):
                grid_d4 = beat_grid.BeatGrid(
                    beat_times=bt_drop4,
                    downbeat_times=np.zeros(0, dtype=np.float64),
                    bpm=120.0,
                    tracker=beat_grid.TRACKER_BEAT_THIS,
                )
                snapped_d4 = lattice.snap_beats_to_onsets(
                    grid_d4, "drop4.wav", refine_tempo=False
                )
                self.assertEqual(snapped_d4.downbeat_times.size, 0)
                self.assertAlmostEqual(
                    float(snapped_d4.beat_times[0]),
                    float(bt_drop4[4] - 0.004),
                    delta=0.001,
                )

            # Case 5: Short 3-beat grid dropping 1 beat falls back to mod-2 parity
            # (keeps Beat 2 as anchor); 2-beat drop with 2 kept (0 mod 2) stays empty.
            bt_short3 = np.array([-0.14, 0.20, 0.50], dtype=np.float64)
            env_s3 = np.exp(-0.5 * ((env_t - 0.196) / 0.0015) ** 2) + np.exp(
                -0.5 * ((env_t - 0.496) / 0.0015) ** 2
            )
            with mock.patch.object(
                beat_tracking,
                "compute_attack_onset_envelope",
                return_value=(env_s3, env_t),
                autospec=True,
            ):
                grid_s3 = beat_grid.BeatGrid(
                    beat_times=bt_short3,
                    downbeat_times=np.zeros(0, dtype=np.float64),
                    bpm=200.0,
                    tracker=beat_grid.TRACKER_BEAT_THIS,
                )
                snapped_s3 = lattice.snap_beats_to_onsets(
                    grid_s3, "short3.wav", refine_tempo=False
                )
                self.assertAlmostEqual(
                    float(snapped_s3.anchor_time_sec),
                    float(bt_short3[2] - 0.004),
                    delta=0.001,
                )

                bt_short4 = np.array([-0.60, -0.30, 0.20, 0.50], dtype=np.float64)
                grid_s4 = beat_grid.BeatGrid(
                    beat_times=bt_short4,
                    downbeat_times=np.zeros(0, dtype=np.float64),
                    bpm=200.0,
                    tracker=beat_grid.TRACKER_BEAT_THIS,
                )
                snapped_s4 = lattice.snap_beats_to_onsets(
                    grid_s4, "short4.wav", refine_tempo=False
                )
                self.assertEqual(snapped_s4.downbeat_times.size, 0)

    def test_integer_snap_soft_quarter_rejections_and_post_octave_refines(
        self,
    ) -> None:
        dur = 120.0
        dt = 0.005
        env_times = np.arange(0.0, dur, dt, dtype=np.float64)
        ibi_128 = 60.0 / 128.0
        dist_128 = np.abs(
            ((env_times - 0.10 + 0.5 * ibi_128) % ibi_128) - 0.5 * ibi_128
        )
        # 1. Weak 3rd quarter (ratio < 1.35) fails soft-quarter check even when
        #    integer tempo sits at the local comb peak with strong contrast gain.
        env_soft_fail = 0.50 + 6.00 * np.exp(-((dist_128 / 0.008) ** 2))
        env_soft_fail[(env_times >= 60.0) & (env_times < 90.0)] = 0.50 + 0.10 * np.exp(
            -((dist_128[(env_times >= 60.0) & (env_times < 90.0)] / 0.008) ** 2)
        )
        env_soft_fail[(env_times >= 90.0)] = 0.50
        bt_12796 = np.arange(0.10, dur - 0.5, 60.0 / 127.96, dtype=np.float64)
        grid_soft = beat_grid.BeatGrid(
            beat_times=bt_12796,
            downbeat_times=bt_12796[::4],
            bpm=127.96,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        self.assertIs(
            lattice.refine_constant_bpm_from_onset_envelope(
                grid_soft, env_soft_fail, env_times
            ),
            grid_soft,
        )

        # 2. Weak 3rd quarter (ratio < 1.50) rejected when 2.40 <= int_ratio < 3.0
        #    (passes earlier 2.40 ratio check but fails the 3.0 soft-quarter bar).
        env_low_gain = 1.00 + 4.00 * np.exp(-((dist_128 / 0.008) ** 2))
        env_low_gain[(env_times >= 60.0) & (env_times < 90.0)] = 1.00 + 0.50 * np.exp(
            -((dist_128[(env_times >= 60.0) & (env_times < 90.0)] / 0.008) ** 2)
        )
        env_low_gain[(env_times >= 90.0)] = 1.00
        self.assertIs(
            lattice.refine_constant_bpm_from_onset_envelope(
                grid_soft, env_low_gain, env_times
            ),
            grid_soft,
        )

        # 2b. Fewer than 3 active quarters (Q2 & Q3 silent -> n_active_q == 2 < 3)
        #     rejects integer snap cleanly at the active-quarter guard.
        env_two_q = 0.50 + 6.00 * np.exp(-((dist_128 / 0.008) ** 2))
        env_two_q[env_times >= 60.0] = 0.0
        self.assertIs(
            lattice.refine_constant_bpm_from_onset_envelope(
                grid_soft, env_two_q, env_times
            ),
            grid_soft,
        )

        # 3. snap_beats_to_onsets runs post-octave constant-BPM refine when
        #    halftime doubling or doubletime halving triggers.
        sr = 22050
        y_dummy = np.zeros(sr * 2, dtype=np.float32)
        bt_half = np.arange(0.1, 40.0, 60.0 / 90.0, dtype=np.float64)
        bt_dbl = np.arange(0.1, 40.0, 60.0 / 180.0, dtype=np.float64)
        grid_half = beat_grid.BeatGrid(
            beat_times=bt_half,
            downbeat_times=bt_half[::4],
            bpm=90.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        grid_dbl = beat_grid.BeatGrid(
            beat_times=bt_dbl,
            downbeat_times=bt_dbl[::4],
            bpm=180.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        env_t2 = np.arange(0.0, 40.0, 0.005, dtype=np.float64)
        env_v2 = np.ones_like(env_t2)
        with (
            mock.patch.object(
                beat_grid,
                "load_mono_audio_cached",
                return_value=(y_dummy, sr),
                autospec=True,
            ),
            mock.patch.object(
                beat_tracking,
                "compute_attack_onset_envelope",
                return_value=(env_v2, env_t2),
                autospec=True,
            ),
            mock.patch.object(
                lattice.lattice_halftime,
                "maybe_double_halftime_from_onset_envelope",
                return_value=grid_dbl,
                autospec=True,
            ),
        ):
            out_doubled = lattice.snap_beats_to_onsets(
                grid_half, "dbl.wav", refine_tempo=True
            )
            self.assertAlmostEqual(float(out_doubled.bpm), 180.0, places=2)

        with (
            mock.patch.object(
                beat_grid,
                "load_mono_audio_cached",
                return_value=(y_dummy, sr),
                autospec=True,
            ),
            mock.patch.object(
                beat_tracking,
                "compute_attack_onset_envelope",
                return_value=(env_v2, env_t2),
                autospec=True,
            ),
            mock.patch.object(
                lattice.lattice_halftime,
                "maybe_double_halftime_from_onset_envelope",
                side_effect=lambda g, *_a, **_kw: g,
                autospec=True,
            ),
            mock.patch.object(
                lattice.lattice_halftime,
                "maybe_halve_doubletime_from_onset_envelope",
                return_value=grid_half,
                autospec=True,
            ),
        ):
            out_halved = lattice.snap_beats_to_onsets(
                grid_dbl, "hlv.wav", refine_tempo=True
            )
            self.assertAlmostEqual(float(out_halved.bpm), 90.0, places=2)


if __name__ == "__main__":
    unittest.main()
