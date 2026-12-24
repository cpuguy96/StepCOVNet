from __future__ import annotations

import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import soundfile as sf

from stepcovnet.beat_tracking import beat_grid, regularize


class RegularizeTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in regularize.__all__))
        for sym in regularize.__all__:
            self.assertTrue(hasattr(regularize, sym), sym)

    def test_regularize_grid_and_estimate_beats(self) -> None:
        bt = np.arange(0.0, 4.0, 0.5, dtype=np.float64) + 0.002
        db = np.array([0.0, 2.0], dtype=np.float64)
        self.assertGreater(regularize.harmonic_ibi_fraction(np.diff(bt), 0.5), 0.9)

        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=db,
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )
        reg = regularize.regularize_beat_grid(grid, audio_duration_sec=4.0)
        self.assertGreater(reg.n_beats, 4)

        with tempfile.TemporaryDirectory() as tmp:
            wav = pathlib.Path(tmp) / "est.wav"
            sr = 22050
            y = np.zeros(sr * 4, dtype=np.float32)
            for t in np.arange(0.0, 4.0, 0.5):
                y[int(t * sr) : int(t * sr) + 64] = 0.8
            sf.write(str(wav), y, sr)
            with mock.patch.object(
                regularize.backends,
                "estimate_beats_librosa",
                return_value=grid,
                autospec=True,
            ) as mock_librosa:
                est = regularize.estimate_beats(
                    str(wav),
                    tracker=beat_grid.TRACKER_LIBROSA,
                    snap_to_onsets=False,
                    regularize_tempo=True,
                )
            mock_librosa.assert_called_once_with(str(wav))
            self.assertAlmostEqual(est.bpm, 120.0, delta=1.0)

    def test_regularize_recovers_global_lattice_with_localized_spur_burst(
        self,
    ) -> None:
        # 148 BPM steady song with a localized 16-26s burst of spurious extra
        # detections (inflating raw beat count so raw inlier fraction < 0.85,
        # while lattice coverage >= 0.85).
        ibi = 60.0 / 148.0
        true_bt = 0.25 + np.arange(320, dtype=np.float64) * ibi
        spurs = np.array(
            [true_bt[k] + offset for k in range(40, 65) for offset in (-0.09, 0.09)],
            dtype=np.float64,
        )
        raw_bt = np.sort(np.concatenate([true_bt, spurs]))
        grid = beat_grid.BeatGrid(
            beat_times=raw_bt,
            downbeat_times=true_bt[::4],
            bpm=151.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        reg = regularize.regularize_beat_grid(
            grid, audio_duration_sec=float(true_bt[-1]) + 0.5
        )
        self.assertLess(float(np.std(np.diff(reg.beat_times))), 1e-9)
        self.assertAlmostEqual(reg.bpm, 148.0, delta=0.15)

    def test_regularize_folds_double_time_global_grid_below_250_bpm(self) -> None:
        ibi_225 = 60.0 / 225.0
        true_225 = 0.4 + np.arange(80, dtype=np.float64) * ibi_225
        dbl_450 = 0.4 + np.arange(160, dtype=np.float64) * (0.5 * ibi_225)
        grid = beat_grid.BeatGrid(
            beat_times=dbl_450,
            downbeat_times=true_225[::4],
            bpm=450.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        reg = regularize.regularize_beat_grid(grid)
        self.assertAlmostEqual(reg.bpm, 225.0, places=3)
        self.assertLess(float(np.std(np.diff(reg.beat_times))), 1e-9)

    def test_regularize_recovers_constant_bpm_with_9s_breakdown_and_jitter(
        self,
    ) -> None:
        rng = np.random.default_rng(17)
        ibi_150 = 60.0 / 150.0
        true_150 = 0.2 + np.arange(260, dtype=np.float64) * ibi_150

        # 1. Single 9.3s silence breakdown gap (beats 90..113 dropped) + ±40ms jitter
        #    causing strict 35ms@85% check to fail on raw beats.
        keep = np.ones(true_150.size, dtype=bool)
        keep[90:113] = False
        jittered = true_150[keep] + rng.uniform(-0.042, 0.042, size=int(np.sum(keep)))
        raw_bd = np.sort(jittered)
        grid_bd = beat_grid.BeatGrid(
            beat_times=raw_bd,
            downbeat_times=true_150[keep][::4],
            bpm=150.25,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        self.assertGreater(float(np.max(np.diff(raw_bd))), 9.0)
        reg_bd = regularize.regularize_beat_grid(
            grid_bd, audio_duration_sec=float(true_150[-1]) + 0.5
        )
        self.assertLess(float(np.std(np.diff(reg_bd.beat_times))), 1e-9)
        self.assertLess(float(np.max(np.diff(reg_bd.beat_times))), 0.45)
        self.assertAlmostEqual(reg_bd.bpm, 150.0, delta=0.25)

        # 2. Pervasive ±40ms jitter + occasional double-hits/misses across full track.
        noisy = true_150 + rng.uniform(-0.042, 0.042, size=true_150.size)
        spurs = np.array([true_150[k] + 0.14 for k in range(20, 45)], dtype=np.float64)
        raw_jit = np.sort(np.concatenate([noisy, spurs]))
        grid_jit = beat_grid.BeatGrid(
            beat_times=raw_jit,
            downbeat_times=true_150[::4],
            bpm=150.3,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        reg_jit = regularize.regularize_beat_grid(
            grid_jit, audio_duration_sec=float(true_150[-1]) + 0.5
        )
        self.assertLess(float(np.std(np.diff(reg_jit.beat_times))), 1e-9)
        self.assertAlmostEqual(reg_jit.bpm, 150.0, delta=0.25)

    def test_regularize_preserves_two_tempo_and_rubato_songs(self) -> None:
        rng = np.random.default_rng(29)
        # 1. Genuine two-tempo song: 120 BPM (80 beats) -> 160 BPM (80 beats) with
        #    small jitter must NOT collapse to a single BPM.
        sec1 = 0.2 + np.arange(80, dtype=np.float64) * (60.0 / 120.0)
        sec2 = (
            sec1[-1] + (60.0 / 160.0) + np.arange(80, dtype=np.float64) * (60.0 / 160.0)
        )
        bt_two = np.sort(
            np.concatenate([sec1, sec2])
            + rng.normal(0.0, 0.010, size=sec1.size + sec2.size)
        )
        grid_two = beat_grid.BeatGrid(
            beat_times=bt_two,
            downbeat_times=np.concatenate([sec1[::4], sec2[::4]]),
            bpm=140.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        reg_two = regularize.regularize_beat_grid(grid_two)
        segs, _ = reg_two.sm_bpm_segments()
        self.assertGreaterEqual(len(segs), 2)
        seg_bpms = [b for _, b in segs]
        self.assertTrue(any(abs(b - 120.0) < 1.0 for b in seg_bpms))
        self.assertTrue(any(abs(b - 160.0) < 1.0 for b in seg_bpms))

        # 2. Continuous rubato song (smooth 110 -> 140 BPM drift): must NOT collapse
        #    to a single constant-BPM lattice.
        bpms = np.linspace(110.0, 140.0, 120, dtype=np.float64)
        ibis_rub = 60.0 / bpms
        bt_rub = np.concatenate([[0.2], 0.2 + np.cumsum(ibis_rub)])
        grid_rub = beat_grid.BeatGrid(
            beat_times=bt_rub,
            downbeat_times=bt_rub[::4],
            bpm=125.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        reg_rub = regularize.regularize_beat_grid(grid_rub)
        self.assertGreater(float(np.std(np.diff(reg_rub.beat_times))), 0.015)

    def test_regularize_dominant_steady_half_with_drifted_second_half(self) -> None:
        rng = np.random.default_rng(31)
        ibi_100 = 60.0 / 100.0
        true_100 = 0.2 + np.arange(212, dtype=np.float64) * ibi_100

        # 1. Dominant steady first ~69% (147 beats >= 0.90 inliers) + drifted final
        #    ~31% (beats 147..212 drifting ~100ms -> loose_frac ~ 0.69 < 0.80,
        #    inlier_mask[mid:] < 0.70): must regularize globally to 100.0 BPM.
        bt_drift = true_100.copy()
        bt_drift[:147] += rng.uniform(-0.006, 0.006, size=147)
        bt_drift[147:] += 0.11 + rng.uniform(-0.025, 0.025, size=bt_drift.size - 147)
        grid_drift = beat_grid.BeatGrid(
            beat_times=np.sort(bt_drift),
            downbeat_times=true_100[::4],
            bpm=100.2,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        fit = regularize.fit_outlier_trimmed_global_lattice(grid_drift.beat_times)
        self.assertIsNotNone(fit)
        reg_drift = regularize.regularize_beat_grid(
            grid_drift, audio_duration_sec=float(true_100[-1]) + 0.5
        )
        self.assertAlmostEqual(reg_drift.bpm, 100.0, delta=0.1)
        self.assertLess(float(np.std(np.diff(reg_drift.beat_times))), 1e-9)

        # 2. Half-and-half split (50% clean steady + 50% drifted -> loose_frac < 0.65):
        #    must piecewise-regularize the clean half instead of returning raw grid.
        bt_half = 0.2 + np.arange(160, dtype=np.float64) * ibi_100
        bt_half[:80] += rng.uniform(-0.005, 0.005, size=80)
        bt_half[80:] += 0.14 + rng.uniform(-0.030, 0.030, size=80)
        grid_half = beat_grid.BeatGrid(
            beat_times=np.sort(bt_half),
            downbeat_times=bt_half[:80:4],
            bpm=100.2,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        reg_half = regularize.regularize_beat_grid(grid_half)
        self.assertIsNot(reg_half, grid_half)
        first_ibis = np.diff(reg_half.beat_times[:75])
        self.assertLess(float(np.std(first_ibis)), 1e-6)

    def test_piecewise_section_seam_stitching_eliminates_bridge_slowdown(self) -> None:
        # Simulate Neutrino's 150 -> 205 BPM jump with 1 overhang beat and 3 dropped beats.
        ibi_150 = 60.0 / 150.0
        ibi_205 = 60.0 / 205.0
        sec1 = (
            0.001 + np.arange(130, dtype=np.float64) * ibi_150
        )  # beats 0..129 (beat 128 @ 51.201s)
        sec2_start = (
            float(sec1[128]) + 4.0 * ibi_205 + 0.003
        )  # 3ms phase diff, 3 missing beats
        sec2 = sec2_start + np.arange(80, dtype=np.float64) * ibi_205

        stitched_1, stitched_2 = regularize.lattice_fit.stitch_piecewise_section_seam(
            sec1, sec2
        )
        merged = np.concatenate([stitched_1, stitched_2])
        ibis = np.diff(merged)
        bpms = 60.0 / ibis
        # No spurious ~77.5 BPM slowdown beat; only exact 150.0 and 205.0 BPM intervals!
        self.assertGreater(float(np.min(bpms)), 149.5)
        self.assertAlmostEqual(float(bpms[127]), 150.0, places=3)
        self.assertAlmostEqual(float(bpms[128]), 205.0, places=3)
        self.assertEqual(
            len(stitched_1), 129
        )  # beats 0..128 (trimmed overhang beat 129)
        self.assertEqual(len(stitched_2), 83)  # prepended 3 missing 205 BPM beats


if __name__ == "__main__":
    unittest.main()
