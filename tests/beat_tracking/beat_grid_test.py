from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np
import soundfile as sf

from stepcovnet.beat_tracking import beat_grid


class BeatGridTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in beat_grid.__all__))
        for sym in beat_grid.__all__:
            self.assertTrue(hasattr(beat_grid, sym), sym)

    def test_beat_grid_cleaning_bpm_and_audio_cache(self) -> None:
        raw = np.array([0.0, 0.5, 0.505, 1.0, 1.5, 2.0], dtype=np.float64)
        cleaned = beat_grid.clean_beat_times(raw, min_spacing_sec=0.05)
        self.assertEqual(cleaned.tolist(), [0.0, 0.5, 1.0, 1.5, 2.0])
        self.assertAlmostEqual(
            beat_grid.robust_bpm_from_beats(cleaned), 120.0, places=3
        )

        grid = beat_grid.BeatGrid(
            beat_times=cleaned,
            downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )
        self.assertEqual(grid.n_beats, 5)
        self.assertEqual(grid.per_beat_bpm().shape, (5,))

        with tempfile.TemporaryDirectory() as tmp:
            wav = pathlib.Path(tmp) / "tone.wav"
            sf.write(str(wav), np.zeros(2205, dtype=np.float32), 22050)
            y, sr = beat_grid.load_mono_audio_cached(wav, sr=22050)
            self.assertEqual(sr, 22050)
            self.assertGreater(y.size, 0)

    def test_anchor_times_to_beats_extrapolation_and_sm_bpm_segments(self) -> None:
        bt = np.array([1.0, 1.5, 2.0, 2.5, 3.0], dtype=np.float64)
        no_db = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=np.zeros(0, dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )
        self.assertEqual(no_db.anchor_time_sec, 1.0)
        self.assertEqual(no_db.sm_offset_sec, -1.0)
        # Extrapolate both before bt[0] and after bt[-1].
        mapped = no_db.times_to_beats(np.array([0.5, 1.0, 3.0, 3.5], dtype=np.float64))
        np.testing.assert_allclose(mapped, [-1.0, 0.0, 4.0, 5.0], atol=1e-9)

        # Variable-tempo grid covering idx_0 inside grid, idx_0 >= n-1, and
        # consecutive plateaus whose BPM differs by < 0.05 (merged out).
        var_bt = np.array(
            [0.0, 0.5, 1.0, 1.5, 1.9, 2.3, 2.7, 3.1, 3.5001, 3.9002, 4.3003],
            dtype=np.float64,
        )
        var_grid = beat_grid.BeatGrid(
            beat_times=var_bt,
            downbeat_times=np.zeros(0, dtype=np.float64),
            bpm=135.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        # idx_0 inside the first plateau (hits early break) and final plateau (else).
        segs_first, off_first = var_grid.sm_bpm_segments(anchor_time_sec=0.5)
        self.assertEqual(segs_first[0][0], 0.0)
        self.assertAlmostEqual(off_first, -0.5, places=3)

        segs_mid, off_mid = var_grid.sm_bpm_segments(anchor_time_sec=2.3)
        self.assertEqual(segs_mid[0][0], 0.0)
        self.assertAlmostEqual(off_mid, -2.3, places=3)

        # idx_0 >= n - 1 (anchor beyond final beat).
        segs_end, off_end = var_grid.sm_bpm_segments(anchor_time_sec=5.1)
        self.assertEqual(len(segs_end), 1)
        self.assertAlmostEqual(off_end, -5.1, places=3)

        # idx_0 inside the final plateau (hits the loop-exhaustion else branch).
        segs_last, off_last = var_grid.sm_bpm_segments(anchor_time_sec=4.0)
        self.assertEqual(len(segs_last), 1)
        self.assertAlmostEqual(off_last, -4.0, places=3)

        # Force two adjacent >=4-beat plateaus with nearly identical BPM (< 0.05 diff)
        # by using a tiny max_drift_sec on a slightly perturbed plateau.
        tiny_bt = np.concatenate(
            [
                np.arange(6, dtype=np.float64) * 0.5,
                2.5 + np.arange(1, 7, dtype=np.float64) * 0.4,
                4.9 + np.arange(1, 7, dtype=np.float64) * 0.40005,
            ]
        )
        tiny_grid = beat_grid.BeatGrid(
            beat_times=tiny_bt,
            downbeat_times=np.zeros(0, dtype=np.float64),
            bpm=135.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        segs_dedup, _ = tiny_grid.sm_bpm_segments(max_drift_sec=1e-5)
        for (_, b1), (_, b2) in zip(segs_dedup, segs_dedup[1:], strict=False):
            self.assertGreaterEqual(abs(b2 - b1), 0.05)

    def test_sm_bpm_segments_filters_fast_bursts_slow_spikes_and_whiplash_jumps(
        self,
    ) -> None:
        def _bt_from_bpms(bpms: list[float]) -> np.ndarray:
            return np.concatenate([[0.0], np.cumsum([60.0 / b for b in bpms])])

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
                t += (min(beat, next_beat) - s_beat) * (60.0 / float(s_bpm))
            return t

        # Leading 6-beat >250 BPM double-time burst + oscillating short segments
        # before a steady plateau: zero >250 BPM, zero <100 BPM dips, <5 ms sync.
        brs_bt = _bt_from_bpms(
            [297.0] * 6
            + [362.0, 134.0, 370.0, 253.0]
            + [149.0] * 3
            + [366.0, 150.0, 296.0, 161.0, 77.8, 131.0, 156.0, 156.0]
            + [140.4] * 4
            + [243.9]
            + [157.8] * 6
            + [186.2, 239.0]
            + [165.0] * 40
        )
        g_brs = beat_grid.BeatGrid(
            beat_times=brs_bt,
            downbeat_times=np.zeros(0, dtype=np.float64),
            bpm=165.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        brs_segs, brs_offset = g_brs.sm_bpm_segments(max_drift_sec=0.025)
        self.assertTrue(all(100.0 <= b <= 250.0 for _, b in brs_segs))
        for b_idx in range(36, brs_bt.size):
            self.assertLess(
                abs(_sm_beat_time(float(b_idx), brs_segs, brs_offset) - brs_bt[b_idx]),
                0.005,
            )

        # Leading 2-beat spike before a slow (< lo_b) plateau skips backward projection.
        slow_lead_bt = _bt_from_bpms([320.0, 320.0] + [80.0] * 6 + [160.0] * 24)
        slow_lead_out = beat_grid._filter_transient_bpm_spikes(
            [(0, 2, 320.0), (2, 8, 80.0), (8, 32, 160.0)], slow_lead_bt
        )
        self.assertTrue(all(b <= 250.0 for _, _, b in slow_lead_out))

        # Isolated short whiplash jump inside [lo_b, max_b] (>= 1.35x both neighbors):
        # right-closer (peel >4-beat & absorb 4-beat) and left-closer (peel & absorb).
        for segs_in, bpms_in in (
            (
                [(0, 6, 140.0), (6, 7, 230.0), (7, 15, 160.0)],
                [140.0] * 6 + [230.0] + [160.0] * 8,
            ),
            (
                [(0, 6, 140.0), (6, 7, 230.0), (7, 11, 160.0), (11, 17, 150.0)],
                [140.0] * 6 + [230.0] + [160.0] * 4 + [150.0] * 6,
            ),
            (
                [(0, 8, 160.0), (8, 9, 230.0), (9, 15, 140.0)],
                [160.0] * 8 + [230.0] + [140.0] * 6,
            ),
            (
                [(0, 6, 150.0), (6, 10, 160.0), (10, 11, 230.0), (11, 17, 140.0)],
                [150.0] * 6 + [160.0] * 4 + [230.0] + [140.0] * 6,
            ),
        ):
            out_jump = beat_grid._filter_transient_bpm_spikes(
                segs_in, _bt_from_bpms(bpms_in)
            )
            self.assertLess(max(b for _, _, b in out_jump), 200.0)

        # 2-segment short cluster (total span < 4) whose merged BPM is smooth.
        smooth_pair_out = beat_grid._filter_transient_bpm_spikes(
            [(0, 6, 150.0), (6, 7, 175.0), (7, 8, 130.0), (8, 14, 150.0)],
            _bt_from_bpms([150.0] * 6 + [175.0, 130.0] + [150.0] * 6),
        )
        self.assertEqual(len(smooth_pair_out), 3)

        # 1-beat whiplash spike with ~1.24x / 1.41x neighbor ratios (World is Mine
        # pattern) collapses below the 1-2 beat short-spike threshold (1.18x).
        wim_segs = [
            (0, 6, 153.35),
            (6, 7, 190.12),
            (7, 14, 134.47),
        ]
        wim_bpms = [153.35] * 6 + [190.12] + [134.47] * 7
        wim_out = beat_grid._filter_transient_bpm_spikes(
            wim_segs, _bt_from_bpms(wim_bpms)
        )
        self.assertLess(max(b for _, _, b in wim_out), 175.0)

        # Slow 1-beat spike (< lo_b) absorbs neighbor beats symmetrically.
        slow_mid_out = beat_grid._filter_transient_bpm_spikes(
            [(0, 6, 165.0), (6, 7, 70.0), (7, 13, 165.0)],
            _bt_from_bpms([165.0] * 6 + [70.0] + [165.0] * 6),
        )
        self.assertGreaterEqual(min(b for _, _, b in slow_mid_out), 100.0)

        # Fast >250 spike peeling >=2 beats from 4-beat right and left plateaus.
        peel4_r_out = beat_grid._filter_transient_bpm_spikes(
            [(0, 6, 140.0), (6, 9, 450.0), (9, 13, 180.0), (13, 21, 140.0)],
            _bt_from_bpms([140.0] * 6 + [450.0] * 3 + [180.0] * 4 + [140.0] * 8),
        )
        self.assertTrue(all(b <= 250.0 for _, _, b in peel4_r_out))

        peel4_l_out = beat_grid._filter_transient_bpm_spikes(
            [(0, 8, 140.0), (8, 12, 180.0), (12, 15, 450.0)],
            _bt_from_bpms([140.0] * 8 + [180.0] * 4 + [450.0] * 3),
        )
        self.assertTrue(all(b <= 250.0 for _, _, b in peel4_l_out))

        # Genuine fast-tempo track (med_bpm > 250) preserves transitions untouched
        # with exact beat sync across 260 -> 280 -> 340 BPM.
        fast_bt = _bt_from_bpms([260.0] * 12 + [280.0] * 2 + [340.0] * 12)
        g_fast = beat_grid.BeatGrid(
            beat_times=fast_bt,
            downbeat_times=np.zeros(0, dtype=np.float64),
            bpm=260.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        fast_segs, fast_off = g_fast.sm_bpm_segments(max_drift_sec=0.025)
        self.assertEqual(len(fast_segs), 3)
        for b_idx in range(fast_bt.size):
            self.assertLess(
                abs(_sm_beat_time(float(b_idx), fast_segs, fast_off) - fast_bt[b_idx]),
                0.026,
            )

        # Smooth monotonic multi-step ramp (120 -> 130 -> 145 -> 160 BPM) is
        # preserved untouched (never collapsed into a drifted average).
        ramp_bt = _bt_from_bpms([120.0] * 20 + [130.0] * 3 + [145.0] * 3 + [160.0] * 20)
        g_ramp = beat_grid.BeatGrid(
            beat_times=ramp_bt,
            downbeat_times=np.zeros(0, dtype=np.float64),
            bpm=140.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        ramp_segs, ramp_off = g_ramp.sm_bpm_segments(max_drift_sec=0.025)
        self.assertEqual(len(ramp_segs), 4)
        for b_idx in range(ramp_bt.size):
            self.assertLess(
                abs(_sm_beat_time(float(b_idx), ramp_segs, ramp_off) - ramp_bt[b_idx]),
                0.026,
            )

        # Equal-BPM adjacent short segments exercise the zero-diff continue branch.
        eq_bt = _bt_from_bpms([120.0] * 10 + [135.0] * 2 + [135.0] * 2 + [160.0] * 10)
        eq_out = beat_grid._filter_transient_bpm_spikes(
            [(0, 10, 120.0), (10, 12, 135.0), (12, 14, 135.0), (14, 24, 160.0)], eq_bt
        )
        self.assertEqual(len(eq_out), 4)

        # min_plateau_beats=1 never divides by zero when absorbing 1-beat neighbors.
        one_out = beat_grid._filter_transient_bpm_spikes(
            [(0, 1, 120.0), (1, 2, 300.0)],
            _bt_from_bpms([120.0, 300.0]),
            min_plateau_beats=1,
        )
        self.assertEqual(len(one_out), 1)
        self.assertLessEqual(one_out[0][2], 250.0)

        # Strictly monotonic large tempo step (100 -> 150 -> 220 BPM) is NOT a
        # whiplash extremum and stays preserved with exact beat sync.
        mono_step_bt = _bt_from_bpms([100.0] * 10 + [150.0] * 2 + [220.0] * 10)
        g_mono = beat_grid.BeatGrid(
            beat_times=mono_step_bt,
            downbeat_times=np.zeros(0, dtype=np.float64),
            bpm=150.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        mono_segs, mono_off = g_mono.sm_bpm_segments(max_drift_sec=0.025)
        self.assertEqual(len(mono_segs), 3)
        for b_idx in range(mono_step_bt.size):
            self.assertLess(
                abs(
                    _sm_beat_time(float(b_idx), mono_segs, mono_off)
                    - mono_step_bt[b_idx]
                ),
                0.005,
            )

        # Unflagged >=16-beat >250 BPM fast plateau is NEVER swallowed when a
        # short >250 spike precedes it (peels slower side, or breaks if med==250).
        fast_plat_bt = _bt_from_bpms([120.0] * 100 + [370.0] * 2 + [300.0] * 20)
        fast_plat_out = beat_grid._filter_transient_bpm_spikes(
            [(0, 100, 120.0), (100, 102, 370.0), (102, 122, 300.0)], fast_plat_bt
        )
        self.assertEqual(fast_plat_out[-1], (102, 122, 300.0))
        self.assertLessEqual(fast_plat_out[1][2], 250.0)

        fast_lead_bt = _bt_from_bpms([370.0] * 2 + [300.0] * 20 + [120.0] * 100)
        fast_lead_out = beat_grid._filter_transient_bpm_spikes(
            [(0, 2, 370.0), (2, 22, 300.0), (22, 122, 120.0)], fast_lead_bt
        )
        self.assertEqual(fast_lead_out[1], (2, 22, 300.0))
        self.assertEqual(fast_lead_out[2], (22, 122, 120.0))

        med250_bt = _bt_from_bpms([250.0] * 100 + [370.0] * 2 + [300.0] * 20)
        med250_out = beat_grid._filter_transient_bpm_spikes(
            [(0, 100, 250.0), (100, 102, 370.0), (102, 122, 300.0)], med250_bt
        )
        self.assertEqual(med250_out[0], (0, 100, 250.0))
        self.assertEqual(med250_out[2], (102, 122, 300.0))

        # Peeling a jittered near-250 BPM neighbor must NOT emit a newly-created
        # >250 BPM remainder or strand a trailing >300 BPM spike (left & right paths).
        bt_q_left = np.concatenate(
            [
                np.arange(40, dtype=np.float64) * 0.5,
                np.array(
                    [20.0, 20.232, 20.465, 20.698, 20.964, 21.126, 21.288],
                    dtype=np.float64,
                ),
            ]
        )
        g_q_left = beat_grid.BeatGrid(
            beat_times=bt_q_left,
            downbeat_times=np.zeros(0, dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        q_left_segs, q_left_off = g_q_left.sm_bpm_segments(max_drift_sec=0.025)
        self.assertTrue(all(b <= 250.0 for _, b in q_left_segs))
        self.assertLess(
            abs(
                _sm_beat_time(float(bt_q_left.size - 1), q_left_segs, q_left_off)
                - bt_q_left[-1]
            ),
            0.005,
        )

        # Right-path near-250 neighbor whose first beat is slow (249 -> 255 after peel):
        # absorbed in full so no >250 remainder is created.
        bt_q_right = _bt_from_bpms(
            [120.0] * 15 + [370.0] * 2 + [220.0] + [258.0] * 4 + [120.0] * 20
        )
        q_right_out = beat_grid._filter_transient_bpm_spikes(
            [
                (0, 15, 120.0),
                (15, 17, 370.0),
                (17, 22, beat_grid._seg_bpm_from_times(bt_q_right, 17, 22)),
                (22, 42, 120.0),
            ],
            bt_q_right,
        )
        self.assertTrue(all(b <= 250.0 for _, _, b in q_right_out))

        # Whiplash slow dip flanked by jittered near-250 neighbors absorbs in full
        # rather than emitting a >250 remainder (both right-closer and left-closer).
        bt_jr = _bt_from_bpms(
            [180.0] * 15 + [245.0] * 6 + [170.0] + [225.0] + [255.0] * 4
        )
        jr_out = beat_grid._filter_transient_bpm_spikes(
            [
                (0, 15, 180.0),
                (15, 21, 245.0),
                (21, 22, 170.0),
                (22, 27, beat_grid._seg_bpm_from_times(bt_jr, 22, 27)),
            ],
            bt_jr,
        )
        self.assertTrue(all(b <= 250.0 for _, _, b in jr_out))

        bt_jl = _bt_from_bpms(
            [255.0] * 4 + [225.0] + [170.0] + [245.0] * 6 + [180.0] * 15
        )
        jl_out = beat_grid._filter_transient_bpm_spikes(
            [
                (0, 5, beat_grid._seg_bpm_from_times(bt_jl, 0, 5)),
                (5, 6, 170.0),
                (6, 12, 245.0),
                (12, 27, 180.0),
            ],
            bt_jl,
        )
        self.assertTrue(all(b <= 250.0 for _, _, b in jl_out))

        # Slow-run peel (need_slower=False) absorbs jittered <=250 neighbor in full
        # instead of emitting a brand-new >250 BPM remainder (right & left paths).
        for bpms_slow in (
            [120.0] * 20 + [60.0] + [230.0] + [255.0] * 3 + [120.0] * 20,
            [120.0] * 20 + [255.0] * 3 + [230.0] + [60.0],
        ):
            bt_s = _bt_from_bpms(bpms_slow)
            g_s = beat_grid.BeatGrid(
                beat_times=bt_s,
                downbeat_times=np.zeros(0, dtype=np.float64),
                bpm=120.0,
                tracker=beat_grid.TRACKER_BEAT_THIS,
            )
            segs_s, _ = g_s.sm_bpm_segments(max_drift_sec=0.025)
            self.assertTrue(all(b <= 250.0 for _, b in segs_s))

        # Unflagged >=16-beat >250 BPM plateaus are never peeled by adjacent
        # whiplash dips or slow spikes (and exact 250.0 neighbors absorb cleanly).
        bt_sacred_whip = _bt_from_bpms(
            [120.0] * 50 + [300.0] * 16 + [220.0] + [300.0] * 16
        )
        g_sw = beat_grid.BeatGrid(
            beat_times=bt_sacred_whip,
            downbeat_times=np.zeros(0, dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        sw_segs, _ = g_sw.sm_bpm_segments(max_drift_sec=0.025)
        self.assertEqual(
            [(round(b, 1), round(v, 1)) for b, v in sw_segs],
            [(0.0, 120.0), (50.0, 300.0), (66.0, 220.0), (67.0, 300.0)],
        )

        bt_sacred_slow_r = _bt_from_bpms([120.0] * 50 + [70.0] + [300.0] * 16)
        g_ssr = beat_grid.BeatGrid(
            beat_times=bt_sacred_slow_r,
            downbeat_times=np.zeros(0, dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        ssr_segs, _ = g_ssr.sm_bpm_segments(max_drift_sec=0.025)
        self.assertEqual(round(ssr_segs[-1][0], 1), 51.0)
        self.assertAlmostEqual(ssr_segs[-1][1], 300.0, places=2)

        bt_sacred_slow_l = _bt_from_bpms([120.0] * 50 + [300.0] * 16 + [70.0])
        g_ssl = beat_grid.BeatGrid(
            beat_times=bt_sacred_slow_l,
            downbeat_times=np.zeros(0, dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        ssl_segs, _ = g_ssl.sm_bpm_segments(max_drift_sec=0.025)
        self.assertEqual(round(ssl_segs[1][0], 1), 50.0)
        self.assertEqual(round(ssl_segs[2][0], 1), 66.0)

        # Exact 250.0 BPM jittered neighbor (1 slow beat + 4 beats at 258 BPM
        # averaging exactly 250.0 BPM) absorbs in full rather than emitting 258.0.
        slow_250 = 60.0 / (5.0 * (60.0 / 250.0) - 4.0 * (60.0 / 258.0))
        bt_eq250 = _bt_from_bpms(
            [180.0] * 20 + [250.0] * 6 + [120.0] + [slow_250] + [258.0] * 4
        )
        eq250_out = beat_grid._filter_transient_bpm_spikes(
            [(0, 20, 180.0), (20, 26, 250.0), (26, 27, 120.0), (27, 32, 250.0)],
            bt_eq250,
        )
        self.assertTrue(all(b <= 250.0 + 1e-6 for _, _, b in eq250_out))

    def test_dominant_downbeat_phase_and_anchor_consensus(self) -> None:
        bt = np.arange(0.0, 24.0, 0.5, dtype=np.float64)
        # Local-IBI tolerance: fast 300 BPM (ibi=0.20 -> 0.08s), 120 BPM (0.175s),
        # and slow 60 BPM (ibi=1.0 -> 0.35s)
        bt_fast = np.arange(0.0, 2.0, 0.2, dtype=np.float64)
        _, fast_idx = beat_grid.match_downbeats_to_beats(
            bt_fast, np.array([bt_fast[0] + 0.075, bt_fast[4] + 0.085])
        )
        self.assertEqual(fast_idx.tolist(), [0])
        bt_slow = np.arange(0.0, 24.0, 1.0, dtype=np.float64)
        _, slow_idx = beat_grid.match_downbeats_to_beats(
            bt_slow, np.array([bt_slow[0] + 0.34, bt_slow[4] + 0.36])
        )
        self.assertEqual(slow_idx.tolist(), [0])
        # Slow-BPM match within 0.35s (> 0.08s) succeeds
        self.assertEqual(
            beat_grid.dominant_downbeat_phase_idx(bt_slow, bt_slow[2::4] + 0.25), 2
        )
        # Direct dominant_phase_from_matched_indices edge guards (bounds & dtype)
        self.assertIsNone(
            beat_grid.dominant_phase_from_matched_indices(3, np.array([0]))
        )
        self.assertIsNone(
            beat_grid.dominant_phase_from_matched_indices(8, np.zeros(0, dtype=np.intp))
        )
        self.assertIsNone(
            beat_grid.dominant_phase_from_matched_indices(8, np.array([-1, 100]))
        )
        with self.assertRaises(TypeError):
            beat_grid.dominant_phase_from_matched_indices(
                8, np.array([0.0, 4.0], dtype=np.float64)
            )
        with self.assertRaises(TypeError):
            beat_grid.dominant_phase_from_matched_indices(
                8, np.zeros(0, dtype=np.float64)
            )
        # uint64 values >= 2**63 must be excluded safely without signed wrap
        self.assertIsNone(
            beat_grid.dominant_phase_from_matched_indices(
                8, np.array([np.uint64(1 << 63)], dtype=np.uint64)
            )
        )

        # Edge guards: <4 beats, empty/non-finite/unmatched downbeats
        self.assertIsNone(
            beat_grid.dominant_downbeat_phase_idx(bt[:3], np.array([0.0]))
        )
        self.assertIsNone(beat_grid.dominant_downbeat_phase_idx(bt, np.zeros(0)))
        bad_bt = bt.copy()
        bad_bt[0] = np.nan
        self.assertIsNone(
            beat_grid.dominant_downbeat_phase_idx(bad_bt, np.array([0.5]))
        )
        self.assertIsNone(
            beat_grid.dominant_downbeat_phase_idx(bt, np.array([np.nan, np.inf]))
        )
        self.assertIsNone(beat_grid.dominant_downbeat_phase_idx(bt, np.array([99.0])))

        # Direct match_downbeats_to_beats: sorting, tie-break, tol boundary, unsorted bt
        m_db, m_idx = beat_grid.match_downbeats_to_beats(
            bt, np.array([bt[8], bt[0] + 0.17, bt[4] + 0.18, np.nan])
        )
        self.assertEqual(m_idx.tolist(), [0, 8])
        np.testing.assert_allclose(m_db, [bt[0] + 0.17, bt[8]])
        # Single-beat grid uses _DB_PHASE_MIN_TOL_SEC=0.08
        s_db, s_idx = beat_grid.match_downbeats_to_beats(
            np.array([1.0]), np.array([1.05, 1.20])
        )
        self.assertEqual(s_idx.tolist(), [0])
        np.testing.assert_allclose(s_db, [1.05])
        # Multi-tempo 240 BPM intro (ibi=0.25s) + 60 BPM body (ibi=1.0s):
        # purely local tol (0.35*0.25=0.0875s) rejects bogus early DB at 0.01s
        # (only 2 body DBs so consensus voting cannot rescue a bogus match!)
        bt_multi = np.concatenate(
            [
                0.25 + np.arange(15, dtype=np.float64) * 0.25,
                4.0 + np.arange(40, dtype=np.float64) * 1.0,
            ]
        )
        m_early_db, m_early_idx = beat_grid.match_downbeats_to_beats(
            bt_multi, np.array([0.01])
        )
        self.assertEqual((m_early_db.size, m_early_idx.size), (0, 0))
        g_multi = beat_grid.BeatGrid(
            beat_times=bt_multi,
            downbeat_times=np.concatenate([[0.01], bt_multi[15:23:4]]),
            bpm=60.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        self.assertAlmostEqual(g_multi.anchor_time_sec, 4.0, places=6)
        # Tight spacing (local_ibi=0.10s < 0.16s): 0.5*local_ibi=0.05s cap (<0.08s
        # floor) accepts dist=0.04s and rejects dist=0.07s (0.05 < 0.07 <= 0.08)
        _, cap_idx = beat_grid.match_downbeats_to_beats(
            np.array([0.0, 0.10, 0.60]), np.array([0.04, 0.17])
        )
        self.assertEqual(cap_idx.tolist(), [0])
        # Midpoint tie-break on 0.1s grid and float64 0.06/0.18 midpoint tie left cleanly
        bt_tiny = np.arange(0.0, 1.0, 0.1, dtype=np.float64)
        _, tie_idx = beat_grid.match_downbeats_to_beats(bt_tiny, np.array([0.05]))
        self.assertEqual(tie_idx.tolist(), [0])
        _, fp_idx = beat_grid.match_downbeats_to_beats(
            np.array([0.06, 0.18]), np.array([0.12])
        )
        self.assertEqual(fp_idx.tolist(), [0])
        # Unsorted beat_times returns empty safely
        u_db, u_idx = beat_grid.match_downbeats_to_beats(
            np.array([2.0, 0.0, 1.0, 3.0, 4.0]), np.array([0.0, 1.0])
        )
        self.assertEqual((u_db.size, u_idx.size), (0, 0))

        # Exact vote boundaries: 3 vs 1 (<4) preserves, 4 vs 2 overturns, 5 vs 3 preserves
        self.assertEqual(
            beat_grid.dominant_downbeat_phase_idx(
                bt, np.array([bt[0], bt[2], bt[6], bt[10]])
            ),
            0,
        )
        self.assertEqual(
            beat_grid.dominant_downbeat_phase_idx(
                bt, np.array([bt[0], bt[4], bt[2], bt[6], bt[10], bt[14]])
            ),
            2,
        )
        self.assertEqual(
            beat_grid.dominant_downbeat_phase_idx(
                bt,
                np.array([bt[0], bt[4], bt[8], bt[2], bt[6], bt[10], bt[14], bt[18]]),
            ),
            0,
        )
        # Tied non-db0 phases (votes = [1, 4, 4, 0]) have no unique consensus -> preserve 0
        self.assertEqual(
            beat_grid.dominant_downbeat_phase_idx(
                bt,
                np.array(
                    [bt[0], bt[1], bt[5], bt[9], bt[13], bt[2], bt[6], bt[10], bt[14]]
                ),
            ),
            0,
        )
        # Duplicate downbeats on same beat index cannot inflate vote count
        self.assertEqual(
            beat_grid.dominant_downbeat_phase_idx(
                bt, np.array([bt[0], bt[2], bt[2], bt[2], bt[2]])
            ),
            0,
        )

        # Decisive >=2x body consensus (phase 2 has 11 votes vs phase 0's 1 noisy vote)
        noisy_db = np.concatenate([[bt[0]], bt[6::4]])
        self.assertEqual(beat_grid.dominant_downbeat_phase_idx(bt, noisy_db), 2)
        g_noisy = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=noisy_db,
            bpm=120.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        self.assertAlmostEqual(g_noisy.anchor_time_sec, float(bt[6]), places=6)
        # Overturned when earliest matched downbeat lies deeper (matched_idx[0] == 4 >= 4)
        g_deep = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=np.concatenate([[bt[4]], bt[10::4]]),
            bpm=120.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        self.assertAlmostEqual(g_deep.anchor_time_sec, float(bt[10]), places=6)

        # Ambiguous split (<2x ratio: 4 votes vs 3 votes) preserves downbeat_times[0]
        split_db = np.concatenate([bt[0:12:4], bt[14:30:4]])
        self.assertEqual(beat_grid.dominant_downbeat_phase_idx(bt, split_db), 0)
        g_split = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=split_db,
            bpm=120.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        self.assertAlmostEqual(g_split.anchor_time_sec, float(split_db[0]), places=6)

        # <4 beats with unsorted valid DB returns min; unmatched bogus DB returns bt[0]
        g_short_unsorted = beat_grid.BeatGrid(
            beat_times=bt[:3],
            downbeat_times=np.array([bt[2], bt[0]]),
            bpm=120.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        self.assertAlmostEqual(g_short_unsorted.anchor_time_sec, float(bt[0]), places=6)
        g_short_unmatched = beat_grid.BeatGrid(
            beat_times=bt[:3],
            downbeat_times=np.array([999.0]),
            bpm=120.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        self.assertAlmostEqual(
            g_short_unmatched.anchor_time_sec, float(bt[0]), places=6
        )

        # NaN / unmatched / unsorted downbeat_times never poison anchor_time_sec
        g_nan_lead = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=np.array([np.nan, bt[4], bt[8], bt[12], bt[16]]),
            bpm=120.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        self.assertAlmostEqual(g_nan_lead.anchor_time_sec, float(bt[4]), places=6)
        g_all_nan = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=np.array([np.nan]),
            bpm=120.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        self.assertAlmostEqual(g_all_nan.anchor_time_sec, float(bt[0]), places=6)
        g_unmatched = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=np.array([999.0]),
            bpm=120.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        self.assertAlmostEqual(g_unmatched.anchor_time_sec, float(bt[0]), places=6)
        bt_shift = 0.5 + bt
        g_bogus_early = beat_grid.BeatGrid(
            beat_times=bt_shift,
            downbeat_times=np.array(
                [0.01, bt_shift[4], bt_shift[8], bt_shift[12], bt_shift[16]]
            ),
            bpm=120.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        self.assertAlmostEqual(
            g_bogus_early.anchor_time_sec, float(bt_shift[4]), places=6
        )
        g_unsorted = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=np.array([999.0, bt[0], bt[4], bt[8], bt[12]]),
            bpm=120.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        self.assertAlmostEqual(g_unsorted.anchor_time_sec, float(bt[0]), places=6)


if __name__ == "__main__":
    unittest.main()
