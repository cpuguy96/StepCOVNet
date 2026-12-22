from __future__ import annotations

import unittest

import numpy as np

from stepcovnet import beat_tracking
from stepcovnet.generator import groove_radar


class GrooveRadarTest(unittest.TestCase):
    def test_public_exports_and_empty_or_tail_only_charts(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in groove_radar.__all__))
        for sym in groove_radar.__all__:
            self.assertTrue(hasattr(groove_radar, sym), sym)

        empty = groove_radar.compute_groove_radar([], bpm=120.0)
        self.assertEqual(empty.as_tuple(), (0.0, 0.0, 0.0, 0.0, 0.0))
        self.assertEqual(empty.format_sm(), "0.000,0.000,0.000,0.000,0.000")

        zeros = groove_radar.compute_groove_radar(
            [("0.0", "0000"), ("0.5", "0000")], bpm=120.0
        )
        self.assertEqual(zeros.as_tuple(), (0.0, 0.0, 0.0, 0.0, 0.0))

        tail_only = groove_radar.compute_groove_radar([("0.5", "3000")], bpm=120.0)
        self.assertEqual(tail_only.as_tuple(), (0.0, 0.0, 0.0, 0.0, 0.0))

    def test_reference_quarter_note_chart_at_120_bpm(self) -> None:
        # 21 quarter notes over 10.0 s at 120 BPM (0.5 s/beat):
        # stream = (21 / 10.0) / 7.0 = 0.300
        # peak 4.0 s window holds 8 notes (half-open [t, t+4.0)) -> 8/4.0/10.0 = 0.200
        # air = 0.000, freeze = 0.000, chaos = 0.000
        rows = [(f"{i * 0.5:.3f}", "1000") for i in range(21)]
        radar = groove_radar.compute_groove_radar(rows, bpm=120.0)
        self.assertAlmostEqual(radar.stream, 0.300, delta=0.01)
        self.assertAlmostEqual(radar.voltage, 0.200, delta=0.01)
        self.assertAlmostEqual(radar.air, 0.000, delta=0.01)
        self.assertAlmostEqual(radar.freeze, 0.000, delta=0.01)
        self.assertAlmostEqual(radar.chaos, 0.000, delta=0.01)

    def test_reference_dense_16th_stream_with_jumps_holds_and_chaos(self) -> None:
        # 150 BPM (0.4 s/beat, 0.1 s/16th), 160 notes over 16.0 s:
        # stream >= 1.000 (10 NPS / 7.0 clamped), voltage = 1.000 (10 NPS / 10.0),
        # chaos = 0.500 (half of 16th steps are off the 8th-note grid).
        rows_16th = [(f"{i * 0.1:.3f}", "1000") for i in range(160)]
        r_16th = groove_radar.compute_groove_radar(rows_16th, bpm=150.0)
        self.assertAlmostEqual(r_16th.stream, 1.000, delta=0.01)
        self.assertAlmostEqual(r_16th.voltage, 1.000, delta=0.01)
        self.assertAlmostEqual(r_16th.chaos, 0.500, delta=0.01)

        # Jumps: 11 jumps over 20.0 s (0.55 jps) -> air = 0.55 / (55/60) = 0.600.
        jump_rows = [(f"{i * 2.0:.3f}", "1001") for i in range(11)]
        r_air = groove_radar.compute_groove_radar(jump_rows, bpm=120.0)
        self.assertAlmostEqual(r_air.air, 0.600, delta=0.01)

        # Freeze: hold covers 4 beats out of 16 beats (25% held -> 0.25 / 0.5 = 0.500).
        freeze_rows = [
            ("0.000", "2000"),
            ("2.000", "3000"),
            ("4.000", "0100"),
            ("8.000", "0010"),
        ]
        r_freeze = groove_radar.compute_groove_radar(freeze_rows, bpm=120.0)
        self.assertAlmostEqual(r_freeze.freeze, 0.500, delta=0.01)
        self.assertAlmostEqual(r_freeze.air, 0.000, delta=0.01)

    def test_duplicate_ticks_merged_and_zero_length_hold_and_beat_grid(self) -> None:
        # Unmerged duplicate timestamp forms a single jump row rather than 2 singles.
        dup_rows = [
            ("0.000", "1000"),
            ("0.000", "0001"),
            ("2.000", "2000"),
            ("2.000", "3000"),  # zero-length hold collapses safely
            ("4.000", "4000"),
            ("5.000", "3000"),
        ]
        grid = beat_tracking.BeatGrid(
            beat_times=np.arange(0.0, 6.5, 0.5, dtype=np.float64),
            downbeat_times=np.arange(0.0, 6.5, 2.0, dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        radar = groove_radar.compute_groove_radar(
            dup_rows, bpm=120.0, anchor_time_sec=0.0, beat_grid=grid
        )
        self.assertGreater(radar.stream, 0.0)
        self.assertGreater(radar.voltage, 0.0)
        self.assertGreater(radar.air, 0.0)
        self.assertGreater(radar.freeze, 0.0)
        # Only 1 jump at t=0 over 5.0 s -> 0.2 / (55/60) ≈ 0.218
        self.assertAlmostEqual(radar.air, 0.218, delta=0.01)
        # Roll covers 2 beats out of 10 beats -> 0.2 / 0.5 = 0.400
        self.assertAlmostEqual(radar.freeze, 0.400, delta=0.01)

    def test_non_empty_charts_never_all_zero(self) -> None:
        samples = [
            [("0.5", "0001")],
            [("0.0", "2000"), ("1.0", "3000")],
            [("0.0", "4000")],
            [("0.25", "1001")],
        ]
        for rows in samples:
            radar = groove_radar.compute_groove_radar(rows, bpm=120.0)
            self.assertGreater(
                sum(radar.as_tuple()), 0.0, f"Unexpected all-zero radar for {rows}"
            )
            self.assertNotEqual(radar.format_sm(), "0.000,0.000,0.000,0.000,0.000")
            for val in radar.as_tuple():
                self.assertGreaterEqual(val, 0.0)
                self.assertLessEqual(val, 1.0)

    def test_merge_parity_for_active_tail_head_and_window_fencepost(self) -> None:
        # Active hold closing at 0.500 with colliding "2" on col 0 + tap on col 3:
        # col 0 emits "3" (not a step!), so row is NOT a jump -> air == 0.0.
        rows_parity = [
            ("0.000", "2000"),
            ("0.500", "3000"),
            ("0.500", "2001"),
            ("1.000", "3000"),
        ]
        radar_p = groove_radar.compute_groove_radar(rows_parity, bpm=120.0)
        self.assertEqual(radar_p.air, 0.0)

        # Inactive ["1000", "3000"] still counts as a step (not dropped as tail-only).
        radar_inact = groove_radar.compute_groove_radar(
            [("0.000", "1000"), ("0.000", "3000")], bpm=120.0
        )
        self.assertGreater(radar_inact.stream, 0.0)
        self.assertEqual(radar_inact.freeze, 0.0)

        # Active nested hold head without tail is ignored (does not double-count step).
        radar_nested = groove_radar.compute_groove_radar(
            [("0.000", "2000"), ("0.500", "2000"), ("1.000", "3000")], bpm=120.0
        )
        self.assertAlmostEqual(radar_nested.stream, (1.0 / 1.0) / 7.0, delta=0.001)

        # Lone tap arriving while hold is active is suppressed (matches sm_format 1:1).
        radar_tap_hold = groove_radar.compute_groove_radar(
            [("0.000", "2000"), ("0.500", "1000"), ("1.000", "3000")], bpm=120.0
        )
        self.assertAlmostEqual(radar_tap_hold.stream, (1.0 / 1.0) / 7.0, delta=0.001)
        self.assertAlmostEqual(radar_tap_hold.freeze, 1.0, delta=0.001)

        # Float fencepost regression: uniform 2.0 NPS starting at t0 = 0.03 s must give
        # voltage == 0.200 (8 steps per 4.0 s window), not 0.225 (9 steps).
        rows_fp = [(f"{0.03 + 0.5 * i:.6f}", "1000") for i in range(21)]
        radar_fp = groove_radar.compute_groove_radar(rows_fp, bpm=120.0)
        self.assertAlmostEqual(radar_fp.voltage, 0.200, places=6)

        self.assertEqual(groove_radar._compute_peak_window_nps([], 10.0), 0.0)
