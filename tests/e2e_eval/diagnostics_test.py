"""Public-API tests for stepcovnet.e2e_eval.diagnostics."""

from __future__ import annotations

import unittest

import numpy as np

from stepcovnet import beat_tracking
from stepcovnet.e2e_eval import diagnostics


class DiagnosticsTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in diagnostics.__all__))
        for sym in diagnostics.__all__:
            self.assertTrue(hasattr(diagnostics, sym), sym)

    def test_attribution_quantization_and_perf_profile(self) -> None:
        attr = diagnostics.compute_stage_attribution(
            {
                "e2e": {
                    "ev_f1_20ms": 0.70,
                    "alignment_quality": 0.85,
                    "playability_quality": 0.90,
                    "density_ratio": 1.0,
                },
                "oracle_grid": {
                    "ev_f1_20ms": 0.95,
                    "alignment_quality": 0.85,
                    "playability_quality": 0.90,
                },
                "oracle_onsets": {
                    "ev_f1_20ms": 1.0,
                    "alignment_quality": 0.90,
                    "playability_quality": 0.92,
                },
            }
        )
        self.assertEqual(attr["attribution_scope"], "full_3mode")
        self.assertEqual(attr["primary_bottleneck"], "beat_tracking")

        grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        qstats = diagnostics.compute_sm_quantization_stats(
            np.array([0.5, 1.0], dtype=np.float64), grid
        )
        self.assertEqual(qstats["sm_tick_collisions"], 0)

        prof = diagnostics.build_perf_profile(
            total_eval_s=12.0,
            audio_load_s=0.5,
            beat_track_s=1.0,
            stage1_s=2.0,
            stage2_s=7.0,
            scoring_s=0.5,
            cache_hits=3,
            cache_misses=1,
            n_songs=2,
        )
        self.assertEqual(prof["status"], "PASS")
