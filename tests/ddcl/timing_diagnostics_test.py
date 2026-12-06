"""Mirrored fast unit tests for ``stepcovnet.ddcl.timing_diagnostics``."""

from __future__ import annotations

import unittest

import numpy as np

from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.ddcl import datasets, evaluation, slots, timing_diagnostics


class TimingDiagnosticsModuleTest(unittest.TestCase):
    def test_public_all_and_facade_reexports(self) -> None:
        self.assertTrue(
            all(not sym.startswith("_") for sym in timing_diagnostics.__all__)
        )
        for sym in timing_diagnostics.__all__:
            self.assertTrue(hasattr(timing_diagnostics, sym), msg=sym)
            self.assertTrue(hasattr(evaluation, sym), msg=sym)

    def test_top_k_masks_drift_and_diagnose_from_predictions(self) -> None:
        scores = np.array([[0.9, 0.2, 0.4], [0.1, 0.8, 0.3]], dtype=np.float64)
        tgt = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        flat_k = timing_diagnostics.top_k_mask_flat(scores, 2)
        self.assertEqual(int(flat_k.sum()), 2)
        beat_k = timing_diagnostics.top_k_mask_per_beat(scores, tgt)
        np.testing.assert_allclose(beat_k, tgt)
        self.assertEqual(timing_diagnostics.mean_abs_beat_rank_drift(tgt, tgt), 0.0)

        bpm_segments = (prep_models.BpmSegment(start_beat=0.0, bpm=120.0),)
        gt_times = np.array([0.0, 0.25, 0.5], dtype=np.float64)
        slots_tgt = slots.times_to_slot_matrix(gt_times, 0.0, bpm_segments)
        n_beats = int(slots_tgt.shape[0])
        chart = datasets.DdclChart(
            song_key="pack/song",
            difficulty="challenge",
            meter=8,
            beat_audio=np.zeros((n_beats, 4, 4, 3), dtype=np.float32),
            stream=np.zeros((n_beats, 2), dtype=np.float32),
            slots=slots_tgt,
            memlen=1,
            bpm_segments=bpm_segments,
            gt_times_sec=gt_times,
        )
        preds = [slots_tgt.copy()]
        res = timing_diagnostics.diagnose_timing_from_predictions(
            [chart], preds, threshold=0.5, thresholds=(0.5,), seed=42
        )
        self.assertIn("raw", res.conditions)
        self.assertAlmostEqual(res.conditions["raw"].micro_event_f1, 1.0, places=5)
