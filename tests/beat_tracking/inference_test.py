"""Public-API tests for stepcovnet.beat_tracking.inference."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet import beat_tracking
from stepcovnet.beat_tracking import beat_grid, inference
from stepcovnet.itgpt import arch_families


class InferenceTest(unittest.TestCase):
    def test_public_only_all_exports_and_compat(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in inference.__all__))
        for sym in inference.__all__:
            self.assertTrue(hasattr(inference, sym), sym)
        self.assertTrue(all(not s.startswith("_") for s in beat_tracking.__all__))
        self.assertTrue(hasattr(beat_tracking, "_predict_itgpt_onsets_for_mert"))
        self.assertFalse(hasattr(beat_tracking, "librosa"))

    def test_phase_alignment_and_predict_onsets_for_mert(self) -> None:
        bt = np.arange(0.0, 4.0, 0.5, dtype=np.float64)
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=np.array([0.5, 2.5], dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )
        mert = np.zeros((8, 24, 16), dtype=np.float32)
        trim_s, pad_l, aligned_g, shift_s = inference.compute_downbeat_phase_adjustment(
            8, grid
        )
        self.assertEqual(trim_s, 1)
        self.assertEqual(pad_l, 0)
        self.assertEqual(aligned_g.n_beats, 7)
        self.assertIsNone(shift_s)

        aligned_mert, aligned_g2, _ = inference.align_inputs_to_downbeat_phase(
            mert, grid
        )
        self.assertEqual(aligned_mert.shape[0], aligned_g2.n_beats)

        mdl = arch_families.build_arch_model(
            arch_families.ARCH_CONFORMER,
            d_model=16,
            n_heads=2,
            n_layers=1,
            cnn_hidden=4,
            cond_dim=8,
            d_skip=4,
            feature_dim=16,
            use_transient_stream=False,
        ).eval()
        times = inference.predict_itgpt_onsets_for_mert(
            "toy_song",
            mert,
            grid,
            mdl,
            difficulty="Challenge",
            target_density=4.0,
            meter=10,
            threshold=0.5,
            max_beats=None,
            device=torch.device("cpu"),
        )
        self.assertEqual(times.ndim, 1)


if __name__ == "__main__":
    unittest.main()
