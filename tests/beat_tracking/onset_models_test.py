"""Public-API tests for stepcovnet.beat_tracking.onset_models."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np
import torch

from stepcovnet.beat_tracking import beat_grid, onset_models


class _DummyMertModel(torch.nn.Module):
    def model_config(self) -> dict[str, object]:
        return {
            "arch": "conformer",
            "mert_layers": [2, 6, 10, 16],
            "mert_cache_suffix": ".mert.npy",
            "use_transient_stream": False,
        }


class OnsetModelsTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in onset_models.__all__))
        for sym in onset_models.__all__:
            self.assertTrue(hasattr(onset_models, sym), sym)

    def test_weights_decode_suffix_and_transient_check(self) -> None:
        self.assertEqual(
            onset_models.normalize_onset_weights(2, [3.0, 1.0]), (0.75, 0.25)
        )
        grid = beat_grid.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0], dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )
        probs = np.zeros((3, 48), dtype=np.float32)
        probs[:, 0] = 0.9
        times = onset_models.decode_itgpt_slots_to_times(
            probs, grid, threshold=0.5, allowed_slots=onset_models.SLOTS_8TH
        )
        self.assertGreaterEqual(times.size, 2)

        mdl = _DummyMertModel()
        self.assertFalse(onset_models.single_needs_spectral48_transient(mdl))
        self.assertFalse(onset_models.needs_spectral48_transient(mdl))
        self.assertEqual(
            onset_models.resolve_member_mert_suffix(mdl, ".mert.npy"), ".mert.npy"
        )

        with tempfile.TemporaryDirectory() as tmp:
            bad_ckpt = pathlib.Path(tmp) / "not_itgpt.pt"
            torch.save({"model_state": {}}, bad_ckpt)
            self.assertFalse(onset_models.is_itgpt_checkpoint(bad_ckpt))


if __name__ == "__main__":
    unittest.main()
