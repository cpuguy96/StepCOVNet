from __future__ import annotations

import unittest

import numpy as np
import torch
from torch import nn

from stepcovnet.baselines.ddcl import evaluation, grounding
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.slot48 import constants, datasets, slots


class _OneDimTorchModel(nn.Module):
    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        del inputs
        return torch.zeros((constants.N_SLOTS,), dtype=torch.float32)


class _OneDimPredictor:
    def predict(self, inputs: object, verbose: int = 0) -> object:
        del inputs, verbose
        return np.zeros((constants.N_SLOTS,), dtype=np.float32)


class _ConstPredictor:
    def predict(self, inputs: object, verbose: int = 0) -> object:
        del verbose
        assert isinstance(inputs, dict)
        audio = inputs["audio_fwd"]
        n = int(audio.shape[0])
        out = np.zeros((n, constants.N_SLOTS), dtype=np.float32)
        out[:, 0] = 1.0
        return out


class GroundingModuleTest(unittest.TestCase):
    def test_public_all_and_facade_reexports(self) -> None:
        self.assertTrue(all(not sym.startswith("_") for sym in grounding.__all__))
        for sym in grounding.__all__:
            self.assertTrue(hasattr(grounding, sym), msg=sym)
            self.assertTrue(hasattr(evaluation, sym), msg=sym)

    def test_predict_chart_slots_and_grounding_report(self) -> None:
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
        preds = grounding.predict_chart_slots(_ConstPredictor(), chart)
        self.assertEqual(preds.shape, (n_beats, constants.N_SLOTS))

        report = grounding.evaluate_audio_grounding(
            _ConstPredictor(),
            [chart],
            threshold=0.5,
            thresholds=(0.5,),
            seed=42,
        )
        self.assertIn("none", report.conditions)
        self.assertIn("zeros", report.conditions)

    def test_predict_chart_slots_reshapes_1d_outputs(self) -> None:
        chart = datasets.DdclChart(
            song_key="pack/song",
            difficulty="challenge",
            meter=8,
            beat_audio=np.zeros((1, 4, 4, 3), dtype=np.float32),
            stream=np.zeros((1, 2), dtype=np.float32),
            slots=np.zeros((1, constants.N_SLOTS), dtype=np.float32),
            memlen=0,
        )
        torch_preds = grounding.predict_chart_slots(_OneDimTorchModel(), chart)
        stub_preds = grounding.predict_chart_slots(_OneDimPredictor(), chart)
        self.assertEqual(torch_preds.shape, (1, constants.N_SLOTS))
        self.assertEqual(stub_preds.shape, (1, constants.N_SLOTS))

    def test_grounding_report_rejects_missing_bpm(self) -> None:
        chart = datasets.DdclChart(
            song_key="pack/nobpm",
            difficulty="challenge",
            meter=8,
            beat_audio=np.zeros((2, 4, 4, 3), dtype=np.float32),
            stream=np.zeros((2, 2), dtype=np.float32),
            slots=np.zeros((2, constants.N_SLOTS), dtype=np.float32),
            memlen=1,
        )
        with self.assertRaises(ValueError):
            grounding.grounding_report_from_predictions([chart], {})
