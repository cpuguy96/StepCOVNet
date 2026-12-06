"""Public-API tests for stepcovnet.selection.ensemble.runner."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np
import torch

from stepcovnet.selection import config, constants, datasets, models
from stepcovnet.selection.ensemble import runner


def _toy_chart(song_key: str, n_steps: int = 4) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key=song_key,
        difficulty="Challenge",
        meter=10,
        bpm=140.0,
        density=4.0,
        times_sec=np.linspace(0.0, 0.8, n_steps, dtype=np.float64),
        beats=np.linspace(0.0, 1.5, n_steps, dtype=np.float64),
        arrow_codes=np.ones((n_steps,), dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


class RunnerTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in runner.__all__))
        for sym in runner.__all__:
            self.assertTrue(hasattr(runner, sym), sym)

    def test_teacher_forced_and_freerun_ensemble(self) -> None:
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=6,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDC,
                lstm_units=8,
                lstm_layers=1,
            ),
            run=config.SelectionRunConfig(),
        )
        m1 = models.build_selection_model(exp).eval()
        m2 = models.build_selection_model(exp).eval()
        ch = _toy_chart("s_run")
        dev = torch.device("cpu")

        tf_rep = runner.evaluate_teacher_forced_ensemble(
            [(m1, exp), (m2, exp)],
            [[ch], [ch]],
            [0.5, 0.5],
            blend_mode="logits",
            device=dev,
            k4_tta=False,
        )
        self.assertIn("micro", tf_rep)

        fr_rep = runner.evaluate_freerun_ensemble(
            [(m1, exp), (m2, exp)],
            [[ch], [ch]],
            [0.5, 0.5],
            blend_mode="logits",
            device=dev,
            greedy=True,
            temperature=1.0,
            top_p=0.9,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            seed=42,
        )
        self.assertIn("hard_validity", fr_rep)

        runner.print_corpus_breakdown("  CORPUS:", {"all": tf_rep})

        with tempfile.TemporaryDirectory() as tmp:
            p1 = pathlib.Path(tmp) / "m1.pt"
            p2 = pathlib.Path(tmp) / "m2.pt"
            self.assertTrue(callable(runner.evaluate_selection_ensemble))
            self.assertFalse(p1.exists() and p2.exists())


if __name__ == "__main__":
    unittest.main()
