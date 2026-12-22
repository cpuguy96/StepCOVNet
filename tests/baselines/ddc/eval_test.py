from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn

from stepcovnet.baselines.ddc import (
    config,
    datasets,
    evaluation,
    models,
    trainers,
)
from stepcovnet.baselines.ddc import eval as ddc_eval


class _QueueModel(nn.Module):
    """Stub PyTorch module that returns queued salience traces."""

    def __init__(self, traces: list[np.ndarray]) -> None:
        super().__init__()
        self._traces = list(traces)

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Return the next queued trace as ``(1, time, 1)``."""
        del inputs
        trace = self._traces.pop(0)
        return torch.as_tensor(trace, dtype=torch.float32).reshape(1, -1, 1)


def _chart_with_onsets(*, difficulty: str = "hard") -> datasets.PlacementChart:
    """Return a short chart with two onsets."""
    n_frames = 40
    target = np.zeros((n_frames,), dtype=np.float32)
    target[10] = 1.0
    target[20] = 1.0
    spec = np.zeros((n_frames, 80, 3), dtype=np.float32)
    return datasets.PlacementChart(
        song_key="bundle/song",
        difficulty=difficulty,
        spec=spec,
        target=target,
        gt_times=np.array([0.10, 0.20], dtype=np.float32),
        first_onset=10,
        last_onset=20,
    )


class DdcEvalTest(unittest.TestCase):
    def test_perfect_salience_scores_high(self) -> None:
        chart = _chart_with_onsets()
        salience = chart.target.copy()
        model = _QueueModel([salience])
        report = evaluation.evaluate_placement(model, [chart], seed=0)
        self.assertEqual(report.n_charts, 1)
        self.assertGreater(report.f_score_m, 0.9)
        self.assertIn("hard", report.per_difficulty_threshold)
        payload = report.as_dict()
        self.assertIn("skill_f_score_m", payload)
        self.assertGreater(report.timing_match, 0.9)
        self.assertIn("timing_match", payload)
        self.assertEqual(payload["framework"], "pytorch")

    def test_evaluate_empty_charts_raises(self) -> None:
        with self.assertRaises(ValueError):
            evaluation.evaluate_placement(_QueueModel([]), [])

    def test_threshold_selection_across_difficulties(self) -> None:
        hard = _chart_with_onsets(difficulty="hard")
        easy = _chart_with_onsets(difficulty="easy")
        model = _QueueModel([hard.target.copy(), easy.target.copy()])
        report = evaluation.evaluate_placement(
            model,
            [hard, easy],
            thresholds=(0.1, 0.5, 0.9),
            seed=0,
        )
        self.assertEqual(set(report.per_difficulty_threshold), {"hard", "easy"})
        self.assertIn(report.per_difficulty_threshold["hard"], (0.1, 0.5, 0.9))

        fixed_model = _QueueModel([hard.target.copy()])
        fixed = evaluation.evaluate_placement(
            fixed_model,
            [hard],
            thresholds=(0.5,),
            seed=0,
        )
        self.assertEqual(fixed.per_difficulty_threshold["hard"], 0.5)

    def test_extra_peak_lowers_timing_match_below_greedy_f1(self) -> None:
        chart = _chart_with_onsets()
        salience = chart.target.copy()
        salience[30] = 0.6
        model = _QueueModel([salience])
        report = evaluation.evaluate_placement(
            model,
            [chart],
            thresholds=(0.5,),
            seed=0,
        )
        self.assertEqual(report.counts.true_positives, 2)
        self.assertEqual(report.counts.false_positives, 1)
        self.assertGreater(report.f_score_m, 0.7)
        self.assertAlmostEqual(report.timing_match, 2.0 / 3.0)
        self.assertLess(report.timing_match, report.f_score_m)

    def test_ioi_null_edge_cases_via_evaluate_placement(self) -> None:
        # 1) n_pred == 0 (all-zero salience)
        chart_two = _chart_with_onsets()
        report_zero = evaluation.evaluate_placement(
            _QueueModel([np.zeros((40,), dtype=np.float32)]),
            [chart_two],
            thresholds=(0.5,),
            seed=0,
        )
        self.assertEqual(report_zero.null_f_score_m, 0.0)

        # 2) ref.size == 1 with n_pred >= 1
        single_target = np.zeros((40,), dtype=np.float32)
        single_target[10] = 1.0
        chart_one = datasets.PlacementChart(
            song_key="bundle/one",
            difficulty="hard",
            spec=np.zeros((40, 80, 3), dtype=np.float32),
            target=single_target,
            gt_times=np.array([0.10], dtype=np.float64),
            first_onset=10,
            last_onset=10,
        )
        report_one = evaluation.evaluate_placement(
            _QueueModel([single_target.copy()]),
            [chart_one],
            thresholds=(0.5,),
            seed=0,
        )
        self.assertEqual(report_one.null_f_score_m, 1.0)

        # 3) n_pred == 1 with ref.size >= 2
        one_peak = np.zeros((40,), dtype=np.float32)
        one_peak[10] = 1.0
        report_single_pred = evaluation.evaluate_placement(
            _QueueModel([one_peak]),
            [chart_two],
            thresholds=(0.5,),
            seed=0,
        )
        self.assertGreater(report_single_pred.null_f_score_m, 0.0)

    def test_eval_entrypoint_main(self) -> None:
        chart = _chart_with_onsets()
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = pathlib.Path(tmpdir) / "models"
            model = models.build_clstm_placement_model(
                lstm_units=4,
                lstm_layers=1,
                dropout_rate=0.0,
                dnn_sizes=(4,),
            )
            trainers.save_checkpoint(model, out_dir / trainers.BEST_CHECKPOINT_FILENAME)
            experiment = config.PlacementExperimentConfig(
                dataset=config.PlacementDatasetConfig(
                    training_index_path=str(pathlib.Path(tmpdir) / "idx.json"),
                ),
                run=config.PlacementRunConfig(
                    model_output_dir=str(out_dir),
                    model_name="tiny",
                ),
            )
            cfg_path = pathlib.Path(tmpdir) / "cfg.json"
            cfg_path.write_text(json.dumps(experiment.as_dict()), encoding="utf-8")
            with mock.patch.object(
                ddc_eval.datasets,
                "load_split_charts",
                return_value=[chart],
                autospec=True,
            ):
                rc = ddc_eval.main(
                    ["--config", str(cfg_path), "--device", "cpu", "--split", "val"]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(
                (out_dir / trainers.LAST_EVAL_FILENAME).read_text(encoding="utf-8")
            )
            self.assertEqual(payload["weights"], "eval")
            self.assertEqual(payload["n_charts"], 1)


if __name__ == "__main__":
    unittest.main()
