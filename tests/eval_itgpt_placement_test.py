"""Tests for scripts/eval_itgpt_placement.py helpers."""

from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

_SCRIPT_DIR = str(pathlib.Path(__file__).resolve().parent.parent / "scripts")
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import eval_itgpt_placement  # noqa: E402

from stepcovnet.itgpt import config


class EvalItgptPlacementScriptTest(unittest.TestCase):
    def test_resolve_model_path_override_and_unique(self):
        experiment = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(training_index_path="x.json"),
        )
        self.assertEqual(
            eval_itgpt_placement._resolve_model_path(experiment, "ckpt.pt"),
            "ckpt.pt",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = pathlib.Path(tmpdir)
            (model_dir / "a.pt").write_bytes(b"x")
            experiment.run.model_output_dir = str(model_dir)
            resolved = eval_itgpt_placement._resolve_model_path(experiment, "")
            self.assertTrue(resolved.endswith("a.pt"))
            (model_dir / "best.pt").write_bytes(b"best")
            (model_dir / "last.pt").write_bytes(b"last")
            resolved = eval_itgpt_placement._resolve_model_path(experiment, "")
            self.assertTrue(resolved.endswith("best.pt"))
            (model_dir / "b.pt").write_bytes(b"y")
            (model_dir / "best.pt").unlink()
            (model_dir / "last.pt").unlink()
            with self.assertRaises(FileNotFoundError):
                eval_itgpt_placement._resolve_model_path(experiment, "")

    def test_parser_beat_vocab_blend_defaults_and_flags(self):
        parser = eval_itgpt_placement._build_parser()
        default_args = parser.parse_args(["--config", "cfg.json"])
        self.assertEqual(default_args.beat_vocab_blend_weight, 0.0)
        self.assertEqual(default_args.beat_vocab_temp, 1.0)
        custom_args = parser.parse_args(
            [
                "--config",
                "cfg.json",
                "--beat_vocab_blend_weight",
                "0.25",
                "--beat_vocab_temp",
                "0.8",
            ]
        )
        self.assertAlmostEqual(custom_args.beat_vocab_blend_weight, 0.25)
        self.assertAlmostEqual(custom_args.beat_vocab_temp, 0.8)
        self.assertEqual(default_args.beat_hmm_alpha, 0.0)
        self.assertAlmostEqual(default_args.beat_hmm_gamma, 0.15)
        hmm_args = parser.parse_args(
            [
                "--config",
                "cfg.json",
                "--beat_hmm_alpha",
                "0.35",
                "--beat_hmm_gamma",
                "0.20",
            ]
        )
        self.assertAlmostEqual(hmm_args.beat_hmm_alpha, 0.35)
        self.assertAlmostEqual(hmm_args.beat_hmm_gamma, 0.20)

    def test_main_mines_hmm_strictly_from_train_split_when_enabled(self) -> None:
        sentinel_hmm = (
            np.zeros((3, 48), dtype=np.float64),
            np.zeros((3,), dtype=np.float64),
            np.zeros((3, 3), dtype=np.float64),
        )
        fake_chart = mock.Mock()
        fake_chart.slots = np.zeros((4, 48), dtype=np.float32)
        fake_report = mock.Mock()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            cfg_path = tmp / "cfg.json"
            out_path = tmp / "out.json"
            cfg_path.write_text("{}", encoding="utf-8")
            exp = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(training_index_path="idx.json"),
            )
            fake_model = mock.Mock()
            fake_model.beat_vocab_patterns = None
            with (
                mock.patch.object(
                    eval_itgpt_placement.config.ItgptExperimentConfig,
                    "from_json",
                    return_value=exp,
                ),
                mock.patch.object(
                    eval_itgpt_placement,
                    "_resolve_model_path",
                    return_value=str(tmp / "m.pt"),
                ),
                mock.patch.object(
                    eval_itgpt_placement.trainers,
                    "load_placement_model",
                    return_value=fake_model,
                ),
                mock.patch.object(
                    eval_itgpt_placement.datasets,
                    "load_split_charts",
                    return_value=[fake_chart],
                ),
                mock.patch.object(
                    eval_itgpt_placement.beat_hmm,
                    "mine_transitions_for_split",
                    return_value=sentinel_hmm,
                ) as spy_mine,
                mock.patch.object(
                    eval_itgpt_placement.evaluation,
                    "predict_charts_slots_and_holds",
                    return_value=([np.zeros((4, 48), dtype=np.float32)], None, None),
                ) as spy_pred,
                mock.patch.object(
                    eval_itgpt_placement.evaluation,
                    "evaluate_slot48",
                    return_value=fake_report,
                ),
                mock.patch.object(
                    eval_itgpt_placement.evaluation,
                    "report_as_dict",
                    return_value={"f1_at_05": 0.5},
                ),
            ):
                rc = eval_itgpt_placement.main(
                    [
                        "--config",
                        str(cfg_path),
                        "--device",
                        "cpu",
                        "--split",
                        "val",
                        "--beat_hmm_alpha",
                        "0.35",
                        "--beat_hmm_gamma",
                        "0.20",
                        "--output",
                        str(out_path),
                    ]
                )
        self.assertEqual(rc, 0)
        spy_mine.assert_called_once_with(
            exp.dataset, split="train", vocab_patterns=None
        )
        self.assertAlmostEqual(spy_pred.call_args.kwargs["beat_hmm_alpha"], 0.35)
        self.assertAlmostEqual(spy_pred.call_args.kwargs["beat_hmm_gamma"], 0.20)
        self.assertIs(spy_pred.call_args.kwargs["beat_hmm_params"], sentinel_hmm)
        self.assertIsNone(spy_pred.call_args.kwargs["beat_hmm_gamma_min"])
        self.assertIsNone(spy_pred.call_args.kwargs["beat_hmm_gamma_max"])

    def test_dynamic_hmm_cli_args_and_npz_transition_probs(self) -> None:
        sentinel_hmm = (
            np.zeros((3, 48), dtype=np.float64),
            np.zeros((3,), dtype=np.float64),
            np.zeros((3, 3), dtype=np.float64),
        )
        fake_chart = mock.Mock()
        fake_chart.n_beats = 4
        fake_chart.song_key = "pack/song"
        fake_chart.difficulty = "hard"
        fake_chart.meter = 9
        fake_chart.slots = np.zeros((4, 48), dtype=np.float32)

        def _fake_predict(
            *args: object,
            out_aux: dict[str, list[np.ndarray]] | None = None,
            **kwargs: object,
        ) -> tuple[list[np.ndarray], None, None]:
            if out_aux is not None:
                out_aux["beat_transition_probs"] = [
                    np.array([0.5, 0.1, 0.9, 0.2], dtype=np.float32)
                ]
            return ([np.full((4, 48), 0.25, dtype=np.float32)], None, None)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            cfg_path = tmp / "cfg.json"
            out_path = tmp / "grounding.json"
            npz_path = tmp / "val_probs.npz"
            cfg_path.write_text("{}", encoding="utf-8")
            exp = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(training_index_path="idx.json"),
            )
            fake_model = mock.Mock()
            fake_model.beat_vocab_patterns = None
            fake_grounding = mock.Mock()
            fake_grounding.as_dict.return_value = {"zeros": {"n_pred": 0}}
            with (
                mock.patch.object(
                    eval_itgpt_placement.config.ItgptExperimentConfig,
                    "from_json",
                    return_value=exp,
                ),
                mock.patch.object(
                    eval_itgpt_placement,
                    "_resolve_model_path",
                    return_value=str(tmp / "m.pt"),
                ),
                mock.patch.object(
                    eval_itgpt_placement.trainers,
                    "load_placement_model",
                    return_value=fake_model,
                ),
                mock.patch.object(
                    eval_itgpt_placement.datasets,
                    "load_split_charts",
                    return_value=[fake_chart],
                ),
                mock.patch.object(
                    eval_itgpt_placement.beat_hmm,
                    "mine_transitions_for_split",
                    return_value=sentinel_hmm,
                ),
                mock.patch.object(
                    eval_itgpt_placement.evaluation,
                    "predict_charts_slots_and_holds",
                    side_effect=_fake_predict,
                ) as spy_pred,
                mock.patch.object(
                    eval_itgpt_placement.evaluation,
                    "evaluate_audio_grounding",
                    return_value=fake_grounding,
                ) as spy_grounding,
            ):
                rc = eval_itgpt_placement.main(
                    [
                        "--config",
                        str(cfg_path),
                        "--device",
                        "cpu",
                        "--split",
                        "val",
                        "--beat_hmm_alpha",
                        "0.50",
                        "--beat_hmm_gamma",
                        "0.20",
                        "--beat_hmm_gamma_min",
                        "0.02",
                        "--beat_hmm_gamma_max",
                        "0.35",
                        "--self_cond_passes",
                        "2",
                        "--self_cond_mask_ratio",
                        "0.40",
                        "--self_cond_blend",
                        "0.75",
                        "--save_val_probs",
                        str(npz_path),
                        "--diagnose_grounding",
                        "--output",
                        str(out_path),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertAlmostEqual(
                spy_pred.call_args.kwargs["beat_hmm_gamma_min"], 0.02
            )
            self.assertAlmostEqual(
                spy_pred.call_args.kwargs["beat_hmm_gamma_max"], 0.35
            )
            self.assertEqual(spy_pred.call_args.kwargs["self_cond_passes"], 2)
            self.assertAlmostEqual(
                spy_pred.call_args.kwargs["self_cond_mask_ratio"], 0.40
            )
            self.assertAlmostEqual(spy_pred.call_args.kwargs["self_cond_blend"], 0.75)
            self.assertAlmostEqual(
                spy_grounding.call_args.kwargs["beat_hmm_gamma_min"], 0.02
            )
            self.assertAlmostEqual(
                spy_grounding.call_args.kwargs["beat_hmm_gamma_max"], 0.35
            )
            self.assertEqual(spy_grounding.call_args.kwargs["self_cond_passes"], 2)
            self.assertAlmostEqual(
                spy_grounding.call_args.kwargs["self_cond_mask_ratio"], 0.40
            )
            self.assertAlmostEqual(
                spy_grounding.call_args.kwargs["self_cond_blend"], 0.75
            )
            with np.load(npz_path, allow_pickle=False) as loaded:
                self.assertIn("beat_transition_probs", loaded)
                self.assertEqual(loaded["beat_transition_probs"].dtype, np.float16)
                np.testing.assert_allclose(
                    loaded["beat_transition_probs"].astype(np.float32),
                    np.array([0.5, 0.1, 0.9, 0.2], dtype=np.float32),
                    atol=1e-3,
                )


if __name__ == "__main__":
    unittest.main()
