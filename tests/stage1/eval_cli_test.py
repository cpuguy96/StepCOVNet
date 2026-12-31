from __future__ import annotations

import pathlib
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

from stepcovnet.slot48 import dataset_cache as ddcl_dataset_cache
from stepcovnet.stage1 import config, eval_cli
from stepcovnet.stage1.evaluation import types as s1_eval_types


class EvalItgptPlacementScriptTest(unittest.TestCase):
    def test_resolve_model_path_override_and_unique(self):
        experiment = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(training_index_path="x.json"),
        )
        self.assertEqual(
            eval_cli.resolve_model_path(experiment, "ckpt.pt"),
            "ckpt.pt",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = pathlib.Path(tmpdir)
            (model_dir / "a.pt").write_bytes(b"x")
            experiment.run.model_output_dir = str(model_dir)
            resolved = eval_cli.resolve_model_path(experiment, "")
            self.assertTrue(resolved.endswith("a.pt"))
            (model_dir / "best.pt").write_bytes(b"best")
            (model_dir / "last.pt").write_bytes(b"last")
            resolved = eval_cli.resolve_model_path(experiment, "")
            self.assertTrue(resolved.endswith("best.pt"))
            (model_dir / "b.pt").write_bytes(b"y")
            (model_dir / "best.pt").unlink()
            (model_dir / "last.pt").unlink()
            with self.assertRaises(FileNotFoundError):
                eval_cli.resolve_model_path(experiment, "")

    def test_parser_beat_vocab_blend_defaults_and_flags(self):
        parser = eval_cli.build_parser()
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
        fake_chart = mock.create_autospec(ddcl_dataset_cache.DdclChart, instance=True)
        fake_chart.slots = np.zeros((4, 48), dtype=np.float32)
        fake_report = mock.create_autospec(
            s1_eval_types.Slot48EvalReport, instance=True
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            cfg_path = tmp / "cfg.json"
            out_path = tmp / "out.json"
            cfg_path.write_text("{}", encoding="utf-8")
            exp = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(training_index_path="idx.json"),
            )
            fake_model = types.SimpleNamespace(
                beat_vocab_patterns=None,
                hold_event_head=False,
                use_hold_duration_head=False,
                hold_dur_head=None,
                jump_event_head=False,
            )
            with (
                mock.patch.object(
                    eval_cli.config.ItgptExperimentConfig,
                    "from_json",
                    return_value=exp,
                    autospec=True,
                ),
                mock.patch.object(
                    eval_cli,
                    "resolve_model_path",
                    return_value=str(tmp / "m.pt"),
                    autospec=True,
                ),
                mock.patch.object(
                    eval_cli.trainers,
                    "load_placement_model",
                    return_value=fake_model,
                    autospec=True,
                ),
                mock.patch.object(
                    eval_cli.datasets,
                    "load_split_charts",
                    return_value=[fake_chart],
                    autospec=True,
                ),
                mock.patch.object(
                    eval_cli.beat_hmm,
                    "mine_transitions_for_split",
                    return_value=sentinel_hmm,
                    autospec=True,
                ) as spy_mine,
                mock.patch.object(
                    eval_cli.evaluation,
                    "predict_charts_slots_and_holds",
                    return_value=([np.zeros((4, 48), dtype=np.float32)], None, None),
                    autospec=True,
                ) as spy_pred,
                mock.patch.object(
                    eval_cli.evaluation,
                    "evaluate_slot48",
                    return_value=fake_report,
                    autospec=True,
                ),
                mock.patch.object(
                    eval_cli.evaluation,
                    "report_as_dict",
                    return_value={"f1_at_05": 0.5},
                    autospec=True,
                ),
            ):
                rc = eval_cli.main(
                    [
                        "--config",
                        str(cfg_path),
                        "--device",
                        "cpu",
                        "--batch_size",
                        "6",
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
        self.assertIsNone(spy_pred.call_args.kwargs["out_aux"])
        self.assertFalse(spy_pred.call_args.kwargs["include_hold_probs"])

    def test_dynamic_hmm_cli_args_and_npz_transition_probs(self) -> None:
        sentinel_hmm = (
            np.zeros((3, 48), dtype=np.float64),
            np.zeros((3,), dtype=np.float64),
            np.zeros((3, 3), dtype=np.float64),
        )
        fake_chart = mock.create_autospec(ddcl_dataset_cache.DdclChart, instance=True)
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
            fake_model = types.SimpleNamespace(
                beat_vocab_patterns=None,
                hold_event_head=False,
                use_hold_duration_head=False,
                hold_dur_head=None,
                jump_event_head=False,
            )
            fake_grounding = mock.create_autospec(
                s1_eval_types.AudioGroundingReport, instance=True
            )
            fake_grounding.as_dict.return_value = {"zeros": {"n_pred": 0}}
            with (
                mock.patch.object(
                    eval_cli.config.ItgptExperimentConfig,
                    "from_json",
                    return_value=exp,
                    autospec=True,
                ),
                mock.patch.object(
                    eval_cli,
                    "resolve_model_path",
                    return_value=str(tmp / "m.pt"),
                    autospec=True,
                ),
                mock.patch.object(
                    eval_cli.trainers,
                    "load_placement_model",
                    return_value=fake_model,
                    autospec=True,
                ),
                mock.patch.object(
                    eval_cli.datasets,
                    "load_split_charts",
                    return_value=[fake_chart],
                    autospec=True,
                ),
                mock.patch.object(
                    eval_cli.beat_hmm,
                    "mine_transitions_for_split",
                    return_value=sentinel_hmm,
                    autospec=True,
                ),
                mock.patch.object(
                    eval_cli.evaluation,
                    "predict_charts_slots_and_holds",
                    side_effect=_fake_predict,
                    autospec=True,
                ) as spy_pred,
                mock.patch.object(
                    eval_cli.evaluation,
                    "evaluate_audio_grounding",
                    return_value=fake_grounding,
                    autospec=True,
                ) as spy_grounding,
            ):
                rc = eval_cli.main(
                    [
                        "--config",
                        str(cfg_path),
                        "--device",
                        "cpu",
                        "--batch_size",
                        "6",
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
            self.assertEqual(spy_pred.call_args.kwargs["batch_size"], 6)
            self.assertEqual(spy_grounding.call_args.kwargs["batch_size"], 6)
            with np.load(npz_path, allow_pickle=False) as loaded:
                self.assertIn("beat_transition_probs", loaded)
                self.assertEqual(loaded["beat_transition_probs"].dtype, np.float16)
                np.testing.assert_allclose(
                    loaded["beat_transition_probs"].astype(np.float32),
                    np.array([0.5, 0.1, 0.9, 0.2], dtype=np.float32),
                    atol=1e-3,
                )

    def test_main_slices_decoding_breakdown_and_hold_metrics(self) -> None:
        fake_chart = mock.create_autospec(ddcl_dataset_cache.DdclChart, instance=True)
        fake_chart.n_beats = 4
        fake_chart.song_key = "pack/song"
        fake_chart.difficulty = "hard"
        fake_chart.meter = 8
        fake_chart.slots = np.zeros((4, 48), dtype=np.float32)
        fake_report = mock.create_autospec(
            s1_eval_types.Slot48EvalReport, instance=True
        )
        fake_breakdown = mock.create_autospec(
            eval_cli.diagnostics.ErrorBreakdownReport, instance=True
        )
        fake_breakdown.as_dict.return_value = {"metric": "error_breakdown"}
        fake_breakdown.format_text.return_value = "breakdown ok"
        fake_model = types.SimpleNamespace(
            beat_vocab_patterns=None,
            hold_event_head=True,
            use_hold_duration_head=False,
            hold_dur_head=None,
            jump_event_head=False,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            cfg_path = tmp / "cfg.json"
            cfg_path.write_text("{}", encoding="utf-8")
            exp = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(training_index_path="idx.json"),
                run=config.ItgptRunConfig(
                    model_output_dir=str(tmp / "out"), model_name="m"
                ),
            )
            with (
                mock.patch.object(
                    eval_cli.config.ItgptExperimentConfig,
                    "from_json",
                    return_value=exp,
                    autospec=True,
                ),
                mock.patch.object(
                    eval_cli,
                    "resolve_model_path",
                    return_value=str(tmp / "m.pt"),
                    autospec=True,
                ),
                mock.patch.object(
                    eval_cli.trainers,
                    "load_placement_model",
                    return_value=fake_model,
                    autospec=True,
                ),
                mock.patch.object(
                    eval_cli.datasets,
                    "load_split_charts",
                    return_value=[fake_chart],
                    autospec=True,
                ),
                mock.patch.object(
                    eval_cli.evaluation,
                    "predict_charts_slots_and_holds",
                    return_value=(
                        [np.zeros((4, 48), dtype=np.float32)],
                        [np.zeros((4, 48), dtype=np.float32)],
                        [np.zeros((4, 48), dtype=np.float32)],
                    ),
                    autospec=True,
                ),
                mock.patch.object(
                    eval_cli.evaluation,
                    "score_hold_event_predictions",
                    return_value={"hold_start_f1": 0.5},
                    autospec=True,
                ),
                mock.patch.object(
                    eval_cli.evaluation,
                    "evaluate_slot48",
                    return_value=fake_report,
                    autospec=True,
                ),
                mock.patch.object(
                    eval_cli.evaluation,
                    "report_as_dict",
                    return_value={"f1_at_05": 0.5},
                    autospec=True,
                ),
                mock.patch.object(
                    eval_cli.evaluation,
                    "evaluate_slot48_slices",
                    return_value={"metric": "M-slot48_slices"},
                    autospec=True,
                ),
                mock.patch.object(
                    eval_cli.evaluation,
                    "evaluate_decoding_strategies",
                    return_value={"metric": "M-slot48_decoding_strategies"},
                    autospec=True,
                ),
                mock.patch.object(
                    eval_cli.evaluation,
                    "evaluate_audio_grounding",
                    return_value=mock.create_autospec(
                        s1_eval_types.AudioGroundingReport,
                        instance=True,
                        as_dict=lambda: {"zeros": {"n_pred": 0}},
                    ),
                    autospec=True,
                ),
                mock.patch.object(
                    eval_cli.wsl_gpu,
                    "guard_pytorch_gpu_job",
                    autospec=True,
                ) as spy_gpu_guard,
                mock.patch.object(
                    eval_cli.diagnostics,
                    "error_breakdown_from_predictions",
                    return_value=fake_breakdown,
                    autospec=True,
                ),
            ):
                # Default eval attaches hold_metrics and calls GPU guard for auto
                self.assertEqual(eval_cli.main(["--config", str(cfg_path)]), 0)
                spy_gpu_guard.assert_called_once()
                # Grounding + error breakdown + output triggers hold_metrics + sibling path
                g_out = tmp / "sub" / "g.json"
                self.assertEqual(
                    eval_cli.main(
                        [
                            "--config",
                            str(cfg_path),
                            "--device",
                            "cpu",
                            "--diagnose_grounding",
                            "--error_breakdown",
                            "--output",
                            str(g_out),
                        ]
                    ),
                    0,
                )
                self.assertTrue((tmp / "sub" / "eval_val_breakdown.json").is_file())
                # Slice breakdown
                self.assertEqual(
                    eval_cli.main(
                        [
                            "--config",
                            str(cfg_path),
                            "--device",
                            "cpu",
                            "--slice_breakdown",
                        ]
                    ),
                    0,
                )
                # Decoding strategies
                self.assertEqual(
                    eval_cli.main(
                        [
                            "--config",
                            str(cfg_path),
                            "--device",
                            "cpu",
                            "--diagnose_decoding",
                        ]
                    ),
                    0,
                )
                # Breakdown output variants
                bd_explicit = tmp / "bd.json"
                self.assertEqual(
                    eval_cli.main(
                        [
                            "--config",
                            str(cfg_path),
                            "--device",
                            "cpu",
                            "--error_breakdown",
                            "--breakdown_output",
                            str(bd_explicit),
                        ]
                    ),
                    0,
                )
                self.assertTrue(bd_explicit.is_file())
                bd_custom = tmp / "bd_custom.json"
                self.assertEqual(
                    eval_cli.main(
                        [
                            "--config",
                            str(cfg_path),
                            "--device",
                            "cpu",
                            "--error_breakdown",
                            "--output",
                            str(bd_custom),
                        ]
                    ),
                    0,
                )
                self.assertTrue(bd_custom.is_file())
                self.assertEqual(
                    eval_cli.main(
                        [
                            "--config",
                            str(cfg_path),
                            "--device",
                            "cpu",
                            "--error_breakdown",
                        ]
                    ),
                    0,
                )
                self.assertTrue(
                    (
                        pathlib.Path(exp.run.model_output_dir)
                        / "eval_val_breakdown.json"
                    ).is_file()
                )


if __name__ == "__main__":
    unittest.main()
