from __future__ import annotations

import pathlib
import unittest

import torch

from stepcovnet.stage2 import eval as selection_eval
from stepcovnet.stage2 import eval_runner


class EvalRunnerModuleTest(unittest.TestCase):
    def test_public_all_and_facade_reexports(self) -> None:
        self.assertTrue(all(not sym.startswith("_") for sym in eval_runner.__all__))
        for sym in eval_runner.__all__:
            self.assertTrue(hasattr(eval_runner, sym), msg=sym)
            self.assertTrue(hasattr(selection_eval, sym), msg=sym)

    def test_state_dict_fingerprint_and_output_paths(self) -> None:
        sd_a = {"w": torch.tensor([1.0, 2.0]), "b": torch.tensor(0.5)}
        sd_b = {"b": torch.tensor(0.5), "w": torch.tensor([1.0, 2.0])}
        self.assertEqual(
            eval_runner.state_dict_fingerprint(sd_a),
            eval_runner.state_dict_fingerprint(sd_b),
        )
        self.assertNotEqual(
            eval_runner.state_dict_fingerprint(sd_a),
            eval_runner.state_dict_fingerprint({"w": torch.tensor([1.0, 3.0])}),
        )

        out_dir = pathlib.Path("/tmp/out")
        unique_paths = eval_runner.output_json_paths_for_checkpoints(
            ["a/best.pt", "b/last.pt"], out_dir
        )
        self.assertEqual(unique_paths, [out_dir / "best.json", out_dir / "last.json"])
        dup_paths = eval_runner.output_json_paths_for_checkpoints(
            ["a/best.pt", "b/best.pt"], out_dir
        )
        self.assertEqual(dup_paths, [out_dir / "0_best.json", out_dir / "1_best.json"])

    def test_eval_runner_roll_head_and_print_report_branches(self) -> None:
        import contextlib
        import io
        from unittest import mock

        from stepcovnet.stage2 import config

        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json", audio_feature_type="none"
            ),
            model=config.SelectionModelConfig(model_type="ddc_lstm", lstm_units=8),
            run=config.SelectionRunConfig(),
        )
        roll_rep = {
            "n_sustain_panels": 10,
            "n_roll_panels": 2,
            "roll_rate": 0.2,
            "pr_auc": 0.8,
            "roc_auc": 0.9,
            "bce": 0.3,
            "best_threshold": 0.4,
            "best_f1": 0.7,
            "best_precision": 0.6,
            "best_recall": 0.8,
            "at_0_5": {"f1": 0.65, "precision": 0.6, "recall": 0.7},
        }
        fake_tf = {
            "micro": {
                "n_charts": 1,
                "n_steps": 4,
                "loss": 1.0,
                "ppl": 2.7,
                "top1_acc": 0.5,
                "top2_acc": 0.6,
                "top3_acc": 0.7,
                "top5_acc": 0.8,
                "step_acc": 0.5,
                "hold_acc": 0.9,
                "hold_start_acc": 0.8,
                "hold_end_acc": 0.7,
                "single_acc": 0.5,
                "jump_acc": 0.5,
                "tf_hard_validity": 1.0,
                "tf_violations": 0,
            },
            "macro": {
                "loss": 1.0,
                "ppl": 2.7,
                "top1_acc": 0.5,
                "top2_acc": 0.6,
                "top3_acc": 0.7,
                "step_acc": 0.5,
                "hold_acc": 0.9,
            },
        }
        with (
            mock.patch.object(
                eval_runner.evaluation,
                "evaluate_selection_charts",
                return_value=fake_tf,
                autospec=True,
            ),
            mock.patch.object(
                eval_runner.evaluation,
                "model_has_roll_head",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                eval_runner.evaluation,
                "evaluate_roll_head",
                return_value=roll_rep,
                autospec=True,
            ),
            mock.patch.object(
                eval_runner.eval_scoring,
                "build_corpus_breakdown",
                return_value={"fraxtil": {"eval": fake_tf}},
                autospec=True,
            ),
        ):
            rep = eval_runner.evaluate_loaded_model(
                torch.nn.Linear(2, 2),
                [],
                exp,
                checkpoint_label="fake.pt",
                checkpoint_extra={},
                split="val",
                device=torch.device("cpu"),
                seed=0,
                precision="fp32",
                diagnose_grounding=False,
                diagnose_freerun=False,
                freerun_batch_size=1,
                freerun_greedy=True,
                freerun_rep_penalty=1.0,
                k4_tta=True,
                k4_tta_blend_mode="probs",
                k4_tta_keep_step0=False,
                corpus_breakdown=True,
                corpora=[],
            )
        self.assertEqual(rep["roll_eval"], roll_rep)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            eval_runner.print_eval_report(rep, k4_tta_blend_mode="probs")
        self.assertIn("ROLL: sustains=10", buf.getvalue())

        exp_k4 = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json", audio_feature_type="none"
            ),
            model=config.SelectionModelConfig(
                model_type="k4_itgpt",
                d_model=16,
                n_heads=2,
                n_audio_layers=0,
                n_pre_cross_layers=1,
                n_cross_layers=0,
                n_post_cross_layers=1,
            ),
            run=config.SelectionRunConfig(),
        )
        # Also cover k4_tta=True with corpus_breakdown=False and evaluate_roll_head returning None.
        with (
            mock.patch.object(
                eval_runner.evaluation,
                "evaluate_selection_charts",
                return_value=fake_tf,
                autospec=True,
            ),
            mock.patch.object(
                eval_runner.evaluation,
                "model_has_roll_head",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                eval_runner.evaluation,
                "evaluate_roll_head",
                return_value=None,
                autospec=True,
            ),
        ):
            rep2 = eval_runner.evaluate_loaded_model(
                torch.nn.Linear(2, 2),
                [],
                exp_k4,
                checkpoint_label="fake.pt",
                checkpoint_extra={},
                split="val",
                device=torch.device("cpu"),
                seed=0,
                precision="fp32",
                diagnose_grounding=False,
                diagnose_freerun=False,
                freerun_batch_size=1,
                freerun_greedy=True,
                freerun_rep_penalty=1.0,
                k4_tta=True,
                k4_tta_blend_mode="probs",
                k4_tta_keep_step0=False,
                corpus_breakdown=False,
            )
        self.assertIn("k4_tta", rep2)
        self.assertNotIn("roll_eval", rep2)
        self.assertNotIn("roll_eval", rep2)
