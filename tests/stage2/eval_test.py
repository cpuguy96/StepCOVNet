from __future__ import annotations

import unittest

from stepcovnet.stage2 import eval as selection_eval


class SelectionEvalModuleTest(unittest.TestCase):
    def test_public_all_and_parser(self) -> None:
        self.assertTrue(all(not sym.startswith("_") for sym in selection_eval.__all__))
        for sym in selection_eval.__all__:
            self.assertTrue(hasattr(selection_eval, sym), msg=sym)
        parser = selection_eval.build_eval_parser()
        args = parser.parse_args(["--checkpoint", "model.pt", "--split", "val"])
        self.assertEqual(args.checkpoint, "model.pt")
        self.assertEqual(args.split, "val")
        with self.assertRaises(SystemExit) as ctx:
            selection_eval.main([])
        self.assertEqual(ctx.exception.code, 2)

    def test_eval_main_multi_mode_cuda_and_tpu_branches(self) -> None:
        import pathlib
        import tempfile
        from unittest import mock

        import torch

        from stepcovnet.stage2 import config

        exp_a = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx_a.json", audio_feature_type="none"
            ),
            model=config.SelectionModelConfig(model_type="ddc_lstm", lstm_units=8),
            run=config.SelectionRunConfig(),
        )
        exp_b = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx_b.json", audio_feature_type="none"
            ),
            model=config.SelectionModelConfig(model_type="ddc_lstm", lstm_units=16),
            run=config.SelectionRunConfig(),
        )

        fake_rep = {
            "checkpoint": "c.pt",
            "model_type": "ddc_lstm",
            "audio_feature_type": "none",
            "split": "val",
            "checkpoint_extra": {},
            "eval": {
                "micro": {
                    "n_charts": 0,
                    "n_steps": 0,
                    "loss": 0.0,
                    "ppl": 1.0,
                    "top1_acc": 0.0,
                    "top2_acc": 0.0,
                    "top3_acc": 0.0,
                    "top5_acc": 0.0,
                    "step_acc": 0.0,
                    "hold_acc": 0.0,
                    "hold_start_acc": 0.0,
                    "hold_end_acc": 0.0,
                    "single_acc": 0.0,
                    "jump_acc": 0.0,
                    "tf_hard_validity": 1.0,
                    "tf_violations": 0,
                },
                "macro": {
                    "loss": 0.0,
                    "ppl": 1.0,
                    "top1_acc": 0.0,
                    "top2_acc": 0.0,
                    "top3_acc": 0.0,
                    "step_acc": 0.0,
                    "hold_acc": 0.0,
                },
            },
        }

        class _FakeModel(torch.nn.Module):
            def __init__(self, val: float) -> None:
                super().__init__()
                self.w = torch.nn.Parameter(torch.tensor([val]))

            def to(self, *args: object, **kwargs: object) -> _FakeModel:
                return self

        class _FakeDev:
            def __init__(self, dev_type: str) -> None:
                self.type = dev_type

            def __str__(self) -> str:
                return self.type

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = pathlib.Path(tmp) / "out"
            # 1) Single checkpoint with --output_dir.
            with (
                mock.patch.object(
                    selection_eval.runtime,
                    "resolve_device",
                    return_value=torch.device("cpu"),
                    autospec=True,
                ),
                mock.patch.object(
                    selection_eval.models,
                    "load_selection_checkpoint",
                    return_value=(_FakeModel(1.0), exp_a, {}),
                    autospec=True,
                ),
                mock.patch.object(
                    selection_eval.datasets,
                    "load_selection_split",
                    return_value=[],
                    autospec=True,
                ),
                mock.patch.object(
                    selection_eval,
                    "evaluate_loaded_model",
                    return_value=dict(fake_rep),
                    autospec=True,
                ),
            ):
                rc = selection_eval.main(
                    [
                        "--checkpoint",
                        "single.pt",
                        "--output_dir",
                        str(out_dir),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(any(out_dir.glob("*.json")))

            # 2) Multi-mode on simulated CUDA with --checkpoint + --checkpoints and model switch.
            load_seq = [
                (_FakeModel(1.0), exp_a, {}),
                (_FakeModel(2.0), exp_b, {}),
            ]
            with (
                mock.patch.object(
                    selection_eval.runtime,
                    "resolve_device",
                    return_value=_FakeDev("cuda"),
                    autospec=True,
                ),
                mock.patch.object(
                    selection_eval.runtime,
                    "prepare_model_for_tpu",
                    autospec=True,
                ),
                mock.patch.object(
                    selection_eval.models,
                    "load_selection_checkpoint",
                    side_effect=load_seq,
                    autospec=True,
                ),
                mock.patch.object(
                    selection_eval.datasets,
                    "load_selection_split",
                    return_value=[],
                    autospec=True,
                ),
                mock.patch.object(
                    selection_eval,
                    "evaluate_loaded_model",
                    side_effect=[dict(fake_rep), dict(fake_rep)],
                    autospec=True,
                ),
                mock.patch.object(
                    selection_eval.torch.cuda,
                    "empty_cache",
                    autospec=True,
                ) as mock_empty,
            ):
                rc_cuda = selection_eval.main(
                    [
                        "--checkpoint",
                        "a.pt",
                        "--checkpoints",
                        "b.pt",
                        "--output_dir",
                        str(out_dir),
                    ]
                )
            self.assertEqual(rc_cuda, 0)
            self.assertGreaterEqual(mock_empty.call_count, 2)

            # 3) Multi-mode on simulated TPU clears active model after each eval (finally skips del).
            with (
                mock.patch.object(
                    selection_eval.runtime,
                    "resolve_device",
                    return_value=_FakeDev("tpu"),
                    autospec=True,
                ),
                mock.patch.object(
                    selection_eval.runtime,
                    "prepare_model_for_tpu",
                    autospec=True,
                ),
                mock.patch.object(
                    selection_eval.models,
                    "load_selection_checkpoint",
                    return_value=(_FakeModel(1.0), exp_a, {}),
                    autospec=True,
                ),
                mock.patch.object(
                    selection_eval.datasets,
                    "load_selection_split",
                    return_value=[],
                    autospec=True,
                ),
                mock.patch.object(
                    selection_eval,
                    "evaluate_loaded_model",
                    return_value=dict(fake_rep),
                    autospec=True,
                ),
            ):
                rc_tpu = selection_eval.main(["--checkpoints", "t1.pt"])
            self.assertEqual(rc_tpu, 0)
