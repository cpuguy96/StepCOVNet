from __future__ import annotations

import pathlib
import tempfile
import unittest
from unittest import mock

from stepcovnet.stacking.ensemble import cli


class CliTest(unittest.TestCase):
    def test_public_only_all_exports_and_wrapper_parity(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in cli.__all__))
        for sym in cli.__all__:
            self.assertTrue(hasattr(cli, sym), sym)
        self.assertTrue(callable(cli.build_parser))
        self.assertTrue(callable(cli.main))

    def test_build_parser_and_main_delegation(self) -> None:
        parser = cli.build_parser()
        args = parser.parse_args(
            ["--checkpoints", "a.pt", "b.pt", "--blend_mode", "logits"]
        )
        self.assertEqual(args.checkpoints, ["a.pt", "b.pt"])
        self.assertEqual(args.blend_mode, "logits")
        self.assertEqual(args.rich_router_feature_version, 1)
        self.assertFalse(args.top16_cand_guard_mv3_prev_cont)

        args_opt = parser.parse_args(
            [
                "--checkpoints",
                "a.pt",
                "b.pt",
                "--rich_router_feature_version",
                "2",
                "--top16_cand_guard_mv3_prev_cont",
            ]
        )
        self.assertEqual(args_opt.rich_router_feature_version, 2)
        self.assertTrue(args_opt.top16_cand_guard_mv3_prev_cont)

        with tempfile.TemporaryDirectory() as tmp:
            out_json = pathlib.Path(tmp) / "ens.json"
            fake_rep = {
                "n_models": 2,
                "model_types": ["ddcl", "itgpt"],
                "blend_mode": "probs",
                "weights": [0.5, 0.5],
                "split": "val",
                "models": [
                    {"checkpoint": "a.pt", "model_type": "ddcl", "weight": 0.5},
                    {"checkpoint": "b.pt", "model_type": "itgpt", "weight": 0.5},
                ],
                "eval": {
                    "micro": {
                        "n_charts": 1,
                        "n_steps": 10,
                        "loss": 1.0,
                        "ppl": 2.718,
                        "top1_acc": 0.5,
                        "top2_acc": 0.7,
                        "hold_acc": 0.8,
                        "jump_acc": 0.6,
                        "arrow_dist_match": 0.9,
                        "tf_hard_validity": 1.0,
                        "tf_violations": 0,
                    },
                    "macro": {"loss": 1.0, "top1_acc": 0.5, "hold_acc": 0.8},
                },
            }
            with mock.patch.object(
                cli.runner,
                "evaluate_selection_ensemble",
                return_value=fake_rep,
                autospec=True,
            ):
                rc = cli.main(
                    ["--checkpoints", "a.pt", "b.pt", "--output_json", str(out_json)]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(out_json.is_file())

            with mock.patch.object(
                cli.roll_predict,
                "run_roll_head_ensemble_cli",
                return_value={},
                autospec=True,
            ) as mock_roll:
                rc_roll = cli.main(
                    ["--checkpoints", "a.pt", "b.pt", "--roll_head_only"]
                )
            self.assertEqual(rc_roll, 0)
            mock_roll.assert_called_once()


if __name__ == "__main__":
    unittest.main()
