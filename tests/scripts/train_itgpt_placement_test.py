"""Tests for scripts/train_itgpt_placement.py helpers."""

from __future__ import annotations

import unittest

from scripts import train_itgpt_placement


class TrainItgptPlacementScriptTest(unittest.TestCase):
    def test_parser_requires_config(self):
        parser = train_itgpt_placement._build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args([])
        args = parser.parse_args(
            ["--config", "configs/ddc/itgpt_placement_fraxtil_exp_smoke.json"]
        )
        self.assertTrue(args.config.endswith("itgpt_placement_fraxtil_exp_smoke.json"))
        self.assertFalse(args.fresh)
        self.assertIsNone(args.init_weights)

        ft_args = parser.parse_args(
            [
                "--config",
                "configs/ddc/itgpt_placement_fraxtil_exp_smoke.json",
                "--init_weights",
                "models/pretrained.pt",
            ]
        )
        self.assertEqual(ft_args.init_weights, "models/pretrained.pt")


if __name__ == "__main__":
    unittest.main()
