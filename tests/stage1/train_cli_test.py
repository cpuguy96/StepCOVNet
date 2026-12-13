from __future__ import annotations

import unittest

from stepcovnet.stage1 import train_cli


class TrainItgptPlacementScriptTest(unittest.TestCase):
    def test_parser_requires_config(self):
        parser = train_cli.build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args([])
        args = parser.parse_args(
            ["--config", "configs/baselines/itgpt_placement_fraxtil_exp_smoke.json"]
        )
        self.assertTrue(args.config.endswith("itgpt_placement_fraxtil_exp_smoke.json"))
        self.assertFalse(args.fresh)
        self.assertFalse(args.resume)
        self.assertIsNone(args.init_weights)

        resume_args = parser.parse_args(
            [
                "--config",
                "configs/baselines/itgpt_placement_fraxtil_exp_smoke.json",
                "--resume",
            ]
        )
        self.assertTrue(resume_args.resume)
        self.assertFalse(resume_args.fresh)

        ft_args = parser.parse_args(
            [
                "--config",
                "configs/baselines/itgpt_placement_fraxtil_exp_smoke.json",
                "--init_weights",
                "models/pretrained.pt",
            ]
        )
        self.assertEqual(ft_args.init_weights, "models/pretrained.pt")


if __name__ == "__main__":
    unittest.main()
