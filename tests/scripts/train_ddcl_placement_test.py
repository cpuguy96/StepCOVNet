"""Tests for scripts/train_ddcl_placement.py helpers."""

from __future__ import annotations

import unittest

from scripts import train_ddcl_placement


class TrainDdclPlacementScriptTest(unittest.TestCase):
    def test_parser_requires_config(self):
        parser = train_ddcl_placement._build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args([])
        args = parser.parse_args(
            ["--config", "configs/ddc/ddcl_placement_fraxtil_smoke.json"]
        )
        self.assertTrue(args.config.endswith("ddcl_placement_fraxtil_smoke.json"))
        self.assertFalse(args.fresh)
        fresh = parser.parse_args(
            [
                "--config",
                "configs/ddc/ddcl_placement_fraxtil_smoke.json",
                "--fresh",
            ]
        )
        self.assertTrue(fresh.fresh)


if __name__ == "__main__":
    unittest.main()
