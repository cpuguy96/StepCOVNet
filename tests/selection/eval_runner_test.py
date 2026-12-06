"""Mirrored fast unit tests for ``stepcovnet.selection.eval_runner``."""

from __future__ import annotations

import pathlib
import unittest

import torch

from stepcovnet.selection import eval as selection_eval
from stepcovnet.selection import eval_runner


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
