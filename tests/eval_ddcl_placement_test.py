"""Tests for scripts/eval_ddcl_placement.py helpers."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

from scripts import eval_ddcl_placement
from stepcovnet.ddcl import config


class EvalDdclPlacementScriptTest(unittest.TestCase):
    def test_resolve_model_path_override_and_unique(self):
        experiment = config.DdclExperimentConfig(
            dataset=config.DdclDatasetConfig(training_index_path="x.json"),
        )
        self.assertEqual(
            eval_ddcl_placement._resolve_model_path(experiment, "ckpt.pt"),
            "ckpt.pt",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = pathlib.Path(tmpdir)
            (model_dir / "a.pt").write_bytes(b"x")
            experiment.run.model_output_dir = str(model_dir)
            resolved = eval_ddcl_placement._resolve_model_path(experiment, "")
            self.assertTrue(resolved.endswith("a.pt"))
            (model_dir / "best.pt").write_bytes(b"best")
            (model_dir / "last.pt").write_bytes(b"last")
            resolved = eval_ddcl_placement._resolve_model_path(experiment, "")
            self.assertTrue(resolved.endswith("best.pt"))
            (model_dir / "b.pt").write_bytes(b"y")
            (model_dir / "best.pt").unlink()
            (model_dir / "last.pt").unlink()
            with self.assertRaises(FileNotFoundError):
                eval_ddcl_placement._resolve_model_path(experiment, "")


if __name__ == "__main__":
    unittest.main()
