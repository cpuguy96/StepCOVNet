"""Tests for scripts/eval_ddc_placement.py helpers."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

from scripts import eval_ddc_placement
from stepcovnet.ddc import config


class EvalDdcPlacementScriptTest(unittest.TestCase):
    def test_resolve_model_path_override_and_unique(self):
        experiment = config.PlacementExperimentConfig(
            dataset=config.PlacementDatasetConfig(training_index_path="x.json"),
        )
        self.assertEqual(
            eval_ddc_placement._resolve_model_path(experiment, "ckpt.pt"),
            "ckpt.pt",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = pathlib.Path(tmpdir)
            (model_dir / "a.pt").write_bytes(b"x")
            experiment.run.model_output_dir = str(model_dir)
            resolved = eval_ddc_placement._resolve_model_path(experiment, "")
            self.assertTrue(resolved.endswith("a.pt"))
            (model_dir / "b.pt").write_bytes(b"y")
            with self.assertRaises(FileNotFoundError):
                eval_ddc_placement._resolve_model_path(experiment, "")


if __name__ == "__main__":
    unittest.main()
