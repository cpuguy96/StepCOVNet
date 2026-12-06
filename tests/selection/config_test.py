"""Mirrored fast unit tests for ``stepcovnet.selection.config``."""

from __future__ import annotations

import unittest

from stepcovnet.selection import config


class SelectionConfigModuleTest(unittest.TestCase):
    def test_public_all_and_experiment_roundtrip(self) -> None:
        self.assertTrue(all(not sym.startswith("_") for sym in config.__all__))
        for sym in config.__all__:
            self.assertTrue(hasattr(config, sym), msg=sym)

        exp = config.SelectionExperimentConfig.from_dict(
            {
                "dataset": {"training_index_path": "training_index.json"},
                "model": {
                    "model_type": "ddc_lstm",
                    "lstm_units": 64,
                    "fc_dims": [32, 16],
                },
                "run": {"epoch": 5, "eval_precision": "bf16"},
            }
        )
        self.assertEqual(exp.run.epoch, 5)
        self.assertEqual(exp.run.eval_precision, "bf16")
        self.assertEqual(exp.model.model_type, "ddc_lstm")
