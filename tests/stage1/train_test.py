from __future__ import annotations

import unittest
from unittest import mock

from stepcovnet.stage1 import config, train


class Stage1TrainEntrypointTest(unittest.TestCase):
    def test_main_parses_args_applies_overrides_and_invokes_trainer(self) -> None:
        exp = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(training_index_path="idx.json"),
        )
        with (
            mock.patch.object(
                train.config.ItgptExperimentConfig,
                "from_json",
                return_value=exp,
                autospec=True,
            ) as spy_cfg,
            mock.patch.object(
                train.pc,
                "apply_train_cli_overrides",
                autospec=True,
            ) as spy_ov,
            mock.patch.object(
                train.trainers,
                "train_placement",
                autospec=True,
            ) as spy_train,
        ):
            rc = train.main(
                [
                    "--config",
                    "cfg.json",
                    "--device",
                    "cpu",
                    "--precision",
                    "fp32",
                    "--compile",
                    "--fresh",
                ]
            )
        self.assertEqual(rc, 0)
        spy_cfg.assert_called_once_with("cfg.json")
        spy_ov.assert_called_once()
        spy_train.assert_called_once_with(
            exp, device="cpu", precision="fp32", compile_model=True
        )
