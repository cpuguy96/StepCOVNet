from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from unittest import mock

from stepcovnet.baselines.ddcl import config, train_cli


class TrainDdclPlacementScriptTest(unittest.TestCase):
    def test_parser_requires_config(self):
        parser = train_cli.build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args([])
        args = parser.parse_args(
            ["--config", "configs/baselines/ddcl_placement_fraxtil_smoke.json"]
        )
        self.assertTrue(args.config.endswith("ddcl_placement_fraxtil_smoke.json"))
        self.assertFalse(args.fresh)
        fresh = parser.parse_args(
            [
                "--config",
                "configs/baselines/ddcl_placement_fraxtil_smoke.json",
                "--fresh",
            ]
        )
        self.assertTrue(fresh.fresh)

    def test_main_applies_overrides(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            experiment = config.DdclExperimentConfig(
                dataset=config.DdclDatasetConfig(
                    training_index_path=str(pathlib.Path(tmpdir) / "idx.json"),
                    batch_size=8,
                ),
                run=config.DdclRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    model_output_dir=str(pathlib.Path(tmpdir) / "out"),
                    resume=True,
                ),
            )
            cfg_path = pathlib.Path(tmpdir) / "cfg.json"
            cfg_path.write_text(json.dumps(experiment.as_dict()), encoding="utf-8")
            captured: list[config.DdclExperimentConfig] = []
            with (
                mock.patch.object(
                    train_cli.wsl_gpu, "guard_pytorch_gpu_job", autospec=True
                ),
                mock.patch.object(
                    train_cli.trainers,
                    "train_placement",
                    side_effect=lambda exp: captured.append(exp),
                    autospec=True,
                ),
            ):
                self.assertEqual(train_cli.main(["--config", str(cfg_path)]), 0)
                override_dir = str(pathlib.Path(tmpdir) / "custom")
                self.assertEqual(
                    train_cli.main(
                        [
                            "--config",
                            str(cfg_path),
                            "--epochs",
                            "3",
                            "--batch_size",
                            "4",
                            "--steps_per_epoch",
                            "2",
                            "--model_output_dir",
                            override_dir,
                            "--fresh",
                        ]
                    ),
                    0,
                )
            self.assertEqual(len(captured), 2)
            self.assertTrue(captured[0].run.resume)
            self.assertEqual(captured[1].run.epoch, 3)
            self.assertEqual(captured[1].dataset.batch_size, 4)
            self.assertEqual(captured[1].run.steps_per_epoch, 2)
            self.assertEqual(captured[1].run.model_output_dir, override_dir)
            self.assertFalse(captured[1].run.resume)


if __name__ == "__main__":
    unittest.main()
