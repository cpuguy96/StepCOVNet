from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from unittest import mock

from stepcovnet.baselines.ddc import config, train_cli


class DdcTrainCliTest(unittest.TestCase):
    def test_build_parser_and_main_overrides(self) -> None:
        parser = train_cli.build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args([])
        with tempfile.TemporaryDirectory() as tmpdir:
            experiment = config.PlacementExperimentConfig(
                dataset=config.PlacementDatasetConfig(
                    training_index_path=str(pathlib.Path(tmpdir) / "idx.json"),
                    batch_size=8,
                ),
                run=config.PlacementRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    model_output_dir=str(pathlib.Path(tmpdir) / "out"),
                ),
            )
            cfg_path = pathlib.Path(tmpdir) / "cfg.json"
            cfg_path.write_text(json.dumps(experiment.as_dict()), encoding="utf-8")
            captured: list[config.PlacementExperimentConfig] = []
            with (
                mock.patch.object(
                    train_cli.wsl_gpu,
                    "guard_pytorch_gpu_job",
                    autospec=True,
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
                            "--paper_faithful",
                            "--epochs",
                            "3",
                            "--batch_size",
                            "4",
                            "--steps_per_epoch",
                            "2",
                            "--model_output_dir",
                            override_dir,
                        ]
                    ),
                    0,
                )
            self.assertEqual(len(captured), 2)
            self.assertFalse(captured[0].paper_faithful)
            self.assertEqual(captured[0].dataset.batch_size, 8)
            self.assertTrue(captured[1].paper_faithful)
            self.assertEqual(captured[1].run.epoch, 3)
            self.assertEqual(captured[1].dataset.batch_size, 4)
            self.assertEqual(captured[1].run.steps_per_epoch, 2)
            self.assertEqual(captured[1].run.model_output_dir, override_dir)


if __name__ == "__main__":
    unittest.main()
