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

    def test_main_overrides_and_resume_fresh(self) -> None:
        from unittest import mock

        from stepcovnet.stage1 import config

        exp = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(training_index_path="idx.json"),
        )
        with (
            mock.patch.object(
                train_cli.wsl_gpu, "guard_pytorch_gpu_job", autospec=True
            ) as spy_gpu,
            mock.patch.object(
                train_cli.config.ItgptExperimentConfig,
                "from_json",
                return_value=exp,
                autospec=True,
            ),
            mock.patch.object(
                train_cli.trainers, "train_placement", autospec=True
            ) as spy_train,
        ):
            rc = train_cli.main(
                [
                    "--config",
                    "cfg.json",
                    "--epochs",
                    "5",
                    "--steps_per_epoch",
                    "10",
                    "--model_output_dir",
                    "out_dir",
                    "--init_weights",
                    "init.pt",
                    "--fresh",
                    "--precision",
                    "fp32",
                    "--compile",
                ]
            )
            self.assertEqual(rc, 0)
            spy_gpu.assert_called_once()
            self.assertEqual(exp.run.epoch, 5)
            self.assertEqual(exp.run.steps_per_epoch, 10)
            self.assertEqual(exp.run.model_output_dir, "out_dir")
            self.assertEqual(exp.run.init_weights_path, "init.pt")
            self.assertFalse(exp.run.resume)
            spy_train.assert_called_once()

            rc2 = train_cli.main(
                ["--config", "cfg.json", "--device", "cpu", "--resume"]
            )
            self.assertEqual(rc2, 0)
            self.assertTrue(exp.run.resume)
            rc3 = train_cli.main(["--config", "cfg.json", "--device", "cpu"])
            self.assertEqual(rc3, 0)


if __name__ == "__main__":
    unittest.main()
