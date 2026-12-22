from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np

from stepcovnet.baselines.ddc import config, datasets, eval_cli, models, trainers
from stepcovnet.dataset_prep import models as prep_models


class EvalDdcPlacementScriptTest(unittest.TestCase):
    def test_build_parser_accepts_flags(self):
        args = eval_cli.build_parser().parse_args(
            [
                "--config",
                "cfg.json",
                "--model_path",
                "m.pt",
                "--output",
                "out.json",
                "--split",
                "val",
                "--slot48",
                "--device",
                "cpu",
            ]
        )
        self.assertEqual(args.config, "cfg.json")
        self.assertEqual(args.model_path, "m.pt")
        self.assertEqual(args.output, "out.json")
        self.assertTrue(args.slot48)
        self.assertEqual(args.device, "cpu")

    def test_resolve_model_path_override_and_unique(self):
        experiment = config.PlacementExperimentConfig(
            dataset=config.PlacementDatasetConfig(training_index_path="x.json"),
        )
        self.assertEqual(
            eval_cli.resolve_model_path(experiment, "ckpt.pt"),
            "ckpt.pt",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = pathlib.Path(tmpdir)
            (model_dir / "a.pt").write_bytes(b"x")
            experiment.run.model_output_dir = str(model_dir)
            resolved = eval_cli.resolve_model_path(experiment, "")
            self.assertTrue(resolved.endswith("a.pt"))
            (model_dir / "best.pt").write_bytes(b"best")
            self.assertTrue(
                eval_cli.resolve_model_path(experiment, "").endswith("best.pt")
            )
            (model_dir / "best.pt").unlink()
            (model_dir / "b.pt").write_bytes(b"y")
            with self.assertRaises(FileNotFoundError):
                eval_cli.resolve_model_path(experiment, "")

    def test_main_runs_eval_and_optional_slot48(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = pathlib.Path(tmpdir) / "models"
            model = models.build_clstm_placement_model(
                lstm_units=4,
                lstm_layers=1,
                dropout_rate=0.0,
                dnn_sizes=(4,),
            )
            ckpt = trainers.save_checkpoint(model, out_dir / "best.pt")
            experiment = config.PlacementExperimentConfig(
                dataset=config.PlacementDatasetConfig(
                    training_index_path=str(pathlib.Path(tmpdir) / "idx.json"),
                ),
                run=config.PlacementRunConfig(
                    model_output_dir=str(out_dir),
                    model_name="tiny",
                ),
            )
            cfg_path = pathlib.Path(tmpdir) / "cfg.json"
            cfg_path.write_text(json.dumps(experiment.as_dict()), encoding="utf-8")
            target = np.zeros((24,), dtype=np.float32)
            target[5] = 1.0
            target[15] = 1.0
            chart = datasets.PlacementChart(
                song_key="bundle/song",
                difficulty="hard",
                spec=np.zeros((24, 80, 3), dtype=np.float32),
                target=target,
                gt_times=np.array([0.05, 0.15], dtype=np.float64),
                first_onset=5,
                last_onset=15,
                bpm_segments=(prep_models.BpmSegment(start_beat=0.0, bpm=120.0),),
            )
            with (
                mock.patch.object(
                    eval_cli.wsl_gpu,
                    "guard_pytorch_gpu_job",
                    autospec=True,
                ),
                mock.patch.object(
                    eval_cli.datasets,
                    "load_split_charts",
                    return_value=[chart],
                    autospec=True,
                ),
            ):
                rc = eval_cli.main(
                    [
                        "--config",
                        str(cfg_path),
                        "--model_path",
                        str(ckpt),
                        "--device",
                        "cpu",
                        "--slot48",
                    ]
                )
            self.assertEqual(rc, 0)
            ddc_payload = json.loads(
                (out_dir / "eval_val_ddc.json").read_text(encoding="utf-8")
            )
            slot_payload = json.loads(
                (out_dir / "eval_val_slot48.json").read_text(encoding="utf-8")
            )
            self.assertEqual(ddc_payload["n_charts"], 1)
            self.assertEqual(slot_payload["metric"], "M-slot48")

            custom_out = pathlib.Path(tmpdir) / "custom.json"
            with (
                mock.patch.object(
                    eval_cli.wsl_gpu,
                    "guard_pytorch_gpu_job",
                    autospec=True,
                ),
                mock.patch.object(
                    eval_cli.datasets,
                    "load_split_charts",
                    return_value=[chart],
                    autospec=True,
                ),
            ):
                rc2 = eval_cli.main(
                    [
                        "--config",
                        str(cfg_path),
                        "--output",
                        str(custom_out),
                        "--device",
                        "cpu",
                    ]
                )
            self.assertEqual(rc2, 0)
            self.assertTrue(custom_out.is_file())


if __name__ == "__main__":
    unittest.main()
