from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np

from stepcovnet.baselines.ddcl import config, eval_cli, models, trainers
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.slot48 import datasets, slots


def _tiny_mert_chart() -> datasets.DdclChart:
    segments = (prep_models.BpmSegment(start_beat=0.0, bpm=120.0),)
    gt_times = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    slot_mat = slots.times_to_slot_matrix(gt_times, 0.0, segments)
    n_beats = int(slot_mat.shape[0])
    return datasets.DdclChart(
        song_key="pack/song",
        difficulty="challenge",
        meter=8,
        beat_audio=np.zeros((n_beats, 4, 8), dtype=np.float32),
        stream=np.zeros((n_beats, 2), dtype=np.float32),
        slots=slot_mat,
        memlen=1,
        bpm_segments=segments,
        gt_times_sec=gt_times,
    )


class EvalDdclPlacementScriptTest(unittest.TestCase):
    def test_build_parser_modes(self):
        parser = eval_cli.build_parser()
        args = parser.parse_args(["--config", "cfg.json", "--diagnose_timing"])
        self.assertTrue(args.diagnose_timing)
        self.assertFalse(args.diagnose_grounding)
        args_g = parser.parse_args(["--config", "cfg.json", "--diagnose_grounding"])
        self.assertTrue(args_g.diagnose_grounding)
        with self.assertRaises(SystemExit):
            parser.parse_args(
                ["--config", "cfg.json", "--diagnose_timing", "--diagnose_grounding"]
            )

    def test_resolve_model_path_override_and_unique(self):
        experiment = config.DdclExperimentConfig(
            dataset=config.DdclDatasetConfig(training_index_path="x.json"),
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
            (model_dir / "last.pt").write_bytes(b"last")
            resolved = eval_cli.resolve_model_path(experiment, "")
            self.assertTrue(resolved.endswith("best.pt"))
            (model_dir / "b.pt").write_bytes(b"y")
            (model_dir / "best.pt").unlink()
            (model_dir / "last.pt").unlink()
            with self.assertRaises(FileNotFoundError):
                eval_cli.resolve_model_path(experiment, "")

    def test_main_runs_default_timing_and_grounding_modes(self):
        chart = _tiny_mert_chart()
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = pathlib.Path(tmpdir) / "models"
            model = models.build_mert_placement_model(
                memlen=1,
                n_frames=4,
                feature_dim=8,
                proj_dim=4,
                conv_filters=4,
                lstm_units=4,
                dropout_rate=0.0,
                dense_sizes=(4,),
            )
            trainers.save_checkpoint(model, out_dir / trainers.BEST_CHECKPOINT_FILENAME)
            experiment = config.DdclExperimentConfig(
                dataset=config.DdclDatasetConfig(
                    training_index_path=str(pathlib.Path(tmpdir) / "idx.json"),
                    memlen=1,
                    audio_feature_type="mert",
                    n_frames_per_beat=4,
                ),
                run=config.DdclRunConfig(
                    model_output_dir=str(out_dir),
                    model_name="tiny",
                ),
            )
            cfg_path = pathlib.Path(tmpdir) / "cfg.json"
            cfg_path.write_text(json.dumps(experiment.as_dict()), encoding="utf-8")
            with (
                mock.patch.object(
                    eval_cli.wsl_gpu, "guard_pytorch_gpu_job", autospec=True
                ),
                mock.patch.object(
                    eval_cli.datasets,
                    "load_split_charts",
                    return_value=[chart],
                    autospec=True,
                ),
            ):
                self.assertEqual(
                    eval_cli.main(["--config", str(cfg_path), "--device", "cpu"]), 0
                )
                self.assertEqual(
                    eval_cli.main(
                        [
                            "--config",
                            str(cfg_path),
                            "--device",
                            "cpu",
                            "--diagnose_timing",
                        ]
                    ),
                    0,
                )
                self.assertEqual(
                    eval_cli.main(
                        [
                            "--config",
                            str(cfg_path),
                            "--device",
                            "cpu",
                            "--diagnose_grounding",
                        ]
                    ),
                    0,
                )
            self.assertEqual(
                json.loads(
                    (out_dir / "eval_val_slot48.json").read_text(encoding="utf-8")
                )["metric"],
                "M-slot48",
            )
            self.assertEqual(
                json.loads(
                    (out_dir / "eval_val_timing_diag.json").read_text(encoding="utf-8")
                )["metric"],
                "timing_match_diagnostic",
            )
            self.assertEqual(
                json.loads(
                    (out_dir / "eval_val_grounding.json").read_text(encoding="utf-8")
                )["metric"],
                "audio_grounding_ablation",
            )


if __name__ == "__main__":
    unittest.main()
