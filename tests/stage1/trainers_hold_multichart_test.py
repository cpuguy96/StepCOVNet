from __future__ import annotations

import contextlib
import io
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import config, constants, evaluation, trainers
from tests.stage1._trainers_test_helpers import (
    _mock_report,
    _synthetic_chart,
)


class ItgptTrainersHoldMultichartTest(unittest.TestCase):
    """Tests for ITGPT trainer hold warmstart, fp16 multichart, and stage1 compile parity."""

    def test_perf_log_passes_audit_and_early_stopping_and_backup_cadence(self) -> None:
        from tools.ci import audit_train_log_perf

        chart = _synthetic_chart(n_beats=12)
        # Non-improving val_slot_f1_at_05 across epochs 1, 2, 3 -> patience=2 stops at ep 3.
        reports = [
            _mock_report(0.50, 0.55),
            _mock_report(0.45, 0.50),
            _mock_report(0.40, 0.45),
            _mock_report(0.60, 0.65),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = pathlib.Path(tmpdir) / "models"
            experiment = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path=str(pathlib.Path(tmpdir) / "missing.json"),
                    max_beats=constants.CHUNK_ALIGN,
                ),
                model=config.ItgptModelConfig(
                    d_model=16,
                    n_heads=4,
                    n_enc_layers=1,
                    cnn_hidden=4,
                    dropout_rate=0.0,
                ),
                run=config.ItgptRunConfig(
                    epoch=4,
                    steps_per_epoch=4,
                    validation_steps=1,
                    eval_slot_f1_every=1,
                    early_stopping_patience=2,
                    backup_every_epochs=0,
                    model_output_dir=str(model_dir),
                    callback_root_dir="",
                    model_name="es_smoke",
                    resume=False,
                ),
            )
            stdout_buf = io.StringIO()
            saved_paths: list[str] = []
            orig_save = trainers.save_checkpoint

            def _spy_save(m, p, *, extra=None):
                saved_paths.append(pathlib.Path(p).name)
                return orig_save(m, p, extra=extra)

            with (
                mock.patch(
                    "stepcovnet.stage1.trainers.datasets.load_split_charts",
                    return_value=[chart],
                    autospec=True,
                ),
                mock.patch(
                    "stepcovnet.stage1.trainers.evaluation.evaluate_slot48",
                    side_effect=reports + [_mock_report(0.50, 0.55)] * 4,
                    autospec=True,
                ),
                mock.patch(
                    "stepcovnet.stage1.trainers.evaluation.report_as_dict",
                    side_effect=lambda r, *, weights: {
                        **r.as_dict(),
                        "weights": weights,
                    },
                    autospec=True,
                ),
                mock.patch(
                    "stepcovnet.stage1.trainers.save_checkpoint",
                    side_effect=_spy_save,
                    autospec=True,
                ),
                contextlib.redirect_stdout(stdout_buf),
            ):
                trainers.train_placement(experiment, device="cpu")

            log_text = stdout_buf.getvalue()
            self.assertIn("[ep 001/004]", log_text)
            self.assertIn("[ep 003/004]", log_text)
            self.assertNotIn("[ep 004/004]", log_text)
            self.assertIn("[early stop] epoch=3/4", log_text)
            self.assertNotIn(trainers.BACKUP_FILENAME, saved_paths)

            log_file = pathlib.Path(tmpdir) / "train.log"
            log_file.write_text(log_text, encoding="utf-8")
            audit_report = audit_train_log_perf.audit_train_log_perf(log_file)
            self.assertEqual(audit_report["epochs_parsed"], 3)
            self.assertEqual(audit_report["status"], "PASS", msg=str(audit_report))

    def test_train_placement_fp16_mert_multichart_batch_and_tpu_wiring(self) -> None:
        n_beats = 12
        charts = [
            ddcl_datasets.DdclChart(
                song_key=f"bundle/mert_{i}",
                difficulty="hard",
                meter=8 + i,
                beat_audio=np.full((n_beats, 24, 16), 0.5, dtype=np.float16),
                stream=np.full(
                    (n_beats, ddcl_constants.STREAM_DIM), 140.0, dtype=np.float32
                ),
                slots=np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32),
                memlen=0,
            )
            for i in range(2)
        ]
        report = _mock_report(0.5, 0.55)
        with tempfile.TemporaryDirectory() as tmpdir:
            experiment = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path=str(pathlib.Path(tmpdir) / "missing.json"),
                    max_beats=constants.CHUNK_ALIGN,
                    batch_size=2,
                    audio_feature_type="mert",
                    n_frames_per_beat=24,
                    mert_cache_dtype=ddcl_constants.MERT_CACHE_DTYPE_FLOAT16,
                ),
                model=config.ItgptModelConfig(
                    d_model=16,
                    n_heads=4,
                    n_enc_layers=1,
                    dropout_rate=0.0,
                ),
                run=config.ItgptRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    validation_steps=1,
                    silence_negative_prob=0.5,
                    model_output_dir=str(pathlib.Path(tmpdir) / "models"),
                    callback_root_dir="",
                    model_name="fp16_bs2_smoke",
                    resume=False,
                ),
            )
            with (
                mock.patch(
                    "stepcovnet.stage1.trainers.datasets.load_split_charts",
                    return_value=charts,
                    autospec=True,
                ),
                mock.patch(
                    "stepcovnet.stage1.trainers.evaluation.evaluate_slot48",
                    return_value=report,
                    autospec=True,
                ),
                mock.patch(
                    "stepcovnet.stage1.trainers.evaluation.report_as_dict",
                    side_effect=lambda r, *, weights: {
                        **r.as_dict(),
                        "weights": weights,
                    },
                    autospec=True,
                ),
            ):
                trained = trainers.train_placement(experiment, device="cpu")
            self.assertEqual(trained.audio_feature_type, "mert")

            # Verify --device tpu CLI parsing and TPU runtime wiring (mocked on CPU).
            from stepcovnet.stage1 import train_cli

            cli_args = train_cli.build_parser().parse_args(
                ["--config", "c.json", "--device", "tpu", "--precision", "bf16"]
            )
            self.assertEqual(cli_args.device, "tpu")
            self.assertEqual(cli_args.precision, "bf16")

            fake_tpu = mock.create_autospec(torch.device, instance=True)
            fake_tpu.type = "tpu"
            cpu_dev = torch.device("cpu")
            orig_to = torch.nn.Module.to

            def _cpu_to(self_mod, *args, **kwargs):
                new_args = [cpu_dev if a is fake_tpu else a for a in args]
                if kwargs.get("device") is fake_tpu:
                    kwargs["device"] = cpu_dev
                return orig_to(self_mod, *new_args, **kwargs)

            orig_move_batch = trainers._move_batch

            def _tpu_sim_move_batch(batch, device, *, audio_dtype=None):
                target = cpu_dev if device is fake_tpu else device
                return orig_move_batch(batch, target, audio_dtype=audio_dtype)

            orig_zeros = torch.zeros

            def _cpu_zeros(*args, **kwargs):
                if kwargs.get("device") is fake_tpu:
                    kwargs["device"] = cpu_dev
                return orig_zeros(*args, **kwargs)

            with (
                mock.patch.object(
                    runtime, "resolve_device", return_value=fake_tpu, autospec=True
                ),
                mock.patch.object(
                    runtime,
                    "prepare_model_for_tpu",
                    side_effect=lambda m, d: m,
                    autospec=True,
                ) as spy_prep,
                mock.patch.object(
                    runtime,
                    "compile_for_device",
                    side_effect=lambda m, d, **kw: m,
                    autospec=True,
                ) as spy_compile,
                mock.patch.object(
                    trainers,
                    "_compile_tpu_callable",
                    side_effect=lambda fn, d: fn,
                    autospec=True,
                ) as spy_tpu_fn,
                mock.patch.object(
                    runtime,
                    "autocast_context",
                    side_effect=lambda d, dt: (
                        torch.amp.autocast("cpu", dtype=dt)
                        if dt is not None
                        else contextlib.nullcontext()
                    ),
                    autospec=True,
                ) as spy_ac,
                mock.patch.object(
                    runtime,
                    "optimizer_step",
                    side_effect=lambda opt, d, **kw: opt.step(),
                    autospec=True,
                ) as spy_opt,
                mock.patch.object(runtime, "synchronize", autospec=True) as spy_sync,
                mock.patch.object(
                    torch.nn.Module, "to", autospec=True, side_effect=_cpu_to
                ),
                mock.patch.object(
                    trainers,
                    "_move_batch",
                    side_effect=_tpu_sim_move_batch,
                    autospec=True,
                ),
                mock.patch.object(
                    torch, "zeros", side_effect=_cpu_zeros, autospec=True
                ),
                mock.patch(
                    "stepcovnet.stage1.trainers.datasets.load_split_charts",
                    return_value=charts,
                    autospec=True,
                ),
                mock.patch(
                    "stepcovnet.stage1.trainers.evaluation.evaluate_slot48",
                    return_value=report,
                    autospec=True,
                ),
                mock.patch(
                    "stepcovnet.stage1.trainers.evaluation.report_as_dict",
                    side_effect=lambda r, *, weights: {
                        **r.as_dict(),
                        "weights": weights,
                    },
                    autospec=True,
                ),
            ):
                experiment.run.model_output_dir = str(
                    pathlib.Path(tmpdir) / "tpu_models"
                )
                trainers.train_placement(experiment, device="tpu")
            spy_prep.assert_called()
            spy_compile.assert_called_once()
            spy_tpu_fn.assert_called()
            self.assertTrue(
                any(call.args[1] == torch.bfloat16 for call in spy_ac.call_args_list)
            )
            self.assertEqual(spy_opt.call_count, 2)
            self.assertGreaterEqual(spy_sync.call_count, 2)

    def test_train_placement_calibrated_losses_and_stage1_kd_npz(self) -> None:

        n_beats = 10
        charts = [
            ddcl_datasets.DdclChart(
                song_key=f"bundle/kd_{i}",
                difficulty="Hard" if i == 0 else "expert",
                meter=8 + i,
                beat_audio=np.full((n_beats, 24, 16), 0.25, dtype=np.float16),
                stream=np.full(
                    (n_beats, ddcl_constants.STREAM_DIM), 140.0, dtype=np.float32
                ),
                slots=np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32),
                memlen=0,
            )
            for i in range(2)
        ]
        charts[0].slots[0, 0] = 1.0
        charts[1].slots[1, 12] = 1.0
        report = _mock_report(0.55, 0.60)
        with tempfile.TemporaryDirectory() as tmpdir:
            kd_npz = pathlib.Path(tmpdir) / "teacher_probs.npz"
            teacher_preds = [
                np.full((n_beats, constants.N_SLOTS), 0.1, dtype=np.float32),
                np.full((n_beats, constants.N_SLOTS), 0.2, dtype=np.float32),
            ]
            teacher_preds[0][0, 0] = 0.85
            teacher_preds[1][1, 12] = 0.75
            evaluation.save_val_probs_npz(kd_npz, charts, teacher_preds)

            loaded_bundle = trainers.load_teacher_probs_bundle(kd_npz)
            self.assertIn(("bundle/kd_0", "hard", 8), loaded_bundle)
            self.assertIn(("bundle/kd_1", "expert", 9), loaded_bundle)
            self.assertEqual(
                loaded_bundle[("bundle/kd_0", "hard", 8)].dtype, np.float16
            )

            # Also verify 3D padded teacher bundle loading.
            kd_3d_npz = pathlib.Path(tmpdir) / "teacher_3d.npz"
            np.savez_compressed(
                kd_3d_npz,
                probs=np.stack(teacher_preds, axis=0).astype(np.float16),
                song_keys=np.asarray([c.song_key for c in charts]),
                difficulties=np.asarray([c.difficulty for c in charts]),
                meters=np.asarray([c.meter for c in charts], dtype=np.int32),
                n_beats=np.asarray([n_beats, n_beats], dtype=np.int32),
            )
            loaded_3d = trainers.load_teacher_probs_bundle(kd_3d_npz)
            self.assertEqual(
                loaded_3d[("bundle/kd_1", "expert", 9)].shape, (n_beats, 48)
            )

            for rdrop_w in (0.0, 0.5):
                with self.subTest(rdrop_kl_weight=rdrop_w):
                    experiment = config.ItgptExperimentConfig(
                        dataset=config.ItgptDatasetConfig(
                            training_index_path=str(
                                pathlib.Path(tmpdir) / "missing.json"
                            ),
                            max_beats=constants.CHUNK_ALIGN,
                            batch_size=2,
                            audio_feature_type="mert",
                            n_frames_per_beat=24,
                            mert_cache_dtype=ddcl_constants.MERT_CACHE_DTYPE_FLOAT16,
                        ),
                        model=config.ItgptModelConfig(
                            d_model=16,
                            n_heads=4,
                            n_enc_layers=1,
                            dropout_rate=0.1,
                        ),
                        run=config.ItgptRunConfig(
                            epoch=1,
                            steps_per_epoch=2,
                            validation_steps=1,
                            label_smoothing=0.02,
                            positive_only_smoothing=True,
                            chart_density_loss_weight=0.5,
                            beat_count_loss_weight=0.25,
                            soft_ece_loss_weight=0.2,
                            subdiv_quarter_pos_weight=0.95,
                            subdiv_16th_off_pos_weight=1.20,
                            subdiv_24th_pos_weight=1.40,
                            kd_teacher_probs_path=str(kd_npz),
                            kd_loss_weight=0.3,
                            kd_temperature=1.5,
                            rdrop_kl_weight=rdrop_w,
                            silence_negative_prob=0.5,
                            model_output_dir=str(
                                pathlib.Path(tmpdir) / f"kd_models_{rdrop_w}"
                            ),
                            callback_root_dir="",
                            model_name=f"kd_smoke_{rdrop_w}",
                            resume=False,
                        ),
                    )
                    with (
                        mock.patch(
                            "stepcovnet.stage1.trainers.datasets.load_split_charts",
                            return_value=charts,
                            autospec=True,
                        ),
                        mock.patch(
                            "stepcovnet.stage1.trainers.evaluation.evaluate_slot48",
                            return_value=report,
                            autospec=True,
                        ),
                        mock.patch(
                            "stepcovnet.stage1.trainers.evaluation.report_as_dict",
                            side_effect=lambda r, *, weights: {
                                **r.as_dict(),
                                "weights": weights,
                            },
                            autospec=True,
                        ),
                    ):
                        trained = trainers.train_placement(experiment, device="cpu")
                    for param in trained.parameters():
                        self.assertTrue(torch.isfinite(param).all())

            # Validate KD configuration error checks.
            bad_missing_path = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path=str(pathlib.Path(tmpdir) / "missing.json"),
                    max_beats=constants.CHUNK_ALIGN,
                ),
                model=config.ItgptModelConfig(
                    d_model=16, n_heads=4, n_enc_layers=1, dropout_rate=0.0
                ),
                run=config.ItgptRunConfig(
                    kd_loss_weight=0.3,
                    kd_teacher_probs_path="",
                    model_output_dir=str(pathlib.Path(tmpdir) / "bad1"),
                    callback_root_dir="",
                    resume=False,
                ),
            )
            with (
                mock.patch(
                    "stepcovnet.stage1.trainers.datasets.load_split_charts",
                    return_value=[_synthetic_chart()],
                    autospec=True,
                ),
                self.assertRaises(ValueError),
            ):
                trainers.train_placement(bad_missing_path, device="cpu")

            bad_unmatched = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path=str(pathlib.Path(tmpdir) / "missing.json"),
                    max_beats=constants.CHUNK_ALIGN,
                ),
                model=config.ItgptModelConfig(
                    d_model=16, n_heads=4, n_enc_layers=1, dropout_rate=0.0
                ),
                run=config.ItgptRunConfig(
                    kd_loss_weight=0.3,
                    kd_teacher_probs_path=str(kd_npz),
                    model_output_dir=str(pathlib.Path(tmpdir) / "bad2"),
                    callback_root_dir="",
                    resume=False,
                ),
            )
            with (
                mock.patch(
                    "stepcovnet.stage1.trainers.datasets.load_split_charts",
                    return_value=[_synthetic_chart()],
                    autospec=True,
                ),
                self.assertRaises(ValueError),
            ):
                trainers.train_placement(bad_unmatched, device="cpu")


if __name__ == "__main__":
    unittest.main()
