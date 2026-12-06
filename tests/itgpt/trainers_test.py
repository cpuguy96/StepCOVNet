"""Tests for PyTorch ITGPT placement trainers."""

from __future__ import annotations

import contextlib
import io
import json
import pathlib
import sys
import tempfile
import threading
import time
import unittest
import warnings
from unittest import mock

import numpy as np
import torch

from stepcovnet import beat_tracking, generator, runtime, wsl_gpu
from stepcovnet.ddcl import constants as ddcl_constants
from stepcovnet.ddcl import datasets as ddcl_datasets
from stepcovnet.itgpt import (
    arch_families,
    config,
    constants,
    evaluation,
    losses,
    models,
    trainers,
)


def _synthetic_chart(*, n_beats: int = 6) -> ddcl_datasets.DdclChart:
    """Return a short in-memory chart for trainer tests."""
    slots = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
    slots[0, 0] = 1.0
    stream = np.zeros((n_beats, ddcl_constants.STREAM_DIM), dtype=np.float32)
    stream[:, 1] = 140.0
    return ddcl_datasets.DdclChart(
        song_key="bundle/song",
        difficulty="easy",
        meter=5,
        beat_audio=np.zeros(
            (
                n_beats,
                constants.N_FRAMES_PER_BEAT,
                constants.N_MELS,
                constants.N_CHANNELS,
            ),
            dtype=np.float32,
        ),
        stream=stream,
        slots=slots,
        memlen=0,
    )


def _mock_report(f1_at_05: float = 0.55, f1_max: float = 0.60) -> mock.Mock:
    report = mock.Mock()
    report.f1_at_05 = f1_at_05
    report.f1_max = f1_max
    report.best_threshold = 0.45
    report.as_dict.return_value = {"f1_at_05": f1_at_05, "f1_max": f1_max}
    return report


class ItgptTrainersTest(unittest.TestCase):
    def test_tensorboard_run_log_dir_is_timestamped_child(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = trainers.tensorboard_run_log_dir(tmpdir, "smoke")
            self.assertEqual(log_dir.parent, pathlib.Path(tmpdir) / "logs")
            self.assertTrue(log_dir.name.endswith("-smoke"))
            self.assertTrue(log_dir.is_dir())

    def test_train_placement_writes_artifacts(self) -> None:
        chart = _synthetic_chart()
        report = _mock_report(0.1, 0.2)
        with tempfile.TemporaryDirectory() as tmpdir:
            experiment = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path=str(pathlib.Path(tmpdir) / "missing.json"),
                    max_beats=constants.CHUNK_ALIGN,
                ),
                model=config.ItgptModelConfig(
                    d_model=32,
                    n_heads=4,
                    n_enc_layers=1,
                    cnn_hidden=8,
                    dropout_rate=0.0,
                ),
                run=config.ItgptRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    validation_steps=1,
                    model_output_dir=str(pathlib.Path(tmpdir) / "models"),
                    callback_root_dir=str(pathlib.Path(tmpdir) / "callbacks"),
                    model_name="smoke",
                    resume=False,
                ),
            )
            with (
                mock.patch(
                    "stepcovnet.itgpt.trainers.datasets.load_split_charts",
                    return_value=[chart],
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.evaluate_slot48",
                    return_value=report,
                ) as mock_eval,
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.report_as_dict",
                    side_effect=lambda r, *, weights: {
                        **r.as_dict(),
                        "weights": weights,
                    },
                ),
            ):
                trainers.train_placement(experiment, device="cpu")
            saved = pathlib.Path(tmpdir) / "models" / "smoke.pt"
            best = pathlib.Path(tmpdir) / "models" / "best.pt"
            last = pathlib.Path(tmpdir) / "models" / "last.pt"
            eval_path = pathlib.Path(tmpdir) / "models" / "eval_val_slot48.json"
            best_eval = pathlib.Path(tmpdir) / "models" / "eval_val_slot48_best.json"
            self.assertTrue(saved.is_file())
            self.assertTrue(best.is_file())
            self.assertTrue(last.is_file())
            payload = json.loads(eval_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["f1_max"], 0.2)
            self.assertEqual(payload["weights"], "last")
            best_payload = json.loads(best_eval.read_text(encoding="utf-8"))
            self.assertEqual(best_payload["weights"], "best")
            self.assertEqual(mock_eval.call_count, 2)
            log_root = pathlib.Path(tmpdir) / "callbacks" / "logs"
            run_dirs = [path for path in log_root.iterdir() if path.is_dir()]
            self.assertEqual(len(run_dirs), 1)
            self.assertTrue(run_dirs[0].name.endswith("-smoke"))

    def test_train_placement_rejects_empty_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            experiment = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path=str(pathlib.Path(tmpdir) / "missing.json"),
                    max_beats=constants.CHUNK_ALIGN,
                ),
            )
            with (
                mock.patch(
                    "stepcovnet.itgpt.trainers.datasets.load_split_charts",
                    return_value=[],
                ),
                self.assertRaises(ValueError),
            ):
                trainers.train_placement(experiment, device="cpu")
            with (
                mock.patch(
                    "stepcovnet.itgpt.trainers.datasets.load_split_charts",
                    side_effect=[[_synthetic_chart()], []],
                ),
                self.assertRaises(ValueError),
            ):
                trainers.train_placement(experiment, device="cpu")

    def test_train_placement_mert_and_periodic_slot_f1_checkpoint(self) -> None:
        n_beats = 6
        slots = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
        slots[0, 0] = 1.0
        stream = np.zeros((n_beats, ddcl_constants.STREAM_DIM), dtype=np.float32)
        stream[:, 1] = 140.0
        mert_chart = ddcl_datasets.DdclChart(
            song_key="bundle/mert",
            difficulty="easy",
            meter=5,
            beat_audio=np.zeros((n_beats, 24, 16), dtype=np.float32),
            stream=stream,
            slots=slots,
            memlen=0,
        )
        report = _mock_report(0.55, 0.60)
        with tempfile.TemporaryDirectory() as tmpdir:
            experiment = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path=str(pathlib.Path(tmpdir) / "missing.json"),
                    max_beats=constants.CHUNK_ALIGN,
                    audio_feature_type="mert",
                    n_frames_per_beat=24,
                ),
                model=config.ItgptModelConfig(
                    d_model=32,
                    n_heads=4,
                    n_enc_layers=1,
                    dropout_rate=0.1,
                ),
                run=config.ItgptRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    validation_steps=1,
                    weight_decay=0.0,
                    eval_slot_f1_every=1,
                    model_output_dir=str(pathlib.Path(tmpdir) / "models"),
                    callback_root_dir="",
                    model_name="mert_smoke",
                    resume=False,
                ),
            )
            with (
                mock.patch(
                    "stepcovnet.itgpt.trainers.datasets.load_split_charts",
                    return_value=[mert_chart],
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.evaluate_slot48",
                    return_value=report,
                ) as mock_eval,
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.report_as_dict",
                    side_effect=lambda r, *, weights: {
                        **r.as_dict(),
                        "weights": weights,
                    },
                ),
            ):
                model = trainers.train_placement(experiment, device="cpu")
            self.assertEqual(model.audio_feature_type, "mert")
            best_f1 = pathlib.Path(tmpdir) / "models" / "best_slot_f1.pt"
            best_f1_eval = (
                pathlib.Path(tmpdir) / "models" / "eval_val_slot48_best_f1.json"
            )
            self.assertTrue(best_f1.is_file())
            self.assertTrue(best_f1_eval.is_file())
            payload = json.loads(best_f1_eval.read_text(encoding="utf-8"))
            self.assertEqual(payload["weights"], "best_slot_f1")
            # 1 periodic eval + 3 final evals (last, best, best_slot_f1)
            self.assertEqual(mock_eval.call_count, 4)

    def test_learning_rate_for_step_constant_and_cosine(self) -> None:
        const_cfg = config.ItgptRunConfig(learning_rate=1e-4, lr_schedule="constant")
        self.assertEqual(trainers.learning_rate_for_step(const_cfg, 0), 1e-4)
        self.assertEqual(trainers.learning_rate_for_step(const_cfg, 100), 1e-4)

        no_warmup_cfg = config.ItgptRunConfig(
            epoch=10,
            steps_per_epoch=4,
            learning_rate=1e-4,
            min_learning_rate=1e-6,
            lr_schedule="cosine",
            warmup_epochs=0,
        )
        self.assertAlmostEqual(
            trainers.learning_rate_for_step(no_warmup_cfg, 0), 1e-4, places=8
        )
        self.assertAlmostEqual(
            trainers.learning_rate_for_step(no_warmup_cfg, 20), 5.05e-5, places=8
        )
        self.assertAlmostEqual(
            trainers.learning_rate_for_step(no_warmup_cfg, 40), 1e-6, places=8
        )

        with_warmup_cfg = config.ItgptRunConfig(
            epoch=10,
            steps_per_epoch=4,
            learning_rate=1e-4,
            min_learning_rate=1e-6,
            lr_schedule="cosine",
            warmup_epochs=2,
        )
        self.assertAlmostEqual(
            trainers.learning_rate_for_step(with_warmup_cfg, 0), 1e-6, places=8
        )
        self.assertAlmostEqual(
            trainers.learning_rate_for_step(with_warmup_cfg, 4), 5.05e-5, places=8
        )
        self.assertAlmostEqual(
            trainers.learning_rate_for_step(with_warmup_cfg, 8), 1e-4, places=8
        )
        self.assertAlmostEqual(
            trainers.learning_rate_for_step(with_warmup_cfg, 24), 5.05e-5, places=8
        )
        self.assertAlmostEqual(
            trainers.learning_rate_for_step(with_warmup_cfg, 40), 1e-6, places=8
        )

    def test_focal_and_label_smoothing_loss_math(self) -> None:
        y_true = torch.zeros((1, 4, constants.N_SLOTS), dtype=torch.float32)
        y_true[0, 0, 0] = 1.0
        y_true[0, 1, 12] = 1.0
        probs = torch.full((1, 4, constants.N_SLOTS), 0.1, dtype=torch.float32)
        probs[0, 0, 0] = 0.9
        probs[0, 1, 12] = 0.4
        logits = torch.logit(probs)
        mask = torch.tensor([[1.0, 1.0, 0.0, 0.0]], dtype=torch.float32)

        plain_loss = trainers.ItgptPlacementLoss(label_smoothing=0.0)
        plain_val = float(plain_loss(logits, y_true, mask).item())
        self.assertGreater(plain_val, 0.0)

        # Under label_smoothing=0.02, calibrated 0.99/0.01 incurs lower loss
        # than over-confident 0.9999/1e-4.
        y2 = torch.zeros((1, 2, constants.N_SLOTS), dtype=torch.float32)
        y2[0, 0, 0] = 1.0
        m2 = torch.ones((1, 2), dtype=torch.float32)
        p_cal = torch.full((1, 2, constants.N_SLOTS), 0.01, dtype=torch.float32)
        p_cal[0, 0, 0] = 0.99
        p_over = torch.full((1, 2, constants.N_SLOTS), 1e-4, dtype=torch.float32)
        p_over[0, 0, 0] = 0.9999
        ls_loss = trainers.ItgptPlacementLoss(label_smoothing=0.02)
        cal_val = float(ls_loss(torch.logit(p_cal), y2, m2).item())
        over_val = float(ls_loss(torch.logit(p_over), y2, m2).item())
        self.assertGreater(over_val, cal_val)

    def test_train_placement_with_cosine_grad_accum_ema_and_label_smoothing(
        self,
    ) -> None:
        chart = _synthetic_chart()
        report = _mock_report(0.5, 0.55)
        with tempfile.TemporaryDirectory() as tmpdir:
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
                    epoch=2,
                    steps_per_epoch=2,
                    validation_steps=1,
                    learning_rate=1e-4,
                    min_learning_rate=1e-6,
                    lr_schedule="cosine",
                    warmup_epochs=1,
                    label_smoothing=0.02,
                    dice_loss_weight=0.25,
                    gradient_accumulation_steps=2,
                    use_ema=True,
                    ema_momentum=0.995,
                    eval_slot_f1_every=1,
                    model_output_dir=str(pathlib.Path(tmpdir) / "models"),
                    callback_root_dir="",
                    model_name="full_smoke",
                    resume=False,
                ),
            )
            with (
                mock.patch(
                    "stepcovnet.itgpt.trainers.datasets.load_split_charts",
                    return_value=[chart],
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.evaluate_slot48",
                    return_value=report,
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.report_as_dict",
                    side_effect=lambda r, *, weights: {
                        **r.as_dict(),
                        "weights": weights,
                    },
                ),
            ):
                trainers.train_placement(experiment, device="cpu")
            for name in ("full_smoke.pt", "best.pt", "best_slot_f1.pt"):
                ckpt = pathlib.Path(tmpdir) / "models" / name
                self.assertTrue(ckpt.is_file())
                reloaded = trainers.load_placement_model(ckpt, device="cpu")
                self.assertEqual(reloaded.d_model, 16)

    def test_train_placement_reuses_same_validation_subset_every_epoch(self) -> None:
        val_charts = [
            ddcl_datasets.DdclChart(
                song_key=f"bundle/val_{idx}",
                difficulty="easy",
                meter=meter,
                beat_audio=np.zeros(
                    (
                        6,
                        constants.N_FRAMES_PER_BEAT,
                        constants.N_MELS,
                        constants.N_CHANNELS,
                    ),
                    dtype=np.float32,
                ),
                stream=np.full((6, ddcl_constants.STREAM_DIM), 140.0, dtype=np.float32),
                slots=np.zeros((6, constants.N_SLOTS), dtype=np.float32),
                memlen=0,
            )
            for idx, meter in enumerate((1, 5, 9, 13))
        ]
        train_chart = _synthetic_chart()
        report = _mock_report(0.5, 0.55)
        val_difficulties: list[float] = []
        orig_forward_logits = models.ItgptPlacementModel.forward_logits

        def _spy_forward_logits(
            self_model: models.ItgptPlacementModel,
            inputs: dict[str, torch.Tensor],
        ) -> torch.Tensor:
            if not self_model.training:
                val_difficulties.append(float(inputs["difficulty"].item()))
            return orig_forward_logits(self_model, inputs)

        with tempfile.TemporaryDirectory() as tmpdir:
            experiment = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path=str(pathlib.Path(tmpdir) / "missing.json"),
                    max_beats=constants.CHUNK_ALIGN,
                ),
                model=config.ItgptModelConfig(
                    d_model=32,
                    n_heads=4,
                    n_enc_layers=1,
                    cnn_hidden=8,
                    dropout_rate=0.0,
                ),
                run=config.ItgptRunConfig(
                    epoch=2,
                    steps_per_epoch=1,
                    validation_steps=3,
                    eval_slot_f1_every=0,
                    model_output_dir=str(pathlib.Path(tmpdir) / "models"),
                    callback_root_dir="",
                    model_name="det_val_smoke",
                    resume=False,
                ),
            )
            with (
                mock.patch(
                    "stepcovnet.itgpt.trainers.datasets.load_split_charts",
                    side_effect=[[train_chart], val_charts],
                ),
                mock.patch.object(
                    models.ItgptPlacementModel,
                    "forward_logits",
                    autospec=True,
                    side_effect=_spy_forward_logits,
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.evaluate_slot48",
                    return_value=report,
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.report_as_dict",
                    side_effect=lambda r, *, weights: {
                        **r.as_dict(),
                        "weights": weights,
                    },
                ),
            ):
                trainers.train_placement(experiment, device="cpu")
        self.assertEqual(len(val_difficulties), 6)
        self.assertEqual(val_difficulties[:3], val_difficulties[3:])

    def test_compile_placement_blocks_compiles_submodules_and_preserves_keys(
        self,
    ) -> None:
        model = models.build_itgpt_placement_model(
            d_model=16,
            n_heads=2,
            n_enc_layers=2,
            dropout_rate=0.0,
            max_beats=constants.CHUNK_ALIGN,
            audio_feature_type="mert",
            n_frames_per_beat=24,
            feature_dim=16,
        )
        keys_before = list(model.state_dict().keys())
        compiled_targets: list[tuple[torch.nn.Module, bool]] = []

        def _spy_compile(
            self_mod: torch.nn.Module, *args: object, **kwargs: object
        ) -> None:
            del args
            compiled_targets.append((self_mod, bool(kwargs.get("dynamic"))))

        with mock.patch.object(
            torch.nn.Module,
            "compile",
            autospec=True,
            side_effect=_spy_compile,
        ):
            trainers.compile_placement_blocks(model)

        expected = [
            model.beat_mert,
            model.level1,
            model.level2,
            model.level3,
            model.level4,
            model.level5,
            model.level6[0],
            model.level6[1],
        ]
        self.assertEqual([mod for mod, _ in compiled_targets], expected)
        self.assertTrue(all(dyn for _, dyn in compiled_targets))
        self.assertEqual(list(model.state_dict().keys()), keys_before)

    def test_train_placement_with_beat_aux_head_and_loss_weight(self) -> None:
        chart = _synthetic_chart()
        report = _mock_report(0.52, 0.57)
        with tempfile.TemporaryDirectory() as tmpdir:
            experiment = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path=str(pathlib.Path(tmpdir) / "missing.json"),
                    max_beats=constants.CHUNK_ALIGN,
                ),
                model=config.ItgptModelConfig(
                    d_model=32,
                    n_heads=4,
                    n_enc_layers=1,
                    cnn_hidden=8,
                    dropout_rate=0.0,
                    beat_aux_head=True,
                ),
                run=config.ItgptRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    validation_steps=1,
                    beat_aux_loss_weight=0.15,
                    model_output_dir=str(pathlib.Path(tmpdir) / "models"),
                    callback_root_dir="",
                    model_name="beataux_smoke",
                    resume=False,
                ),
            )
            with (
                mock.patch(
                    "stepcovnet.itgpt.trainers.datasets.load_split_charts",
                    return_value=[chart],
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.evaluate_slot48",
                    return_value=report,
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.report_as_dict",
                    side_effect=lambda r, *, weights: {
                        **r.as_dict(),
                        "weights": weights,
                    },
                ),
            ):
                model = trainers.train_placement(experiment, device="cpu")
            self.assertTrue(model.beat_aux_head)
            self.assertIsNotNone(model.beat_aux)
            saved = pathlib.Path(tmpdir) / "models" / "beataux_smoke.pt"
            self.assertTrue(saved.is_file())
            reloaded = trainers.load_placement_model(saved, device="cpu")
            self.assertTrue(reloaded.beat_aux_head)

    def test_train_placement_with_rdrop_kl_weight(self) -> None:
        chart = _synthetic_chart()
        report = _mock_report(0.54, 0.59)
        with tempfile.TemporaryDirectory() as tmpdir:
            exp_rdrop = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path=str(pathlib.Path(tmpdir) / "missing.json"),
                    max_beats=constants.CHUNK_ALIGN,
                ),
                model=config.ItgptModelConfig(
                    d_model=16,
                    n_heads=4,
                    n_enc_layers=1,
                    cnn_hidden=4,
                    dropout_rate=0.2,
                    beat_aux_head=True,
                ),
                run=config.ItgptRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    validation_steps=1,
                    beat_aux_loss_weight=0.10,
                    rdrop_kl_weight=2.0,
                    model_output_dir=str(pathlib.Path(tmpdir) / "models"),
                    callback_root_dir="",
                    model_name="rdrop_smoke",
                    resume=False,
                ),
            )
            orig_fwd = models.ItgptPlacementModel.forward_with_aux
            train_fwd_calls = 0
            train_batch_sizes: list[int] = []

            def _counting_fwd(
                self_mod: models.ItgptPlacementModel,
                inputs: dict[str, torch.Tensor],
            ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
                nonlocal train_fwd_calls
                if self_mod.training:
                    train_fwd_calls += 1
                    train_batch_sizes.append(int(inputs["audio"].shape[0]))
                return orig_fwd(self_mod, inputs)

            with (
                mock.patch(
                    "stepcovnet.itgpt.trainers.datasets.load_split_charts",
                    return_value=[chart],
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.evaluate_slot48",
                    return_value=report,
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.report_as_dict",
                    side_effect=lambda r, *, weights: {
                        **r.as_dict(),
                        "weights": weights,
                    },
                ),
                mock.patch.object(
                    models.ItgptPlacementModel,
                    "forward_with_aux",
                    autospec=True,
                    side_effect=_counting_fwd,
                ),
            ):
                model = trainers.train_placement(exp_rdrop, device="cpu")
            self.assertEqual(train_fwd_calls, 2)
            self.assertEqual(train_batch_sizes, [2, 2])
            self.assertTrue(model.beat_aux_head)
            self.assertTrue(
                (pathlib.Path(tmpdir) / "models" / "rdrop_smoke.pt").is_file()
            )

    def test_train_placement_init_weights_path_loads_before_ema(self) -> None:
        chart = _synthetic_chart()
        report = _mock_report(0.61, 0.65)
        with tempfile.TemporaryDirectory() as tmpdir:
            base_cfg = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path=str(pathlib.Path(tmpdir) / "missing.json"),
                    max_beats=constants.CHUNK_ALIGN,
                ),
                model=config.ItgptModelConfig(
                    d_model=32,
                    n_heads=4,
                    n_enc_layers=1,
                    cnn_hidden=8,
                    dropout_rate=0.0,
                ),
                run=config.ItgptRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    validation_steps=1,
                    learning_rate=1e-9,
                    weight_decay=0.0,
                    use_ema=True,
                    ema_momentum=0.999,
                    model_output_dir=str(pathlib.Path(tmpdir) / "ft_models"),
                    callback_root_dir="",
                    model_name="ft_smoke",
                    resume=False,
                ),
            )
            from stepcovnet.itgpt import trainers as pt_trainers

            pretrained = pt_trainers.build_model(base_cfg)
            with torch.no_grad():
                for param in pretrained.parameters():
                    param.fill_(0.25)
            init_ckpt = pathlib.Path(tmpdir) / "pretrained.pt"
            pt_trainers.save_checkpoint(pretrained, init_ckpt, extra={"epoch": 8})
            base_cfg.run.init_weights_path = str(init_ckpt)

            with (
                mock.patch(
                    "stepcovnet.itgpt.trainers.datasets.load_split_charts",
                    return_value=[chart],
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.evaluate_slot48",
                    return_value=report,
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.report_as_dict",
                    side_effect=lambda r, *, weights: {
                        **r.as_dict(),
                        "weights": weights,
                    },
                ),
            ):
                trained = trainers.train_placement(base_cfg, device="cpu")
            # With lr=1e-9 and EMA initialized from pretrained 0.25 weights,
            # final parameters must remain close to 0.25 (not random init).
            first_param = next(iter(trained.parameters())).detach().cpu()
            self.assertTrue(
                torch.allclose(
                    first_param, torch.full_like(first_param, 0.25), atol=1e-3
                )
            )

            base_cfg.run.init_weights_path = str(pathlib.Path(tmpdir) / "missing.pt")
            with (
                mock.patch(
                    "stepcovnet.itgpt.trainers.datasets.load_split_charts",
                    return_value=[chart],
                ),
                self.assertRaises(FileNotFoundError),
            ):
                trainers.train_placement(base_cfg, device="cpu")

    def test_load_placement_model_retired_ablation_keys_compatibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            model = models.build_itgpt_placement_model(
                d_model=16,
                n_heads=4,
                n_enc_layers=1,
                cnn_hidden=4,
                dropout_rate=0.0,
                max_beats=constants.CHUNK_ALIGN,
            )
            ckpt_false = pathlib.Path(tmpdir) / "legacy_false.pt"
            trainers.save_checkpoint(model, ckpt_false)
            payload = torch.load(ckpt_false, map_location="cpu", weights_only=False)
            payload["model_config"].update(
                {
                    "early_film": False,
                    "cyclic_measure_pos": False,
                    "continuous_beat_conv": False,
                    "use_nps_condition": False,
                }
            )
            torch.save(payload, ckpt_false)
            loaded = trainers.load_placement_model(ckpt_false, device="cpu")
            self.assertEqual(loaded.d_model, 16)

            ckpt_true = pathlib.Path(tmpdir) / "legacy_true.pt"
            payload["model_config"]["early_film"] = True
            torch.save(payload, ckpt_true)
            with self.assertRaises(ValueError):
                trainers.load_placement_model(ckpt_true, device="cpu")

    def test_train_placement_batched_rdrop_with_and_without_beat_aux(self) -> None:
        n_beats = 6
        slots = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
        slots[0, 0] = 1.0
        stream = np.zeros((n_beats, ddcl_constants.STREAM_DIM), dtype=np.float32)
        stream[:, 1] = 140.0
        chart = ddcl_datasets.DdclChart(
            song_key="bundle/rdrop_mert",
            difficulty="easy",
            meter=5,
            beat_audio=np.zeros((n_beats, 24, 16), dtype=np.float32),
            stream=stream,
            slots=slots,
            memlen=0,
        )
        report = _mock_report(0.4, 0.45)
        for use_aux in (False, True):
            with (
                self.subTest(beat_aux_head=use_aux),
                tempfile.TemporaryDirectory() as tmpdir,
            ):
                experiment = config.ItgptExperimentConfig(
                    dataset=config.ItgptDatasetConfig(
                        training_index_path=str(pathlib.Path(tmpdir) / "missing.json"),
                        max_beats=constants.CHUNK_ALIGN,
                        audio_feature_type="mert",
                        n_frames_per_beat=24,
                    ),
                    model=config.ItgptModelConfig(
                        d_model=16,
                        n_heads=4,
                        n_enc_layers=1,
                        dropout_rate=0.1,
                        beat_aux_head=use_aux,
                    ),
                    run=config.ItgptRunConfig(
                        epoch=1,
                        steps_per_epoch=1,
                        validation_steps=1,
                        learning_rate=1e-4,
                        rdrop_kl_weight=1.0,
                        beat_aux_loss_weight=0.1 if use_aux else 0.0,
                        model_output_dir=str(pathlib.Path(tmpdir) / "models"),
                        callback_root_dir="",
                        model_name=f"rdrop_aux_{use_aux}",
                        resume=False,
                    ),
                )
                with (
                    mock.patch(
                        "stepcovnet.itgpt.trainers.datasets.load_split_charts",
                        return_value=[chart],
                    ),
                    mock.patch(
                        "stepcovnet.itgpt.trainers.evaluation.evaluate_slot48",
                        return_value=report,
                    ),
                    mock.patch(
                        "stepcovnet.itgpt.trainers.evaluation.report_as_dict",
                        side_effect=lambda r, *, weights: {
                            **r.as_dict(),
                            "weights": weights,
                        },
                    ),
                ):
                    trained = trainers.train_placement(experiment, device="cpu")
                for param in trained.parameters():
                    self.assertTrue(torch.isfinite(param).all())

    def test_apply_silence_negative_aug_whole_and_span(self) -> None:
        n_beats = 24
        orig_audio = torch.ones((1, n_beats, 24, 16), dtype=torch.float32)
        orig_slots = torch.ones((1, n_beats, constants.N_SLOTS), dtype=torch.float32)
        mask = torch.ones((1, n_beats), dtype=torch.float32)
        orig_inputs = {
            "audio": orig_audio,
            "bpm": torch.tensor([[150.0]], dtype=torch.float32),
            "difficulty": torch.tensor([[2.5]], dtype=torch.float32),
        }

        same_in, same_slots = trainers._apply_silence_negative_aug(
            orig_inputs,
            orig_slots,
            mask,
            trainers.random.Random(42),
            0.0,
        )
        self.assertIs(same_in["audio"], orig_audio)
        self.assertIs(same_slots, orig_slots)

        saw_whole = False
        saw_span = False
        for seed in range(20):
            aug_in, aug_slots = trainers._apply_silence_negative_aug(
                orig_inputs,
                orig_slots,
                mask,
                trainers.random.Random(seed),
                1.0,
            )
            self.assertIs(aug_in["bpm"], orig_inputs["bpm"])
            self.assertIs(aug_in["difficulty"], orig_inputs["difficulty"])
            self.assertEqual(float(orig_audio.sum().item()), float(orig_audio.numel()))
            self.assertEqual(float(orig_slots.sum().item()), float(orig_slots.numel()))
            zero_beats = (aug_in["audio"][0].abs().sum(dim=(1, 2)) == 0.0).tolist()
            zero_slot_beats = (aug_slots[0].abs().sum(dim=1) == 0.0).tolist()
            self.assertEqual(zero_beats, zero_slot_beats)
            n_zero = sum(zero_beats)
            if n_zero == n_beats:
                saw_whole = True
            elif 4 <= n_zero <= 32:
                saw_span = True
        self.assertTrue(saw_whole)
        self.assertTrue(saw_span)

    def test_d_model_384_forward_smoke(self) -> None:
        model = models.build_itgpt_placement_model(
            d_model=384,
            n_heads=8,
            n_enc_layers=2,
            max_beats=64,
            audio_feature_type="mert",
            n_frames_per_beat=24,
            feature_dim=16,
            beat_aux_head=True,
            difficulty_source="density",
        )
        inputs = {
            "audio": torch.randn((1, 64, 24, 16), dtype=torch.float32),
            "bpm": torch.tensor([[140.0]], dtype=torch.float32),
            "difficulty": torch.tensor([[2.0]], dtype=torch.float32),
        }
        with torch.no_grad():
            logits = model.forward_logits(inputs)
        self.assertEqual(tuple(logits.shape), (1, 64, constants.N_SLOTS))
        self.assertTrue(torch.isfinite(logits).all())

    def test_resolve_train_num_workers_disables_workers_for_lazy_cache(self) -> None:
        with mock.patch.object(runtime, "get_system_ram_gib", return_value=51.0):
            self.assertEqual(
                trainers.resolve_train_num_workers(
                    torch.device("cuda"), 8, 0, platform="linux"
                ),
                2,
            )
            self.assertEqual(
                trainers.resolve_train_num_workers(
                    torch.device("cuda"), 8, 64, platform="linux"
                ),
                0,
            )
            self.assertEqual(
                trainers.resolve_train_num_workers(
                    torch.device("cpu"), 8, 0, platform="linux"
                ),
                0,
            )
            self.assertEqual(
                trainers.resolve_train_num_workers(
                    torch.device("cuda"), 8, 0, platform="win32"
                ),
                0,
            )
            self.assertEqual(
                trainers.resolve_train_num_workers(
                    torch.device("cuda"), 7, 0, platform="linux"
                ),
                0,
            )
        with mock.patch.object(runtime, "get_system_ram_gib", return_value=12.7):
            self.assertEqual(
                trainers.resolve_train_num_workers(
                    torch.device("cuda"), 8, 0, platform="linux"
                ),
                0,
            )
        with mock.patch.object(runtime, "get_system_ram_gib", return_value=36.0):
            self.assertEqual(
                trainers.resolve_train_num_workers(
                    torch.device("cuda"), 8, 0, platform="linux"
                ),
                2,
            )
        with mock.patch.object(runtime, "get_system_ram_gib", return_value=None):
            self.assertEqual(
                trainers.resolve_train_num_workers(
                    torch.device("cuda"), 8, 0, platform="linux"
                ),
                2,
            )

    def test_train_placement_wires_lazy_cache_into_train_num_workers(self) -> None:
        chart = _synthetic_chart()
        report = _mock_report(0.5, 0.55)
        with tempfile.TemporaryDirectory() as tmpdir:
            experiment = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path=str(pathlib.Path(tmpdir) / "missing.json"),
                    max_beats=constants.CHUNK_ALIGN,
                    lazy_mert_cache_size=64,
                ),
                model=config.ItgptModelConfig(
                    d_model=32,
                    n_heads=4,
                    n_enc_layers=1,
                    cnn_hidden=8,
                    dropout_rate=0.0,
                ),
                run=config.ItgptRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    validation_steps=1,
                    model_output_dir=str(pathlib.Path(tmpdir) / "models"),
                    callback_root_dir="",
                    model_name="lazy_workers",
                    resume=False,
                ),
            )
            with (
                mock.patch(
                    "stepcovnet.itgpt.trainers.datasets.load_split_charts",
                    return_value=[chart],
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.evaluate_slot48",
                    return_value=report,
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.report_as_dict",
                    side_effect=lambda r, *, weights: {
                        **r.as_dict(),
                        "weights": weights,
                    },
                ),
                mock.patch.object(
                    trainers,
                    "resolve_train_num_workers",
                    autospec=True,
                    return_value=0,
                ) as mock_workers,
                mock.patch.object(
                    trainers.datasets,
                    "build_dataloader",
                    wraps=trainers.datasets.build_dataloader,
                ) as mock_loader,
            ):
                trainers.train_placement(experiment, device="cpu")
            mock_workers.assert_called_once_with(torch.device("cpu"), 1, 64)
            self.assertEqual(mock_loader.call_count, 2)
            self.assertEqual(mock_loader.call_args_list[0].kwargs["num_workers"], 0)

    def test_train_placement_with_song_progress_saves_flag(self) -> None:
        chart = _synthetic_chart()
        report = _mock_report(0.5, 0.55)
        with tempfile.TemporaryDirectory() as tmpdir:
            experiment = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path=str(pathlib.Path(tmpdir) / "missing.json"),
                    max_beats=constants.CHUNK_ALIGN,
                ),
                model=config.ItgptModelConfig(
                    d_model=32,
                    n_heads=4,
                    n_enc_layers=1,
                    cnn_hidden=8,
                    dropout_rate=0.0,
                    use_song_progress=True,
                ),
                run=config.ItgptRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    validation_steps=1,
                    model_output_dir=str(pathlib.Path(tmpdir) / "models"),
                    callback_root_dir="",
                    model_name="song_prog_smoke",
                    resume=False,
                ),
            )
            with (
                mock.patch(
                    "stepcovnet.itgpt.trainers.datasets.load_split_charts",
                    return_value=[chart],
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.evaluate_slot48",
                    return_value=report,
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.report_as_dict",
                    side_effect=lambda r, *, weights: {
                        **r.as_dict(),
                        "weights": weights,
                    },
                ),
            ):
                trained = trainers.train_placement(experiment, device="cpu")
            self.assertTrue(trained.use_song_progress)
            payload = torch.load(
                pathlib.Path(tmpdir) / "models" / "song_prog_smoke.pt",
                map_location="cpu",
                weights_only=False,
            )
            self.assertTrue(payload["model_config"]["use_song_progress"])

    def test_train_placement_hold_event_partial_warmstart_and_configs(self) -> None:
        from stepcovnet.ddcl import datasets as ddcl_datasets
        from stepcovnet.itgpt import evaluation

        chart = _synthetic_chart()
        hs = np.zeros_like(chart.slots)
        he = np.zeros_like(chart.slots)
        hs[0, 0] = 1.0
        he[2, 0] = 1.0
        chart_with_holds = ddcl_datasets.DdclChart(
            song_key=chart.song_key,
            difficulty=chart.difficulty,
            meter=chart.meter,
            beat_audio=chart.beat_audio,
            stream=chart.stream,
            slots=chart.slots,
            memlen=chart.memlen,
            offset_sec=chart.offset_sec,
            bpm_segments=chart.bpm_segments,
            gt_times_sec=chart.gt_times_sec,
            hold_start_slots=hs,
            hold_end_slots=he,
        )
        report = _mock_report(0.5, 0.55)
        with tempfile.TemporaryDirectory() as tmpdir:
            # Build a legacy checkpoint without hold_event_head.
            base_model = models.build_itgpt_placement_model(
                d_model=32,
                n_heads=4,
                n_enc_layers=1,
                cnn_hidden=8,
                dropout_rate=0.0,
                max_beats=constants.CHUNK_ALIGN,
                beat_aux_head=True,
                hold_event_head=False,
            )
            legacy_ckpt = trainers.save_checkpoint(
                base_model,
                pathlib.Path(tmpdir) / "legacy.pt",
                extra={"epoch": 8},
            )
            experiment = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path=str(pathlib.Path(tmpdir) / "missing.json"),
                    max_beats=constants.CHUNK_ALIGN,
                ),
                model=config.ItgptModelConfig(
                    d_model=32,
                    n_heads=4,
                    n_enc_layers=1,
                    cnn_hidden=8,
                    dropout_rate=0.0,
                    beat_aux_head=True,
                    hold_event_head=True,
                ),
                run=config.ItgptRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    validation_steps=1,
                    eval_slot_f1_every=1,
                    beat_aux_loss_weight=0.15,
                    hold_event_loss_weight=0.25,
                    hold_event_pos_weight=3.0,
                    silence_negative_prob=0.5,
                    init_weights_path=str(legacy_ckpt),
                    model_output_dir=str(pathlib.Path(tmpdir) / "models"),
                    callback_root_dir="",
                    model_name="hold_event_smoke",
                    resume=False,
                ),
            )
            with (
                mock.patch(
                    "stepcovnet.itgpt.trainers.datasets.load_split_charts",
                    return_value=[chart_with_holds],
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.evaluate_slot48",
                    return_value=report,
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.report_as_dict",
                    side_effect=lambda r, *, weights: {
                        **r.as_dict(),
                        "weights": weights,
                    },
                ),
            ):
                trained = trainers.train_placement(experiment, device="cpu")
            self.assertTrue(trained.hold_event_head)
            hold_eval = evaluation.evaluate_hold_event_slots(
                trained,
                [chart_with_holds],
                max_beats=constants.CHUNK_ALIGN,
                device=torch.device("cpu"),
            )
            self.assertIn("hold_start_f1", hold_eval)
            self.assertIn("hold_start_f1_max", hold_eval)
            self.assertIn("hold_start_best_threshold", hold_eval)
            self.assertIn("hold_end_f1", hold_eval)
            self.assertIn("hold_end_f1_max", hold_eval)
            self.assertIn("hold_end_best_threshold", hold_eval)

        v2_model = models.build_itgpt_placement_model(
            d_model=32,
            n_heads=4,
            n_enc_layers=1,
            cnn_hidden=8,
            dropout_rate=0.0,
            max_beats=constants.CHUNK_ALIGN,
            hold_event_head=True,
            hold_event_temporal_conv=True,
        )
        v2_run = config.ItgptRunConfig(
            learning_rate=1e-4,
            hold_event_lr_mult=3.0,
            hold_event_dice_weight=0.25,
        )
        opt = trainers.build_optimizer(v2_model, v2_run)
        self.assertEqual(len(opt.param_groups), 2)
        self.assertAlmostEqual(float(opt.param_groups[0]["lr"]), 1e-4)
        self.assertAlmostEqual(float(opt.param_groups[1]["lr"]), 3e-4)
        trainers._set_optimizer_lr(opt, 5e-5)
        self.assertAlmostEqual(float(opt.param_groups[0]["lr"]), 5e-5)
        self.assertAlmostEqual(float(opt.param_groups[1]["lr"]), 1.5e-4)

        repo_root = pathlib.Path(__file__).resolve().parents[2]
        for cfg_name in (
            "itgpt_mert_placement_allpad_cos40_silneg002_holdhead.json",
            "itgpt_mert_placement_allpad_ft_cos24_silneg002_holdhead.json",
            "itgpt_mert_placement_allpad_cos24_rdrop2_silneg002_holdv2.json",
        ):
            cfg = config.ItgptExperimentConfig.from_json(
                repo_root / "configs" / "ddc" / cfg_name
            )
            self.assertEqual(cfg.dataset.exclude_bundles, ["mizuki_s_simfiles"])
            self.assertTrue(cfg.model.hold_event_head)
            self.assertGreater(cfg.run.hold_event_loss_weight, 0.0)
        v2_cfg = config.ItgptExperimentConfig.from_json(
            repo_root
            / "configs"
            / "ddc"
            / "itgpt_mert_placement_allpad_cos24_rdrop2_silneg002_holdv2.json"
        )
        self.assertTrue(v2_cfg.model.hold_event_temporal_conv)
        self.assertAlmostEqual(v2_cfg.run.hold_event_dice_weight, 0.25)
        self.assertAlmostEqual(v2_cfg.run.hold_event_lr_mult, 3.0)

    def test_perf_log_passes_audit_and_early_stopping_and_backup_cadence(self) -> None:
        scripts_dir = str(pathlib.Path(__file__).resolve().parents[2] / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import audit_train_log_perf  # noqa: E402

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
                    "stepcovnet.itgpt.trainers.datasets.load_split_charts",
                    return_value=[chart],
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.evaluate_slot48",
                    side_effect=reports + [_mock_report(0.50, 0.55)] * 4,
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.report_as_dict",
                    side_effect=lambda r, *, weights: {
                        **r.as_dict(),
                        "weights": weights,
                    },
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.save_checkpoint",
                    side_effect=_spy_save,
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
                    "stepcovnet.itgpt.trainers.datasets.load_split_charts",
                    return_value=charts,
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.evaluate_slot48",
                    return_value=report,
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.report_as_dict",
                    side_effect=lambda r, *, weights: {
                        **r.as_dict(),
                        "weights": weights,
                    },
                ),
            ):
                trained = trainers.train_placement(experiment, device="cpu")
            self.assertEqual(trained.audio_feature_type, "mert")

            # Verify --device tpu CLI parsing and TPU runtime wiring (mocked on CPU).
            scripts_dir = str(pathlib.Path(__file__).resolve().parents[2] / "scripts")
            if scripts_dir not in sys.path:
                sys.path.insert(0, scripts_dir)
            with mock.patch.object(wsl_gpu, "bootstrap_gpu_script", autospec=True):
                import train_itgpt_placement  # noqa: E402

            cli_args = train_itgpt_placement._build_parser().parse_args(
                ["--config", "c.json", "--device", "tpu", "--precision", "bf16"]
            )
            self.assertEqual(cli_args.device, "tpu")
            self.assertEqual(cli_args.precision, "bf16")

            fake_tpu = mock.Mock(spec=torch.device)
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
                mock.patch.object(runtime, "resolve_device", return_value=fake_tpu),
                mock.patch.object(
                    runtime, "prepare_model_for_tpu", side_effect=lambda m, d: m
                ) as spy_prep,
                mock.patch.object(
                    runtime, "compile_for_device", side_effect=lambda m, d, **kw: m
                ) as spy_compile,
                mock.patch.object(
                    trainers, "_compile_tpu_callable", side_effect=lambda fn, d: fn
                ) as spy_tpu_fn,
                mock.patch.object(
                    runtime,
                    "autocast_context",
                    side_effect=lambda d, dt: (
                        torch.amp.autocast("cpu", dtype=dt)
                        if dt is not None
                        else contextlib.nullcontext()
                    ),
                ) as spy_ac,
                mock.patch.object(
                    runtime,
                    "optimizer_step",
                    side_effect=lambda opt, d, **kw: opt.step(),
                ) as spy_opt,
                mock.patch.object(runtime, "synchronize") as spy_sync,
                mock.patch.object(
                    torch.nn.Module, "to", autospec=True, side_effect=_cpu_to
                ),
                mock.patch.object(
                    trainers, "_move_batch", side_effect=_tpu_sim_move_batch
                ),
                mock.patch.object(torch, "zeros", side_effect=_cpu_zeros),
                mock.patch(
                    "stepcovnet.itgpt.trainers.datasets.load_split_charts",
                    return_value=charts,
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.evaluate_slot48",
                    return_value=report,
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.report_as_dict",
                    side_effect=lambda r, *, weights: {
                        **r.as_dict(),
                        "weights": weights,
                    },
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
        from stepcovnet.itgpt import evaluation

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
                            "stepcovnet.itgpt.trainers.datasets.load_split_charts",
                            return_value=charts,
                        ),
                        mock.patch(
                            "stepcovnet.itgpt.trainers.evaluation.evaluate_slot48",
                            return_value=report,
                        ),
                        mock.patch(
                            "stepcovnet.itgpt.trainers.evaluation.report_as_dict",
                            side_effect=lambda r, *, weights: {
                                **r.as_dict(),
                                "weights": weights,
                            },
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
                    "stepcovnet.itgpt.trainers.datasets.load_split_charts",
                    return_value=[_synthetic_chart()],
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
                    "stepcovnet.itgpt.trainers.datasets.load_split_charts",
                    return_value=[_synthetic_chart()],
                ),
                self.assertRaises(ValueError),
            ):
                trainers.train_placement(bad_unmatched, device="cpu")

    def test_all_stage1_arch_families_train_save_load_compile_and_downstream_parity(
        self,
    ) -> None:
        mert_chart = ddcl_datasets.DdclChart(
            song_key="bundle/mert_arch",
            difficulty="hard",
            meter=8,
            beat_audio=np.random.default_rng(7)
            .normal(0.0, 1.0, size=(8, constants.CNN_FRAMES_OUT, 16))
            .astype(np.float16),
            stream=np.tile(np.array([[8.0, 145.0]], dtype=np.float32), (8, 1)),
            slots=np.eye(8, constants.N_SLOTS, dtype=np.float32),
            hold_start_slots=np.zeros((8, constants.N_SLOTS), dtype=np.float32),
            hold_end_slots=np.zeros((8, constants.N_SLOTS), dtype=np.float32),
            memlen=0,
        )
        grid = beat_tracking.BeatGrid(
            beat_times=np.linspace(0.0, 3.5, num=8, dtype=np.float64),
            downbeat_times=np.array([0.0, 1.5], dtype=np.float64),
            bpm=145.0,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )

        # Reject legacy 'itgpt' when use_audio_context=True.
        bad_legacy_ctx = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(
                training_index_path="missing.json",
                audio_feature_type="mert",
                n_frames_per_beat=constants.CNN_FRAMES_OUT,
                max_beats=constants.CHUNK_ALIGN,
            ),
            model=config.ItgptModelConfig(
                model_arch="itgpt",
                use_audio_context=True,
                d_model=16,
                n_heads=2,
                n_enc_layers=1,
            ),
        )
        with self.assertRaises(ValueError):
            trainers.build_model(bad_legacy_ctx, feature_dim=16)

        cases: list[tuple[str, dict[str, object]]] = [
            (
                "itgpt_v2",
                {
                    "use_audio_context": True,
                    "use_subbeat_skip": True,
                    "drop_path_rate": 0.1,
                    "use_rope": True,
                    "use_abs_pos": True,
                },
            ),
            (
                "subbeat_unet_bigru",
                {
                    "use_audio_context": True,
                    "n_bigru_layers": 2,
                    "gru_hidden": 16,
                },
            ),
            (
                "conformer",
                {
                    "use_audio_context": True,
                    "use_subbeat_skip": False,
                    "drop_path_rate": 0.05,
                },
            ),
            (
                "bigla_conformer",
                {
                    "use_audio_context": True,
                    "use_subbeat_skip": True,
                    "conformer_interval": 2,
                },
            ),
            (
                "unet_bigla",
                {
                    "use_audio_context": True,
                    "conformer_interval": 2,
                    "self_cond_prob": 0.5,
                    "self_cond_dropout": 0.15,
                },
            ),
            (
                "unet_deltanet",
                {
                    "use_audio_context": True,
                    "conformer_interval": 2,
                    "gla_chunk_size": 32,
                    "self_cond_prob": 0.5,
                    "self_cond_dropout": 0.0,
                    "self_cond_mask_top_ratio": 0.35,
                },
            ),
        ]

        for arch_name, model_overrides in cases:
            with self.subTest(arch=arch_name), tempfile.TemporaryDirectory() as tmpdir:
                out_dir = pathlib.Path(tmpdir) / f"out_{arch_name}"
                experiment = config.ItgptExperimentConfig(
                    dataset=config.ItgptDatasetConfig(
                        training_index_path=str(pathlib.Path(tmpdir) / "missing.json"),
                        audio_feature_type="mert",
                        n_frames_per_beat=constants.CNN_FRAMES_OUT,
                        max_beats=constants.CHUNK_ALIGN,
                        batch_size=1,
                    ),
                    model=config.ItgptModelConfig(
                        model_arch=arch_name,
                        d_model=16,
                        n_heads=2,
                        n_enc_layers=2,
                        cnn_hidden=4,
                        dropout_rate=0.0,
                        beat_aux_head=True,
                        use_song_progress=True,
                        hold_event_head=True,
                        **model_overrides,  # type: ignore[arg-type]
                    ),
                    run=config.ItgptRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        validation_steps=1,
                        learning_rate=1e-3,
                        eval_slot_f1_every=1,
                        beat_aux_loss_weight=0.1,
                        hold_event_loss_weight=0.1,
                        silence_negative_prob=0.5,
                        model_output_dir=str(out_dir),
                        callback_root_dir="",
                        model_name=f"test_{arch_name}",
                        resume=False,
                    ),
                )

                # Verify compile_placement_blocks works cleanly across all families.
                uncompiled = trainers.build_model(experiment, feature_dim=16)
                self.assertIsInstance(
                    uncompiled, arch_families._BaseStage1PlacementModel
                )
                with mock.patch.object(
                    torch.nn.Module, "compile", autospec=True
                ) as spy_compile:
                    trainers.compile_placement_blocks(uncompiled)
                self.assertGreater(spy_compile.call_count, 0)

                with mock.patch(
                    "stepcovnet.itgpt.trainers.datasets.load_split_charts",
                    return_value=[mert_chart],
                ):
                    trained = trainers.train_placement(experiment, device="cpu")

                best_ckpt = out_dir / trainers.BEST_SLOT_F1_CHECKPOINT_FILENAME
                self.assertTrue(best_ckpt.is_file())
                self.assertTrue(beat_tracking.is_itgpt_checkpoint(best_ckpt))
                reloaded = beat_tracking.load_onset_model_auto(
                    best_ckpt, device=torch.device("cpu")
                )
                self.assertTrue(generator._is_itgpt_placement_model(reloaded))
                self.assertEqual(reloaded.model_config()["arch"], arch_name)

                # Eval + raw-audio beat_tracking parity.
                probs_trained, hs_t, he_t = evaluation.predict_charts_slots_and_holds(
                    trained,
                    [mert_chart],
                    max_beats=constants.CHUNK_ALIGN,
                    include_hold_probs=True,
                )
                probs_reloaded, hs_r, he_r = evaluation.predict_charts_slots_and_holds(
                    reloaded,
                    [mert_chart],
                    max_beats=constants.CHUNK_ALIGN,
                    include_hold_probs=True,
                )
                np.testing.assert_allclose(
                    probs_trained[0], probs_reloaded[0], atol=1e-5
                )
                assert hs_t is not None and hs_r is not None
                assert he_t is not None and he_r is not None
                np.testing.assert_allclose(hs_t[0], hs_r[0], atol=1e-5)
                np.testing.assert_allclose(he_t[0], he_r[0], atol=1e-5)

                onsets = beat_tracking._predict_itgpt_onsets_for_mert(
                    "song",
                    mert_chart.beat_audio.astype(np.float32),
                    grid,
                    reloaded,
                    difficulty="hard",
                    target_density=1.0,
                    meter=8,
                    threshold=0.0,
                    max_beats=constants.CHUNK_ALIGN,
                    device=torch.device("cpu"),
                    align_downbeat=False,
                )
                self.assertGreater(onsets.size, 0)

    def test_silence_negative_aug_preserves_beat_mask_on_real_zeroed_beats(
        self,
    ) -> None:
        chart = _synthetic_chart(n_beats=10)
        chart_with_holds = ddcl_datasets.DdclChart(
            song_key=chart.song_key,
            difficulty=chart.difficulty,
            meter=chart.meter,
            beat_audio=np.ones_like(chart.beat_audio),
            stream=chart.stream,
            slots=np.ones_like(chart.slots),
            hold_start_slots=np.ones_like(chart.slots),
            hold_end_slots=np.ones_like(chart.slots),
            memlen=0,
        )
        inputs, slots, mask, hold_slots = trainers.datasets.pack_chart_tensors(
            chart_with_holds,
            max_beats=constants.CHUNK_ALIGN,
            include_hold_targets=True,
        )
        saw_full = False
        saw_span = False
        for seed in range(12):
            updated, new_slots, new_holds = (
                trainers._apply_silence_negative_aug_with_holds(
                    inputs,
                    slots,
                    hold_slots,
                    mask,
                    trainers.random.Random(seed),
                    1.0,
                )
            )
            # beat_mask in inputs must remain 1.0 on all 10 real beats and 0.0 on padding,
            # even when real beats' audio and targets were zeroed out!
            np.testing.assert_array_equal(updated["beat_mask"][0, :10].numpy(), 1.0)
            np.testing.assert_array_equal(updated["beat_mask"][0, 10:].numpy(), 0.0)
            zeroed_beats = updated["audio"][0, :10].abs().sum(dim=(1, 2, 3)) < 1e-6
            n_zeroed = int(zeroed_beats.sum().item())
            self.assertGreaterEqual(n_zeroed, 4)
            assert new_holds is not None
            self.assertLess(float(new_slots[0, :10][zeroed_beats].abs().sum()), 1e-6)
            self.assertLess(float(new_holds[0, :10][zeroed_beats].abs().sum()), 1e-6)
            if n_zeroed == 10:
                saw_full = True
            else:
                saw_span = True
        self.assertTrue(saw_full)
        self.assertTrue(saw_span)

    def test_compile_placement_blocks_caps_inductor_on_low_ram_and_skips_tpu(
        self,
    ) -> None:
        model = models.build_itgpt_placement_model(
            d_model=16,
            n_heads=2,
            n_enc_layers=1,
            dropout_rate=0.0,
            max_beats=constants.CHUNK_ALIGN,
            audio_feature_type="mert",
            n_frames_per_beat=24,
            feature_dim=16,
        )
        # TPU/XLA device must never trigger torch.compile(dynamic=True) / Inductor.
        with (
            mock.patch.object(runtime, "is_tpu_device", return_value=True),
            mock.patch.object(torch.nn.Module, "compile", autospec=True) as spy_compile,
        ):
            trainers.compile_placement_blocks(model)
        self.assertEqual(spy_compile.call_count, 0)

        # Constrained <=20 GiB host bounds TorchInductor compile_threads to <= 2.
        import torch._inductor.config as inductor_config  # noqa: PLC0415

        orig_threads = inductor_config.compile_threads
        try:
            inductor_config.compile_threads = 24
            with mock.patch.object(runtime, "get_system_ram_gib", return_value=15.0):
                effective = runtime.configure_inductor_for_host()
            self.assertEqual(effective, 2)
            self.assertEqual(inductor_config.compile_threads, 2)
        finally:
            inductor_config.compile_threads = orig_threads

    def test_wave2_build_save_load_roundtrip_and_wave1_ckpt_compat(self) -> None:
        mert_chart = ddcl_datasets.DdclChart(
            song_key="bundle/mert_wave2",
            difficulty="hard",
            meter=8,
            beat_audio=np.random.default_rng(11)
            .normal(0.0, 1.0, size=(24, constants.CNN_FRAMES_OUT, 16))
            .astype(np.float32),
            stream=np.tile(np.array([[8.0, 145.0]], dtype=np.float32), (24, 1)),
            slots=np.eye(24, constants.N_SLOTS, dtype=np.float32),
            hold_start_slots=np.zeros((24, constants.N_SLOTS), dtype=np.float32),
            hold_end_slots=np.zeros((24, constants.N_SLOTS), dtype=np.float32),
            memlen=0,
        )
        batched, _, _ = trainers.datasets.pack_chart_tensors(
            mert_chart, max_beats=constants.CHUNK_ALIGN
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            for arch_name in (
                "itgpt_v2",
                "conformer",
                "bigla_conformer",
                "deltanet_conformer",
            ):
                with self.subTest(arch=arch_name):
                    extra_cfg: dict[str, object] = (
                        {"chunk_phase_aug_max_shift": 15}
                        if arch_name == "itgpt_v2"
                        else {}
                    )
                    exp = config.ItgptExperimentConfig(
                        dataset=config.ItgptDatasetConfig(
                            training_index_path="missing.json",
                            audio_feature_type="mert",
                            n_frames_per_beat=constants.CNN_FRAMES_OUT,
                            max_beats=constants.CHUNK_ALIGN,
                        ),
                        model=config.ItgptModelConfig(
                            model_arch=arch_name,
                            d_model=16,
                            n_heads=2,
                            n_enc_layers=2,
                            cnn_hidden=4,
                            dropout_rate=0.0,
                            drop_path_rate=0.0,
                            subbeat_skip_dim=16,
                            subbeat_skip_multiscale=True,
                            subbeat_skip_film=True,
                            **extra_cfg,  # type: ignore[arg-type]
                        ),
                    )
                    model = trainers.build_model(exp, feature_dim=16)
                    model.eval()
                    ckpt = pathlib.Path(tmpdir) / f"{arch_name}_wave2.pt"
                    trainers.save_checkpoint(model, ckpt)
                    reloaded = trainers.load_placement_model(ckpt, device="cpu")
                    reloaded.eval()
                    cfg = reloaded.model_config()
                    self.assertEqual(cfg["d_skip"], 16)
                    self.assertTrue(cfg["subbeat_skip_multiscale"])
                    self.assertTrue(cfg["subbeat_skip_film"])
                    if arch_name == "itgpt_v2":
                        self.assertEqual(cfg["chunk_phase_aug_max_shift"], 15)
                    with torch.no_grad():
                        out_a, _ = model.forward_with_aux(batched)
                        out_b, _ = reloaded.forward_with_aux(batched)
                    np.testing.assert_allclose(out_a.numpy(), out_b.numpy(), atol=1e-5)

                    # Simulated Wave-1 checkpoint without Wave-2 keys in model_config.
                    wave1_exp = config.ItgptExperimentConfig(
                        dataset=exp.dataset,
                        model=config.ItgptModelConfig(
                            model_arch=arch_name,
                            d_model=16,
                            n_heads=2,
                            n_enc_layers=2,
                            cnn_hidden=4,
                            dropout_rate=0.0,
                            drop_path_rate=0.0,
                        ),
                    )
                    wave1_model = trainers.build_model(wave1_exp, feature_dim=16)
                    wave1_model.eval()
                    wave1_ckpt = pathlib.Path(tmpdir) / f"{arch_name}_wave1.pt"
                    trainers.save_checkpoint(wave1_model, wave1_ckpt)
                    payload = torch.load(
                        wave1_ckpt, map_location="cpu", weights_only=False
                    )
                    for k in (
                        "chunk_phase_aug_max_shift",
                        "subbeat_skip_multiscale",
                        "subbeat_skip_film",
                    ):
                        payload["model_config"].pop(k, None)
                    torch.save(payload, wave1_ckpt)
                    wave1_reloaded = trainers.load_placement_model(
                        wave1_ckpt, device="cpu"
                    )
                    wave1_reloaded.eval()
                    with torch.no_grad():
                        w_a, _ = wave1_model.forward_with_aux(batched)
                        w_b, _ = wave1_reloaded.forward_with_aux(batched)
                    np.testing.assert_allclose(w_a.numpy(), w_b.numpy(), atol=1e-5)

            # Warm-starting Wave-1 checkpoint into self_cond_prob > 0.0 skips
            # missing draft_proj cleanly via _OPTIONAL_WARMSTART_PREFIXES.
            w1_itgpt = trainers.build_model(
                config.ItgptExperimentConfig(
                    dataset=config.ItgptDatasetConfig(
                        training_index_path="missing.json",
                        audio_feature_type="mert",
                        n_frames_per_beat=constants.CNN_FRAMES_OUT,
                        max_beats=constants.CHUNK_ALIGN,
                    ),
                    model=config.ItgptModelConfig(
                        model_arch="itgpt_v2",
                        d_model=16,
                        n_heads=2,
                        n_enc_layers=2,
                        cnn_hidden=4,
                    ),
                ),
                feature_dim=16,
            )
            w1_ckpt = pathlib.Path(tmpdir) / "warm_src.pt"
            trainers.save_checkpoint(w1_itgpt, w1_ckpt, extra={"epoch": 3})
            sc_target = trainers.build_model(
                config.ItgptExperimentConfig(
                    dataset=w1_itgpt.model_config()  # type: ignore[arg-type]
                    and config.ItgptDatasetConfig(
                        training_index_path="missing.json",
                        audio_feature_type="mert",
                        n_frames_per_beat=constants.CNN_FRAMES_OUT,
                        max_beats=constants.CHUNK_ALIGN,
                    ),
                    model=config.ItgptModelConfig(
                        model_arch="itgpt_v2",
                        d_model=16,
                        n_heads=2,
                        n_enc_layers=2,
                        cnn_hidden=4,
                        self_cond_prob=0.5,
                        self_cond_dropout=0.15,
                    ),
                ),
                feature_dim=16,
            )
            loaded_ep = trainers._load_init_weights(sc_target, w1_ckpt)
            self.assertEqual(loaded_ep, 3)

            # gla_chunk_size wiring on unet_bigla + unsupported self_cond guard.
            unet_cfg = config.ItgptExperimentConfig(
                dataset=w1_itgpt.model_config()  # type: ignore[arg-type]
                and config.ItgptDatasetConfig(
                    training_index_path="missing.json",
                    audio_feature_type="mert",
                    n_frames_per_beat=constants.CNN_FRAMES_OUT,
                    max_beats=constants.CHUNK_ALIGN,
                ),
                model=config.ItgptModelConfig(
                    model_arch="unet_bigla",
                    d_model=16,
                    n_heads=2,
                    n_enc_layers=2,
                    cnn_hidden=4,
                    gla_chunk_size=32,
                    self_cond_prob=1.0,
                    self_cond_dropout=0.40,
                ),
            )
            unet_m = trainers.build_model(unet_cfg, feature_dim=16)
            self.assertEqual(unet_m.model_config()["gla_chunk_size"], 32)
            with self.assertRaises(ValueError):
                trainers.build_model(
                    config.ItgptExperimentConfig(
                        dataset=unet_cfg.dataset,
                        model=config.ItgptModelConfig(
                            model_arch="itgpt",
                            d_model=16,
                            n_heads=2,
                            n_enc_layers=1,
                            self_cond_prob=0.5,
                        ),
                    ),
                    feature_dim=16,
                )

            # Trainer-driven 2-pass self-conditioning (rdrop=0 and rdrop>0) with
            # MaskGIT entropy remasking + masked-beat loss weight mutates draft_proj.
            for rdrop_w in (0.0, 0.25):
                out_sc = pathlib.Path(tmpdir) / f"sc_rdrop_{rdrop_w}"
                sc_run_exp = config.ItgptExperimentConfig(
                    dataset=config.ItgptDatasetConfig(
                        training_index_path="missing.json",
                        audio_feature_type="mert",
                        n_frames_per_beat=constants.CNN_FRAMES_OUT,
                        max_beats=constants.CHUNK_ALIGN,
                        batch_size=1,
                    ),
                    model=config.ItgptModelConfig(
                        model_arch="unet_bigla",
                        d_model=16,
                        n_heads=2,
                        n_enc_layers=1,
                        cnn_hidden=4,
                        dropout_rate=0.0,
                        self_cond_prob=1.0,
                        self_cond_dropout=0.0,
                        self_cond_mask_top_ratio=0.35,
                    ),
                    run=config.ItgptRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        validation_steps=1,
                        learning_rate=1e-2,
                        rdrop_kl_weight=rdrop_w,
                        self_cond_masked_loss_weight=1.5,
                        model_output_dir=str(out_sc),
                        callback_root_dir="",
                        resume=False,
                    ),
                )
                with mock.patch(
                    "stepcovnet.itgpt.trainers.datasets.load_split_charts",
                    return_value=[mert_chart],
                ):
                    trained_sc = trainers.train_placement(sc_run_exp, device="cpu")
                assert trained_sc.draft_proj is not None
                self.assertGreater(
                    float(trained_sc.draft_proj.weight.abs().max().item()), 1e-6
                )

            # Train-only vocab mining + vocab/cardinality heads + checkpoint reload.
            rare_chart = ddcl_datasets.DdclChart(
                song_key="bundle/val_rare",
                difficulty="hard",
                meter=10,
                beat_audio=np.random.default_rng(99)
                .normal(0.0, 1.0, size=(12, constants.CNN_FRAMES_OUT, 16))
                .astype(np.float32),
                stream=np.tile(np.array([[10.0, 150.0]], dtype=np.float32), (12, 1)),
                slots=np.eye(12, constants.N_SLOTS, k=10, dtype=np.float32),
                hold_start_slots=np.zeros((12, constants.N_SLOTS), dtype=np.float32),
                hold_end_slots=np.zeros((12, constants.N_SLOTS), dtype=np.float32),
                memlen=0,
            )
            out_voc = pathlib.Path(tmpdir) / "vocab_run"
            voc_exp = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path="missing.json",
                    audio_feature_type="mert",
                    n_frames_per_beat=constants.CNN_FRAMES_OUT,
                    max_beats=constants.CHUNK_ALIGN,
                    batch_size=1,
                ),
                model=config.ItgptModelConfig(
                    model_arch="unet_bigla",
                    d_model=16,
                    n_heads=2,
                    n_enc_layers=1,
                    cnn_hidden=4,
                    dropout_rate=0.0,
                    beat_vocab_size=6,
                ),
                run=config.ItgptRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    validation_steps=1,
                    learning_rate=1e-2,
                    beat_vocab_loss_weight=0.25,
                    beat_vocab_consistency_weight=0.10,
                    beat_cardinality_loss_weight=0.15,
                    model_output_dir=str(out_voc),
                    callback_root_dir="",
                    resume=False,
                ),
            )
            with mock.patch(
                "stepcovnet.itgpt.trainers.datasets.load_split_charts",
                side_effect=lambda _ds, split: (
                    [mert_chart] if split == "train" else [rare_chart]
                ),
            ):
                trained_v = trainers.train_placement(voc_exp, device="cpu")
            expected_v = trainers.losses.mine_beat_vocab_patterns([mert_chart], 6)
            assert trained_v.beat_vocab_patterns is not None
            torch.testing.assert_close(trained_v.beat_vocab_patterns, expected_v)
            assert trained_v.vocab_head is not None and trained_v.card_head is not None
            self.assertEqual(trained_v.vocab_head.out_features, 8)
            self.assertEqual(trained_v.card_head.out_features, 6)

            reloaded_v = trainers.load_placement_model(
                out_voc / trainers.LAST_CHECKPOINT_FILENAME, device="cpu"
            )
            assert reloaded_v.beat_vocab_patterns is not None
            torch.testing.assert_close(reloaded_v.beat_vocab_patterns, expected_v)

            # Moonshot #5: beat_transition_head + focal_gamma + transition_upweight + repeat_kl.
            out_m5 = pathlib.Path(tmpdir) / "moonshot5_run"
            m5_exp = config.ItgptExperimentConfig(
                dataset=voc_exp.dataset,
                model=config.ItgptModelConfig(
                    model_arch="deltanet_conformer",
                    d_model=16,
                    n_heads=2,
                    n_enc_layers=1,
                    cnn_hidden=4,
                    dropout_rate=0.0,
                    gla_chunk_size=16,
                    beat_vocab_size=6,
                    beat_transition_head=True,
                ),
                run=config.ItgptRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    validation_steps=1,
                    learning_rate=1e-2,
                    beat_vocab_loss_weight=0.25,
                    beat_vocab_consistency_weight=0.10,
                    beat_cardinality_loss_weight=0.15,
                    beat_transition_loss_weight=0.20,
                    beat_vocab_focal_gamma=1.0,
                    beat_transition_upweight=0.35,
                    beat_repeat_kl_weight=0.10,
                    model_output_dir=str(out_m5),
                    callback_root_dir="",
                    resume=False,
                ),
            )
            with mock.patch(
                "stepcovnet.itgpt.trainers.datasets.load_split_charts",
                side_effect=lambda _ds, split: (
                    [mert_chart] if split == "train" else [rare_chart]
                ),
            ):
                trained_m5 = trainers.train_placement(m5_exp, device="cpu")
            assert trained_m5.trans_head is not None
            self.assertGreater(
                float(trained_m5.trans_head.weight.abs().max().item()), 1e-6
            )
            reloaded_m5 = trainers.load_placement_model(
                out_m5 / trainers.LAST_CHECKPOINT_FILENAME, device="cpu"
            )
            self.assertTrue(reloaded_m5.model_config()["beat_transition_head"])

            # Compatibility validation guards for Moonshot #5 flags.
            for bad_model_kw, bad_run_kw in (
                (
                    {"model_arch": "itgpt", "beat_transition_head": True},
                    {},
                ),
                (
                    {"model_arch": "unet_bigla", "beat_vocab_size": 0},
                    {"beat_transition_loss_weight": 0.2},
                ),
                (
                    {"model_arch": "unet_bigla", "beat_vocab_size": 0},
                    {"beat_vocab_focal_gamma": 1.0},
                ),
                (
                    {"model_arch": "unet_bigla", "beat_vocab_size": 0},
                    {"beat_transition_upweight": 0.35},
                ),
                (
                    {"model_arch": "unet_bigla", "beat_vocab_size": 0},
                    {"beat_repeat_kl_weight": 0.1},
                ),
            ):
                bad_exp = config.ItgptExperimentConfig(
                    dataset=voc_exp.dataset,
                    model=config.ItgptModelConfig(
                        d_model=16,
                        n_heads=2,
                        n_enc_layers=1,
                        **bad_model_kw,  # type: ignore[arg-type]
                    ),
                    run=config.ItgptRunConfig(
                        epoch=1,
                        steps_per_epoch=1,
                        validation_steps=1,
                        model_output_dir=str(pathlib.Path(tmpdir) / "bad_m5"),
                        callback_root_dir="",
                        resume=False,
                        **bad_run_kw,  # type: ignore[arg-type]
                    ),
                )
                with (
                    mock.patch(
                        "stepcovnet.itgpt.trainers.datasets.load_split_charts",
                        return_value=[mert_chart],
                    ),
                    self.assertRaises(ValueError),
                ):
                    trainers.train_placement(bad_exp, device="cpu")

            with self.assertRaises(ValueError):
                trainers.build_model(
                    config.ItgptExperimentConfig(
                        dataset=voc_exp.dataset,
                        model=config.ItgptModelConfig(
                            model_arch="itgpt",
                            d_model=16,
                            n_heads=2,
                            n_enc_layers=1,
                            beat_vocab_size=6,
                        ),
                    ),
                    feature_dim=16,
                )

    def test_should_tpu_sync_step_and_batched_tpu_sync_cadence(self) -> None:
        self.assertTrue(trainers._should_tpu_sync_step(1, 6, 1))
        self.assertFalse(trainers._should_tpu_sync_step(1, 6, 4))
        self.assertFalse(trainers._should_tpu_sync_step(3, 6, 4))
        self.assertTrue(trainers._should_tpu_sync_step(4, 6, 4))
        self.assertFalse(trainers._should_tpu_sync_step(5, 6, 4))
        # Epoch boundary forces a sync even when step_idx is not divisible.
        self.assertTrue(trainers._should_tpu_sync_step(6, 6, 4))

        charts = [_synthetic_chart(n_beats=6) for _ in range(3)]
        report = _mock_report(0.50, 0.55)
        fake_tpu = mock.Mock(spec=torch.device)
        fake_tpu.type = "tpu"
        cpu_dev = torch.device("cpu")
        orig_to = torch.nn.Module.to
        orig_move_batch = trainers._move_batch
        orig_zeros = torch.zeros
        aug_call_devices: list[torch.device] = []
        orig_aug = trainers._apply_silence_negative_aug_impl

        def _cpu_to(self_mod, *args, **kwargs):
            new_args = [cpu_dev if a is fake_tpu else a for a in args]
            if kwargs.get("device") is fake_tpu:
                kwargs["device"] = cpu_dev
            return orig_to(self_mod, *new_args, **kwargs)

        def _tpu_sim_move_batch(batch, device, *, audio_dtype=None):
            target = cpu_dev if device is fake_tpu else device
            return orig_move_batch(batch, target, audio_dtype=audio_dtype)

        def _cpu_zeros(*args, **kwargs):
            if kwargs.get("device") is fake_tpu:
                kwargs["device"] = cpu_dev
            return orig_zeros(*args, **kwargs)

        def _spy_aug(inputs, slots, mask, *args, **kwargs):
            aug_call_devices.append(slots.device)
            for v in inputs.values():
                if isinstance(v, torch.Tensor):
                    aug_call_devices.append(v.device)
            return orig_aug(inputs, slots, mask, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmpdir:
            experiment = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path=str(pathlib.Path(tmpdir) / "missing.json"),
                    max_beats=constants.CHUNK_ALIGN,
                    batch_size=1,
                ),
                model=config.ItgptModelConfig(
                    d_model=16,
                    n_heads=2,
                    n_enc_layers=1,
                    cnn_hidden=4,
                    dropout_rate=0.0,
                ),
                run=config.ItgptRunConfig(
                    epoch=1,
                    steps_per_epoch=3,
                    eval_slot_f1_every=1,
                    use_ema=True,
                    rdrop_kl_weight=0.5,
                    silence_negative_prob=0.5,
                    tpu_sync_every_steps=2,
                    model_output_dir=str(pathlib.Path(tmpdir) / "tpu_batched"),
                ),
            )
            with (
                mock.patch.object(runtime, "resolve_device", return_value=fake_tpu),
                mock.patch.object(
                    runtime, "prepare_model_for_tpu", side_effect=lambda m, d: m
                ),
                mock.patch.object(
                    runtime, "compile_for_device", side_effect=lambda m, d, **kw: m
                ),
                mock.patch.object(
                    trainers, "_compile_tpu_callable", side_effect=lambda fn, d: fn
                ) as spy_tpu_fn,
                mock.patch.object(
                    trainers,
                    "_apply_silence_negative_aug_impl",
                    side_effect=_spy_aug,
                ),
                mock.patch.object(
                    runtime,
                    "autocast_context",
                    side_effect=lambda d, dt: (
                        torch.amp.autocast("cpu", dtype=dt)
                        if dt is not None
                        else contextlib.nullcontext()
                    ),
                ),
                mock.patch.object(
                    runtime,
                    "optimizer_step",
                    side_effect=lambda opt, d, **kw: opt.step(),
                ) as spy_opt,
                mock.patch.object(runtime, "mark_step") as spy_mark_step,
                mock.patch.object(runtime, "synchronize"),
                mock.patch.object(
                    torch.nn.Module, "to", autospec=True, side_effect=_cpu_to
                ),
                mock.patch.object(
                    trainers, "_move_batch", side_effect=_tpu_sim_move_batch
                ),
                mock.patch.object(torch, "zeros", side_effect=_cpu_zeros),
                mock.patch(
                    "stepcovnet.itgpt.trainers.datasets.load_split_charts",
                    return_value=charts,
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.evaluate_slot48",
                    return_value=report,
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.report_as_dict",
                    side_effect=lambda r, *, weights: {
                        **r.as_dict(),
                        "weights": weights,
                    },
                ),
            ):
                trainers.train_placement(experiment, device="tpu")

        # Forward, loss tail, R-Drop tail, and validation criterion are compiled on TPU.
        self.assertGreaterEqual(spy_tpu_fn.call_count, 3)
        compiled_fn_names = [
            getattr(call.args[0], "__name__", "") for call in spy_tpu_fn.call_args_list
        ]
        self.assertIn("forward_logits", compiled_fn_names)
        self.assertIn("_loss_from_outputs", compiled_fn_names)
        self.assertIn("_rdrop_step_tail", compiled_fn_names)
        # Silence-negative augmentation ran strictly on CPU before _move_batch.
        self.assertGreaterEqual(len(aug_call_devices), 3)
        self.assertTrue(all(dev == cpu_dev for dev in aug_call_devices))
        # 3 batches with tpu_sync_every_steps=2 -> syncs on step 1 and step 2 (epoch end).
        self.assertEqual(spy_opt.call_count, 3)
        self.assertTrue(
            all(call.kwargs["barrier"] is False for call in spy_opt.call_args_list)
        )
        self.assertEqual(spy_mark_step.call_count, 2)

    def test_fp32_losses_emit_no_non_leaf_grad_warning(self) -> None:
        batch, seq, slots = 2, 8, constants.N_SLOTS
        base = torch.randn(batch, seq, slots, dtype=torch.float32, requires_grad=True)
        logits = base * 0.5
        base2 = torch.randn(batch, seq, slots, dtype=torch.float32, requires_grad=True)
        logits2 = base2 * 0.5
        targets = torch.zeros(batch, seq, slots, dtype=torch.float32)
        targets[:, 0, 0] = 1.0
        mask = torch.ones(batch, seq, dtype=torch.float32)

        beat_base = torch.randn(batch, seq, dtype=torch.float32, requires_grad=True)
        beat_active_logit = beat_base * 0.5
        beat_cnt_base = torch.randn(batch, seq, dtype=torch.float32, requires_grad=True)
        beat_count_pred = beat_cnt_base * 0.5

        hs_base = torch.randn(
            batch, seq, slots, dtype=torch.float32, requires_grad=True
        )
        hs_logits = hs_base * 0.5
        he_base = torch.randn(
            batch, seq, slots, dtype=torch.float32, requires_grad=True
        )
        he_logits = he_base * 0.5
        hold_targets = torch.zeros(batch, seq, slots, 2, dtype=torch.float32)

        loss_fn = losses.ItgptPlacementLoss(
            dice_loss_weight=0.2,
            chart_density_loss_weight=0.1,
            beat_count_loss_weight=0.1,
            soft_ece_loss_weight=0.1,
        )
        teacher_probs = torch.full((batch, seq, slots), 0.25, dtype=torch.float16)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            main_loss = loss_fn(logits, targets, mask)
            kd_loss = losses.compute_kd_bernoulli_loss(
                logits, teacher_probs, mask, temperature=1.5
            )
            aux_loss = losses.compute_beat_aux_loss(
                beat_active_logit,
                beat_count_pred,
                targets,
                mask,
            )
            hold_loss = losses.compute_hold_event_loss(
                hs_logits,
                he_logits,
                hold_targets,
                mask,
            )
            rdrop_loss = losses.compute_bernoulli_rdrop_kl(logits, logits2, mask)
            total = main_loss + kd_loss + aux_loss + hold_loss + rdrop_loss
            total.backward()

        grad_warnings = [
            str(w.message) for w in caught if ".grad attribute" in str(w.message)
        ]
        self.assertEqual(grad_warnings, [])

    def test_tpu_rdrop_clones_chunk_views_to_owned_storage(self) -> None:
        charts = [_synthetic_chart(n_beats=6) for _ in range(2)]
        report = _mock_report(0.50, 0.55)
        fake_tpu = mock.Mock(spec=torch.device)
        fake_tpu.type = "tpu"
        cpu_dev = torch.device("cpu")
        orig_to = torch.nn.Module.to
        orig_move_batch = trainers._move_batch
        orig_zeros = torch.zeros

        def _cpu_to(self_mod, *args, **kwargs):
            new_args = [cpu_dev if a is fake_tpu else a for a in args]
            if kwargs.get("device") is fake_tpu:
                kwargs["device"] = cpu_dev
            return orig_to(self_mod, *new_args, **kwargs)

        def _tpu_sim_move_batch(batch, device, *, audio_dtype=None):
            target = cpu_dev if device is fake_tpu else device
            return orig_move_batch(batch, target, audio_dtype=audio_dtype)

        def _cpu_zeros(*args, **kwargs):
            if kwargs.get("device") is fake_tpu:
                kwargs["device"] = cpu_dev
            return orig_zeros(*args, **kwargs)

        pair_storage_ptrs: list[int] = []
        pair_storages: list[torch.UntypedStorage] = []
        observed_loss_checks = 0
        observed_rdrop_checks = 0

        def _assert_owned_tensor(tensor: torch.Tensor) -> None:
            self.assertTrue(tensor.is_contiguous())
            self.assertEqual(
                tensor.untyped_storage().nbytes(),
                tensor.numel() * tensor.element_size(),
            )
            self.assertNotIn(tensor.untyped_storage().data_ptr(), pair_storage_ptrs)

        def _inspect_tpu_compile(fn, target_device):
            fn_name = getattr(fn, "__name__", "")
            if fn_name == "forward_with_aux":

                def _wrapped_forward(inputs_arg):
                    logits_out, aux_out = fn(inputs_arg)
                    logits_storage = logits_out.untyped_storage()
                    pair_storages.append(logits_storage)
                    pair_storage_ptrs.append(logits_storage.data_ptr())
                    if aux_out is not None:
                        for aux_val in aux_out.values():
                            aux_storage = aux_val.untyped_storage()
                            pair_storages.append(aux_storage)
                            pair_storage_ptrs.append(aux_storage.data_ptr())
                    return logits_out, aux_out

                return _wrapped_forward
            if fn_name == "_rdrop_step_tail":

                def _wrapped_rdrop(l1, l2, loss1, loss2, mask_arg, *args, **kwargs):
                    nonlocal observed_rdrop_checks
                    _assert_owned_tensor(l1)
                    _assert_owned_tensor(l2)
                    self.assertNotEqual(
                        l1.untyped_storage().data_ptr(),
                        l2.untyped_storage().data_ptr(),
                    )
                    observed_rdrop_checks += 1
                    return fn(l1, l2, loss1, loss2, mask_arg, *args, **kwargs)

                return _wrapped_rdrop
            return fn

        orig_criterion_forward = losses.ItgptPlacementLoss.forward
        orig_beat_aux_loss = losses.compute_beat_aux_loss

        def _spy_criterion_forward(self_crit, logits_arg, *args, **kwargs):
            nonlocal observed_loss_checks
            _assert_owned_tensor(logits_arg)
            if logits_arg.requires_grad:
                observed_loss_checks += 1
            return orig_criterion_forward(self_crit, logits_arg, *args, **kwargs)

        def _spy_beat_aux_loss(beat_act, beat_cnt, *args, **kwargs):
            _assert_owned_tensor(beat_act)
            _assert_owned_tensor(beat_cnt)
            return orig_beat_aux_loss(beat_act, beat_cnt, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmpdir:
            experiment = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path=str(pathlib.Path(tmpdir) / "missing.json"),
                    max_beats=constants.CHUNK_ALIGN,
                    batch_size=1,
                ),
                model=config.ItgptModelConfig(
                    d_model=16,
                    n_heads=2,
                    n_enc_layers=1,
                    cnn_hidden=4,
                    dropout_rate=0.0,
                    beat_aux_head=True,
                ),
                run=config.ItgptRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    eval_slot_f1_every=1,
                    beat_aux_loss_weight=0.1,
                    rdrop_kl_weight=0.5,
                    model_output_dir=str(pathlib.Path(tmpdir) / "tpu_rdrop_owned"),
                ),
            )
            with (
                mock.patch.object(runtime, "resolve_device", return_value=fake_tpu),
                mock.patch.object(
                    runtime, "prepare_model_for_tpu", side_effect=lambda m, d: m
                ),
                mock.patch.object(
                    runtime, "compile_for_device", side_effect=lambda m, d, **kw: m
                ),
                mock.patch.object(
                    trainers,
                    "_compile_tpu_callable",
                    side_effect=_inspect_tpu_compile,
                ),
                mock.patch.object(
                    losses.ItgptPlacementLoss,
                    "forward",
                    autospec=True,
                    side_effect=_spy_criterion_forward,
                ),
                mock.patch.object(
                    losses,
                    "compute_beat_aux_loss",
                    side_effect=_spy_beat_aux_loss,
                ),
                mock.patch.object(
                    runtime,
                    "autocast_context",
                    side_effect=lambda d, dt: (
                        torch.amp.autocast("cpu", dtype=dt)
                        if dt is not None
                        else contextlib.nullcontext()
                    ),
                ),
                mock.patch.object(
                    runtime,
                    "optimizer_step",
                    side_effect=lambda opt, d, **kw: opt.step(),
                ),
                mock.patch.object(runtime, "mark_step"),
                mock.patch.object(runtime, "synchronize"),
                mock.patch.object(
                    torch.nn.Module, "to", autospec=True, side_effect=_cpu_to
                ),
                mock.patch.object(
                    trainers, "_move_batch", side_effect=_tpu_sim_move_batch
                ),
                mock.patch.object(torch, "zeros", side_effect=_cpu_zeros),
                mock.patch(
                    "stepcovnet.itgpt.trainers.datasets.load_split_charts",
                    return_value=charts,
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.evaluate_slot48",
                    return_value=report,
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.report_as_dict",
                    side_effect=lambda r, *, weights: {
                        **r.as_dict(),
                        "weights": weights,
                    },
                ),
            ):
                trainers.train_placement(experiment, device="tpu")

        self.assertEqual(observed_loss_checks, 2)
        self.assertEqual(observed_rdrop_checks, 1)

    def test_threaded_prefetch_iter_and_zero_worker_train_placement(self) -> None:
        produced: list[int] = []
        second_yield_gate = threading.Event()

        def _slow_source():
            for idx in range(5):
                produced.append(idx)
                yield idx
                if idx == 2:
                    second_yield_gate.set()

        prefetch = trainers._ThreadedPrefetchIter(_slow_source(), max_prefetch=2)
        try:
            self.assertEqual(next(prefetch), 0)
            self.assertTrue(second_yield_gate.wait(timeout=2.0))
            time.sleep(0.05)
            # With item 0 consumed and max_prefetch=2, at most items 1,2 (+blocked 3) run ahead.
            self.assertLessEqual(len(produced), 4)
            remaining = list(prefetch)
            self.assertEqual(remaining, [1, 2, 3, 4])
            with self.assertRaises(StopIteration):
                next(prefetch)
        finally:
            prefetch.close()
        self.assertFalse(prefetch._thread.is_alive())

        # Exception raised in source iterator propagates cleanly to next().
        def _failing_source():
            yield 10
            raise RuntimeError("prefetch boom")

        failing = trainers._ThreadedPrefetchIter(_failing_source(), max_prefetch=1)
        try:
            self.assertEqual(next(failing), 10)
            with self.assertRaisesRegex(RuntimeError, "prefetch boom"):
                next(failing)
        finally:
            failing.close()

        # Early close cleanly terminates daemon prefetcher on infinite iterators.
        def _infinite_source():
            idx = 0
            while True:
                yield idx
                idx += 1

        early = trainers._ThreadedPrefetchIter(_infinite_source(), max_prefetch=2)
        self.assertEqual(next(early), 0)
        early.close()
        self.assertFalse(early._thread.is_alive())

        # train_placement wraps train_iter with _ThreadedPrefetchIter when workers == 0.
        charts = [_synthetic_chart(n_beats=6) for _ in range(2)]
        report = _mock_report(0.50, 0.55)
        closed_instances: list[trainers._ThreadedPrefetchIter] = []
        orig_close = trainers._ThreadedPrefetchIter.close

        def _spy_close(self_pref):
            closed_instances.append(self_pref)
            return orig_close(self_pref)

        with tempfile.TemporaryDirectory() as tmpdir:
            experiment = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path=str(pathlib.Path(tmpdir) / "missing.json"),
                    max_beats=constants.CHUNK_ALIGN,
                    batch_size=1,
                ),
                model=config.ItgptModelConfig(
                    d_model=16,
                    n_heads=2,
                    n_enc_layers=1,
                    cnn_hidden=4,
                    dropout_rate=0.0,
                ),
                run=config.ItgptRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_slot_f1_every=1,
                    model_output_dir=str(pathlib.Path(tmpdir) / "cpu_prefetch"),
                ),
            )
            with (
                mock.patch.object(
                    trainers._ThreadedPrefetchIter,
                    "close",
                    autospec=True,
                    side_effect=_spy_close,
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.datasets.load_split_charts",
                    return_value=charts,
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.evaluate_slot48",
                    return_value=report,
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.report_as_dict",
                    side_effect=lambda r, *, weights: {
                        **r.as_dict(),
                        "weights": weights,
                    },
                ),
            ):
                trainers.train_placement(experiment, device="cpu")

        self.assertEqual(len(closed_instances), 1)
        self.assertFalse(closed_instances[0]._thread.is_alive())

    def test_tpu_eval_batch_size_8_compact_buckets_and_kd_only_no_grad_warning(
        self,
    ) -> None:
        from stepcovnet.itgpt import evaluation

        self.assertEqual(
            trainers.datasets.resolve_tpu_pad_buckets(1024), (384, 512, 1024)
        )
        bigla_exp = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(training_index_path="m.json"),
            model=config.ItgptModelConfig(
                model_arch="bigla_conformer",
                d_model=16,
                n_heads=2,
                n_enc_layers=1,
                cnn_hidden=4,
                gla_chunk_size=32,
            ),
        )
        built = trainers.build_model(bigla_exp)
        self.assertEqual(built.gla_chunk_size, 32)

        n_beats = 10
        charts = [
            ddcl_datasets.DdclChart(
                song_key=f"bundle/tpu_kd_{i}",
                difficulty="hard",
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

        fake_tpu = mock.Mock(spec=torch.device)
        fake_tpu.type = "tpu"
        cpu_dev = torch.device("cpu")
        orig_to = torch.nn.Module.to
        orig_tensor_to = torch.Tensor.to
        orig_move_batch = trainers._move_batch
        orig_zeros = torch.zeros

        def _cpu_to(self_mod, *args, **kwargs):
            new_args = [cpu_dev if a is fake_tpu else a for a in args]
            if kwargs.get("device") is fake_tpu:
                kwargs["device"] = cpu_dev
            return orig_to(self_mod, *new_args, **kwargs)

        def _cpu_tensor_to(self_tensor, *args, **kwargs):
            new_args = [cpu_dev if a is fake_tpu else a for a in args]
            if kwargs.get("device") is fake_tpu:
                kwargs["device"] = cpu_dev
            return orig_tensor_to(self_tensor, *new_args, **kwargs)

        def _tpu_sim_move_batch(batch, device, *, audio_dtype=None):
            target = cpu_dev if device is fake_tpu else device
            return orig_move_batch(batch, target, audio_dtype=audio_dtype)

        def _cpu_zeros(*args, **kwargs):
            if kwargs.get("device") is fake_tpu:
                kwargs["device"] = cpu_dev
            return orig_zeros(*args, **kwargs)

        with tempfile.TemporaryDirectory() as tmpdir:
            kd_npz = pathlib.Path(tmpdir) / "teacher_probs.npz"
            teacher_preds = [
                np.full((n_beats, constants.N_SLOTS), 0.1, dtype=np.float32),
                np.full((n_beats, constants.N_SLOTS), 0.2, dtype=np.float32),
            ]
            evaluation.save_val_probs_npz(kd_npz, charts, teacher_preds)

            experiment = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path=str(pathlib.Path(tmpdir) / "missing.json"),
                    audio_feature_type="mert",
                    n_frames_per_beat=constants.CNN_FRAMES_OUT,
                    max_beats=1024,
                    batch_size=1,
                ),
                model=config.ItgptModelConfig(
                    model_arch="itgpt_v2",
                    d_model=16,
                    n_heads=2,
                    n_enc_layers=1,
                    cnn_hidden=4,
                    dropout_rate=0.0,
                ),
                run=config.ItgptRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    validation_steps=1,
                    eval_slot_f1_every=1,
                    rdrop_kl_weight=0.0,
                    kd_teacher_probs_path=str(kd_npz),
                    kd_loss_weight=0.25,
                    model_output_dir=str(pathlib.Path(tmpdir) / "tpu_kd_only"),
                ),
            )
            compiled_names: list[str] = []

            def _spy_tpu_compile(fn, target_device):
                compiled_names.append(getattr(fn, "__name__", ""))
                if getattr(fn, "__name__", "") == "_loss_from_outputs":

                    def _check_loss(
                        logits_arg,
                        aux_arg,
                        slots_arg,
                        mask_arg,
                        hold_arg,
                        tp_arg,
                        tm_arg,
                        *args,
                        **kwargs,
                    ):
                        self.assertEqual(logits_arg.shape[0], 1)
                        return fn(
                            logits_arg,
                            aux_arg,
                            slots_arg,
                            mask_arg,
                            hold_arg,
                            tp_arg,
                            tm_arg,
                            *args,
                            **kwargs,
                        )

                    return _check_loss
                return fn

            with (
                warnings.catch_warnings(record=True) as caught,
                mock.patch.object(runtime, "resolve_device", return_value=fake_tpu),
                mock.patch.object(
                    runtime, "prepare_model_for_tpu", side_effect=lambda m, d: m
                ),
                mock.patch.object(
                    runtime, "compile_for_device", side_effect=lambda m, d, **kw: m
                ),
                mock.patch.object(
                    trainers, "_compile_tpu_callable", side_effect=_spy_tpu_compile
                ),
                mock.patch.object(
                    runtime,
                    "autocast_context",
                    side_effect=lambda d, dt: (
                        torch.amp.autocast("cpu", dtype=dt)
                        if dt is not None
                        else contextlib.nullcontext()
                    ),
                ),
                mock.patch.object(
                    runtime,
                    "optimizer_step",
                    side_effect=lambda opt, d, **kw: opt.step(),
                ),
                mock.patch.object(runtime, "mark_step"),
                mock.patch.object(runtime, "synchronize"),
                mock.patch.object(
                    torch.nn.Module, "to", autospec=True, side_effect=_cpu_to
                ),
                mock.patch.object(torch.Tensor, "to", new=_cpu_tensor_to),
                mock.patch.object(
                    trainers, "_move_batch", side_effect=_tpu_sim_move_batch
                ),
                mock.patch.object(torch, "zeros", side_effect=_cpu_zeros),
                mock.patch(
                    "stepcovnet.itgpt.trainers.datasets.load_split_charts",
                    return_value=charts,
                ),
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.evaluate_slot48",
                    return_value=report,
                ) as spy_eval,
                mock.patch(
                    "stepcovnet.itgpt.trainers.evaluation.report_as_dict",
                    side_effect=lambda r, *, weights: {
                        **r.as_dict(),
                        "weights": weights,
                    },
                ),
            ):
                warnings.simplefilter("always", UserWarning)
                trainers.train_placement(experiment, device="tpu")

        grad_warnings = [
            str(w.message) for w in caught if ".grad attribute" in str(w.message)
        ]
        self.assertEqual(grad_warnings, [])
        self.assertIn("forward_logits", compiled_names)
        self.assertIn("_loss_from_outputs", compiled_names)
        self.assertIn("_forward_and_loss", compiled_names)
        self.assertNotIn("_rdrop_step_tail", compiled_names)
        self.assertTrue(
            all(
                call.kwargs.get("batch_size") == 8
                and call.kwargs.get("pad_buckets") == (384, 512, 1024)
                for call in spy_eval.call_args_list
            )
        )


if __name__ == "__main__":
    unittest.main()
