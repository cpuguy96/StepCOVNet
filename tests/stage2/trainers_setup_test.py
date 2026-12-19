from __future__ import annotations

import pathlib
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.stage2 import (
    config,
    constants,
    datasets,
    models,
    trainers,
    trainers_setup,
)


def _mini_chart(n_steps: int = 8) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key="mini_song",
        difficulty="hard",
        meter=9,
        bpm=120.0,
        density=2.0,
        times_sec=np.arange(n_steps, dtype=np.float64) * 0.25,
        beats=np.arange(n_steps, dtype=np.float64) * 0.5,
        arrow_codes=np.array([64, 16, 4, 1] * (n_steps // 4), dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, constants.N_PANELS), dtype=np.float32),
        audio_path="",
        panel_recency=np.ones((n_steps, constants.N_PANELS), dtype=np.float32),
    )


class SelectionTrainersSetupTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        for mod in (trainers, trainers_setup):
            self.assertTrue(all(not s.startswith("_") for s in mod.__all__))
            for s in mod.__all__:
                self.assertTrue(hasattr(mod, s), s)
        self.assertTrue(set(trainers_setup.__all__).issubset(set(trainers.__all__)))

    def test_schedule_steps_optimizer_and_tpu_sync(self) -> None:
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type="none",
                batch_size=2,
                context_len=4,
            ),
            model=config.SelectionModelConfig(
                model_type="ddc_lstm", lstm_units=8, lstm_layers=1
            ),
            run=config.SelectionRunConfig(
                learning_rate=1e-3,
                min_lr=1e-5,
                warmup_epochs=2,
                steps_per_epoch=0,
            ),
        )
        charts = [_mini_chart(8), _mini_chart(8)]
        self.assertGreaterEqual(trainers_setup.resolve_steps_per_epoch(charts, exp), 1)
        self.assertAlmostEqual(trainers_setup.cosine_lr(0, 10, 1e-3, 1e-5, 2), 5e-4)
        self.assertAlmostEqual(
            trainers_setup.cosine_lr(10, 10, 1e-3, 1e-5, 2), 1e-5, places=5
        )
        self.assertFalse(trainers_setup.should_tpu_sync_step(1, 5, 2))
        self.assertTrue(trainers_setup.should_tpu_sync_step(2, 5, 2))
        self.assertTrue(trainers_setup.should_tpu_sync_step(5, 5, 4))

        mdl = models.build_selection_model(exp)
        opt = trainers_setup.build_adamw_optimizer(mdl, exp.run, torch.device("cpu"))
        self.assertIsInstance(opt, torch.optim.AdamW)

    def test_load_init_weights_teacher_bundle_and_checkpoints(self) -> None:
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json", audio_feature_type="none"
            ),
            model=config.SelectionModelConfig(
                model_type="ddc_lstm", lstm_units=8, lstm_layers=1
            ),
            run=config.SelectionRunConfig(),
        )
        src_m = models.build_selection_model(exp)
        dst_m = models.build_selection_model(exp)
        opt = trainers_setup.build_adamw_optimizer(dst_m, exp.run, torch.device("cpu"))
        ema = runtime.ModelEMA(dst_m, momentum=0.9)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            init_ckpt = root / "init.pt"
            models.save_selection_checkpoint(src_m, exp, init_ckpt)
            trainers_setup.load_init_weights(dst_m, str(init_ckpt))
            for a, b in zip(src_m.parameters(), dst_m.parameters(), strict=True):
                torch.testing.assert_close(a, b)

            with self.assertRaises(FileNotFoundError):
                trainers_setup.load_init_weights(dst_m, str(root / "missing.pt"))

            # Teacher bundle disabled vs missing path validation.
            self.assertIsNone(
                trainers_setup.load_validated_teacher_bundle([_mini_chart()], exp.run)
            )
            bad_kd_run = config.SelectionRunConfig(
                kd_kl_weight=0.5, kd_teacher_logits_path=""
            )
            with self.assertRaises(ValueError):
                trainers_setup.load_validated_teacher_bundle(
                    [_mini_chart()], bad_kd_run
                )

            # Save resume & final checkpoints with dual EMA.
            res_p = root / "resume.pt"
            trainers_setup.save_resume_checkpoint(
                res_p,
                epoch_num=2,
                global_step=10,
                model=dst_m,
                optimizer=opt,
                target_device=torch.device("cpu"),
                is_tpu=False,
                best_val_loss=1.2,
                best_val_acc=0.6,
                plateau_bad_evals=1,
                es_bad_evals=1,
                ema=ema,
                use_dual_ema=True,
                best_ema_val_loss=1.1,
                best_ema_val_acc=0.65,
            )
            self.assertTrue(res_p.is_file())

            summary = trainers_setup.save_final_checkpoints_and_summary(
                root / "out",
                model=dst_m,
                experiment=exp,
                last_completed_epoch=2,
                best_val_loss=1.2,
                best_val_acc=0.6,
                best_report={"micro": {"top1_acc": 0.6}},
                stopped_early=False,
                ema=ema,
                use_dual_ema=True,
                best_ema_val_loss=1.1,
                best_ema_val_acc=0.65,
            )
            self.assertTrue((root / "out" / "last.pt").is_file())
            self.assertTrue((root / "out" / "last_ema.pt").is_file())
            self.assertTrue((root / "out" / "val_metrics.json").is_file())
            self.assertEqual(summary["epochs_completed"], 2)

    def test_iter_prefetched_batches_yields_exact_count(self) -> None:
        charts = [_mini_chart(12)]
        ds_cfg = config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type="none",
            batch_size=2,
            context_len=6,
            mirror_augment=False,
        )
        datasets.precompute_selection_aux(charts, ds_cfg)
        batches = list(
            trainers_setup.iter_prefetched_batches(
                charts,
                ds_cfg,
                np.random.default_rng(1),
                datasets.chart_sampling_weights(charts),
                steps_per_epoch=2,
                is_ddcl=False,
                include_step_audio=False,
                pin_memory=False,
                prefetch_size=2,
            )
        )
        self.assertEqual(len(batches), 2)
        self.assertEqual(batches[0]["prev_tokens"].shape[0], 2)

        # Mocked teacher bundle mismatch raises clearly.
        bad_bundle = mock.create_autospec(datasets.TeacherKdBundle, instance=True)
        bad_bundle.get.return_value = types.SimpleNamespace(n_steps=99)
        with (
            mock.patch.object(
                datasets,
                "load_teacher_kd_bundle",
                return_value=bad_bundle,
                autospec=True,
            ),
            self.assertRaises(ValueError),
        ):
            trainers_setup.load_validated_teacher_bundle(
                charts,
                config.SelectionRunConfig(
                    kd_kl_weight=0.5, kd_teacher_logits_path="teacher.npz"
                ),
            )


if __name__ == "__main__":
    unittest.main()
