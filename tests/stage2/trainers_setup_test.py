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

            # Save resume & final checkpoints with dual EMA, single EMA, and no EMA.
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
                use_dual_ema=False,
            )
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

            trainers_setup.save_final_checkpoints_and_summary(
                root / "out_single_ema",
                model=dst_m,
                experiment=exp,
                last_completed_epoch=1,
                best_val_loss=1.2,
                best_val_acc=0.6,
                best_report={"micro": {"top1_acc": 0.6}},
                stopped_early=False,
                ema=ema,
                use_dual_ema=False,
            )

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

    def test_trainers_setup_edge_cases(self) -> None:
        from stepcovnet.stage2 import aleatoric_kd

        charts = [_mini_chart(12)]
        ds_cfg = config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type="none",
            batch_size=2,
            context_len=6,
            mirror_augment=False,
        )
        datasets.precompute_selection_aux(charts, ds_cfg)

        # Early close drains queue & signals stop_event.
        it = trainers_setup.iter_prefetched_batches(
            charts,
            ds_cfg,
            np.random.default_rng(1),
            datasets.chart_sampling_weights(charts),
            steps_per_epoch=5,
            is_ddcl=False,
            include_step_audio=False,
            pin_memory=False,
            prefetch_size=2,
        )
        first = next(it)
        self.assertIn("prev_tokens", first)
        it.close()

        # pin_memory=True exercises Tensor.pin_memory call (safe no-op fake on CPU).
        orig_pin = torch.Tensor.pin_memory
        with mock.patch.object(torch.Tensor, "pin_memory", new=lambda self_t: self_t):
            pinned_batches = list(
                trainers_setup.iter_prefetched_batches(
                    charts,
                    ds_cfg,
                    np.random.default_rng(1),
                    datasets.chart_sampling_weights(charts),
                    steps_per_epoch=1,
                    is_ddcl=False,
                    include_step_audio=False,
                    pin_memory=True,
                    prefetch_size=1,
                )
            )
        self.assertEqual(len(pinned_batches), 1)
        _ = orig_pin

        # Producer exception propagates wrapped in RuntimeError.
        with (
            mock.patch.object(
                datasets,
                "sample_sequence_batch",
                side_effect=ValueError("boom"),
                autospec=True,
            ),
            self.assertRaisesRegex(RuntimeError, "Batch prefetch worker failed"),
        ):
            list(
                trainers_setup.iter_prefetched_batches(
                    charts,
                    ds_cfg,
                    np.random.default_rng(1),
                    datasets.chart_sampling_weights(charts),
                    steps_per_epoch=1,
                    is_ddcl=False,
                    include_step_audio=False,
                    pin_memory=False,
                )
            )

        # resolve_steps_per_epoch for DDCL model.
        ddcl_exp = config.SelectionExperimentConfig(
            dataset=ds_cfg,
            model=config.SelectionModelConfig(model_type="ddcl_convlstm"),
            run=config.SelectionRunConfig(steps_per_epoch=0),
        )
        self.assertGreaterEqual(
            trainers_setup.resolve_steps_per_epoch(charts, ddcl_exp), 1
        )

        # load_init_weights with extra key + zero compatible keys.
        exp_small = config.SelectionExperimentConfig(
            dataset=ds_cfg,
            model=config.SelectionModelConfig(
                model_type="ddc_lstm", lstm_units=8, lstm_layers=1
            ),
            run=config.SelectionRunConfig(),
        )
        mdl_small = models.build_selection_model(exp_small)
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            ckpt_p = root / "init.pt"
            models.save_selection_checkpoint(mdl_small, exp_small, ckpt_p)
            fake_src = mock.create_autospec(torch.nn.Module, instance=True)
            fake_src.state_dict.return_value = {"extra.weight": torch.zeros(1)}
            with (
                mock.patch.object(
                    models,
                    "load_selection_checkpoint",
                    return_value=(fake_src, exp_small, {}),
                    autospec=True,
                ),
                self.assertRaisesRegex(ValueError, "No compatible tensors"),
            ):
                trainers_setup.load_init_weights(mdl_small, str(ckpt_p))

            # load_init_weights partial load: keeps compatible, skips extra & shape mismatch.
            target_sd = mdl_small.state_dict()
            first_key = next(iter(target_sd))
            partial_sd = {
                first_key: target_sd[first_key].clone() + 1.0,
                "extra.weight": torch.zeros(1),
            }
            if len(target_sd) > 1:
                second_key = list(target_sd)[1]
                partial_sd[second_key] = torch.zeros(
                    tuple(d + 1 for d in target_sd[second_key].shape)
                )
            fake_src.state_dict.return_value = partial_sd
            with mock.patch.object(
                models,
                "load_selection_checkpoint",
                return_value=(fake_src, exp_small, {}),
                autospec=True,
            ):
                trainers_setup.load_init_weights(mdl_small, str(ckpt_p))
            torch.testing.assert_close(
                mdl_small.state_dict()[first_key], partial_sd[first_key]
            )

            # build_adamw_optimizer on simulated TPU (skips CUDA fused check, uses foreach).
            class _FakeTpuDev:
                type = "tpu"

            opt_tpu = trainers_setup.build_adamw_optimizer(
                mdl_small,
                exp_small.run,
                _FakeTpuDev(),  # type: ignore[arg-type]
            )
            self.assertIsInstance(opt_tpu, torch.optim.AdamW)

            # build_adamw_optimizer on simulated cuda: fused success, fused->foreach, foreach->plain.
            class _FakeCudaDev:
                type = "cuda"

            with mock.patch.object(
                torch.Tensor,
                "is_cuda",
                new_callable=mock.PropertyMock,
                return_value=True,
            ):
                orig_adamw = torch.optim.AdamW

                # Subclass AdamW preserving fused/foreach in __init__ signature.
                class _FakeAdamWOk(orig_adamw):
                    def __init__(
                        self,
                        params: object,
                        lr: float = 1e-3,
                        weight_decay: float = 0.0,
                        fused: bool | None = None,
                        foreach: bool | None = None,
                    ) -> None:
                        _ = fused, foreach
                        super().__init__(
                            params,  # type: ignore[arg-type]
                            lr=lr,
                            weight_decay=weight_decay,
                        )

                with mock.patch.object(torch.optim, "AdamW", new=_FakeAdamWOk):
                    opt1 = trainers_setup.build_adamw_optimizer(
                        mdl_small,
                        exp_small.run,
                        _FakeCudaDev(),  # type: ignore[arg-type]
                    )
                    self.assertIsInstance(opt1, orig_adamw)

                class _FakeAdamWFallback(orig_adamw):
                    def __init__(
                        self,
                        params: object,
                        lr: float = 1e-3,
                        weight_decay: float = 0.0,
                        fused: bool | None = None,
                        foreach: bool | None = None,
                    ) -> None:
                        if fused:
                            raise RuntimeError("no fused")
                        if foreach:
                            raise RuntimeError("no foreach")
                        super().__init__(
                            params,  # type: ignore[arg-type]
                            lr=lr,
                            weight_decay=weight_decay,
                        )

                with mock.patch.object(torch.optim, "AdamW", new=_FakeAdamWFallback):
                    opt2 = trainers_setup.build_adamw_optimizer(
                        mdl_small,
                        exp_small.run,
                        _FakeCudaDev(),  # type: ignore[arg-type]
                    )
                    self.assertIsInstance(opt2, orig_adamw)

                # AdamW signature without fused/foreach hits plain fallback branches.
                class _FakeAdamWPlain(orig_adamw):
                    def __init__(
                        self,
                        params: object,
                        lr: float = 1e-3,
                        weight_decay: float = 0.0,
                    ) -> None:
                        super().__init__(
                            params,  # type: ignore[arg-type]
                            lr=lr,
                            weight_decay=weight_decay,
                        )

                with mock.patch.object(torch.optim, "AdamW", new=_FakeAdamWPlain):
                    opt3 = trainers_setup.build_adamw_optimizer(
                        mdl_small,
                        exp_small.run,
                        _FakeCudaDev(),  # type: ignore[arg-type]
                    )
                    self.assertIsInstance(opt3, orig_adamw)

            # load_validated_teacher_bundle: zero matched charts raises ValueError.
            empty_tb = mock.create_autospec(datasets.TeacherKdBundle, instance=True)
            empty_tb.get.return_value = None
            with (
                mock.patch.object(
                    datasets,
                    "load_teacher_kd_bundle",
                    return_value=empty_tb,
                    autospec=True,
                ),
                self.assertRaisesRegex(ValueError, "No training charts matched"),
            ):
                trainers_setup.load_validated_teacher_bundle(
                    charts,
                    config.SelectionRunConfig(
                        kd_kl_weight=0.5, kd_teacher_logits_path="teacher.npz"
                    ),
                )

            # load_validated_phase3_bundle: bad n_classes, bad top_k, zero matched charts.
            p3_path = str(root / "p3.npz")
            with (
                mock.patch.object(
                    aleatoric_kd,
                    "load_phase3_distill_bundle",
                    return_value=aleatoric_kd.Phase3DistillBundle(
                        charts={}, n_classes=10, top_k=2
                    ),
                    autospec=True,
                ),
                self.assertRaisesRegex(ValueError, "n_classes"),
            ):
                trainers_setup.load_validated_phase3_bundle(
                    charts,
                    config.SelectionRunConfig(
                        use_aleatoric_kd=True, kd_teacher_logits_path=p3_path
                    ),
                )
            with (
                mock.patch.object(
                    aleatoric_kd,
                    "load_phase3_distill_bundle",
                    return_value=aleatoric_kd.Phase3DistillBundle(
                        charts={}, n_classes=constants.N_ARROW_CLASSES, top_k=0
                    ),
                    autospec=True,
                ),
                self.assertRaisesRegex(ValueError, "top_k"),
            ):
                trainers_setup.load_validated_phase3_bundle(
                    charts,
                    config.SelectionRunConfig(
                        use_aleatoric_kd=True, kd_teacher_logits_path=p3_path
                    ),
                )
            with (
                mock.patch.object(
                    aleatoric_kd,
                    "load_phase3_distill_bundle",
                    return_value=aleatoric_kd.Phase3DistillBundle(
                        charts={}, n_classes=constants.N_ARROW_CLASSES, top_k=2
                    ),
                    autospec=True,
                ),
                self.assertRaisesRegex(ValueError, "No training charts matched"),
            ):
                trainers_setup.load_validated_phase3_bundle(
                    charts,
                    config.SelectionRunConfig(
                        use_aleatoric_kd=True, kd_teacher_logits_path=p3_path
                    ),
                )

            # Song-key firewall in load_validated_phase3_bundle allows ID title and blocks OOD pack.
            id_entry = aleatoric_kd.Phase3ChartDistillEntry(
                n_steps=12,
                top_k_indices=np.zeros((12, 2), dtype=np.uint8),
                top_k_probs=np.full((12, 2), 0.5, dtype=np.float16),
                jsd=np.zeros((12,), dtype=np.float16),
                entropy=np.zeros((12,), dtype=np.float16),
            )
            id_chart = _mini_chart(12)
            id_chart.song_key = "lobster_roll/cute_turn"
            with mock.patch.object(
                aleatoric_kd,
                "load_phase3_distill_bundle",
                return_value=aleatoric_kd.Phase3DistillBundle(
                    charts={("lobster_roll/cute_turn", "hard"): id_entry},
                    n_classes=constants.N_ARROW_CLASSES,
                    top_k=2,
                ),
                autospec=True,
            ):
                loaded_p3 = trainers_setup.load_validated_phase3_bundle(
                    [id_chart],
                    config.SelectionRunConfig(
                        use_aleatoric_kd=True, kd_teacher_logits_path=p3_path
                    ),
                )
                self.assertIsNotNone(loaded_p3)
            with (
                mock.patch.object(
                    aleatoric_kd,
                    "load_phase3_distill_bundle",
                    return_value=aleatoric_kd.Phase3DistillBundle(
                        charts={("fraxtil_cute/song", "hard"): id_entry},
                        n_classes=constants.N_ARROW_CLASSES,
                        top_k=2,
                    ),
                    autospec=True,
                ),
                self.assertRaises(PermissionError),
            ):
                trainers_setup.load_validated_phase3_bundle(
                    [id_chart],
                    config.SelectionRunConfig(
                        use_aleatoric_kd=True, kd_teacher_logits_path=p3_path
                    ),
                )


if __name__ == "__main__":
    unittest.main()
