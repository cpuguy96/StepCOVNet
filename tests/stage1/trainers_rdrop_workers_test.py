from __future__ import annotations

import pathlib
import random
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import config, constants, evaluation, trainers
from stepcovnet.stage1.models.baselines import itgpt as models
from tests.stage1._trainers_test_helpers import (
    _mock_report,
    _synthetic_chart,
)


class ItgptTrainersRdropWorkersTest(unittest.TestCase):
    """Tests for ITGPT trainer beat aux heads, R-Drop, silence aug, and workers."""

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
            from stepcovnet.stage1 import trainers as pt_trainers

            pretrained = pt_trainers.build_model(base_cfg)
            with torch.no_grad():
                for param in pretrained.parameters():
                    param.fill_(0.25)
            init_ckpt = pathlib.Path(tmpdir) / "pretrained.pt"
            pt_trainers.save_checkpoint(pretrained, init_ckpt, extra={"epoch": 8})
            base_cfg.run.init_weights_path = str(init_ckpt)

            with (
                mock.patch(
                    "stepcovnet.stage1.trainers.datasets.load_split_charts",
                    return_value=[chart],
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
                    "stepcovnet.stage1.trainers.datasets.load_split_charts",
                    return_value=[chart],
                    autospec=True,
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
                        "stepcovnet.stage1.trainers.datasets.load_split_charts",
                        return_value=[chart],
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
            random.Random(42),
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
                random.Random(seed),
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
        with mock.patch.object(
            runtime, "get_system_ram_gib", return_value=51.0, autospec=True
        ):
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
        with mock.patch.object(
            runtime, "get_system_ram_gib", return_value=12.7, autospec=True
        ):
            self.assertEqual(
                trainers.resolve_train_num_workers(
                    torch.device("cuda"), 8, 0, platform="linux"
                ),
                0,
            )
        with mock.patch.object(
            runtime, "get_system_ram_gib", return_value=36.0, autospec=True
        ):
            self.assertEqual(
                trainers.resolve_train_num_workers(
                    torch.device("cuda"), 8, 0, platform="linux"
                ),
                2,
            )
        with mock.patch.object(
            runtime, "get_system_ram_gib", return_value=None, autospec=True
        ):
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
                    "stepcovnet.stage1.trainers.datasets.load_split_charts",
                    return_value=[chart],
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
                    autospec=True,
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
                    "stepcovnet.stage1.trainers.datasets.load_split_charts",
                    return_value=[chart],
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
            self.assertTrue(trained.use_song_progress)
            payload = torch.load(
                pathlib.Path(tmpdir) / "models" / "song_prog_smoke.pt",
                map_location="cpu",
                weights_only=False,
            )
            self.assertTrue(payload["model_config"]["use_song_progress"])

    def test_train_placement_hold_event_partial_warmstart_and_configs(self) -> None:
        from stepcovnet.slot48 import datasets as ddcl_datasets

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
                    "stepcovnet.stage1.trainers.datasets.load_split_charts",
                    return_value=[chart_with_holds],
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
                repo_root / "configs" / "stage1" / cfg_name
            )
            self.assertEqual(cfg.dataset.exclude_bundles, ["mizuki_s_simfiles"])
            self.assertTrue(cfg.model.hold_event_head)
            self.assertGreater(cfg.run.hold_event_loss_weight, 0.0)
        v2_cfg = config.ItgptExperimentConfig.from_json(
            repo_root
            / "configs"
            / "stage1"
            / "itgpt_mert_placement_allpad_cos24_rdrop2_silneg002_holdv2.json"
        )
        self.assertTrue(v2_cfg.model.hold_event_temporal_conv)
        self.assertAlmostEqual(v2_cfg.run.hold_event_dice_weight, 0.25)
        self.assertAlmostEqual(v2_cfg.run.hold_event_lr_mult, 3.0)

    def test_should_preload_val_batches_skips_low_ram_hosts(self) -> None:
        from stepcovnet.stage1.trainers import loop as trainers_loop

        self.assertFalse(trainers_loop.should_preload_val_batches(0, 40, ram_gib=12.7))
        self.assertFalse(trainers_loop.should_preload_val_batches(16, 40, ram_gib=15.0))
        self.assertTrue(trainers_loop.should_preload_val_batches(16, 40, ram_gib=48.0))
        self.assertFalse(trainers_loop.should_preload_val_batches(16, 80, ram_gib=48.0))

    def test_resolve_song_locality_window_and_dataloader_wiring(self) -> None:
        from stepcovnet.slot48 import datasets as ddcl_datasets

        off_cfg = config.ItgptDatasetConfig(
            training_index_path="idx.json", lazy_mert_cache_size=0
        )
        self.assertEqual(trainers.resolve_song_locality_window(off_cfg), 0)

        cfg_64 = config.ItgptDatasetConfig(
            training_index_path="idx.json", lazy_mert_cache_size=64
        )
        with (
            mock.patch.object(
                ddcl_datasets,
                "resolve_beat_mert_cache_dir",
                return_value=pathlib.Path("/tmp/cache"),
                autospec=True,
            ),
            mock.patch.object(
                ddcl_datasets,
                "effective_lazy_cache_size",
                return_value=64,
                autospec=True,
            ),
        ):
            win = trainers.resolve_song_locality_window(cfg_64)
            self.assertGreater(win, 0)
            self.assertLessEqual(win, 64)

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
                    model_name="locality_wiring",
                    resume=False,
                ),
            )
            with (
                mock.patch(
                    "stepcovnet.stage1.trainers.datasets.load_split_charts",
                    return_value=[chart],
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
                mock.patch.object(
                    trainers,
                    "resolve_song_locality_window",
                    return_value=56,
                    autospec=True,
                ),
                mock.patch.object(
                    trainers.datasets,
                    "build_dataloader",
                    wraps=trainers.datasets.build_dataloader,
                    autospec=True,
                ) as mock_loader,
            ):
                trainers.train_placement(experiment, device="cpu")
            self.assertEqual(mock_loader.call_count, 2)
            self.assertEqual(
                mock_loader.call_args_list[0].kwargs["song_locality_songs"], 56
            )
            self.assertEqual(
                mock_loader.call_args_list[1].kwargs["song_locality_songs"], 1
            )

    def test_resolve_train_pin_memory_disables_for_lazy_cuda_all_ram_tiers(
        self,
    ) -> None:
        self.assertFalse(
            trainers.resolve_train_pin_memory(torch.device("cpu"), 16, ram_gib=64.0)
        )
        self.assertFalse(
            trainers.resolve_train_pin_memory(torch.device("cpu"), 0, ram_gib=64.0)
        )
        self.assertFalse(
            trainers.resolve_train_pin_memory(torch.device("cuda"), 16, ram_gib=12.7)
        )
        self.assertFalse(
            trainers.resolve_train_pin_memory(torch.device("cuda"), 16, ram_gib=48.0)
        )
        self.assertFalse(
            trainers.resolve_train_pin_memory(torch.device("cuda"), 16, ram_gib=52.2)
        )
        self.assertTrue(
            trainers.resolve_train_pin_memory(torch.device("cuda"), 0, ram_gib=12.7)
        )
        self.assertTrue(
            trainers.resolve_train_pin_memory(torch.device("cuda"), 0, ram_gib=52.2)
        )

        chart = _synthetic_chart()
        report = _mock_report(0.5, 0.55)
        with tempfile.TemporaryDirectory() as tmpdir:
            experiment = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path=str(pathlib.Path(tmpdir) / "missing.json"),
                    max_beats=constants.CHUNK_ALIGN,
                    lazy_mert_cache_size=16,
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
                    model_name="pin_memory_wiring",
                    resume=False,
                ),
            )
            with (
                mock.patch(
                    "stepcovnet.stage1.trainers.datasets.load_split_charts",
                    return_value=[chart],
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
                mock.patch.object(
                    trainers,
                    "resolve_train_pin_memory",
                    return_value=False,
                    autospec=True,
                ) as mock_pin,
                mock.patch.object(
                    trainers.datasets,
                    "build_dataloader",
                    wraps=trainers.datasets.build_dataloader,
                    autospec=True,
                ) as mock_loader,
            ):
                trainers.train_placement(experiment, device="cpu")
            mock_pin.assert_called_once()
            self.assertFalse(mock_loader.call_args_list[0].kwargs["pin_memory"])
            self.assertFalse(mock_loader.call_args_list[1].kwargs["pin_memory"])


if __name__ == "__main__":
    unittest.main()
