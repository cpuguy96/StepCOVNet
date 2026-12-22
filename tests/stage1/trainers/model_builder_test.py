from __future__ import annotations

import unittest
from unittest import mock

import torch

from stepcovnet.stage1 import config
from stepcovnet.stage1.models.families import conformer_blocks
from stepcovnet.stage1.trainers import model_builder


class ModelBuilderTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in model_builder.__all__))
        for sym in model_builder.__all__:
            self.assertTrue(hasattr(model_builder, sym), sym)

    def test_build_model_optimizer_lr_and_workers(self) -> None:
        exp = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="mert",
                n_frames_per_beat=24,
                max_beats=64,
            ),
            model=config.ItgptModelConfig(
                model_arch="conformer",
                d_model=16,
                n_heads=2,
                n_enc_layers=1,
                cnn_hidden=4,
            ),
            run=config.ItgptRunConfig(
                epoch=2,
                steps_per_epoch=4,
                warmup_epochs=1,
                learning_rate=1e-3,
                min_learning_rate=1e-5,
            ),
        )
        mdl = model_builder.build_model(exp, feature_dim=16)
        opt = model_builder.build_optimizer(mdl, exp.run)
        lr0 = model_builder.learning_rate_for_step(exp.run, 0)
        model_builder.set_optimizer_lr(opt, lr0)
        self.assertAlmostEqual(float(opt.param_groups[0]["lr"]), lr0)
        self.assertEqual(
            model_builder.resolve_train_num_workers(torch.device("cpu"), 16, 0), 0
        )

    def test_compile_placement_blocks_selective_unet_deltanet(self) -> None:
        exp = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="mert",
                n_frames_per_beat=24,
                max_beats=64,
            ),
            model=config.ItgptModelConfig(
                model_arch="unet_deltanet",
                d_model=16,
                n_heads=2,
                n_enc_layers=3,
                conformer_interval=3,
                gla_chunk_size=4,
                cnn_hidden=4,
                use_audio_context=True,
            ),
            run=config.ItgptRunConfig(epoch=1, steps_per_epoch=2),
        )
        mdl = model_builder.build_model(exp, feature_dim=16)
        compiled_mods: list[tuple[torch.nn.Module, object]] = []

        def _spy_compile(
            self_mod: torch.nn.Module, *args: object, **kwargs: object
        ) -> None:
            del args
            compiled_mods.append((self_mod, kwargs.get("dynamic")))

        with mock.patch.object(
            torch.nn.Module,
            "compile",
            autospec=True,
            side_effect=_spy_compile,
        ):
            model_builder.compile_placement_blocks(mdl)

        compiled_objs = [m for m, _ in compiled_mods]
        self.assertIn(mdl.beat_mert, compiled_objs)
        self.assertIn(mdl.dec24_block, compiled_objs)
        self.assertIn(mdl.enc24_blocks[0], compiled_objs)
        self.assertIn(mdl.enc24_blocks[1], compiled_objs)
        self.assertIn(mdl.dec6_block, compiled_objs)
        self.assertIn(mdl.enc6_blocks[0], compiled_objs)
        self.assertIsInstance(mdl.blocks[0], conformer_blocks.AdaLNZeroBiDeltaBlock)
        self.assertIsInstance(mdl.blocks[2], conformer_blocks.AdaLNZeroConformerBlock)
        self.assertNotIn(mdl.blocks[0], compiled_objs)
        self.assertIn(mdl.blocks[0].conv, compiled_objs)
        self.assertIn(mdl.blocks[0].ffn, compiled_objs)
        self.assertNotIn(mdl.blocks[1], compiled_objs)
        self.assertIn(mdl.blocks[1].conv, compiled_objs)
        self.assertIn(mdl.blocks[1].ffn, compiled_objs)
        self.assertIn(mdl.blocks[2], compiled_objs)
        self.assertTrue(all(dyn is None for _, dyn in compiled_mods))

    def test_build_model_flags_arches_and_locality_helpers(self) -> None:
        from stepcovnet.slot48 import datasets as ddcl_datasets

        # Optimizer hold_event_lr_mult with non-hold-only model (50, 65).
        exp_itgpt = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="mert",
                n_frames_per_beat=24,
                max_beats=64,
            ),
            model=config.ItgptModelConfig(
                model_arch="itgpt",
                d_model=16,
                n_heads=2,
                n_enc_layers=1,
                cnn_hidden=4,
                fp32_autocast_heads=True,
                hold_event_head=True,
            ),
            run=config.ItgptRunConfig(
                epoch=1,
                hold_event_lr_mult=2.0,
                lr_schedule="constant",
            ),
        )
        mdl_it = model_builder.build_model(
            exp_itgpt,
            feature_dim=16,
            secondary_feature_dim=4,
            tertiary_feature_dim=4,
            preserve_primary_layers=True,
        )
        # Freeze all hold params to hit 65 (hold_params empty) & non-grad continue (50).
        for n, p in mdl_it.named_parameters():
            if "hold_event." in n:
                p.requires_grad_(False)
        opt_it = model_builder.build_optimizer(mdl_it, exp_itgpt.run)
        self.assertEqual(len(opt_it.param_groups), 1)

        # Validation errors (228, 235).
        for bad_model_kw in (
            {"model_arch": "itgpt", "use_global_song_style": True},
            {"model_arch": "itgpt", "use_struct_bar": True},
        ):
            bad_exp = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path="dummy.json", max_beats=64
                ),
                model=config.ItgptModelConfig(
                    d_model=16, n_heads=2, n_enc_layers=1, cnn_hidden=4, **bad_model_kw
                ),
                run=config.ItgptRunConfig(epoch=1),
            )
            with self.assertRaises(ValueError):
                model_builder.build_model(bad_exp)

        # stage1_selective_ssm (375-394) + conformer with optional flags (184, 197, 199, 201).
        exp_flags = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="mert",
                n_frames_per_beat=24,
                max_beats=64,
            ),
            model=config.ItgptModelConfig(
                model_arch="conformer",
                d_model=16,
                n_heads=2,
                n_enc_layers=1,
                cnn_hidden=4,
                use_struct_bar=True,
                hold_event_head=True,
                use_hold_duration_head=True,
                hold_active_head=True,
                jump_event_head=True,
                use_acoustic_novelty=True,
            ),
            run=config.ItgptRunConfig(epoch=1),
        )
        mdl_flags = model_builder.build_model(exp_flags, feature_dim=16)
        self.assertIsNotNone(mdl_flags)

        exp_ssm = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="mert",
                n_frames_per_beat=24,
                max_beats=64,
            ),
            model=config.ItgptModelConfig(
                model_arch="stage1_selective_ssm",
                d_model=16,
                n_heads=2,
                n_enc_layers=1,
                cnn_hidden=4,
                use_struct_bar=True,
                use_acoustic_novelty=True,
                ssm_d_state=8,
                ssm_expand=2,
                ssm_chunk_size=4,
            ),
            run=config.ItgptRunConfig(epoch=1),
        )
        mdl_ssm = model_builder.build_model(exp_ssm, feature_dim=16)
        self.assertIsNotNone(mdl_ssm)

        # compile_placement_blocks on novelty-only & axial_2d / bidelta / conformer.
        with mock.patch.object(torch.nn.Module, "compile", autospec=True):
            model_builder.compile_placement_blocks(mdl_ssm)
            # Re-run to hit already-compiled branch (561 skipped).
            model_builder.compile_placement_blocks(mdl_ssm)

        exp_ax = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="mert",
                n_frames_per_beat=24,
                max_beats=64,
            ),
            model=config.ItgptModelConfig(
                model_arch="stage1_axial_2d",
                d_model=16,
                n_heads=2,
                n_enc_layers=2,
                conformer_interval=2,
                gla_chunk_size=4,
                cnn_hidden=4,
            ),
            run=config.ItgptRunConfig(epoch=1),
        )
        mdl_ax = model_builder.build_model(exp_ax, feature_dim=16)
        import types

        with (
            mock.patch.object(torch.nn.Module, "compile", autospec=True),
            mock.patch.object(
                torch, "compile", side_effect=lambda fn, **kw: fn, autospec=True
            ),
        ):
            model_builder.compile_placement_blocks(mdl_ax)
            model_builder.compile_placement_blocks(mdl_ax)

        # resolve_song_locality_window (668) + resolve_song_locality_repeats (705-723).
        ds_base = config.ItgptDatasetConfig(
            training_index_path="dummy.json",
            lazy_mert_cache_size=4,
            n_frames_per_beat=24,
        )
        with mock.patch.object(
            ddcl_datasets, "effective_lazy_cache_size", return_value=1, autospec=True
        ):
            self.assertEqual(model_builder.resolve_song_locality_window(ds_base), 1)
        self.assertEqual(
            model_builder.resolve_song_locality_repeats(
                ds_base, 100, song_locality_songs=2
            ),
            1,
        )
        ds_2_24 = config.ItgptDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type="mert",
            lazy_mert_cache_size=4,
            n_frames_per_beat=24,
            secondary_mert_cache_suffix=".s.npy",
        )
        self.assertEqual(
            model_builder.resolve_song_locality_repeats(
                ds_2_24, 10, song_locality_songs=2
            ),
            2,
        )
        ds_3_24 = config.ItgptDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type="mert",
            lazy_mert_cache_size=4,
            n_frames_per_beat=24,
            secondary_mert_cache_suffix=".s.npy",
            tertiary_mert_cache_suffix=".t.npy",
        )
        self.assertEqual(
            model_builder.resolve_song_locality_repeats(
                ds_3_24, 10, song_locality_songs=2
            ),
            3,
        )
        ds_2_48 = config.ItgptDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type="mert",
            lazy_mert_cache_size=4,
            n_frames_per_beat=48,
            secondary_mert_cache_suffix=".s.npy",
        )
        self.assertEqual(
            model_builder.resolve_song_locality_repeats(
                ds_2_48, 4, song_locality_songs=2
            ),
            3,
        )
        self.assertEqual(
            model_builder.resolve_song_locality_repeats(
                ds_2_48, 10, song_locality_songs=2
            ),
            6,
        )
        self.assertEqual(
            model_builder.resolve_song_locality_repeats(
                ds_2_48, 40, song_locality_songs=2
            ),
            10,
        )
        ds_3_48 = config.ItgptDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type="mert",
            lazy_mert_cache_size=4,
            n_frames_per_beat=48,
            secondary_mert_cache_suffix=".s.npy",
            tertiary_mert_cache_suffix=".t.npy",
        )
        self.assertEqual(
            model_builder.resolve_song_locality_repeats(
                ds_3_48, 4, song_locality_songs=2
            ),
            4,
        )
        self.assertEqual(
            model_builder.resolve_song_locality_repeats(
                ds_3_48, 10, song_locality_songs=2
            ),
            6,
        )
        self.assertEqual(
            model_builder.resolve_song_locality_repeats(
                ds_3_48, 40, song_locality_songs=2
            ),
            10,
        )

        # Dual-SSL effective>=32 block sizing (673) + unsupported arch (395).
        with mock.patch.object(
            ddcl_datasets, "effective_lazy_cache_size", return_value=40, autospec=True
        ):
            self.assertEqual(model_builder.resolve_song_locality_window(ds_2_24), 18)

        bad_arch_exp = config.ItgptExperimentConfig(
            dataset=ds_2_24,
            model=config.ItgptModelConfig(
                model_arch="conformer", d_model=16, n_heads=2, n_enc_layers=1
            ),
            run=config.ItgptRunConfig(epoch=1),
        )
        object.__setattr__(bad_arch_exp.model, "model_arch", "unknown_arch")
        with self.assertRaisesRegex(ValueError, "Unsupported model_arch"):
            model_builder.build_model(bad_arch_exp, feature_dim=16)

        # compile_placement_blocks with both use_audio_context and use_acoustic_novelty
        # called twice (541->exit), plus Axial2DBlock with bidelta inter-beat (490->474).
        exp_both = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="mert",
                n_frames_per_beat=24,
                max_beats=64,
            ),
            model=config.ItgptModelConfig(
                model_arch="conformer",
                d_model=16,
                n_heads=2,
                n_enc_layers=1,
                cnn_hidden=4,
                use_audio_context=True,
                use_acoustic_novelty=True,
            ),
            run=config.ItgptRunConfig(epoch=1),
        )
        mdl_both = model_builder.build_model(exp_both, feature_dim=16)

        with (
            mock.patch.object(torch.nn.Module, "compile", autospec=True),
            mock.patch.object(
                torch, "compile", side_effect=lambda fn, **kw: fn, autospec=True
            ),
        ):
            model_builder.compile_placement_blocks(mdl_both)
            model_builder.compile_placement_blocks(mdl_both)

        # Axial2DBlock with non-conformer/non-bidelta inter_beat_block (490->474).
        exp_ax2 = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="mert",
                n_frames_per_beat=24,
                max_beats=64,
            ),
            model=config.ItgptModelConfig(
                model_arch="stage1_axial_2d",
                d_model=16,
                n_heads=2,
                n_enc_layers=1,
                conformer_interval=2,
                gla_chunk_size=4,
                cnn_hidden=4,
            ),
            run=config.ItgptRunConfig(epoch=1),
        )
        mdl_ax2 = model_builder.build_model(exp_ax2, feature_dim=16)
        # Swap inter_beat_block on the Axial2DBlock to a plain Linear to exercise 490->474.
        mdl_ax2.blocks[0].inter_beat_block = torch.nn.Identity()

        with (
            mock.patch.object(torch.nn.Module, "compile", autospec=True),
            mock.patch.object(
                torch, "compile", side_effect=lambda fn, **kw: fn, autospec=True
            ),
            mock.patch.object(
                torch._dynamo,
                "config",
                new=types.SimpleNamespace(cache_size_limit=8),
            ),
        ):
            model_builder.compile_placement_blocks(mdl_ax2)
