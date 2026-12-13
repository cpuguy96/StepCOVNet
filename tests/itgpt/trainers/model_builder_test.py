from __future__ import annotations

import unittest
from unittest import mock

import torch

from stepcovnet.itgpt import config
from stepcovnet.itgpt.arch_families import conformer_blocks
from stepcovnet.itgpt.trainers import model_builder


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
        self.assertNotIn(mdl.dec6_block, compiled_objs)
        self.assertNotIn(mdl.enc6_blocks[0], compiled_objs)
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
