"""Public-API tests for stepcovnet.itgpt.trainers.model_builder."""

from __future__ import annotations

import unittest

import torch

from stepcovnet.itgpt import config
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
