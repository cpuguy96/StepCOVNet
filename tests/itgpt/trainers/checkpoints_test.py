"""Public-API tests for stepcovnet.itgpt.trainers.checkpoints."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

import torch

from stepcovnet.itgpt import config
from stepcovnet.itgpt.trainers import checkpoints, model_builder


class CheckpointsTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in checkpoints.__all__))
        for sym in checkpoints.__all__:
            self.assertTrue(hasattr(checkpoints, sym), sym)

    def test_save_load_and_init_weights_roundtrip(self) -> None:
        exp = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(
                training_index_path="dummy.json",
                max_beats=64,
            ),
            model=config.ItgptModelConfig(
                model_arch="itgpt",
                d_model=16,
                n_heads=2,
                n_enc_layers=1,
                cnn_hidden=4,
            ),
            run=config.ItgptRunConfig(epoch=1),
        )
        mdl = model_builder.build_model(exp)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = pathlib.Path(tmp) / "m.pt"
            saved = checkpoints.save_checkpoint(
                mdl, ckpt, extra={"epoch": 3, "mert_cache_suffix": ".mert.npy"}
            )
            loaded = checkpoints.load_placement_model(saved, device=torch.device("cpu"))
            self.assertFalse(loaded.training)

            fresh = model_builder.build_model(exp)
            ep = checkpoints.load_init_weights(fresh, saved)
            self.assertEqual(ep, 3)

            tb_dir = checkpoints.tensorboard_run_log_dir(tmp, "demo_run")
            self.assertIn("demo_run", tb_dir.name)
