from __future__ import annotations

import pathlib
import tempfile
import unittest

import torch

from stepcovnet.stage1 import config
from stepcovnet.stage1.trainers import checkpoints, model_builder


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

    def test_deserialize_save_load_and_init_weight_edge_branches(self) -> None:
        import numpy as np

        # Invalid mappings/values (95, 97, 117-118, 124, 127).
        self.assertIsNone(checkpoints.deserialize_beat_hmm_params("invalid"))
        self.assertIsNone(
            checkpoints.deserialize_beat_hmm_params({"vocab_patterns": None})
        )
        self.assertIsNone(
            checkpoints.deserialize_beat_hmm_params(("bad", "not_float", "bad"))
        )
        self.assertIsNone(
            checkpoints.deserialize_beat_hmm_params(
                (np.zeros((1, 4)), np.zeros((1,)), np.zeros((1, 1)))
            )
        )
        self.assertIsNone(
            checkpoints.deserialize_beat_hmm_params(
                (np.zeros((2, 48)), np.zeros((1,)), np.zeros((2, 2)))
            )
        )

        valid_hmm = (
            np.zeros((2, 48), dtype=np.float32),
            np.zeros((2,), dtype=np.float64),
            np.zeros((2, 2), dtype=np.float64),
        )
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
            root = pathlib.Path(tmp)
            # Valid & invalid beat_hmm_params in save extra (155-159) + soup_sources (217).
            ckpt_ok = checkpoints.save_checkpoint(
                mdl,
                root / "ok.pt",
                extra={"beat_hmm_params": valid_hmm, "soup_sources": ["a.pt", "b.pt"]},
            )
            loaded = checkpoints.load_placement_model(
                ckpt_ok, device=torch.device("cpu")
            )
            self.assertEqual(loaded.soup_sources, ("a.pt", "b.pt"))

            ckpt_bad_hmm = checkpoints.save_checkpoint(
                mdl,
                root / "bad_hmm.pt",
                extra={"beat_hmm_params": "invalid"},
            )
            self.assertTrue(ckpt_bad_hmm.is_file())

            # Missing non-optional keys in load_init_weights (245, 255).
            bad_state_path = root / "bad_init.pt"
            torch.save(
                {"state_dict": {"nonexistent_key": torch.zeros(1)}}, bad_state_path
            )
            with self.assertRaisesRegex(RuntimeError, "Unexpected keys"):
                checkpoints.load_init_weights(mdl, bad_state_path)

            empty_state_path = root / "empty_init.pt"
            torch.save({"state_dict": {}}, empty_state_path)
            with self.assertRaisesRegex(RuntimeError, "Missing non-optional keys"):
                checkpoints.load_init_weights(mdl, empty_state_path)
