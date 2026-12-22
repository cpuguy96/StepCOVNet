from __future__ import annotations

import unittest

from stepcovnet.stage2 import config, config_dataset, config_model


class ConfigModelModuleTest(unittest.TestCase):
    def test_public_all_and_facade_reexports(self) -> None:
        self.assertTrue(all(not sym.startswith("_") for sym in config_model.__all__))
        for sym in config_model.__all__:
            self.assertTrue(hasattr(config_model, sym), msg=sym)
            self.assertTrue(hasattr(config, sym), msg=sym)

    def test_model_config_and_motif_v3_helpers(self) -> None:
        ds = config_dataset.SelectionDatasetConfig(
            training_index_path="training_index.json",
            use_motif_input=True,
            motif_version=3,
            motif_top_k=3,
        )
        mdl = config_model.SelectionModelConfig(
            model_type="k4_ddcl",
            lstm_units=128,
            fc_dims=(64, 64),
            use_motif_v3_attention=True,
        )
        self.assertTrue(config_model.uses_motif_v3(ds, mdl))
        self.assertEqual(config_model.effective_motif_top_k(ds, mdl), 3)
        self.assertGreater(config_model.effective_motif_v3_num_candidates(ds, mdl), 0)
        self.assertGreater(config_model.effective_motif_v3_cand_dim(ds, mdl), 0)
        with self.assertRaisesRegex(ValueError, "d_model"):
            config_model.SelectionModelConfig(
                model_type="k4_gla", d_model=12, n_heads=4
            )
