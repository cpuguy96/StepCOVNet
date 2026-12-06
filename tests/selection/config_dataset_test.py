"""Mirrored fast unit tests for ``stepcovnet.selection.config_dataset``."""

from __future__ import annotations

import unittest

from stepcovnet.selection import config, config_dataset


class ConfigDatasetModuleTest(unittest.TestCase):
    def test_public_all_and_facade_reexports(self) -> None:
        self.assertTrue(all(not sym.startswith("_") for sym in config_dataset.__all__))
        for sym in config_dataset.__all__:
            self.assertTrue(hasattr(config_dataset, sym), msg=sym)
            self.assertTrue(hasattr(config, sym), msg=sym)

    def test_dataset_config_validation_and_slices(self) -> None:
        cfg = config_dataset.SelectionDatasetConfig(
            training_index_path="training_index.json",
            audio_feature_type="mert",
            audio_radius=4,
        )
        self.assertEqual(cfg.audio_feature_type, "mert")
        self.assertIsNotNone(cfg.audio_aux_indices)
        self.assertIsNone(
            config_dataset.normalize_optional_choice(
                " ", field_name="opt", choices=("a", "b")
            )
        )
        self.assertEqual(
            config_dataset.normalize_optional_choice(
                " A ", field_name="opt", choices=("a", "b")
            ),
            "a",
        )
