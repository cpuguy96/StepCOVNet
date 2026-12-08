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

    def test_secondary_mert_file_suffix_validation_and_defaults(self) -> None:
        legacy = config_dataset.SelectionDatasetConfig.from_dict(
            {"training_index_path": "training_index.json"}
        )
        self.assertEqual(legacy.secondary_mert_file_suffix, "")

        dual = config_dataset.SelectionDatasetConfig(
            training_index_path="training_index.json",
            audio_feature_type="mert",
            mert_file_suffix=".mert_l2_6_10_16.npy",
            secondary_mert_file_suffix=" .muq.npy ",
        )
        self.assertEqual(dual.secondary_mert_file_suffix, ".muq.npy")

        for bad_type in ("none", "mel"):
            with self.assertRaises(ValueError):
                config_dataset.SelectionDatasetConfig(
                    training_index_path="training_index.json",
                    audio_feature_type=bad_type,
                    secondary_mert_file_suffix=".muq.npy",
                )
