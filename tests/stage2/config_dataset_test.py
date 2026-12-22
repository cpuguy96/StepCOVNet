from __future__ import annotations

import unittest

from stepcovnet.stage2 import config, config_dataset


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

    def test_slice_properties_all_enabled_and_all_disabled(self) -> None:
        with self.assertRaisesRegex(ValueError, "mirror_modes"):
            config_dataset.SelectionDatasetConfig(
                training_index_path="idx.json", mirror_modes=()
            )
        all_on = config_dataset.SelectionDatasetConfig(
            training_index_path="idx.json",
            use_beat_phase=True,
            use_hold_state_input=True,
            use_panel_recency_input=True,
            use_difficulty_input=True,
            use_density_input=True,
            use_mert_accent_input=True,
            use_motif_input=True,
            use_foot_stance_input=True,
            use_sustain_to_next_input=True,
            use_future_rhythm_lookahead=True,
        )
        for prop in (
            "panel_recency_slice",
            "mert_accent_slice",
            "motif_slice",
            "foot_stance_slice",
            "sustain_to_next_slice",
            "future_rhythm_lookahead_slice",
        ):
            self.assertIsNotNone(getattr(all_on, prop), prop)
        all_off = config_dataset.SelectionDatasetConfig(
            training_index_path="idx.json",
            use_beat_phase=False,
            use_hold_state_input=False,
            use_panel_recency_input=False,
            use_difficulty_input=False,
            use_density_input=False,
            use_mert_accent_input=False,
            use_motif_input=False,
            use_foot_stance_input=False,
            use_sustain_to_next_input=False,
            use_future_rhythm_lookahead=False,
        )
        self.assertIsNone(all_off.panel_recency_slice)
        self.assertIsNone(all_off.mert_accent_slice)
        self.assertIsNone(all_off.motif_slice)
        self.assertIsNone(all_off.foot_stance_slice)
        self.assertIsNone(all_off.sustain_to_next_slice)
        self.assertIsNone(all_off.future_rhythm_lookahead_slice)
        # Single-flag slices exercise all intermediate False branches.
        only_last = config_dataset.SelectionDatasetConfig(
            training_index_path="idx.json",
            use_beat_phase=False,
            use_hold_state_input=False,
            use_panel_recency_input=False,
            use_difficulty_input=False,
            use_density_input=False,
            use_mert_accent_input=False,
            use_motif_input=False,
            use_foot_stance_input=False,
            use_sustain_to_next_input=False,
            use_future_rhythm_lookahead=True,
        )
        self.assertEqual(only_last.future_rhythm_lookahead_slice[0], 2)  # type: ignore[index]
        only_s2n = config_dataset.SelectionDatasetConfig(
            training_index_path="idx.json",
            use_beat_phase=False,
            use_hold_state_input=False,
            use_panel_recency_input=False,
            use_difficulty_input=False,
            use_density_input=False,
            use_mert_accent_input=False,
            use_motif_input=False,
            use_foot_stance_input=False,
            use_sustain_to_next_input=True,
        )
        self.assertEqual(only_s2n.sustain_to_next_slice[0], 2)  # type: ignore[index]
        only_rec = config_dataset.SelectionDatasetConfig(
            training_index_path="idx.json",
            use_beat_phase=False,
            use_hold_state_input=False,
            use_panel_recency_input=True,
        )
        self.assertEqual(only_rec.panel_recency_slice[0], 2)  # type: ignore[index]
        only_acc = config_dataset.SelectionDatasetConfig(
            training_index_path="idx.json",
            use_beat_phase=False,
            use_hold_state_input=False,
            use_panel_recency_input=False,
            use_difficulty_input=False,
            use_density_input=False,
            use_mert_accent_input=True,
        )
        self.assertEqual(only_acc.mert_accent_slice[0], 2)  # type: ignore[index]
