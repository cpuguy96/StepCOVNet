from __future__ import annotations

import pathlib
import tempfile
import unittest

import pytest
import torch

from stepcovnet.stage2 import config, constants
from stepcovnet.stage2.models import factory


@pytest.mark.parametrize(
    ("model_type", "expected_attn"),
    [
        (constants.MODEL_TYPE_DDC, False),
        (constants.MODEL_TYPE_DDCL, False),
        (constants.MODEL_TYPE_K4_DDCL, False),
        (constants.MODEL_TYPE_ITGPT, True),
        (constants.MODEL_TYPE_K4_ITGPT, True),
        (constants.MODEL_TYPE_GLA, True),
        (constants.MODEL_TYPE_K4_GLA, True),
        (constants.MODEL_TYPE_K4_DELTANET, True),
    ],
)
def test_build_selection_model_variants_and_is_attention_seq_model(
    model_type: str, expected_attn: bool
) -> None:
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path="idx.json",
        audio_feature_type="none",
        context_len=8,
        use_hold_state_input=True,
        use_panel_recency_input=True,
        use_motif_input=True,
        motif_version=3,
        motif_top_k=3,
        use_foot_stance_input=True,
    )
    mc_cfg = config.SelectionModelConfig(
        model_type=model_type,
        d_model=16,
        n_heads=2,
        n_layers=2,
        n_audio_layers=1,
        n_pre_cross_layers=1,
        n_cross_layers=1,
        n_post_cross_layers=1,
        lstm_units=16,
        lstm_layers=1,
        fc_dims=(16, 16),
        cnn_hidden=8,
        gla_chunk_size=4,
        gla_local_window=4,
        gla_local_every=2,
        ddcl_attn_layers=1,
        ddcl_attn_heads=2,
        use_rvq=False,
        motif_v3_dim=8,
        use_motif_v3_attention=True,
    )
    exp = config.SelectionExperimentConfig(
        dataset=ds_cfg, model=mc_cfg, run=config.SelectionRunConfig()
    )
    mdl = factory.build_selection_model(exp)
    assert factory.is_attention_seq_model(mdl) is expected_attn


class SelectionModelsFactoryCheckpointTest(unittest.TestCase):
    def test_build_validation_errors_and_checkpoint_roundtrip(self) -> None:
        bad_v3 = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type="none",
                use_motif_input=False,
            ),
            model=config.SelectionModelConfig(use_motif_v3_attention=True),
            run=config.SelectionRunConfig(),
        )
        with self.assertRaises(ValueError):
            factory.build_selection_model(bad_v3)

        with self.assertRaises(ValueError):
            config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path="idx.json", audio_feature_type="mel"
                ),
                model=config.SelectionModelConfig(
                    model_type="ddc_lstm", use_ddc_step_mert=True
                ),
                run=config.SelectionRunConfig(),
            )

        bad_mert_exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json", audio_feature_type="none"
            ),
            model=config.SelectionModelConfig(model_type="ddc_lstm"),
            run=config.SelectionRunConfig(),
        )
        bad_mert_exp.model.use_ddc_step_mert = True
        with self.assertRaises(ValueError):
            factory.build_selection_model(bad_mert_exp)

        bad_type_exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json", audio_feature_type="none"
            ),
            model=config.SelectionModelConfig(model_type="ddc_lstm"),
            run=config.SelectionRunConfig(),
        )
        bad_type_exp.model.model_type = "unknown_arch"
        with self.assertRaises(ValueError):
            factory.build_selection_model(bad_type_exp)

        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json", audio_feature_type="none"
            ),
            model=config.SelectionModelConfig(
                model_type="ddc_lstm", lstm_units=16, lstm_layers=1
            ),
            run=config.SelectionRunConfig(),
        )
        mdl = factory.build_selection_model(exp)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = pathlib.Path(tmp) / "model.pt"
            factory.save_selection_checkpoint(mdl, exp, ckpt, extra={"epoch": 3})
            self.assertTrue(factory.is_selection_checkpoint(ckpt))
            loaded, loaded_exp, extra = factory.load_selection_checkpoint(
                ckpt, device="cpu"
            )
            self.assertEqual(loaded_exp.as_dict(), exp.as_dict())
            self.assertEqual(extra["epoch"], 3)
            for p_a, p_b in zip(mdl.parameters(), loaded.parameters(), strict=True):
                torch.testing.assert_close(p_a, p_b)

            other = pathlib.Path(tmp) / "other.pt"
            torch.save({"format": "other"}, other)
            self.assertFalse(factory.is_selection_checkpoint(other))
            self.assertFalse(
                factory.is_selection_checkpoint(pathlib.Path(tmp) / "missing.pt")
            )
            with self.assertRaises(ValueError):
                factory.load_selection_checkpoint(other)

            ckpt_no_extra = pathlib.Path(tmp) / "model_no_extra.pt"
            factory.save_selection_checkpoint(mdl, exp, ckpt_no_extra, extra=None)
            _, _, extra_empty = factory.load_selection_checkpoint(
                ckpt_no_extra, device="cpu"
            )
            self.assertEqual(extra_empty, {})

    def test_atomic_torch_save_cleans_tmp_on_failure(self) -> None:
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            dst = root / "nested" / "ckpt.pt"
            factory.atomic_torch_save({"k": 1}, dst)
            self.assertEqual(torch.load(dst, weights_only=True), {"k": 1})
            self.assertEqual(list(dst.parent.glob("*.tmp")), [])

            with (
                mock.patch.object(
                    pathlib.Path,
                    "replace",
                    side_effect=OSError("disk full"),
                    autospec=True,
                ),
                self.assertRaisesRegex(OSError, "disk full"),
            ):
                factory.atomic_torch_save({"k": 2}, dst)
            # Original intact and temp file removed cleanly.
            self.assertEqual(torch.load(dst, weights_only=True), {"k": 1})
            self.assertEqual(list(dst.parent.glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
