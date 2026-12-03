"""Unit tests for shared _BaseSeqSelectionModel forward delegation."""

from __future__ import annotations

import dataclasses
import unittest

import torch

from stepcovnet.selection import config, constants, gla_model, models


class SeqBaseForwardTest(unittest.TestCase):
    """Verify ITGPT and GLA selection models share _BaseSeqSelectionModel.forward."""

    def test_itgpt_and_gla_share_base_forward_and_delegate_layers(self) -> None:
        """Check inheritance, forward outputs, and abstract _run_seq_layers hook."""
        ds_cfg = config.SelectionDatasetConfig(
            training_index_path="unused.json",
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            audio_radius=2,
            context_len=8,
            mirror_augment=False,
        )
        base_mc = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_ITGPT,
            d_model=32,
            n_heads=4,
            n_layers=2,
            n_audio_layers=1,
            n_pre_cross_layers=1,
            n_cross_layers=1,
            n_post_cross_layers=1,
            mert_dim=16,
            use_rvq=False,
            use_mert_attack_sustain=True,
            use_aligned_audio_fusion=True,
            use_factored_step_input=True,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            prophetnet_horizons=2,
        )
        gla_mc = dataclasses.replace(base_mc, model_type=constants.MODEL_TYPE_GLA)

        itgpt_model = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg, model=base_mc, run=config.SelectionRunConfig()
            )
        ).eval()
        gla_model_inst = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg, model=gla_mc, run=config.SelectionRunConfig()
            )
        ).eval()

        self.assertIsInstance(itgpt_model, models.ItgptSelectionModel)
        self.assertIsInstance(gla_model_inst, gla_model.GlaHybridSelectionModel)
        self.assertIsInstance(itgpt_model, models._BaseSeqSelectionModel)
        self.assertIsInstance(gla_model_inst, models._BaseSeqSelectionModel)
        self.assertIs(
            models.ItgptSelectionModel.forward,
            models._BaseSeqSelectionModel.forward,
        )
        self.assertIs(
            gla_model.GlaHybridSelectionModel.forward,
            models._BaseSeqSelectionModel.forward,
        )
        self.assertIsNot(
            models.ItgptSelectionModel._run_seq_layers,
            gla_model.GlaHybridSelectionModel._run_seq_layers,
        )

        torch.manual_seed(0)
        batch_size, seq_len = 2, 8
        prev_tokens = torch.randint(0, constants.N_ARROW_CLASSES, (batch_size, seq_len))
        prev_tokens[:, 0] = constants.START_TOKEN_ID
        aux = torch.randn(batch_size, seq_len, ds_cfg.aux_dim)
        step_audio = torch.randn(batch_size, seq_len, 2, 16)
        valid_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)

        for mdl in (itgpt_model, gla_model_inst):
            with torch.no_grad():
                out = mdl(
                    prev_tokens,
                    aux,
                    step_audio=step_audio,
                    valid_mask=valid_mask,
                    return_future=True,
                )
            self.assertEqual(
                tuple(out["logits"].shape),
                (batch_size, seq_len, constants.N_ARROW_CLASSES),
            )
            self.assertEqual(len(out["future_logits"]), 1)
            self.assertEqual(
                tuple(out["future_logits"][0].shape),
                (batch_size, seq_len, constants.N_ARROW_CLASSES),
            )
            self.assertEqual(tuple(out["vq_loss"].shape), ())

        base_only = models._BaseSeqSelectionModel()
        with self.assertRaises(NotImplementedError):
            base_only._run_seq_layers(
                torch.zeros(1, 2, 32),
                seq_len=2,
                step_aux_emb=torch.zeros(1, 2, 16),
                aux=torch.zeros(1, 2, ds_cfg.aux_dim),
                audio_ctx=None,
                biaudio_ctx=None,
                valid_mask=None,
                audio_valid_mask=None,
                rdrop_dedup_audio=False,
            )


if __name__ == "__main__":
    unittest.main()
