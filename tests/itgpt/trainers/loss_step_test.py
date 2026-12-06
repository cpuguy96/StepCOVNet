"""Public-API tests for stepcovnet.itgpt.trainers.loss_step."""

from __future__ import annotations

import unittest

import torch

from stepcovnet.itgpt import config, models
from stepcovnet.itgpt.trainers import loss_step, model_builder


class LossStepTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in loss_step.__all__))
        for sym in loss_step.__all__:
            self.assertTrue(hasattr(loss_step, sym), sym)

    def test_loss_flags_and_step_callables(self) -> None:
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
                beat_aux_head=True,
            ),
            run=config.ItgptRunConfig(epoch=1, beat_aux_loss_weight=0.1),
        )
        flags = loss_step.compute_loss_flags(exp)
        self.assertTrue(flags.use_beat_aux)
        self.assertTrue(flags.use_aux_forward)

        mdl = model_builder.build_model(exp, feature_dim=16)
        crit = models.ItgptPlacementLoss()
        bufs = loss_step.build_criterion_buffers(crit, mdl)
        callables = loss_step.build_step_callables(
            mdl,
            crit,
            flags,
            target_device=torch.device("cpu"),
            eval_model=mdl,
            forward_logits_fn=mdl.forward_logits,
            forward_aux_fn=mdl.forward_with_aux,
            forward_hold_fn=None,
            buffers=bufs,
        )
        logits = torch.zeros((2, 4, 48), dtype=torch.float32)
        slots = torch.zeros((2, 4, 48), dtype=torch.float32)
        mask = torch.ones((2, 4), dtype=torch.float32)
        loss = callables.loss_from_outputs_fn(logits, None, slots, mask, None)
        self.assertEqual(loss.ndim, 0)
