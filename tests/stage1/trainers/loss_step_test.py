from __future__ import annotations

import unittest

import torch

from stepcovnet.stage1 import config
from stepcovnet.stage1.models.baselines import itgpt as models
from stepcovnet.stage1.trainers import loss_step, model_builder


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

    def test_kd_mask_rare_fn_slots_propagation_in_loss_step(self) -> None:
        def _build_exp(mask_rare: bool) -> config.ItgptExperimentConfig:
            return config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path="dummy.json", max_beats=64
                ),
                model=config.ItgptModelConfig(
                    model_arch="itgpt",
                    d_model=16,
                    n_heads=2,
                    n_enc_layers=1,
                    cnn_hidden=4,
                ),
                run=config.ItgptRunConfig(
                    epoch=1,
                    kd_loss_weight=0.5,
                    kd_temperature=1.5,
                    kd_mask_rare_fn_slots=mask_rare,
                    kd_mask_rare_fn_threshold=0.35,
                ),
            )

        exp_off = _build_exp(False)
        exp_on = _build_exp(True)
        flags_off = loss_step.compute_loss_flags(exp_off)
        flags_on = loss_step.compute_loss_flags(exp_on)
        self.assertFalse(flags_off.kd_mask_rare_fn_slots)
        self.assertTrue(flags_on.kd_mask_rare_fn_slots)
        self.assertAlmostEqual(flags_on.kd_mask_rare_fn_threshold, 0.35)

        mdl = model_builder.build_model(exp_on)
        crit = models.ItgptPlacementLoss()
        bufs = loss_step.build_criterion_buffers(crit, mdl)
        call_off = loss_step.build_step_callables(
            mdl,
            crit,
            flags_off,
            target_device=torch.device("cpu"),
            eval_model=mdl,
            forward_logits_fn=mdl.forward_logits,
            forward_aux_fn=mdl.forward_with_aux,
            forward_hold_fn=None,
            buffers=bufs,
        )
        call_on = loss_step.build_step_callables(
            mdl,
            crit,
            flags_on,
            target_device=torch.device("cpu"),
            eval_model=mdl,
            forward_logits_fn=mdl.forward_logits,
            forward_aux_fn=mdl.forward_with_aux,
            forward_hold_fn=None,
            buffers=bufs,
        )

        logits = torch.zeros((1, 2, 48), dtype=torch.float32)
        slots = torch.zeros((1, 2, 48), dtype=torch.float32)
        slots[0, 0, 15] = 1.0  # rare swung-16th GT positive
        mask = torch.ones((1, 2), dtype=torch.float32)
        teacher_probs = torch.full((1, 2, 48), 0.10, dtype=torch.float32)
        loss_off = call_off.loss_from_outputs_fn(
            logits, None, slots, mask, None, teacher_probs, mask
        )
        loss_on = call_on.loss_from_outputs_fn(
            logits, None, slots, mask, None, teacher_probs, mask
        )
        self.assertLess(float(loss_on.item()), float(loss_off.item()))
