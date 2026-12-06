"""Mirrored fast unit tests for ``stepcovnet.itgpt.loss_weights``."""

from __future__ import annotations

import unittest

import torch

from stepcovnet.itgpt import constants, loss_weights, losses


class LossWeightsModuleTest(unittest.TestCase):
    def test_public_all_and_facade_reexports(self) -> None:
        self.assertTrue(all(not sym.startswith("_") for sym in loss_weights.__all__))
        for sym in loss_weights.__all__:
            self.assertTrue(hasattr(loss_weights, sym), msg=sym)
            self.assertTrue(hasattr(losses, sym), msg=sym)

    def test_precision_weight_builders_and_calibrated_losses(self) -> None:
        ref = torch.zeros((2, 3, constants.N_SLOTS), dtype=torch.bfloat16)
        self.assertEqual(loss_weights.as_fp32(ref).dtype, torch.float32)
        grid_w = loss_weights.grid_importance_weights()
        self.assertEqual(grid_w.shape, (constants.N_SLOTS,))
        w3d = loss_weights.as_3d_slot_weights(grid_w, ref)
        self.assertEqual(w3d.shape, (1, 1, constants.N_SLOTS))
        self.assertEqual(w3d.dtype, torch.float32)

        sub_w = loss_weights.subdivision_pos_weights(
            bce_pos_weight=2.0,
            quarter_pos_weight=1.5,
            off16_pos_weight=2.5,
            triplet24_pos_weight=3.0,
        )
        self.assertAlmostEqual(float(sub_w[0].item()), 3.0, places=5)
        self.assertAlmostEqual(float(sub_w[12].item()), 5.0, places=5)
        self.assertAlmostEqual(float(sub_w[8].item()), 6.0, places=5)

        logits = torch.zeros((2, 3, constants.N_SLOTS), dtype=torch.float32)
        targets = torch.zeros_like(logits)
        targets[:, 0, 0] = 1.0
        mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
        bce = loss_weights.bce_with_logits_elem(logits, targets, pos_weight=w3d)
        self.assertEqual(bce.shape, logits.shape)

        probs = torch.sigmoid(logits)
        self.assertGreaterEqual(
            float(loss_weights.compute_soft_ece_loss(probs, targets, mask).item()), 0.0
        )
        self.assertGreaterEqual(
            float(
                loss_weights.compute_kd_bernoulli_loss(
                    logits, torch.full_like(probs, 0.25), mask
                ).item()
            ),
            0.0,
        )
        self.assertGreaterEqual(
            float(
                loss_weights.compute_beat_aux_loss(
                    torch.zeros((2, 3)), torch.zeros((2, 3)), targets, mask
                ).item()
            ),
            0.0,
        )
