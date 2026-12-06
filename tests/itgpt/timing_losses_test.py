"""Mirrored fast unit tests for ``stepcovnet.itgpt.timing_losses``."""

from __future__ import annotations

import unittest

import torch

from stepcovnet.itgpt import constants, losses, timing_losses


class TimingLossesModuleTest(unittest.TestCase):
    def test_public_all_and_facade_reexports(self) -> None:
        self.assertTrue(all(not sym.startswith("_") for sym in timing_losses.__all__))
        for sym in timing_losses.__all__:
            self.assertTrue(hasattr(timing_losses, sym), msg=sym)
            self.assertTrue(hasattr(losses, sym), msg=sym)

    def test_blur_dice_emd_and_peak_sharpness_losses(self) -> None:
        flat = torch.zeros((2, 96), dtype=torch.float32)
        flat[:, 12] = 1.0
        b1 = timing_losses.blur_1d_sigma1(flat)
        b2 = timing_losses.blur_1d_sigma2(flat)
        self.assertEqual(b1.shape, flat.shape)
        self.assertEqual(b2.shape, flat.shape)
        self.assertAlmostEqual(
            float(timing_losses.soft_dice_1d(flat, flat).item()), 0.0, places=5
        )
        self.assertGreaterEqual(float(timing_losses.soft_dice_1d(b1, b1).item()), 0.0)

        logits = torch.zeros((2, 3, constants.N_SLOTS), dtype=torch.float32)
        targets = torch.zeros_like(logits)
        targets[0, 1, 12] = 1.0
        mask = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]])
        kd = timing_losses.compute_timing_kernel_dice_loss(logits, targets, mask)
        emd = timing_losses.compute_timing_emd_loss(logits, targets, mask)
        sharp = timing_losses.compute_timing_peak_sharpness_loss(logits, targets, mask)
        self.assertGreaterEqual(float(kd.item()), 0.0)
        self.assertGreaterEqual(float(emd.item()), 0.0)
        self.assertGreaterEqual(float(sharp.item()), 0.0)
