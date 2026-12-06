"""Public-API tests for stepcovnet.itgpt.trainers.augmentation."""

from __future__ import annotations

import random
import unittest

import torch

from stepcovnet.itgpt.trainers import augmentation


class AugmentationTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in augmentation.__all__))
        for sym in augmentation.__all__:
            self.assertTrue(hasattr(augmentation, sym), sym)

    def test_silence_negative_aug_and_draft_probs(self) -> None:
        inputs = {"audio": torch.ones((2, 8, 4), dtype=torch.float32)}
        slots = torch.ones((2, 8, 48), dtype=torch.float32)
        hold_slots = torch.ones((2, 8, 48), dtype=torch.float32)
        mask = torch.ones((2, 8), dtype=torch.float32)
        rng = random.Random(42)

        upd, new_slots, new_hold = augmentation.apply_silence_negative_aug_with_holds(
            inputs, slots, hold_slots, mask, rng, 1.0
        )
        assert new_hold is not None
        self.assertLess(
            float(upd["audio"].sum().item()), float(inputs["audio"].sum().item())
        )
        self.assertLess(float(new_slots.sum().item()), float(slots.sum().item()))
        self.assertLess(float(new_hold.sum().item()), float(hold_slots.sum().item()))

        upd2, new_slots2 = augmentation.apply_silence_negative_aug(
            inputs, slots, mask, random.Random(42), 0.0
        )
        self.assertIs(upd2, inputs)
        self.assertIs(new_slots2, slots)

        draft, remasked = augmentation.build_self_cond_draft_probs(
            torch.zeros((2, 8, 48), dtype=torch.float32),
            {"audio": torch.zeros((2, 8, 4), dtype=torch.float32)},
            dropout_p=0.0,
            mask_top_ratio=0.5,
        )
        self.assertEqual(draft.shape, (2, 8, 48))
        self.assertIsNotNone(remasked)
