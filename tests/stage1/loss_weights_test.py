from __future__ import annotations

import unittest

import torch

from stepcovnet.stage1 import constants, loss_weights, losses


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

    def test_wave18_grid_and_swung16_pos_weights(self) -> None:
        base_grid = loss_weights.grid_importance_weights()
        none_grid = loss_weights.grid_importance_weights(
            grid_weight_24th=None, grid_weight_swung16=None
        )
        self.assertTrue(torch.equal(base_grid, none_grid))

        w18_grid = loss_weights.grid_importance_weights(
            grid_weight_24th=1.5, grid_weight_swung16=1.0
        )
        for idx in constants.INDICES_24TH:
            self.assertAlmostEqual(float(w18_grid[idx].item()), 1.5, places=6)
        for idx in constants.INDICES_SWUNG16:
            self.assertAlmostEqual(float(w18_grid[idx].item()), 1.0, places=6)
        for idx in constants.INDICES_16TH:
            self.assertAlmostEqual(
                float(w18_grid[idx].item()), constants.GRID_WEIGHT_16TH, places=6
            )

        with self.assertRaises(ValueError):
            loss_weights.grid_importance_weights(grid_weight_24th=0.0)
        with self.assertRaises(ValueError):
            loss_weights.grid_importance_weights(grid_weight_swung16=-0.5)

        base_pos = loss_weights.subdivision_pos_weights(bce_pos_weight=1.2)
        unit_sw = loss_weights.subdivision_pos_weights(
            bce_pos_weight=1.2, swung16_pos_weight=1.0
        )
        self.assertTrue(torch.equal(base_pos, unit_sw))
        sw_pos = loss_weights.subdivision_pos_weights(
            bce_pos_weight=1.2, swung16_pos_weight=5.0
        )
        for idx in constants.INDICES_SWUNG16:
            self.assertAlmostEqual(float(sw_pos[idx].item()), 6.0, places=5)
        self.assertAlmostEqual(float(sw_pos[12].item()), 1.2, places=5)

    def test_subdivision_confusion_neg_weights_half_beat_rules(self) -> None:
        targets = torch.zeros((1, 6, constants.N_SLOTS), dtype=torch.float32)
        # Beat 0: GT=16th in half-beat 0 (slot 12), GT=24th in half-beat 1 (slot 32).
        targets[0, 0, 12] = 1.0
        targets[0, 0, 32] = 1.0
        # Beat 1: GT=swung16 in half-beat 0 (slot 15), GT=16th+swung16 in half-beat 1 (36, 39).
        targets[0, 1, 15] = 1.0
        targets[0, 1, 36] = 1.0
        targets[0, 1, 39] = 1.0
        # Beat 2: GT=24th in half-beat 0 (slot 16), GT=swung16 in half-beat 1 (slot 39).
        targets[0, 2, 16] = 1.0
        targets[0, 2, 39] = 1.0
        # Beat 3: both 16th (12) and 24th (8) -> no confusion boost in half-beat 0.
        targets[0, 3, 12] = 1.0
        targets[0, 3, 8] = 1.0
        # Beat 4: quarter/8th only -> no confusion boost.
        targets[0, 4, 0] = 1.0
        targets[0, 4, 24] = 1.0

        ones = loss_weights.subdivision_confusion_neg_weights(targets, neg_weight=1.0)
        self.assertTrue(torch.all(ones == 1.0))

        w = loss_weights.subdivision_confusion_neg_weights(targets, neg_weight=2.5)
        # Beat 0 half-beat 0 (GT=16th): boost {8, 15, 16}.
        for idx in (8, 15, 16):
            self.assertAlmostEqual(float(w[0, 0, idx].item()), 2.5, places=6)
        self.assertAlmostEqual(float(w[0, 0, 12].item()), 1.0, places=6)
        # Beat 0 half-beat 1 (GT=24th at 32): boost {36, 39}.
        for idx in (36, 39):
            self.assertAlmostEqual(float(w[0, 0, idx].item()), 2.5, places=6)
        self.assertAlmostEqual(float(w[0, 0, 40].item()), 1.0, places=6)

        # Beat 1 half-beat 0 (GT=swung16 at 15): boost {12, 16}, not {8, 15}.
        for idx in (12, 16):
            self.assertAlmostEqual(float(w[0, 1, idx].item()), 2.5, places=6)
        for idx in (8, 15):
            self.assertAlmostEqual(float(w[0, 1, idx].item()), 1.0, places=6)
        # Beat 1 half-beat 1 (GT=16th at 36 + swung16 at 39): {32, 40} boosted, positive 39 stays 1.0.
        for idx in (32, 40):
            self.assertAlmostEqual(float(w[0, 1, idx].item()), 2.5, places=6)
        self.assertAlmostEqual(float(w[0, 1, 39].item()), 1.0, places=6)

        # Beat 2 half-beat 0 (GT=24th at 16): boost {12, 15}.
        for idx in (12, 15):
            self.assertAlmostEqual(float(w[0, 2, idx].item()), 2.5, places=6)
        # Beat 2 half-beat 1 (GT=swung16 at 39): boost {36, 40}.
        for idx in (36, 40):
            self.assertAlmostEqual(float(w[0, 2, idx].item()), 2.5, places=6)

        # Beats 3, 4, 5: all 1.0.
        self.assertTrue(torch.all(w[0, 3:, :] == 1.0))

        with self.assertRaises(ValueError):
            loss_weights.subdivision_confusion_neg_weights(targets, neg_weight=0.5)
        with self.assertRaises(ValueError):
            loss_weights.subdivision_confusion_neg_weights(
                torch.zeros((1, 2, 24)), neg_weight=2.0
            )

    def test_subdiv_grouped_dice_loss_and_kd_rare_fn_masking(self) -> None:
        probs = torch.full((1, 3, constants.N_SLOTS), 0.2, dtype=torch.float32)
        targets = torch.zeros_like(probs)
        mask = torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float32)

        # No active subdivision groups (even with padded positives) -> 0.0 safely.
        targets[0, 0, 0] = 1.0
        targets[0, 2, 15] = 1.0  # padded beat
        self.assertEqual(
            float(
                loss_weights.compute_subdiv_grouped_dice_loss(
                    probs, targets, mask
                ).item()
            ),
            0.0,
        )

        # Single active group (swung16 only) -> exact group Dice (no /3 dilution).
        targets_sw = targets.clone()
        targets_sw[0, 0, 15] = 1.0
        d_sw_only = float(
            loss_weights.compute_subdiv_grouped_dice_loss(
                probs, targets_sw, mask
            ).item()
        )
        # 4 slot observations on 2 valid beats for {15, 39}: sum(p)=0.8, sum(y)=1.0, inter=0.2
        expected_sw = 1.0 - (2.0 * 0.2 + 1.0) / (0.8 + 1.0 + 1.0)
        self.assertAlmostEqual(d_sw_only, expected_sw, places=6)

        # Two active groups (16th_off + swung16) -> mean of the 2 active groups.
        targets_2 = targets_sw.clone()
        targets_2[0, 1, 12] = 1.0
        d_two = float(
            loss_weights.compute_subdiv_grouped_dice_loss(probs, targets_2, mask).item()
        )
        self.assertAlmostEqual(d_two, expected_sw, places=6)

        # Rare-FN KD masking: neutral when disabled, selective when enabled.
        logits_a = torch.zeros(
            (1, 2, constants.N_SLOTS), dtype=torch.float32, requires_grad=True
        )
        logits_b = logits_a.detach().clone().requires_grad_(True)
        kd_targets = torch.zeros((1, 2, constants.N_SLOTS), dtype=torch.float32)
        kd_targets[0, 0, 15] = 1.0  # rare swung16 positive, teacher FN -> masked
        kd_targets[0, 0, 8] = 1.0  # rare 24th positive, teacher >= 0.35 -> NOT masked
        kd_targets[0, 0, 12] = 1.0  # 16th positive, teacher < 0.35 -> NOT masked
        t_probs = torch.full((1, 2, constants.N_SLOTS), 0.10, dtype=torch.float32)
        t_probs[0, 0, 8] = 0.40
        t_probs[0, 0, 15] = 0.10
        t_probs[0, 0, 12] = 0.10
        kd_mask = torch.ones((1, 2), dtype=torch.float32)

        kl_off = loss_weights.compute_kd_bernoulli_loss(
            logits_a, t_probs, kd_mask, targets=kd_targets, mask_rare_fn_slots=False
        )
        kl_off_no_t = loss_weights.compute_kd_bernoulli_loss(
            logits_a.detach(), t_probs, kd_mask
        )
        self.assertEqual(float((kl_off - kl_off_no_t).abs().item()), 0.0)

        kl_on = loss_weights.compute_kd_bernoulli_loss(
            logits_b, t_probs, kd_mask, targets=kd_targets, mask_rare_fn_slots=True
        )
        self.assertLess(float(kl_on.item()), float(kl_off.item()))
        kl_off.backward()
        kl_on.backward()
        assert logits_a.grad is not None and logits_b.grad is not None
        # Masked rare-FN slot 15 has exact zero KD gradient.
        self.assertEqual(float(logits_b.grad[0, 0, 15].item()), 0.0)
        # Unmasked slots (negatives, 16th slot 12, teacher-TP 24th slot 8) have bit-identical grads.
        logits_b_grad_check = logits_b.grad.clone()
        logits_b_grad_check[0, 0, 15] = logits_a.grad[0, 0, 15]
        self.assertTrue(torch.equal(logits_a.grad, logits_b_grad_check))

        with self.assertRaises(ValueError):
            loss_weights.compute_kd_bernoulli_loss(
                logits_a.detach(), t_probs, kd_mask, mask_rare_fn_slots=True
            )
        with self.assertRaises(ValueError):
            loss_weights.compute_kd_bernoulli_loss(
                logits_a.detach(),
                t_probs,
                kd_mask,
                targets=kd_targets,
                mask_rare_fn_slots=True,
                rare_fn_threshold=1.2,
            )

    def test_loss_weights_edge_branches(self) -> None:
        # match_fp32_device copy path (dtype mismatch)
        bf = torch.zeros(4, dtype=torch.bfloat16)
        ref = torch.zeros(4, dtype=torch.float32)
        self.assertEqual(loss_weights.match_fp32_device(bf, ref).dtype, torch.float32)

        # Short n_slots covers idx < n_slots False branches
        w_short = loss_weights.grid_importance_weights(n_slots=1)
        self.assertEqual(w_short.shape, (1,))
        sw_short = loss_weights.subdivision_pos_weights(
            n_slots=1,
            quarter_pos_weight=2.0,
            off16_pos_weight=2.0,
            triplet24_pos_weight=2.0,
            subdiv_32nd_pos_weight=2.0,
            swung16_pos_weight=2.0,
        )
        self.assertEqual(sw_short.shape, (1,))

        # KD rare-fn with n_slots=1 and chart_kd_scale
        kd = loss_weights.compute_kd_bernoulli_loss(
            torch.zeros(1, 2, 1),
            torch.full((1, 2, 1), 0.5),
            torch.ones(1, 2),
            targets=torch.zeros(1, 2, 1),
            mask_rare_fn_slots=True,
            chart_kd_scale=torch.tensor([2.0]),
        )
        self.assertTrue(torch.isfinite(kd))

        # compute_soft_ece_loss empty/negative error or validation if any
        with self.assertRaises(ValueError):
            loss_weights.compute_soft_ece_loss(
                torch.zeros(1, 2, 48),
                torch.zeros(1, 2, 48),
                torch.ones(1, 2),
                min_prob=0.9,
                max_prob=0.1,
            )
        with self.assertRaises(ValueError):
            loss_weights.smooth_l1(torch.zeros(2), torch.zeros(2), beta=0.0)
