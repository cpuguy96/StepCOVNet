from __future__ import annotations

import types
import unittest
from unittest import mock

import numpy as np
import torch
from torch.nn import functional as nn_func

from stepcovnet.stage1 import constants, losses


class ItgptCalibratedLossesTest(unittest.TestCase):
    def test_chart_density_and_beat_count_losses_mask_safe(self) -> None:
        probs = torch.zeros((2, 6, constants.N_SLOTS), dtype=torch.float32)
        targets = torch.zeros((2, 6, constants.N_SLOTS), dtype=torch.float32)
        mask = torch.tensor(
            [[1.0, 1.0, 1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]],
            dtype=torch.float32,
        )
        probs[0, 0, 0] = 1.0
        targets[0, 0, 0] = 1.0
        probs[1, 1, 24] = 1.0
        targets[1, 1, 24] = 1.0
        # Arbitrary predictions on padded beats must be ignored.
        probs[0, 4:, :] = 0.9
        probs[1, 3:, :] = 0.8

        dens_zero = losses.compute_chart_density_loss(probs, targets, mask)
        cnt_zero = losses.compute_beat_count_loss(probs, targets, mask)
        self.assertAlmostEqual(float(dens_zero.item()), 0.0, places=6)
        self.assertAlmostEqual(float(cnt_zero.item()), 0.0, places=6)

        logits = torch.full(
            (2, 6, constants.N_SLOTS), -3.0, dtype=torch.float32, requires_grad=True
        )
        loss_fn = losses.ItgptPlacementLoss(
            chart_density_loss_weight=0.5,
            beat_count_loss_weight=0.25,
        )
        total = loss_fn(logits, targets, mask)
        self.assertGreater(float(total.item()), 0.0)
        total.backward()
        assert logits.grad is not None
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(float(logits.grad[0, 3:].abs().sum().item()), 0.0)
        self.assertEqual(float(logits.grad[1, 2:].abs().sum().item()), 0.0)

    def test_soft_ece_loss_calibration_and_empty_mask_safety(self) -> None:
        targets = torch.zeros((1, 8, constants.N_SLOTS), dtype=torch.float32)
        mask = torch.ones((1, 8), dtype=torch.float32)
        mask[0, 6:] = 0.0

        # No active slots -> exact 0.0 without NaNs.
        quiet_probs = torch.full((1, 8, constants.N_SLOTS), 0.01, dtype=torch.float32)
        quiet_ece = losses.compute_soft_ece_loss(quiet_probs, targets, mask)
        self.assertAlmostEqual(float(quiet_ece.item()), 0.0, places=6)

        # Overconfident predictions vs empirical accuracy incur higher Soft-ECE.
        targets[0, :3, 0] = 1.0  # empirical accuracy on slot 0 across 6 beats = 0.5
        cal_probs = torch.full((1, 8, constants.N_SLOTS), 0.01, dtype=torch.float32)
        cal_probs[0, :6, 0] = 0.50
        over_probs = torch.full((1, 8, constants.N_SLOTS), 0.01, dtype=torch.float32)
        over_probs[0, :6, 0] = 0.85
        over_probs[0, 6:, 0] = 0.99  # padded beats ignored

        ece_cal = float(losses.compute_soft_ece_loss(cal_probs, targets, mask).item())
        ece_over = float(losses.compute_soft_ece_loss(over_probs, targets, mask).item())
        self.assertGreater(ece_over, ece_cal)

        logits = torch.zeros(
            (1, 8, constants.N_SLOTS), dtype=torch.float32, requires_grad=True
        )
        loss_fn = losses.ItgptPlacementLoss(soft_ece_loss_weight=0.2)
        val = loss_fn(logits, targets, mask)
        val.backward()
        assert logits.grad is not None
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(float(logits.grad[0, 6:].abs().sum().item()), 0.0)

    def test_soft_ece_range_filtering_focuses_midrange_and_preserves_legacy_parity(
        self,
    ) -> None:
        torch.manual_seed(13)
        logits_leg = (torch.randn(2, 6, constants.N_SLOTS) * 1.4).requires_grad_(True)
        logits_new = logits_leg.detach().clone().requires_grad_(True)
        targets = (torch.rand(2, 6, constants.N_SLOTS) > 0.85).float()
        mask = torch.ones((2, 6), dtype=torch.float32)
        mask[:, 4:] = 0.0

        # Default min_prob=0.0, max_prob=1.0 is bit-identical to legacy behavior.
        ece_leg = losses.compute_soft_ece_loss(torch.sigmoid(logits_leg), targets, mask)
        ece_new = losses.compute_soft_ece_loss(
            torch.sigmoid(logits_new), targets, mask, min_prob=0.0, max_prob=1.0
        )
        self.assertEqual(float((ece_leg - ece_new).abs().item()), 0.0)
        ece_leg.backward()
        ece_new.backward()
        assert logits_leg.grad is not None and logits_new.grad is not None
        self.assertEqual(
            float((logits_leg.grad - logits_new.grad).abs().max().item()), 0.0
        )

        crit_leg = losses.ItgptPlacementLoss(soft_ece_loss_weight=0.2)
        crit_def = losses.ItgptPlacementLoss(
            soft_ece_loss_weight=0.2, soft_ece_min_prob=0.0, soft_ece_max_prob=1.0
        )
        self.assertEqual(
            float(
                (
                    crit_leg(logits_leg.detach(), targets, mask)
                    - crit_def(logits_new.detach(), targets, mask)
                )
                .abs()
                .item()
            ),
            0.0,
        )

        # Mid-range [0.15, 0.85] ignores well-calibrated [0.05, 0.15) & >0.85 mass
        # and focuses on miscalibrated decision-boundary slots (0.50 with y=0).
        probs_swamp = torch.full(
            (1, 4, constants.N_SLOTS), 0.01, dtype=torch.float32, requires_grad=True
        )
        y_swamp = torch.zeros((1, 4, constants.N_SLOTS), dtype=torch.float32)
        m_swamp = torch.ones((1, 4), dtype=torch.float32)
        with torch.no_grad():
            # Many well-calibrated low-prob slots (p=0.08, y=0 on most, y=1 on 8%).
            probs_swamp[0, :3, :40] = 0.08
            y_swamp[0, 0, :9] = 1.0  # ~9/120 = 0.075 empirical accuracy
            # High-prob calibrated positive slots (p=0.95, y=1).
            probs_swamp[0, 3, :10] = 0.95
            y_swamp[0, 3, :10] = 1.0
            # Badly overconfident mid-range slots (p=0.50, y=0).
            probs_swamp[0, 3, 10:14] = 0.50
            y_swamp[0, 3, 10:14] = 0.0

        ece_full = losses.compute_soft_ece_loss(
            probs_swamp, y_swamp, m_swamp, min_prob=0.0, max_prob=1.0
        )
        ece_mid = losses.compute_soft_ece_loss(
            probs_swamp, y_swamp, m_swamp, min_prob=0.15, max_prob=0.85
        )
        # Focused loss is much stronger instead of being diluted by low/high-prob bins.
        self.assertGreater(float(ece_mid.item()), float(ece_full.item()) * 3.0)

        # Out-of-range samples (<0.15 or >0.85) get exact 0 gradient under [0.15, 0.85].
        ece_mid.backward()
        assert probs_swamp.grad is not None
        self.assertEqual(float(probs_swamp.grad[0, :3, :40].abs().max().item()), 0.0)
        self.assertEqual(float(probs_swamp.grad[0, 3, :10].abs().max().item()), 0.0)
        self.assertGreater(float(probs_swamp.grad[0, 3, 10:14].abs().min().item()), 0.0)

        # Empty in-range sample set returns exact 0.0 with no NaNs.
        no_mid = torch.full((1, 2, constants.N_SLOTS), 0.08, dtype=torch.float32)
        ece_empty_mid = losses.compute_soft_ece_loss(
            no_mid,
            torch.zeros_like(no_mid),
            torch.ones((1, 2)),
            min_prob=0.15,
            max_prob=0.85,
        )
        self.assertEqual(float(ece_empty_mid.item()), 0.0)

        # Explicit bin_centers outside [min_prob, max_prob] are masked out cleanly.
        custom_bins = torch.tensor([0.05, 0.50, 0.95], dtype=torch.float32)
        ece_custom = losses.compute_soft_ece_loss(
            probs_swamp.detach(),
            y_swamp,
            m_swamp,
            bin_centers=custom_bins,
            min_prob=0.15,
            max_prob=0.85,
        )
        self.assertGreater(float(ece_custom.item()), 0.40)

    def test_positive_only_smoothing_keeps_negatives_at_zero(self) -> None:
        zeros = torch.zeros((1, 2, constants.N_SLOTS), dtype=torch.float32)
        mask = torch.ones((1, 2), dtype=torch.float32)
        very_neg = torch.full((1, 2, constants.N_SLOTS), -12.0, dtype=torch.float32)
        mod_neg = torch.full((1, 2, constants.N_SLOTS), -3.0, dtype=torch.float32)

        sym_fn = losses.ItgptPlacementLoss(
            label_smoothing=0.05, positive_only_smoothing=False
        )
        pos_only_fn = losses.ItgptPlacementLoss(
            label_smoothing=0.05, positive_only_smoothing=True
        )
        # Symmetric smoothing pulls y=0 to 0.025, penalizing confident negatives.
        self.assertGreater(
            float(sym_fn(very_neg, zeros, mask).item()),
            float(sym_fn(mod_neg, zeros, mask).item()),
        )
        # Positive-only smoothing keeps y=0 at 0.0, rewarding confident negatives.
        self.assertLess(
            float(pos_only_fn(very_neg, zeros, mask).item()),
            float(pos_only_fn(mod_neg, zeros, mask).item()),
        )

        # Positives are still smoothed to (1 - eps), penalizing extreme overconfidence.
        ones = torch.zeros((1, 2, constants.N_SLOTS), dtype=torch.float32)
        ones[0, 0, 0] = 1.0
        cal_logits = torch.full((1, 2, constants.N_SLOTS), -10.0, dtype=torch.float32)
        cal_logits[0, 0, 0] = 3.0
        over_logits = cal_logits.clone()
        over_logits[0, 0, 0] = 20.0
        self.assertGreater(
            float(pos_only_fn(over_logits, ones, mask).item()),
            float(pos_only_fn(cal_logits, ones, mask).item()),
        )

    def test_subdivision_pos_weights(self) -> None:
        w = losses.subdivision_pos_weights(
            bce_pos_weight=1.1,
            quarter_pos_weight=0.95,
            off16_pos_weight=1.20,
            triplet24_pos_weight=1.40,
        )
        self.assertAlmostEqual(float(w[0].item()), 1.1 * 0.95, places=5)
        self.assertAlmostEqual(float(w[24].item()), 1.1, places=5)
        self.assertAlmostEqual(float(w[12].item()), 1.1 * 1.20, places=5)
        self.assertAlmostEqual(float(w[36].item()), 1.1 * 1.20, places=5)
        for idx in constants.INDICES_24TH:
            self.assertAlmostEqual(float(w[idx].item()), 1.1 * 1.40, places=5)

        base_fn = losses.ItgptPlacementLoss(bce_pos_weight=1.0)
        sub_fn = losses.ItgptPlacementLoss(
            bce_pos_weight=1.0,
            subdiv_quarter_pos_weight=0.95,
            subdiv_16th_off_pos_weight=1.20,
            subdiv_24th_pos_weight=1.40,
        )
        logits = torch.zeros((1, 1, constants.N_SLOTS), dtype=torch.float32)
        mask = torch.ones((1, 1), dtype=torch.float32)
        y_24 = torch.zeros((1, 1, constants.N_SLOTS), dtype=torch.float32)
        y_24[0, 0, 8] = 1.0
        self.assertGreater(
            float(sub_fn(logits, y_24, mask).item()),
            float(base_fn(logits, y_24, mask).item()),
        )
        y_q = torch.zeros((1, 1, constants.N_SLOTS), dtype=torch.float32)
        y_q[0, 0, 0] = 1.0
        self.assertLess(
            float(sub_fn(logits, y_q, mask).item()),
            float(base_fn(logits, y_q, mask).item()),
        )

    def test_kd_bernoulli_loss_matching_and_masking(self) -> None:
        teacher_probs = torch.full((1, 4, constants.N_SLOTS), 0.05, dtype=torch.float32)
        teacher_probs[0, 0, 0] = 0.80
        teacher_probs[0, 1, 12] = 0.35
        mask = torch.tensor([[1.0, 1.0, 0.0, 0.0]], dtype=torch.float32)

        matching_logits = torch.logit(torch.clamp(teacher_probs, 1e-5, 1.0 - 1e-5))
        kl_zero = losses.compute_kd_bernoulli_loss(
            matching_logits, teacher_probs, mask, temperature=1.5
        )
        self.assertAlmostEqual(float(kl_zero.item()), 0.0, places=5)

        # Perturbing masked-out beats must not change the KD loss.
        perturbed_pad = matching_logits.clone()
        perturbed_pad[0, 2:, :] = 5.0
        kl_pad = losses.compute_kd_bernoulli_loss(
            perturbed_pad, teacher_probs, mask, temperature=1.5
        )
        self.assertAlmostEqual(float(kl_pad.item()), 0.0, places=5)

        student_logits = torch.zeros(
            (1, 4, constants.N_SLOTS), dtype=torch.float32, requires_grad=True
        )
        kl_pos = losses.compute_kd_bernoulli_loss(
            student_logits,
            teacher_probs,
            mask,
            temperature=1.5,
            grid_weights=losses.grid_importance_weights(),
            normalize_by_valid_beats=True,
        )
        self.assertGreater(float(kl_pos.item()), 0.0)
        kl_pos.backward()
        assert student_logits.grad is not None
        self.assertEqual(float(student_logits.grad[0, 2:].abs().sum().item()), 0.0)

        with self.assertRaises(ValueError):
            losses.compute_kd_bernoulli_loss(
                student_logits.detach(), teacher_probs, mask, temperature=0.0
            )

    def test_smooth_l1_matches_torch_functional_across_betas(self) -> None:
        torch.manual_seed(0)
        pred = torch.randn((4, 16), dtype=torch.float32) * 2.0
        target = torch.randn((4, 16), dtype=torch.float32) * 2.0
        for beta in (0.05, 0.25, 1.0):
            actual = losses._smooth_l1(pred, target, beta=beta)
            expected = nn_func.smooth_l1_loss(pred, target, beta=beta, reduction="none")
            self.assertTrue(torch.allclose(actual, expected, atol=1e-6))

    def test_mine_beat_vocab_patterns_and_losses_mask_safe(self) -> None:
        # Beat patterns: empty x2, slot0 x3, slot24 x2, slot[0,24] x1.
        s1 = np.zeros((5, constants.N_SLOTS), dtype=np.float32)
        s1[0, 0] = 1.0
        s1[1, 0] = 1.0
        s1[2, 24] = 1.0
        s1[3, 0] = 1.0
        s1[3, 24] = 1.0
        s2 = np.zeros((3, constants.N_SLOTS), dtype=np.float32)
        s2[0, 0] = 1.0
        s2[1, 24] = 1.0
        patterns = losses.mine_beat_vocab_patterns(
            [types.SimpleNamespace(slots=s1), types.SimpleNamespace(slots=s2)],
            vocab_size=4,
        )
        self.assertEqual(tuple(patterns.shape), (5, constants.N_SLOTS))
        self.assertEqual(float(patterns[0].abs().sum().item()), 0.0)
        self.assertEqual(float(patterns[1, 0].item()), 1.0)
        self.assertEqual(float(patterns[2, 24].item()), 1.0)
        self.assertEqual(float(patterns[3, 0].item()), 1.0)
        self.assertEqual(float(patterns[3, 24].item()), 1.0)
        self.assertEqual(float(patterns[4].abs().sum().item()), 0.0)

        # Targets: [empty, slot0, rare_unseen, padded(junk)]
        targets = torch.zeros((1, 4, constants.N_SLOTS), dtype=torch.float32)
        targets[0, 1, 0] = 1.0
        targets[0, 2, 12] = 1.0  # rare unseen -> index K+1 = 5
        targets[0, 3, :8] = 1.0  # padded beat, >5 steps
        mask = torch.tensor([[1.0, 1.0, 1.0, 0.0]], dtype=torch.float32)

        with mock.patch.object(
            torch.Tensor,
            "item",
            side_effect=AssertionError(
                "compute_beat_vocab_targets must not call .item()"
            ),
            autospec=True,
        ):
            y_vocab = losses.compute_beat_vocab_targets(targets, patterns)
        self.assertEqual(y_vocab.tolist(), [[0, 1, 5, 5]])

        vocab_logits = torch.randn((1, 4, 6), requires_grad=True)
        slot_logits = torch.randn((1, 4, constants.N_SLOTS), requires_grad=True)
        card_logits = torch.randn((1, 4, 6), requires_grad=True)

        v_loss = losses.compute_beat_vocab_loss(
            vocab_logits,
            slot_logits,
            targets,
            mask,
            patterns,
            vocab_weight=1.0,
            consistency_weight=0.5,
        )
        c_loss = losses.compute_beat_cardinality_loss(card_logits, targets, mask)
        self.assertTrue(torch.isfinite(v_loss))
        self.assertTrue(torch.isfinite(c_loss))
        (v_loss + c_loss).backward()
        assert vocab_logits.grad is not None
        assert slot_logits.grad is not None
        assert card_logits.grad is not None
        # Masked padded beat [0, 3] receives zero gradient on all three heads.
        self.assertEqual(float(vocab_logits.grad[0, 3].abs().sum().item()), 0.0)
        self.assertEqual(float(slot_logits.grad[0, 3].abs().sum().item()), 0.0)
        self.assertEqual(float(card_logits.grad[0, 3].abs().sum().item()), 0.0)
        # Uncovered rare beat [0, 2] receives zero slot_logits consistency grad.
        self.assertEqual(float(slot_logits.grad[0, 2].abs().sum().item()), 0.0)
        self.assertGreater(float(slot_logits.grad[0, 1].abs().sum().item()), 0.0)

        # Zero-audio gate on decode blend.
        audio = torch.zeros((1, 4, 24, 8), dtype=torch.float32)
        audio[0, 1] = 1.0
        audio[0, 2] = 1.0
        blended = losses.apply_beat_vocab_decode_blend(
            slot_logits.detach(),
            vocab_logits.detach(),
            patterns,
            audio,
            blend_weight=0.3,
        )
        torch.testing.assert_close(blended[0, 0], slot_logits.detach()[0, 0])
        self.assertGreater(
            float((blended[0, 1] - slot_logits.detach()[0, 1]).abs().max().item()),
            1e-5,
        )

        # (1 - p_other) gating preserves marginal logits when vocab predicts "other",
        # and vocab_temp sharpens (< 1) or raises ValueError when non-positive.
        other_dominant_vocab = torch.full((1, 4, 5), -8.0)
        other_dominant_vocab[0, 2, -1] = 10.0  # p_other ~ 1.0
        other_dominant_vocab[0, 1, 1] = 3.0  # canonical pattern dominant
        blended_other = losses.apply_beat_vocab_decode_blend(
            slot_logits.detach(),
            other_dominant_vocab,
            patterns,
            audio,
            blend_weight=0.5,
            vocab_temp=1.0,
        )
        torch.testing.assert_close(
            blended_other[0, 2], slot_logits.detach()[0, 2], atol=1e-4, rtol=1e-4
        )
        blended_sharp = losses.apply_beat_vocab_decode_blend(
            slot_logits.detach(),
            other_dominant_vocab,
            patterns,
            audio,
            blend_weight=0.5,
            vocab_temp=0.5,
        )
        self.assertGreater(
            float(
                (blended_sharp[0, 1] - slot_logits.detach()[0, 1]).abs().max().item()
            ),
            float(
                (blended_other[0, 1] - slot_logits.detach()[0, 1]).abs().max().item()
            ),
        )
        with self.assertRaises(ValueError):
            losses.apply_beat_vocab_decode_blend(
                slot_logits.detach(),
                other_dominant_vocab,
                patterns,
                audio,
                blend_weight=0.5,
                vocab_temp=0.0,
            )

    def test_placement_loss_beat_loss_weights_scales_per_beat(self) -> None:
        criterion = losses.ItgptPlacementLoss(normalize_by_valid_beats=True)
        logits = torch.zeros((1, 2, constants.N_SLOTS), dtype=torch.float32)
        targets = torch.zeros((1, 2, constants.N_SLOTS), dtype=torch.float32)
        mask = torch.ones((1, 2), dtype=torch.float32)
        base = criterion(logits, targets, mask)
        weights = torch.tensor([[1.0, 2.0]], dtype=torch.float32)
        weighted = criterion(logits, targets, mask, beat_loss_weights=weights)
        torch.testing.assert_close(weighted, base * 1.5, atol=1e-6, rtol=1e-6)

    def test_focal_vocab_transition_upweight_repeat_kl_and_transition_loss(
        self,
    ) -> None:
        patterns = torch.zeros((3, constants.N_SLOTS), dtype=torch.float32)
        patterns[1, 0] = 1.0
        patterns[2, 24] = 1.0
        # t=0: pattern 0, t=1: pattern 0 (repeat), t=2: pattern 1 (transition),
        # t=3: pattern 2 (masked padded beat).
        targets = torch.zeros((1, 4, constants.N_SLOTS), dtype=torch.float32)
        targets[0, 2, 0] = 1.0
        targets[0, 3, 24] = 1.0
        mask = torch.tensor([[1.0, 1.0, 1.0, 0.0]], dtype=torch.float32)
        slot_logits = torch.zeros((1, 4, constants.N_SLOTS), dtype=torch.float32)

        # 1. Transition weights upweight ONLY valid transition beat t=2.
        tw = losses.compute_beat_transition_weights(
            targets, mask, patterns, upweight=0.5
        )
        torch.testing.assert_close(
            tw, torch.tensor([[1.0, 1.0, 1.5, 1.0]], dtype=torch.float32)
        )

        # 2. Focal CE shrinks loss strictly on confident targets vs gamma=0.
        vocab_logits = torch.tensor(
            [
                [
                    [4.0, 0.0, 0.0, 0.0, 0.0],
                    [4.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 1.5, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0],
                ]
            ],
            dtype=torch.float32,
            requires_grad=True,
        )
        ce_base = losses.compute_beat_vocab_loss(
            vocab_logits, slot_logits, targets, mask, patterns, focal_gamma=0.0
        )
        ce_focal = losses.compute_beat_vocab_loss(
            vocab_logits, slot_logits, targets, mask, patterns, focal_gamma=1.0
        )
        self.assertGreater(float(ce_base.item()), float(ce_focal.item()))

        ce_up = losses.compute_beat_vocab_loss(
            vocab_logits,
            slot_logits,
            targets,
            mask,
            patterns,
            transition_upweight=0.5,
        )
        self.assertGreater(float(ce_up.item()), float(ce_base.item()))

        # 3. Repeat-KL vanishes on identical adjacent probs, positive on mismatch,
        # and masks padded tail [0, 3].
        same_vocab = torch.zeros((1, 4, 5), dtype=torch.float32, requires_grad=True)
        kl_zero = losses.compute_beat_vocab_loss(
            same_vocab,
            slot_logits,
            targets,
            mask,
            patterns,
            vocab_weight=0.0,
            repeat_kl_weight=0.5,
        )
        self.assertAlmostEqual(float(kl_zero.item()), 0.0, places=6)

        trans_logits = torch.tensor([[0.0, 3.0, -3.0, 3.0]], requires_grad=True)
        kl_pos = losses.compute_beat_vocab_loss(
            vocab_logits,
            slot_logits,
            targets,
            mask,
            patterns,
            vocab_weight=0.0,
            repeat_kl_weight=0.5,
            trans_logits=trans_logits,
        )
        self.assertGreater(float(kl_pos.item()), 0.0)
        kl_pos.backward()
        assert vocab_logits.grad is not None
        self.assertEqual(float(vocab_logits.grad[0, 3].abs().sum().item()), 0.0)

        # 4. Transition BCE loss masks padded beat 3 and matches y_same=[1, 0].
        trans_logits_2 = torch.tensor([[0.0, 2.0, -2.0, 5.0]], requires_grad=True)
        t_loss = losses.compute_beat_transition_loss(
            trans_logits_2, targets, mask, patterns
        )
        t_loss.backward()
        assert trans_logits_2.grad is not None
        self.assertEqual(float(trans_logits_2.grad[0, 0].item()), 0.0)
        self.assertEqual(float(trans_logits_2.grad[0, 3].item()), 0.0)
        self.assertGreater(float(t_loss.item()), 0.0)

    def test_wave18_placement_loss_default_neutral_and_active_modes(self) -> None:
        torch.manual_seed(29)
        logits = torch.randn((2, 4, constants.N_SLOTS), dtype=torch.float32)
        targets = torch.zeros_like(logits)
        targets[0, 0, 12] = 1.0
        targets[0, 1, 8] = 1.0
        targets[1, 0, 15] = 1.0
        targets[1, 1, 39] = 1.0
        mask = torch.tensor(
            [[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]], dtype=torch.float32
        )

        # Default-neutral parity vs explicit neutral kwargs.
        crit_def = losses.ItgptPlacementLoss(
            label_smoothing=0.02, positive_only_smoothing=True, dice_loss_weight=0.08
        )
        crit_explicit = losses.ItgptPlacementLoss(
            label_smoothing=0.02,
            positive_only_smoothing=True,
            dice_loss_weight=0.08,
            subdiv_swung16_pos_weight=1.0,
            grid_weight_24th=None,
            grid_weight_swung16=None,
            subdiv_confusion_neg_weight=1.0,
        )
        l_def = crit_def(logits, targets, mask)
        l_exp = crit_explicit(logits, targets, mask)
        self.assertTrue(torch.equal(l_def, l_exp))

        # Validation errors.
        for bad_kw in (
            {"grid_weight_24th": 0.0},
            {"grid_weight_swung16": -1.0},
            {"subdiv_swung16_pos_weight": 0.0},
            {"subdiv_confusion_neg_weight": 0.9},
        ):
            with self.assertRaises(ValueError):
                losses.ItgptPlacementLoss(**bad_kw)  # type: ignore[arg-type]

        # Grid weight & swung16 pos_weight selectively scale target slots.
        crit_base = losses.ItgptPlacementLoss(label_smoothing=0.0, dice_loss_weight=0.0)
        crit_sw = losses.ItgptPlacementLoss(
            label_smoothing=0.0,
            dice_loss_weight=0.0,
            grid_weight_24th=1.5,
            grid_weight_swung16=1.0,
            subdiv_swung16_pos_weight=5.0,
        )
        z_a = logits.clone().requires_grad_(True)
        z_b = logits.clone().requires_grad_(True)
        crit_base(z_a, targets, mask).backward()
        crit_sw(z_b, targets, mask).backward()
        assert z_a.grad is not None and z_b.grad is not None
        # Quarter/16th slots unchanged.
        self.assertTrue(
            torch.equal(
                z_a.grad[:, :, [0, 12, 24, 36]], z_b.grad[:, :, [0, 12, 24, 36]]
            )
        )
        # Swung-16 positive slot (15) has larger gradient magnitude (grid 1.0 vs 0.5 & pos_w 5.0).
        self.assertGreater(
            float(z_b.grad[1, 0, 15].abs().item()),
            float(z_a.grad[1, 0, 15].abs().item()),
        )

        # Confusion neg weight boosts negative BCE on neighbors, leaves positive & label-smoothed positives alone.
        crit_pos_smooth = losses.ItgptPlacementLoss(
            label_smoothing=0.02, positive_only_smoothing=True, dice_loss_weight=0.0
        )
        crit_conf = losses.ItgptPlacementLoss(
            label_smoothing=0.02,
            positive_only_smoothing=True,
            dice_loss_weight=0.0,
            subdiv_confusion_neg_weight=2.5,
        )
        z_c = logits.clone().requires_grad_(True)
        z_d = logits.clone().requires_grad_(True)
        crit_pos_smooth(z_c, targets, mask).backward()
        crit_conf(z_d, targets, mask).backward()
        assert z_c.grad is not None and z_d.grad is not None
        # Beat (0,0) has GT=12 (16th_off): slot 15 neg grad is boosted 2.5x; slot 12 pos grad unchanged.
        torch.testing.assert_close(
            z_d.grad[0, 0, 15], z_c.grad[0, 0, 15] * 2.5, atol=1e-6, rtol=1e-6
        )
        torch.testing.assert_close(
            z_d.grad[0, 0, 12], z_c.grad[0, 0, 12], atol=1e-6, rtol=1e-6
        )
        # Quarter/8th slots unchanged.
        torch.testing.assert_close(
            z_d.grad[:, :, [0, 24]], z_c.grad[:, :, [0, 24]], atol=1e-6, rtol=1e-6
        )

        # Combined with inside_hold_fp_neg_weight multiplies cleanly.
        hold_slots = torch.zeros((2, 4, constants.N_SLOTS, 4), dtype=torch.float32)
        hold_slots[0, 0, 15, 2] = 1.0
        crit_hold_conf = losses.ItgptPlacementLoss(
            label_smoothing=0.0,
            dice_loss_weight=0.0,
            subdiv_confusion_neg_weight=2.5,
            inside_hold_fp_neg_weight=2.0,
        )
        z_e = logits.clone().requires_grad_(True)
        crit_hold_conf(z_e, targets, mask, hold_slots=hold_slots).backward()
        z_base_plain = logits.clone().requires_grad_(True)
        crit_base(z_base_plain, targets, mask).backward()
        assert z_e.grad is not None and z_base_plain.grad is not None
        torch.testing.assert_close(
            z_e.grad[0, 0, 15], z_base_plain.grad[0, 0, 15] * 5.0, atol=1e-6, rtol=1e-6
        )

        # subdiv_grouped Dice: zero-gated when no fine subdiv targets, non-zero only on subdiv slots when active.
        crit_grouped = losses.ItgptPlacementLoss(
            label_smoothing=0.0,
            dice_loss_weight=0.08,
            dice_slot_scope="subdiv_grouped",
        )
        quarter_only = torch.zeros_like(targets)
        quarter_only[0, 0, 0] = 1.0
        self.assertTrue(
            torch.equal(
                crit_base(logits, quarter_only, mask),
                crit_grouped(logits, quarter_only, mask),
            )
        )
        z_g = logits.clone().requires_grad_(True)
        z_b2 = logits.clone().requires_grad_(True)
        crit_grouped(z_g, targets, mask).backward()
        crit_base(z_b2, targets, mask).backward()
        assert z_g.grad is not None and z_b2.grad is not None
        grad_delta = (z_g.grad - z_b2.grad).abs()
        self.assertEqual(float(grad_delta[:, :, [0, 24]].max().item()), 0.0)
        self.assertEqual(float(grad_delta[:, 2:, :].max().item()), 0.0)
        self.assertGreater(float(grad_delta[:, :2, [12, 8, 15, 39]].max().item()), 0.0)

    def test_losses_validation_errors(self) -> None:
        for bad_kw in (
            {"label_smoothing": 1.0},
            {"chart_density_loss_weight": -1.0},
            {"soft_ece_min_prob": 0.8, "soft_ece_max_prob": 0.2},
            {"asl_gamma_pos": -1.0},
            {"asl_clip": 1.0},
        ):
            with self.assertRaises(ValueError):
                losses.ItgptPlacementLoss(**bad_kw)  # type: ignore[arg-type]

        z = torch.zeros(1, 2, 48)
        m = torch.ones(1, 2)
        h_tgt = torch.zeros(1, 2, 48, 4)
        with self.assertRaises(ValueError):
            losses.compute_hold_event_loss(z, z, h_tgt, m, jump_neg_weight=0.5)
        with self.assertRaises(ValueError):
            losses.compute_hold_event_loss(z, z, h_tgt, m, end_loss_mult=0.5)
        with self.assertRaises(ValueError):
            losses.compute_hold_active_loss(z, h_tgt, m, pos_weight=0.0)
        with self.assertRaises(ValueError):
            losses.compute_hold_active_loss(z, h_tgt, m, dice_weight=-1.0)
        act_norm = losses.compute_hold_active_loss(
            z, h_tgt, m, normalize_by_valid_beats=True, dice_weight=0.0
        )
        self.assertTrue(torch.isfinite(act_norm))
        loss_fn = losses.ItgptPlacementLoss(inside_hold_fp_neg_weight=2.0)
        with self.assertRaises(ValueError):
            loss_fn(z, z, m, hold_slots=torch.zeros(1, 2, 48, 2))


if __name__ == "__main__":
    unittest.main()
