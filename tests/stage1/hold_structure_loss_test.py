from __future__ import annotations

import pathlib
import random
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import config, constants, datasets, losses, trainers
from stepcovnet.stage1.models.baselines import itgpt as models
from stepcovnet.stage1.trainers import augmentation, loss_step
from tests.stage1._trainers_test_helpers import _mock_report


def _make_hold_chart(
    n_beats: int = 8,
    *,
    with_context: bool = True,
) -> ddcl_datasets.DdclChart:
    slots = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
    hs = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
    he = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
    active_hold = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
    jump = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)

    slots[1, 0] = 1.0
    hs[1, 0] = 1.0
    slots[2, 24] = 1.0  # tap inside hold
    slots[3, 0] = 1.0
    he[3, 0] = 1.0
    active_hold[1, 1:] = 1.0
    active_hold[2, :] = 1.0
    slots[4, 0] = 1.0
    jump[4, 0] = 1.0

    return ddcl_datasets.DdclChart(
        song_key="bundle/hold_ctx",
        difficulty="hard",
        meter=9,
        beat_audio=np.full(
            (
                n_beats,
                constants.N_FRAMES_PER_BEAT,
                constants.N_MELS,
                constants.N_CHANNELS,
            ),
            0.25,
            dtype=np.float32,
        ),
        stream=np.full((n_beats, ddcl_constants.STREAM_DIM), 130.0, dtype=np.float32),
        slots=slots,
        memlen=0,
        hold_start_slots=hs,
        hold_end_slots=he,
        active_hold_slots=active_hold if with_context else None,
        jump_slots=jump if with_context else None,
    )


class HoldStructureLossTest(unittest.TestCase):
    def test_run_config_defaults_validation_and_loss_flags(self) -> None:
        run_cfg = config.ItgptRunConfig()
        self.assertEqual(run_cfg.hold_end_slot_pos_weight, 1.0)
        self.assertEqual(run_cfg.inside_hold_fp_neg_weight, 1.0)
        self.assertEqual(run_cfg.hold_event_jump_neg_weight, 1.0)
        self.assertEqual(run_cfg.hold_event_end_loss_mult, 1.0)
        self.assertEqual(run_cfg.hold_event_end_active_loss_weight, 0.0)
        self.assertEqual(run_cfg.hold_event_end_active_neg_weight, 1.0)
        self.assertEqual(run_cfg.soft_ece_min_prob, 0.0)
        self.assertEqual(run_cfg.soft_ece_max_prob, 1.0)

        for field_name in (
            "hold_end_slot_pos_weight",
            "inside_hold_fp_neg_weight",
            "hold_event_jump_neg_weight",
            "hold_event_end_loss_mult",
            "hold_event_end_active_neg_weight",
        ):
            with self.assertRaises(ValueError):
                config.ItgptRunConfig(**{field_name: 0.9})
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(hold_event_end_active_loss_weight=-0.1)
        for bad_min, bad_max in ((-0.1, 1.0), (0.0, 1.1), (0.5, 0.5), (0.8, 0.2)):
            with self.assertRaises(ValueError):
                config.ItgptRunConfig(
                    soft_ece_min_prob=bad_min, soft_ece_max_prob=bad_max
                )

        exp_default = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(training_index_path="missing.json")
        )
        flags_default = loss_step.compute_loss_flags(exp_default)
        self.assertFalse(flags_default.needs_hold_targets)
        self.assertFalse(flags_default.include_hold_context_targets)

        exp_he_pos = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(training_index_path="missing.json"),
            run=config.ItgptRunConfig(hold_end_slot_pos_weight=2.0),
        )
        flags_he_pos = loss_step.compute_loss_flags(exp_he_pos)
        self.assertTrue(flags_he_pos.needs_hold_targets)
        self.assertFalse(flags_he_pos.include_hold_context_targets)

        for field_name in (
            "inside_hold_fp_neg_weight",
            "hold_event_jump_neg_weight",
            "hold_event_end_loss_mult",
            "hold_event_end_active_loss_weight",
        ):
            exp_ctx = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(training_index_path="missing.json"),
                run=config.ItgptRunConfig(**{field_name: 1.5}),
            )
            flags_ctx = loss_step.compute_loss_flags(exp_ctx)
            self.assertTrue(flags_ctx.needs_hold_targets)
            self.assertTrue(flags_ctx.include_hold_context_targets)

    def test_pack_charts_emits_2_or_4_hold_channels(self) -> None:
        chart = _make_hold_chart(n_beats=8, with_context=True)
        _, _, _, hold2 = datasets.pack_chart_tensors(
            chart, max_beats=constants.CHUNK_ALIGN, include_hold_targets=True
        )
        self.assertEqual(tuple(hold2.shape), (1, constants.CHUNK_ALIGN, 48, 2))

        _, _, _, hold4 = datasets.pack_chart_tensors(
            chart,
            max_beats=constants.CHUNK_ALIGN,
            include_hold_targets=True,
            include_hold_context_targets=True,
        )
        self.assertEqual(tuple(hold4.shape), (1, constants.CHUNK_ALIGN, 48, 4))
        self.assertEqual(float(hold4[0, 1, 0, 0].item()), 1.0)
        self.assertEqual(float(hold4[0, 3, 0, 1].item()), 1.0)
        self.assertEqual(float(hold4[0, 2, 10, 2].item()), 1.0)
        self.assertEqual(float(hold4[0, 4, 0, 3].item()), 1.0)
        self.assertEqual(float(hold4[0, 8:].abs().sum().item()), 0.0)

        legacy_chart = _make_hold_chart(n_beats=8, with_context=False)
        _, _, _, hold4_legacy = datasets.pack_chart_tensors(
            legacy_chart,
            max_beats=constants.CHUNK_ALIGN,
            include_hold_context_targets=True,
        )
        self.assertEqual(tuple(hold4_legacy.shape), (1, constants.CHUNK_ALIGN, 48, 4))
        self.assertEqual(float(hold4_legacy[..., 2:].abs().sum().item()), 0.0)

    def test_default_levers_produce_bit_exact_parity(self) -> None:
        torch.manual_seed(17)
        logits = (torch.randn(2, 6, constants.N_SLOTS) * 1.7).requires_grad_(True)
        logits_ref = logits.detach().clone().requires_grad_(True)
        targets = torch.zeros((2, 6, constants.N_SLOTS), dtype=torch.float32)
        targets[0, 0, 0] = 1.0
        targets[0, 2, 12] = 1.0
        targets[1, 3, 0] = 1.0
        mask = torch.ones((2, 6), dtype=torch.float32)
        mask[:, 5:] = 0.0
        hold_slots = torch.zeros((2, 6, constants.N_SLOTS, 4), dtype=torch.float32)
        hold_slots[0, 0, 0, 0] = 1.0
        hold_slots[0, 2, 12, 1] = 1.0
        hold_slots[0, 1, :, 2] = 1.0
        hold_slots[1, 3, 0, 3] = 1.0

        elem_ref = losses.bce_with_logits_elem(logits_ref, targets, pos_weight=1.5)
        elem_new = losses.bce_with_logits_elem(
            logits, targets, pos_weight=1.5, neg_weight=None
        )
        self.assertEqual(float((elem_ref - elem_new).abs().max().item()), 0.0)

        crit_ref = losses.ItgptPlacementLoss(
            bce_pos_weight=1.15,
            subdiv_16th_off_pos_weight=1.25,
            normalize_by_valid_beats=True,
        )
        crit_new = losses.ItgptPlacementLoss(
            bce_pos_weight=1.15,
            subdiv_16th_off_pos_weight=1.25,
            normalize_by_valid_beats=True,
            hold_end_slot_pos_weight=1.0,
            inside_hold_fp_neg_weight=1.0,
        )
        loss_ref = crit_ref(logits_ref, targets, mask)
        loss_new = crit_new(logits, targets, mask, hold_slots=hold_slots)
        self.assertEqual(float((loss_ref - loss_new).abs().item()), 0.0)
        loss_ref.backward()
        loss_new.backward()
        assert logits_ref.grad is not None and logits.grad is not None
        self.assertEqual(float((logits_ref.grad - logits.grad).abs().max().item()), 0.0)

        hs_z_ref = torch.randn(2, 6, constants.N_SLOTS, requires_grad=True)
        he_z_ref = torch.randn(2, 6, constants.N_SLOTS, requires_grad=True)
        hs_z = hs_z_ref.detach().clone().requires_grad_(True)
        he_z = he_z_ref.detach().clone().requires_grad_(True)
        h_ref = losses.compute_hold_event_loss(
            hs_z_ref,
            he_z_ref,
            hold_slots[..., :2],
            mask,
            pos_weight=3.0,
            dice_weight=0.2,
            normalize_by_valid_beats=True,
        )
        h_new = losses.compute_hold_event_loss(
            hs_z,
            he_z,
            hold_slots,
            mask,
            pos_weight=3.0,
            dice_weight=0.2,
            normalize_by_valid_beats=True,
            jump_neg_weight=1.0,
            end_loss_mult=1.0,
        )
        self.assertEqual(float((h_ref - h_new).abs().item()), 0.0)
        h_ref.backward()
        h_new.backward()
        assert hs_z_ref.grad is not None and hs_z.grad is not None
        assert he_z_ref.grad is not None and he_z.grad is not None
        self.assertEqual(float((hs_z_ref.grad - hs_z.grad).abs().max().item()), 0.0)
        self.assertEqual(float((he_z_ref.grad - he_z.grad).abs().max().item()), 0.0)

    def test_hold_end_slot_pos_weight_only_scales_hold_end_positives(self) -> None:
        torch.manual_seed(3)
        logits_base = (torch.randn(1, 4, constants.N_SLOTS) * 0.8).requires_grad_(True)
        logits_w = logits_base.detach().clone().requires_grad_(True)
        targets = torch.zeros((1, 4, constants.N_SLOTS), dtype=torch.float32)
        targets[0, 0, 0] = 1.0  # regular tap / hold_start
        targets[0, 2, 12] = 1.0  # hold_end
        mask = torch.ones((1, 4), dtype=torch.float32)
        hold_slots = torch.zeros((1, 4, constants.N_SLOTS, 4), dtype=torch.float32)
        hold_slots[0, 0, 0, 0] = 1.0
        hold_slots[0, 2, 12, 1] = 1.0

        crit_base = losses.ItgptPlacementLoss(hold_end_slot_pos_weight=1.0)
        crit_w = losses.ItgptPlacementLoss(hold_end_slot_pos_weight=3.0)
        loss_base = crit_base(logits_base, targets, mask, hold_slots=hold_slots)
        loss_w = crit_w(logits_w, targets, mask, hold_slots=hold_slots)
        self.assertGreater(float(loss_w.item()), float(loss_base.item()))

        loss_base.backward()
        loss_w.backward()
        assert logits_base.grad is not None and logits_w.grad is not None
        self.assertGreater(
            abs(float(logits_w.grad[0, 2, 12].item())),
            abs(float(logits_base.grad[0, 2, 12].item())),
        )
        grad_base_other = logits_base.grad.clone()
        grad_w_other = logits_w.grad.clone()
        grad_base_other[0, 2, 12] = 0.0
        grad_w_other[0, 2, 12] = 0.0
        self.assertEqual(
            float((grad_base_other - grad_w_other).abs().max().item()), 0.0
        )

    def test_inside_hold_fp_neg_weight_only_scales_active_hold_negatives(self) -> None:
        torch.manual_seed(5)
        logits_base = (torch.randn(1, 4, constants.N_SLOTS) * 0.8).requires_grad_(True)
        logits_w = logits_base.detach().clone().requires_grad_(True)
        targets = torch.zeros((1, 4, constants.N_SLOTS), dtype=torch.float32)
        targets[0, 1, 24] = 1.0  # true step inside active hold
        targets[0, 3, 0] = 1.0  # true step outside active hold
        mask = torch.ones((1, 4), dtype=torch.float32)
        hold_slots = torch.zeros((1, 4, constants.N_SLOTS, 4), dtype=torch.float32)
        hold_slots[0, 1, :, 2] = 1.0  # beat 1 inside active hold

        crit_base = losses.ItgptPlacementLoss(inside_hold_fp_neg_weight=1.0)
        crit_w = losses.ItgptPlacementLoss(inside_hold_fp_neg_weight=2.5)
        loss_base = crit_base(logits_base, targets, mask, hold_slots=hold_slots)
        loss_w = crit_w(logits_w, targets, mask, hold_slots=hold_slots)
        self.assertGreater(float(loss_w.item()), float(loss_base.item()))

        loss_base.backward()
        loss_w.backward()
        assert logits_base.grad is not None and logits_w.grad is not None

        # True step inside hold (target==1) and all active_hold==0 slots are bit-exact identical.
        self.assertEqual(
            float(logits_w.grad[0, 1, 24].item()),
            float(logits_base.grad[0, 1, 24].item()),
        )
        self.assertEqual(
            float((logits_w.grad[0, 0] - logits_base.grad[0, 0]).abs().max().item()),
            0.0,
        )
        self.assertEqual(
            float((logits_w.grad[0, 2:] - logits_base.grad[0, 2:]).abs().max().item()),
            0.0,
        )

        # Negative slots inside active hold (beat 1, slot != 24) get 2.5x negative grad.
        neg_slots_mask = torch.ones((constants.N_SLOTS,), dtype=torch.bool)
        neg_slots_mask[24] = False
        torch.testing.assert_close(
            logits_w.grad[0, 1, neg_slots_mask],
            logits_base.grad[0, 1, neg_slots_mask] * 2.5,
            atol=1e-6,
            rtol=1e-6,
        )

    def test_hold_event_jump_neg_weight_and_end_loss_mult(self) -> None:
        torch.manual_seed(9)
        hs_base = (torch.randn(1, 4, constants.N_SLOTS) * 0.7).requires_grad_(True)
        he_base = (torch.randn(1, 4, constants.N_SLOTS) * 0.7).requires_grad_(True)
        hs_j = hs_base.detach().clone().requires_grad_(True)
        he_j = he_base.detach().clone().requires_grad_(True)

        hold_targets = torch.zeros((1, 4, constants.N_SLOTS, 4), dtype=torch.float32)
        hold_targets[0, 0, 0, 0] = 1.0  # hold_start
        hold_targets[0, 1, 0, 1] = 1.0  # hold_end
        hold_targets[0, 2, 12, 3] = 1.0  # pure jump (hs == 0, jump == 1)
        hold_targets[0, 0, 0, 3] = 1.0  # edge guard: hs == 1, jump == 1 -> untouched!
        mask = torch.ones((1, 4), dtype=torch.float32)

        loss_base = losses.compute_hold_event_loss(
            hs_base, he_base, hold_targets, mask, pos_weight=3.0
        )
        loss_j = losses.compute_hold_event_loss(
            hs_j, he_j, hold_targets, mask, pos_weight=3.0, jump_neg_weight=4.0
        )
        self.assertGreater(float(loss_j.item()), float(loss_base.item()))

        loss_base.backward()
        loss_j.backward()
        assert hs_base.grad is not None and hs_j.grad is not None
        assert he_base.grad is not None and he_j.grad is not None

        # hold_end_logits gradients are 100% untouched by jump_neg_weight.
        self.assertEqual(float((he_j.grad - he_base.grad).abs().max().item()), 0.0)
        # hs==1 slot (even with jump==1) is 100% untouched.
        self.assertEqual(
            float(hs_j.grad[0, 0, 0].item()), float(hs_base.grad[0, 0, 0].item())
        )
        # Pure jump (0, 2, 12) has 4.0x hs_logits negative gradient; all other slots match.
        torch.testing.assert_close(
            hs_j.grad[0, 2, 12], hs_base.grad[0, 2, 12] * 4.0, atol=1e-6, rtol=1e-6
        )
        hs_base_other = hs_base.grad.clone()
        hs_j_other = hs_j.grad.clone()
        hs_base_other[0, 2, 12] = 0.0
        hs_j_other[0, 2, 12] = 0.0
        self.assertEqual(float((hs_base_other - hs_j_other).abs().max().item()), 0.0)

        # Verify end_loss_mult scales hold_end_logits gradient while keeping hold_start untouched.
        hs_m = hs_base.detach().clone().requires_grad_(True)
        he_m = he_base.detach().clone().requires_grad_(True)
        loss_m = losses.compute_hold_event_loss(
            hs_m, he_m, hold_targets, mask, pos_weight=3.0, end_loss_mult=2.5
        )
        self.assertGreater(float(loss_m.item()), float(loss_base.item()))
        loss_m.backward()
        assert hs_m.grad is not None and he_m.grad is not None
        self.assertEqual(float((hs_m.grad - hs_base.grad).abs().max().item()), 0.0)
        torch.testing.assert_close(he_m.grad, he_base.grad * 2.5, atol=1e-6, rtol=1e-6)

        with self.assertRaises(ValueError):
            losses.compute_hold_event_loss(
                hs_base.detach(),
                he_base.detach(),
                hold_targets[..., :2],
                mask,
                jump_neg_weight=2.0,
            )

    def test_conditional_hold_end_active_loss_separates_end_from_cont_and_empty_mask_safe(
        self,
    ) -> None:
        # Step types across valid beats 0..3 (beat 4 is padded):
        # (0, 0): hold_end step (slot=1, he=1, active_hold=0) -> target=1
        # (1, 12): cont_hold step inside active hold (slot=1, he=0, active_hold=1) -> target=0
        # (1, 24): empty slot inside active hold (slot=0, he=0, active_hold=1) -> MASKED OUT
        # (2, 0): normal tap outside hold (slot=1, he=0, active_hold=0) -> MASKED OUT
        # (4, 0): padded beat with active hold & hold_end -> MASKED OUT
        slot_targets = torch.zeros((1, 5, constants.N_SLOTS), dtype=torch.float32)
        slot_targets[0, 0, 0] = 1.0
        slot_targets[0, 1, 12] = 1.0
        slot_targets[0, 2, 0] = 1.0
        slot_targets[0, 4, 0] = 1.0

        hold_targets = torch.zeros((1, 5, constants.N_SLOTS, 4), dtype=torch.float32)
        hold_targets[0, 0, 0, 1] = 1.0  # hold_end
        hold_targets[0, 1, :, 2] = 1.0  # active_hold across all slots of beat 1
        hold_targets[0, 4, 0, 1] = 1.0
        hold_targets[0, 4, 0, 2] = 1.0

        mask = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0]], dtype=torch.float32)
        he_logits = torch.zeros(
            (1, 5, constants.N_SLOTS), dtype=torch.float32, requires_grad=True
        )

        cond_loss = losses.compute_hold_end_active_loss(
            he_logits, hold_targets, slot_targets, mask
        )
        # At logits=0, BCE = log(2) over the 2 active-hold occupied slots.
        self.assertAlmostEqual(float(cond_loss.item()), float(np.log(2.0)), places=5)
        cond_loss.backward()
        assert he_logits.grad is not None
        # Strong opposite-sign gradients separating hold_end=1 (-0.25) from cont_hold=0 (+0.25).
        self.assertAlmostEqual(float(he_logits.grad[0, 0, 0].item()), -0.25, places=6)
        self.assertAlmostEqual(float(he_logits.grad[0, 1, 12].item()), 0.25, places=6)
        # Empty inside-hold slot, outside-hold tap, and padded beat receive exact 0 grad.
        self.assertEqual(float(he_logits.grad[0, 1, 24].item()), 0.0)
        self.assertEqual(float(he_logits.grad[0, 2, 0].item()), 0.0)
        self.assertEqual(float(he_logits.grad[0, 4, 0].item()), 0.0)

        # Empty active mask -> exact 0.0 with zero gradients and zero NaNs.
        empty_slots = torch.zeros_like(slot_targets)
        empty_slots[0, 2, 0] = 1.0  # normal tap outside hold only
        he_empty = torch.full(
            (1, 5, constants.N_SLOTS), 2.5, dtype=torch.float32, requires_grad=True
        )
        empty_loss = losses.compute_hold_end_active_loss(
            he_empty, hold_targets, empty_slots, mask
        )
        self.assertEqual(float(empty_loss.item()), 0.0)
        empty_loss.backward()
        assert he_empty.grad is not None
        self.assertEqual(float(he_empty.grad.abs().max().item()), 0.0)

        # Integrated compute_hold_event_loss with end_active_loss_weight amplifies cont_hold grad
        # relative to default (0.0) while default (0.0) preserves bit-exact parity.
        hs_base = torch.zeros(
            (1, 5, constants.N_SLOTS), dtype=torch.float32, requires_grad=True
        )
        he_base = torch.zeros(
            (1, 5, constants.N_SLOTS), dtype=torch.float32, requires_grad=True
        )
        hs_act = hs_base.detach().clone().requires_grad_(True)
        he_act = he_base.detach().clone().requires_grad_(True)
        base_ev = losses.compute_hold_event_loss(
            hs_base, he_base, hold_targets, mask, end_active_loss_weight=0.0
        )
        act_ev = losses.compute_hold_event_loss(
            hs_act,
            he_act,
            hold_targets,
            mask,
            slot_targets=slot_targets,
            end_active_loss_weight=2.0,
        )
        self.assertGreater(float(act_ev.item()), float(base_ev.item()))
        base_ev.backward()
        act_ev.backward()
        assert he_base.grad is not None and he_act.grad is not None
        self.assertGreater(
            float(he_act.grad[0, 1, 12].item()),
            float(he_base.grad[0, 1, 12].item()) + 0.4,
        )

        # Validation guards.
        with self.assertRaises(ValueError):
            losses.compute_hold_event_loss(
                hs_base.detach(),
                he_base.detach(),
                hold_targets,
                mask,
                end_active_loss_weight=-0.1,
            )
        with self.assertRaises(ValueError):
            losses.compute_hold_event_loss(
                hs_base.detach(),
                he_base.detach(),
                hold_targets,
                mask,
                end_active_loss_weight=1.0,
            )
        with self.assertRaises(ValueError):
            losses.compute_hold_end_active_loss(
                he_base.detach(), hold_targets[..., :2], slot_targets, mask
            )
        with self.assertRaises(ValueError):
            losses.compute_hold_end_active_loss(
                he_base.detach(), hold_targets, slot_targets, mask, neg_weight=0.5
            )
        with self.assertRaises(ValueError):
            losses.compute_hold_event_loss(
                hs_base.detach(),
                he_base.detach(),
                hold_targets,
                mask,
                slot_targets=slot_targets,
                end_active_loss_weight=1.0,
                end_active_neg_weight=0.5,
            )

        # neg_weight=1.0 is bit-identical to default, while neg_weight=4.0 scales cont_hold
        # (he_tgt == 0) loss & grad by 4x without scaling hold_end == 1 grad.
        he_nw1 = torch.zeros(
            (1, 5, constants.N_SLOTS), dtype=torch.float32, requires_grad=True
        )
        he_nw4 = torch.zeros(
            (1, 5, constants.N_SLOTS), dtype=torch.float32, requires_grad=True
        )
        loss_nw1 = losses.compute_hold_end_active_loss(
            he_nw1, hold_targets, slot_targets, mask, neg_weight=1.0
        )
        loss_nw4 = losses.compute_hold_end_active_loss(
            he_nw4, hold_targets, slot_targets, mask, neg_weight=4.0
        )
        self.assertEqual(float(loss_nw1.item()), float(cond_loss.item()))
        self.assertAlmostEqual(
            float(loss_nw4.item()), 2.5 * float(np.log(2.0)), places=5
        )
        loss_nw4.backward()
        assert he_nw4.grad is not None
        self.assertAlmostEqual(float(he_nw4.grad[0, 0, 0].item()), -0.25, places=6)
        self.assertAlmostEqual(float(he_nw4.grad[0, 1, 12].item()), 1.0, places=6)

        # Integrated compute_hold_event_loss and loss_step callables observe neg_weight.
        ev_nw1 = losses.compute_hold_event_loss(
            hs_base.detach(),
            he_base.detach(),
            hold_targets,
            mask,
            slot_targets=slot_targets,
            end_active_loss_weight=0.5,
            end_active_neg_weight=1.0,
        )
        ev_nw4 = losses.compute_hold_event_loss(
            hs_base.detach(),
            he_base.detach(),
            hold_targets,
            mask,
            slot_targets=slot_targets,
            end_active_loss_weight=0.5,
            end_active_neg_weight=4.0,
        )
        self.assertGreater(float(ev_nw4.item()), float(ev_nw1.item()))

        model_dummy = models.build_itgpt_placement_model(
            d_model=16,
            n_heads=2,
            n_enc_layers=1,
            dropout_rate=0.0,
            max_beats=constants.CHUNK_ALIGN,
            audio_feature_type="mert",
            n_frames_per_beat=24,
            feature_dim=16,
            hold_event_head=True,
        )
        criterion = models.ItgptPlacementLoss()
        buffers = loss_step.build_criterion_buffers(criterion, model_dummy)
        aux_in = {
            "hold_start_logits": torch.zeros((1, 5, constants.N_SLOTS)),
            "hold_end_logits": torch.zeros((1, 5, constants.N_SLOTS)),
        }
        logits_in = torch.zeros((1, 5, constants.N_SLOTS))
        steps_losses: list[float] = []
        for neg_w in (1.0, 4.0):
            exp = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(training_index_path="missing.json"),
                model=config.ItgptModelConfig(hold_event_head=True),
                run=config.ItgptRunConfig(
                    hold_event_loss_weight=0.5,
                    hold_event_end_active_loss_weight=0.5,
                    hold_event_end_active_neg_weight=neg_w,
                ),
            )
            flags = loss_step.compute_loss_flags(exp)
            callables = loss_step.build_step_callables(
                model_dummy,
                criterion,
                flags,
                target_device=torch.device("cpu"),
                eval_model=model_dummy,
                forward_logits_fn=model_dummy.forward_logits,
                forward_aux_fn=model_dummy.forward_with_aux,
                forward_hold_fn=None,
                buffers=buffers,
            )
            step_l = callables.loss_from_outputs_fn(
                logits_in, aux_in, slot_targets, mask, hold_targets
            )
            steps_losses.append(float(step_l.item()))
        self.assertGreater(steps_losses[1], steps_losses[0])

    def test_silence_negative_aug_zeros_all_4_hold_channels(self) -> None:
        inputs = {"audio": torch.ones((2, 16, 24, 8), dtype=torch.float32)}
        slots = torch.ones((2, 16, constants.N_SLOTS), dtype=torch.float32)
        hold_slots = torch.ones((2, 16, constants.N_SLOTS, 4), dtype=torch.float32)
        mask = torch.ones((2, 16), dtype=torch.float32)

        rng = random.Random(42)
        updated_inputs, new_slots, new_hold = (
            augmentation.apply_silence_negative_aug_with_holds(
                inputs, slots, hold_slots, mask, rng, prob=1.0
            )
        )
        assert new_hold is not None
        self.assertEqual(tuple(new_hold.shape), (2, 16, constants.N_SLOTS, 4))
        silent_beats = updated_inputs["audio"].abs().amax(dim=(2, 3)) == 0.0
        self.assertTrue(bool(silent_beats.any()))
        self.assertEqual(float(new_slots[silent_beats].abs().sum().item()), 0.0)
        for ch in range(4):
            self.assertEqual(
                float(new_hold[..., ch][silent_beats].abs().sum().item()), 0.0
            )
        active_beats = ~silent_beats
        if bool(active_beats.any()):
            for ch in range(4):
                self.assertTrue(bool((new_hold[..., ch][active_beats] == 1.0).all()))

    def test_fullgraph_compile_parity_with_hold_context_levers(self) -> None:
        torch.manual_seed(21)
        crit = losses.ItgptPlacementLoss(
            bce_pos_weight=1.1,
            hold_end_slot_pos_weight=2.5,
            inside_hold_fp_neg_weight=2.0,
            soft_ece_loss_weight=0.2,
            soft_ece_min_prob=0.15,
            soft_ece_max_prob=0.85,
            normalize_by_valid_beats=True,
        )
        logits_e = (torch.randn(2, 16, constants.N_SLOTS) * 1.3).requires_grad_(True)
        logits_c = logits_e.detach().clone().requires_grad_(True)
        hs_e = (torch.randn(2, 16, constants.N_SLOTS) * 1.1).requires_grad_(True)
        he_e = (torch.randn(2, 16, constants.N_SLOTS) * 1.1).requires_grad_(True)
        hs_c = hs_e.detach().clone().requires_grad_(True)
        he_c = he_e.detach().clone().requires_grad_(True)
        targets = torch.zeros((2, 16, constants.N_SLOTS), dtype=torch.float32)
        targets[0, 1, 0] = 1.0
        targets[0, 3, 0] = 1.0
        hold_slots = torch.zeros((2, 16, constants.N_SLOTS, 4), dtype=torch.float32)
        hold_slots[0, 1, 0, 0] = 1.0
        hold_slots[0, 3, 0, 1] = 1.0
        hold_slots[0, 2, :, 2] = 1.0
        hold_slots[1, 4, 12, 3] = 1.0
        mask = torch.ones((2, 16), dtype=torch.float32)
        mask[:, 12:] = 0.0

        def _combined(
            z: torch.Tensor,
            hs_z: torch.Tensor,
            he_z: torch.Tensor,
            y: torch.Tensor,
            m: torch.Tensor,
            h: torch.Tensor,
            gw: torch.Tensor,
            pw: torch.Tensor,
            dm: torch.Tensor,
            ec: torch.Tensor,
        ) -> torch.Tensor:
            main = crit(
                z,
                y,
                m,
                grid_weights_3d=gw,
                slot_pos_weights_3d=pw,
                dice_slot_mask_3d=dm,
                soft_ece_centers_2d=ec,
                hold_slots=h,
            )
            aux = losses.compute_hold_event_loss(
                hs_z,
                he_z,
                h,
                m,
                grid_weights=gw,
                pos_weight=3.0,
                normalize_by_valid_beats=True,
                jump_neg_weight=4.0,
                end_loss_mult=1.5,
                slot_targets=y,
                end_active_loss_weight=1.0,
            )
            return main + 0.2 * aux

        eager_loss = _combined(
            logits_e,
            hs_e,
            he_e,
            targets,
            mask,
            hold_slots,
            crit._grid_weights_3d,
            crit._slot_pos_weights_3d,
            crit._dice_slot_mask_3d,
            crit._soft_ece_centers_2d,
        )
        eager_loss.backward()

        torch._dynamo.reset()
        explain = torch._dynamo.explain(_combined)(
            logits_c,
            hs_c,
            he_c,
            targets,
            mask,
            hold_slots,
            crit._grid_weights_3d,
            crit._slot_pos_weights_3d,
            crit._dice_slot_mask_3d,
            crit._soft_ece_centers_2d,
        )
        self.assertEqual(explain.graph_count, 1)
        self.assertEqual(explain.break_reasons, [])

        torch._dynamo.reset()
        compiled = torch.compile(_combined, backend="aot_eager", fullgraph=True)

        def _forbid_item(self_t: torch.Tensor) -> float:
            del self_t
            raise AssertionError("Compiled loss must not call .item()")

        with mock.patch.object(torch.Tensor, "item", new=_forbid_item):
            comp_loss = compiled(
                logits_c,
                hs_c,
                he_c,
                targets,
                mask,
                hold_slots,
                crit._grid_weights_3d,
                crit._slot_pos_weights_3d,
                crit._dice_slot_mask_3d,
                crit._soft_ece_centers_2d,
            )
        comp_loss.backward()

        torch.testing.assert_close(comp_loss, eager_loss, atol=1e-5, rtol=1e-5)
        assert logits_e.grad is not None and logits_c.grad is not None
        assert hs_e.grad is not None and hs_c.grad is not None
        assert he_e.grad is not None and he_c.grad is not None
        torch.testing.assert_close(logits_c.grad, logits_e.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(hs_c.grad, hs_e.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(he_c.grad, he_e.grad, atol=1e-5, rtol=1e-5)

    def test_trainer_wiring_with_and_without_hold_event_head(self) -> None:
        chart = _make_hold_chart(n_beats=12, with_context=True)
        report = _mock_report(0.5, 0.55)
        for use_hold_head in (True, False):
            with tempfile.TemporaryDirectory() as tmpdir:
                exp = config.ItgptExperimentConfig(
                    dataset=config.ItgptDatasetConfig(
                        training_index_path=str(pathlib.Path(tmpdir) / "missing.json"),
                        max_beats=constants.CHUNK_ALIGN,
                    ),
                    model=config.ItgptModelConfig(
                        d_model=16,
                        n_heads=4,
                        n_enc_layers=1,
                        cnn_hidden=4,
                        dropout_rate=0.0,
                        hold_event_head=use_hold_head,
                        hold_event_temporal_conv=use_hold_head,
                    ),
                    run=config.ItgptRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        validation_steps=1,
                        silence_negative_prob=0.5,
                        hold_event_loss_weight=0.25 if use_hold_head else 0.0,
                        hold_end_slot_pos_weight=2.0,
                        inside_hold_fp_neg_weight=2.0,
                        hold_event_jump_neg_weight=3.0 if use_hold_head else 1.0,
                        hold_event_end_loss_mult=1.5 if use_hold_head else 1.0,
                        hold_event_end_active_loss_weight=1.0 if use_hold_head else 0.0,
                        soft_ece_loss_weight=0.2 if use_hold_head else 0.0,
                        soft_ece_min_prob=0.15 if use_hold_head else 0.0,
                        soft_ece_max_prob=0.85 if use_hold_head else 1.0,
                        model_output_dir=str(pathlib.Path(tmpdir) / "models"),
                        callback_root_dir="",
                        model_name=f"hold_ctx_{use_hold_head}",
                        resume=False,
                    ),
                )
                with (
                    mock.patch(
                        "stepcovnet.stage1.trainers.datasets.load_split_charts",
                        return_value=[chart],
                        autospec=True,
                    ),
                    mock.patch(
                        "stepcovnet.stage1.trainers.evaluation.evaluate_slot48",
                        return_value=report,
                        autospec=True,
                    ),
                    mock.patch(
                        "stepcovnet.stage1.trainers.evaluation.report_as_dict",
                        side_effect=lambda r, *, weights: {
                            **r.as_dict(),
                            "weights": weights,
                        },
                        autospec=True,
                    ),
                ):
                    trained = trainers.train_placement(exp, device="cpu")
                self.assertEqual(trained.hold_event_head, use_hold_head)


if __name__ == "__main__":
    unittest.main()
