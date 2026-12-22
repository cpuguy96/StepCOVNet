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

    def test_kd_density_gate_attenuates_low_density_without_rescaling_denom(
        self,
    ) -> None:
        def _build_exp(
            low: float, high: float, min_scale: float = 0.0
        ) -> config.ItgptExperimentConfig:
            return config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path="dummy.json",
                    max_beats=64,
                    difficulty_source="density",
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
                    kd_density_gate_low=low,
                    kd_density_gate_high=high,
                    kd_density_gate_min_scale=min_scale,
                ),
            )

        exp_pure = _build_exp(0.0, 0.0)
        exp_pure = config.ItgptExperimentConfig(
            dataset=exp_pure.dataset,
            model=exp_pure.model,
            run=config.ItgptRunConfig(epoch=1, kd_loss_weight=0.0),
        )
        exp_full = _build_exp(0.0, 0.0)
        exp_gated = _build_exp(0.6, 1.8, 0.0)
        exp_min = _build_exp(0.6, 1.8, 0.25)

        mdl = model_builder.build_model(exp_gated)
        crit = models.ItgptPlacementLoss(normalize_by_valid_beats=True)
        bufs = loss_step.build_criterion_buffers(crit, mdl)

        def _make_call(exp: config.ItgptExperimentConfig):
            return loss_step.build_step_callables(
                mdl,
                crit,
                loss_step.compute_loss_flags(exp),
                target_device=torch.device("cpu"),
                eval_model=mdl,
                forward_logits_fn=mdl.forward_logits,
                forward_aux_fn=mdl.forward_with_aux,
                forward_hold_fn=None,
                buffers=bufs,
            )

        c_pure = _make_call(exp_pure)
        c_full = _make_call(exp_full)
        c_gated = _make_call(exp_gated)
        c_min = _make_call(exp_min)

        logits = torch.zeros((2, 4, 48), dtype=torch.float32)
        slots = torch.zeros((2, 4, 48), dtype=torch.float32)
        slots[:, :, 0] = 1.0
        mask = torch.ones((2, 4), dtype=torch.float32)
        teacher_probs = torch.full((2, 4, 48), 0.85, dtype=torch.float32)

        pure_loss = float(
            c_pure.loss_from_outputs_fn(
                logits, None, slots, mask, None, teacher_probs, mask
            ).item()
        )
        full_loss = float(
            c_full.loss_from_outputs_fn(
                logits, None, slots, mask, None, teacher_probs, mask
            ).item()
        )
        # All charts below low -> KD must be exactly 0 (matching pure GT)
        low_dens = torch.tensor([0.3, 0.6], dtype=torch.float32)
        gated_low = float(
            c_gated.loss_from_outputs_fn(
                logits,
                None,
                slots,
                mask,
                None,
                teacher_probs,
                mask,
                batch_chart_density=low_dens,
            ).item()
        )
        self.assertAlmostEqual(gated_low, pure_loss, places=6)

        # All charts at midpoint (1.2 -> scale 0.5): KD must be exactly 0.5x full KD
        # (proves denominator is NOT rescaled by chart_kd_scale!)
        mid_dens = torch.tensor([1.2, 1.2], dtype=torch.float32)
        gated_mid = float(
            c_gated.loss_from_outputs_fn(
                logits,
                None,
                slots,
                mask,
                None,
                teacher_probs,
                mask,
                batch_chart_density=mid_dens,
            ).item()
        )
        expected_mid = pure_loss + 0.5 * (full_loss - pure_loss)
        self.assertAlmostEqual(gated_mid, expected_mid, places=5)

        # All charts >= high -> exact parity with full KD
        high_dens = torch.tensor([1.8, 2.5], dtype=torch.float32)
        gated_high = float(
            c_gated.loss_from_outputs_fn(
                logits,
                None,
                slots,
                mask,
                None,
                teacher_probs,
                mask,
                batch_chart_density=high_dens,
            ).item()
        )
        self.assertAlmostEqual(gated_high, full_loss, places=5)

        # min_scale=0.25 at low density -> exactly 0.25x full KD
        min_low = float(
            c_min.loss_from_outputs_fn(
                logits,
                None,
                slots,
                mask,
                None,
                teacher_probs,
                mask,
                batch_chart_density=low_dens,
            ).item()
        )
        self.assertAlmostEqual(
            min_low, pure_loss + 0.25 * (full_loss - pure_loss), places=5
        )

    def test_all_aux_and_timing_losses_plus_tpu_callables(self) -> None:
        import types
        from unittest import mock

        from stepcovnet import runtime

        exp = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="mert",
                n_frames_per_beat=24,
                max_beats=64,
                difficulty_source="density",
            ),
            model=config.ItgptModelConfig(
                model_arch="conformer",
                d_model=16,
                n_heads=2,
                n_enc_layers=1,
                cnn_hidden=4,
                hold_event_head=True,
                hold_active_head=True,
                jump_event_head=True,
                subslot_offset_head=True,
                use_hold_duration_head=True,
                use_global_song_style=True,
            ),
            run=config.ItgptRunConfig(
                epoch=1,
                hold_end_slot_pos_weight=2.0,
                low_density_pos_boost=1.5,
                kd_loss_weight=0.2,
                kd_density_gate_low=0.5,
                kd_density_gate_high=2.0,
                timing_kernel_dice_weight=0.1,
                timing_emd_loss_weight=0.1,
                timing_peak_sharpness_weight=0.1,
                timing_local_ce_weight=0.1,
                subslot_offset_loss_weight=0.1,
                hold_dur_loss_weight=0.1,
                draft_slot_loss_weight=0.1,
                rdrop_kl_weight=0.0,
            ),
        )
        import dataclasses

        flags = dataclasses.replace(
            loss_step.compute_loss_flags(exp),
            self_cond_prob=0.5,
            self_cond_phrase_block_prob=0.35,
            self_cond_hard_anchor_prob=0.25,
            beat_grid_jitter_max_frames=1,
        )
        mdl = model_builder.build_model(exp, feature_dim=16)
        crit = models.ItgptPlacementLoss(normalize_by_valid_beats=False)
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
        self.assertIsNotNone(callables.beat_grid_jitter_fn)
        assert callables.beat_grid_jitter_fn is not None
        logits = torch.zeros((2, 4, 48), dtype=torch.float32, requires_grad=True)
        slots = torch.zeros((2, 4, 48), dtype=torch.float32)
        slots[0, 0, 0] = 1.0
        mask = torch.ones((2, 4), dtype=torch.float32)
        hold_slots = torch.zeros((2, 4, 48, 4), dtype=torch.float32)
        hold_slots[0, 0, 0, 0] = 1.0
        hold_slots[0, 0, 0, 3] = 1.0
        from stepcovnet.core import hold_duration

        aux = {
            "active_hold_logits": torch.zeros((2, 4, 48)),
            "jump_logits": torch.zeros((2, 4, 48)),
            "draft_slot_logits": torch.zeros((2, 4, 48)),
            "subslot_offset": torch.zeros((2, 4, 48)),
            "hold_dur_logits": torch.zeros(
                (2, 4, 48, hold_duration.HOLD_DUR_NUM_BUCKETS)
            ),
        }
        hd_targets = torch.full((2, 4, 48), -100, dtype=torch.long)
        hd_targets[0, 0, 0] = 1
        loss = callables.loss_from_outputs_fn(
            logits,
            aux,
            slots,
            mask,
            hold_slots,
            torch.full((2, 4, 48), 0.2),
            mask,
            batch_subslot_offsets=torch.zeros((2, 4, 48)),
            batch_hold_dur_targets=hd_targets,
            batch_chart_density=None,
        )
        self.assertEqual(loss.ndim, 0)

        # Call self_cond_step_fn with phrase_block_prob & hard_anchor_prob > 0 and == 0.
        dp_out, _ = callables.self_cond_step_fn(
            torch.zeros((2, 4, 48)),
            {"audio": torch.ones((2, 4, 24, 16))},
        )
        self.assertEqual(dp_out.shape, (2, 4, 48))
        c_sc_zero = loss_step.build_step_callables(
            mdl,
            crit,
            dataclasses.replace(
                flags,
                self_cond_phrase_block_prob=0.0,
                self_cond_hard_anchor_prob=0.0,
            ),
            target_device=torch.device("cpu"),
            eval_model=mdl,
            forward_logits_fn=mdl.forward_logits,
            forward_aux_fn=mdl.forward_with_aux,
            forward_hold_fn=None,
            buffers=bufs,
        )
        dp_zero, _ = c_sc_zero.self_cond_step_fn(
            torch.zeros((2, 4, 48)),
            {"audio": torch.ones((2, 4, 24, 16))},
        )
        self.assertEqual(dp_zero.shape, (2, 4, 48))

        # Call jitter step & TPU compile branch (757-771, 783-799).
        callables.beat_grid_jitter_fn(
            {"audio": torch.zeros((2, 4, 24, 16))},
            torch.zeros((2, 4, 48)),
            slots,
        )
        with mock.patch.object(
            runtime,
            "compile_tpu_callable",
            side_effect=lambda fn, dev: fn,
            autospec=True,
        ):
            tpu_dev = types.SimpleNamespace(type="tpu")
            tpu_c = loss_step.build_step_callables(
                mdl,
                crit,
                flags,
                target_device=tpu_dev,  # type: ignore[arg-type]
                eval_model=mdl,
                forward_logits_fn=mdl.forward_logits,
                forward_aux_fn=mdl.forward_with_aux,
                forward_hold_fn=None,
                buffers=bufs,
            )
            self.assertIsNotNone(tpu_c.forward_and_loss_fn)
            # Call TPU forward_and_loss_fn (687) with aux forward enabled.
            loss_tpu = tpu_c.forward_and_loss_fn(
                {
                    "audio": torch.zeros((2, 4, 24, 16)),
                    "bpm": torch.tensor([[120.0], [120.0]]),
                    "difficulty": torch.tensor([[1.0], [1.0]]),
                    "song_progress": torch.zeros((2, 4, 2)),
                },
                slots,
                mask,
                hold_slots,
                torch.full((2, 4, 48), 0.2),
                mask,
                None,
                None,
                batch_subslot_offsets=torch.zeros((2, 4, 48)),
                batch_hold_dur_targets=hd_targets,
            )
            self.assertEqual(loss_tpu.ndim, 0)

        # Validation errors for hold_active_loss_weight / jump_event_loss_weight (166, 174).
        bad_ha = config.ItgptExperimentConfig(
            dataset=exp.dataset,
            model=config.ItgptModelConfig(
                model_arch="conformer",
                d_model=16,
                n_heads=2,
                n_enc_layers=1,
                cnn_hidden=4,
            ),
            run=config.ItgptRunConfig(epoch=1, hold_active_loss_weight=0.5),
        )
        with self.assertRaisesRegex(ValueError, "hold_active_head"):
            loss_step.compute_loss_flags(bad_ha)
        bad_je = config.ItgptExperimentConfig(
            dataset=exp.dataset,
            model=bad_ha.model,
            run=config.ItgptRunConfig(epoch=1, jump_event_loss_weight=0.5),
        )
        with self.assertRaisesRegex(ValueError, "jump_event_head"):
            loss_step.compute_loss_flags(bad_je)

        # hold_active + jump_event + normalize_by_valid_beats=True draft loss (453, 471, 579).
        flags_hj = dataclasses.replace(
            flags,
            use_hold_active=True,
            hold_active_loss_weight=0.2,
            use_jump_event=True,
            jump_event_loss_weight=0.2,
        )
        crit_norm = models.ItgptPlacementLoss(normalize_by_valid_beats=True)
        bufs_norm = loss_step.build_criterion_buffers(crit_norm, mdl)
        call_hj = loss_step.build_step_callables(
            mdl,
            crit_norm,
            flags_hj,
            target_device=torch.device("cpu"),
            eval_model=mdl,
            forward_logits_fn=mdl.forward_logits,
            forward_aux_fn=mdl.forward_with_aux,
            forward_hold_fn=None,
            buffers=bufs_norm,
        )
        loss_hj = call_hj.loss_from_outputs_fn(
            logits,
            aux,
            slots,
            mask,
            hold_slots,
            torch.full((2, 4, 48), 0.2),
            mask,
            batch_subslot_offsets=torch.zeros((2, 4, 48)),
            batch_hold_dur_targets=hd_targets,
        )
        self.assertEqual(loss_hj.ndim, 0)
