"""Tests for Stage-1 opt-in jump_event_head, loss, and Stage-2 jump prior."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.slot48 import dataset_cache as ddcl_cache
from stepcovnet.stage1 import config, evaluation, losses
from stepcovnet.stage1.models.baselines import encoders
from stepcovnet.stage1.trainers import loss_step, model_builder
from stepcovnet.stage2 import constants as s2_constants
from stepcovnet.stage2.evaluation.sampling import s1_priors


class JumpEventHeadTest(unittest.TestCase):
    def test_config_validation_requires_hold_event_head(self) -> None:
        with self.assertRaisesRegex(ValueError, "jump_event_head=True requires"):
            config.ItgptModelConfig(hold_event_head=False, jump_event_head=True)

        exp = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(training_index_path="dummy.json"),
            model=config.ItgptModelConfig(hold_event_head=True, jump_event_head=False),
            run=config.ItgptRunConfig(jump_event_loss_weight=0.25),
        )
        with self.assertRaisesRegex(ValueError, "jump_event_loss_weight > 0 requires"):
            loss_step.compute_loss_flags(exp)

    def test_hold_event_head_jump_branch_parity_and_loss_gradients(self) -> None:
        torch.manual_seed(7)
        head = encoders.ItgptHoldEventHead(
            32, 48, active_hold_head=True, jump_head=True
        )
        x = torch.randn(2, 4, 32, requires_grad=True)
        hs, he, act, jmp, delta = head.forward_all(x)
        self.assertIsNotNone(act)
        self.assertIsNotNone(jmp)
        assert jmp is not None
        self.assertEqual(tuple(jmp.shape), (2, 4, 48))
        self.assertTrue(torch.allclose(delta, torch.zeros_like(delta), atol=1e-6))
        self.assertLess(float(jmp.mean().item()), -3.0)

        hold_targets = torch.zeros(2, 4, 48, 4)
        hold_targets[:, :, 0, 3] = 1.0
        beat_mask = torch.ones(2, 4)
        loss = losses.compute_jump_event_loss(
            jmp, hold_targets, beat_mask, pos_weight=6.0, dice_weight=0.25
        )
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        assert head.jump_head is not None
        self.assertIsNotNone(head.jump_head.weight.grad)
        self.assertGreater(float(head.jump_head.weight.grad.abs().sum().item()), 0.0)

        with self.assertRaisesRegex(ValueError, ">= 4 channels"):
            losses.compute_jump_event_loss(
                jmp.detach(), hold_targets[..., :3], beat_mask
            )

        hs_f, he_f, act_f, delta_f = head.forward_full(x.detach())
        self.assertEqual(tuple(hs_f.shape), tuple(hs.shape))
        self.assertEqual(tuple(he_f.shape), tuple(he.shape))
        self.assertIsNotNone(act_f)
        self.assertEqual(tuple(delta_f.shape), tuple(delta.shape))

    def test_conformer_and_unet_deltanet_roundtrip_jump_event_head(self) -> None:
        inputs = {
            "audio": torch.randn(1, 4, 48, 16),
            "beat_mask": torch.ones(1, 4),
            "difficulty": torch.tensor([1.5]),
            "bpm": torch.tensor([140.0]),
        }
        for arch in ("conformer", "unet_deltanet", "stage1_axial_2d"):
            exp = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path="dummy.json",
                    audio_feature_type="mert",
                    n_frames_per_beat=48,
                ),
                model=config.ItgptModelConfig(
                    model_arch=arch,
                    d_model=32,
                    n_heads=2,
                    n_enc_layers=2,
                    hold_event_head=True,
                    hold_active_head=True,
                    jump_event_head=True,
                    use_subbeat_skip=False,
                ),
                run=config.ItgptRunConfig(
                    hold_event_loss_weight=0.25,
                    hold_active_loss_weight=0.25,
                    jump_event_loss_weight=0.25,
                ),
            )
            model = model_builder.build_model(exp, feature_dim=16)
            self.assertTrue(getattr(model, "jump_event_head", False))
            cfg = model.model_config()
            self.assertTrue(cfg.get("jump_event_head"))
            rebuilt = type(model)(**{k: v for k, v in cfg.items() if k != "arch"})
            self.assertTrue(rebuilt.jump_event_head)
            logits, aux = model.forward_with_aux(inputs)
            self.assertEqual(tuple(logits.shape), (1, 4, 48))
            self.assertIsNotNone(aux)
            assert aux is not None
            self.assertIn("jump_logits", aux)
            self.assertEqual(tuple(aux["jump_logits"].shape), (1, 4, 48))
            flags = loss_step.compute_loss_flags(exp)
            self.assertTrue(flags.use_jump_event)
            self.assertTrue(flags.include_hold_context_targets)

    def test_s1_jump_prior_shifts_jump_classes_only(self) -> None:
        probs = np.array([0.85, 0.15], dtype=np.float32)
        d0 = s1_priors.compute_s1_jump_prior_delta(probs, 0, alpha=2.0, center=0.5)
        self.assertAlmostEqual(d0, 0.70, places=5)
        self.assertEqual(
            s1_priors.compute_s1_jump_prior_delta(probs, 0, alpha=0.0), 0.0
        )
        logits = np.zeros(s2_constants.N_ARROW_CLASSES, dtype=np.float32)
        shifted = s1_priors.apply_s1_jump_prior(logits, d0)
        self.assertTrue(np.allclose(shifted[s2_constants.IS_JUMP_CLASS], d0, atol=1e-6))
        self.assertTrue(
            np.allclose(shifted[~s2_constants.IS_JUMP_CLASS], 0.0, atol=1e-6)
        )

    def test_evaluate_slot48_and_holds_populates_jump_metrics_and_aux(self) -> None:
        torch.manual_seed(11)
        exp = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="mert",
                n_frames_per_beat=48,
            ),
            model=config.ItgptModelConfig(
                model_arch="conformer",
                d_model=32,
                n_heads=2,
                n_enc_layers=2,
                hold_event_head=True,
                hold_active_head=True,
                jump_event_head=True,
                use_subbeat_skip=False,
            ),
        )
        model = model_builder.build_model(exp, feature_dim=16)
        slots = np.zeros((4, 48), dtype=np.float32)
        slots[0, 0] = 1.0
        slots[1, 24] = 1.0
        hold_start = np.zeros((4, 48), dtype=np.float32)
        hold_start[0, 0] = 1.0
        hold_end = np.zeros((4, 48), dtype=np.float32)
        hold_end[1, 0] = 1.0
        jump_slots = np.zeros((4, 48), dtype=np.float32)
        jump_slots[0, 0] = 1.0
        chart = ddcl_cache.DdclChart(
            song_key="pack/song_a",
            difficulty="challenge",
            meter=12,
            beat_audio=np.random.randn(4, 48, 16).astype(np.float32),
            stream=np.tile(np.array([12.0, 140.0], dtype=np.float32), (4, 1)),
            slots=slots,
            memlen=0,
            hold_start_slots=hold_start,
            hold_end_slots=hold_end,
            jump_slots=jump_slots,
        )
        out_aux: dict[str, list[np.ndarray]] = {}
        _, hs, he = evaluation.predict_charts_slots_and_holds(
            model,
            [chart],
            max_beats=8,
            include_hold_probs=True,
            out_aux=out_aux,
        )
        self.assertIsNotNone(hs)
        self.assertIsNotNone(he)
        self.assertIn("jump_probs", out_aux)
        self.assertEqual(tuple(out_aux["jump_probs"][0].shape), (4, 48))

        _, hold_metrics = evaluation.evaluate_slot48_and_holds(
            model, [chart], max_beats=8
        )
        self.assertIn("jump_f1", hold_metrics)
        self.assertIn("jump_auroc", hold_metrics)
        self.assertIn("jump_f1_max", hold_metrics)


if __name__ == "__main__":
    unittest.main()
