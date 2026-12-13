from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.stage1 import constants, trainers
from stepcovnet.stage1.models.baselines import encoders
from stepcovnet.stage1.models.baselines import itgpt as models


class ItgptModelsHeadsLossesTest(unittest.TestCase):
    """Aux loss, song progress conditioning, and hold event head tests."""

    def test_placement_loss_fine_subdiv_dice_selectivity_and_zero_gating(self) -> None:
        with self.assertRaises(ValueError):
            models.ItgptPlacementLoss(dice_slot_scope="unknown")

        rng = np.random.default_rng(456)
        logits_data = rng.standard_normal((1, 4, constants.N_SLOTS)).astype(np.float32)
        mask = torch.tensor([[1.0, 1.0, 0.0, 0.0]], dtype=torch.float32)

        bce_fn = models.ItgptPlacementLoss(label_smoothing=0.01, dice_loss_weight=0.0)
        fine_fn = models.ItgptPlacementLoss(
            label_smoothing=0.01,
            dice_loss_weight=0.05,
            dice_slot_scope="fine_subdiv",
        )

        # Case 1: Sparse chart with only quarter (0) and 8th (24) steps -> zero fine Dice.
        sparse_targets = torch.zeros((1, 4, constants.N_SLOTS), dtype=torch.float32)
        sparse_targets[0, 0, 0] = 1.0
        sparse_targets[0, 1, 24] = 1.0
        logits_bce = torch.tensor(logits_data, requires_grad=True)
        logits_fine = torch.tensor(logits_data, requires_grad=True)
        loss_bce = bce_fn(logits_bce, sparse_targets, mask)
        loss_fine = fine_fn(logits_fine, sparse_targets, mask)
        self.assertAlmostEqual(
            float(loss_fine.detach().item()), float(loss_bce.detach().item()), places=6
        )
        loss_bce.backward()
        loss_fine.backward()
        assert logits_bce.grad is not None and logits_fine.grad is not None
        np.testing.assert_allclose(
            logits_fine.grad.numpy(), logits_bce.grad.numpy(), atol=1e-6
        )

        # Case 2: Chart with 16th_off (12) + 24th (16) steps -> only fine slots change.
        dense_targets = sparse_targets.clone()
        dense_targets[0, 0, 12] = 1.0
        dense_targets[0, 1, 16] = 1.0
        logits_bce2 = torch.tensor(logits_data, requires_grad=True)
        logits_fine2 = torch.tensor(logits_data, requires_grad=True)
        loss_bce2 = bce_fn(logits_bce2, dense_targets, mask)
        loss_fine2 = fine_fn(logits_fine2, dense_targets, mask)
        self.assertGreater(
            float(loss_fine2.detach().item()), float(loss_bce2.detach().item())
        )
        loss_bce2.backward()
        loss_fine2.backward()
        assert logits_bce2.grad is not None and logits_fine2.grad is not None
        diff = torch.abs(logits_fine2.grad - logits_bce2.grad)
        fine_set = set(constants.INDICES_FINE_SUBDIV)
        non_fine = [i for i in range(constants.N_SLOTS) if i not in fine_set]
        # Quarter, 8th, and all other non-fine slots must have zero Dice gradient delta.
        self.assertEqual(float(torch.max(diff[:, :, non_fine]).item()), 0.0)
        # Fine subdivision slots on real beats must receive non-zero Dice gradient.
        self.assertGreater(
            float(torch.max(diff[:, :2, list(constants.INDICES_FINE_SUBDIV)]).item()),
            0.0,
        )
        # Padded beats must have exact zero gradient.
        self.assertEqual(
            float(torch.max(torch.abs(logits_fine2.grad[:, 2:, :])).item()), 0.0
        )

    def test_placement_loss_bce_pos_weight_baseline_shift_and_validation(self) -> None:
        with self.assertRaises(ValueError):
            models.ItgptPlacementLoss(bce_pos_weight=0.0)
        with self.assertRaises(ValueError):
            models.ItgptPlacementLoss(bce_pos_weight=-1.0)

        rng = np.random.default_rng(77)
        logits_data = rng.standard_normal((1, 4, constants.N_SLOTS)).astype(np.float32)
        targets = torch.zeros((1, 4, constants.N_SLOTS), dtype=torch.float32)
        targets[0, 0, 0] = 1.0
        targets[0, 1, 24] = 1.0
        mask = torch.tensor([[1.0, 1.0, 0.0, 0.0]], dtype=torch.float32)

        base_fn = models.ItgptPlacementLoss(label_smoothing=0.01, dice_loss_weight=0.05)
        unit_pw_fn = models.ItgptPlacementLoss(
            label_smoothing=0.01, dice_loss_weight=0.05, bce_pos_weight=1.0
        )
        logits_a = torch.tensor(logits_data, requires_grad=True)
        logits_b = torch.tensor(logits_data, requires_grad=True)
        loss_a = base_fn(logits_a, targets, mask)
        loss_b = unit_pw_fn(logits_b, targets, mask)
        self.assertTrue(torch.equal(loss_a, loss_b))
        loss_a.backward()
        loss_b.backward()
        assert logits_a.grad is not None and logits_b.grad is not None
        self.assertTrue(torch.equal(logits_a.grad, logits_b.grad))

        # bce_pos_weight > 1.0 increases positive-slot loss and pulls logits upward.
        pw_fn = models.ItgptPlacementLoss(
            label_smoothing=0.01, dice_loss_weight=0.05, bce_pos_weight=1.35
        )
        logits_c = torch.tensor(logits_data, requires_grad=True)
        loss_c = pw_fn(logits_c, targets, mask)
        self.assertGreater(float(loss_c.detach().item()), float(loss_a.detach().item()))
        loss_c.backward()
        assert logits_c.grad is not None
        self.assertLess(float(logits_c.grad[0, 0, 0]), float(logits_a.grad[0, 0, 0]))
        # Negative slots have identical BCE gradient (only Dice denom/target term is unchanged).
        # Compare gradient-descent updated logits on positive slots.
        updated_a = logits_data - 0.1 * logits_a.grad.numpy()
        updated_c = logits_data - 0.1 * logits_c.grad.numpy()
        self.assertGreater(float(updated_c[0, 0, 0]), float(updated_a[0, 0, 0]))
        self.assertGreater(float(updated_c[0, 1, 24]), float(updated_a[0, 1, 24]))

        # On all-zero targets without label smoothing, pos_weight > 1.0 leaves loss unchanged.
        neg_base = models.ItgptPlacementLoss(label_smoothing=0.0, dice_loss_weight=0.0)
        neg_pw = models.ItgptPlacementLoss(
            label_smoothing=0.0, dice_loss_weight=0.0, bce_pos_weight=1.35
        )
        zero_targets = torch.zeros_like(targets)
        self.assertTrue(
            torch.equal(
                neg_base(torch.tensor(logits_data), zero_targets, mask),
                neg_pw(torch.tensor(logits_data), zero_targets, mask),
            )
        )

    def test_bernoulli_rdrop_kl_symmetry_stability_and_masking(self) -> None:
        torch.manual_seed(41)
        z1 = torch.randn(2, 8, constants.N_SLOTS, requires_grad=True)
        z2 = torch.randn(2, 8, constants.N_SLOTS, requires_grad=True)
        mask = torch.zeros((2, 8), dtype=torch.float32)
        mask[0, :5] = 1.0
        mask[1, :3] = 1.0

        kl_zero = models.compute_bernoulli_rdrop_kl(z1, z1.detach(), mask)
        self.assertAlmostEqual(float(kl_zero.item()), 0.0, places=6)

        kl_12 = models.compute_bernoulli_rdrop_kl(z1, z2, mask)
        kl_21 = models.compute_bernoulli_rdrop_kl(z2, z1, mask)
        self.assertGreater(float(kl_12.item()), 0.0)
        torch.testing.assert_close(kl_12, kl_21, atol=1e-6, rtol=1e-6)
        kl_12.backward()
        assert z1.grad is not None and z2.grad is not None
        self.assertTrue(torch.isfinite(z1.grad).all())
        self.assertTrue(torch.isfinite(z2.grad).all())

        # Masked tail beats do not contribute.
        z1_tail = z1.detach().clone()
        z2_tail = z2.detach().clone()
        z1_tail[0, 5:] += 20.0
        z2_tail[1, 3:] -= 20.0
        kl_tail = models.compute_bernoulli_rdrop_kl(z1_tail, z2_tail, mask)
        torch.testing.assert_close(kl_12.detach(), kl_tail, atol=1e-6, rtol=1e-6)

        # Extreme logits stay finite.
        ext1 = torch.full((1, 4, constants.N_SLOTS), 30.0, requires_grad=True)
        ext2 = torch.full((1, 4, constants.N_SLOTS), -30.0, requires_grad=True)
        kl_ext = models.compute_bernoulli_rdrop_kl(
            ext1, ext2, torch.ones((1, 4)), normalize_by_valid_beats=True
        )
        self.assertTrue(torch.isfinite(kl_ext).item())
        kl_ext.backward()
        assert ext1.grad is not None and ext2.grad is not None
        self.assertTrue(torch.isfinite(ext1.grad).all())
        self.assertTrue(torch.isfinite(ext2.grad).all())

    def test_song_progress_conditioning_zero_init_behavior_and_reload(self) -> None:
        n_beats = constants.CHUNK_ALIGN
        feature_dim = 12
        runtime.set_seed(0)
        base_model = models.build_itgpt_placement_model(
            d_model=32,
            n_heads=4,
            n_enc_layers=1,
            dropout_rate=0.0,
            max_beats=n_beats,
            audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
            n_frames_per_beat=constants.CNN_FRAMES_OUT,
            feature_dim=feature_dim,
        )
        runtime.set_seed(0)
        prog_model = models.build_itgpt_placement_model(
            d_model=32,
            n_heads=4,
            n_enc_layers=1,
            dropout_rate=0.0,
            max_beats=n_beats,
            audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
            n_frames_per_beat=constants.CNN_FRAMES_OUT,
            feature_dim=feature_dim,
            use_song_progress=True,
        )
        self.assertFalse(base_model.use_song_progress)
        self.assertIsNone(base_model.song_progress_proj)
        self.assertTrue(prog_model.use_song_progress)
        self.assertIsNotNone(prog_model.song_progress_proj)

        prog_state = prog_model.state_dict()
        for key, value in base_model.state_dict().items():
            prog_state[key] = value.clone()
        prog_model.load_state_dict(prog_state)

        frac = torch.arange(n_beats, dtype=torch.float32) / float(n_beats - 1)
        progress = torch.stack([frac, 1.0 - frac], dim=-1).unsqueeze(0)
        rng = np.random.default_rng(91)
        inputs = {
            "audio": torch.as_tensor(
                rng.standard_normal(
                    (1, n_beats, constants.CNN_FRAMES_OUT, feature_dim)
                ).astype(np.float32)
            ),
            "bpm": torch.tensor([[140.0]], dtype=torch.float32),
            "difficulty": torch.tensor([[2.0]], dtype=torch.float32),
            "song_progress": progress,
        }
        base_model.eval()
        prog_model.eval()
        with torch.no_grad():
            base_logits = base_model.forward_logits(inputs).numpy()
            prog_init_logits = prog_model.forward_logits(inputs).numpy()
        np.testing.assert_allclose(prog_init_logits, base_logits, atol=1e-6)

        assert prog_model.song_progress_proj is not None
        with torch.no_grad():
            prog_model.song_progress_proj.weight[:, 0].fill_(0.5)
            prog_model.song_progress_proj.weight[:, 1].fill_(-0.5)
            flipped_inputs = {**inputs, "song_progress": progress.flip(dims=[2])}
            logits_fwd = prog_model.forward_logits(inputs).numpy()
            logits_flip = prog_model.forward_logits(flipped_inputs).numpy()
            fallback_logits = prog_model.forward_logits(
                {k: v for k, v in inputs.items() if k != "song_progress"}
            ).numpy()
        self.assertGreater(float(np.max(np.abs(logits_fwd - logits_flip))), 1e-4)
        np.testing.assert_allclose(logits_fwd, fallback_logits, atol=1e-6)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = trainers.save_checkpoint(
                prog_model, pathlib.Path(tmpdir) / "song_prog.pt"
            )
            reloaded = trainers.load_placement_model(ckpt, device="cpu")
            self.assertTrue(reloaded.use_song_progress)
            self.assertEqual(reloaded.model_config()["use_song_progress"], True)
            with torch.no_grad():
                reloaded_logits = reloaded.forward_logits(inputs).numpy()
        np.testing.assert_allclose(logits_fwd, reloaded_logits, atol=1e-5)

    def test_hold_event_head_zero_init_loss_and_roundtrip(self) -> None:
        n_beats = constants.CHUNK_ALIGN
        feature_dim = 16
        runtime.set_seed(0)
        base_model = models.build_itgpt_placement_model(
            d_model=32,
            n_heads=4,
            n_enc_layers=1,
            dropout_rate=0.0,
            max_beats=n_beats,
            audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
            n_frames_per_beat=constants.CNN_FRAMES_OUT,
            feature_dim=feature_dim,
            hold_event_head=False,
        )
        runtime.set_seed(0)
        hold_model = models.build_itgpt_placement_model(
            d_model=32,
            n_heads=4,
            n_enc_layers=1,
            dropout_rate=0.0,
            max_beats=n_beats,
            audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
            n_frames_per_beat=constants.CNN_FRAMES_OUT,
            feature_dim=feature_dim,
            hold_event_head=True,
        )
        state = hold_model.state_dict()
        for key, value in base_model.state_dict().items():
            state[key] = value.clone()
        hold_model.load_state_dict(state)

        rng = np.random.default_rng(19)
        inputs = {
            "audio": torch.as_tensor(
                rng.standard_normal(
                    (1, n_beats, constants.CNN_FRAMES_OUT, feature_dim)
                ).astype(np.float32)
            ),
            "bpm": torch.tensor([[135.0]], dtype=torch.float32),
            "difficulty": torch.tensor([[2.0]], dtype=torch.float32),
        }
        base_model.eval()
        hold_model.eval()
        with torch.no_grad():
            base_logits = base_model.forward_logits(inputs).numpy()
            hold_logits, aux = hold_model.forward_with_aux(inputs)
            p_any, p_hs, p_he = hold_model.forward_with_hold_probs(inputs)
        np.testing.assert_allclose(hold_logits.numpy(), base_logits, atol=1e-6)
        assert aux is not None
        self.assertEqual(tuple(aux["hold_start_logits"].shape), (1, n_beats, 48))
        self.assertEqual(tuple(aux["hold_end_logits"].shape), (1, n_beats, 48))
        assert p_hs is not None and p_he is not None
        self.assertEqual(tuple(p_any.shape), (1, n_beats, 48))
        self.assertTrue(bool((p_hs >= 0.0).all() and (p_hs <= 1.0).all()))
        self.assertTrue(bool((p_he >= 0.0).all() and (p_he <= 1.0).all()))

        hold_targets = torch.zeros(
            (1, n_beats, constants.N_SLOTS, 2), dtype=torch.float32
        )
        hold_targets[0, 1, 0, 0] = 1.0
        hold_targets[0, 3, 0, 1] = 1.0
        mask = torch.ones((1, n_beats), dtype=torch.float32)
        mask[0, -8:] = 0.0
        hold_model.train()
        hold_model.zero_grad()
        _, aux_tr = hold_model.forward_with_aux(inputs)
        assert aux_tr is not None
        loss = models.compute_hold_event_loss(
            aux_tr["hold_start_logits"],
            aux_tr["hold_end_logits"],
            hold_targets,
            mask,
            pos_weight=3.0,
        )
        self.assertTrue(np.isfinite(float(loss.detach().item())))
        self.assertGreater(float(loss.detach().item()), 0.0)
        loss.backward()
        assert hold_model.hold_event is not None
        assert hold_model.hold_event.hold_start_head.weight.grad is not None
        assert hold_model.hold_event.hold_end_head.weight.grad is not None
        self.assertGreater(
            float(hold_model.hold_event.hold_start_head.weight.grad.abs().max().item()),
            0.0,
        )
        self.assertGreater(
            float(hold_model.hold_event.hold_end_head.weight.grad.abs().max().item()),
            0.0,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = trainers.save_checkpoint(
                hold_model, pathlib.Path(tmpdir) / "hold_event.pt"
            )
            reloaded = trainers.load_placement_model(ckpt, device="cpu")
            self.assertTrue(reloaded.hold_event_head)
            self.assertFalse(reloaded.hold_event_temporal_conv)
            self.assertIsNotNone(reloaded.hold_event)

    def test_hold_event_head_temporal_conv_dice_and_prior_bias(self) -> None:
        n_beats = constants.CHUNK_ALIGN
        feature_dim = 16
        runtime.set_seed(0)
        base_model = models.build_itgpt_placement_model(
            d_model=32,
            n_heads=4,
            n_enc_layers=1,
            dropout_rate=0.0,
            max_beats=n_beats,
            audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
            n_frames_per_beat=constants.CNN_FRAMES_OUT,
            feature_dim=feature_dim,
            hold_event_head=False,
        )
        runtime.set_seed(0)
        hold_model = models.build_itgpt_placement_model(
            d_model=32,
            n_heads=4,
            n_enc_layers=1,
            dropout_rate=0.0,
            max_beats=n_beats,
            audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
            n_frames_per_beat=constants.CNN_FRAMES_OUT,
            feature_dim=feature_dim,
            hold_event_head=True,
            hold_event_temporal_conv=True,
        )
        assert hold_model.hold_event is not None
        assert hold_model.hold_event.hold_start_head.bias is not None
        assert hold_model.hold_event.hold_end_head.bias is not None
        self.assertLess(
            float(hold_model.hold_event.hold_start_head.bias.max().item()), -3.0
        )
        self.assertLess(
            float(hold_model.hold_event.hold_end_head.bias.max().item()), -3.0
        )
        state = hold_model.state_dict()
        for key, value in base_model.state_dict().items():
            state[key] = value.clone()
        hold_model.load_state_dict(state)

        rng = np.random.default_rng(23)
        inputs = {
            "audio": torch.as_tensor(
                rng.standard_normal(
                    (1, n_beats, constants.CNN_FRAMES_OUT, feature_dim)
                ).astype(np.float32)
            ),
            "bpm": torch.tensor([[135.0]], dtype=torch.float32),
            "difficulty": torch.tensor([[2.0]], dtype=torch.float32),
        }
        base_model.eval()
        hold_model.eval()
        with torch.no_grad():
            base_logits = base_model.forward_logits(inputs).numpy()
            hold_logits = hold_model.forward_logits(inputs).numpy()
        np.testing.assert_allclose(hold_logits, base_logits, atol=1e-6)

        hold_targets = torch.zeros(
            (1, n_beats, constants.N_SLOTS, 2), dtype=torch.float32
        )
        hold_targets[0, 1, 0, 0] = 1.0
        hold_targets[0, 4, 0, 1] = 1.0
        mask = torch.ones((1, n_beats), dtype=torch.float32)
        mask[0, -8:] = 0.0

        hold_model.train()
        hold_model.zero_grad()
        _, aux_tr = hold_model.forward_with_aux(inputs)
        assert aux_tr is not None
        loss_bce = models.compute_hold_event_loss(
            aux_tr["hold_start_logits"],
            aux_tr["hold_end_logits"],
            hold_targets,
            mask,
            pos_weight=6.0,
            dice_weight=0.0,
        )
        loss_dice = models.compute_hold_event_loss(
            aux_tr["hold_start_logits"],
            aux_tr["hold_end_logits"],
            hold_targets,
            mask,
            pos_weight=6.0,
            dice_weight=0.25,
        )
        self.assertGreater(
            float(loss_dice.detach().item()), float(loss_bce.detach().item())
        )
        loss_zero_targets = models.compute_hold_event_loss(
            aux_tr["hold_start_logits"],
            aux_tr["hold_end_logits"],
            torch.zeros_like(hold_targets),
            mask,
            pos_weight=6.0,
            dice_weight=0.25,
        )
        self.assertTrue(np.isfinite(float(loss_zero_targets.detach().item())))

        loss_dice.backward()
        assert hold_model.hold_event.temporal_conv is not None
        assert hold_model.hold_event.temporal_conv.weight.grad is not None
        self.assertGreater(
            float(hold_model.hold_event.temporal_conv.weight.grad.abs().max().item()),
            0.0,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = trainers.save_checkpoint(
                hold_model, pathlib.Path(tmpdir) / "hold_v2.pt"
            )
            reloaded = trainers.load_placement_model(ckpt, device="cpu")
            self.assertTrue(reloaded.hold_event_temporal_conv)
            self.assertEqual(reloaded.model_config()["hold_event_temporal_conv"], True)
            assert reloaded.hold_event is not None
            self.assertIsNotNone(reloaded.hold_event.temporal_conv)

    def test_encoders_forward_with_hold_probs_helper(self) -> None:
        n_beats = constants.CHUNK_ALIGN
        inputs = {
            "audio": torch.zeros(
                (
                    1,
                    n_beats,
                    constants.N_FRAMES_PER_BEAT,
                    constants.N_MELS,
                    constants.N_CHANNELS,
                ),
                dtype=torch.float32,
            ),
            "bpm": torch.tensor([[120.0]], dtype=torch.float32),
            "difficulty": torch.tensor([[8.0]], dtype=torch.float32),
        }
        base = models.build_itgpt_placement_model(
            d_model=16, n_heads=2, n_enc_layers=1, dropout_rate=0.0, max_beats=n_beats
        ).eval()
        with torch.no_grad():
            probs, hs, he = encoders.forward_with_hold_probs(base, inputs)
            self.assertEqual(probs.shape, (1, n_beats, constants.N_SLOTS))
            self.assertIsNone(hs)
            self.assertIsNone(he)

        hold = models.build_itgpt_placement_model(
            d_model=16,
            n_heads=2,
            n_enc_layers=1,
            dropout_rate=0.0,
            max_beats=n_beats,
            hold_event_head=True,
        ).eval()
        with torch.no_grad():
            probs_h, hs_h, he_h = encoders.forward_with_hold_probs(hold, inputs)
            self.assertEqual(probs_h.shape, (1, n_beats, constants.N_SLOTS))
            assert hs_h is not None and he_h is not None
            self.assertEqual(hs_h.shape, (1, n_beats, constants.N_SLOTS))
            self.assertEqual(he_h.shape, (1, n_beats, constants.N_SLOTS))
            self.assertTrue(torch.all((hs_h >= 0.0) & (hs_h <= 1.0)))
            self.assertTrue(torch.all((he_h >= 0.0) & (he_h <= 1.0)))


if __name__ == "__main__":
    unittest.main()
