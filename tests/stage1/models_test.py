from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.stage1 import config, constants, trainers
from stepcovnet.stage1.models.baselines import itgpt as models
from tests.stage1._models_test_helpers import _one_train_step


class ItgptModelsTest(unittest.TestCase):
    """Core forward pass, MERT, SpecAugment, and Dice loss tests."""

    def test_forward_shape_and_finite_train_step(self) -> None:
        runtime.set_seed(0)
        n_beats = constants.CHUNK_ALIGN
        model = models.build_itgpt_placement_model(
            d_model=32,
            n_heads=4,
            n_enc_layers=1,
            cnn_hidden=8,
            dropout_rate=0.0,
            max_beats=n_beats,
        )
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
            "bpm": torch.tensor([[140.0]], dtype=torch.float32),
            "difficulty": torch.tensor([[8.0]], dtype=torch.float32),
        }
        labels = torch.zeros((1, n_beats, constants.N_SLOTS), dtype=torch.float32)
        labels[0, 0, 0] = 1.0
        mask = torch.ones((1, n_beats), dtype=torch.float32)

        model.eval()
        with torch.no_grad():
            pred = model(inputs)
        self.assertEqual(tuple(pred.shape), (1, n_beats, constants.N_SLOTS))

        loss = _one_train_step(
            model, config.ItgptRunConfig(learning_rate=1e-4), inputs, labels, mask
        )
        self.assertTrue(np.isfinite(loss))

        weights = models.grid_importance_weights()
        self.assertEqual(tuple(weights.shape), (constants.N_SLOTS,))
        self.assertEqual(float(weights[0]), constants.GRID_WEIGHT_16TH)
        with self.assertRaises(ValueError):
            models.build_itgpt_placement_model(d_model=32, n_heads=3)
        with self.assertRaises(ValueError):
            models.build_itgpt_placement_model(n_enc_layers=0)

    def test_mert_forward_train_and_pt_save_reload_round_trip(self) -> None:
        runtime.set_seed(0)
        n_beats = constants.CHUNK_ALIGN
        feature_dim = 16
        model = models.build_itgpt_placement_model(
            d_model=32,
            n_heads=4,
            n_enc_layers=1,
            dropout_rate=0.1,
            max_beats=n_beats,
            audio_feature_type="mert",
            n_frames_per_beat=constants.CNN_FRAMES_OUT,
            feature_dim=feature_dim,
        )
        rng = np.random.default_rng(7)
        inputs = {
            "audio": torch.as_tensor(
                rng.standard_normal(
                    (1, n_beats, constants.CNN_FRAMES_OUT, feature_dim)
                ).astype(np.float32)
            ),
            "bpm": torch.tensor([[140.0]], dtype=torch.float32),
            "difficulty": torch.tensor([[8.0]], dtype=torch.float32),
        }
        labels = torch.zeros((1, n_beats, constants.N_SLOTS), dtype=torch.float32)
        labels[0, 0, 0] = 1.0
        mask = torch.ones((1, n_beats), dtype=torch.float32)

        model.eval()
        with torch.no_grad():
            pred_before = model(inputs).numpy()
        self.assertEqual(pred_before.shape, (1, n_beats, constants.N_SLOTS))
        loss = _one_train_step(
            model,
            config.ItgptRunConfig(learning_rate=1e-4, weight_decay=0.0),
            inputs,
            labels,
            mask,
        )
        self.assertTrue(np.isfinite(loss))
        with torch.no_grad():
            pred_trained = model(inputs).numpy()
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = trainers.save_checkpoint(
                model, pathlib.Path(tmpdir) / "mert_roundtrip.pt"
            )
            reloaded = trainers.load_placement_model(ckpt, device="cpu")
            with torch.no_grad():
                pred_reloaded = reloaded(inputs).numpy()
        np.testing.assert_allclose(pred_trained, pred_reloaded, atol=1e-5)
        with self.assertRaises(ValueError):
            models.build_itgpt_placement_model(
                d_model=32,
                n_heads=4,
                audio_feature_type="mert",
                n_frames_per_beat=16,
            )

    def test_mert_layer_mixer_trains_weights_and_reloads(self) -> None:
        runtime.set_seed(0)
        n_beats = constants.CHUNK_ALIGN
        n_layers = 4
        feature_dim = 16
        model = models.build_itgpt_placement_model(
            d_model=32,
            n_heads=4,
            n_enc_layers=1,
            dropout_rate=0.0,
            max_beats=n_beats,
            audio_feature_type="mert",
            n_frames_per_beat=constants.CNN_FRAMES_OUT,
            feature_dim=feature_dim,
            n_mert_layers=n_layers,
        )
        rng = np.random.default_rng(23)
        inputs = {
            "audio": torch.as_tensor(
                rng.standard_normal(
                    (1, n_beats, constants.CNN_FRAMES_OUT, n_layers, feature_dim)
                ).astype(np.float32)
            ),
            "bpm": torch.tensor([[140.0]], dtype=torch.float32),
            "difficulty": torch.tensor([[8.0]], dtype=torch.float32),
        }
        labels = torch.zeros((1, n_beats, constants.N_SLOTS), dtype=torch.float32)
        labels[0, 0, 0] = 1.0
        mask = torch.ones((1, n_beats), dtype=torch.float32)

        assert model.beat_mert is not None
        assert model.beat_mert.layer_logits is not None
        np.testing.assert_allclose(
            model.beat_mert.layer_logits.detach().numpy(),
            np.zeros(n_layers),
            atol=1e-6,
        )
        loss = _one_train_step(
            model,
            config.ItgptRunConfig(learning_rate=1e-2, weight_decay=0.0),
            inputs,
            labels,
            mask,
        )
        self.assertTrue(np.isfinite(loss))
        self.assertGreater(
            float(np.max(np.abs(model.beat_mert.layer_logits.detach().numpy()))),
            0.0,
        )
        with torch.no_grad():
            pred_trained = model(inputs).numpy()
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = trainers.save_checkpoint(
                model, pathlib.Path(tmpdir) / "mert_mix_roundtrip.pt"
            )
            reloaded = trainers.load_placement_model(ckpt, device="cpu")
            self.assertEqual(reloaded.n_mert_layers, n_layers)
            with torch.no_grad():
                pred_reloaded = reloaded(inputs).numpy()
        np.testing.assert_allclose(pred_trained, pred_reloaded, atol=1e-5)

    def test_mert_specaug_train_only_and_checkpoint_roundtrip(self):
        n_beats = constants.CHUNK_ALIGN
        feature_dim = 16
        model = models.build_itgpt_placement_model(
            d_model=32,
            n_heads=4,
            n_enc_layers=1,
            dropout_rate=0.0,
            max_beats=n_beats,
            audio_feature_type="mert",
            n_frames_per_beat=constants.CNN_FRAMES_OUT,
            feature_dim=feature_dim,
            mert_time_mask_max_frames=4,
            mert_channel_dropout=0.25,
        )
        rng = np.random.default_rng(7)
        inputs = {
            "audio": torch.as_tensor(
                rng.standard_normal(
                    (1, n_beats, constants.CNN_FRAMES_OUT, feature_dim)
                ).astype(np.float32)
            ),
            "bpm": torch.tensor([[130.0]], dtype=torch.float32),
            "difficulty": torch.tensor([[9.0]], dtype=torch.float32),
        }
        model.eval()
        with torch.no_grad():
            eval_a = model(inputs).numpy()
            eval_b = model(inputs).numpy()
        np.testing.assert_array_equal(eval_a, eval_b)

        model.train()
        torch.manual_seed(1)
        train_a = model(inputs).detach().numpy()
        torch.manual_seed(2)
        train_b = model(inputs).detach().numpy()
        self.assertGreater(float(np.max(np.abs(train_a - train_b))), 0.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = trainers.save_checkpoint(model, pathlib.Path(tmpdir) / "specaug.pt")
            reloaded = trainers.load_placement_model(ckpt, device="cpu")
            self.assertEqual(reloaded.mert_time_mask_max_frames, 4)
            self.assertAlmostEqual(reloaded.mert_channel_dropout, 0.25)
            with torch.no_grad():
                eval_reloaded = reloaded(inputs).numpy()
        np.testing.assert_allclose(eval_a, eval_reloaded, atol=1e-6)

    def test_density_difficulty_source_bounds_and_checkpoint_roundtrip(self):
        model = models.build_itgpt_placement_model(
            d_model=16,
            n_heads=4,
            n_enc_layers=1,
            dropout_rate=0.0,
            max_beats=constants.CHUNK_ALIGN,
            audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
            n_frames_per_beat=constants.CNN_FRAMES_OUT,
            feature_dim=8,
            difficulty_source=constants.DIFFICULTY_SOURCE_DENSITY,
        )
        self.assertEqual(model.difficulty_source, constants.DIFFICULTY_SOURCE_DENSITY)
        self.assertAlmostEqual(model.diff_proj.min_val, constants.MIN_DENSITY)
        self.assertAlmostEqual(model.diff_proj.max_val, constants.MAX_DENSITY)
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = trainers.save_checkpoint(model, pathlib.Path(tmpdir) / "density.pt")
            reloaded = trainers.load_placement_model(ckpt, device="cpu")
            self.assertEqual(
                reloaded.difficulty_source, constants.DIFFICULTY_SOURCE_DENSITY
            )
            self.assertAlmostEqual(reloaded.diff_proj.min_val, constants.MIN_DENSITY)
            self.assertAlmostEqual(reloaded.diff_proj.max_val, constants.MAX_DENSITY)
        with self.assertRaises(ValueError):
            models.build_itgpt_placement_model(
                d_model=16,
                n_heads=4,
                n_enc_layers=1,
                difficulty_source="invalid",
            )

    def test_mert_specaug_preserve_downbeat_roundtrip(self):
        model = models.build_itgpt_placement_model(
            d_model=16,
            n_heads=4,
            n_enc_layers=1,
            dropout_rate=0.0,
            max_beats=constants.CHUNK_ALIGN,
            audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
            n_frames_per_beat=constants.CNN_FRAMES_OUT,
            feature_dim=8,
            mert_time_mask_max_frames=4,
            mert_channel_dropout=0.15,
            mert_time_mask_preserve_downbeat=True,
        )
        self.assertTrue(model.mert_time_mask_preserve_downbeat)
        assert model.beat_mert is not None
        self.assertTrue(model.beat_mert.mert_time_mask_preserve_downbeat)
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = trainers.save_checkpoint(model, pathlib.Path(tmpdir) / "keep0.pt")
            reloaded = trainers.load_placement_model(ckpt, device="cpu")
            self.assertTrue(reloaded.mert_time_mask_preserve_downbeat)
            assert reloaded.beat_mert is not None
            self.assertTrue(reloaded.beat_mert.mert_time_mask_preserve_downbeat)

    def test_beat_aux_head_zero_init_aux_loss_and_roundtrip(self) -> None:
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
            beat_aux_head=False,
        )
        runtime.set_seed(0)
        aux_model = models.build_itgpt_placement_model(
            d_model=32,
            n_heads=4,
            n_enc_layers=1,
            dropout_rate=0.0,
            max_beats=n_beats,
            audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
            n_frames_per_beat=constants.CNN_FRAMES_OUT,
            feature_dim=feature_dim,
            beat_aux_head=True,
        )
        self.assertFalse(base_model.beat_aux_head)
        self.assertIsNone(base_model.beat_aux)
        self.assertTrue(aux_model.beat_aux_head)
        self.assertIsNotNone(aux_model.beat_aux)

        aux_state = aux_model.state_dict()
        for key, value in base_model.state_dict().items():
            aux_state[key] = value.clone()
        aux_model.load_state_dict(aux_state)

        rng = np.random.default_rng(73)
        inputs = {
            "audio": torch.as_tensor(
                rng.standard_normal(
                    (1, n_beats, constants.CNN_FRAMES_OUT, feature_dim)
                ).astype(np.float32)
            ),
            "bpm": torch.tensor([[145.0]], dtype=torch.float32),
            "difficulty": torch.tensor([[2.0]], dtype=torch.float32),
        }
        labels = torch.zeros((1, n_beats, constants.N_SLOTS), dtype=torch.float32)
        labels[0, 0, 0] = 1.0
        labels[0, 0, 24] = 1.0
        labels[0, 3, 12] = 1.0
        mask = torch.ones((1, n_beats), dtype=torch.float32)
        mask[0, -8:] = 0.0

        base_model.eval()
        aux_model.eval()
        with torch.no_grad():
            base_logits_init = base_model.forward_logits(inputs).numpy()
            aux_logits_init, aux_preds = aux_model.forward_with_aux(inputs)
            aux_probs_init = aux_model(inputs).numpy()
        self.assertEqual(aux_logits_init.shape, (1, n_beats, constants.N_SLOTS))
        self.assertEqual(aux_probs_init.shape, (1, n_beats, constants.N_SLOTS))
        self.assertIsNotNone(aux_preds)
        assert aux_preds is not None
        self.assertEqual(tuple(aux_preds["beat_active_logit"].shape), (1, n_beats))
        self.assertEqual(tuple(aux_preds["beat_count_pred"].shape), (1, n_beats))
        np.testing.assert_allclose(aux_logits_init.numpy(), base_logits_init, atol=1e-6)

        # Verify masked aux loss ignores masked-out beats and trains all aux layers.
        run_cfg = config.ItgptRunConfig(learning_rate=1e-2, weight_decay=0.0)
        optimizer_aux = trainers.build_optimizer(aux_model, run_cfg)
        criterion = models.ItgptPlacementLoss()
        aux_model.train()
        optimizer_aux.zero_grad()
        logits, aux_out = aux_model.forward_with_aux(inputs)
        assert aux_out is not None
        aux_loss = models.compute_beat_aux_loss(
            aux_out["beat_active_logit"],
            aux_out["beat_count_pred"],
            labels,
            mask,
        )
        self.assertTrue(np.isfinite(float(aux_loss.detach().item())))
        self.assertGreater(float(aux_loss.detach().item()), 0.0)
        total_loss = criterion(logits, labels, mask) + 0.15 * aux_loss
        total_loss.backward()
        assert aux_model.beat_aux is not None
        assert aux_model.beat_aux.aux_proj.weight.grad is not None
        assert aux_model.beat_aux.gate_proj.weight.grad is not None
        assert aux_model.beat_aux.hidden.weight.grad is not None
        self.assertGreater(
            float(aux_model.beat_aux.aux_proj.weight.grad.abs().max().item()), 0.0
        )
        self.assertGreater(
            float(aux_model.beat_aux.gate_proj.weight.grad.abs().max().item()), 0.0
        )
        self.assertGreater(
            float(aux_model.beat_aux.hidden.weight.grad.abs().max().item()), 0.0
        )
        optimizer_aux.step()

        aux_model.eval()
        with torch.no_grad():
            aux_out_after = aux_model.forward_logits(inputs).numpy()
        self.assertGreater(
            float(np.max(np.abs(aux_out_after - base_logits_init))),
            1e-4,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = trainers.save_checkpoint(
                aux_model, pathlib.Path(tmpdir) / "beat_aux.pt"
            )
            reloaded = trainers.load_placement_model(ckpt, device="cpu")
            self.assertTrue(reloaded.beat_aux_head)
            self.assertIsNotNone(reloaded.beat_aux)
            with torch.no_grad():
                reloaded_out = reloaded.forward_logits(inputs).numpy()
        np.testing.assert_allclose(aux_out_after, reloaded_out, atol=1e-5)

    def test_placement_loss_dice_term_masking_gradients_and_validation(self) -> None:
        with self.assertRaises(ValueError):
            models.ItgptPlacementLoss(dice_loss_weight=-0.1)

        rng = np.random.default_rng(123)
        logits_data = rng.standard_normal((1, 4, constants.N_SLOTS)).astype(np.float32)
        targets = torch.zeros((1, 4, constants.N_SLOTS), dtype=torch.float32)
        targets[0, 0, 0] = 1.0
        targets[0, 1, 24] = 1.0
        mask = torch.tensor([[1.0, 1.0, 0.0, 0.0]], dtype=torch.float32)

        # dice_loss_weight=0.0 matches existing loss bit-for-bit.
        base_loss_fn = models.ItgptPlacementLoss(label_smoothing=0.01)
        zero_dice_fn = models.ItgptPlacementLoss(
            label_smoothing=0.01, dice_loss_weight=0.0
        )
        logits_a = torch.tensor(logits_data, requires_grad=True)
        logits_b = torch.tensor(logits_data, requires_grad=True)
        loss_a = base_loss_fn(logits_a, targets, mask)
        loss_b = zero_dice_fn(logits_b, targets, mask)
        self.assertTrue(torch.equal(loss_a, loss_b))
        loss_a.backward()
        loss_b.backward()
        assert logits_a.grad is not None and logits_b.grad is not None
        self.assertTrue(torch.equal(logits_a.grad, logits_b.grad))

        # dice_loss_weight > 0 changes loss and gradients cleanly using raw targets.
        dice_weight = 0.25
        dice_loss_fn = models.ItgptPlacementLoss(
            label_smoothing=0.01, dice_loss_weight=dice_weight
        )
        logits_c = torch.tensor(logits_data, requires_grad=True)
        loss_c = dice_loss_fn(logits_c, targets, mask)
        with torch.no_grad():
            probs = torch.sigmoid(torch.tensor(logits_data))
            slot_mask = mask.unsqueeze(-1)
            eps = 1e-6
            expected_dice = 1.0 - (
                2.0 * torch.sum(probs * targets * slot_mask) + eps
            ) / (torch.sum(probs * slot_mask) + torch.sum(targets * slot_mask) + eps)
            expected_total = loss_a.detach() + dice_weight * expected_dice
        self.assertAlmostEqual(
            float(loss_c.detach().item()), float(expected_total.item()), places=6
        )
        self.assertGreater(float(loss_c.detach().item()), float(loss_a.detach().item()))
        loss_c.backward()
        assert logits_c.grad is not None
        self.assertTrue(torch.isfinite(logits_c.grad).all())
        self.assertGreater(
            float(torch.max(torch.abs(logits_c.grad - logits_a.grad)).item()), 0.0
        )
        # Padded beats must have exact zero gradients.
        self.assertEqual(
            float(torch.max(torch.abs(logits_c.grad[:, 2:, :])).item()), 0.0
        )

        # Mutating logits and targets on padded beats must not affect loss or real grads.
        logits_pad_mut = torch.tensor(logits_data, requires_grad=True)
        with torch.no_grad():
            logits_pad_mut[:, 2:, :] = 10.0
        targets_pad_mut = targets.clone()
        targets_pad_mut[:, 2:, :] = 1.0
        loss_pad_mut = dice_loss_fn(logits_pad_mut, targets_pad_mut, mask)
        self.assertAlmostEqual(
            float(loss_pad_mut.detach().item()), float(loss_c.detach().item()), places=6
        )
        loss_pad_mut.backward()
        assert logits_pad_mut.grad is not None
        np.testing.assert_allclose(
            logits_pad_mut.grad[:, :2, :].numpy(),
            logits_c.grad[:, :2, :].numpy(),
            atol=1e-6,
        )
        self.assertEqual(
            float(torch.max(torch.abs(logits_pad_mut.grad[:, 2:, :])).item()), 0.0
        )

    def test_baseline_encoder_and_itgpt_validation_and_config_flags(self) -> None:
        from stepcovnet.stage1.models.baselines import encoders

        with self.assertRaises(ValueError):
            encoders.ItgptBeatMertEncoder(8, 8, tertiary_feature_dim=-1)
        with self.assertRaises(ValueError):
            encoders.ItgptBeatMertEncoder(8, 8, tertiary_feature_dim=2)
        with self.assertRaises(ValueError):
            encoders.ItgptBeatAuxHead(0, 48)
        with self.assertRaises(ValueError):
            encoders.ItgptBeatAuxHead(8, 0)
        with self.assertRaises(ValueError):
            encoders.ItgptBeatAuxHead(8, 48, hidden_dim=0)
        with self.assertRaises(ValueError):
            encoders.ItgptHoldEventHead(0, 48)
        with self.assertRaises(ValueError):
            encoders.ItgptHoldEventHead(8, 0)
        with self.assertRaises(ValueError):
            encoders.ItgptHoldEventHead(8, 48, hidden_dim=0)

        # Compiled hold_event forward_all and forward_full branches
        hh = encoders.ItgptHoldEventHead(16, 48, hidden_dim=8).eval()
        h = torch.randn(1, 2, 16)
        bm = torch.ones(1, 2, dtype=torch.bool)
        hh._compiled_forward_all = hh._forward_all_impl
        hh._compiled_forward_full = hh._forward_full_impl
        self.assertEqual(len(hh.forward_all(h, beat_mask=bm)), 5)
        self.assertEqual(len(hh.forward_all(h)), 5)
        self.assertEqual(len(hh.forward_full(h, beat_mask=bm)), 4)
        self.assertEqual(len(hh.forward_full(h)), 4)

        # ItgptPlacementModel validation guards + missing encoder guards + model_config flags
        base_kw: dict[str, object] = {"d_model": 16, "n_heads": 2, "n_enc_layers": 1}
        for bad in (
            {"audio_feature_type": "bad"},
            {"feature_dim": 0},
            {"secondary_feature_dim": -1},
            {"tertiary_feature_dim": -1},
            {"tertiary_feature_dim": 2},
            {
                "audio_feature_type": "mert",
                "n_frames_per_beat": 24,
                "feature_dim": 4,
                "secondary_feature_dim": 4,
            },
            {"n_mert_layers": 0},
            {"mert_time_mask_max_frames": -1},
            {"mert_channel_dropout": 1.0},
            {"difficulty_source": "bad"},
            {"beat_this_channels": "bad"},
        ):
            with self.assertRaises(ValueError):
                models.build_itgpt_placement_model(**{**base_kw, **bad})  # type: ignore[arg-type]

        mdl_mert = models.build_itgpt_placement_model(
            d_model=16,
            n_heads=2,
            n_enc_layers=1,
            max_beats=constants.CHUNK_ALIGN,
            audio_feature_type="mert",
            n_frames_per_beat=constants.CNN_FRAMES_OUT,
            feature_dim=16,
            secondary_feature_dim=4,
            tertiary_feature_dim=4,
            use_frame_ssl_attention=True,
            subslot_offset_head=True,
            preserve_primary_layers=True,
            use_beat_this_activations=True,
            beat_this_channels=constants.BEAT_THIS_CHANNELS_DOWNBEAT,
        ).eval()
        cfg = mdl_mert.model_config()
        self.assertEqual(cfg["secondary_feature_dim"], 4)
        self.assertEqual(cfg["tertiary_feature_dim"], 4)
        self.assertTrue(cfg["use_frame_ssl_attention"])
        self.assertTrue(cfg["preserve_primary_layers"])
        # Missing beat_mert guard
        saved_mert = mdl_mert.beat_mert
        mdl_mert.beat_mert = None
        with self.assertRaises(RuntimeError):
            mdl_mert.encode_audio_prefix(
                {"audio": torch.zeros(1, constants.CHUNK_ALIGN, 24, 16)}
            )
        mdl_mert.beat_mert = saved_mert
        # Pre-sliced 1-ch beat_act & offset_head with aux=None covers itgpt.py 413->418, 509->511
        pref_1ch = mdl_mert.encode_audio_prefix(
            {
                "audio": torch.zeros(1, constants.CHUNK_ALIGN, 24, 16),
                "beat_act": torch.zeros(1, constants.CHUNK_ALIGN, 24, 1),
            }
        )
        mdl_mert.beat_aux = None
        mdl_mert.hold_event = None
        _, aux_off = mdl_mert.forward_from_audio_prefix(
            pref_1ch,
            bpm=torch.tensor([[120.0]]),
            difficulty=torch.tensor([[8.0]]),
        )
        assert aux_off is not None and "subslot_offset" in aux_off
        # Also run with hold_event present so aux is not None before offset_head (itgpt.py 509->511)
        mdl_h = models.build_itgpt_placement_model(
            d_model=16,
            n_heads=2,
            n_enc_layers=1,
            max_beats=constants.CHUNK_ALIGN,
            hold_event_head=True,
            subslot_offset_head=True,
        ).eval()
        pref_h = mdl_h.encode_audio_prefix(
            {
                "audio": torch.zeros(
                    1,
                    constants.CHUNK_ALIGN,
                    constants.N_FRAMES_PER_BEAT,
                    constants.N_MELS,
                    constants.N_CHANNELS,
                )
            }
        )
        _, aux_h = mdl_h.forward_from_audio_prefix(
            pref_h,
            bpm=torch.tensor([[120.0]]),
            difficulty=torch.tensor([[8.0]]),
        )
        assert (
            aux_h is not None
            and "hold_start_logits" in aux_h
            and "subslot_offset" in aux_h
        )
        # Missing beat_cnn guard
        mdl_cnn = models.build_itgpt_placement_model(
            d_model=16, n_heads=2, n_enc_layers=1, max_beats=constants.CHUNK_ALIGN
        ).eval()
        mdl_cnn.beat_cnn = None
        with self.assertRaises(RuntimeError):
            mdl_cnn.encode_audio_prefix(
                {
                    "audio": torch.zeros(
                        1,
                        constants.CHUNK_ALIGN,
                        constants.N_FRAMES_PER_BEAT,
                        constants.N_MELS,
                        constants.N_CHANNELS,
                    )
                }
            )

        # Simulate CUDA chunked inference path (n_rows > 256) safely on CPU.
        class _FakeCudaTag(torch.Tensor):
            @staticmethod
            def __new__(cls, data: torch.Tensor):
                return torch.Tensor._make_subclass(cls, data)

            @property
            def device(self) -> torch.device:
                return torch.device("cuda", 0)

            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                def _unwrap(x):
                    return x.as_subclass(torch.Tensor) if isinstance(x, cls) else x

                kw = {k: _unwrap(v) for k, v in (kwargs or {}).items()}
                return func(*(_unwrap(a) for a in args), **kw)

        mert_enc = encoders.ItgptBeatMertEncoder(feature_dim=8, d_model=16).eval()
        with torch.no_grad():
            out_chunked = mert_enc(_FakeCudaTag(torch.zeros(260, 4, 8)))
        self.assertEqual(tuple(out_chunked.shape), (260, 4, 16))

        # Cover _apply_ssl_dropout single-mask branches (time-only and channel-only).
        mert_enc_ch = encoders.ItgptBeatMertEncoder(
            feature_dim=8, d_model=16, mert_channel_dropout=0.5
        ).train()
        h = torch.ones(2, 4, 8)
        tk = torch.ones(2, 4, 1)
        tk[:, 0, :] = 0.0
        self.assertEqual(
            float(mert_enc._apply_ssl_dropout(h, tk)[:, 0, :].abs().max()), 0.0
        )
        self.assertEqual(
            tuple(mert_enc_ch._apply_ssl_dropout(h, None).shape), (2, 4, 8)
        )


if __name__ == "__main__":
    unittest.main()
