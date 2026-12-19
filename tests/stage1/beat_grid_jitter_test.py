from __future__ import annotations

import random
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import config, constants, datasets, losses, trainers
from stepcovnet.stage1.models import families as arch_families
from stepcovnet.stage1.models.baselines import itgpt as models
from stepcovnet.stage1.trainers import (
    augmentation,
    eval_hooks,
    loss_step,
    model_builder,
    step_exec,
)


def _make_48f_batch(
    *,
    batch_size: int = 2,
    n_beats: int = 4,
    real_beats: tuple[int, ...] = (3, 4),
    n_frames: int = constants.N_SLOTS,
    feat_dim: int = 8,
    dtype: torch.dtype = torch.float32,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build deterministic 48f/beat Stage-1 batch tensors with padded trailing beats."""
    flat_len = n_beats * n_frames
    ramp = (
        torch.arange(1, flat_len + 1, dtype=dtype)
        .view(1, n_beats, n_frames, 1)
        .expand(batch_size, n_beats, n_frames, feat_dim)
        .clone()
    )
    transient = (
        torch.arange(1, flat_len + 1, dtype=dtype)
        .view(1, n_beats, n_frames, 1)
        .expand(batch_size, n_beats, n_frames, ddcl_constants.TRANSIENT_FEATURE_DIM)
        .clone()
    )
    beat_act = (
        torch.arange(1, flat_len + 1, dtype=torch.float32)
        .view(1, n_beats, n_frames, 1)
        .expand(batch_size, n_beats, n_frames, ddcl_constants.BEAT_THIS_ACT_DIM)
        .clone()
    )
    beat_mask = torch.zeros((batch_size, n_beats), dtype=torch.float32)
    slots = torch.zeros((batch_size, n_beats, constants.N_SLOTS), dtype=torch.float32)
    subslot_offsets = torch.zeros(
        (batch_size, n_beats, constants.N_SLOTS), dtype=torch.float32
    )
    for b_idx, n_real in enumerate(real_beats):
        beat_mask[b_idx, :n_real] = 1.0
        ramp[b_idx, n_real:].zero_()
        transient[b_idx, n_real:].zero_()
        beat_act[b_idx, n_real:].zero_()
        slots[b_idx, 0, 0] = 1.0
        slots[b_idx, 1, 12] = 1.0
        subslot_offsets[b_idx, 0, 0] = 0.20
        subslot_offsets[b_idx, 1, 12] = -0.15

    inputs: dict[str, torch.Tensor] = {
        "audio": ramp,
        "transient": transient,
        "beat_act": beat_act,
        "beat_mask": beat_mask,
        "bpm": torch.full((batch_size, 1), 140.0, dtype=torch.float32),
        "difficulty": torch.full((batch_size, 1), 9.0, dtype=torch.float32),
        "song_progress": torch.zeros((batch_size, n_beats, 2), dtype=torch.float32),
    }
    return inputs, slots, beat_mask, subslot_offsets


class BeatGridJitterTest(unittest.TestCase):
    """Tests for Stage-1 sub-beat grid-jitter augmentation."""

    def test_max_frames_zero_and_eval_mode_are_strict_noops(self) -> None:
        inputs, slots, _, subslot_offsets = _make_48f_batch()
        orig_audio = inputs["audio"].clone()
        orig_tr = inputs["transient"].clone()
        orig_act = inputs["beat_act"].clone()
        orig_off = subslot_offsets.clone()

        out_zero, off_zero = augmentation.apply_beat_grid_jitter_aug(
            inputs,
            subslot_offsets,
            max_frames=0,
            training=True,
            slots=slots,
        )
        self.assertIs(out_zero, inputs)
        self.assertIs(off_zero, subslot_offsets)
        assert off_zero is not None
        torch.testing.assert_close(out_zero["audio"], orig_audio, atol=0.0, rtol=0.0)
        torch.testing.assert_close(out_zero["transient"], orig_tr, atol=0.0, rtol=0.0)
        torch.testing.assert_close(out_zero["beat_act"], orig_act, atol=0.0, rtol=0.0)
        torch.testing.assert_close(off_zero, orig_off, atol=0.0, rtol=0.0)

        out_eval, off_eval = augmentation.apply_beat_grid_jitter_aug(
            inputs,
            subslot_offsets,
            max_frames=2,
            training=False,
            slots=slots,
        )
        self.assertIs(out_eval, inputs)
        self.assertIs(off_eval, subslot_offsets)

    def test_explicit_shift_alignment_edge_padding_and_masking(self) -> None:
        inputs, slots, beat_mask, subslot_offsets = _make_48f_batch(
            batch_size=2,
            n_beats=4,
            real_beats=(3, 4),
            n_frames=48,
        )
        orig_audio = inputs["audio"].clone()
        orig_tr = inputs["transient"].clone()
        orig_act = inputs["beat_act"].clone()
        orig_slots = slots.clone()

        # Sample 0 shifts RIGHT by +1 frame (simulated beat grid 1 frame early);
        # Sample 1 shifts LEFT by -2 frames (simulated beat grid 2 frames late).
        shifts = torch.tensor([1, -2], dtype=torch.long)
        out, out_off = augmentation.apply_beat_grid_jitter_aug(
            inputs,
            subslot_offsets,
            max_frames=2,
            training=True,
            slots=slots,
            shift_frames=shifts,
        )
        assert out_off is not None
        self.assertIsNot(out, inputs)
        torch.testing.assert_close(slots, orig_slots, atol=0.0, rtol=0.0)

        # Sample 0: audio/transient/beat_act shifted +1 along T*48, frame 0 zeroed,
        # padded beat 3 (frames 144..191) remains strictly 0.0.
        for key, orig in (
            ("audio", orig_audio),
            ("transient", orig_tr),
            ("beat_act", orig_act),
        ):
            flat_out = out[key].reshape(2, 4 * 48, -1)
            flat_orig = orig.reshape(2, 4 * 48, -1)
            torch.testing.assert_close(
                flat_out[0, 0], torch.zeros_like(flat_out[0, 0]), atol=0.0, rtol=0.0
            )
            torch.testing.assert_close(
                flat_out[0, 1:144], flat_orig[0, 0:143], atol=0.0, rtol=0.0
            )
            torch.testing.assert_close(
                out[key][0, 3], torch.zeros_like(out[key][0, 3]), atol=0.0, rtol=0.0
            )
            # Sample 1: shifted -2 along T*48, last 2 frames zeroed.
            torch.testing.assert_close(
                flat_out[1, 0 : 4 * 48 - 2],
                flat_orig[1, 2 : 4 * 48],
                atol=0.0,
                rtol=0.0,
            )
            torch.testing.assert_close(
                flat_out[1, 4 * 48 - 2 :],
                torch.zeros_like(flat_out[1, 4 * 48 - 2 :]),
                atol=0.0,
                rtol=0.0,
            )

        # Subslot offsets shift by +df * (48/48) clamped to [-0.5, +0.5] on positive slots.
        self.assertAlmostEqual(float(out_off[0, 0, 0].item()), 0.5, places=6)
        self.assertAlmostEqual(float(out_off[0, 1, 12].item()), 0.5, places=6)
        self.assertAlmostEqual(float(out_off[1, 0, 0].item()), -0.5, places=6)
        self.assertAlmostEqual(float(out_off[1, 1, 12].item()), -0.5, places=6)
        neg_mask = slots <= 0.5
        torch.testing.assert_close(
            out_off[neg_mask], torch.zeros_like(out_off[neg_mask]), atol=0.0, rtol=0.0
        )
        self.assertEqual(float(out_off[0, 3].abs().max().item()), 0.0)
        torch.testing.assert_close(out["beat_mask"], beat_mask, atol=0.0, rtol=0.0)

    def test_24f_and_5d_stacked_ssl_and_fp16_preservation(self) -> None:
        # 24f/beat MERT (5D stacked layers float16) + 48f transient sidecar.
        audio_5d = torch.randn((2, 4, 24, 3, 8), dtype=torch.float16)
        transient_48 = torch.randn((2, 4, 48, 32), dtype=torch.float16)
        slots = torch.zeros((2, 4, 48), dtype=torch.float32)
        slots[:, 0, 0] = 1.0
        subslot_offsets = torch.zeros((2, 4, 48), dtype=torch.float32)
        subslot_offsets[:, 0, 0] = 0.10
        inputs = {
            "audio": audio_5d,
            "transient": transient_48,
            "beat_mask": torch.ones((2, 4), dtype=torch.float32),
        }
        # Shift +1 at 24f/beat == +2 frames at 48f transient & +2.0 slots offset.
        out, out_off = augmentation.apply_beat_grid_jitter_aug(
            inputs,
            subslot_offsets,
            max_frames=2,
            training=True,
            slots=slots,
            shift_frames=torch.tensor([1, 0], dtype=torch.long),
        )
        assert out_off is not None
        self.assertEqual(out["audio"].dtype, torch.float16)
        self.assertEqual(out["transient"].dtype, torch.float16)
        torch.testing.assert_close(
            out["audio"].reshape(2, 4 * 24, 3, 8)[0, 1:],
            audio_5d.reshape(2, 4 * 24, 3, 8)[0, :-1],
            atol=0.0,
            rtol=0.0,
        )
        torch.testing.assert_close(
            out["transient"].reshape(2, 4 * 48, 32)[0, 2:],
            transient_48.reshape(2, 4 * 48, 32)[0, :-2],
            atol=0.0,
            rtol=0.0,
        )
        self.assertAlmostEqual(float(out_off[0, 0, 0].item()), 0.5, places=6)
        self.assertAlmostEqual(float(out_off[1, 0, 0].item()), 0.10, places=6)

        # Also exercise fractional scaling (48f audio with 24f transient, df=+2 -> +1 frame).
        inputs_frac = {
            "audio": torch.randn((1, 2, 48, 8), dtype=torch.float32),
            "transient": torch.arange(1, 2 * 24 + 1, dtype=torch.float32)
            .view(1, 2, 24, 1)
            .expand(1, 2, 24, 32)
            .clone(),
        }
        out_frac, _ = augmentation.apply_beat_grid_jitter_aug(
            inputs_frac,
            None,
            max_frames=2,
            training=True,
            shift_frames=torch.tensor([2], dtype=torch.long),
        )
        torch.testing.assert_close(
            out_frac["transient"].reshape(1, 48, 32)[0, 1:],
            inputs_frac["transient"].reshape(1, 48, 32)[0, :-1],
            atol=1e-5,
            rtol=1e-5,
        )

    def test_random_sampling_covers_symmetric_range(self) -> None:
        inputs, slots, _, subslot_offsets = _make_48f_batch(batch_size=64, n_beats=4)
        inputs["beat_mask"].fill_(1.0)
        gen = torch.Generator(device="cpu").manual_seed(1234)
        out, _ = augmentation.apply_beat_grid_jitter_aug(
            inputs,
            subslot_offsets,
            max_frames=2,
            training=True,
            slots=slots,
            generator=gen,
        )
        # Check whether some samples shifted left (last frame zeroed) and some shifted right (first frame zeroed)
        # and some stayed unchanged.
        flat_out = out["audio"].reshape(64, 4 * 48, -1)
        flat_in = inputs["audio"].reshape(64, 4 * 48, -1)
        first_zero = (flat_out[:, 0].abs().sum(dim=-1) == 0).sum().item()
        last_zero = (flat_out[:, -1].abs().sum(dim=-1) == 0).sum().item()
        unchanged = ((flat_out - flat_in).abs().amax(dim=(1, 2)) == 0).sum().item()
        self.assertGreater(first_zero, 5)
        self.assertGreater(last_zero, 5)
        self.assertGreater(unchanged, 2)

    def test_torch_compile_fullgraph_zero_graph_breaks_and_finite_grads(self) -> None:
        inputs, slots, mask, subslot_offsets = _make_48f_batch(
            batch_size=2,
            n_beats=64,
            real_beats=(48, 60),
            n_frames=48,
            feat_dim=16,
        )
        model = arch_families.build_arch_model(
            constants.MODEL_ARCH_CONFORMER,
            d_model=16,
            n_heads=2,
            n_layers=1,
            cnn_hidden=4,
            dropout_rate=0.0,
            drop_path_rate=0.0,
            d_skip=16,
            audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
            n_frames_per_beat=48,
            feature_dim=16,
            use_audio_context=False,
            use_transient_stream=True,
            use_beat_this_activations=True,
            subslot_offset_head=True,
        )
        model.train()
        criterion = models.ItgptPlacementLoss()

        def _jitter_and_forward_loss(
            inp: dict[str, torch.Tensor],
            tgt_slots: torch.Tensor,
            tgt_mask: torch.Tensor,
            tgt_off: torch.Tensor,
            grid_w_3d: torch.Tensor,
            pos_w_3d: torch.Tensor,
            dice_m_3d: torch.Tensor,
            ece_c_2d: torch.Tensor,
        ) -> torch.Tensor:
            jit_in, jit_off = augmentation.apply_beat_grid_jitter_aug(
                inp,
                tgt_off,
                max_frames=2,
                training=True,
                slots=tgt_slots,
            )
            logits, aux = model.forward_with_aux(jit_in)
            assert aux is not None and jit_off is not None
            base_loss = criterion(
                logits,
                tgt_slots,
                tgt_mask,
                grid_weights_3d=grid_w_3d,
                slot_pos_weights_3d=pos_w_3d,
                dice_slot_mask_3d=dice_m_3d,
                soft_ece_centers_2d=ece_c_2d,
            )
            off_loss = losses.compute_subslot_offset_loss(
                aux["subslot_offset"], jit_off, tgt_slots, tgt_mask
            )
            return base_loss + 0.5 * off_loss

        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()
        try:
            compiled_jit = torch.compile(
                augmentation.apply_beat_grid_jitter_aug,
                backend="aot_eager",
                fullgraph=True,
            )
            _ = compiled_jit(
                inputs,
                subslot_offsets,
                max_frames=2,
                training=True,
                slots=slots,
            )
            self.assertEqual(
                int(torch._dynamo.utils.counters["stats"]["unique_graphs"]), 1
            )
            self.assertEqual(len(torch._dynamo.utils.counters["graph_break"]), 0)

            torch._dynamo.reset()
            torch._dynamo.utils.counters.clear()
            compiled_e2e = torch.compile(
                _jitter_and_forward_loss,
                backend="aot_eager",
                fullgraph=True,
            )
            loss = compiled_e2e(
                inputs,
                slots,
                mask,
                subslot_offsets,
                criterion._grid_weights_3d,
                criterion._slot_pos_weights_3d,
                criterion._dice_slot_mask_3d,
                criterion._soft_ece_centers_2d,
            )
            self.assertEqual(
                int(torch._dynamo.utils.counters["stats"]["unique_graphs"]), 1
            )
            self.assertEqual(len(torch._dynamo.utils.counters["graph_break"]), 0)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            assert model.offset_head is not None
            assert model.offset_head.weight.grad is not None
            self.assertTrue(torch.isfinite(model.offset_head.weight.grad).all())
            self.assertGreater(
                float(model.offset_head.weight.grad.abs().sum().item()), 0.0
            )
            for name, p in model.named_parameters():
                if p.grad is not None:
                    self.assertTrue(
                        torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"
                    )
        finally:
            torch._dynamo.reset()

    def test_trainer_integration_baseline_parity_and_rdrop_self_cond(self) -> None:
        chart = ddcl_datasets.DdclChart(
            song_key="pack/jitter_song",
            difficulty="hard",
            meter=9,
            beat_audio=np.random.default_rng(7)
            .normal(0.0, 1.0, size=(8, 48, 16))
            .astype(np.float32),
            stream=np.tile(np.array([[9.0, 145.0]], dtype=np.float32), (8, 1)),
            slots=np.eye(8, constants.N_SLOTS, dtype=np.float32),
            transient_features=np.random.default_rng(9)
            .normal(0.0, 1.0, size=(8, 48, ddcl_constants.TRANSIENT_FEATURE_DIM))
            .astype(np.float32),
            beat_activations=np.random.default_rng(11)
            .uniform(0.0, 1.0, size=(8, 48, ddcl_constants.BEAT_THIS_ACT_DIM))
            .astype(np.float32),
            gt_times_sec=np.linspace(0.0, 3.0, 8, dtype=np.float64),
            memlen=0,
        )
        batch = next(
            iter(
                datasets.build_dataloader(
                    [chart],
                    max_beats=64,
                    seed=42,
                    batch_size=1,
                    include_subslot_offsets=True,
                )
            )
        )

        def _run_once(
            max_frames: int, *, rdrop: float = 0.0, self_cond: float = 0.0
        ) -> tuple[float, float]:
            torch.manual_seed(99)
            exp = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path="dummy.json",
                    audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
                    n_frames_per_beat=48,
                    use_beat_this_activations=True,
                    transient_cache_suffix=".spectral48.npy",
                    max_beats=64,
                    batch_size=1,
                ),
                model=config.ItgptModelConfig(
                    model_arch=constants.MODEL_ARCH_BIGLA_CONFORMER,
                    d_model=16,
                    n_heads=2,
                    n_enc_layers=1,
                    cnn_hidden=4,
                    dropout_rate=0.0,
                    drop_path_rate=0.0,
                    subbeat_skip_dim=16,
                    conformer_interval=1,
                    use_audio_context=False,
                    use_transient_stream=True,
                    subslot_offset_head=True,
                    self_cond_prob=self_cond,
                    beat_grid_jitter_max_frames=max_frames,
                ),
                run=config.ItgptRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    subslot_offset_loss_weight=0.5,
                    rdrop_kl_weight=rdrop,
                ),
            )
            mdl = model_builder.build_model(exp, feature_dim=16)
            crit = models.ItgptPlacementLoss()
            opt = model_builder.build_optimizer(mdl, exp.run)
            flags = loss_step.compute_loss_flags(exp)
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
            mean_loss, _, _, _, _, _ = step_exec.run_train_epoch(
                epoch_num=1,
                steps_per_epoch=1,
                train_iter=iter([batch]),
                raw_model=mdl,
                optimizer=opt,
                scaler=torch.amp.GradScaler("cuda", enabled=False),  # type: ignore[attr-defined]
                ema=None,
                experiment=exp,
                flags=flags,
                callables=callables,
                buffers=bufs,
                forward_and_loss_holder=[callables.forward_and_loss_fn],
                target_device=torch.device("cpu"),
                is_tpu=False,
                amp_dtype=None,
                audio_dtype=torch.float32,
                use_grad_scaler=False,
                silence_neg_prob=0.0,
                silence_rng=random.Random(1),
                self_cond_rng=random.Random(2),
                grad_accum=1,
                clipnorm=1.0,
                tpu_sync_every=1,
                global_step=0,
            )
            val_loss = eval_hooks.run_val_loss_pass(
                raw_model=mdl,
                val_loader=[batch],
                prepacked_val_batches=None,
                validation_steps=1,
                target_device=torch.device("cpu"),
                is_tpu=False,
                amp_dtype=None,
                audio_dtype=torch.float32,
                callables=callables,
                buffers=bufs,
            )
            return mean_loss, val_loss

        loss_zero_a, val_zero_a = _run_once(0)
        loss_zero_b, val_zero_b = _run_once(0)
        self.assertEqual(loss_zero_a, loss_zero_b)
        self.assertEqual(val_zero_a, val_zero_b)

        # Jitter active on train, plus combined R-Drop + self-cond path (called once per step).
        with mock.patch.object(
            trainers,
            "apply_beat_grid_jitter_aug",
            wraps=augmentation.apply_beat_grid_jitter_aug,
            autospec=True,
        ) as spy_train_jit:
            loss_jit, val_jit = _run_once(2, rdrop=0.25, self_cond=1.0)
            self.assertEqual(spy_train_jit.call_count, 1)
        self.assertTrue(np.isfinite(loss_jit))
        self.assertTrue(np.isfinite(val_jit))

        # Validation pass never invokes jitter augmentation even when max_frames > 0.
        with mock.patch.object(
            trainers,
            "apply_beat_grid_jitter_aug",
            wraps=augmentation.apply_beat_grid_jitter_aug,
            autospec=True,
        ) as spy_jit:
            exp_val = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path="dummy.json",
                    audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
                    n_frames_per_beat=48,
                    use_beat_this_activations=True,
                    transient_cache_suffix=".spectral48.npy",
                    max_beats=64,
                ),
                model=config.ItgptModelConfig(
                    model_arch=constants.MODEL_ARCH_CONFORMER,
                    d_model=16,
                    n_heads=2,
                    n_enc_layers=1,
                    cnn_hidden=4,
                    use_audio_context=False,
                    use_transient_stream=True,
                    subslot_offset_head=True,
                    beat_grid_jitter_max_frames=2,
                ),
                run=config.ItgptRunConfig(subslot_offset_loss_weight=0.5),
            )
            mdl_val = model_builder.build_model(exp_val, feature_dim=16)
            crit_val = models.ItgptPlacementLoss()
            bufs_val = loss_step.build_criterion_buffers(crit_val, mdl_val)
            call_val = loss_step.build_step_callables(
                mdl_val,
                crit_val,
                loss_step.compute_loss_flags(exp_val),
                target_device=torch.device("cpu"),
                eval_model=mdl_val,
                forward_logits_fn=mdl_val.forward_logits,
                forward_aux_fn=mdl_val.forward_with_aux,
                forward_hold_fn=None,
                buffers=bufs_val,
            )
            eval_hooks.run_val_loss_pass(
                raw_model=mdl_val,
                val_loader=[batch],
                prepacked_val_batches=None,
                validation_steps=1,
                target_device=torch.device("cpu"),
                is_tpu=False,
                amp_dtype=None,
                audio_dtype=torch.float32,
                callables=call_val,
                buffers=bufs_val,
            )
            spy_jit.assert_not_called()

    def test_inplace_shift_matches_out_of_place_bit_for_bit(self) -> None:
        torch.manual_seed(19)
        n_beats = 96  # 96 * 48 = 4608 > 4096 chunk boundary
        inputs, slots, _, subslot_offsets = _make_48f_batch(
            batch_size=3,
            n_beats=n_beats,
            real_beats=(90, 96, 80),
            n_frames=48,
        )
        shifts = torch.tensor([2, -3, 0], dtype=torch.long)
        ref_inputs = {k: v.clone() for k, v in inputs.items()}
        inp_inputs = {k: v.clone() for k, v in inputs.items()}
        ref_out, ref_off = augmentation.apply_beat_grid_jitter_aug(
            ref_inputs,
            subslot_offsets.clone(),
            max_frames=3,
            training=True,
            slots=slots,
            shift_frames=shifts,
            inplace=False,
        )
        inp_out, inp_off = augmentation.apply_beat_grid_jitter_aug(
            inp_inputs,
            subslot_offsets.clone(),
            max_frames=3,
            training=True,
            slots=slots,
            shift_frames=shifts,
            inplace=True,
        )
        for key in ("audio", "transient", "beat_act"):
            torch.testing.assert_close(inp_out[key], ref_out[key], atol=0.0, rtol=0.0)
        assert ref_off is not None and inp_off is not None
        torch.testing.assert_close(inp_off, ref_off, atol=0.0, rtol=0.0)
        self.assertEqual(inp_out["audio"].data_ptr(), inp_inputs["audio"].data_ptr())
