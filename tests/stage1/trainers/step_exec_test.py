from __future__ import annotations

import random
import unittest

import numpy as np
import torch

from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import config, constants, datasets
from stepcovnet.stage1.models.baselines import itgpt as models
from stepcovnet.stage1.trainers import loss_step, model_builder, step_exec


class StepExecTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in step_exec.__all__))
        for sym in step_exec.__all__:
            self.assertTrue(hasattr(step_exec, sym), sym)

    def test_run_train_epoch_on_synthetic_iter(self) -> None:
        exp = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(
                training_index_path="dummy.json",
                max_beats=64,
                batch_size=1,
            ),
            model=config.ItgptModelConfig(
                model_arch="itgpt",
                d_model=16,
                n_heads=2,
                n_enc_layers=1,
                cnn_hidden=4,
            ),
            run=config.ItgptRunConfig(epoch=1, steps_per_epoch=1),
        )
        chart = ddcl_datasets.DdclChart(
            song_key="pack/song",
            difficulty="easy",
            meter=5,
            beat_audio=np.zeros(
                (
                    6,
                    constants.N_FRAMES_PER_BEAT,
                    constants.N_MELS,
                    constants.N_CHANNELS,
                ),
                dtype=np.float32,
            ),
            stream=np.zeros((6, ddcl_constants.STREAM_DIM), dtype=np.float32),
            slots=np.zeros((6, constants.N_SLOTS), dtype=np.float32),
            memlen=0,
        )
        batch = next(
            iter(
                datasets.build_dataloader([chart], max_beats=64, seed=42, batch_size=1)
            )
        )
        mdl = model_builder.build_model(exp)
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
        mean_loss, step, data_s, gpu_s, _, _ = step_exec.run_train_epoch(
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
        self.assertGreaterEqual(mean_loss, 0.0)
        self.assertEqual(step, 1)
        self.assertGreaterEqual(data_s, 0.0)
        self.assertGreaterEqual(gpu_s, 0.0)

    def test_silence_neg_skips_hold_dur_scan_when_untriggered_and_avoids_any_sync(
        self,
    ) -> None:
        from unittest import mock

        exp = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(
                training_index_path="dummy.json",
                max_beats=64,
                batch_size=1,
            ),
            model=config.ItgptModelConfig(
                model_arch="itgpt",
                d_model=16,
                n_heads=2,
                n_enc_layers=1,
                cnn_hidden=4,
            ),
            run=config.ItgptRunConfig(epoch=1, steps_per_epoch=1),
        )
        mdl = model_builder.build_model(exp)
        crit = models.ItgptPlacementLoss()
        opt = model_builder.build_optimizer(mdl, exp.run)
        flags = loss_step.compute_loss_flags(exp)
        bufs = loss_step.build_criterion_buffers(crit, mdl)
        noop = lambda *a, **kw: torch.zeros((), requires_grad=True)  # noqa: E731
        callables = loss_step.CompiledStepCallables(
            eval_model=mdl,
            forward_logits_fn=noop,
            forward_aux_fn=noop,
            forward_hold_fn=None,
            loss_from_outputs_fn=noop,
            rdrop_tail_fn=noop,
            forward_and_loss_fn=None,
            self_cond_step_fn=noop,
            val_criterion_fn=noop,
        )
        captured_hdur: list[torch.Tensor] = []

        def _capture_loss(**kw: object) -> torch.Tensor:
            hd = kw.get("hold_dur_targets")
            assert isinstance(hd, torch.Tensor)
            captured_hdur.append(hd.clone())
            return mdl.beat_cnn.conv1.weight.sum() * 0.0

        def _make_batch() -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
            return (
                {
                    "audio": torch.ones((1, 4, 32, 80, 3), dtype=torch.float32),
                    "bpm": torch.tensor([[120.0]], dtype=torch.float32),
                    "difficulty": torch.tensor([[5.0]], dtype=torch.float32),
                    "song_progress": torch.zeros((1, 4, 2), dtype=torch.float32),
                    "beat_mask": torch.ones((1, 4), dtype=torch.float32),
                    "_hold_dur_targets": torch.full((1, 4, 48), 2, dtype=torch.long),
                    "_real_beat_counts": (4,),
                },
                torch.zeros((1, 4, 48), dtype=torch.float32),
                torch.ones((1, 4), dtype=torch.float32),
            )

        # Case 1: silence_neg_prob=0.01 with rng.random() >= 0.01 -> must NOT call amax/any.
        rng_skip = mock.create_autospec(random.Random, instance=True)
        rng_skip.random.return_value = 0.99
        amax_calls = 0
        orig_amax = torch.Tensor.amax

        def _spy_amax(
            self_t: torch.Tensor, *args: object, **kwargs: object
        ) -> torch.Tensor:
            nonlocal amax_calls
            amax_calls += 1
            return orig_amax(self_t, *args, **kwargs)  # type: ignore[arg-type]

        _orig_zeros = torch.zeros
        with (
            mock.patch.object(
                step_exec,
                "compute_batch_loss",
                side_effect=_capture_loss,
                autospec=True,
            ),
            mock.patch.object(torch.Tensor, "amax", _spy_amax),
        ):
            step_exec.run_train_epoch(
                epoch_num=1,
                steps_per_epoch=1,
                train_iter=iter([_make_batch()]),
                raw_model=mdl,
                optimizer=opt,
                scaler=torch.amp.GradScaler("cuda", enabled=False),  # type: ignore[attr-defined]
                ema=None,
                experiment=exp,
                flags=flags,
                callables=callables,
                buffers=bufs,
                forward_and_loss_holder=[None],
                target_device=torch.device("cpu"),
                is_tpu=False,
                amp_dtype=None,
                audio_dtype=torch.float32,
                use_grad_scaler=False,
                silence_neg_prob=0.01,
                silence_rng=rng_skip,
                self_cond_rng=random.Random(2),
                grad_accum=1,
                clipnorm=1.0,
                tpu_sync_every=1,
                global_step=0,
            )
        self.assertEqual(amax_calls, 0)
        self.assertTrue(bool((captured_hdur[0] == 2).all().item()))

        # Case 2: silence triggered -> masks hold_dur_targets to -100 without .any() sync.
        captured_hdur.clear()
        any_calls = 0
        orig_any = torch.Tensor.any

        def _spy_any(
            self_t: torch.Tensor, *args: object, **kwargs: object
        ) -> torch.Tensor:
            nonlocal any_calls
            any_calls += 1
            return orig_any(self_t, *args, **kwargs)  # type: ignore[arg-type]

        _orig_zeros = torch.zeros
        with (
            mock.patch.object(
                step_exec,
                "compute_batch_loss",
                side_effect=_capture_loss,
                autospec=True,
            ),
            mock.patch.object(torch.Tensor, "any", _spy_any),
        ):
            step_exec.run_train_epoch(
                epoch_num=1,
                steps_per_epoch=1,
                train_iter=iter([_make_batch()]),
                raw_model=mdl,
                optimizer=opt,
                scaler=torch.amp.GradScaler("cuda", enabled=False),  # type: ignore[attr-defined]
                ema=None,
                experiment=exp,
                flags=flags,
                callables=callables,
                buffers=bufs,
                forward_and_loss_holder=[None],
                target_device=torch.device("cpu"),
                is_tpu=False,
                amp_dtype=None,
                audio_dtype=torch.float32,
                use_grad_scaler=False,
                silence_neg_prob=1.0,
                silence_rng=random.Random(0),
                self_cond_rng=random.Random(2),
                grad_accum=1,
                clipnorm=1.0,
                tpu_sync_every=1,
                global_step=0,
            )
        self.assertEqual(any_calls, 0)
        self.assertTrue(bool((captured_hdur[0] == -100).all().item()))

    def test_compute_batch_loss_aug_fused_fallback_and_grad_scaler(self) -> None:
        from unittest import mock

        from stepcovnet import runtime

        exp = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="mert",
                n_frames_per_beat=24,
                max_beats=64,
                batch_size=1,
                difficulty_source="density",
            ),
            model=config.ItgptModelConfig(
                model_arch="conformer",
                d_model=16,
                n_heads=2,
                n_enc_layers=1,
                cnn_hidden=4,
            ),
            run=config.ItgptRunConfig(
                epoch=1,
                steps_per_epoch=1,
                low_density_pos_boost=1.5,
                rdrop_kl_weight=0.0,
            ),
        )
        import dataclasses

        mdl = model_builder.build_model(exp, feature_dim=16)
        crit = models.ItgptPlacementLoss()
        flags = dataclasses.replace(
            loss_step.compute_loss_flags(exp),
            tempo_octave_aug_prob=1.0,
            beat_grid_jitter_max_frames=1,
        )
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
        inputs = {
            "audio": torch.ones((1, 4, 24, 16), dtype=torch.float32),
            "bpm": torch.tensor([[120.0]], dtype=torch.float32),
            "difficulty": torch.tensor([[1.0]], dtype=torch.float32),
            "song_progress": torch.zeros((1, 4, 2), dtype=torch.float32),
        }
        slots = torch.zeros((1, 4, 48), dtype=torch.float32)
        mask = torch.ones((1, 4), dtype=torch.float32)
        sub_off = torch.zeros((1, 4, 48), dtype=torch.float32)
        hdur = torch.full((1, 4, 48), -100, dtype=torch.long)

        # Fused TPU fallback (315-326) + tempo octave + jitter via beat_grid_jitter_fn.
        def _boom(*_a: object, **_kw: object) -> torch.Tensor:
            raise RuntimeError("fused boom")

        holder: list[object] = [_boom]
        loss = step_exec.compute_batch_loss(
            inputs=inputs,
            slots=slots,
            mask=mask,
            hold_slots=None,
            teacher_probs=None,
            teacher_mask=None,
            flags=flags,
            callables=callables,
            buffers=bufs,
            target_device=torch.device("cpu"),
            is_tpu=False,
            amp_dtype=None,
            self_cond_rng=random.Random(0),
            forward_and_loss_holder=holder,
            subslot_offsets=sub_off,
            hold_dur_targets=hdur,
            training=True,
        )
        self.assertIsNone(holder[0])
        self.assertEqual(loss.ndim, 0)

        # Fallback jitter (callables.beat_grid_jitter_fn is None) (149-160).
        no_jit_callables = loss_step.CompiledStepCallables(
            eval_model=mdl,
            forward_logits_fn=mdl.forward_logits,
            forward_aux_fn=mdl.forward_with_aux,
            forward_hold_fn=None,
            loss_from_outputs_fn=callables.loss_from_outputs_fn,
            rdrop_tail_fn=callables.rdrop_tail_fn,
            forward_and_loss_fn=None,
            self_cond_step_fn=callables.self_cond_step_fn,
            val_criterion_fn=crit,
            beat_grid_jitter_fn=None,
        )
        loss2 = step_exec.compute_batch_loss(
            inputs=inputs,
            slots=slots,
            mask=mask,
            hold_slots=None,
            teacher_probs=None,
            teacher_mask=None,
            flags=flags,
            callables=no_jit_callables,
            buffers=bufs,
            target_device=torch.device("cpu"),
            is_tpu=False,
            amp_dtype=None,
            self_cond_rng=random.Random(0),
            forward_and_loss_holder=[None],
            subslot_offsets=sub_off,
            hold_dur_targets=hdur,
            training=True,
        )
        self.assertEqual(loss2.ndim, 0)

        # run_train_epoch with use_grad_scaler=True (571, 586-590), clipnorm=0.0,
        # and grad_accum=2 + is_tpu sync mark_step (635).
        opt = model_builder.build_optimizer(mdl, exp.run)
        fake_scaler = mock.Mock(spec=["scale", "unscale_", "step", "update"])
        fake_scaler.scale.side_effect = lambda x: x
        batch = (
            {
                **inputs,
                "_teacher_probs": torch.zeros((1, 4, 48), dtype=torch.float32),
                "_teacher_mask": torch.ones((1, 4), dtype=torch.float32),
                "_subslot_offsets": sub_off,
                "_hold_dur_targets": hdur,
            },
            slots,
            mask,
        )
        step_exec.run_train_epoch(
            epoch_num=1,
            steps_per_epoch=1,
            train_iter=iter([batch]),
            raw_model=mdl,
            optimizer=opt,
            scaler=fake_scaler,
            ema=None,
            experiment=exp,
            flags=flags,
            callables=callables,
            buffers=bufs,
            forward_and_loss_holder=[None],
            target_device=torch.device("cpu"),
            is_tpu=False,
            amp_dtype=None,
            audio_dtype=torch.float32,
            use_grad_scaler=True,
            silence_neg_prob=0.0,
            silence_rng=random.Random(1),
            self_cond_rng=random.Random(2),
            grad_accum=1,
            clipnorm=1.0,
            tpu_sync_every=1,
            global_step=0,
        )
        fake_scaler.step.assert_called_once_with(opt)
        fake_scaler.update.assert_called_once_with()
        # clipnorm=0.0 + is_tpu=True with grad_accum=2 (601, 635).
        with mock.patch.object(runtime, "mark_step", autospec=True) as ms:
            step_exec.run_train_epoch(
                epoch_num=1,
                steps_per_epoch=2,
                train_iter=iter([batch, batch]),
                raw_model=mdl,
                optimizer=opt,
                scaler=fake_scaler,
                ema=None,
                experiment=exp,
                flags=flags,
                callables=callables,
                buffers=bufs,
                forward_and_loss_holder=[None],
                target_device=torch.device("cpu"),
                is_tpu=True,
                amp_dtype=None,
                audio_dtype=torch.float32,
                use_grad_scaler=False,
                silence_neg_prob=0.0,
                silence_rng=random.Random(1),
                self_cond_rng=random.Random(2),
                grad_accum=2,
                clipnorm=0.0,
                tpu_sync_every=1,
                global_step=0,
            )
            self.assertTrue(ms.called)

        # use_grad_scaler=True with clipnorm=0.0 (586->589).
        step_exec.run_train_epoch(
            epoch_num=1,
            steps_per_epoch=1,
            train_iter=iter([batch]),
            raw_model=mdl,
            optimizer=opt,
            scaler=fake_scaler,
            ema=None,
            experiment=exp,
            flags=flags,
            callables=callables,
            buffers=bufs,
            forward_and_loss_holder=[None],
            target_device=torch.device("cpu"),
            is_tpu=False,
            amp_dtype=None,
            audio_dtype=torch.float32,
            use_grad_scaler=True,
            silence_neg_prob=0.0,
            silence_rng=random.Random(1),
            self_cond_rng=random.Random(2),
            grad_accum=1,
            clipnorm=0.0,
            tpu_sync_every=1,
            global_step=0,
        )

        # R-Drop + self-cond + remasked_pair + is_tpu=True (46, 211->224, 222-223).
        flags_rd = dataclasses.replace(
            flags,
            tempo_octave_aug_prob=0.0,
            beat_grid_jitter_max_frames=0,
            rdrop_kl_weight=0.1,
            self_cond_prob=1.0,
            self_cond_dropout=0.0,
            self_cond_mask_top_ratio=0.5,
            self_cond_masked_loss_weight=2.0,
            self_cond_phrase_block_prob=0.35,
            self_cond_hard_anchor_prob=0.25,
        )
        loss_rd = step_exec.compute_batch_loss(
            inputs=inputs,
            slots=slots,
            mask=mask,
            hold_slots=None,
            teacher_probs=None,
            teacher_mask=None,
            flags=flags_rd,
            callables=no_jit_callables,
            buffers=bufs,
            target_device=torch.device("cpu"),
            is_tpu=True,
            amp_dtype=None,
            self_cond_rng=random.Random(0),
            forward_and_loss_holder=[None],
            subslot_offsets=sub_off,
            hold_dur_targets=hdur,
            training=True,
        )
        self.assertEqual(loss_rd.ndim, 0)

        # R-Drop + self-cond with self_cond_masked_loss_weight == 1.0 (211->224).
        flags_rd_nw = dataclasses.replace(
            flags_rd,
            self_cond_masked_loss_weight=1.0,
            self_cond_phrase_block_prob=0.0,
            self_cond_hard_anchor_prob=0.0,
        )
        loss_rd_nw = step_exec.compute_batch_loss(
            inputs=inputs,
            slots=slots,
            mask=mask,
            hold_slots=None,
            teacher_probs=None,
            teacher_mask=None,
            flags=flags_rd_nw,
            callables=no_jit_callables,
            buffers=bufs,
            target_device=torch.device("cpu"),
            is_tpu=False,
            amp_dtype=None,
            self_cond_rng=random.Random(0),
            forward_and_loss_holder=[None],
            subslot_offsets=sub_off,
            hold_dur_targets=hdur,
            training=True,
        )
        self.assertEqual(loss_rd_nw.ndim, 0)

        # Cover preloaded_on_device CUDA branch (462-475) and grad_norm is None (604->611).
        cuda_dev = torch.device("cuda", 0)

        class _MaskWithCudaDev:
            device = cuda_dev

        batch_pre = (
            {
                **inputs,
                "_teacher_probs": torch.zeros((1, 4, 48), dtype=torch.float32),
                "_teacher_mask": torch.ones((1, 4), dtype=torch.float32),
                "_subslot_offsets": sub_off,
                "_hold_dur_targets": hdur,
            },
            slots,
            _MaskWithCudaDev(),
        )
        orig_compute = step_exec.compute_batch_loss

        def _fake_compute(**kw: object) -> torch.Tensor:
            return orig_compute(
                **{
                    **kw,
                    "mask": mask,
                    "target_device": torch.device("cpu"),
                }  # type: ignore[arg-type]
            )

        _orig_zeros = torch.zeros
        with (
            mock.patch.object(
                step_exec,
                "compute_batch_loss",
                side_effect=_fake_compute,
                autospec=True,
            ),
            mock.patch.object(
                runtime, "clip_grad_norm", return_value=None, autospec=True
            ),
            mock.patch.object(runtime, "optimizer_step", autospec=True),
            mock.patch.object(
                torch,
                "zeros",
                side_effect=lambda *a, **kw: _orig_zeros(
                    *a, **{k: v for k, v in kw.items() if k != "device"}
                ),
                autospec=True,
            ),
        ):
            step_exec.run_train_epoch(
                epoch_num=1,
                steps_per_epoch=1,
                train_iter=iter([batch_pre]),
                raw_model=mdl,
                optimizer=opt,
                scaler=fake_scaler,
                ema=None,
                experiment=exp,
                flags=flags,
                callables=callables,
                buffers=bufs,
                forward_and_loss_holder=[None],
                target_device=cuda_dev,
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
