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
