"""Public-API tests for stepcovnet.itgpt.trainers.step_exec."""

from __future__ import annotations

import random
import unittest

import numpy as np
import torch

from stepcovnet.ddcl import constants as ddcl_constants
from stepcovnet.ddcl import datasets as ddcl_datasets
from stepcovnet.itgpt import config, constants, datasets, models
from stepcovnet.itgpt.trainers import loss_step, model_builder, step_exec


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
