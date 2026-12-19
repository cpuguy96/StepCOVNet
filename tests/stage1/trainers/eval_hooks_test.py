from __future__ import annotations

import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import config, constants, datasets, evaluation
from stepcovnet.stage1.models.baselines import itgpt as models
from stepcovnet.stage1.trainers import common, eval_hooks, loss_step, model_builder


class EvalHooksTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in eval_hooks.__all__))
        for sym in eval_hooks.__all__:
            self.assertTrue(hasattr(eval_hooks, sym), sym)

    def test_val_loss_pass_and_backup_extra(self) -> None:
        exp = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(
                training_index_path="dummy.json",
                max_beats=64,
            ),
            model=config.ItgptModelConfig(
                model_arch="itgpt",
                d_model=16,
                n_heads=2,
                n_enc_layers=1,
                cnn_hidden=4,
            ),
            run=config.ItgptRunConfig(epoch=1, validation_steps=1),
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
        val_batch = next(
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
        mean_val = eval_hooks.run_val_loss_pass(
            raw_model=mdl,
            val_loader=None,
            prepacked_val_batches=[val_batch],
            validation_steps=1,
            target_device=torch.device("cpu"),
            is_tpu=False,
            amp_dtype=None,
            audio_dtype=torch.float32,
            callables=callables,
            buffers=bufs,
        )
        self.assertGreaterEqual(mean_val, 0.0)

        extra = eval_hooks.build_backup_extra(
            epoch_num=1,
            global_step=4,
            optimizer=opt,
            ema=None,
            is_tpu=False,
            best_val_loss=mean_val,
            best_slot_f1=0.5,
            best_slot_f1_epoch=1,
            es_bad_evals=0,
        )
        self.assertEqual(extra["completed_epoch"], 1)

        report = evaluation.Slot48EvalReport(
            f1_at_05=0.5,
            f1_max=0.6,
            best_threshold=0.5,
            null_f1_at_05=0.1,
            n_charts=1,
            n_beats=4,
            counts_at_05=evaluation.Slot48Counts(1, 0, 1),
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = pathlib.Path(tmp)
            with mock.patch.object(
                evaluation, "evaluate_slot48", return_value=report, autospec=True
            ):
                eval_hooks.evaluate_final_checkpoints(
                    raw_model=mdl,
                    eval_model=mdl,
                    val_charts=[],
                    experiment=exp,
                    output_dir=out_dir,
                    best_path=out_dir / "best.pt",
                    best_slot_f1_path=out_dir / "best_slot_f1.pt",
                    target_device=torch.device("cpu"),
                    is_tpu=False,
                    amp_dtype=None,
                    val_eval_batch_size=1,
                    tpu_pad_buckets=None,
                )
            self.assertTrue((out_dir / common.LAST_EVAL_FILENAME).is_file())
