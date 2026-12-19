from __future__ import annotations

import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np

from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import config, constants, datasets, evaluation, trainers
from stepcovnet.stage1.trainers import loop


class LoopTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in loop.__all__))
        for sym in loop.__all__:
            self.assertTrue(hasattr(loop, sym), sym)

    def test_train_placement_single_epoch_mocked_splits(self) -> None:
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
        report = evaluation.Slot48EvalReport(
            f1_at_05=0.5,
            f1_max=0.6,
            best_threshold=0.5,
            null_f1_at_05=0.1,
            n_charts=1,
            n_beats=6,
            counts_at_05=evaluation.Slot48Counts(1, 0, 1),
        )
        with tempfile.TemporaryDirectory() as tmp:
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
                run=config.ItgptRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    validation_steps=1,
                    eval_slot_f1_every=1,
                    callback_root_dir=str(pathlib.Path(tmp) / "callbacks"),
                    model_output_dir=str(pathlib.Path(tmp) / "out"),
                    model_name="toy",
                ),
            )
            with (
                mock.patch.object(
                    datasets, "load_split_charts", return_value=[chart], autospec=True
                ),
                mock.patch.object(
                    evaluation, "evaluate_slot48", return_value=report, autospec=True
                ),
            ):
                mdl = trainers.train_placement(exp, device="cpu")
            self.assertIsNotNone(mdl)
            self.assertTrue((pathlib.Path(tmp) / "out" / "toy.pt").is_file())

    def test_train_placement_wave18_supervision_options(self) -> None:
        slots = np.zeros((6, constants.N_SLOTS), dtype=np.float32)
        slots[0, 12] = 1.0
        slots[1, 8] = 1.0
        slots[2, 15] = 1.0
        chart = ddcl_datasets.DdclChart(
            song_key="pack/song_w18",
            difficulty="hard",
            meter=8,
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
            slots=slots,
            memlen=0,
        )
        report = evaluation.Slot48EvalReport(
            f1_at_05=0.5,
            f1_max=0.6,
            best_threshold=0.5,
            null_f1_at_05=0.1,
            n_charts=1,
            n_beats=6,
            counts_at_05=evaluation.Slot48Counts(1, 0, 1),
        )
        with tempfile.TemporaryDirectory() as tmp:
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
                run=config.ItgptRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    validation_steps=1,
                    eval_slot_f1_every=1,
                    dice_loss_weight=0.08,
                    dice_slot_scope="subdiv_grouped",
                    grid_weight_24th=1.5,
                    grid_weight_swung16=1.0,
                    subdiv_swung16_pos_weight=5.0,
                    subdiv_confusion_neg_weight=2.5,
                    callback_root_dir=str(pathlib.Path(tmp) / "callbacks"),
                    model_output_dir=str(pathlib.Path(tmp) / "out"),
                    model_name="toy_w18",
                ),
            )
            with (
                mock.patch.object(
                    datasets, "load_split_charts", return_value=[chart], autospec=True
                ),
                mock.patch.object(
                    evaluation, "evaluate_slot48", return_value=report, autospec=True
                ),
            ):
                mdl = trainers.train_placement(exp, device="cpu")
            self.assertIsNotNone(mdl)
            self.assertTrue((pathlib.Path(tmp) / "out" / "toy_w18.pt").is_file())

    def test_resume_preserves_resumed_vocab_for_beat_hmm_params(self) -> None:
        """Resuming with beat_vocab_size > 0 must use resumed vocab/HMM, not zeros."""
        import torch

        slots = np.zeros((6, constants.N_SLOTS), dtype=np.float32)
        slots[0, 0] = 1.0
        slots[1, 12] = 1.0
        chart = ddcl_datasets.DdclChart(
            song_key="pack/song_hmm",
            difficulty="easy",
            meter=5,
            beat_audio=np.zeros((6, 24, 8), dtype=np.float32),
            stream=np.zeros((6, ddcl_constants.STREAM_DIM), dtype=np.float32),
            slots=slots,
            memlen=0,
        )
        report = evaluation.Slot48EvalReport(
            f1_at_05=0.5,
            f1_max=0.6,
            best_threshold=0.5,
            null_f1_at_05=0.1,
            n_charts=1,
            n_beats=6,
            counts_at_05=evaluation.Slot48Counts(1, 0, 1),
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = pathlib.Path(tmp) / "out"
            exp = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path="dummy.json",
                    max_beats=64,
                    batch_size=1,
                    audio_feature_type="mert",
                    n_frames_per_beat=24,
                ),
                model=config.ItgptModelConfig(
                    model_arch="conformer",
                    d_model=16,
                    n_heads=2,
                    n_enc_layers=1,
                    cnn_hidden=4,
                    beat_vocab_size=4,
                ),
                run=config.ItgptRunConfig(
                    epoch=2,
                    steps_per_epoch=1,
                    validation_steps=1,
                    eval_slot_f1_every=0,
                    resume=True,
                    backup_every_epochs=1,
                    beat_vocab_loss_weight=0.1,
                    callback_root_dir=str(pathlib.Path(tmp) / "callbacks"),
                    model_output_dir=str(out_dir),
                    model_name="toy_hmm",
                ),
            )
            # Build a model with a custom non-default beat_vocab_patterns (e.g. from init_weights)
            # and save it as a backup checkpoint at epoch 1 without beat_hmm_params in backup.
            base_mdl = trainers.build_model(exp, feature_dim=8)
            custom_vocab = torch.zeros((5, constants.N_SLOTS), dtype=torch.float32)
            custom_vocab[1, 24] = 1.0  # distinct pattern not in `chart`
            custom_vocab[2, 36] = 1.0
            base_mdl.set_beat_vocab_patterns(custom_vocab)
            opt = trainers.build_optimizer(base_mdl, exp.run)
            backup_path = out_dir / trainers.BACKUP_DIRNAME / trainers.BACKUP_FILENAME
            trainers.pc.save_checkpoint(
                base_mdl,
                backup_path,
                extra={
                    "completed_epoch": 1,
                    "global_step": 1,
                    "optimizer_state_dict": opt.state_dict(),
                },
            )

            with (
                mock.patch.object(
                    datasets, "load_split_charts", return_value=[chart], autospec=True
                ),
                mock.patch.object(
                    evaluation, "evaluate_slot48", return_value=report, autospec=True
                ),
            ):
                resumed_mdl = trainers.train_placement(exp, device="cpu")

            hmm_vocab = resumed_mdl.beat_hmm_params[0]
            np.testing.assert_allclose(hmm_vocab, custom_vocab.numpy(), atol=1e-6)
