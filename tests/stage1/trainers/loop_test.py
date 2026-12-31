from __future__ import annotations

import dataclasses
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

    def test_train_placement_kd_errors_init_missing_and_optional_flags(self) -> None:
        chart = ddcl_datasets.DdclChart(
            song_key="pack/song_opt",
            difficulty="easy",
            meter=5,
            beat_audio=np.zeros((6, 24, 8), dtype=np.float32),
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
            out_dir = pathlib.Path(tmp) / "out"
            base_ds = config.ItgptDatasetConfig(
                training_index_path="dummy.json",
                max_beats=64,
                batch_size=1,
                audio_feature_type="mert",
                n_frames_per_beat=24,
                secondary_mert_cache_suffix=".sec.npy",
                tertiary_mert_cache_suffix=".tert.npy",
                preserve_primary_layers=True,
                lazy_mert_cache_size=4,
            )
            base_model = config.ItgptModelConfig(
                model_arch="conformer",
                d_model=16,
                n_heads=2,
                n_enc_layers=1,
                cnn_hidden=4,
                beat_vocab_size=2,
                use_hold_duration_head=True,
                hold_event_head=True,
                hold_active_head=True,
                subslot_offset_head=True,
            )
            # Missing init_weights_path (183).
            exp_bad_init = config.ItgptExperimentConfig(
                dataset=base_ds,
                model=base_model,
                run=config.ItgptRunConfig(
                    epoch=1,
                    init_weights_path=str(pathlib.Path(tmp) / "missing.pt"),
                    model_output_dir=str(out_dir),
                    callback_root_dir=str(pathlib.Path(tmp) / "cb"),
                ),
            )
            with (
                mock.patch.object(
                    datasets, "load_split_charts", return_value=[chart], autospec=True
                ),
                self.assertRaises(FileNotFoundError),
            ):
                trainers.train_placement(exp_bad_init, device="cpu")

            # Empty kd_teacher_probs_path when kd_loss_weight > 0 (370).
            exp_no_kd = config.ItgptExperimentConfig(
                dataset=base_ds,
                model=base_model,
                run=config.ItgptRunConfig(
                    epoch=1,
                    kd_loss_weight=0.5,
                    model_output_dir=str(out_dir),
                    callback_root_dir=str(pathlib.Path(tmp) / "cb"),
                ),
            )
            with (
                mock.patch.object(
                    datasets, "load_split_charts", return_value=[chart], autospec=True
                ),
                self.assertRaisesRegex(ValueError, "kd_teacher_probs_path"),
            ):
                trainers.train_placement(exp_no_kd, device="cpu")

            # Full run with acoustic balance, density_subdiv, hold_dur, subslot_offset,
            # secondary/tertiary/preserve_primary_layers, existing backup dir deleted (155),
            # jit_compile=True (mocked compile_placement_blocks), early stopping (756).
            (out_dir / trainers.BACKUP_DIRNAME).mkdir(parents=True, exist_ok=True)
            (out_dir / trainers.BACKUP_DIRNAME / "stale").write_text("x")
            exp_full = config.ItgptExperimentConfig(
                dataset=dataclasses.replace(
                    base_ds, source_max_weight_frac={"toy": 1.0}
                ),
                model=base_model,
                run=config.ItgptRunConfig(
                    epoch=2,
                    steps_per_epoch=1,
                    validation_steps=1,
                    eval_slot_f1_every=1,
                    early_stopping_patience=1,
                    backup_every_epochs=1,
                    use_ema=True,
                    jit_compile=True,
                    density_subdiv_chart_sampling=True,
                    acoustic_balance_power=0.5,
                    subslot_offset_loss_weight=0.1,
                    hold_dur_loss_weight=0.1,
                    callback_root_dir=str(pathlib.Path(tmp) / "cb"),
                    model_output_dir=str(out_dir),
                    model_name="full_toy",
                ),
            )
            # First eval returns 0.5, second returns 0.4 -> triggers early stopping!
            bad_report = evaluation.Slot48EvalReport(
                f1_at_05=0.4,
                f1_max=0.4,
                best_threshold=0.5,
                null_f1_at_05=0.1,
                n_charts=1,
                n_beats=6,
                counts_at_05=evaluation.Slot48Counts(1, 0, 1),
            )
            with (
                mock.patch.object(
                    datasets, "load_split_charts", return_value=[chart], autospec=True
                ),
                mock.patch.object(
                    datasets,
                    "resolve_ssl_feature_layout",
                    return_value=(8, 1, 2),
                    autospec=True,
                ),
                mock.patch.object(
                    datasets,
                    "resolve_secondary_feature_dim",
                    return_value=2,
                    autospec=True,
                ),
                mock.patch.object(
                    datasets,
                    "resolve_tertiary_feature_dim",
                    return_value=2,
                    autospec=True,
                ),
                mock.patch.object(
                    datasets,
                    "compute_density_subdiv_chart_weights",
                    return_value=np.array([1.0], dtype=np.float32),
                    autospec=True,
                ),
                mock.patch.object(
                    datasets,
                    "compute_acoustic_balanced_chart_weights",
                    return_value=np.array([1.0], dtype=np.float32),
                    autospec=True,
                ),
                mock.patch.object(
                    evaluation,
                    "evaluate_slot48_and_holds",
                    side_effect=[(report, {}), (bad_report, {})],
                    autospec=True,
                ),
                mock.patch.object(
                    evaluation,
                    "evaluate_slot48",
                    return_value=report,
                    autospec=True,
                ),
                mock.patch.object(
                    trainers,
                    "compile_placement_blocks",
                    autospec=True,
                ),
            ):
                mdl = trainers.train_placement(exp_full, device="cpu")
            self.assertIsNotNone(mdl)
            self.assertTrue((out_dir / "full_toy.pt").is_file())

    def test_train_placement_mert_no_layout_hook_and_resume_ema_hmm(self) -> None:
        from stepcovnet import runtime

        chart = ddcl_datasets.DdclChart(
            song_key="pack/song_m2",
            difficulty="easy",
            meter=5,
            beat_audio=np.zeros((6, 24, 8), dtype=np.float32),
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
                    hold_event_head=True,
                ),
                run=config.ItgptRunConfig(
                    epoch=2,
                    steps_per_epoch=1,
                    validation_steps=1,
                    eval_slot_f1_every=0,
                    use_ema=True,
                    resume=True,
                    backup_every_epochs=1,
                    callback_root_dir=str(pathlib.Path(tmp) / "cb"),
                    model_output_dir=str(out_dir),
                    model_name="m2",
                ),
            )
            base_mdl = trainers.build_model(exp, feature_dim=8)
            opt = trainers.build_optimizer(base_mdl, exp.run)
            ema = runtime.ModelEMA(base_mdl, momentum=0.9)
            backup_path = out_dir / trainers.BACKUP_DIRNAME / trainers.BACKUP_FILENAME
            hmm_p = (
                np.zeros((2, 48), dtype=np.float32),
                np.zeros((2,), dtype=np.float64),
                np.zeros((2, 2), dtype=np.float64),
            )
            trainers.save_checkpoint(
                base_mdl,
                backup_path,
                extra={
                    "completed_epoch": 1,
                    "global_step": 1,
                    "optimizer_state_dict": opt.state_dict(),
                    "ema_state_dict": ema.state_dict(),
                    "beat_hmm_params": hmm_p,
                },
            )
            # Cover 129-130 (no resolve_ssl_feature_layout on datasets facade),
            # 293 (ema resume), 298 (beat_hmm_params resume), 311->326 (no slots).
            with (
                mock.patch.object(
                    datasets, "load_split_charts", return_value=[chart], autospec=True
                ),
                mock.patch.object(
                    evaluation, "evaluate_slot48", return_value=report, autospec=True
                ),
                mock.patch.object(datasets, "resolve_ssl_feature_layout", new=None),
            ):
                mdl = trainers.train_placement(exp, device="cpu")
            self.assertIsNotNone(mdl)

            # Cover 218-224 (TPU eval compile fallback) & 229 & 738 (TPU sync on backup).
            exp_tpu = config.ItgptExperimentConfig(
                dataset=exp.dataset,
                model=exp.model,
                run=config.ItgptRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    validation_steps=1,
                    eval_slot_f1_every=0,
                    backup_every_epochs=1,
                    callback_root_dir=str(pathlib.Path(tmp) / "cb2"),
                    model_output_dir=str(pathlib.Path(tmp) / "out2"),
                    model_name="m_tpu",
                ),
            )
            import types

            import torch

            _orig_zeros = torch.zeros
            tpu_dev = types.SimpleNamespace(type="tpu")
            with (
                mock.patch.object(
                    datasets, "load_split_charts", return_value=[chart], autospec=True
                ),
                mock.patch.object(
                    evaluation, "evaluate_slot48", return_value=report, autospec=True
                ),
                mock.patch.object(
                    runtime, "resolve_device", return_value=tpu_dev, autospec=True
                ),
                mock.patch.object(
                    runtime, "is_tpu_device", return_value=True, autospec=True
                ),
                mock.patch.object(
                    runtime,
                    "compile_for_device",
                    side_effect=RuntimeError("no xla"),
                    autospec=True,
                ),
                mock.patch.object(
                    runtime,
                    "compile_tpu_callable",
                    side_effect=lambda fn, dev: fn,
                    autospec=True,
                ),
                mock.patch.object(runtime, "prepare_model_for_tpu", autospec=True),
                mock.patch.object(runtime, "synchronize", autospec=True),
                mock.patch.object(runtime, "mark_step", autospec=True),
                mock.patch.object(runtime, "optimizer_step", autospec=True),
                mock.patch.object(
                    runtime, "resolve_amp_dtype", return_value=None, autospec=True
                ),
                mock.patch.object(
                    runtime,
                    "configure_cuda_performance",
                    return_value=False,
                    autospec=True,
                ),
                mock.patch.object(
                    datasets,
                    "resolve_tpu_pad_buckets",
                    return_value=None,
                    autospec=True,
                ),
                mock.patch.object(
                    torch.nn.Module,
                    "to",
                    side_effect=lambda self_m, *a, **kw: self_m,
                    autospec=True,
                ),
                mock.patch.object(
                    torch.accelerator,
                    "current_stream",
                    return_value=types.SimpleNamespace(is_capturing=lambda: False),
                    autospec=True,
                ),
                mock.patch.object(
                    trainers,
                    "move_batch",
                    side_effect=lambda batch, dev, **kw: (
                        batch[0],
                        batch[1],
                        batch[2],
                        (batch[3] if len(batch) > 3 else None),
                    ),
                    autospec=True,
                ),
                mock.patch.object(
                    torch,
                    "zeros",
                    side_effect=lambda *a, **kw: _orig_zeros(
                        *a, **{k: v for k, v in kw.items() if k != "device"}
                    ),
                    autospec=True,
                ),
            ):
                trainers.train_placement(exp_tpu, device="cpu")

            # Cover 155 (rmtree stale backup when resume=False), 446 (include_hold_context_targets),
            # 450 (song_locality_repeats > 1), 494-495 (preload_val=True), 760->762 (workers>0).
            stale_dir = pathlib.Path(tmp) / "out_stale"
            (stale_dir / trainers.BACKUP_DIRNAME).mkdir(parents=True, exist_ok=True)
            (stale_dir / trainers.BACKUP_DIRNAME / "old.pt").write_bytes(b"x")
            exp_stale = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path="dummy.json",
                    max_beats=64,
                    batch_size=1,
                    audio_feature_type="mert",
                    n_frames_per_beat=24,
                    lazy_mert_cache_size=4,
                ),
                model=config.ItgptModelConfig(
                    model_arch="conformer",
                    d_model=16,
                    n_heads=2,
                    n_enc_layers=1,
                    cnn_hidden=4,
                    hold_event_head=True,
                    hold_active_head=True,
                    beat_vocab_size=2,
                ),
                run=config.ItgptRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    validation_steps=1,
                    eval_slot_f1_every=0,
                    resume=False,
                    hold_active_loss_weight=0.1,
                    callback_root_dir=str(pathlib.Path(tmp) / "cb3"),
                    model_output_dir=str(stale_dir),
                    model_name="m_stale",
                ),
            )
            with (
                mock.patch.object(
                    datasets, "load_split_charts", return_value=[chart], autospec=True
                ),
                mock.patch.object(
                    evaluation, "evaluate_slot48", return_value=report, autospec=True
                ),
                mock.patch.object(
                    trainers,
                    "resolve_song_locality_window",
                    return_value=2,
                    autospec=True,
                ),
                mock.patch.object(
                    trainers,
                    "resolve_song_locality_repeats",
                    return_value=2,
                    autospec=True,
                ),
                mock.patch.object(
                    loop, "should_preload_val_batches", return_value=True, autospec=True
                ),
                mock.patch.object(
                    trainers, "resolve_train_num_workers", return_value=1, autospec=True
                ),
            ):
                trainers.train_placement(exp_stale, device="cpu")
            self.assertFalse((stale_dir / trainers.BACKUP_DIRNAME).exists())

            # Simulated CUDA path in loop.py (190->204, 469-473, 505-510, 557-562, 672, 700, 704, 759).
            from stepcovnet.stage1.trainers import cuda_prefetch

            class _FakeCudaPf:
                def __init__(self, src: object, dev: object, **kw: object) -> None:
                    del dev, kw
                    self._it = iter(src)  # type: ignore[arg-type]

                def __iter__(self) -> _FakeCudaPf:
                    return self

                def __next__(self) -> object:
                    return next(self._it)

                def close(self) -> None:
                    pass

            cuda_dev = torch.device("cuda", 0)
            exp_cuda = config.ItgptExperimentConfig(
                dataset=exp.dataset,
                model=config.ItgptModelConfig(
                    model_arch="conformer",
                    d_model=16,
                    n_heads=2,
                    n_enc_layers=1,
                    cnn_hidden=4,
                    beat_vocab_size=2,
                ),
                run=config.ItgptRunConfig(
                    epoch=2,
                    steps_per_epoch=1,
                    validation_steps=1,
                    eval_slot_f1_every=2,
                    resume=False,
                    callback_root_dir=str(pathlib.Path(tmp) / "cb_c"),
                    model_output_dir=str(pathlib.Path(tmp) / "out_c"),
                    model_name="m_c",
                ),
            )
            nonzero_mdl = trainers.build_model(exp_cuda, feature_dim=8)
            nonzero_mdl.set_beat_vocab_patterns(
                torch.ones((3, constants.N_SLOTS), dtype=torch.float32)
            )
            with (
                mock.patch.object(
                    datasets, "load_split_charts", return_value=[chart], autospec=True
                ),
                mock.patch.object(
                    evaluation, "evaluate_slot48", return_value=report, autospec=True
                ),
                mock.patch.object(
                    trainers, "build_model", return_value=nonzero_mdl, autospec=True
                ),
                mock.patch.object(
                    runtime, "resolve_device", return_value=cuda_dev, autospec=True
                ),
                mock.patch.object(
                    runtime, "resolve_amp_dtype", return_value=None, autospec=True
                ),
                mock.patch.object(
                    runtime,
                    "configure_cuda_performance",
                    return_value=False,
                    autospec=True,
                ),
                mock.patch.object(
                    cuda_prefetch,
                    "should_use_cuda_async_prefetch",
                    return_value=True,
                    autospec=True,
                ),
                mock.patch.object(
                    cuda_prefetch,
                    "default_max_pinned_slab_bytes",
                    return_value=1024,
                    autospec=True,
                ),
                mock.patch.object(
                    cuda_prefetch, "CudaAsyncBatchPrefetcher", new=_FakeCudaPf
                ),
                mock.patch.object(
                    torch.cuda, "is_available", return_value=True, autospec=True
                ),
                mock.patch.object(
                    torch.cuda,
                    "get_device_properties",
                    return_value=types.SimpleNamespace(total_memory=8 * 1024**3),
                    autospec=True,
                ),
                mock.patch.object(
                    torch.cuda,
                    "memory_reserved",
                    return_value=int(7.5 * 1024**3),
                    autospec=True,
                ),
                mock.patch.object(torch.cuda, "empty_cache", autospec=True),
                mock.patch.object(torch.cuda, "reset_peak_memory_stats", autospec=True),
                mock.patch.object(
                    trainers, "resolve_train_num_workers", return_value=0, autospec=True
                ),
                mock.patch.object(
                    trainers,
                    "resolve_train_pin_memory",
                    return_value=False,
                    autospec=True,
                ),
                mock.patch.object(
                    torch.nn.Module,
                    "to",
                    side_effect=lambda self_m, *a, **kw: self_m,
                    autospec=True,
                ),
                mock.patch.object(
                    torch.accelerator,
                    "current_stream",
                    return_value=types.SimpleNamespace(is_capturing=lambda: False),
                    autospec=True,
                ),
                mock.patch.object(
                    trainers,
                    "move_batch",
                    side_effect=lambda batch, dev, **kw: (
                        batch[0],
                        batch[1],
                        batch[2],
                        (batch[3] if len(batch) > 3 else None),
                    ),
                    autospec=True,
                ),
                mock.patch.object(
                    torch,
                    "zeros",
                    side_effect=lambda *a, **kw: _orig_zeros(
                        *a, **{k: v for k, v in kw.items() if k != "device"}
                    ),
                    autospec=True,
                ),
            ):
                trainers.train_placement(exp_cuda, device="cpu")

            # Also cover max_pinned_slab=0 (471->474) & get_device_properties error (509-510).
            exp_cuda2 = config.ItgptExperimentConfig(
                dataset=exp.dataset,
                model=exp_cuda.model,
                run=config.ItgptRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    validation_steps=1,
                    eval_slot_f1_every=0,
                    resume=False,
                    callback_root_dir=str(pathlib.Path(tmp) / "cb_c2"),
                    model_output_dir=str(pathlib.Path(tmp) / "out_c2"),
                    model_name="m_c2",
                ),
            )
            with (
                mock.patch.object(
                    datasets, "load_split_charts", return_value=[chart], autospec=True
                ),
                mock.patch.object(
                    evaluation, "evaluate_slot48", return_value=report, autospec=True
                ),
                mock.patch.object(
                    trainers, "build_model", return_value=nonzero_mdl, autospec=True
                ),
                mock.patch.object(
                    runtime, "resolve_device", return_value=cuda_dev, autospec=True
                ),
                mock.patch.object(
                    runtime, "resolve_amp_dtype", return_value=None, autospec=True
                ),
                mock.patch.object(
                    runtime,
                    "configure_cuda_performance",
                    return_value=False,
                    autospec=True,
                ),
                mock.patch.object(
                    cuda_prefetch,
                    "should_use_cuda_async_prefetch",
                    return_value=True,
                    autospec=True,
                ),
                mock.patch.object(
                    cuda_prefetch,
                    "default_max_pinned_slab_bytes",
                    return_value=0,
                    autospec=True,
                ),
                mock.patch.object(
                    cuda_prefetch, "CudaAsyncBatchPrefetcher", new=_FakeCudaPf
                ),
                mock.patch.object(
                    torch.cuda, "is_available", return_value=True, autospec=True
                ),
                mock.patch.object(
                    torch.cuda,
                    "get_device_properties",
                    side_effect=RuntimeError("no props"),
                    autospec=True,
                ),
                mock.patch.object(
                    trainers, "resolve_train_num_workers", return_value=0, autospec=True
                ),
                mock.patch.object(
                    trainers,
                    "resolve_train_pin_memory",
                    return_value=False,
                    autospec=True,
                ),
                mock.patch.object(
                    torch.nn.Module,
                    "to",
                    side_effect=lambda self_m, *a, **kw: self_m,
                    autospec=True,
                ),
                mock.patch.object(
                    torch.accelerator,
                    "current_stream",
                    return_value=types.SimpleNamespace(is_capturing=lambda: False),
                    autospec=True,
                ),
                mock.patch.object(
                    trainers,
                    "move_batch",
                    side_effect=lambda batch, dev, **kw: (
                        batch[0],
                        batch[1],
                        batch[2],
                        (batch[3] if len(batch) > 3 else None),
                    ),
                    autospec=True,
                ),
                mock.patch.object(
                    torch,
                    "zeros",
                    side_effect=lambda *a, **kw: _orig_zeros(
                        *a, **{k: v for k, v in kw.items() if k != "device"}
                    ),
                    autospec=True,
                ),
            ):
                trainers.train_placement(exp_cuda2, device="cpu")
