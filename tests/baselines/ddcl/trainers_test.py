from __future__ import annotations

import pathlib
from unittest import mock

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.baselines.ddcl import config, evaluation, models, trainers
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.slot48 import constants, datasets, slots


def _tiny_chart(
    *,
    feature_type: str = "mert",
    n_frames: int = 4,
    mert_dim: int = 8,
    n_beats: int = 4,
    memlen: int = 1,
) -> datasets.DdclChart:
    segments = (prep_models.BpmSegment(start_beat=0.0, bpm=120.0),)
    gt_times = np.array([0.0, 0.5], dtype=np.float64)
    slot_mat = slots.times_to_slot_matrix(gt_times, 0.0, segments)
    if slot_mat.shape[0] < n_beats:
        pad = np.zeros((n_beats - slot_mat.shape[0], constants.N_SLOTS), np.float32)
        slot_mat = np.concatenate([slot_mat, pad], axis=0)
    beat_audio = (
        np.zeros((n_beats, n_frames, mert_dim), dtype=np.float32)
        if feature_type == "mert"
        else np.zeros(
            (n_beats, n_frames, constants.N_MELS, constants.N_CHANNELS),
            dtype=np.float32,
        )
    )
    return datasets.DdclChart(
        song_key="pack/song",
        difficulty="challenge",
        meter=8,
        beat_audio=beat_audio,
        stream=np.zeros((n_beats, constants.STREAM_DIM), dtype=np.float32),
        slots=slot_mat,
        memlen=memlen,
        bpm_segments=segments,
        gt_times_sec=gt_times,
    )


def test_canonical_ddcl_save_and_load_pt_checkpoint(tmp_path: pathlib.Path) -> None:
    memlen = 1
    seq = memlen + 1
    model = models.build_mert_placement_model(
        memlen=memlen,
        n_frames=8,
        feature_dim=16,
        proj_dim=8,
        conv_filters=8,
        lstm_units=8,
        dropout_rate=0.0,
        dense_sizes=(8,),
    )
    ckpt = tmp_path / "ddcl_test.pt"
    trainers.save_checkpoint(model, ckpt)
    reloaded = trainers.load_placement_model(ckpt, device="cpu")
    inputs = {
        "audio_fwd": torch.randn(1, seq, 8, 16),
        "audio_bwd": torch.randn(1, seq, 8, 16),
        "stream_fwd": torch.randn(1, seq, constants.STREAM_DIM),
        "stream_bwd": torch.randn(1, seq, constants.STREAM_DIM),
    }
    model.eval()
    with torch.no_grad():
        a = model(inputs)
        b = reloaded(inputs)
    assert torch.allclose(a, b, atol=1e-6)


def test_ddcl_cosine_ema_config_loads() -> None:
    cfg = config.DdclExperimentConfig.from_json(
        "configs/baselines/ddcl_mert_placement_fraxtil_cosine64_l2_6_10_16_ema.json"
    )
    assert cfg.dataset.mert_cache_suffix == ".mert_l2_6_10_16.npy"
    assert cfg.run.lr_schedule == constants.LR_SCHEDULE_COSINE
    assert cfg.run.warmup_epochs == 4
    assert cfg.run.use_ema is True
    assert cfg.run.ema_momentum == 0.995


def test_train_placement_logmel_fresh_no_clip_no_writer(
    tmp_path: pathlib.Path,
) -> None:
    chart = _tiny_chart(feature_type="logmel", n_frames=10)
    out_dir = tmp_path / "out"
    stale_backup = out_dir / trainers.BACKUP_DIRNAME
    stale_backup.mkdir(parents=True)
    (stale_backup / "stale.txt").write_text("old", encoding="utf-8")

    exp = config.DdclExperimentConfig(
        dataset=config.DdclDatasetConfig(
            training_index_path=str(tmp_path / "idx.json"),
            batch_size=2,
            memlen=1,
            audio_feature_type="logmel",
            n_frames_per_beat=10,
        ),
        model=config.DdclModelConfig(
            lstm_units=4,
            dropout_rate=0.0,
            dense_sizes=[4],
        ),
        run=config.DdclRunConfig(
            epoch=2,
            steps_per_epoch=1,
            validation_steps=1,
            clipnorm=0.0,
            eval_slot_f1_every=0,
            resume=False,
            model_output_dir=str(out_dir),
            callback_root_dir=str(tmp_path / "cb"),
            model_name="logmel_tiny",
        ),
    )
    fake_report = evaluation.Slot48EvalReport(
        f1_at_05=0.5,
        f1_max=0.6,
        best_threshold=0.4,
        null_f1_at_05=0.1,
        n_charts=1,
        n_beats=4,
        counts_at_05=evaluation.Slot48Counts(1, 1, 1),
    )
    with (
        mock.patch.object(
            datasets, "load_split_charts", return_value=[chart], autospec=True
        ),
        mock.patch.object(
            trainers.pc, "open_summary_writer", return_value=None, autospec=True
        ),
        mock.patch.object(
            trainers.pc, "eval_batch_loss", side_effect=[0.4, 0.8], autospec=True
        ),
        mock.patch.object(
            trainers.evaluation,
            "evaluate_slot48",
            return_value=fake_report,
            autospec=True,
        ),
    ):
        trained = trainers.train_placement(exp, device="cpu")
    assert isinstance(trained, models.DdclConvLstmPlacementModel)
    assert not (out_dir / trainers.BACKUP_DIRNAME).exists()
    assert not (out_dir / trainers.BEST_SLOT_F1_CHECKPOINT_FILENAME).exists()
    assert (out_dir / trainers.BEST_CHECKPOINT_FILENAME).is_file()


def test_train_placement_cosine_ema_skip_and_non_improving_slot_f1(
    tmp_path: pathlib.Path,
) -> None:
    chart = _tiny_chart(feature_type="mert", n_frames=4, mert_dim=8)
    out_dir = tmp_path / "out"
    exp = config.DdclExperimentConfig(
        dataset=config.DdclDatasetConfig(
            training_index_path=str(tmp_path / "idx.json"),
            batch_size=2,
            memlen=1,
            audio_feature_type="mert",
            n_frames_per_beat=4,
        ),
        model=config.DdclModelConfig(
            lstm_units=4,
            dropout_rate=0.0,
            dense_sizes=[4],
            mert_proj_dim=4,
            mert_conv_filters=4,
        ),
        run=config.DdclRunConfig(
            epoch=2,
            steps_per_epoch=1,
            validation_steps=1,
            lr_schedule=constants.LR_SCHEDULE_COSINE,
            warmup_epochs=1,
            min_learning_rate=1e-5,
            use_ema=True,
            ema_momentum=0.9,
            eval_slot_f1_every=2,
            model_output_dir=str(out_dir),
            callback_root_dir=str(tmp_path / "cb"),
            model_name="mert_cos_ema",
        ),
    )
    with (
        mock.patch.object(
            datasets, "load_split_charts", return_value=[chart], autospec=True
        ),
        mock.patch.object(
            trainers.pc, "open_summary_writer", return_value=None, autospec=True
        ),
    ):
        trained = trainers.train_placement(exp, device="cpu")
    assert isinstance(trained, models.DdclMertPlacementModel)
    assert (out_dir / trainers.BEST_SLOT_F1_CHECKPOINT_FILENAME).is_file()

    # Seed a backup after epoch 1 with EMA state and high best_slot_f1 to exercise
    # resume + EMA restore + non-improving val_slot_f1 branch.
    backup_path = out_dir / trainers.BACKUP_DIRNAME / trainers.BACKUP_FILENAME
    optimizer = torch.optim.Adam(trained.parameters(), lr=1e-4)
    ema = runtime.ModelEMA(trained, momentum=0.9)
    trainers.save_checkpoint(
        trained,
        backup_path,
        extra={
            "completed_epoch": 1,
            "optimizer_state_dict": optimizer.state_dict(),
            "ema_state_dict": ema.state_dict(),
            "best_val_loss": 0.0,
            "best_slot_f1": 1.0,
        },
    )
    low_report = evaluation.Slot48EvalReport(
        f1_at_05=0.2,
        f1_max=0.3,
        best_threshold=0.5,
        null_f1_at_05=0.1,
        n_charts=1,
        n_beats=4,
        counts_at_05=evaluation.Slot48Counts(1, 2, 2),
    )
    with (
        mock.patch.object(
            datasets, "load_split_charts", return_value=[chart], autospec=True
        ),
        mock.patch.object(
            trainers.pc, "open_summary_writer", return_value=None, autospec=True
        ),
        mock.patch.object(
            trainers.evaluation,
            "evaluate_slot48",
            return_value=low_report,
            autospec=True,
        ),
    ):
        trainers.train_placement(exp, device="cpu")
    assert not (out_dir / trainers.BACKUP_DIRNAME).exists()


def test_train_placement_resume_completed_without_best_checkpoint(
    tmp_path: pathlib.Path,
) -> None:
    chart = _tiny_chart(feature_type="mert", n_frames=4, mert_dim=8)
    out_dir = tmp_path / "out_done"
    model = models.build_mert_placement_model(
        memlen=1,
        n_frames=4,
        feature_dim=8,
        proj_dim=4,
        conv_filters=4,
        lstm_units=4,
        dropout_rate=0.0,
        dense_sizes=(4,),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    backup_path = out_dir / trainers.BACKUP_DIRNAME / trainers.BACKUP_FILENAME
    trainers.save_checkpoint(
        model,
        backup_path,
        extra={
            "completed_epoch": 1,
            "optimizer_state_dict": optimizer.state_dict(),
            "ema_state_dict": None,
            "best_val_loss": 0.5,
            "best_slot_f1": None,
        },
    )
    exp = config.DdclExperimentConfig(
        dataset=config.DdclDatasetConfig(
            training_index_path=str(tmp_path / "idx.json"),
            batch_size=2,
            memlen=1,
            audio_feature_type="mert",
            n_frames_per_beat=4,
        ),
        model=config.DdclModelConfig(
            lstm_units=4,
            dropout_rate=0.0,
            dense_sizes=[4],
            mert_proj_dim=4,
            mert_conv_filters=4,
        ),
        run=config.DdclRunConfig(
            epoch=1,
            steps_per_epoch=1,
            validation_steps=1,
            use_ema=False,
            eval_slot_f1_every=0,
            resume=True,
            model_output_dir=str(out_dir),
            callback_root_dir=str(tmp_path / "cb"),
            model_name="done_resume",
        ),
    )
    with (
        mock.patch.object(
            datasets, "load_split_charts", return_value=[chart], autospec=True
        ),
        mock.patch.object(
            trainers.pc, "open_summary_writer", return_value=None, autospec=True
        ),
    ):
        trainers.train_placement(exp, device="cpu")
    assert not (out_dir / trainers.BACKUP_DIRNAME).exists()
    assert not (out_dir / trainers.BEST_CHECKPOINT_FILENAME).exists()
    assert (out_dir / "done_resume.pt").is_file()
