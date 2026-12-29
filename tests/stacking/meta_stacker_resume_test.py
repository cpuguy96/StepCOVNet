from __future__ import annotations

import json
import pathlib
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet.stacking import (
    meta_stacker_resume,
    meta_stacker_train_cli,
    meta_stacker_training,
)
from stepcovnet.stacking.ensemble import cache as ensemble_cache
from stepcovnet.stage2 import config, constants, datasets


def _tiny_chart(song_key: str, n_steps: int = 4) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key=song_key,
        difficulty="challenge",
        meter=10,
        bpm=120.0,
        density=2.0,
        times_sec=np.arange(n_steps, dtype=np.float64) * 0.25,
        beats=np.arange(n_steps, dtype=np.float64) * 0.5,
        arrow_codes=np.array([1, 2, 4, 8][:n_steps], dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


def _tiny_exp() -> config.SelectionExperimentConfig:
    return config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="data/final_data/training_index.json",
            data_root="data/final_data",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
        ),
        model=config.SelectionModelConfig(model_type=constants.MODEL_TYPE_K4_ITGPT),
        run=config.SelectionRunConfig(),
    )


def test_meta_stacker_resume_helpers_and_validation(tmp_path: pathlib.Path) -> None:
    ckpt = tmp_path / "m.pt"
    ckpt.write_bytes(b"abc")
    fp1 = meta_stacker_resume.compute_fold_resume_fingerprint(
        checkpoint_paths=[ckpt, tmp_path / "missing.pt"],
        weights=(0.7, 0.3),
        model_families=("k4_itgpt", "k4_itgpt"),
        model_backbones=("mert", "muq"),
        chart_keys_sig="sig1",
        stage1_aux_mode="none",
        stage2a_planner_checkpoint=None,
        stage1_jump_probs_npz=None,
        stage1_hold_probs_npz=None,
        stage1_jump_weights=None,
        stage1_hold_weights=None,
        flags={"epochs": 2, "folds": 2},
    )
    fp2 = meta_stacker_resume.compute_fold_resume_fingerprint(
        checkpoint_paths=[ckpt, tmp_path / "missing.pt"],
        weights=(0.6, 0.4),
        model_families=("k4_itgpt", "k4_itgpt"),
        model_backbones=("mert", "muq"),
        chart_keys_sig="sig1",
        stage1_aux_mode="none",
        stage2a_planner_checkpoint=None,
        stage1_jump_probs_npz=None,
        stage1_hold_probs_npz=None,
        stage1_jump_weights=None,
        stage1_hold_weights=None,
        flags={"epochs": 2, "folds": 2},
    )
    assert fp1 != fp2
    cache_npz = tmp_path / "m_k4_probs_sig.npz"
    cache_npz.write_bytes(b"npz")
    fp_cache = meta_stacker_resume.compute_fold_resume_fingerprint(
        checkpoint_paths=[ckpt, tmp_path / "missing.pt"],
        logits_cache_paths=[cache_npz],
        weights=(0.7, 0.3),
        model_families=("k4_itgpt", "k4_itgpt"),
        model_backbones=("mert", "muq"),
        chart_keys_sig="sig1",
        stage1_aux_mode="none",
        stage2a_planner_checkpoint=None,
        stage1_jump_probs_npz=None,
        stage1_hold_probs_npz=None,
        stage1_jump_weights=None,
        stage1_hold_weights=None,
        flags={"epochs": 2, "folds": 2},
    )
    assert fp_cache != fp1

    out_ckpt = tmp_path / "ms.pt"
    f0 = meta_stacker_resume.fold_checkpoint_path(out_ckpt, 0)
    assert f0.name == ".ms_fold_0.pt"
    assert (
        meta_stacker_resume.load_fold_checkpoint(
            f0,
            fingerprint=fp1,
            fold_idx=0,
            n_folds=2,
            max_epochs=2,
            va_chart_indices=[0],
        )
        is None
    )

    arr = np.ones((4, 3), dtype=np.float32)
    meta_stacker_resume.save_fold_checkpoint(
        f0,
        fingerprint=fp1,
        fold_idx=0,
        n_folds=2,
        max_epochs=2,
        va_chart_indices=[0],
        ep_va_list=[[arr], [arr]],
    )
    loaded = meta_stacker_resume.load_fold_checkpoint(
        f0, fingerprint=fp1, fold_idx=0, n_folds=2, max_epochs=2, va_chart_indices=[0]
    )
    assert loaded is not None
    assert len(loaded) == 2
    np.testing.assert_array_equal(loaded[0][0], arr)

    # Corrupt file, non-dict payload, mismatched fp, bad epoch list, wrong array type.
    f0.write_bytes(b"corrupt")
    assert (
        meta_stacker_resume.load_fold_checkpoint(
            f0,
            fingerprint=fp1,
            fold_idx=0,
            n_folds=2,
            max_epochs=2,
            va_chart_indices=[0],
        )
        is None
    )
    torch.save([1, 2, 3], f0)
    assert (
        meta_stacker_resume.load_fold_checkpoint(
            f0,
            fingerprint=fp1,
            fold_idx=0,
            n_folds=2,
            max_epochs=2,
            va_chart_indices=[0],
        )
        is None
    )
    meta_stacker_resume.save_fold_checkpoint(
        f0,
        fingerprint=fp2,
        fold_idx=0,
        n_folds=2,
        max_epochs=2,
        va_chart_indices=[0],
        ep_va_list=[[arr]],
    )
    assert (
        meta_stacker_resume.load_fold_checkpoint(
            f0,
            fingerprint=fp1,
            fold_idx=0,
            n_folds=2,
            max_epochs=2,
            va_chart_indices=[0],
        )
        is None
    )
    meta_stacker_resume.save_fold_checkpoint(
        f0,
        fingerprint=fp1,
        fold_idx=0,
        n_folds=2,
        max_epochs=2,
        va_chart_indices=[0],
        ep_va_list=[],
    )
    assert (
        meta_stacker_resume.load_fold_checkpoint(
            f0,
            fingerprint=fp1,
            fold_idx=0,
            n_folds=2,
            max_epochs=2,
            va_chart_indices=[0],
        )
        is None
    )
    torch.save(
        {
            "format": meta_stacker_resume.FOLD_CHECKPOINT_FORMAT,
            "fingerprint": fp1,
            "fold_idx": 0,
            "n_folds": 2,
            "max_epochs": 2,
            "va_chart_indices": [0],
            "ep_va_list": [["wrong_len", "extra"]],
        },
        f0,
    )
    assert (
        meta_stacker_resume.load_fold_checkpoint(
            f0,
            fingerprint=fp1,
            fold_idx=0,
            n_folds=2,
            max_epochs=2,
            va_chart_indices=[0],
        )
        is None
    )
    torch.save(
        {
            "format": meta_stacker_resume.FOLD_CHECKPOINT_FORMAT,
            "fingerprint": fp1,
            "fold_idx": 0,
            "n_folds": 2,
            "max_epochs": 2,
            "va_chart_indices": [0],
            "ep_va_list": [["not_ndarray"]],
        },
        f0,
    )
    assert (
        meta_stacker_resume.load_fold_checkpoint(
            f0,
            fingerprint=fp1,
            fold_idx=0,
            n_folds=2,
            max_epochs=2,
            va_chart_indices=[0],
        )
        is None
    )

    torch.save(
        {
            "format": meta_stacker_resume.FOLD_CHECKPOINT_FORMAT,
            "fingerprint": fp1,
            "fold_idx": "not_int",
            "n_folds": 2,
            "max_epochs": 2,
            "va_chart_indices": [0],
            "ep_va_list": [[arr]],
        },
        f0,
    )
    assert (
        meta_stacker_resume.load_fold_checkpoint(
            f0,
            fingerprint=fp1,
            fold_idx=0,
            n_folds=2,
            max_epochs=2,
            va_chart_indices=[0],
        )
        is None
    )

    meta_stacker_resume.cleanup_fold_checkpoints(out_ckpt, 2)
    assert not f0.exists()

    # atomic_write_json failure cleans temp file.
    rep_p = tmp_path / "rep.json"
    with (
        mock.patch.object(
            pathlib.Path, "replace", side_effect=OSError("disk"), autospec=True
        ),
        pytest.raises(OSError, match="disk"),
    ):
        meta_stacker_resume.atomic_write_json(rep_p, {"ok": True})
    assert not list(tmp_path.glob("*.tmp.json"))


def test_meta_stacker_cli_fold_crash_resume_parity_and_cleanup(
    tmp_path: pathlib.Path,
) -> None:
    ckpt0 = tmp_path / "m0" / "best.pt"
    ckpt0.parent.mkdir()
    ckpt0.write_bytes(b"0")
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    out_base = tmp_path / "base.pt"
    rep_base = tmp_path / "base.json"
    out_res = tmp_path / "res.pt"
    rep_res = tmp_path / "res.json"

    charts = [_tiny_chart("b/s0", 4), _tiny_chart("b/s1", 4), _tiny_chart("b/s2", 4)]
    rng = np.random.default_rng(11)
    logits = [
        rng.normal(size=(4, constants.N_ARROW_CLASSES)).astype(np.float32)
        for _ in charts
    ]
    exp = _tiny_exp()
    common_args = [
        "--checkpoints",
        str(ckpt0),
        "--cache_dir",
        str(cache_dir),
        "--top_k",
        "8",
        "--seq_dim",
        "16",
        "--epochs",
        "2",
        "--folds",
        "3",
        "--batch_charts",
        "1",
        "--device",
        "cpu",
    ]

    # 1. Uninterrupted baseline.
    with (
        mock.patch.object(
            ensemble_cache,
            "peek_checkpoint_experiment",
            return_value=exp,
            autospec=True,
        ),
        mock.patch.object(
            datasets, "load_selection_split", return_value=charts, autospec=True
        ),
        mock.patch.object(
            ensemble_cache,
            "try_load_cached_model_logits",
            return_value=logits,
            autospec=True,
        ),
    ):
        assert (
            meta_stacker_train_cli.main(
                [
                    *common_args,
                    "--output_checkpoint",
                    str(out_base),
                    "--output_report",
                    str(rep_base),
                ]
            )
            == 0
        )
    base_data = json.loads(rep_base.read_text(encoding="utf-8"))

    # 2. Crash on fold 2 (folds 0 and 1 must persist atomically).
    orig_train_fold = meta_stacker_training.train_meta_stacker_fold
    calls = {"n": 0}

    def _crash_fold_2(*a: object, **kw: object) -> object:
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("simulated fold crash")
        return orig_train_fold(*a, **kw)  # type: ignore[arg-type]

    with (
        mock.patch.object(
            ensemble_cache,
            "peek_checkpoint_experiment",
            return_value=exp,
            autospec=True,
        ),
        mock.patch.object(
            datasets, "load_selection_split", return_value=charts, autospec=True
        ),
        mock.patch.object(
            ensemble_cache,
            "try_load_cached_model_logits",
            return_value=logits,
            autospec=True,
        ),
        mock.patch.object(
            meta_stacker_train_cli.meta_stacker_training,
            "train_meta_stacker_fold",
            side_effect=_crash_fold_2,
            autospec=True,
        ),
        pytest.raises(RuntimeError, match="simulated fold crash"),
    ):
        meta_stacker_train_cli.main(
            [
                *common_args,
                "--output_checkpoint",
                str(out_res),
                "--output_report",
                str(rep_res),
            ]
        )
    assert meta_stacker_resume.fold_checkpoint_path(out_res, 0).is_file()
    assert meta_stacker_resume.fold_checkpoint_path(out_res, 1).is_file()
    assert not meta_stacker_resume.fold_checkpoint_path(out_res, 2).exists()

    # 3. Failure writing final report must preserve fold checkpoints.
    resumed_calls = {"n": 0}

    def _count_resumed(*a: object, **kw: object) -> object:
        resumed_calls["n"] += 1
        return orig_train_fold(*a, **kw)  # type: ignore[arg-type]

    with (
        mock.patch.object(
            ensemble_cache,
            "peek_checkpoint_experiment",
            return_value=exp,
            autospec=True,
        ),
        mock.patch.object(
            datasets, "load_selection_split", return_value=charts, autospec=True
        ),
        mock.patch.object(
            ensemble_cache,
            "try_load_cached_model_logits",
            return_value=logits,
            autospec=True,
        ),
        mock.patch.object(
            meta_stacker_train_cli.meta_stacker_training,
            "train_meta_stacker_fold",
            side_effect=_count_resumed,
            autospec=True,
        ),
        mock.patch.object(
            meta_stacker_resume,
            "atomic_write_json",
            side_effect=OSError("report fail"),
            autospec=True,
        ),
        pytest.raises(OSError, match="report fail"),
    ):
        meta_stacker_train_cli.main(
            [
                *common_args,
                "--output_checkpoint",
                str(out_res),
                "--output_report",
                str(rep_res),
            ]
        )
    # Only fold 2 + final refit ran (2 calls, NOT 4).
    assert resumed_calls["n"] == 2
    assert meta_stacker_resume.fold_checkpoint_path(out_res, 0).is_file()
    assert meta_stacker_resume.fold_checkpoint_path(out_res, 1).is_file()
    assert meta_stacker_resume.fold_checkpoint_path(out_res, 2).is_file()

    # 4. Resume succeeds: 0 CV folds retrained (only final refit), parity matches, folds cleaned up!
    final_calls = {"n": 0}

    def _count_final(*a: object, **kw: object) -> object:
        final_calls["n"] += 1
        return orig_train_fold(*a, **kw)  # type: ignore[arg-type]

    with (
        mock.patch.object(
            ensemble_cache,
            "peek_checkpoint_experiment",
            return_value=exp,
            autospec=True,
        ),
        mock.patch.object(
            datasets, "load_selection_split", return_value=charts, autospec=True
        ),
        mock.patch.object(
            ensemble_cache,
            "try_load_cached_model_logits",
            return_value=logits,
            autospec=True,
        ),
        mock.patch.object(
            meta_stacker_train_cli.meta_stacker_training,
            "train_meta_stacker_fold",
            side_effect=_count_final,
            autospec=True,
        ),
    ):
        assert (
            meta_stacker_train_cli.main(
                [
                    *common_args,
                    "--output_checkpoint",
                    str(out_res),
                    "--output_report",
                    str(rep_res),
                ]
            )
            == 0
        )
    assert final_calls["n"] == 1
    res_data = json.loads(rep_res.read_text(encoding="utf-8"))
    assert res_data["best_epoch"] == base_data["best_epoch"]
    assert res_data["oof_metrics"]["nll"] == pytest.approx(
        base_data["oof_metrics"]["nll"]
    )
    assert res_data["alpha"] == pytest.approx(base_data["alpha"])
    for k in range(3):
        assert not meta_stacker_resume.fold_checkpoint_path(out_res, k).exists()

    # 5. --no-resume_folds trains all folds even when fold files exist.
    meta_stacker_resume.save_fold_checkpoint(
        meta_stacker_resume.fold_checkpoint_path(out_res, 0),
        fingerprint="ignored",
        fold_idx=0,
        n_folds=3,
        max_epochs=2,
        va_chart_indices=[0],
        ep_va_list=[[logits[0]]],
    )
    no_res_calls = {"n": 0}

    def _count_no_res(*a: object, **kw: object) -> object:
        no_res_calls["n"] += 1
        return orig_train_fold(*a, **kw)  # type: ignore[arg-type]

    with (
        mock.patch.object(
            ensemble_cache,
            "peek_checkpoint_experiment",
            return_value=exp,
            autospec=True,
        ),
        mock.patch.object(
            datasets, "load_selection_split", return_value=charts, autospec=True
        ),
        mock.patch.object(
            ensemble_cache,
            "try_load_cached_model_logits",
            return_value=logits,
            autospec=True,
        ),
        mock.patch.object(
            meta_stacker_train_cli.meta_stacker_training,
            "train_meta_stacker_fold",
            side_effect=_count_no_res,
            autospec=True,
        ),
    ):
        assert (
            meta_stacker_train_cli.main(
                [
                    *common_args,
                    "--no-resume_folds",
                    "--output_checkpoint",
                    str(out_res),
                    "--output_report",
                    str(rep_res),
                ]
            )
            == 0
        )
    assert no_res_calls["n"] == 4
