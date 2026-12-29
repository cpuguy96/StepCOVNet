from __future__ import annotations

import json
import pathlib
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet.stacking import meta_stacker, meta_stacker_train_cli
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


def test_meta_stacker_train_cli_end_to_end_and_error(tmp_path: pathlib.Path) -> None:
    ckpt0 = tmp_path / "m0" / "best.pt"
    ckpt1 = tmp_path / "m1" / "best.pt"
    ckpt0.parent.mkdir()
    ckpt1.parent.mkdir()
    ckpt0.write_bytes(b"0")
    ckpt1.write_bytes(b"1")
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    out_ckpt = tmp_path / "ms.pt"
    out_rep = tmp_path / "ms.json"

    charts = [_tiny_chart("b/s0", 4), _tiny_chart("b/s1", 4)]
    rng = np.random.default_rng(0)
    logits = [
        rng.normal(size=(4, constants.N_ARROW_CLASSES)).astype(np.float32)
        for _ in charts
    ]
    exp = _tiny_exp()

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
            return_value=None,
            autospec=True,
        ),
        pytest.raises(FileNotFoundError),
    ):
        meta_stacker_train_cli.main(
            [
                "--checkpoints",
                str(ckpt0),
                "--cache_dir",
                str(cache_dir),
                "--device",
                "cpu",
            ]
        )

    s1_npz = tmp_path / "s1.npz"
    s1_npz.write_bytes(b"")
    dummy_glob = cache_dir / "m0_best_k4_probs_sig.npz"
    dummy_glob.write_bytes(b"")
    (cache_dir / "m1_best_k4_probs_sig.npz").write_bytes(b"")

    call_n = {"i": 0}

    def _fake_load(_p: pathlib.Path, _refs: object) -> list[np.ndarray] | None:
        call_n["i"] += 1
        return None if call_n["i"] == 1 else logits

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
            side_effect=_fake_load,
            autospec=True,
        ),
        mock.patch.object(
            meta_stacker,
            "align_stage1_npz_aux_probs",
            return_value=[np.zeros((4, 3), dtype=np.float32) for _ in charts],
            autospec=True,
        ),
    ):
        rc = meta_stacker_train_cli.main(
            [
                "--checkpoints",
                str(ckpt0),
                str(ckpt1),
                "--weights",
                "0.6",
                "0.4",
                "--use_kind_calibration_features",
                "--stage1_aux_mode",
                "jump_hold",
                "--stage1_jump_probs_npz",
                str(s1_npz),
                "--cache_dir",
                str(cache_dir),
                "--output_checkpoint",
                str(out_ckpt),
                "--output_report",
                str(out_rep),
                "--top_k",
                "8",
                "--seq_dim",
                "16",
                "--epochs",
                "1",
                "--folds",
                "2",
                "--batch_charts",
                "1",
                "--select_metric",
                "composite",
                "--device",
                "cpu",
            ]
        )
    assert rc == 0
    assert out_ckpt.is_file()
    rep = json.loads(out_rep.read_text(encoding="utf-8"))
    assert rep["stage1_aux_mode"] == "jump_hold"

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
        pytest.raises(ValueError, match="stage1_jump_probs_npz"),
    ):
        meta_stacker_train_cli.main(
            [
                "--checkpoints",
                str(ckpt0),
                "--stage1_aux_mode",
                "jump",
                "--cache_dir",
                str(cache_dir),
                "--device",
                "cpu",
            ]
        )
    assert torch.load(out_ckpt, weights_only=False) is not None


def test_meta_stacker_train_cli_defaults_hybrid_and_nll_selection(
    tmp_path: pathlib.Path,
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    charts = [_tiny_chart("b/s0", 4), _tiny_chart("b/s1", 4)]
    rng = np.random.default_rng(1)
    logits = [
        rng.normal(size=(4, constants.N_ARROW_CLASSES)).astype(np.float32)
        for _ in charts
    ]
    exp = _tiny_exp()
    out_ckpt = tmp_path / "ms2.pt"
    out_rep = tmp_path / "ms2.json"

    for preset_flag, expected_n in (
        ([], len(meta_stacker_train_cli.DEFAULT_CHECKPOINTS)),
        (["--preset_hybrid_10m"], len(meta_stacker_train_cli.HYBRID_10M_CHECKPOINTS)),
    ):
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
                "model_logits_cache_path",
                return_value=cache_dir / "fake.npz",
                autospec=True,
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
                return_value=(
                    None,
                    [[logits[0]], [logits[0]], [logits[0]]],
                    meta_stacker.CausalEnsembleMetaStacker(
                        n_models=expected_n,
                        top_k=8,
                        seq_dim=16,
                        model_families=(constants.MODEL_TYPE_K4_ITGPT,) * expected_n,
                        weights=(1.0 / expected_n,) * expected_n,
                    ),
                ),
                autospec=True,
            ),
        ):
            rc = meta_stacker_train_cli.main(
                [
                    *preset_flag,
                    "--model_backbones",
                    *(["mert"] * expected_n),
                    "--cache_dir",
                    str(cache_dir),
                    "--output_checkpoint",
                    str(out_ckpt),
                    "--output_report",
                    str(out_rep),
                    "--top_k",
                    "8",
                    "--seq_dim",
                    "16",
                    "--epochs",
                    "3",
                    "--folds",
                    "2",
                    "--select_metric",
                    "nll",
                    "--device",
                    "cpu",
                ]
            )
        assert rc == 0

    # Explicit checkpoint without weights + fallback glob containing one invalid file first.
    ckpt_custom = tmp_path / "mc" / "best.pt"
    ckpt_custom.parent.mkdir()
    ckpt_custom.write_bytes(b"c")
    (cache_dir / "mc_best_k4_probs_a.npz").write_bytes(b"")
    (cache_dir / "mc_best_k4_probs_b.npz").write_bytes(b"")
    s1_npz = tmp_path / "s1_custom.npz"
    s1_npz.write_bytes(b"")
    seq_returns = [None, None, logits]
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
            side_effect=seq_returns,
            autospec=True,
        ),
        mock.patch.object(
            meta_stacker,
            "align_stage1_npz_aux_probs",
            return_value=[np.zeros((4, 3), dtype=np.float32) for _ in charts],
            autospec=True,
        ),
    ):
        rc_c = meta_stacker_train_cli.main(
            [
                "--checkpoints",
                str(ckpt_custom),
                "--stage1_aux_mode",
                "jump_hold",
                "--stage1_jump_probs_npz",
                str(s1_npz),
                "--stage1_hold_probs_npz",
                str(s1_npz),
                "--cache_dir",
                str(cache_dir),
                "--output_checkpoint",
                str(out_ckpt),
                "--output_report",
                str(out_rep),
                "--top_k",
                "8",
                "--seq_dim",
                "16",
                "--epochs",
                "1",
                "--folds",
                "2",
                "--device",
                "cpu",
            ]
        )
    assert rc_c == 0

    # Stage-2A aux mode: missing planner raises ValueError; provided planner calls extractor.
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
            meta_stacker,
            "extract_stage2a_posteriors_for_charts",
            return_value=[np.zeros((4, 5), dtype=np.float32) for _ in charts],
            autospec=True,
        ) as mock_ext_s2a,
    ):
        with pytest.raises(ValueError, match="stage2a_planner_checkpoint"):
            meta_stacker_train_cli.main(
                [
                    "--checkpoints",
                    str(ckpt_custom),
                    "--stage1_aux_mode",
                    "stage2a",
                    "--cache_dir",
                    str(cache_dir),
                    "--output_checkpoint",
                    str(out_ckpt),
                    "--output_report",
                    str(out_rep),
                    "--top_k",
                    "8",
                    "--seq_dim",
                    "16",
                    "--epochs",
                    "1",
                    "--folds",
                    "2",
                    "--device",
                    "cpu",
                ]
            )
        rc_s2a = meta_stacker_train_cli.main(
            [
                "--checkpoints",
                str(ckpt_custom),
                "--stage1_aux_mode",
                "stage2a",
                "--stage2a_planner_checkpoint",
                str(ckpt_custom),
                "--cache_dir",
                str(cache_dir),
                "--output_checkpoint",
                str(out_ckpt),
                "--output_report",
                str(out_rep),
                "--top_k",
                "8",
                "--seq_dim",
                "16",
                "--epochs",
                "1",
                "--folds",
                "2",
                "--device",
                "cpu",
            ]
        )
        assert rc_s2a == 0
        assert mock_ext_s2a.call_count == 1


def test_meta_stacker_train_cli_early_stop_aligns_complete_epochs(
    tmp_path: pathlib.Path,
) -> None:
    ckpt0 = tmp_path / "m0" / "best.pt"
    ckpt0.parent.mkdir()
    ckpt0.write_bytes(b"0")
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    out_ckpt = tmp_path / "ms_es.pt"
    out_rep = tmp_path / "ms_es.json"
    charts = [_tiny_chart("b/s0", 4), _tiny_chart("b/s1", 4)]
    rng = np.random.default_rng(3)
    logits = [
        rng.normal(size=(4, constants.N_ARROW_CLASSES)).astype(np.float32)
        for _ in charts
    ]
    exp = _tiny_exp()
    seen_calls: list[dict[str, object]] = []
    mdl = meta_stacker.CausalEnsembleMetaStacker(
        n_models=1,
        top_k=8,
        seq_dim=16,
        model_families=(constants.MODEL_TYPE_K4_ITGPT,),
        weights=(1.0,),
    )

    def _fake_fold(*_a: object, **kw: object) -> tuple[object, list, object]:
        seen_calls.append(dict(kw))
        # Fold 0 stops at 2 epochs; fold 1 runs 4 epochs -> complete_epochs MUST be 2.
        if len(seen_calls) == 1:
            return (None, [[logits[0]], [logits[0]]], mdl)
        if len(seen_calls) == 2:
            return (None, [[logits[1]]] * 4, mdl)
        return ([], [], mdl)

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
            side_effect=_fake_fold,
            autospec=True,
        ),
    ):
        rc = meta_stacker_train_cli.main(
            [
                "--checkpoints",
                str(ckpt0),
                "--cache_dir",
                str(cache_dir),
                "--output_checkpoint",
                str(out_ckpt),
                "--output_report",
                str(out_rep),
                "--top_k",
                "8",
                "--seq_dim",
                "16",
                "--epochs",
                "4",
                "--folds",
                "2",
                "--early_stopping_patience",
                "2",
                "--early_stopping_min_delta",
                "0.001",
                "--early_stopping_min_epochs",
                "1",
                "--device",
                "cpu",
            ]
        )
    assert rc == 0
    assert seen_calls[0]["early_stopping_patience"] == 2
    assert seen_calls[0]["early_stopping_min_delta"] == 0.001
    assert seen_calls[0]["early_stopping_min_epochs"] == 1
    assert seen_calls[1]["early_stopping_patience"] == 2
    # Final refit runs for best_ep (<= complete_epochs = 2).
    assert int(seen_calls[2]["epochs"]) <= 2  # type: ignore[arg-type]
    rep = json.loads(out_rep.read_text(encoding="utf-8"))
    assert rep["early_stopping_patience"] == 2
    assert rep["early_stopping_min_delta"] == 0.001
    assert rep["early_stopping_min_epochs"] == 1
