from __future__ import annotations

import json
import pathlib
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet.core import ood_firewall
from stepcovnet.stage2 import config, constants, datasets, models, trainers_setup
from stepcovnet.stage2.models.families import k4_itgpt_model
from stepcovnet.stage2.rloo import lora as rloo_lora
from stepcovnet.stage2.rloo import train_cli as rloo_train_cli


def _tiny_model(aux_dim: int = 8) -> k4_itgpt_model.K4StreamItgptSelectionModel:
    return k4_itgpt_model.K4StreamItgptSelectionModel(
        aux_dim=aux_dim,
        audio_feature_type=constants.AUDIO_TYPE_NONE,
        context_len=16,
        d_model=32,
        n_heads=4,
        stream_heads=2,
        n_pre_cross_layers=1,
        n_cross_layers=0,
        n_post_cross_layers=1,
        ff_mult=2,
        dropout=0.0,
        use_rvq=False,
    )


def _tiny_chart(
    song_key: str = "final_data/song_a", n_steps: int = 8
) -> datasets.SelectionChart:
    codes = np.array([1, 2, 4, 8] * (n_steps // 4 + 1), dtype=np.int64)[:n_steps]
    return datasets.SelectionChart(
        song_key=song_key,
        difficulty="challenge",
        meter=10,
        bpm=120.0,
        density=2.0,
        times_sec=np.arange(n_steps, dtype=np.float64) * 0.25,
        beats=np.arange(n_steps, dtype=np.float64) * 0.5,
        arrow_codes=codes,
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


def test_validate_inner_paths_checks_extra_sources() -> None:
    ds_no_root = config.SelectionDatasetConfig(
        training_index_path="data/final_data/training_index.json",
        data_root="",
        extra_sources=(("data/multigenre/index.json", "data/multigenre"),),
    )
    rloo_train_cli.validate_inner_paths(
        config_path="configs/id.json",
        init_weights="models/id.pt",
        out_dir="out/id",
        ds_cfg=ds_no_root,
    )
    ds_ok = config.SelectionDatasetConfig(
        training_index_path="data/final_data/training_index.json",
        data_root="data/final_data",
        extra_sources=(("data/multigenre/index.json", "data/multigenre"),),
    )
    # Include an empty string entry directly to exercise empty-item skipping.
    ds_ok.extra_sources = (("data/multigenre/index.json", ""),)
    rloo_train_cli.validate_inner_paths(
        config_path="configs/id.json",
        init_weights="models/id.pt",
        out_dir="out/id",
        ds_cfg=ds_ok,
    )
    ds_bad = config.SelectionDatasetConfig(
        training_index_path="data/final_data/training_index.json",
        data_root="data/final_data",
        extra_sources=(("data/ood_multigenre/index.json", "data/ood_multigenre"),),
    )
    with pytest.raises(ood_firewall.BlindOODFirewallError):
        rloo_train_cli.validate_inner_paths(
            config_path="configs/id.json",
            init_weights="models/id.pt",
            out_dir="out/id",
            ds_cfg=ds_bad,
        )


def test_evaluate_id_windows_and_empty() -> None:
    mdl = _tiny_model()
    assert (
        rloo_train_cli.evaluate_id_windows(mdl, [], device=torch.device("cpu"))["nll"]
        == 0.0
    )
    mdl.train()
    win = {
        "prev": np.array([constants.START_TOKEN_ID, 1, 2, 4], dtype=np.int64),
        "tgt": np.array([1, 2, 4, 8], dtype=np.int64),
        "aux": np.zeros((4, 8), dtype=np.float32),
        "step_aux": None,
        "step_audio": None,
    }
    metrics = rloo_train_cli.evaluate_id_windows(mdl, [win], device=torch.device("cpu"))
    assert mdl.training
    assert metrics["nll"] > 0.0
    assert metrics["viol"] == 0.0

    # Also verify eval-mode preservation and seq_len=1 RLOO step.
    mdl.eval()
    metrics_eval = rloo_train_cli.evaluate_id_windows(
        mdl, [win], device=torch.device("cpu")
    )
    assert not mdl.training
    assert metrics_eval["nll"] > 0.0
    ads = rloo_lora.inject_lora(mdl, r=2, alpha=4.0, dropout=0.0)
    opt = torch.optim.AdamW([p for p in mdl.parameters() if p.requires_grad], lr=1e-3)
    st1 = rloo_train_cli.rloo_train_step(
        mdl,
        ads,
        prev_tokens=torch.tensor([[constants.START_TOKEN_ID]]),
        targets=torch.tensor([[1]]),
        aux=torch.zeros((1, 1, 8)),
        valid_mask=torch.ones((1, 1), dtype=torch.bool),
        optimizer=opt,
        group_size=2,
        chunk_len=1,
    )
    assert not mdl.training
    assert np.isfinite(st1["loss"])


def test_rloo_train_cli_main_runs_promoted_and_rollback(
    tmp_path: pathlib.Path,
) -> None:
    cfg = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="data/final_data/training_index.json",
            data_root="data/final_data",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
        ),
        model=config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_ITGPT,
            d_model=32,
            n_heads=4,
            n_layers=1,
            dropout_rate=0.0,
        ),
        run=config.SelectionRunConfig(),
    )
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg.as_dict()), encoding="utf-8")
    out_ok = tmp_path / "out_ok"
    out_rb = tmp_path / "out_rb"
    charts = [_tiny_chart("final_data/a", 6), _tiny_chart("final_data/b", 0)]
    from stepcovnet.stage2.datasets import aux_features as ds_aux

    real_aux_dim = int(ds_aux.build_aux_features(charts[0], cfg.dataset).shape[-1])

    with (
        mock.patch.object(
            datasets, "load_selection_split", return_value=charts, autospec=True
        ),
        mock.patch.object(
            datasets,
            "chart_sampling_weights",
            return_value=np.array([1.0, 0.0], dtype=np.float64),
            autospec=True,
        ),
        mock.patch.object(
            models,
            "build_selection_model",
            side_effect=lambda _exp: _tiny_model(aux_dim=real_aux_dim),
            autospec=True,
        ),
        mock.patch.object(trainers_setup, "load_init_weights", autospec=True),
        mock.patch.object(
            rloo_lora,
            "check_rollback_guard",
            return_value=(True, []),
            autospec=True,
        ),
    ):
        rc = rloo_train_cli.main(
            [
                "--config",
                str(cfg_path),
                "--init_weights",
                "init.pt",
                "--out_dir",
                str(out_ok),
                "--epochs",
                "1",
                "--steps_per_epoch",
                "3",
                "--batch_chunks",
                "1",
                "--chunk_len",
                "4",
                "--group_size",
                "2",
                "--lora_r",
                "4",
                "--eval_every",
                "2",
                "--device",
                "cpu",
            ]
        )
    assert rc == 0
    assert (out_ok / "rloo_summary.json").is_file()
    assert (out_ok / "best_rloo.pt").is_file()

    with (
        mock.patch.object(
            datasets, "load_selection_split", return_value=charts, autospec=True
        ),
        mock.patch.object(
            datasets,
            "chart_sampling_weights",
            return_value=np.array([1.0, 0.0], dtype=np.float64),
            autospec=True,
        ),
        mock.patch.object(
            models,
            "build_selection_model",
            side_effect=lambda _exp: _tiny_model(aux_dim=real_aux_dim),
            autospec=True,
        ),
        mock.patch.object(trainers_setup, "load_init_weights", autospec=True),
        mock.patch.object(
            rloo_lora,
            "check_rollback_guard",
            return_value=(False, ["ece"]),
            autospec=True,
        ),
    ):
        rc_rb = rloo_train_cli.main(
            [
                "--config",
                str(cfg_path),
                "--init_weights",
                "init.pt",
                "--out_dir",
                str(out_rb),
                "--epochs",
                "1",
                "--steps_per_epoch",
                "1",
                "--batch_chunks",
                "1",
                "--chunk_len",
                "4",
                "--group_size",
                "2",
                "--lora_r",
                "4",
                "--eval_every",
                "1",
                "--device",
                "cpu",
            ]
        )
    assert rc_rb == 0
    assert (out_rb / "rloo_rollback_receipt.json").is_file()
    assert not (out_rb / "best_rloo.pt").exists()
