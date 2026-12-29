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


@pytest.mark.parametrize("family", ["k4_itgpt", "k4_deltanet"])
def test_rloo_train_step_trrd_step0_exact_and_falsification(family: str) -> None:
    from torch import nn

    from stepcovnet.stage2.models.families import gla as gla_model

    torch.manual_seed(0)
    if family == "k4_itgpt":
        m: nn.Module = k4_itgpt_model.K4StreamItgptSelectionModel(
            aux_dim=8,
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=16,
            d_model=32,
            n_heads=4,
            stream_heads=2,
            n_pre_cross_layers=1,
            n_cross_layers=0,
            n_post_cross_layers=1,
            ff_mult=2,
            dropout=0.3,
            use_rvq=False,
        )
    else:
        m = gla_model.K4StreamGlaSelectionModel(
            aux_dim=8,
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=16,
            d_model=32,
            n_heads=4,
            stream_heads=2,
            n_layers=2,
            gla_chunk_size=8,
            local_every=2,
            ff_mult=2,
            dropout=0.3,
            use_rvq=False,
            use_deltanet=True,
        )
    m.train()
    ads = rloo_lora.inject_lora(m, r=4, alpha=8.0, dropout=0.3)
    for ad in ads:
        assert isinstance(ad, nn.Module) and not isinstance(ad, nn.Linear)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
    prev = torch.randint(0, 256, (4, 12))
    tgt = torch.randint(0, 256, (4, 12))
    aux = torch.randn(4, 12, 8)
    vm = torch.ones(4, 12, dtype=torch.bool)
    beats = torch.arange(12, dtype=torch.float64).unsqueeze(0).expand(4, 12) * 0.25
    times = beats * 0.5
    teacher_probs = torch.softmax(torch.randn(4, 12, constants.N_ARROW_CLASSES), dim=-1)

    st = rloo_train_cli.rloo_train_step(
        m,
        ads,
        prev_tokens=prev,
        targets=tgt,
        aux=aux,
        step_aux=aux,
        valid_mask=vm,
        beats=beats,
        times=times,
        optimizer=opt,
        group_size=4,
        chunk_len=12,
        temp=1.5,
        beta_kl=0.05,
        lambda_ce=0.0,
        teacher_probs=teacher_probs,
        lambda_kd=0.10,
        kd_temperature=1.0,
        trrd_mix_alpha=0.5,
        kind_kl_weight=0.10,
    )
    assert st["kl"] == 0.0
    assert st["kind_kl"] == 0.0
    assert st["trrd_delta_kl"] == 0.0
    assert st["kd_kl"] >= 0.0 and np.isfinite(st["kd_kl"])
    assert st["ce"] == 0.0
    assert st["viol"] == 0.0
    assert st["reward_std"] > 0.0 and st["active_groups"] > 0.0
    assert np.isfinite(st["grad_norm"]) and st["grad_norm"] > 0.0
    assert m.training


def test_rloo_train_step_trrd_with_explicit_lambda_ce() -> None:
    torch.manual_seed(1)
    m = _tiny_model()
    ads = rloo_lora.inject_lora(m, r=2, alpha=4.0, dropout=0.0)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
    tp = torch.softmax(torch.randn(2, 4, constants.N_ARROW_CLASSES), dim=-1)
    st = rloo_train_cli.rloo_train_step(
        m,
        ads,
        prev_tokens=torch.tensor([[constants.START_TOKEN_ID, 1, 2, 4]] * 2),
        targets=torch.tensor([[1, 2, 4, 8]] * 2),
        aux=torch.randn(2, 4, 8),
        valid_mask=torch.ones(2, 4, dtype=torch.bool),
        optimizer=opt,
        group_size=2,
        chunk_len=4,
        lambda_ce=0.05,
        teacher_probs=tp,
        lambda_kd=0.10,
    )
    assert st["ce"] > 0.0
    assert st["trrd_delta_kl"] == 0.0
    assert np.isfinite(st["loss"])

    # Eval-mode preservation when teacher_probs is supplied (hits 241->243 False branch).
    m.eval()
    st_eval = rloo_train_cli.rloo_train_step(
        m,
        ads,
        prev_tokens=torch.tensor([[constants.START_TOKEN_ID, 1, 2, 4]] * 2),
        targets=torch.tensor([[1, 2, 4, 8]] * 2),
        aux=torch.randn(2, 4, 8),
        valid_mask=torch.ones(2, 4, dtype=torch.bool),
        optimizer=opt,
        group_size=2,
        chunk_len=4,
        lambda_ce=0.0,
        teacher_probs=tp,
        lambda_kd=0.10,
    )
    assert not m.training
    assert st_eval["ce"] == 0.0
    assert np.isfinite(st_eval["loss"])


def test_rloo_train_cli_teacher_logits_dir_and_ood_guard(
    tmp_path: pathlib.Path,
) -> None:
    with pytest.raises(ood_firewall.BlindOODFirewallError, match="Blind OOD firewall"):
        rloo_train_cli.main(
            [
                "--config",
                "configs/id.json",
                "--init_weights",
                "best_ema.pt",
                "--out_dir",
                str(tmp_path / "out"),
                "--teacher_logits_dir",
                "data/ood_multigenre/teacher.npz",
                "--device",
                "cpu",
            ]
        )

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
    charts = [_tiny_chart("final_data/a", 6)]
    from stepcovnet.stage2.datasets import aux_features as ds_aux

    real_aux_dim = int(ds_aux.build_aux_features(charts[0], cfg.dataset).shape[-1])
    kd_dir = tmp_path / "kd_bundle"
    kd_dir.mkdir()
    probs = np.full((6, constants.N_ARROW_CLASSES), 1.0 / 256.0, dtype=np.float16)
    np.savez(
        kd_dir / "mg_clean.npz",
        __meta__=np.array(
            json.dumps(
                {
                    "format": "stepcovnet_teacher_kd_v1",
                    "top_k": 256,
                    "temperature": 1.0,
                    "k4_tta": True,
                    "blend_mode": "probs",
                    "keys": [["final_data/a", "challenge"]],
                }
            )
        ),
        prob_0=probs,
    )
    out_kd = tmp_path / "out_kd"
    with (
        mock.patch.object(
            datasets, "load_selection_split", return_value=charts, autospec=True
        ),
        mock.patch.object(
            datasets,
            "chart_sampling_weights",
            return_value=np.array([1.0], dtype=np.float64),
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
            rloo_lora, "check_rollback_guard", return_value=(True, []), autospec=True
        ),
    ):
        rc = rloo_train_cli.main(
            [
                "--config",
                str(cfg_path),
                "--init_weights",
                "init.pt",
                "--out_dir",
                str(out_kd),
                "--teacher_logits_dir",
                str(kd_dir),
                "--lambda_kd",
                "0.10",
                "--kind_kl_weight",
                "0.05",
                "--epochs",
                "1",
                "--steps_per_epoch",
                "2",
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
    summary = json.loads((out_kd / "rloo_summary.json").read_text(encoding="utf-8"))
    tr = summary["history"][-1]["train"]
    assert tr["ce"] == 0.0
    assert "kd_kl" in tr and "trrd_delta_kl" in tr and "kind_kl" in tr

    # Unmatched chart and step-count mismatch raise ValueError.
    with (
        mock.patch.object(
            datasets,
            "load_selection_split",
            return_value=[_tiny_chart("final_data/other", 6)],
            autospec=True,
        ),
        pytest.raises(ValueError, match="No training charts matched"),
    ):
        rloo_train_cli.main(
            [
                "--config",
                str(cfg_path),
                "--init_weights",
                "init.pt",
                "--out_dir",
                str(tmp_path / "out_nomatch"),
                "--teacher_logits_dir",
                str(kd_dir),
                "--device",
                "cpu",
            ]
        )
    with (
        mock.patch.object(
            datasets,
            "load_selection_split",
            return_value=[_tiny_chart("final_data/a", 4)],
            autospec=True,
        ),
        pytest.raises(ValueError, match="KD step count mismatch"),
    ):
        rloo_train_cli.main(
            [
                "--config",
                str(cfg_path),
                "--init_weights",
                "init.pt",
                "--out_dir",
                str(tmp_path / "out_mismatch"),
                "--teacher_logits_dir",
                str(kd_dir),
                "--device",
                "cpu",
            ]
        )


def test_rloo_train_cli_kd_zero_keeps_ce_and_partial_kd_guard(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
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
    ch_a = _tiny_chart("final_data/a", 6)
    ch_b = _tiny_chart("final_data/b", 6)
    from stepcovnet.stage2.datasets import aux_features as ds_aux

    real_aux_dim = int(ds_aux.build_aux_features(ch_a, cfg.dataset).shape[-1])
    kd_dir = tmp_path / "kd_bundle"
    kd_dir.mkdir()
    probs = np.full((6, constants.N_ARROW_CLASSES), 1.0 / 256.0, dtype=np.float16)
    np.savez(
        kd_dir / "mg_clean.npz",
        __meta__=np.array(
            json.dumps(
                {
                    "format": "stepcovnet_teacher_kd_v1",
                    "top_k": 256,
                    "temperature": 1.0,
                    "k4_tta": True,
                    "blend_mode": "probs",
                    "keys": [["final_data/a", "challenge"]],
                }
            )
        ),
        prob_0=probs,
    )

    # --teacher_logits_dir with --lambda_kd 0.0 must keep default lambda_ce=0.10.
    out_kd0 = tmp_path / "out_kd0"
    with (
        mock.patch.object(
            datasets, "load_selection_split", return_value=[ch_a], autospec=True
        ),
        mock.patch.object(
            datasets,
            "chart_sampling_weights",
            return_value=np.array([1.0], dtype=np.float64),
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
            rloo_lora, "check_rollback_guard", return_value=(True, []), autospec=True
        ),
    ):
        rc = rloo_train_cli.main(
            [
                "--config",
                str(cfg_path),
                "--init_weights",
                "init.pt",
                "--out_dir",
                str(out_kd0),
                "--teacher_logits_dir",
                str(kd_dir),
                "--lambda_kd",
                "0.0",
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
    assert rc == 0
    summary = json.loads((out_kd0 / "rloo_summary.json").read_text(encoding="utf-8"))
    assert summary["history"][-1]["train"]["ce"] > 0.0

    # Active KD (--lambda_kd > 0) with <95% coverage (1/2 = 50%) fails loud.
    with (
        mock.patch.object(
            datasets, "load_selection_split", return_value=[ch_a, ch_b], autospec=True
        ),
        pytest.raises(ValueError, match="covers only 1/2"),
    ):
        rloo_train_cli.main(
            [
                "--config",
                str(cfg_path),
                "--init_weights",
                "init.pt",
                "--out_dir",
                str(tmp_path / "out_partial"),
                "--teacher_logits_dir",
                str(kd_dir),
                "--lambda_kd",
                "0.10",
                "--device",
                "cpu",
            ]
        )

    # Explicit override allows partial coverage and completes.
    monkeypatch.setenv("STEPCOVNET_ALLOW_PARTIAL_TEACHER_KD", "1")
    out_partial_ok = tmp_path / "out_partial_ok"
    with (
        mock.patch.object(
            datasets, "load_selection_split", return_value=[ch_a, ch_b], autospec=True
        ),
        mock.patch.object(
            datasets,
            "chart_sampling_weights",
            return_value=np.array([0.5, 0.5], dtype=np.float64),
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
            rloo_lora, "check_rollback_guard", return_value=(True, []), autospec=True
        ),
    ):
        rc_ok = rloo_train_cli.main(
            [
                "--config",
                str(cfg_path),
                "--init_weights",
                "init.pt",
                "--out_dir",
                str(out_partial_ok),
                "--teacher_logits_dir",
                str(kd_dir),
                "--lambda_kd",
                "0.10",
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
    assert rc_ok == 0
