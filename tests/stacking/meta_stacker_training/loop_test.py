from __future__ import annotations

import inspect
import pathlib

import numpy as np
import torch

from stepcovnet.stacking import meta_stacker
from stepcovnet.stacking.meta_stacker_training import loop, losses
from stepcovnet.stage2 import constants, datasets


def _make_item(n_steps: int) -> dict:
    beats = np.arange(n_steps, dtype=np.float64) * 0.5
    ch = datasets.SelectionChart(
        song_key="pack/s",
        difficulty="hard",
        meter=8,
        bpm=120.0,
        density=2.0,
        audio_path=pathlib.Path("d.ogg"),
        times_sec=beats * 0.5,
        beats=beats,
        arrow_codes=np.full((n_steps,), 64, dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, constants.N_PANELS), dtype=np.float32),
    )
    logits = [
        np.zeros((n_steps, constants.N_ARROW_CLASSES), dtype=np.float32),
        np.zeros((n_steps, constants.N_ARROW_CLASSES), dtype=np.float32),
    ]
    top_idx, base_k, cand_xf, step_xf, cand_valid, base_full = (
        meta_stacker.build_chart_cand_features(
            logits, ch, top_k=4, scores_are_logits=True
        )
    )
    return {
        "chart_idx": 0,
        "song_key": ch.song_key,
        "chart": ch,
        "per_model_logits": logits,
        "top_idx": top_idx,
        "base_lp_topk": base_k,
        "cand_xf": cand_xf,
        "step_xf": step_xf,
        "cand_valid": cand_valid,
        "base_lp_full": base_full,
        "targets": ch.arrow_codes.copy(),
    }


def test_train_meta_stacker_fold_signature() -> None:
    sig = inspect.signature(loop.train_meta_stacker_fold)
    assert "train_items" in sig.parameters
    assert "val_items" in sig.parameters


def test_train_fold_empty_val_and_noop_jitter_draw() -> None:
    item = _make_item(3)
    val_out, by_ep, mdl = loop.train_meta_stacker_fold(
        [item],
        [],
        n_models=2,
        top_k=4,
        seq_dim=8,
        model_families=("k4_gla", "k4_itgpt"),
        model_backbones=(),
        use_kind_calibration_features=False,
        weights=(0.5, 0.5),
        epochs=1,
        lr=1e-3,
        weight_decay=0.0,
        dropout=0.0,
        batch_charts=1,
        seed=42,
        device=torch.device("cpu"),
        stage1_jitter_cfg=losses.Stage1JitterConfig(onset_drop_prob=1e-9),
    )
    assert val_out == []
    assert by_ep == []
    assert mdl.n_models == 2


def test_train_fold_rollout_static_edge_cases() -> None:
    empty_item = _make_item(0)
    one_step_item = _make_item(1)
    # Build a 2-step item with stage1_aux_mode="jump" but omitted stage1_aux_probs.
    beats = np.arange(2, dtype=np.float64) * 0.5
    ch = datasets.SelectionChart(
        song_key="pack/s2",
        difficulty="hard",
        meter=8,
        bpm=120.0,
        density=2.0,
        audio_path=pathlib.Path("d.ogg"),
        times_sec=beats * 0.5,
        beats=beats,
        arrow_codes=np.array([-100, 64], dtype=np.int64),
        delta_beat_prev=np.full((2,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((2,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((2,), dtype=np.float32),
        hold_states=np.zeros((2, constants.N_PANELS), dtype=np.float32),
    )
    logits = [
        np.zeros((2, constants.N_ARROW_CLASSES), dtype=np.float32),
        np.zeros((2, constants.N_ARROW_CLASSES), dtype=np.float32),
    ]
    top_idx, base_k, cand_xf, step_xf, cand_valid, base_full = (
        meta_stacker.build_chart_cand_features(
            logits, ch, stage1_aux_mode="jump", top_k=4, scores_are_logits=True
        )
    )
    s1_item = {
        "chart_idx": 0,
        "song_key": ch.song_key,
        "chart": ch,
        "per_model_logits": logits,
        "top_idx": top_idx,
        "base_lp_topk": base_k,
        "cand_xf": cand_xf,
        "step_xf": step_xf,
        "cand_valid": cand_valid,
        "base_lp_full": base_full,
        "targets": ch.arrow_codes.copy(),
    }
    loop.train_meta_stacker_fold(
        [empty_item, one_step_item],
        [],
        n_models=2,
        top_k=4,
        seq_dim=8,
        model_families=("k4_gla", "k4_itgpt"),
        model_backbones=(),
        use_kind_calibration_features=False,
        weights=(0.5, 0.5),
        epochs=1,
        lr=1e-3,
        weight_decay=0.0,
        dropout=0.0,
        batch_charts=2,
        seed=0,
        device=torch.device("cpu"),
        stage1_jitter_cfg=losses.Stage1JitterConfig(onset_drop_prob=1.0),
    )
    # Also exercise dt_jitter without ss on an item containing -100 target + missing aux.
    _, _, mdl_s1 = loop.train_meta_stacker_fold(
        [s1_item],
        [],
        n_models=2,
        top_k=4,
        seq_dim=8,
        model_families=("k4_gla", "k4_itgpt"),
        model_backbones=(),
        use_kind_calibration_features=False,
        stage1_aux_mode="jump",
        weights=(0.5, 0.5),
        epochs=1,
        lr=1e-3,
        weight_decay=0.0,
        dropout=0.0,
        batch_charts=1,
        seed=0,
        device=torch.device("cpu"),
        stage1_jitter_cfg=losses.Stage1JitterConfig(
            onset_insert_prob=0.9, dt_jitter_sec=0.01
        ),
    )
    assert mdl_s1.stage1_aux_mode == "jump"
    # Direct dt_jitter with valid targets? No, s1_item has -100; test _refresh_gt_dynamic_features via valid target item + dt_jitter:
    item_ok = _make_item(2)
    loop.train_meta_stacker_fold(
        [item_ok],
        [],
        n_models=2,
        top_k=4,
        seq_dim=8,
        model_families=("k4_gla", "k4_itgpt"),
        model_backbones=(),
        use_kind_calibration_features=False,
        weights=(0.5, 0.5),
        epochs=1,
        lr=1e-3,
        weight_decay=0.0,
        dropout=0.0,
        batch_charts=1,
        seed=0,
        device=torch.device("cpu"),
        stage1_jitter_cfg=losses.Stage1JitterConfig(dt_jitter_sec=0.01),
    )
    # Exercise refresh_gt_dynamic_features with -100 code by setting targets=-100 with ss=0, dt_jitter=0.01:
    item_oob = dict(item_ok)
    item_oob["targets"] = np.array([-100, 64], dtype=np.int64)
    loop.train_meta_stacker_fold(
        [item_oob],
        [],
        n_models=2,
        top_k=4,
        seq_dim=8,
        model_families=("k4_gla", "k4_itgpt"),
        model_backbones=(),
        use_kind_calibration_features=False,
        weights=(0.5, 0.5),
        epochs=1,
        lr=1e-3,
        weight_decay=0.0,
        dropout=0.0,
        batch_charts=1,
        seed=0,
        device=torch.device("cpu"),
        stage1_jitter_cfg=losses.Stage1JitterConfig(dt_jitter_sec=0.01),
    )


def test_train_meta_stacker_fold_early_stopping_and_validation(
    capsys: object,
) -> None:
    from unittest import mock

    import pytest

    item = _make_item(3)
    empty_val = _make_item(0)

    # Validation guards.
    with pytest.raises(ValueError, match="early_stopping_patience"):
        loop.train_meta_stacker_fold(
            [item],
            [item],
            n_models=2,
            top_k=4,
            seq_dim=8,
            model_families=("k4_gla", "k4_itgpt"),
            model_backbones=(),
            use_kind_calibration_features=False,
            weights=(0.5, 0.5),
            epochs=2,
            lr=1e-3,
            weight_decay=0.0,
            dropout=0.0,
            batch_charts=1,
            seed=0,
            device=torch.device("cpu"),
            early_stopping_patience=-1,
        )
    for bad_delta in (-1e-3, float("nan")):
        with pytest.raises(ValueError, match="early_stopping_min_delta"):
            loop.train_meta_stacker_fold(
                [item],
                [item],
                n_models=2,
                top_k=4,
                seq_dim=8,
                model_families=("k4_gla", "k4_itgpt"),
                model_backbones=(),
                use_kind_calibration_features=False,
                weights=(0.5, 0.5),
                epochs=2,
                lr=1e-3,
                weight_decay=0.0,
                dropout=0.0,
                batch_charts=1,
                seed=0,
                device=torch.device("cpu"),
                early_stopping_min_delta=bad_delta,
            )
    with pytest.raises(ValueError, match="early_stopping_min_epochs"):
        loop.train_meta_stacker_fold(
            [item],
            [item],
            n_models=2,
            top_k=4,
            seq_dim=8,
            model_families=("k4_gla", "k4_itgpt"),
            model_backbones=(),
            use_kind_calibration_features=False,
            weights=(0.5, 0.5),
            epochs=2,
            lr=1e-3,
            weight_decay=0.0,
            dropout=0.0,
            batch_charts=1,
            seed=0,
            device=torch.device("cpu"),
            early_stopping_min_epochs=-1,
        )

    # Real unmocked plateau run (lr=0.0) stops cleanly at ep 1 + patience = 3.
    final_val, by_ep, _ = loop.train_meta_stacker_fold(
        [item],
        [empty_val, item],
        n_models=2,
        top_k=4,
        seq_dim=8,
        model_families=("k4_gla", "k4_itgpt"),
        model_backbones=(),
        use_kind_calibration_features=False,
        weights=(0.5, 0.5),
        epochs=6,
        lr=0.0,
        weight_decay=0.0,
        dropout=0.0,
        batch_charts=1,
        seed=7,
        device=torch.device("cpu"),
        early_stopping_patience=2,
        early_stopping_min_delta=5e-4,
    )
    assert len(by_ep) == 3
    assert len(final_val) == 2
    assert "[early-stop] fold stopping at ep 3/6" in capsys.readouterr().out  # type: ignore[attr-defined]

    # Improving then diverging sequence restores best-epoch predictions and weights.
    ce_seq = iter([0.50, 0.40, 0.45, 0.46])
    real_ce = loop.fn.cross_entropy

    def _scripted_val_ce(*a: object, **kw: object) -> torch.Tensor:
        if kw.get("reduction") == "sum" and kw.get("ignore_index") == -100:
            return torch.tensor(next(ce_seq) * 3.0)
        return real_ce(*a, **kw)  # type: ignore[arg-type]

    with mock.patch.object(
        loop.fn,
        "cross_entropy",
        side_effect=_scripted_val_ce,
        autospec=True,
    ):
        final_s, by_ep_s, mdl_s = loop.train_meta_stacker_fold(
            [item],
            [item],
            n_models=2,
            top_k=4,
            seq_dim=8,
            model_families=("k4_gla", "k4_itgpt"),
            model_backbones=(),
            use_kind_calibration_features=False,
            weights=(0.5, 0.5),
            epochs=6,
            lr=1e-2,
            weight_decay=0.0,
            dropout=0.0,
            batch_charts=1,
            seed=7,
            device=torch.device("cpu"),
            early_stopping_patience=2,
            early_stopping_min_delta=5e-4,
        )
    assert len(by_ep_s) == 4
    np.testing.assert_allclose(final_s[0], by_ep_s[1][0])
    assert not np.allclose(final_s[0], by_ep_s[3][0])
    # Verify actual restored model weights reproduce best epoch (ep 2), not last (ep 4).
    with torch.no_grad():
        re_delta = mdl_s(
            torch.from_numpy(item["base_lp_topk"])[None],
            torch.from_numpy(item["cand_xf"])[None],
            torch.from_numpy(item["step_xf"])[None],
            cand_valid_mask=torch.from_numpy(item["cand_valid"])[None],
        )
        re_full = mdl_s.apply_full_logits(
            torch.from_numpy(item["base_lp_full"])[None],
            torch.from_numpy(item["top_idx"])[None],
            re_delta,
        )[0].numpy()
    np.testing.assert_allclose(re_full, by_ep_s[1][0], atol=1e-6)
    out_s = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "[early-stop] fold stopping at ep 4/6" in out_s
    assert "best_ep=2" in out_s
