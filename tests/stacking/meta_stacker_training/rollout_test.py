from __future__ import annotations

import inspect
import pathlib

import numpy as np

from stepcovnet.stacking import meta_stacker
from stepcovnet.stacking.meta_stacker_training import rollout
from stepcovnet.stage2 import constants, datasets


def _make_chart(n_steps: int) -> datasets.SelectionChart:
    beats = np.arange(n_steps, dtype=np.float64) * 0.5
    return datasets.SelectionChart(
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


def test_rollout_entrypoints_exposed() -> None:
    assert callable(rollout.build_rollout_chart_item)
    assert callable(rollout.run_batched_rollout)
    sig = inspect.signature(rollout.build_rollout_chart_item)
    assert "model" in sig.parameters


def test_rollout_empty_specs_ss0_and_all_dropped_jitter() -> None:
    mdl = meta_stacker.CausalEnsembleMetaStacker(
        n_models=2,
        top_k=4,
        seq_dim=8,
        model_families=("k4_gla", "k4_itgpt"),
        weights=(0.5, 0.5),
        dropout=0.0,
    )
    assert (
        rollout.run_batched_rollout(
            mdl,
            [],
            sample_stochastic=False,
            rng=np.random.default_rng(0),
            return_cpu=True,
        )
        == []
    )

    ch = _make_chart(3)
    logits = [
        np.zeros((3, constants.N_ARROW_CLASSES), dtype=np.float32),
        np.zeros((3, constants.N_ARROW_CLASSES), dtype=np.float32),
    ]
    out_ss0 = rollout.build_rollout_chart_item(
        mdl,
        logits,
        ch,
        scheduled_sampling_prob=0.0,
        rng=np.random.default_rng(0),
    )
    assert out_ss0["targets"].shape == (3,)

    out_ss = rollout.build_rollout_chart_item(
        mdl,
        logits,
        ch,
        scheduled_sampling_prob=0.5,
        sample_stochastic=True,
        rng=np.random.default_rng(0),
    )
    assert out_ss["targets"].shape == (3,)

    # All-empty and non-empty specs with NaN logits exercise empty-len skip and stochastic fallback.
    ch0 = _make_chart(0)
    l0 = [
        np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32),
        np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32),
    ]
    st0 = meta_stacker.build_chart_static_features(
        l0, ch0, top_k=4, scores_are_logits=True
    )
    l_nan = [
        np.full((2, constants.N_ARROW_CLASSES), np.nan, dtype=np.float32),
        np.full((2, constants.N_ARROW_CLASSES), np.nan, dtype=np.float32),
    ]
    ch2 = _make_chart(2)
    st2 = meta_stacker.build_chart_static_features(
        l_nan, ch2, top_k=4, scores_are_logits=True
    )
    rolled = rollout.run_batched_rollout(
        mdl,
        [
            rollout._RolloutChartSpec(
                static=st0,
                chart=ch0,
                gt_codes=np.zeros((0,), dtype=np.int64),
                traj_w=np.zeros((0,), dtype=np.float32),
                use_pred_mask=np.zeros((0,), dtype=bool),
            ),
            rollout._RolloutChartSpec(
                static=st2,
                chart=ch2,
                gt_codes=np.array([-100, 64], dtype=np.int64),
                traj_w=np.ones((2,), dtype=np.float32),
                use_pred_mask=np.array([True, True]),
            ),
        ],
        sample_stochastic=True,
        rng=np.random.default_rng(0),
        return_cpu=True,
    )
    assert rolled[0]["targets"].shape == (0,)
    assert rolled[1]["targets"].shape == (2,)
