from __future__ import annotations

import inspect
import pathlib

import numpy as np

from stepcovnet.stacking.meta_stacker_training import jitter, losses
from stepcovnet.stage2 import constants, datasets


def _make_chart(times: list[float], beats: list[float]) -> datasets.SelectionChart:
    n = len(times)
    t_arr = np.array(times, dtype=np.float64)
    b_arr = np.array(beats, dtype=np.float64)
    return datasets.SelectionChart(
        song_key="pack/s",
        difficulty="hard",
        meter=8,
        bpm=120.0,
        density=2.0,
        audio_path=pathlib.Path("d.ogg"),
        times_sec=t_arr,
        beats=b_arr,
        arrow_codes=np.full((n,), 64, dtype=np.int64),
        delta_beat_prev=np.zeros((n,), dtype=np.float32),
        delta_beat_next=np.zeros((n,), dtype=np.float32),
        beat_phase=np.zeros((n,), dtype=np.float32),
        hold_states=np.zeros((n, constants.N_PANELS), dtype=np.float32),
    )


def test_apply_stage1_chart_jitter_exposed() -> None:
    sig = inspect.signature(jitter.apply_stage1_chart_jitter)
    assert "jitter_cfg" in sig.parameters


def test_jitter_short_charts_insert_without_noise_and_noop_draw() -> None:
    rng = np.random.default_rng(0)
    ch1 = _make_chart([0.0], [0.0])
    l1 = [np.zeros((1, constants.N_ARROW_CLASSES), dtype=np.float32)]
    _, out_ch1, _, _, _, j_dt1 = jitter.apply_stage1_chart_jitter_with_map(
        l1,
        ch1,
        jitter_cfg=losses.Stage1JitterConfig(dt_jitter_sec=0.01),
        rng=rng,
    )
    assert out_ch1.n_steps == 1
    assert j_dt1 is True

    ch2 = _make_chart([0.0, 0.0], [0.0, 0.0])
    l2 = [np.zeros((2, constants.N_ARROW_CLASSES), dtype=np.float32)]
    _, out_ch2, _, _, _, _ = jitter.apply_stage1_chart_jitter_with_map(
        l2,
        ch2,
        jitter_cfg=losses.Stage1JitterConfig(dt_jitter_sec=0.01),
        rng=rng,
    )
    assert out_ch2.n_steps == 2

    ch4 = _make_chart([0.0, 0.5, 1.0, 1.5], [0.0, 1.0, 2.0, 3.0])
    l4 = [np.zeros((4, constants.N_ARROW_CLASSES), dtype=np.float32)]
    _, _, has_struct, _, ins_idx, _ = jitter.apply_stage1_chart_jitter_with_map(
        l4,
        ch4,
        jitter_cfg=losses.Stage1JitterConfig(
            onset_insert_prob=0.5, insert_logit_noise_std=0.0
        ),
        rng=np.random.default_rng(1),
    )
    assert has_struct is True
    assert ins_idx.size > 0

    _, _, has_s_noop, _, _, j_dt_noop = jitter.apply_stage1_chart_jitter_with_map(
        l4,
        ch4,
        jitter_cfg=losses.Stage1JitterConfig(onset_drop_prob=1e-9),
        rng=np.random.default_rng(42),
    )
    assert has_s_noop is False
    assert j_dt_noop is False
