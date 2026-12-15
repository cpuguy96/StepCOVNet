from __future__ import annotations

import numpy as np
import pytest

from stepcovnet.stage2 import config, constants
from stepcovnet.stage2.datasets import (
    aux_features,
    ddcl_step_batch,
    sequence_batch,
)
from stepcovnet.stage2.datasets import (
    chart as chart_mod,
)


def _make_chart(*, bpm: float = 160.0, n_steps: int = 12) -> chart_mod.SelectionChart:
    # Regular 16th-note stream (0.25 beats per step) -> 4.0 steps/beat.
    beats = np.arange(n_steps, dtype=np.float64) * 0.25
    times = beats * (60.0 / float(bpm))
    delta_prev = np.full((n_steps,), 0.25, dtype=np.float32)
    delta_prev[0] = 0.0
    delta_next = np.full((n_steps,), 0.25, dtype=np.float32)
    delta_next[-1] = 0.0
    beat_phase = np.mod(beats, 1.0).astype(np.float32)
    arrow_codes = np.array([1, 4, 16, 64] * (n_steps // 4), dtype=np.int64)[:n_steps]
    hold_states = np.zeros((n_steps, 4), dtype=np.float32)
    hold_dur = np.full((n_steps,), -100, dtype=np.int64)
    hold_dur[2] = 1
    return chart_mod.SelectionChart(
        song_key="test/octave_song",
        audio_path="unused.ogg",
        difficulty="challenge",
        meter=10,
        bpm=float(bpm),
        density=4.0,
        times_sec=times,
        beats=beats,
        delta_beat_prev=delta_prev,
        delta_beat_next=delta_next,
        beat_phase=beat_phase,
        arrow_codes=arrow_codes,
        hold_states=hold_states,
        hold_dur_targets=hold_dur,
    )


def test_stage2_tempo_octave_aux_half_and_double_scaling() -> None:
    chart = _make_chart(bpm=160.0, n_steps=12)
    d_cfg = config.SelectionDatasetConfig(
        training_index_path="unused.json",
        audio_feature_type=constants.AUDIO_TYPE_NONE,
        use_beat_phase=True,
        use_hold_state_input=True,
        use_difficulty_input=True,
        use_density_input=True,
        use_future_rhythm_lookahead=True,
        tempo_octave_aug_prob=1.0,
        context_len=12,
        batch_size=2,
    )
    base_aux = aux_features.build_aux_features(chart, d_cfg)
    half_aux = aux_features.apply_tempo_octave_to_aux(base_aux, chart, d_cfg, scale=0.5)
    # 16th-note delta (0.25 beats @ 160 BPM) becomes 32nd-note delta (0.125 beats @ 80 BPM).
    assert float(half_aux[1, 0]) == pytest.approx(0.125)
    assert float(half_aux[1, 1]) == pytest.approx(0.125)
    # Beat phase at step 1 (beat 0.25 -> 0.125) and step 4 (beat 1.0 -> 0.5).
    assert float(half_aux[1, 2]) == pytest.approx(0.125)
    assert float(half_aux[4, 2]) == pytest.approx(0.5)
    # Difficulty columns: col 7 = meter, col 8 = bpm / 400 -> 80/400 = 0.20.
    assert float(half_aux[0, 8]) == pytest.approx(80.0 / 400.0)
    # Density column: col 9 = min(density / 0.5, 8.0) / 8.0 = 8.0 / 8.0 = 1.0.
    assert float(half_aux[0, 9]) == pytest.approx(1.0)
    # Cached base_aux was not mutated.
    assert float(base_aux[1, 0]) == pytest.approx(0.25)

    # Doubling a slow 80 BPM track doubles delta_beat, bpm, and halves density.
    slow_chart = _make_chart(bpm=80.0, n_steps=12)
    slow_base = aux_features.build_aux_features(slow_chart, d_cfg)
    dbl_aux = aux_features.apply_tempo_octave_to_aux(
        slow_base, slow_chart, d_cfg, scale=2.0
    )
    assert float(dbl_aux[1, 0]) == pytest.approx(0.5)
    assert float(dbl_aux[0, 8]) == pytest.approx(160.0 / 400.0)
    assert float(dbl_aux[0, 9]) == pytest.approx(2.0 / 8.0)


def test_stage2_sequence_and_ddcl_batches_apply_octave_aug_and_mask_hdur() -> None:
    fast_chart = _make_chart(bpm=160.0, n_steps=12)
    d_cfg = config.SelectionDatasetConfig(
        training_index_path="unused.json",
        audio_feature_type=constants.AUDIO_TYPE_NONE,
        use_beat_phase=True,
        use_difficulty_input=True,
        use_density_input=True,
        tempo_octave_aug_prob=1.0,
        mirror_augment=False,
        context_len=12,
        batch_size=2,
        ddcl_audio_steps=4,
    )
    rng = np.random.default_rng(42)
    seq_batch = sequence_batch.sample_sequence_batch(
        [fast_chart],
        d_cfg,
        rng,
        include_step_audio=False,
        include_hold_dur_targets=True,
    )
    # Fast 160 BPM chart always halves under prob=1.0 -> delta_prev=0.125, hold_dur masked to -100.
    assert float(seq_batch["aux"][0, 1, 0]) == pytest.approx(0.125)
    assert np.all(seq_batch["hold_dur_targets"] == -100)

    ddcl_batch = ddcl_step_batch.sample_ddcl_batch(
        [fast_chart],
        d_cfg,
        rng,
        batch_size=2,
        include_future_rhythm=True,
    )
    # DDCL future_rhythm last step (index -1) aligns with target step t and is halved!
    fr = ddcl_batch["future_rhythm"]
    nz = fr[:, -1, 0] > 0.0
    if np.any(nz):
        assert np.allclose(fr[nz, -1, 0], 0.125)

    with pytest.raises(ValueError, match="tempo_octave_aug_prob"):
        config.SelectionDatasetConfig(
            training_index_path="unused.json", tempo_octave_aug_prob=1.5
        )
