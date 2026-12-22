import json
import pathlib
import types
from unittest import mock

import numpy as np
import pytest
import torch
from torch import nn

from stepcovnet.stage2 import config as s2_cfg
from stepcovnet.stage2 import constants as s2_const
from stepcovnet.stage2 import (
    datasets as s2_ds,
)
from stepcovnet.stage2 import (
    hold_state,
    losses_jump_ctx,
    models,
    motif_index,
    trainers,
    trainers_loss_tail,
    trainers_setup,
    trainers_step,
)
from stepcovnet.stage2.datasets import (
    aux_features,
    grid_drop_aug,
    sequence_batch,
    teacher_kd,
)


def _code(pattern: str) -> int:
    digits = np.array([int(ch) for ch in pattern], dtype=s2_const.ARROW_TO_DIGITS.dtype)
    matches = np.flatnonzero(np.all(digits == s2_const.ARROW_TO_DIGITS, axis=-1))
    assert matches.size == 1
    return int(matches[0])


def _make_chart(
    codes: np.ndarray,
    *,
    beats: np.ndarray | None = None,
    times: np.ndarray | None = None,
    bpm: float = 120.0,
    song_key: str = "pack/s",
    difficulty: str = "challenge",
    audio_path: str = "",
    hold_dur_targets: np.ndarray | None = None,
    roll_targets: np.ndarray | None = None,
) -> s2_ds.SelectionChart:
    n = int(codes.shape[0])
    b_arr = (
        np.arange(n, dtype=np.float64) * 0.5
        if beats is None
        else np.asarray(beats, dtype=np.float64)
    )
    t_arr = (
        b_arr * (60.0 / bpm) if times is None else np.asarray(times, dtype=np.float64)
    )
    dprev = np.zeros(n, dtype=np.float32)
    dnext = np.zeros(n, dtype=np.float32)
    if n > 1:
        diffs = np.clip(np.diff(b_arr), 0.0, s2_const.MAX_DELTA_BEATS).astype(
            np.float32
        )
        dprev[1:] = diffs
        dnext[:-1] = diffs
    return s2_ds.SelectionChart(
        song_key=song_key,
        audio_path=audio_path,
        difficulty=difficulty,
        meter=10,
        bpm=bpm,
        arrow_codes=np.asarray(codes, dtype=np.int64),
        beats=b_arr,
        times_sec=t_arr,
        delta_beat_prev=dprev,
        delta_beat_next=dnext,
        beat_phase=np.mod(b_arr, 1.0).astype(np.float32),
        hold_states=hold_state.compute_causal_hold_states(codes).astype(np.float32),
        density=4.0,
        hold_dur_targets=hold_dur_targets,
        roll_targets=roll_targets,
    )


def test_jump_context_bonus_and_ce_weights() -> None:
    l_c = _code("1000")
    j_c = _code("1001")
    targets = torch.tensor([[j_c, j_c, l_c, j_c, j_c, -100]], dtype=torch.long)
    # 0: downbeat jump (bp=0.02); 1: stream-entry jump (prev=1.0, next=0.25);
    # 2: non-jump downbeat; 3: interior non-downbeat jump (prev=0.25, next=0.25, bp=0.5);
    # 4: final chart step (prev=1.0, next=0.0 -> MUST NOT get stream_entry bonus);
    # 5: ignored
    aux = torch.tensor(
        [
            [
                [0.25, 0.25, 0.02],
                [1.00, 0.25, 0.50],
                [1.00, 0.25, 0.95],
                [0.25, 0.25, 0.50],
                [1.00, 0.00, 0.50],
                [1.00, 0.25, 0.00],
            ]
        ],
        dtype=torch.float32,
    )
    bonus = losses_jump_ctx.compute_stage2_jump_context_bonus(
        targets,
        aux,
        stream_entry_jump_weight=2.0,
        downbeat_jump_weight=1.5,
        use_beat_phase=True,
    )
    torch.testing.assert_close(bonus, torch.tensor([[1.5, 2.0, 0.0, 0.0, 0.0, 0.0]]))

    # Repeated call hits cached LUT; use_beat_phase=False skips col 2
    bonus_no_bp = losses_jump_ctx.compute_stage2_jump_context_bonus(
        targets,
        aux[..., :2],
        stream_entry_jump_weight=2.0,
        downbeat_jump_weight=1.5,
        use_beat_phase=False,
    )
    torch.testing.assert_close(
        bonus_no_bp, torch.tensor([[0.0, 2.0, 0.0, 0.0, 0.0, 0.0]])
    )

    # High beat_phase >= 0.92 counts as downbeat
    aux_hi = aux.clone()
    aux_hi[0, 0, 2] = 0.95
    bonus_hi = losses_jump_ctx.compute_stage2_jump_context_bonus(
        targets,
        aux_hi,
        stream_entry_jump_weight=0.0,
        downbeat_jump_weight=1.5,
        use_beat_phase=True,
    )
    torch.testing.assert_close(bonus_hi, torch.tensor([[1.5, 0.0, 0.0, 0.0, 0.0, 0.0]]))

    logits = torch.zeros((1, 6, s2_const.N_ARROW_CLASSES), dtype=torch.float32)
    lp = torch.log_softmax(logits.reshape(-1, s2_const.N_ARROW_CLASSES), dim=-1)
    ce_bonus = losses_jump_ctx.jump_context_bonus_ce_from_log_probs(
        lp,
        targets,
        aux,
        stream_entry_jump_weight=2.0,
        downbeat_jump_weight=1.5,
    )
    # 5 valid tokens, total bonus = 3.5, uniform NLL = log(256)
    expected = (3.5 / 5.0) * float(np.log(s2_const.N_ARROW_CLASSES))
    assert float(ce_bonus.item()) == pytest.approx(expected, rel=1e-5)


def test_run_config_validates_p3_hooks() -> None:
    rc_def = s2_cfg.SelectionRunConfig()
    assert rc_def.stage1_grid_drop_prob == 0.0
    assert rc_def.stream_entry_jump_weight == 0.0
    assert rc_def.downbeat_jump_weight == 0.0

    with pytest.raises(ValueError, match="stage1_grid_drop_prob"):
        s2_cfg.SelectionRunConfig(stage1_grid_drop_prob=1.0)
    with pytest.raises(ValueError, match="stage1_grid_drop_prob"):
        s2_cfg.SelectionRunConfig(stage1_grid_drop_prob=float("nan"))
    with pytest.raises(ValueError, match="stream_entry_jump_weight"):
        s2_cfg.SelectionRunConfig(stream_entry_jump_weight=-0.1)
    with pytest.raises(ValueError, match="stream_entry_jump_weight"):
        s2_cfg.SelectionRunConfig(stream_entry_jump_weight=float("inf"))
    with pytest.raises(ValueError, match="downbeat_jump_weight"):
        s2_cfg.SelectionRunConfig(downbeat_jump_weight=-0.1)
    with pytest.raises(ValueError, match="downbeat_jump_weight"):
        s2_cfg.SelectionRunConfig(downbeat_jump_weight=float("nan"))


def test_grid_drop_aug_helpers_and_feature_parity() -> None:
    l_c, d_c, hs_c, he_c, j_c = (
        _code("1000"),
        _code("0100"),
        _code("2000"),
        _code("3000"),
        _code("1001"),
    )
    # Short / disabled -> None
    assert (
        grid_drop_aug.select_grid_drop_kept_rel(
            np.array([l_c, d_c], dtype=np.int64), 0, 2, 0.5, np.random.default_rng(0)
        )
        is None
    )
    # No eligible interior tokens (holds, jumps, out-of-range)
    t_prot = np.array([l_c, hs_c, 256, he_c, j_c, d_c], dtype=np.int64)
    assert (
        grid_drop_aug.select_grid_drop_kept_rel(
            t_prot, 0, 6, 0.99, np.random.default_rng(1)
        )
        is None
    )
    # Tiny drop_prob -> None
    t_nd = np.array([l_c, d_c, l_c, d_c, l_c], dtype=np.int64)
    assert (
        grid_drop_aug.select_grid_drop_kept_rel(
            t_nd, 0, 5, 1e-9, np.random.default_rng(2)
        )
        is None
    )
    # Active hold protects tap at idx 2 even though it's a pure tap
    t_mix = np.array([l_c, d_c, l_c, j_c, hs_c, d_c, l_c], dtype=np.int64)
    active_hold = np.array([False, False, True, False, False, False, False])
    kept = grid_drop_aug.select_grid_drop_kept_rel(
        t_mix,
        0,
        7,
        0.999999,
        np.random.default_rng(3),
        active_hold_mask=active_hold,
    )
    assert kept is not None
    assert kept.tolist() == [0, 2, 3, 4, 6]

    # compute_jittered_beats_and_bounds: interior and full-chart boundaries
    j_beats, bp, bn = grid_drop_aug.compute_jittered_beats_and_bounds(
        beats_slice=np.array([1.0, 1.5, 2.0, 2.5]),
        times_slice=np.array([0.5, 0.75, 1.0, 1.25]),
        jittered_times_slice=np.array([0.55, 0.75, 1.0, 1.20]),
        bpm=120.0,
        kept_rel=np.array([0, 2, 3]),
        start=2,
        end=6,
        n_total=10,
        orig_bound_prev_b=0.5,
        orig_bound_next_b=0.5,
    )
    # d_beats[0] = +0.05 * 2 = +0.1; d_beats[-1] = -0.05 * 2 = -0.1
    np.testing.assert_allclose(j_beats, [1.1, 2.0, 2.4])
    assert bp == pytest.approx(0.6)
    assert bn == pytest.approx(0.6)

    _, bp0, bn0 = grid_drop_aug.compute_jittered_beats_and_bounds(
        beats_slice=np.array([0.0, 0.5, 1.0]),
        times_slice=np.array([0.0, 0.25, 0.5]),
        jittered_times_slice=np.array([0.0, 0.25, 0.5]),
        bpm=120.0,
        kept_rel=np.array([0, 2]),
        start=0,
        end=3,
        n_total=3,
        orig_bound_prev_b=0.5,
        orig_bound_next_b=0.5,
    )
    assert bp0 == 0.0
    assert bn0 == 0.0

    # refresh_dropped_aux_columns: all-off (new_len==2) vs all-on (new_len==4, prefix, mirror=1)
    ds_off = s2_cfg.SelectionDatasetConfig(
        training_index_path="",
        audio_feature_type="none",
        use_beat_phase=False,
        use_hold_state_input=False,
        use_panel_recency_input=False,
        use_difficulty_input=False,
        use_density_input=False,
        use_mert_accent_input=False,
        use_motif_input=False,
        use_foot_stance_input=False,
        use_sustain_to_next_input=False,
        use_future_rhythm_lookahead=False,
    )
    aux_off = np.zeros((2, ds_off.aux_dim), dtype=np.float32)
    grid_drop_aug.refresh_dropped_aux_columns(
        aux_off,
        np.array([l_c, j_c], dtype=np.int64),
        np.array([0.0, 2.0], dtype=np.float64),
        np.array([0.0, 1.0], dtype=np.float64),
        ds_off,
        bound_prev_b=0.5,
        bound_next_b=0.5,
        octave_scale=1.0,
    )
    assert aux_off[0, 1] == pytest.approx(2.0)
    assert aux_off[1, 0] == pytest.approx(2.0)

    # All-on with prefix + mirror_mode=1 + new_len==2 (covers col+3/col+4 with new_len<=2)
    ds_on = s2_cfg.SelectionDatasetConfig(
        training_index_path="",
        audio_feature_type="mert",
        use_beat_phase=True,
        use_hold_state_input=True,
        use_panel_recency_input=True,
        use_difficulty_input=True,
        use_density_input=True,
        use_mert_accent_input=True,
        use_motif_input=True,
        motif_version=3,
        use_foot_stance_input=True,
        use_sustain_to_next_input=True,
        use_future_rhythm_lookahead=True,
    )
    # Single-step edge case (new_len == 1) covers sustain/diff boundary guards
    aux_len1 = np.zeros((1, ds_on.aux_dim), dtype=np.float32)
    grid_drop_aug.refresh_dropped_aux_columns(
        aux_len1,
        np.array([l_c], dtype=np.int64),
        np.array([0.0], dtype=np.float64),
        np.array([0.0], dtype=np.float64),
        ds_on,
        bound_prev_b=0.25,
        bound_next_b=0.5,
        octave_scale=1.0,
    )
    assert aux_len1[0, 0] == pytest.approx(0.25)
    assert aux_len1[0, 1] == pytest.approx(0.5)
    prefix_codes = np.array([l_c, d_c], dtype=np.int64)
    prefix_beats = np.array([0.0, 0.25], dtype=np.float64)
    prefix_times = np.array([0.0, 0.125], dtype=np.float64)
    kept_codes = np.array([_code("0010"), _code("0001")], dtype=np.int64)
    kept_beats = np.array([0.5, 1.5], dtype=np.float64)
    kept_times = np.array([0.25, 0.75], dtype=np.float64)
    aux_len2 = np.zeros((2, ds_on.aux_dim), dtype=np.float32)
    grid_drop_aug.refresh_dropped_aux_columns(
        aux_len2,
        kept_codes,
        kept_beats,
        kept_times,
        ds_on,
        bound_prev_b=0.25,
        bound_next_b=0.5,
        octave_scale=1.0,
        mirror_mode=1,
        prefix_raw_codes=prefix_codes,
        prefix_beats=prefix_beats,
        prefix_times=prefix_times,
    )
    s2n_sl = ds_on.sustain_to_next_slice
    assert s2n_sl is not None
    denom = float(np.log1p(s2_const.MAX_DELTA_BEATS))
    # Step 0: dt_prev=0.25, dt_next=1.0 -> fast_into_gap == 1.0, dn[t+1]=log1p(0.5)/denom, dn[t+2]=0
    assert aux_len2[0, s2n_sl[0] + 2] == pytest.approx(np.log1p(1.0) / denom)
    assert aux_len2[0, s2n_sl[0] + 3] == pytest.approx(np.log1p(0.5) / denom)
    assert aux_len2[0, s2n_sl[0] + 4] == pytest.approx(0.0)
    assert aux_len2[0, s2n_sl[0] + 5] == pytest.approx(1.0)
    # Step 1: dn[t+1]=0.0, dn[t+2]=0.0, fast_into_gap == 0.0
    assert aux_len2[1, s2n_sl[0] + 3] == pytest.approx(0.0)
    assert aux_len2[1, s2n_sl[0] + 5] == pytest.approx(0.0)

    # Full-history Klein-4 parity check for panel_recency & foot_stance with new_len==4
    kept4_codes = np.array([_code("0010"), _code("0001"), l_c, d_c], dtype=np.int64)
    kept4_beats = np.array([0.5, 0.75, 1.5, 2.0], dtype=np.float64)
    kept4_times = kept4_beats * 0.5
    full_codes = np.concatenate([prefix_codes, kept4_codes])
    full_beats = np.concatenate([prefix_beats, kept4_beats])
    full_times = np.concatenate([prefix_times, kept4_times])
    aux_len4 = np.zeros((4, ds_on.aux_dim), dtype=np.float32)
    grid_drop_aug.refresh_dropped_aux_columns(
        aux_len4,
        kept4_codes,
        kept4_beats,
        kept4_times,
        ds_on,
        bound_prev_b=0.25,
        bound_next_b=0.5,
        octave_scale=1.0,
        mirror_mode=1,
        prefix_raw_codes=prefix_codes,
        prefix_beats=prefix_beats,
        prefix_times=prefix_times,
    )
    pr_exp = hold_state.mirror_panel_features(
        hold_state.compute_causal_panel_recency(full_codes, full_beats)[2:], 1
    )
    fs_exp = hold_state.mirror_foot_stance_features(
        hold_state.compute_causal_foot_stance(full_codes, full_beats, full_times)[2:],
        1,
    )
    pr_start = 2 + 1 + s2_const.N_PANELS
    np.testing.assert_allclose(
        aux_len4[:, pr_start : pr_start + s2_const.N_PANELS], pr_exp, atol=1e-6
    )
    fs_sl = ds_on.foot_stance_slice
    assert fs_sl is not None
    np.testing.assert_allclose(aux_len4[:, fs_sl[0] : fs_sl[1]], fs_exp, atol=1e-6)
    # Check sustain_to_next col+4 populated when new_len > 2
    assert aux_len4[0, s2n_sl[0] + 4] == pytest.approx(np.log1p(0.5) / denom)
    assert aux_len4[1, s2n_sl[0] + 4] == pytest.approx(np.log1p(0.5) / denom)
    assert aux_len4[2, s2n_sl[0] + 4] == pytest.approx(0.0)

    # mask_motif_after_drops: contiguous no-op, motif_sl=None, motif_sl+cand_feats
    aux_m = np.ones((4, ds_on.aux_dim), dtype=np.float32)
    cf = np.ones((4, 2, 3), dtype=np.float32)
    cv = np.ones((4, 2), dtype=bool)
    grid_drop_aug.mask_motif_after_drops(
        aux_m, np.array([1, 2, 3, 4]), ds_on, cand_feats=cf, cand_valid=cv
    )
    assert float(aux_m.min()) == 1.0
    assert bool(cv.all())

    aux_nm = np.ones((4, ds_off.aux_dim), dtype=np.float32)
    grid_drop_aug.mask_motif_after_drops(
        aux_nm, np.array([0, 2, 3, 5]), ds_off, cand_feats=None, cand_valid=None
    )
    assert float(aux_nm.min()) == 1.0

    m_sl = ds_on.motif_slice
    assert m_sl is not None
    grid_drop_aug.mask_motif_after_drops(
        aux_m, np.array([0, 2, 3, 5]), ds_on, cand_feats=cf, cand_valid=cv
    )
    # Positions 1 (0->2) and 3 (3->5) masked; positions 0 and 2 untouched
    assert float(aux_m[0, m_sl[0] : m_sl[1]].min()) == 1.0
    assert float(aux_m[1, m_sl[0] : m_sl[1]].max()) == 0.0
    assert float(aux_m[2, m_sl[0] : m_sl[1]].min()) == 1.0
    assert float(aux_m[3, m_sl[0] : m_sl[1]].max()) == 0.0
    assert bool(cv[0].all()) and not bool(cv[1].any())
    assert bool(cv[2].all()) and not bool(cv[3].any())
    assert float(cf[1].max()) == 0.0 and float(cf[3].max()) == 0.0


def test_sample_sequence_batch_grid_drop_all_branches() -> None:
    l_c, d_c, u_c, r_c, j_c = (
        _code("1000"),
        _code("0100"),
        _code("0010"),
        _code("0001"),
        _code("1001"),
    )
    codes = np.array(
        [l_c, d_c, u_c, r_c, l_c, d_c, j_c, u_c, r_c, l_c, d_c, u_c],
        dtype=np.int64,
    )
    n_steps = int(codes.shape[0])
    beats = np.arange(n_steps, dtype=np.float64) * 0.25
    times = beats * 0.5
    fake_aud = np.arange(400 * 4, dtype=np.float32).reshape(400, 4)

    ch = _make_chart(
        codes,
        beats=beats,
        times=times,
        bpm=120.0,
        hold_dur_targets=np.arange(n_steps, dtype=np.int64),
        roll_targets=np.ones((n_steps, 4), dtype=np.float32),
    )
    ch._song_audio_loader = lambda: fake_aud
    # Seed deterministic s2n cache so build_aux_features works without MERT model
    ch._sustain_to_next_cache = (
        2,
        np.full((n_steps, s2_const.SUSTAIN_TO_NEXT_DIM), 0.25, dtype=np.float32),
    )
    ch._mert_accent_cache = (
        2,
        np.full((n_steps, s2_const.MERT_ACCENT_DIM), 0.1, dtype=np.float32),
    )
    # Seed deterministic motif v3 candidate arrays (returned by autospecced method)
    cand_k = s2_const.DEFAULT_MOTIF_V3_TOP_K

    ds_cfg = s2_cfg.SelectionDatasetConfig(
        training_index_path="",
        audio_feature_type="mert",
        audio_radius=2,
        context_len=8,
        batch_size=4,
        mirror_augment=True,
        mirror_modes=(1,),
        tempo_octave_aug_prob=0.0,
        use_beat_phase=True,
        use_hold_state_input=True,
        use_panel_recency_input=True,
        use_difficulty_input=True,
        use_density_input=True,
        use_mert_accent_input=True,
        use_motif_input=True,
        motif_version=3,
        use_foot_stance_input=True,
        use_sustain_to_next_input=True,
        use_future_rhythm_lookahead=True,
    )
    c_dim = s2_cfg.effective_motif_v3_cand_dim(ds_cfg)
    c_slots = cand_k
    cf_raw = np.full((n_steps, c_slots, c_dim), 0.75, dtype=np.float32)
    ct_raw = np.full((n_steps, c_slots, 4), 1, dtype=np.int64)
    cv_raw = np.ones((n_steps, c_slots), dtype=bool)
    motif_idx_obj = motif_index.CausalMotifIndex(
        match_idx=np.full(n_steps, -1, dtype=np.int64),
        match_sim=np.zeros(n_steps, dtype=np.float32),
        match_beat_lag=np.zeros(n_steps, dtype=np.float32),
    )

    tp_entry = teacher_kd.TeacherChartDistribution(
        n_steps=n_steps,
        probs=np.full(
            (n_steps, s2_const.N_ARROW_CLASSES), 1.0 / 256.0, dtype=np.float16
        ),
    )
    t_bundle = teacher_kd.TeacherKdBundle(
        charts={(ch.song_key, ch.difficulty): tp_entry}
    )
    # Build real aux with jitter+drop+prefix
    ch_miss = _make_chart(codes, beats=beats, times=times, song_key="pack/miss")
    ch_miss._song_audio_loader = lambda: fake_aud
    ch_miss._sustain_to_next_cache = ch._sustain_to_next_cache
    ch_miss._mert_accent_cache = ch._mert_accent_cache

    with (
        mock.patch.object(
            s2_ds.SelectionChart,
            "get_motif_index",
            return_value=motif_idx_obj,
            autospec=True,
        ),
        mock.patch.object(
            s2_ds.SelectionChart,
            "get_motif_v3_candidates",
            return_value=(cf_raw, ct_raw, cv_raw),
            autospec=True,
        ),
    ):
        batch_t = sequence_batch.sample_sequence_batch(
            [ch, ch_miss],
            ds_cfg,
            np.random.default_rng(11),
            batch_size=4,
            include_step_audio=True,
            pool_step_mert=False,
            teacher_bundle=t_bundle,
            include_motif_v3=True,
            stage1_dt_jitter_sec=0.01,
            stage1_grid_drop_prob=0.999999,
            include_hold_dur_targets=True,
            include_roll_targets=True,
        )
    assert "step_audio" in batch_t
    assert "teacher_probs" in batch_t
    assert "hold_dur_targets" in batch_t
    assert "roll_targets" in batch_t
    assert "motif_cand_feats" in batch_t
    m_sl = ds_cfg.motif_slice
    assert m_sl is not None
    # Every row has drops (out_len < 8) and post-drop motif positions masked
    for row in range(4):
        vn = int(batch_t["valid_mask"][row].sum())
        assert 2 <= vn < 8
        assert not bool(batch_t["motif_cand_valid"][row, vn:].any())
        assert not bool(batch_t["motif_cand_valid"][row, 1].any())
        assert float(batch_t["aux"][row, 1, m_sl[0] : m_sl[1]].max()) == 0.0
        assert float(batch_t["step_audio"][row, vn:].max()) == 0.0
        assert int(batch_t["hold_dur_targets"][row, vn:].max()) == -100
        assert float(batch_t["roll_targets"][row, vn:].max()) == 0.0

    # Also test phase3_bundle + octave_scale != 1.0 (jitter + drop + hold_dur invalidated + s2n refreshed)
    p3_entry = types.SimpleNamespace(
        top_k_indices=np.zeros((n_steps, 2), dtype=np.uint8),
        top_k_probs=np.full((n_steps, 2), 0.5, dtype=np.float16),
        jsd=np.full(n_steps, 0.1, dtype=np.float16),
        entropy=np.full(n_steps, 0.5, dtype=np.float16),
    )
    p3_bundle = types.SimpleNamespace(
        top_k=2,
        get=lambda key, diff: (
            p3_entry if key == ch.song_key and diff == ch.difficulty else None
        ),
    )
    with (
        mock.patch.object(
            s2_ds.SelectionChart,
            "get_motif_index",
            return_value=motif_idx_obj,
            autospec=True,
        ),
        mock.patch.object(
            s2_ds.SelectionChart,
            "get_motif_v3_candidates",
            return_value=(cf_raw, ct_raw, cv_raw),
            autospec=True,
        ),
    ):
        batch_p3 = sequence_batch.sample_sequence_batch(
            [ch, ch_miss],
            ds_cfg,
            np.random.default_rng(5),
            batch_size=3,
            include_step_audio=False,
            phase3_bundle=p3_bundle,
            include_motif_v3=True,
            stage1_dt_jitter_sec=0.0,
            stage1_grid_drop_prob=0.999999,
            include_hold_dur_targets=True,
            include_roll_targets=True,
        )
    assert "teacher_top_k_indices" in batch_p3
    assert (
        int(
            batch_p3["teacher_top_k_indices"][
                0, int(batch_p3["valid_mask"][0].sum()) :
            ].max()
        )
        == 0
    )

    # Octave scale = 0.5 + jitter + grid_drop (teacher_bundle=None, phase3_bundle=None)
    ds_oct = s2_cfg.SelectionDatasetConfig(
        training_index_path="",
        audio_feature_type="none",
        context_len=8,
        batch_size=2,
        mirror_augment=False,
        tempo_octave_aug_prob=1.0,
        tempo_octave_half_min_bpm=80.0,
        tempo_octave_double_max_bpm=60.0,
        use_beat_phase=True,
        use_hold_state_input=True,
        use_panel_recency_input=True,
        use_difficulty_input=True,
        use_density_input=True,
        use_foot_stance_input=True,
        use_sustain_to_next_input=True,
        use_future_rhythm_lookahead=True,
    )
    ch_oct = _make_chart(
        codes,
        beats=beats,
        times=times,
        bpm=160.0,
        hold_dur_targets=np.ones(n_steps, dtype=np.int64),
    )
    ch_oct._sustain_to_next_cache = ch._sustain_to_next_cache
    batch_oct = sequence_batch.sample_sequence_batch(
        [ch_oct],
        ds_oct,
        np.random.default_rng(9),
        batch_size=2,
        include_step_audio=False,
        stage1_dt_jitter_sec=0.01,
        stage1_grid_drop_prob=0.999999,
        include_hold_dur_targets=True,
    )
    # Octave-scaled hold_dur_targets must be -100 everywhere; dt_prev/dt_next stay finite & >= 0
    assert int(batch_oct["hold_dur_targets"].max()) == -100
    assert np.all(batch_oct["aux"][..., :2] >= 0.0)
    # Verify exact dt_prev/dt_next consistency at adjacent valid positions (P1 #3)
    for row in range(2):
        vn = int(batch_oct["valid_mask"][row].sum())
        np.testing.assert_allclose(
            batch_oct["aux"][row, 1:vn, 0],
            batch_oct["aux"][row, : vn - 1, 1],
            atol=1e-6,
        )

    # Also verify non-jittered start>0 exact panel_recency & foot_stance preservation (P1 #2)
    ch_no_drop = _make_chart(codes, beats=beats, times=times, bpm=120.0)
    ch_no_drop._sustain_to_next_cache = ch._sustain_to_next_cache
    ds_nd = s2_cfg.SelectionDatasetConfig(
        training_index_path="",
        audio_feature_type="none",
        context_len=8,
        batch_size=1,
        mirror_augment=False,
        use_beat_phase=True,
        use_hold_state_input=True,
        use_panel_recency_input=True,
        use_foot_stance_input=True,
    )
    full_aux = aux_features.build_aux_features(ch_no_drop, ds_nd, mirror_mode=0)
    # Force start=2 via rng stub that picks chart 0, start 2
    b_start = sequence_batch.sample_sequence_batch(
        [ch_no_drop],
        ds_nd,
        np.random.default_rng(1),
        batch_size=4,
        include_step_audio=False,
        stage1_grid_drop_prob=0.999999,
    )
    for row in range(4):
        vn = int(b_start["valid_mask"][row].sum())
        assert vn >= 2
        if b_start["prev_tokens"][row, 0] != s2_const.START_TOKEN_ID:
            # First step of a start>0 window must match exact full-chart foot_stance!
            fs_sl2 = ds_nd.foot_stance_slice
            assert fs_sl2 is not None
            # Find matching start index in codes via first two non-dropped boundaries
            found_match = any(
                np.allclose(
                    b_start["aux"][row, 0, fs_sl2[0] : fs_sl2[1]],
                    full_aux[s_i, fs_sl2[0] : fs_sl2[1]],
                    atol=1e-6,
                )
                for s_i in range(1, n_steps - 7)
            )
            assert found_match


def test_loss_tail_and_step_wire_jump_context_weights() -> None:
    j_c = _code("1001")
    l_c = _code("1000")
    targets = torch.tensor([[j_c, l_c]], dtype=torch.long)
    aux = torch.tensor([[[1.0, 0.25, 0.0], [0.25, 0.25, 0.5]]], dtype=torch.float32)
    logits = torch.zeros((1, 2, s2_const.N_ARROW_CLASSES), dtype=torch.float32)

    base_l, _ = trainers_loss_tail.compute_loss_tail(
        logits,
        targets,
        future_logits=None,
        future_targets_t=None,
        horizon_weights=None,
        vq_loss=None,
        label_smoothing=0.0,
        polyloss_eps=0.0,
        logit_bias_t=None,
        panel_aux_w=0.0,
        note_kind_aux_w=0.0,
        note_kind_class_weights=None,
        kd_w=0.0,
        teacher_probs_t=None,
        kd_temperature=1.0,
    )
    w_l, _ = trainers_loss_tail.compute_loss_tail(
        logits,
        targets,
        future_logits=None,
        future_targets_t=None,
        horizon_weights=None,
        vq_loss=None,
        label_smoothing=0.0,
        polyloss_eps=0.0,
        logit_bias_t=None,
        panel_aux_w=0.0,
        note_kind_aux_w=0.0,
        note_kind_class_weights=None,
        kd_w=0.0,
        teacher_probs_t=None,
        kd_temperature=1.0,
        aux_t=aux,
        stream_entry_jump_weight=2.0,
        downbeat_jump_weight=1.5,
    )
    assert float(w_l.item()) > float(base_l.item())

    # Fused R-Drop path
    logits_cat = torch.cat([logits, logits], dim=0)
    targets_cat = torch.cat([targets, targets], dim=0)
    aux_cat = torch.cat([aux, aux], dim=0)
    rf_base, _ = trainers_loss_tail.compute_fused_rdrop_loss_tail(
        logits_cat,
        targets_cat,
        targets,
        None,
        0.5,
        future_logits=None,
        future_targets_t=None,
        horizon_weights=None,
        vq_loss=None,
        label_smoothing=0.0,
        polyloss_eps=0.0,
        logit_bias_t=None,
        panel_aux_w=0.0,
        note_kind_aux_w=0.0,
        note_kind_class_weights=None,
        kd_w=0.0,
        teacher_probs_t=None,
        kd_temperature=1.0,
    )
    rf_w, _ = trainers_loss_tail.compute_fused_rdrop_loss_tail(
        logits_cat,
        targets_cat,
        targets,
        None,
        0.5,
        future_logits=None,
        future_targets_t=None,
        horizon_weights=None,
        vq_loss=None,
        label_smoothing=0.0,
        polyloss_eps=0.0,
        logit_bias_t=None,
        panel_aux_w=0.0,
        note_kind_aux_w=0.0,
        note_kind_class_weights=None,
        kd_w=0.0,
        teacher_probs_t=None,
        kd_temperature=1.0,
        aux_t=aux_cat,
        stream_entry_jump_weight=2.0,
        downbeat_jump_weight=1.5,
    )
    assert float(rf_w.item()) > float(rf_base.item())

    # DDCL shape slicing: 1D (B,) and 2D (B, K) targets against (B, T, F) aux
    aux_ddcl = torch.tensor(
        [[[0.25, 0.25, 0.5], [1.0, 0.25, 0.0], [1.0, 0.25, 0.0]]], dtype=torch.float32
    )
    assert trainers_step._slice_aux_for_targets(
        aux_ddcl, torch.tensor([j_c]), is_ddcl=True
    ).shape == (1, 3)
    assert trainers_step._slice_aux_for_targets(
        aux_ddcl, torch.tensor([[j_c, l_c]]), is_ddcl=True
    ).shape == (1, 2, 3)

    # End-to-end trainers_step.compute_batch_losses for both rdrop=0 and rdrop>0
    class _Dummy(nn.Module):
        def forward(self, prev, aux_in, **kwargs):
            del aux_in, kwargs
            bsz, seq_len = prev.shape
            return {
                "logits": torch.zeros(
                    (bsz, seq_len, s2_const.N_ARROW_CLASSES), dtype=torch.float32
                )
            }

    prev = torch.tensor([[s2_const.START_TOKEN_ID, j_c]], dtype=torch.long)
    mc = s2_cfg.SelectionModelConfig(model_type="ddc_lstm")
    for rdw in (0.0, 0.5):
        rc = s2_cfg.SelectionRunConfig(
            rdrop_kl_weight=rdw,
            fuse_rdrop_batch=True,
            stream_entry_jump_weight=2.0,
            downbeat_jump_weight=1.5,
        )
        loss_val, _ = trainers_step.compute_batch_losses(
            _Dummy(),
            is_ddcl=False,
            is_itgpt=False,
            prev_t=prev,
            aux_t=aux,
            step_aux_t=aux,
            targets_t=targets,
            ddcl_kwargs={},
            valid_t=None,
            aud_t=None,
            teacher_probs_t=None,
            motif_cand_kwargs={},
            future_targets_t=None,
            logit_bias_t=None,
            mc_cfg=mc,
            run_cfg=rc,
            global_step=1,
            total_opt_steps=10,
            loss_tail_fn=trainers_loss_tail.compute_loss_tail,
            rdrop_tail_fn=trainers_loss_tail.compute_rdrop_tail,
            rdrop_w=rdw,
            k4_mirror=None,
            rdrop_rng=np.random.default_rng(0),
            use_beat_phase=True,
        )
        assert float(loss_val.item()) > float(np.log(s2_const.N_ARROW_CLASSES))


def test_train_selection_prewarms_jump_context_lut(tmp_path: pathlib.Path) -> None:
    losses_jump_ctx._IS_JUMP_DEVICE_CACHE.clear()
    codes = np.array([1, 4, 16, 64, 1, 4, 16, 64], dtype=np.int64)
    ch = _make_chart(codes)
    exp = s2_cfg.SelectionExperimentConfig(
        dataset=s2_cfg.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=s2_const.AUDIO_TYPE_NONE,
            batch_size=2,
            context_len=4,
            mirror_augment=False,
        ),
        model=s2_cfg.SelectionModelConfig(
            model_type=s2_const.MODEL_TYPE_DDC,
            lstm_units=8,
            lstm_layers=1,
        ),
        run=s2_cfg.SelectionRunConfig(
            epoch=1,
            steps_per_epoch=1,
            eval_every_epochs=1,
            mixed_precision=False,
            use_ema=False,
            stream_entry_jump_weight=0.75,
            model_output_dir=str(tmp_path / "run_jctx"),
        ),
    )
    with mock.patch.object(
        s2_ds,
        "load_selection_split",
        side_effect=[[ch], []],
        autospec=True,
    ):
        summary = trainers.train_selection(exp, device="cpu", precision="fp32")
    assert summary["epochs_completed"] == 1
    assert "cpu" in losses_jump_ctx._IS_JUMP_DEVICE_CACHE


def test_p3_canary_config_loads_cleanly() -> None:
    cfg_path = pathlib.Path(
        "configs/stage2/k4_deltanet_muq_512d12l_hdur_p3_s1grid_streamjmp_multigenre_l4.json"
    )
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    exp = s2_cfg.SelectionExperimentConfig.from_dict(raw)
    assert exp.run.train_ss_prob == pytest.approx(0.18)
    assert exp.run.jump_phrase_ss_boost == pytest.approx(0.25)
    assert exp.run.stage1_dt_jitter_sec == pytest.approx(0.015)
    assert exp.run.stage1_grid_drop_prob == pytest.approx(0.04)
    assert exp.run.stream_entry_jump_weight == pytest.approx(0.75)
    assert exp.run.downbeat_jump_weight == pytest.approx(0.5)


def test_remaining_config_setup_and_trainer_branches(tmp_path: pathlib.Path) -> None:
    # config.py: note_kind_class_weights length and positivity checks
    with pytest.raises(ValueError, match="length"):
        s2_cfg.SelectionRunConfig(note_kind_class_weights=(1.0, 1.0))
    with pytest.raises(ValueError, match="> 0"):
        s2_cfg.SelectionRunConfig(note_kind_class_weights=(1.0, 0.0, 1.0, 1.0, 1.0))

    # trainers_setup.load_init_weights: partial load (extra + shape mismatch) & empty match
    exp_a = s2_cfg.SelectionExperimentConfig(
        dataset=s2_cfg.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=s2_const.AUDIO_TYPE_NONE,
            batch_size=2,
            context_len=4,
            mirror_augment=False,
        ),
        model=s2_cfg.SelectionModelConfig(
            model_type=s2_const.MODEL_TYPE_DDC,
            lstm_units=8,
            lstm_layers=2,
        ),
        run=s2_cfg.SelectionRunConfig(
            epoch=1,
            steps_per_epoch=1,
            eval_every_epochs=1,
            mixed_precision=False,
            use_ema=True,
            model_output_dir=str(tmp_path / "run_ema"),
        ),
    )
    model_a = models.build_selection_model(exp_a)
    ckpt_a = tmp_path / "init_a.pt"
    models.save_selection_checkpoint(model_a, exp_a, ckpt_a)

    # Partial load: fewer layers (extra keys) + wider hidden (shape mismatch) + compatible tok emb
    exp_b = s2_cfg.SelectionExperimentConfig(
        dataset=exp_a.dataset,
        model=s2_cfg.SelectionModelConfig(
            model_type=s2_const.MODEL_TYPE_DDC,
            lstm_units=12,
            lstm_layers=1,
        ),
        run=s2_cfg.SelectionRunConfig(
            epoch=1,
            steps_per_epoch=1,
            eval_every_epochs=1,
            mixed_precision=False,
            use_ema=True,
            init_weights_path=str(ckpt_a),
            model_output_dir=str(tmp_path / "run_b"),
        ),
    )
    model_b = models.build_selection_model(exp_b)
    trainers_setup.load_init_weights(model_b, str(ckpt_a))

    # Incompatible checkpoint (no matching keys) raises ValueError
    exp_c = s2_cfg.SelectionExperimentConfig(
        dataset=exp_a.dataset,
        model=s2_cfg.SelectionModelConfig(
            model_type=s2_const.MODEL_TYPE_K4_ITGPT,
            d_model=16,
            n_heads=2,
            n_audio_layers=0,
            n_pre_cross_layers=1,
            n_cross_layers=0,
            n_post_cross_layers=1,
        ),
        run=exp_a.run,
    )
    model_c = models.build_selection_model(exp_c)
    with pytest.raises(ValueError, match="No compatible tensors"):
        trainers_setup.load_init_weights(model_c, str(ckpt_a))

    # trainers.py: init_weights_path call + EMA resume + 4D motif_cand_feats dropout + ddcl no past_audio
    codes = np.array([1, 4, 16, 64, 1, 4, 16, 64], dtype=np.int64)
    ch = _make_chart(codes)
    with mock.patch.object(
        s2_ds, "load_selection_split", side_effect=[[ch], []], autospec=True
    ):
        trainers.train_selection(exp_b, device="cpu", precision="fp32")

    exp_b_res = s2_cfg.SelectionExperimentConfig(
        dataset=exp_b.dataset,
        model=exp_b.model,
        run=s2_cfg.SelectionRunConfig(
            epoch=2,
            steps_per_epoch=1,
            eval_every_epochs=1,
            mixed_precision=False,
            use_ema=True,
            resume=True,
            model_output_dir=str(tmp_path / "run_b"),
        ),
    )
    with mock.patch.object(
        s2_ds, "load_selection_split", side_effect=[[ch], []], autospec=True
    ):
        s_res = trainers.train_selection(exp_b_res, device="cpu", precision="fp32")
    assert s_res["epochs_completed"] == 2

    # 4D motif_cand_feats dropout on real train_selection run using seeded cache
    ds_m3 = s2_cfg.SelectionDatasetConfig(
        training_index_path="idx.json",
        audio_feature_type=s2_const.AUDIO_TYPE_NONE,
        batch_size=2,
        context_len=4,
        mirror_augment=False,
        use_motif_input=True,
        motif_version=3,
        motif_dropout_prob=0.5,
    )
    c_dim = s2_cfg.effective_motif_v3_cand_dim(ds_m3)
    c_k = s2_const.DEFAULT_MOTIF_V3_TOP_K
    ch_m3 = _make_chart(codes)
    m_idx = motif_index.CausalMotifIndex(
        match_idx=np.full(8, -1, dtype=np.int64),
        match_sim=np.zeros(8, dtype=np.float32),
        match_beat_lag=np.zeros(8, dtype=np.float32),
    )
    exp_m3 = s2_cfg.SelectionExperimentConfig(
        dataset=ds_m3,
        model=s2_cfg.SelectionModelConfig(
            model_type=s2_const.MODEL_TYPE_K4_ITGPT,
            d_model=16,
            n_heads=2,
            n_audio_layers=0,
            n_pre_cross_layers=1,
            n_cross_layers=0,
            n_post_cross_layers=1,
        ),
        run=s2_cfg.SelectionRunConfig(
            epoch=1,
            steps_per_epoch=1,
            eval_every_epochs=1,
            mixed_precision=False,
            use_ema=False,
            model_output_dir=str(tmp_path / "run_m3"),
        ),
    )
    with (
        mock.patch.object(
            s2_ds, "load_selection_split", side_effect=[[ch_m3], []], autospec=True
        ),
        mock.patch.object(
            s2_ds.SelectionChart,
            "get_motif_index",
            return_value=m_idx,
            autospec=True,
        ),
        mock.patch.object(
            s2_ds.SelectionChart,
            "get_motif_v3_candidates",
            return_value=(
                np.ones((8, c_k, c_dim), dtype=np.float32),
                np.zeros((8, c_k, 4), dtype=np.int64),
                np.ones((8, c_k), dtype=bool),
            ),
            autospec=True,
        ),
    ):
        s_m3 = trainers.train_selection(exp_m3, device="cpu", precision="fp32")
    assert s_m3["epochs_completed"] == 1

    # DDCL with audio_feature_type="none" (covers past_audio absent branch)
    exp_ddcl = s2_cfg.SelectionExperimentConfig(
        dataset=exp_a.dataset,
        model=s2_cfg.SelectionModelConfig(
            model_type=s2_const.MODEL_TYPE_DDCL,
            lstm_units=8,
            lstm_layers=1,
        ),
        run=s2_cfg.SelectionRunConfig(
            epoch=1,
            steps_per_epoch=1,
            eval_every_epochs=1,
            mixed_precision=False,
            use_ema=False,
            model_output_dir=str(tmp_path / "run_ddcl"),
        ),
    )
    with mock.patch.object(
        s2_ds, "load_selection_split", side_effect=[[ch], []], autospec=True
    ):
        s_d = trainers.train_selection(exp_ddcl, device="cpu", precision="fp32")
    assert s_d["epochs_completed"] == 1
