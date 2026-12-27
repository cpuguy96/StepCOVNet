from __future__ import annotations

import types
from unittest import mock

import numpy as np
import pytest
import torch
from torch import nn

from stepcovnet import beat_tracking, generator
from stepcovnet.e2e_eval import types as e2e_types
from stepcovnet.e2e_eval.sweeps import superbatch_sweep
from stepcovnet.generator import arrow_models, pack_decode_solo, selection_audio
from stepcovnet.stage2 import config as selection_config
from stepcovnet.stage2 import constants, datasets, hold_state
from stepcovnet.stage2.evaluation import (
    ensemble_generate_single,
    hold_lookahead_state,
    sampling,
    sampling_batch,
    sampling_batch_scoring,
    sampling_batch_state,
)


def _code(pattern: str) -> int:
    digits = np.array(
        [int(ch) for ch in pattern], dtype=constants.ARROW_TO_DIGITS.dtype
    )
    idx = np.flatnonzero(np.all(digits == constants.ARROW_TO_DIGITS, axis=-1))
    assert idx.size == 1
    return int(idx[0])


def _make_chart(times: list[float]) -> datasets.SelectionChart:
    t_arr = np.asarray(times, dtype=np.float64)
    b_arr = np.arange(len(times), dtype=np.float64) * 0.25
    n = len(times)
    return datasets.SelectionChart(
        song_key="pack/test_song",
        difficulty="challenge",
        meter=10,
        bpm=150.0,
        density=4.0,
        times_sec=t_arr,
        beats=b_arr,
        arrow_codes=np.zeros((n,), dtype=np.int64),
        delta_beat_prev=np.full((n,), 0.25, dtype=np.float32),
        delta_beat_next=np.full((n,), 0.25, dtype=np.float32),
        beat_phase=(b_arr % 1.0).astype(np.float32),
        hold_states=np.zeros((n, 4), dtype=np.float32),
        audio_path="song.ogg",
    )


def test_score_step_logits_batched_per_row_fast_transition_exact_parity() -> None:
    l_code = _code("1000")
    j_lr = _code("1001")
    r_code = _code("0001")
    # dt = 0.12s (inside both 140ms and 180ms) and dt = 0.16s (inside 180ms, outside 140ms)
    ch_fast = _make_chart([0.0, 0.12, 0.24])
    ch_mid = _make_chart([0.0, 0.16, 0.32])
    ref_charts = [ch_fast, ch_fast, ch_fast, ch_mid]
    b_cnt = len(ref_charts)
    raw = np.linspace(-0.5, 0.5, constants.N_ARROW_CLASSES, dtype=np.float32)
    raw_logits = np.broadcast_to(
        raw[None, :], (b_cnt, constants.N_ARROW_CLASSES)
    ).copy()

    row_indices = np.arange(b_cnt, dtype=np.int64)
    generated_lists = [[l_code], [l_code], [j_lr], [l_code]]
    holding_mat = np.zeros((b_cnt, 4), dtype=np.float32)
    is_last = np.zeros((b_cnt,), dtype=bool)
    foot_states = [
        hold_state.update_foot_stance_state(
            hold_state.FootStanceState(), generated_lists[b][0], 0.0, 0.0
        )
        for b in range(b_cnt)
    ]
    legal_np = np.ones((b_cnt, constants.N_ARROW_CLASSES), dtype=bool)
    tracker = sampling_batch_state.BatchStepTracker(b_cnt)

    row_fj = np.array([0.0, 1.5, 0.0, 1.2], dtype=np.float64)
    row_fjo = np.array([0.0, 0.0, 2.0, 0.0], dtype=np.float64)
    row_max_dt = np.array([0.18, 0.14, 0.18, 0.14], dtype=np.float64)

    # Outer guard is 0.0 — per-row arrays must still activate rows 1, 2, 3 while leaving row 0 untouched.
    with sampling.fast_transition_guard_scope(
        fast_jack_penalty=0.0, fast_jump_overlap_penalty=0.0, max_dt_sec=0.18
    ):
        batched = sampling_batch_scoring.score_step_logits_batched(
            raw_logits,
            row_indices=row_indices,
            ref_charts=ref_charts,
            t=1,
            rate_ctrls=[None] * b_cnt,
            generated_lists=generated_lists,
            holding_mat=holding_mat,
            is_last_arr=is_last,
            foot_states=foot_states,
            legal_np=legal_np,
            crossed_full_np=None,
            hold_start_bias=np.zeros((b_cnt,), dtype=np.float64),
            enforce_validity=False,
            repetition_penalty_base=np.ones((b_cnt,), dtype=np.float64),
            hold_chain_penalty=np.zeros((b_cnt,), dtype=np.float64),
            crossover_penalty=np.zeros((b_cnt,), dtype=np.float64),
            doublestep_penalty=np.zeros((b_cnt,), dtype=np.float64),
            s1_hold_prior_alpha=np.zeros((b_cnt,), dtype=np.float64),
            s1_hold_prior_center=np.full((b_cnt,), 0.5, dtype=np.float64),
            s1_hold_prior_jump_guard=["none"] * b_cnt,
            s1_hold_end_alpha=np.zeros((b_cnt,), dtype=np.float64),
            s1_hold_end_center=np.full((b_cnt,), 0.5, dtype=np.float64),
            tracker=tracker,
            fast_jack_penalty=row_fj,
            fast_jump_overlap_penalty=row_fjo,
            fast_jack_max_dt_sec=row_max_dt,
        )

    for i in range(b_cnt):
        with sampling.fast_transition_guard_scope(
            fast_jack_penalty=float(row_fj[i]),
            fast_jump_overlap_penalty=float(row_fjo[i]),
            max_dt_sec=float(row_max_dt[i]),
        ):
            ref_i = sampling.score_step_logits(
                raw_logits[i].copy(),
                generated=generated_lists[i],
                holding=holding_mat[i],
                is_last_step=False,
                foot_state=foot_states[i],
                beats=ref_charts[i].beats,
                t_idx=1,
                hold_start_bias=0.0,
                enforce_validity=False,
                repetition_penalty_base=1.0,
                hold_chain_penalty=0.0,
                crossover_penalty=0.0,
                doublestep_penalty=0.0,
                times_sec=ref_charts[i].times_sec,
            )
        np.testing.assert_allclose(batched[i], ref_i, atol=1e-6)

    # Row 0 (fj=0, fjo=0) had no penalty on l_code; Row 1 (fj=1.5 @ dt=0.12<=0.14) penalized l_code by 1.5.
    assert batched[0, l_code] - batched[1, l_code] == pytest.approx(1.5, abs=1e-5)
    # Row 2 (fjo=2.0 after jump LR) shifts overlapping R down by 2.0 relative to disjoint D.
    d_code = _code("0100")
    assert (batched[2, d_code] - raw[d_code]) - (
        batched[2, r_code] - raw[r_code]
    ) == pytest.approx(2.0, abs=1e-5)
    # Row 3 (fj=1.2, max_dt=0.14 @ dt=0.16 > 0.14) had no jack penalty.
    assert batched[3, l_code] == pytest.approx(batched[0, l_code], abs=1e-5)

    # Fallback when fast_jack_penalty=None & fast_jump_overlap_penalty=None inherits active scope.
    with sampling.fast_transition_guard_scope(
        fast_jack_penalty=1.5, fast_jump_overlap_penalty=0.0, max_dt_sec=0.14
    ):
        inherited = sampling_batch_scoring.score_step_logits_batched(
            raw_logits[:1],
            row_indices=np.array([0], dtype=np.int64),
            ref_charts=ref_charts[:1],
            t=1,
            rate_ctrls=[None],
            generated_lists=[[l_code]],
            holding_mat=holding_mat[:1],
            is_last_arr=is_last[:1],
            foot_states=foot_states[:1],
            legal_np=legal_np[:1],
            crossed_full_np=None,
            hold_start_bias=np.zeros((1,), dtype=np.float64),
            enforce_validity=False,
            repetition_penalty_base=np.ones((1,), dtype=np.float64),
            hold_chain_penalty=np.zeros((1,), dtype=np.float64),
            crossover_penalty=np.zeros((1,), dtype=np.float64),
            doublestep_penalty=np.zeros((1,), dtype=np.float64),
            s1_hold_prior_alpha=np.zeros((1,), dtype=np.float64),
            s1_hold_prior_center=np.full((1,), 0.5, dtype=np.float64),
            s1_hold_prior_jump_guard=["none"],
            s1_hold_end_alpha=np.zeros((1,), dtype=np.float64),
            s1_hold_end_center=np.full((1,), 0.5, dtype=np.float64),
            tracker=sampling_batch_state.BatchStepTracker(1),
        )
    np.testing.assert_allclose(inherited[0], batched[1], atol=1e-6)


def test_sampling_batch_and_sibling_consumers_forward_per_row_ft_penalties() -> None:
    l_code = _code("1000")
    r_code = _code("0001")
    ch = _make_chart([0.0, 0.10, 0.20])
    prep = types.SimpleNamespace(
        real_b_cnt=2,
        ref_charts=[ch, ch],
        generated_codes_pad=np.zeros((2, 3), dtype=np.int64),
        consec_du_pad=np.zeros((2, 4), dtype=np.int64),
    )
    ens_logits = np.full((2, constants.N_ARROW_CLASSES), -10.0, dtype=np.float32)
    # l_code leads r_code by +1.0 -> row 0 (fj=0.0) picks l_code; row 1 (fj=3.0) switches to r_code!
    ens_logits[:, l_code] = 2.0
    ens_logits[:, r_code] = 1.0
    gen_lists = [[l_code], [l_code]]
    foot_states = [
        hold_state.update_foot_stance_state(
            hold_state.FootStanceState(), l_code, 0.0, 0.0
        ),
        hold_state.update_foot_stance_state(
            hold_state.FootStanceState(), l_code, 0.0, 0.0
        ),
    ]
    with sampling.fast_transition_guard_scope(
        fast_jack_penalty=0.5, fast_jump_overlap_penalty=0.5, max_dt_sec=0.14
    ):
        sampling_batch.sample_step_and_advance_state_batched(
            prep,
            1,
            ens_logits_np=ens_logits,
            active_mask=np.array([True, True]),
            is_last_arr=np.array([False, False]),
            rngs=[np.random.default_rng(0), np.random.default_rng(0)],
            rate_ctrls=[None, None],
            generated_lists=gen_lists,
            prev_tok_np=np.array([[l_code], [l_code]], dtype=np.int64),
            consec_du_hists=[[0], [0]],
            holding_mat=np.zeros((2, 4), dtype=np.float32),
            last_active_mat=np.zeros((2, 4), dtype=np.float64),
            has_active_mat=np.zeros((2, 4), dtype=bool),
            foot_states=foot_states,
            legal_np=np.ones((2, constants.N_ARROW_CLASSES), dtype=bool),
            crossed_full_np=np.zeros((2, constants.N_ARROW_CLASSES), dtype=np.float32),
            greedy=True,
            temperature=1.0,
            top_p=1.0,
            kind_preserving_top_p=False,
            hold_start_bias=0.0,
            enforce_validity=False,
            repetition_penalty_base=1.0,
            hold_chain_penalty=0.0,
            crossover_penalty=0.0,
            doublestep_penalty=0.0,
            row_decoding=[
                {"fast_jack_penalty": 0.0, "fast_jump_overlap_penalty": 0.0},
                {"fast_jack_penalty": 3.0, "fast_jump_overlap_penalty": 0.0},
            ],
        )
    assert gen_lists[0][-1] == l_code
    assert gen_lists[1][-1] == r_code

    # hold_lookahead_state helper + _compute_chart_step_scored_logits
    assert hold_lookahead_state.beam_row_fast_transition_overrides(None) == (None, None)
    assert hold_lookahead_state.beam_row_fast_transition_overrides({}) == (None, None)
    assert hold_lookahead_state.beam_row_fast_transition_overrides(
        {"fast_jack_penalty": 1.25, "fast_jump_overlap_penalty": 2.5}
    ) == (1.25, 2.5)
    with sampling.fast_transition_guard_scope(
        fast_jack_penalty=0.0, fast_jump_overlap_penalty=0.0, max_dt_sec=0.14
    ):
        lv_beam, _ = hold_lookahead_state._compute_chart_step_scored_logits(
            ens_logits[0].copy(),
            chart=ch,
            t_idx=1,
            n_steps=3,
            generated=[l_code],
            holding=np.zeros((4,), dtype=np.float32),
            foot_state=foot_states[0],
            rate_ctrl=None,
            hold_start_bias=0.0,
            enforce_validity=False,
            repetition_penalty_base=1.0,
            hold_chain_penalty=0.0,
            crossover_penalty=0.0,
            doublestep_penalty=0.0,
            s1_hold_prior_alpha=0.0,
            s1_hold_prior_center=0.5,
            s1_hold_prior_jump_guard="none",
            s1_hold_end_alpha=0.0,
            s1_hold_end_center=0.5,
            s1_jump_prior_alpha=0.0,
            s1_jump_prior_center=0.5,
            streak_penalty=0.0,
            fast_jack_penalty=2.5,
            fast_jump_overlap_penalty=0.75,
            precomputed_legal_mask=None,
            precomputed_crossed_mask=None,
        )
    assert lv_beam[l_code] == pytest.approx(2.0 - 2.5, abs=1e-5)

    # pack_decode_solo fallback enters fast_jack_penalty / fast_jump_overlap_penalty
    class _StubArrow(nn.Module):
        def forward(self, x):
            return x

    exp = selection_config.SelectionExperimentConfig(
        dataset=selection_config.SelectionDatasetConfig(
            training_index_path="dummy.json", audio_feature_type="none"
        ),
        model=selection_config.SelectionModelConfig(),
        run=selection_config.SelectionRunConfig(),
    )
    wrap = arrow_models.SelectionArrowModelWrapper(model=_StubArrow(), experiment=exp)
    loaded = selection_audio.PreloadedSelectionAudio(
        sel_pair=(wrap.model, wrap.experiment),
        sel_ens=None,
        song_audio=None,
        song_audio_map={},
    )
    grid = beat_tracking.BeatGrid(
        beat_times=np.array([0.0, 0.5, 1.0], dtype=np.float64),
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker="oracle",
    )
    seen_solo_ft: list[tuple[float, float, float]] = []

    def _fake_solo(*args, **_kw):
        ft = sampling.get_active_fast_transition_guard()
        seen_solo_ft.append(
            (ft.fast_jack_penalty, ft.fast_jump_overlap_penalty, ft.max_dt_sec)
        )
        return [np.array([l_code, r_code], dtype=np.int64) for _ in args[1]]

    with (
        sampling.fast_transition_guard_scope(
            fast_jack_penalty=0.2, fast_jump_overlap_penalty=0.3, max_dt_sec=0.18
        ),
        mock.patch.object(
            pack_decode_solo.selection_eval,
            "generate_charts_autoregressive_batched",
            side_effect=_fake_solo,
            autospec=True,
        ),
    ):
        generator.decode_pack_arrows_for_onsets(
            [(np.array([0.5, 1.0], dtype=np.float64), "Challenge", 10, 0.5)],
            arrow_model=wrap,
            audio_path="song.ogg",
            bpm=120,
            beat_grid=grid,
            preloaded_audio=loaded,
            per_chart_decoding=[
                {"fast_jack_penalty": 1.1, "fast_jump_overlap_penalty": 1.7}
            ],
            compile_selection_step=False,
            selection_greedy=True,
            seed=42,
        )
    assert seen_solo_ft == [(1.1, 1.7, pytest.approx(0.18))]

    # ensemble_generate_single fallback enters fast_jack_penalty / fast_jump_overlap_penalty
    seen_ens_ft: list[tuple[float, float, float]] = []

    def _fake_single(*_a, **_kw):
        ft = sampling.get_active_fast_transition_guard()
        seen_ens_ft.append(
            (ft.fast_jack_penalty, ft.fast_jump_overlap_penalty, ft.max_dt_sec)
        )
        return np.array([l_code, r_code], dtype=np.int64)

    fake_prep = types.SimpleNamespace(
        real_nonempty=[0],
        real_n_total=1,
        chart_variants_per_chart=[[ch]],
        results=[None],
        resolved_seeds=[42],
        ref_charts=[ch],
    )
    with (
        sampling.fast_transition_guard_scope(
            fast_jack_penalty=0.2, fast_jump_overlap_penalty=0.3, max_dt_sec=0.16
        ),
        mock.patch.object(
            ensemble_generate_single,
            "generate_chart_ensemble_autoregressive",
            side_effect=_fake_single,
            autospec=True,
        ),
    ):
        ensemble_generate_single.run_serial_fallback(
            fake_prep,
            loaded_models=[],
            weights=[1.0],
            blend_mode="probs",
            device=torch.device("cpu"),
            greedy=True,
            temperature=1.0,
            top_p=1.0,
            kind_preserving_top_p=False,
            hold_start_bias=0.0,
            enforce_validity=False,
            repetition_penalty_base=1.0,
            hold_chain_penalty=0.0,
            streak_penalty=0.0,
            crossover_penalty=0.0,
            cd_default=0.0,
            doublestep_penalty=0.0,
            extreme_twist_penalty=0.0,
            s1_hold_prior_alpha=0.0,
            s1_hold_prior_center=0.5,
            jump_guard_default="none",
            he_alpha_default=0.0,
            he_center_default=0.5,
            s1_rc_default=0.0,
            s1_rc_gate_default=0.0,
            precision="fp32",
            cache_mode="off",
            note_kind_rate_control=False,
            note_kind_temperature=1.0,
            meta_stacker=None,
            weight_int8=False,
            h_la=0,
            k_la=4,
            mbr_use_marginal=True,
            margin_la=0.0,
            diverse_hold_states=False,
            top_m_la=4,
            per_chart_decoding=[
                {"fast_jack_penalty": 0.9, "fast_jump_overlap_penalty": 1.3}
            ],
        )
    assert seen_ens_ft == [(0.9, 1.3, pytest.approx(0.16))]


def test_batched_fast_transition_penalty_validation_rejects_nan_neg_inf_bool() -> None:
    l_code = _code("1000")
    ch = _make_chart(np.array([0.0, 0.10], dtype=np.float64))
    ref_charts = [ch, ch]
    base_logits = np.zeros((2, constants.N_ARROW_CLASSES), dtype=np.float32)
    tracker = sampling_batch_state.BatchStepTracker(2)
    holding = np.zeros((2, constants.N_PANELS), dtype=np.float32)
    foot_states = [hold_state.FootStanceState(), hold_state.FootStanceState()]
    row_indices = np.array([0, 1], dtype=np.int64)
    zeros = np.zeros((2,), dtype=np.float64)
    ones = np.ones((2,), dtype=np.float64)
    is_last = np.zeros((2,), dtype=bool)
    legal_np = np.ones((2, constants.N_ARROW_CLASSES), dtype=bool)

    for bad_arr in (
        np.array([float("nan"), 1.5], dtype=np.float64),
        np.array([float("nan"), float("nan")], dtype=np.float64),
        np.array([-0.1, 0.5], dtype=np.float64),
        np.array([float("inf"), 0.5], dtype=np.float64),
        np.array([True, False], dtype=np.bool_),
        np.array([True, 0.5], dtype=object),
    ):
        with pytest.raises(ValueError, match="fast_jack_penalty"):
            sampling_batch_scoring.score_step_logits_batched(
                base_logits.copy(),
                row_indices=row_indices,
                ref_charts=ref_charts,
                t=1,
                generated_lists=[[l_code], [l_code]],
                holding_mat=holding,
                foot_states=foot_states,
                rate_ctrls=[None, None],
                tracker=tracker,
                is_last_arr=is_last,
                legal_np=legal_np,
                crossed_full_np=None,
                enforce_validity=False,
                hold_start_bias=zeros,
                repetition_penalty_base=ones,
                hold_chain_penalty=zeros,
                streak_penalty=zeros,
                crossover_penalty=zeros,
                doublestep_penalty=zeros,
                s1_hold_prior_alpha=zeros,
                s1_hold_prior_center=zeros,
                s1_hold_prior_jump_guard=["none", "none"],
                s1_hold_end_alpha=zeros,
                s1_hold_end_center=zeros,
                s1_jump_prior_alpha=zeros,
                s1_jump_prior_center=zeros,
                fast_jack_penalty=bad_arr,
            )
        with pytest.raises(ValueError, match="fast_jump_overlap_penalty"):
            sampling_batch_scoring.score_step_logits_batched(
                base_logits.copy(),
                row_indices=row_indices,
                ref_charts=ref_charts,
                t=1,
                generated_lists=[[l_code], [l_code]],
                holding_mat=holding,
                foot_states=foot_states,
                rate_ctrls=[None, None],
                tracker=tracker,
                is_last_arr=is_last,
                legal_np=legal_np,
                crossed_full_np=None,
                enforce_validity=False,
                hold_start_bias=zeros,
                repetition_penalty_base=ones,
                hold_chain_penalty=zeros,
                streak_penalty=zeros,
                crossover_penalty=zeros,
                doublestep_penalty=zeros,
                s1_hold_prior_alpha=zeros,
                s1_hold_prior_center=zeros,
                s1_hold_prior_jump_guard=["none", "none"],
                s1_hold_end_alpha=zeros,
                s1_hold_end_center=zeros,
                s1_jump_prior_alpha=zeros,
                s1_jump_prior_center=zeros,
                fast_jump_overlap_penalty=bad_arr,
            )

    for bad_dt in (
        np.array([0.0, 0.18], dtype=np.float64),
        np.array([float("nan"), 0.18], dtype=np.float64),
        np.array([True, 0.18], dtype=object),
    ):
        with pytest.raises(ValueError, match="fast_jack_max_dt_sec"):
            sampling_batch_scoring.score_step_logits_batched(
                base_logits.copy(),
                row_indices=row_indices,
                ref_charts=ref_charts,
                t=1,
                generated_lists=[[l_code], [l_code]],
                holding_mat=holding,
                foot_states=foot_states,
                rate_ctrls=[None, None],
                tracker=tracker,
                is_last_arr=is_last,
                legal_np=legal_np,
                crossed_full_np=None,
                enforce_validity=False,
                hold_start_bias=zeros,
                repetition_penalty_base=ones,
                hold_chain_penalty=zeros,
                streak_penalty=zeros,
                crossover_penalty=zeros,
                doublestep_penalty=zeros,
                s1_hold_prior_alpha=zeros,
                s1_hold_prior_center=zeros,
                s1_hold_prior_jump_guard=["none", "none"],
                s1_hold_end_alpha=zeros,
                s1_hold_end_center=zeros,
                s1_jump_prior_alpha=zeros,
                s1_jump_prior_center=zeros,
                fast_jack_max_dt_sec=bad_dt,
            )

    # Direct apply_fast_transition_guards* + validate_fast_jack_max_ms + forwarding sites
    # all reject bools (no silent float(True) coercion).
    logits_1d = np.zeros((constants.N_ARROW_CLASSES,), dtype=np.float32)
    with pytest.raises(ValueError, match="non-bool"):
        sampling.apply_fast_transition_guards_inplace(
            logits_1d, [l_code], ch.times_sec, 1, fast_jack_penalty=True
        )
    with pytest.raises(ValueError, match="non-bool"):
        sampling.apply_fast_transition_guards_inplace(
            logits_1d, [l_code], ch.times_sec, 1, max_dt_sec=True
        )
    with pytest.raises(ValueError, match="non-bool"):
        sampling.apply_fast_transition_guards(
            logits_1d, [l_code], ch.times_sec, 1, fast_jump_overlap_penalty=True
        )
    with pytest.raises(ValueError, match="non-bool"):
        sampling.apply_fast_transition_guards(
            logits_1d, [l_code], ch.times_sec, 1, max_dt_sec=False
        )
    with pytest.raises(ValueError, match="non-bool"):
        sampling.validate_fast_jack_max_ms(True)
    with pytest.raises(ValueError, match="non-bool"):
        hold_lookahead_state.beam_row_fast_transition_overrides(
            {"fast_jack_penalty": True}
        )
    with pytest.raises(ValueError, match="non-bool"):
        hold_lookahead_state.beam_row_fast_transition_overrides(
            {"fast_jump_overlap_penalty": np.bool_(True)}
        )
    with pytest.raises(ValueError, match="non-bool"):
        hold_lookahead_state.beam_row_guard_overrides({"fast_jack_max_ms": True})
    with pytest.raises(ValueError, match="non-bool"):
        superbatch_sweep.cand_decoding_overrides(
            e2e_types.E2eDecodingConfig(selection_fast_jack_max_ms=True)  # type: ignore[arg-type]
        )
    base_batch_defaults = {
        "greedy": True,
        "temperature": 1.0,
        "top_p": 1.0,
        "kind_preserving_top_p": False,
        "hold_start_bias": 0.0,
        "repetition_penalty_base": 1.0,
        "hold_chain_penalty": 0.0,
        "streak_penalty": 0.0,
        "crossover_penalty": 0.0,
        "doublestep_penalty": 0.0,
        "extreme_twist_penalty": 0.0,
        "s1_hold_prior_alpha": 0.0,
        "s1_hold_prior_center": 0.5,
        "s1_hold_prior_jump_guard": "none",
        "s1_hold_end_alpha": 0.0,
        "s1_hold_end_center": 0.5,
        "s1_jump_prior_alpha": 0.0,
        "s1_jump_prior_center": 0.5,
        "note_kind_temperature": 1.0,
        "s2a_kind_pool_weight": 0.0,
        "s2a_kind_pool_mode": "linear",
        "fast_jack_penalty": 0.0,
        "fast_jump_overlap_penalty": 0.0,
        "fast_jack_max_ms": 140.0,
    }
    with pytest.raises(ValueError, match="non-bool"):
        sampling_batch_state.resolve_batch_decoding_arrays(
            1,
            tracker=sampling_batch_state.BatchStepTracker(1),
            row_decoding=[{"fast_jack_penalty": True}],
            defaults=base_batch_defaults,
        )
    with pytest.raises(ValueError, match="non-bool"):
        sampling_batch_state.resolve_batch_decoding_arrays(
            1,
            tracker=sampling_batch_state.BatchStepTracker(1),
            row_decoding=[{"fast_jack_max_ms": True}],
            defaults=base_batch_defaults,
        )
    with pytest.raises(ValueError, match="non-bool"):
        sampling_batch_state.resolve_batch_decoding_arrays(
            1,
            tracker=sampling_batch_state.BatchStepTracker(1),
            row_decoding=None,
            defaults={**base_batch_defaults, "fast_jack_max_ms": True},
        )
    # Valid fast_jack_max_ms row override passes cleanly.
    resolved_ok = sampling_batch_state.resolve_batch_decoding_arrays(
        1,
        tracker=sampling_batch_state.BatchStepTracker(1),
        row_decoding=[{"fast_jack_max_ms": 160.0}],
        defaults=base_batch_defaults,
    )
    assert resolved_ok["fast_jack_max_ms"][0] == pytest.approx(160.0)
    # eval_cli_helpers.validate_cli_args rejects bool selection_fast_jack_max_ms.
    from stepcovnet.e2e_eval import eval_cli, eval_cli_helpers

    parser = eval_cli.build_parser()
    bad_ns = parser.parse_args(["--training_index_paths", "a.json"])
    bad_ns.selection_fast_jack_max_ms = True
    with pytest.raises(SystemExit):
        eval_cli_helpers.validate_cli_args(parser, bad_ns)
    with pytest.raises(ValueError, match="non-bool"):
        hold_lookahead_state._compute_chart_step_scored_logits(
            logits_1d.copy(),
            chart=ch,
            t_idx=1,
            n_steps=2,
            generated=[l_code],
            holding=np.zeros((constants.N_PANELS,), dtype=np.float32),
            foot_state=hold_state.FootStanceState(),
            rate_ctrl=None,
            hold_start_bias=0.0,
            enforce_validity=False,
            repetition_penalty_base=1.0,
            hold_chain_penalty=0.0,
            crossover_penalty=0.0,
            doublestep_penalty=0.0,
            s1_hold_prior_alpha=0.0,
            s1_hold_prior_center=0.5,
            s1_hold_prior_jump_guard="none",
            s1_hold_end_alpha=0.0,
            s1_hold_end_center=0.5,
            s1_jump_prior_alpha=0.0,
            s1_jump_prior_center=0.5,
            streak_penalty=0.0,
            fast_jack_penalty=True,
            precomputed_legal_mask=None,
            precomputed_crossed_mask=None,
        )

    for bad_scalar in (float("nan"), float("inf"), -1.0, True, False, np.bool_(True)):
        with pytest.raises(ValueError, match="fast_jack_penalty"):
            superbatch_sweep.cand_decoding_overrides(
                e2e_types.E2eDecodingConfig(selection_fast_jack_penalty=bad_scalar)  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="fast_jump_overlap_penalty"):
            superbatch_sweep.cand_decoding_overrides(
                e2e_types.E2eDecodingConfig(
                    selection_fast_jump_overlap_penalty=bad_scalar  # type: ignore[arg-type]
                )
            )


def test_batched_kind_preserving_jump_overlap_respects_legal_mask() -> None:
    """Batched score_step_logits_batched with enforce_validity=True preserves legal kind LSE."""
    rng = np.random.default_rng(77)
    ch = _make_chart([0.0, 0.12, 0.24])
    ref_charts = [ch, ch, ch]
    b_cnt = len(ref_charts)
    raw_logits = rng.normal(0.0, 2.0, size=(b_cnt, constants.N_ARROW_CLASSES)).astype(
        np.float32
    )
    generated_lists = [[_code("1000")], [_code("2000")], [_code("0110")]]
    holding_mat = np.array(
        [[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    legal_np = np.stack(
        [
            hold_state.valid_action_mask(holding_mat[i], is_last_step=False)
            for i in range(b_cnt)
        ],
        axis=0,
    )
    foot_states = [
        hold_state.update_foot_stance_state(
            hold_state.FootStanceState(), generated_lists[i][0], 0.0, 0.0
        )
        for i in range(b_cnt)
    ]
    tracker = sampling_batch_state.BatchStepTracker(b_cnt)
    row_indices = np.arange(b_cnt, dtype=np.int64)
    zeros = np.zeros((b_cnt,), dtype=np.float64)
    is_last = np.zeros((b_cnt,), dtype=bool)

    def _run_batched(fjo_val: float) -> np.ndarray:
        return sampling_batch_scoring.score_step_logits_batched(
            raw_logits.copy(),
            row_indices=row_indices,
            ref_charts=ref_charts,
            t=1,
            rate_ctrls=[None] * b_cnt,
            generated_lists=generated_lists,
            holding_mat=holding_mat,
            is_last_arr=is_last,
            foot_states=foot_states,
            legal_np=legal_np,
            crossed_full_np=None,
            hold_start_bias=zeros,
            enforce_validity=True,
            repetition_penalty_base=np.ones((b_cnt,), dtype=np.float64),
            hold_chain_penalty=zeros,
            crossover_penalty=zeros,
            doublestep_penalty=zeros,
            s1_hold_prior_alpha=zeros,
            s1_hold_prior_center=np.full((b_cnt,), 0.5, dtype=np.float64),
            s1_hold_prior_jump_guard=["none"] * b_cnt,
            s1_hold_end_alpha=zeros,
            s1_hold_end_center=np.full((b_cnt,), 0.5, dtype=np.float64),
            tracker=tracker,
            fast_jack_penalty=zeros,
            fast_jump_overlap_penalty=np.full((b_cnt,), fjo_val, dtype=np.float64),
            fast_jack_max_dt_sec=np.full((b_cnt,), 0.14, dtype=np.float64),
        )

    base_b = _run_batched(0.0)
    fjo_b = _run_batched(1.5)
    for i in range(b_cnt):
        with sampling.fast_transition_guard_scope(
            fast_jack_penalty=0.0, fast_jump_overlap_penalty=1.5, max_dt_sec=0.14
        ):
            ref_i = sampling.score_step_logits(
                raw_logits[i].copy(),
                generated=generated_lists[i],
                holding=holding_mat[i],
                is_last_step=False,
                foot_state=foot_states[i],
                beats=ch.beats,
                t_idx=1,
                hold_start_bias=0.0,
                enforce_validity=True,
                repetition_penalty_base=1.0,
                hold_chain_penalty=0.0,
                crossover_penalty=0.0,
                doublestep_penalty=0.0,
                times_sec=ch.times_sec,
            )
        np.testing.assert_allclose(fjo_b[i], ref_i, atol=1e-5)
        for kind_id in range(constants.N_ACTIVE_NOTE_KINDS):
            km = legal_np[i] & np.equal(constants.ARROW_TO_NOTE_KIND, kind_id)
            if np.any(km):
                v0 = base_b[i, km].astype(np.float64)
                v1 = fjo_b[i, km].astype(np.float64)
                m0, m1 = float(np.max(v0)), float(np.max(v1))
                lse0 = m0 + float(np.log(np.sum(np.exp(v0 - m0))))
                lse1 = m1 + float(np.log(np.sum(np.exp(v1 - m1))))
                assert np.isclose(lse1, lse0, atol=1e-4)
