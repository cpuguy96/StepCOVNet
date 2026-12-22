from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet.stage2 import constants as s2_const
from stepcovnet.stage2 import hold_state
from stepcovnet.stage2.evaluation import (
    ensemble_generate_single,
    hold_lookahead_state,
    sampling,
    sampling_batch_scoring,
)
from stepcovnet.stage2.evaluation import sampling_batch_state as sbs
from stepcovnet.stage2.evaluation.sampling import fast_transitions, fourgram_guard


def _code(pattern: str) -> int:
    digits = np.array([int(ch) for ch in pattern], dtype=s2_const.ARROW_TO_DIGITS.dtype)
    matches = np.flatnonzero(np.all(digits == s2_const.ARROW_TO_DIGITS, axis=-1))
    assert matches.size == 1
    return int(matches[0])


def test_fast_jack_max_ms_default_and_gating() -> None:
    assert pytest.approx(180.0) == fourgram_guard.DEFAULT_FAST_JACK_MAX_MS
    assert (
        pytest.approx(fast_transitions.DEFAULT_FAST_TRANSITION_MAX_DT_SEC * 1000.0)
        == fourgram_guard.DEFAULT_FAST_JACK_MAX_MS
    )
    assert fourgram_guard.validate_fast_jack_max_ms(135.0) == pytest.approx(135.0)
    for bad in (0.0, -10.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="selection_fast_jack_max_ms"):
            fourgram_guard.validate_fast_jack_max_ms(bad)

    l_c = _code("1000")
    logits = np.zeros((s2_const.N_ARROW_CLASSES,), dtype=np.float32)
    t_110 = np.array([0.0, 0.11], dtype=np.float64)
    t_160 = np.array([0.0, 0.16], dtype=np.float64)

    with sampling.fast_transition_guard_scope(fast_jack_penalty=2.0, max_dt_sec=0.13):
        assert sampling.apply_fast_transition_guards(logits, [l_c], t_110, 1)[
            l_c
        ] == pytest.approx(-2.0)
        assert sampling.apply_fast_transition_guards(logits, [l_c], t_160, 1)[
            l_c
        ] == pytest.approx(0.0)

    with sampling.fast_transition_guard_scope(fast_jack_penalty=2.0, max_dt_sec=0.18):
        assert sampling.apply_fast_transition_guards(logits, [l_c], t_160, 1)[
            l_c
        ] == pytest.approx(-2.0)


def test_fourgram_validators_and_scope() -> None:
    assert fourgram_guard.validate_fourgram_rep_penalty(0.0) == 0.0
    assert fourgram_guard.validate_fourgram_window(32) == 32
    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="fourgram_rep_penalty"):
            fourgram_guard.validate_fourgram_rep_penalty(bad)
    with pytest.raises(ValueError, match="fourgram_window"):
        fourgram_guard.validate_fourgram_window(0)

    assert not sampling.get_active_fourgram_rep_guard().is_active
    with sampling.fourgram_rep_guard_scope(penalty=1.5, window=16) as cfg:
        assert cfg.is_active
        assert sampling.get_active_fourgram_rep_guard().penalty == pytest.approx(1.5)
        assert sampling.get_active_fourgram_rep_guard().window == 16
    assert not sampling.get_active_fourgram_rep_guard().is_active


def test_fourgram_ring_buffer_window_and_eviction() -> None:
    rb = fourgram_guard.FourgramRingBuffer(window=4)
    assert rb.matched_next_codes() is None
    l_c, d_c, u_c, r_c = _code("1000"), _code("0100"), _code("0010"), _code("0001")
    # Push (L, D, U, R, L, D, U) -> 4 fourgrams: (L,D,U)->R, (D,U,R)->L, (U,R,L)->D, (R,L,D)->U
    for c in (l_c, d_c, u_c, r_c, l_c, d_c, u_c):
        rb.push(c)
    assert rb.matched_next_codes() == {r_c: 1}
    # Push D -> evicts (L,D,U)->R (count 1->0, deletes bucket & prefix key) and inserts (L,D,U)->D
    rb.push(d_c)
    assert rb._by_prefix[(l_c << 16) | (d_c << 8) | u_c] == {d_c: 1}
    # Push R with window=4 -> evicts (D,U,R)->L completely (prefix deleted)
    rb.push(r_c)
    assert ((d_c << 16) | (u_c << 8) | r_c) not in rb._by_prefix

    # Rebuild over longer sequence truncates to window + 3
    rb3 = fourgram_guard.FourgramRingBuffer(window=4)
    long_seq = [d_c, d_c, d_c, l_c, d_c, u_c, r_c, l_c, d_c, u_c]
    rb3.rebuild(long_seq)
    assert rb3.matched_next_codes() == {r_c: 1}

    # Explicit eviction of duplicate count (count > 1 -> decremented)
    rb4 = fourgram_guard.FourgramRingBuffer(window=4)
    for c in (l_c, l_c, l_c, l_c, l_c, l_c, l_c, l_c):
        rb4.push(c)
    assert rb4.matched_next_codes() == {l_c: 4}
    rb4.push(d_c)
    assert rb4.matched_next_codes() is None

    # Evicting one continuation while a sibling continuation stays under same prefix
    rb5 = fourgram_guard.FourgramRingBuffer(window=5)
    for c in (l_c, d_c, u_c, r_c, l_c, d_c, u_c, d_c):
        rb5.push(c)
    prefix_ldu = (l_c << 16) | (d_c << 8) | u_c
    # Window=5 holds: (L,D,U)->R, (D,U,R)->L, (U,R,L)->D, (R,L,D)->U, (L,D,U)->D
    assert rb5._by_prefix[prefix_ldu] == {r_c: 1, d_c: 1}
    rb5.push(l_c)
    # Evicts (L,D,U)->R while keeping sibling (L,D,U)->D!
    assert rb5._by_prefix[prefix_ldu] == {d_c: 1}
    rb5.push(d_c)
    rb5.push(u_c)
    assert rb5.matched_next_codes() == {d_c: 1}


def test_apply_fourgram_rep_penalty_scalar_and_batched_parity() -> None:
    l_c, d_c, u_c, r_c = _code("1000"), _code("0100"), _code("0010"), _code("0001")
    seq = [l_c, d_c, u_c, r_c, l_c, d_c, u_c]
    raw = np.linspace(-1.0, 1.0, s2_const.N_ARROW_CLASSES, dtype=np.float32)

    # Default penalty 0.0 -> bit-for-bit no-op
    assert fourgram_guard.apply_fourgram_rep_penalty(raw, seq) is raw
    inplace_noop = raw.copy()
    fourgram_guard.apply_fourgram_rep_penalty_inplace(inplace_noop, seq)
    np.testing.assert_array_equal(inplace_noop, raw)

    # Ring buffer match and miss
    rb = fourgram_guard.FourgramRingBuffer(window=32)
    rb.rebuild(seq)
    out_rb = fourgram_guard.apply_fourgram_rep_penalty(
        raw, seq, penalty=1.5, ring_buffer=rb
    )
    assert out_rb[r_c] == pytest.approx(raw[r_c] - 1.5)
    assert out_rb[l_c] == pytest.approx(raw[l_c])
    inp_rb = raw.copy()
    fourgram_guard.apply_fourgram_rep_penalty_inplace(
        inp_rb, seq, penalty=1.5, ring_buffer=rb
    )
    np.testing.assert_array_equal(inp_rb, out_rb)

    miss_seq = [l_c, d_c, u_c, r_c, d_c, d_c, d_c]
    rb.rebuild(miss_seq)
    assert (
        fourgram_guard.apply_fourgram_rep_penalty(
            raw, miss_seq, penalty=1.5, ring_buffer=rb
        )
        is raw
    )
    inp_miss = raw.copy()
    fourgram_guard.apply_fourgram_rep_penalty_inplace(
        inp_miss, miss_seq, penalty=1.5, ring_buffer=rb
    )
    np.testing.assert_array_equal(inp_miss, raw)

    # Stateless scan match and miss
    out_scan = fourgram_guard.apply_fourgram_rep_penalty(raw, seq, penalty=1.5)
    np.testing.assert_array_equal(out_scan, out_rb)
    inp_scan = raw.copy()
    fourgram_guard.apply_fourgram_rep_penalty_inplace(inp_scan, seq, penalty=1.5)
    np.testing.assert_array_equal(inp_scan, out_rb)
    assert fourgram_guard.apply_fourgram_rep_penalty(raw, miss_seq, penalty=1.5) is raw
    inp_scan_miss = raw.copy()
    fourgram_guard.apply_fourgram_rep_penalty_inplace(
        inp_scan_miss, miss_seq, penalty=1.5
    )
    np.testing.assert_array_equal(inp_scan_miss, raw)

    # Window expiration: push 33 filler steps after (L,D,U)->R so it expires
    expired = [l_c, d_c, u_c, r_c] + [d_c] * 33 + [l_c, d_c, u_c]
    assert (
        fourgram_guard.apply_fourgram_rep_penalty(raw, expired, penalty=1.5, window=32)
        is raw
    )

    # Parity between scalar score_step_logits and batched score_step_logits_batched
    t_idx = len(seq)
    beats = np.arange(t_idx + 1, dtype=np.float64) * 0.5
    times = np.arange(t_idx + 1, dtype=np.float64) * 0.25
    holding = np.zeros((4,), dtype=np.float32)
    legal_mask = np.ones((s2_const.N_ARROW_CLASSES,), dtype=bool)
    ch = SimpleNamespace(
        beats=beats,
        times_sec=times,
        s1_slot_probs=None,
        s1_hold_start_probs=None,
        s1_hold_end_probs=None,
        s1_jump_probs=None,
        s2a_posteriors=None,
        s2a_logodds_deltas=None,
        motif_chart=None,
    )
    tracker = sbs.BatchStepTracker(3)
    gen_lists = [list(seq), list(miss_seq), [l_c, d_c]]
    ch_short = SimpleNamespace(
        **{**ch.__dict__, "beats": beats[:3], "times_sec": times[:3]}
    )
    hold_mat = np.zeros((3, 4), dtype=np.float32)
    with sampling.fourgram_rep_guard_scope(penalty=1.25, window=32):
        scalar_out = sampling.score_step_logits(
            raw,
            generated=seq,
            holding=holding,
            is_last_step=False,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            beats=beats,
            t_idx=t_idx,
            times_sec=times,
            precomputed_legal_mask=legal_mask,
        )
        batched_out = sampling_batch_scoring.score_step_logits_batched(
            np.stack([raw, raw, raw], axis=0),
            row_indices=np.array([0, 1, 2], dtype=np.int64),
            ref_charts=cast(Any, [ch, ch, ch_short]),
            t=t_idx,
            rate_ctrls=[None, None, None],
            generated_lists=gen_lists,
            holding_mat=hold_mat,
            is_last_arr=np.array([False, False, False]),
            foot_states=[
                hold_state.FootStanceState(),
                hold_state.FootStanceState(),
                hold_state.FootStanceState(),
            ],
            legal_np=np.stack([legal_mask, legal_mask, legal_mask], axis=0),
            crossed_full_np=None,
            hold_start_bias=np.zeros((3,), dtype=np.float32),
            enforce_validity=True,
            repetition_penalty_base=np.ones((3,), dtype=np.float32),
            hold_chain_penalty=np.zeros((3,), dtype=np.float32),
            crossover_penalty=np.zeros((3,), dtype=np.float32),
            doublestep_penalty=np.zeros((3,), dtype=np.float32),
            s1_hold_prior_alpha=np.zeros((3,), dtype=np.float32),
            s1_hold_prior_center=np.full((3,), 0.25, dtype=np.float32),
            s1_hold_prior_jump_guard=["none", "none", "none"],
            s1_hold_end_alpha=np.zeros((3,), dtype=np.float32),
            s1_hold_end_center=np.full((3,), 0.68, dtype=np.float32),
            tracker=tracker,
            fourgram_rep_penalty=np.array([1.25, 1.25, 0.0], dtype=np.float32),
        )
    np.testing.assert_allclose(batched_out[0], scalar_out, atol=1e-6)
    np.testing.assert_allclose(batched_out[1], raw, atol=1e-6)
    np.testing.assert_allclose(batched_out[2], raw, atol=1e-6)

    # Verify advance_row pushes valid codes and ignores out-of-range special tokens (e.g. 256)
    assert tracker.fourgram_buffers is not None
    tracker.advance_row(0, 256, t_idx, float(beats[t_idx]))
    assert tracker.fourgram_buffers[0]._n_seen == len(seq)
    tracker.advance_row(0, r_c, t_idx, float(beats[t_idx]))
    gen_lists[0].append(r_c)
    tracker.synced_steps[0] = 0
    tracker.sync_row_if_needed(0, gen_lists[0], hold_mat[0], beats)
    assert tracker.fourgram_buffers[0].window == 32

    # Lazy alloc rebuilds ALL rows (even omitted row 1!) + explicit 0.0 overrides scope
    tracker_lazy = sbs.BatchStepTracker(2)
    gens_lazy = [list(seq), list(seq)]
    with sampling.fourgram_rep_guard_scope(penalty=1.5, window=32):
        # Score ONLY row 0 on first t>=3 call; row 1 must STILL be rebuilt!
        sampling_batch_scoring.score_step_logits_batched(
            np.stack([raw, raw], axis=0),
            row_indices=np.array([0], dtype=np.int64),
            ref_charts=cast(Any, [ch, ch]),
            t=t_idx,
            rate_ctrls=[None, None],
            generated_lists=gens_lazy,
            holding_mat=hold_mat[:2],
            is_last_arr=np.array([False, False]),
            foot_states=[hold_state.FootStanceState(), hold_state.FootStanceState()],
            legal_np=np.stack([legal_mask, legal_mask], axis=0),
            crossed_full_np=None,
            hold_start_bias=np.zeros((1,), dtype=np.float32),
            enforce_validity=True,
            repetition_penalty_base=np.ones((1,), dtype=np.float32),
            hold_chain_penalty=np.zeros((1,), dtype=np.float32),
            crossover_penalty=np.zeros((1,), dtype=np.float32),
            doublestep_penalty=np.zeros((1,), dtype=np.float32),
            s1_hold_prior_alpha=np.zeros((1,), dtype=np.float32),
            s1_hold_prior_center=np.full((1,), 0.25, dtype=np.float32),
            s1_hold_prior_jump_guard=["none"],
            s1_hold_end_alpha=np.zeros((1,), dtype=np.float32),
            s1_hold_end_center=np.full((1,), 0.68, dtype=np.float32),
            tracker=tracker_lazy,
            fourgram_rep_penalty=None,
        )
        assert tracker_lazy.fourgram_buffers is not None
        assert tracker_lazy.fourgram_buffers[1].matched_next_codes() == {r_c: 1}
        # Explicit per-row 0.0 must override active scope penalty=1.5
        ovr_out = sampling_batch_scoring.score_step_logits_batched(
            np.stack([raw, raw], axis=0),
            row_indices=np.array([0, 1], dtype=np.int64),
            ref_charts=cast(Any, [ch, ch]),
            t=t_idx,
            rate_ctrls=[None, None],
            generated_lists=gens_lazy,
            holding_mat=hold_mat[:2],
            is_last_arr=np.array([False, False]),
            foot_states=[hold_state.FootStanceState(), hold_state.FootStanceState()],
            legal_np=np.stack([legal_mask, legal_mask], axis=0),
            crossed_full_np=None,
            hold_start_bias=np.zeros((2,), dtype=np.float32),
            enforce_validity=True,
            repetition_penalty_base=np.ones((2,), dtype=np.float32),
            hold_chain_penalty=np.zeros((2,), dtype=np.float32),
            crossover_penalty=np.zeros((2,), dtype=np.float32),
            doublestep_penalty=np.zeros((2,), dtype=np.float32),
            s1_hold_prior_alpha=np.zeros((2,), dtype=np.float32),
            s1_hold_prior_center=np.full((2,), 0.25, dtype=np.float32),
            s1_hold_prior_jump_guard=["none", "none"],
            s1_hold_end_alpha=np.zeros((2,), dtype=np.float32),
            s1_hold_end_center=np.full((2,), 0.68, dtype=np.float32),
            tracker=tracker_lazy,
            fourgram_rep_penalty=np.array([0.0, 1.5], dtype=np.float32),
        )
        assert ovr_out[0, r_c] == pytest.approx(raw[r_c])
        assert ovr_out[1, r_c] == pytest.approx(raw[r_c] - 1.5)

    # Per-row fast_jack_max_dt_sec gates 160ms jack differently across batch rows
    t_160 = np.array([0.0, 0.16], dtype=np.float64)
    ch_160 = SimpleNamespace(
        **{
            **ch.__dict__,
            "beats": np.array([0.0, 0.5], dtype=np.float64),
            "times_sec": t_160,
        }
    )
    with sampling.fast_transition_guard_scope(fast_jack_penalty=2.0, max_dt_sec=0.18):
        ft_out = sampling_batch_scoring.score_step_logits_batched(
            np.stack([raw, raw], axis=0),
            row_indices=np.array([0, 1], dtype=np.int64),
            ref_charts=cast(Any, [ch_160, ch_160]),
            t=1,
            rate_ctrls=[None, None],
            generated_lists=[[l_c], [l_c]],
            holding_mat=hold_mat[:2],
            is_last_arr=np.array([False, False]),
            foot_states=[hold_state.FootStanceState(), hold_state.FootStanceState()],
            legal_np=np.stack([legal_mask, legal_mask], axis=0),
            crossed_full_np=None,
            hold_start_bias=np.zeros((2,), dtype=np.float32),
            enforce_validity=True,
            repetition_penalty_base=np.ones((2,), dtype=np.float32),
            hold_chain_penalty=np.zeros((2,), dtype=np.float32),
            crossover_penalty=np.zeros((2,), dtype=np.float32),
            doublestep_penalty=np.zeros((2,), dtype=np.float32),
            s1_hold_prior_alpha=np.zeros((2,), dtype=np.float32),
            s1_hold_prior_center=np.full((2,), 0.25, dtype=np.float32),
            s1_hold_prior_jump_guard=["none", "none"],
            s1_hold_end_alpha=np.zeros((2,), dtype=np.float32),
            s1_hold_end_center=np.full((2,), 0.68, dtype=np.float32),
            tracker=sbs.BatchStepTracker(2),
            fast_jack_max_dt_sec=np.array([0.13, 0.18], dtype=np.float32),
        )
        assert ft_out[0, l_c] == pytest.approx(raw[l_c])
        assert ft_out[1, l_c] == pytest.approx(raw[l_c] - 2.0)

    # Zero-hit batched branch when row 1 (miss) only is scored
    zero_hit = sampling_batch_scoring.score_step_logits_batched(
        np.stack([raw, raw, raw], axis=0),
        row_indices=np.array([1], dtype=np.int64),
        ref_charts=cast(Any, [ch, ch, ch_short]),
        t=t_idx,
        rate_ctrls=[None, None, None],
        generated_lists=gen_lists,
        holding_mat=hold_mat,
        is_last_arr=np.array([False, False, False]),
        foot_states=[
            hold_state.FootStanceState(),
            hold_state.FootStanceState(),
            hold_state.FootStanceState(),
        ],
        legal_np=np.stack([legal_mask, legal_mask, legal_mask], axis=0),
        crossed_full_np=None,
        hold_start_bias=np.zeros((1,), dtype=np.float32),
        enforce_validity=True,
        repetition_penalty_base=np.ones((1,), dtype=np.float32),
        hold_chain_penalty=np.zeros((1,), dtype=np.float32),
        crossover_penalty=np.zeros((1,), dtype=np.float32),
        doublestep_penalty=np.zeros((1,), dtype=np.float32),
        s1_hold_prior_alpha=np.zeros((1,), dtype=np.float32),
        s1_hold_prior_center=np.full((1,), 0.25, dtype=np.float32),
        s1_hold_prior_jump_guard=["none"],
        s1_hold_end_alpha=np.zeros((1,), dtype=np.float32),
        s1_hold_end_center=np.full((1,), 0.68, dtype=np.float32),
        tracker=tracker,
        fourgram_rep_penalty=np.array([1.25], dtype=np.float32),
    )
    np.testing.assert_allclose(zero_hit[0], raw, atol=1e-6)

    # Sync empty generated list when synced_steps != 0 and hit motif_prior branch
    tracker.synced_steps[2] = 5
    tracker.sync_row_if_needed(2, [], hold_mat[2], beats)
    ch_motif = SimpleNamespace(
        **{
            **ch.__dict__,
            "motif_prior_alpha": 0.1,
            "motif_ids": np.array([], dtype=np.int64),
            "motif_beats": np.array([], dtype=np.float64),
        }
    )
    sampling_batch_scoring.score_step_logits_batched(
        raw[None, :],
        row_indices=np.array([0], dtype=np.int64),
        ref_charts=cast(Any, [ch_motif]),
        t=0,
        rate_ctrls=[None],
        generated_lists=[[]],
        holding_mat=hold_mat[:1],
        is_last_arr=np.array([False]),
        foot_states=[hold_state.FootStanceState()],
        legal_np=legal_mask[None, :],
        crossed_full_np=None,
        hold_start_bias=np.zeros((1,), dtype=np.float32),
        enforce_validity=True,
        repetition_penalty_base=np.ones((1,), dtype=np.float32),
        hold_chain_penalty=np.zeros((1,), dtype=np.float32),
        crossover_penalty=np.zeros((1,), dtype=np.float32),
        doublestep_penalty=np.zeros((1,), dtype=np.float32),
        s1_hold_prior_alpha=np.zeros((1,), dtype=np.float32),
        s1_hold_prior_center=np.full((1,), 0.25, dtype=np.float32),
        s1_hold_prior_jump_guard=["none"],
        s1_hold_end_alpha=np.zeros((1,), dtype=np.float32),
        s1_hold_end_center=np.full((1,), 0.68, dtype=np.float32),
        tracker=sbs.BatchStepTracker(1),
    )


def test_run_serial_fallback_scopes_per_row_guards() -> None:
    seen: list[tuple[str, float, float, float]] = []

    def _fake_gen(*args, **kwargs):
        del args, kwargs
        seen.append(
            (
                sampling.rate_control._ACTIVE_RATE_CONTROL_BANDS.get(),
                sampling.get_active_fourgram_rep_guard().penalty,
                sampling.get_active_fast_transition_guard().fast_jack_penalty,
                sampling.get_active_fast_transition_guard().max_dt_sec,
            )
        )
        return np.array([0], dtype=np.int64)

    prep = SimpleNamespace(
        real_nonempty=[0, 1],
        chart_variants_per_chart=[[], []],
        results=[np.array([], dtype=np.int64), np.array([], dtype=np.int64)],
        resolved_seeds=[42, 42],
        real_n_total=2,
    )
    with (
        sampling.fast_transition_guard_scope(fast_jack_penalty=2.0, max_dt_sec=0.18),
        mock.patch.object(
            ensemble_generate_single,
            "generate_chart_ensemble_autoregressive",
            side_effect=_fake_gen,
            autospec=True,
        ),
    ):
        ensemble_generate_single.run_serial_fallback(
            cast(Any, prep),
            loaded_models=[],
            weights=[],
            blend_mode="logit",
            device=torch.device("cpu"),
            greedy=True,
            temperature=1.0,
            top_p=1.0,
            kind_preserving_top_p=True,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            hold_chain_penalty=0.0,
            streak_penalty=0.0,
            crossover_penalty=0.0,
            cd_default=0.0,
            doublestep_penalty=0.0,
            s1_hold_prior_alpha=0.0,
            s1_hold_prior_center=0.25,
            jump_guard_default="none",
            he_alpha_default=0.0,
            he_center_default=0.68,
            s1_rc_default=0.0,
            s1_rc_gate_default=0.0,
            precision=None,
            cache_mode="off",
            note_kind_rate_control=False,
            note_kind_temperature=1.0,
            meta_stacker=None,
            weight_int8=False,
            h_la=0,
            k_la=1,
            mbr_use_marginal=False,
            margin_la=0.0,
            diverse_hold_states=False,
            top_m_la=0,
            per_chart_decoding=[
                {
                    "rate_control_bands": "v4",
                    "fourgram_rep_penalty": 1.25,
                    "fast_jack_max_ms": 130.0,
                },
                None,
            ],
        )
    assert seen[0][1:] == (pytest.approx(1.25), pytest.approx(2.0), pytest.approx(0.13))
    assert seen[1][1:] == (pytest.approx(0.0), pytest.approx(2.0), pytest.approx(0.18))


def test_fourgram_rebuild_ignores_special_tokens_and_lookahead_parity() -> None:
    l_c, d_c, u_c, r_c = _code("1000"), _code("0100"), _code("0010"), _code("0001")
    rb = fourgram_guard.FourgramRingBuffer(window=8)
    rb.rebuild([-1, 256, l_c, d_c, u_c, r_c, l_c, d_c, u_c])
    assert rb._n_seen == 7
    assert rb.matched_next_codes() == {r_c: 1}

    assert hold_lookahead_state.beam_row_guard_overrides(None) == (None, None)
    assert hold_lookahead_state.beam_row_guard_overrides(
        {"fourgram_rep_penalty": 1.25, "fast_jack_max_ms": 130.0}
    ) == (1.25, 130.0)

    seq = [l_c, d_c, u_c, r_c, l_c, d_c, u_c]
    t_idx = len(seq)
    beats = np.arange(t_idx + 1, dtype=np.float64) * 0.5
    times = np.arange(t_idx + 1, dtype=np.float64) * 0.25
    raw = np.linspace(-1.0, 1.0, s2_const.N_ARROW_CLASSES, dtype=np.float32)
    holding = np.zeros((4,), dtype=np.float32)
    legal_mask = np.ones((s2_const.N_ARROW_CLASSES,), dtype=bool)
    ch = SimpleNamespace(
        beats=beats,
        times_sec=times,
        delta_beat_next=np.full((t_idx + 1,), 0.5, dtype=np.float64),
        s1_slot_probs=None,
        s1_hold_start_probs=None,
        s1_hold_end_probs=None,
        s1_jump_probs=None,
        s2a_posteriors=None,
        stage2a_posteriors=None,
        motif_chart=None,
    )
    with sampling.fourgram_rep_guard_scope(penalty=1.5, window=32):
        lp_ovr, _ = hold_lookahead_state.score_chart_step_logprobs(
            raw,
            chart=ch,
            t_idx=t_idx,
            n_steps=t_idx + 1,
            generated=seq,
            holding=holding,
            foot_state=hold_state.FootStanceState(),
            rate_ctrl=None,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            hold_chain_penalty=0.0,
            crossover_penalty=0.0,
            doublestep_penalty=0.0,
            s1_hold_prior_alpha=0.0,
            s1_hold_prior_center=0.25,
            note_kind_temperature=1.0,
            fourgram_rep_penalty=0.0,
            fast_jack_max_ms=130.0,
            precomputed_legal_mask=legal_mask,
        )
        lp_pen, _ = hold_lookahead_state.score_chart_step_logprobs(
            raw,
            chart=ch,
            t_idx=t_idx,
            n_steps=t_idx + 1,
            generated=seq,
            holding=holding,
            foot_state=hold_state.FootStanceState(),
            rate_ctrl=None,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            hold_chain_penalty=0.0,
            crossover_penalty=0.0,
            doublestep_penalty=0.0,
            s1_hold_prior_alpha=0.0,
            s1_hold_prior_center=0.25,
            note_kind_temperature=1.0,
            fourgram_rep_penalty=1.5,
            precomputed_legal_mask=legal_mask,
        )
    # Relative logprob drop on repeated 4-gram continuation r_c matches penalty=1.5 exactly
    assert float(
        (lp_ovr[r_c] - lp_ovr[l_c]) - (lp_pen[r_c] - lp_pen[l_c])
    ) == pytest.approx(1.5, abs=1e-5)
