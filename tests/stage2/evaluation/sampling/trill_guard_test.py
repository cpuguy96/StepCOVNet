from __future__ import annotations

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
    hold_lookahead_batched,
    hold_lookahead_beam_step,
    hold_lookahead_runner_pool,
    hold_lookahead_state,
    sampling,
    sampling_batch,
    sampling_batch_scoring,
)
from stepcovnet.stage2.evaluation import sampling_batch_state as sbs
from stepcovnet.stage2.evaluation.sampling import trill_guard


def _code(pattern: str) -> int:
    digits = np.array([int(ch) for ch in pattern], dtype=s2_const.ARROW_TO_DIGITS.dtype)
    matches = np.flatnonzero(np.all(digits == s2_const.ARROW_TO_DIGITS, axis=-1))
    assert matches.size == 1
    return int(matches[0])


def test_public_only_all_exports() -> None:
    assert all(not name.startswith("_") for name in trill_guard.__all__)
    for name in trill_guard.__all__:
        assert name in sampling.__all__
        assert hasattr(sampling, name)


def test_trill_validators_and_scope() -> None:
    assert trill_guard.validate_trill_penalty(0.0) == 0.0
    assert trill_guard.validate_trill_penalty(1.25) == pytest.approx(1.25)
    for bad_pen in (
        -0.1,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        np.bool_(True),
    ):
        with pytest.raises(ValueError, match="trill_penalty"):
            trill_guard.validate_trill_penalty(cast(Any, bad_pen))

    assert trill_guard.validate_trill_min_run(2) == 2
    assert trill_guard.validate_trill_min_run(int(np.int64(5))) == 5
    for bad_run in (1, 0, -2, 2.5, True, False, np.bool_(True)):
        with pytest.raises(ValueError, match="trill_min_run"):
            trill_guard.validate_trill_min_run(cast(Any, bad_run))

    assert trill_guard.validate_trill_max_penalty(0.0) == 0.0
    assert trill_guard.validate_trill_max_penalty(4.5) == pytest.approx(4.5)
    for bad_max in (
        -1.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        np.bool_(True),
    ):
        with pytest.raises(ValueError, match="trill_max_penalty"):
            trill_guard.validate_trill_max_penalty(cast(Any, bad_max))

    assert not sampling.get_active_trill_guard().is_active
    with sampling.trill_guard_scope(penalty=1.5, min_run=5, max_penalty=4.0) as cfg:
        assert cfg.is_active
        assert sampling.get_active_trill_guard() == cfg
        with sampling.trill_guard_scope(penalty=1.5, max_penalty=0.0) as zero_cap:
            assert not zero_cap.is_active
        assert sampling.get_active_trill_guard() == cfg
        with (
            pytest.raises(RuntimeError, match="boom"),
            sampling.trill_guard_scope(penalty=3.0),
        ):
            assert sampling.get_active_trill_guard().penalty == pytest.approx(3.0)
            raise RuntimeError("boom")
        assert sampling.get_active_trill_guard() == cfg
    assert not sampling.get_active_trill_guard().is_active


def test_detect_alternating_trill_continuation_cases() -> None:
    l_c, d_c, u_c, r_c = _code("1000"), _code("0100"), _code("0010"), _code("0001")
    jump_lr = _code("1001")
    hs_l = _code("2000")
    he_l = _code("3000")
    empty_c = _code("0000")
    tap_and_rel = _code("3001")

    # Too short (< min_run=4)
    assert trill_guard.detect_alternating_trill_continuation([]) is None
    assert trill_guard.detect_alternating_trill_continuation([l_c, r_c, l_c]) is None

    # Exact 4-step and 5-step alternating single-tap runs
    assert trill_guard.detect_alternating_trill_continuation([l_c, r_c, l_c, r_c]) == (
        l_c,
        4,
    )
    assert trill_guard.detect_alternating_trill_continuation(
        [l_c, r_c, l_c, r_c, l_c]
    ) == (r_c, 5)
    assert trill_guard.detect_alternating_trill_continuation(
        [u_c, l_c, r_c, l_c, r_c]
    ) == (l_c, 4)
    assert (
        trill_guard.detect_alternating_trill_continuation([d_c, u_c, l_c, r_c, l_c])
        is None
    )

    # Same-panel jacks, non-single-taps, and out-of-range tokens never trigger
    assert (
        trill_guard.detect_alternating_trill_continuation([l_c, l_c, l_c, l_c]) is None
    )
    for bad_tok in (jump_lr, hs_l, he_l, empty_c, tap_and_rel, -1, 256):
        assert (
            trill_guard.detect_alternating_trill_continuation([l_c, r_c, l_c, bad_tok])
            is None
        )
        assert (
            trill_guard.detect_alternating_trill_continuation([l_c, r_c, bad_tok, r_c])
            is None
        )
    # Out-of-range token before a valid 4-step trill cleanly terminates the scan
    assert trill_guard.detect_alternating_trill_continuation(
        [256, l_c, r_c, l_c, r_c]
    ) == (l_c, 4)
    # Custom min_run=2
    assert trill_guard.detect_alternating_trill_continuation([l_c, r_c], min_run=2) == (
        l_c,
        2,
    )


def test_apply_trill_damping_progressive_cap_and_klein4_equivariance() -> None:
    l_c, d_c, u_c, r_c = _code("1000"), _code("0100"), _code("0010"), _code("0001")
    hs_l = _code("2000")
    jump_lr = _code("1001")
    raw = np.linspace(-1.5, 1.5, s2_const.N_ARROW_CLASSES, dtype=np.float32)
    seq4 = [l_c, r_c, l_c, r_c]
    seq5 = [l_c, r_c, l_c, r_c, l_c]
    seq6 = [l_c, r_c, l_c, r_c, l_c, r_c]

    # Default (penalty=0.0) and max_penalty=0.0 are bit-exact no-ops
    assert trill_guard.apply_trill_damping(raw, seq4) is raw
    assert (
        trill_guard.apply_trill_damping(raw, seq4, penalty=1.0, max_penalty=0.0) is raw
    )
    inp_noop = raw.copy()
    trill_guard.apply_trill_damping_inplace(inp_noop, seq4)
    np.testing.assert_array_equal(inp_noop, raw)

    # Non-trill sequence returns original array unchanged
    assert (
        trill_guard.apply_trill_damping(raw, [l_c, d_c, u_c, r_c], penalty=1.0) is raw
    )

    # Progressive penalty: run 4 -> 1.0, run 5 -> 2.0, run 6 -> capped at 2.5
    out4 = trill_guard.apply_trill_damping(raw, seq4, penalty=1.0, max_penalty=2.5)
    assert out4.dtype == np.float32
    assert out4[l_c] == pytest.approx(raw[l_c] - 1.0)
    # Only single-tap L is damped; R, U, D, hold-start on L, and jumps are untouched
    for untouched in (r_c, u_c, d_c, hs_l, jump_lr):
        assert out4[untouched] == pytest.approx(raw[untouched])
    inp4 = raw.copy()
    trill_guard.apply_trill_damping_inplace(inp4, seq4, penalty=1.0, max_penalty=2.5)
    np.testing.assert_array_equal(inp4, out4)

    out5 = trill_guard.apply_trill_damping(raw, seq5, penalty=1.0, max_penalty=2.5)
    assert out5[r_c] == pytest.approx(raw[r_c] - 2.0)
    assert out5[l_c] == pytest.approx(raw[l_c])

    out6 = trill_guard.apply_trill_damping(raw, seq6, penalty=1.0, max_penalty=2.5)
    assert out6[l_c] == pytest.approx(raw[l_c] - 2.5)

    # Short logits array (next_code >= shape[0]) safely no-ops
    short_logits = np.zeros((10,), dtype=np.float32)  # l_c == 64 >= 10
    assert (
        trill_guard.apply_trill_damping(short_logits, seq4, penalty=1.0) is short_logits
    )
    short_inp = short_logits.copy()
    trill_guard.apply_trill_damping_inplace(short_inp, seq4, penalty=1.0)
    np.testing.assert_array_equal(short_inp, short_logits)

    # Exact Klein-4 mirror equivariance across all 4 mirror symmetries & panel pairs
    rng = np.random.default_rng(7)
    rand_logits = rng.standard_normal(s2_const.N_ARROW_CLASSES).astype(np.float32)
    for pair in ((l_c, r_c), (l_c, u_c), (d_c, u_c), (d_c, r_c)):
        seq_p = [pair[0], pair[1], pair[0], pair[1], pair[0]]
        base_out = trill_guard.apply_trill_damping(
            rand_logits, seq_p, penalty=1.25, min_run=4, max_penalty=4.0
        )
        for m in s2_const.MIRROR_MODES:
            perm = s2_const.MIRROR_TABLES[m]
            mirrored_logits = rand_logits[perm]
            mirrored_seq = [int(perm[c]) for c in seq_p]
            mirrored_out = trill_guard.apply_trill_damping(
                mirrored_logits, mirrored_seq, penalty=1.25, min_run=4, max_penalty=4.0
            )
            np.testing.assert_array_equal(mirrored_out, base_out[perm])


def test_trill_guard_scalar_batched_sampling_batch_and_lookahead_parity() -> None:
    l_c, d_c, u_c, r_c = _code("1000"), _code("0100"), _code("0010"), _code("0001")
    trill_seq = [l_c, r_c, l_c, r_c, l_c]  # run_len=5 -> next_code=r_c, 2x penalty
    clean_seq = [l_c, d_c, u_c, r_c, l_c]
    raw = np.linspace(-1.0, 1.0, s2_const.N_ARROW_CLASSES, dtype=np.float32)

    t_idx = len(trill_seq)
    beats = np.arange(t_idx + 1, dtype=np.float64) * 0.5
    times = np.arange(t_idx + 1, dtype=np.float64) * 0.25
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
    hold_mat = np.zeros((3, 4), dtype=np.float32)

    # Scalar score_step_logits vs batched score_step_logits_batched parity
    with sampling.trill_guard_scope(penalty=0.75, min_run=4, max_penalty=3.0):
        scalar_out = sampling.score_step_logits(
            raw,
            generated=trill_seq,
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
        batched_scope = sampling_batch_scoring.score_step_logits_batched(
            np.stack([raw, raw, raw], axis=0),
            row_indices=np.array([0, 1, 2], dtype=np.int64),
            ref_charts=cast(Any, [ch, ch, ch]),
            t=t_idx,
            rate_ctrls=[None, None, None],
            generated_lists=[list(trill_seq), list(clean_seq), list(trill_seq)],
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
            tracker=sbs.BatchStepTracker(3),
            trill_penalty=None,
        )
        np.testing.assert_allclose(batched_scope[0], scalar_out, atol=1e-6)
        assert scalar_out[r_c] == pytest.approx(raw[r_c] - 1.5)
        np.testing.assert_allclose(batched_scope[1], raw, atol=1e-6)

        # Explicit per-row trill_penalty=0.0 overrides active scope
        batched_ovr = sampling_batch_scoring.score_step_logits_batched(
            np.stack([raw, raw, raw], axis=0),
            row_indices=np.array([0, 1, 2], dtype=np.int64),
            ref_charts=cast(Any, [ch, ch, ch]),
            t=t_idx,
            rate_ctrls=[None, None, None],
            generated_lists=[list(trill_seq), list(trill_seq), list(trill_seq)],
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
            tracker=sbs.BatchStepTracker(3),
            trill_penalty=np.array([0.0, 0.75, 2.0], dtype=np.float64),
        )
        np.testing.assert_allclose(batched_ovr[0], raw, atol=1e-6)
        assert batched_ovr[1, r_c] == pytest.approx(raw[r_c] - 1.5)
        assert batched_ovr[2, r_c] == pytest.approx(raw[r_c] - 3.0)  # capped at 3.0

        # Invalid per-row trill_penalty (negative, NaN, Inf, bool) raises ValueError
        for bad_arr in (
            np.array([-0.1], dtype=np.float64),
            np.array([float("nan")], dtype=np.float64),
            np.array([float("inf")], dtype=np.float64),
            np.array([True], dtype=bool),
        ):
            with pytest.raises(ValueError, match="trill_penalty"):
                sampling_batch_scoring.score_step_logits_batched(
                    np.stack([raw], axis=0),
                    row_indices=np.array([0], dtype=np.int64),
                    ref_charts=cast(Any, [ch]),
                    t=t_idx,
                    rate_ctrls=[None],
                    generated_lists=[list(trill_seq)],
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
                    trill_penalty=bad_arr,
                )

    # Zero max_penalty scope disables batched trill damping even with row penalty > 0
    with sampling.trill_guard_scope(penalty=0.0, max_penalty=0.0):
        zero_cap_out = sampling_batch_scoring.score_step_logits_batched(
            np.stack([raw], axis=0),
            row_indices=np.array([0], dtype=np.int64),
            ref_charts=cast(Any, [ch]),
            t=t_idx,
            rate_ctrls=[None],
            generated_lists=[list(trill_seq)],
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
            trill_penalty=np.array([1.5], dtype=np.float64),
        )
    np.testing.assert_allclose(zero_cap_out[0], raw, atol=1e-6)

    # sample_step_and_advance_state_batched inherits ambient trill_guard_scope
    # when trill_penalty=0.0 (default) while honoring row_decoding={"trill_penalty": 0.0}
    ens_logits = np.full((2, s2_const.N_ARROW_CLASSES), -5.0, dtype=np.float32)
    ens_logits[:, r_c] = 1.0  # would continue trill (run 5 -> 2x penalty)
    ens_logits[:, u_c] = 0.0  # breaks trill
    gen_step = [list(trill_seq), list(trill_seq)]
    prep = SimpleNamespace(
        real_b_cnt=2,
        ref_charts=[ch, ch],
        generated_codes_pad=np.zeros((2, 8), dtype=np.int64),
        consec_du_pad=np.zeros((2, 9), dtype=np.int64),
    )
    with sampling.trill_guard_scope(penalty=1.0):
        sampling_batch.sample_step_and_advance_state_batched(
            prep,
            t_idx,
            ens_logits_np=ens_logits,
            active_mask=np.array([True, True]),
            is_last_arr=np.array([False, False]),
            rngs=[np.random.default_rng(0), np.random.default_rng(1)],
            rate_ctrls=[None, None],
            generated_lists=gen_step,
            prev_tok_np=np.array([[l_c], [l_c]], dtype=np.int64),
            consec_du_hists=[[0], [0]],
            holding_mat=np.zeros((2, 4), dtype=np.float32),
            last_active_mat=np.zeros((2, 4), dtype=np.float64),
            has_active_mat=np.zeros((2, 4), dtype=bool),
            foot_states=[hold_state.FootStanceState(), hold_state.FootStanceState()],
            legal_np=np.stack([legal_mask, legal_mask], axis=0),
            crossed_full_np=np.zeros((2, s2_const.N_ARROW_CLASSES), dtype=np.float32),
            greedy=True,
            temperature=1.0,
            top_p=1.0,
            kind_preserving_top_p=True,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            hold_chain_penalty=0.0,
            crossover_penalty=0.0,
            doublestep_penalty=0.0,
            row_decoding=[{"trill_penalty": 0.0}, None],
        )
    # Row 0 overrides to 0.0 -> picks r_c; Row 1 inherits ambient scope 1.0 -> picks u_c
    assert gen_step[0][-1] == r_c
    assert gen_step[1][-1] == u_c

    # Lookahead helper and score_chart_step_logprobs parity (None, 0.0, explicit)
    assert hold_lookahead_state.beam_row_trill_penalty_override(None) is None
    assert hold_lookahead_state.beam_row_trill_penalty_override({}) is None
    assert hold_lookahead_state.beam_row_trill_penalty_override(
        {"trill_penalty": 1.25}
    ) == pytest.approx(1.25)
    with sampling.trill_guard_scope(penalty=0.75, min_run=4, max_penalty=3.0):
        lp_ambient, _ = hold_lookahead_state.score_chart_step_logprobs(
            raw,
            chart=ch,
            t_idx=t_idx,
            n_steps=t_idx + 1,
            generated=trill_seq,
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
            trill_penalty=None,
            precomputed_legal_mask=legal_mask,
        )
        lp_zero, _ = hold_lookahead_state.score_chart_step_logprobs(
            raw,
            chart=ch,
            t_idx=t_idx,
            n_steps=t_idx + 1,
            generated=trill_seq,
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
            trill_penalty=0.0,
            precomputed_legal_mask=legal_mask,
        )
        lp_pen, _ = hold_lookahead_state.score_chart_step_logprobs(
            raw,
            chart=ch,
            t_idx=t_idx,
            n_steps=t_idx + 1,
            generated=trill_seq,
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
            trill_penalty=0.75,
            precomputed_legal_mask=legal_mask,
        )
    np.testing.assert_allclose(lp_ambient, lp_pen, atol=1e-6)
    assert float(
        (lp_zero[r_c] - lp_zero[u_c]) - (lp_pen[r_c] - lp_pen[u_c])
    ) == pytest.approx(1.5, abs=1e-5)


def test_run_serial_fallback_scopes_per_row_trill_penalty() -> None:
    seen: list[tuple[float, int, float]] = []

    def _fake_gen(*args: Any, **kwargs: Any) -> np.ndarray:
        del args, kwargs
        cfg = sampling.get_active_trill_guard()
        seen.append((cfg.penalty, cfg.min_run, cfg.max_penalty))
        return np.array([0], dtype=np.int64)

    prep = SimpleNamespace(
        real_nonempty=[0, 1, 2],
        chart_variants_per_chart=[[], [], []],
        results=[
            np.array([], dtype=np.int64),
            np.array([], dtype=np.int64),
            np.array([], dtype=np.int64),
        ],
        resolved_seeds=[42, 42, 42],
        real_n_total=3,
    )
    with (
        sampling.trill_guard_scope(penalty=0.5, min_run=5, max_penalty=4.0),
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
            blend_mode="probs",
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
            per_chart_decoding=[{"trill_penalty": 1.25}, {"trill_penalty": 0.0}, None],
        )
    assert seen == [(1.25, 5, 4.0), (0.0, 5, 4.0), (0.5, 5, 4.0)]


def test_hold_lookahead_batched_forwards_row_trill_penalty() -> None:
    la_trill_seen: list[tuple[int, float | None]] = []
    orig_score_lp = hold_lookahead_state.score_chart_step_logprobs

    def _spy_score_lp(*args: Any, **kwargs: Any) -> tuple[np.ndarray, np.ndarray]:
        la_trill_seen.append((int(kwargs["t_idx"]), kwargs.get("trill_penalty")))
        return orig_score_lp(*args, **kwargs)

    l_c, r_c, hs_l = _code("1000"), _code("0001"), _code("2000")
    la_ch = SimpleNamespace(
        beats=np.arange(6, dtype=np.float64) * 0.5,
        times_sec=np.arange(6, dtype=np.float64) * 0.25,
        delta_beat_next=np.full((6,), 0.5, dtype=np.float64),
        s1_slot_probs=None,
        s1_hold_start_probs=None,
        s1_hold_end_probs=None,
        s1_jump_probs=None,
        stage2a_posteriors=None,
        motif_chart=None,
    )
    la_prep = SimpleNamespace(
        real_b_cnt=1,
        ref_charts=[la_ch],
        n_steps_arr=np.array([6], dtype=np.int64),
        member_prepared=[{"dyn_cache": {}}],
        bucket_len=8,
        amp_dtype=None,
        act_dtype=torch.float32,
        compile_step=False,
        compile_step_inductor=False,
    )
    # Give top-2 distinct next hold states (r_c tap vs hs_l hold-start) so
    # should_trigger_lookahead returns True and exercises rollout step tau=5!
    root_logits = np.full((1, s2_const.N_ARROW_CLASSES), -8.0, dtype=np.float32)
    root_logits[0, r_c] = 1.0
    root_logits[0, hs_l] = 0.9

    def _fake_beam_step(
        prep: Any, tau: int, **kwargs: Any
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]], None]:
        del prep, tau
        n_beams = len(kwargs["beam_orig_b"])
        return (
            np.zeros((n_beams, s2_const.N_ARROW_CLASSES), dtype=np.float32),
            np.ones((n_beams, s2_const.N_ARROW_CLASSES), dtype=bool),
            np.zeros((n_beams, s2_const.N_ARROW_CLASSES), dtype=np.float32),
            [{}],
            None,
        )

    with (
        mock.patch.object(
            hold_lookahead_state,
            "score_chart_step_logprobs",
            side_effect=_spy_score_lp,
            autospec=True,
        ),
        mock.patch.object(
            hold_lookahead_runner_pool,
            "init_lookahead_beam_caches_and_runners",
            return_value=([{}], None, None),
            autospec=True,
        ),
        mock.patch.object(
            hold_lookahead_beam_step,
            "step_batched_beam_ensemble_logits",
            side_effect=_fake_beam_step,
            autospec=True,
        ),
    ):
        decisions = hold_lookahead_batched.resolve_batched_lookahead_choices(
            cast(Any, la_prep),
            4,
            ens_logits_np=root_logits,
            active_mask=np.array([True]),
            is_last_arr=np.array([False]),
            rate_ctrls=[None],
            generated_lists=[[l_c, r_c, l_c, r_c]],
            consec_du_hists=[[0, 0, 0, 0, 0]],
            holding_mat=np.zeros((1, 4), dtype=np.float32),
            last_active_mat=np.zeros((1, 4), dtype=np.float64),
            has_active_mat=np.zeros((1, 4), dtype=bool),
            foot_states=[hold_state.FootStanceState()],
            legal_np=np.ones((1, s2_const.N_ARROW_CLASSES), dtype=bool),
            crossed_full_np=np.zeros((1, s2_const.N_ARROW_CLASSES), dtype=np.float32),
            meta_hidden_next=None,
            weights=[1.0],
            weights_t=torch.tensor([1.0]),
            blend_mode="probs",
            meta_stacker=None,
            device=torch.device("cpu"),
            need_crossed_mask=False,
            hold_lookahead=1,
            mbr_beam=2,
            mbr_use_marginal=True,
            hold_lookahead_margin=0.0,
            diverse_hold_states=False,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            hold_chain_penalty=0.0,
            crossover_penalty=0.0,
            doublestep_penalty=0.0,
            s1_hold_prior_alpha=0.0,
            s1_hold_prior_center=0.25,
            note_kind_temperature=1.0,
            row_decoding=[{"trill_penalty": 1.25}],
        )
    assert 0 in decisions
    # Both initial step t=4 AND both rollout beams at tau=5 receive trill_penalty=1.25
    assert la_trill_seen == [
        (4, pytest.approx(1.25)),
        (5, pytest.approx(1.25)),
        (5, pytest.approx(1.25)),
    ]
