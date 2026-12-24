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
from stepcovnet.stage2.evaluation.sampling import cycle_guard


def _code(pattern: str) -> int:
    digits = np.array([int(ch) for ch in pattern], dtype=s2_const.ARROW_TO_DIGITS.dtype)
    matches = np.flatnonzero(np.all(digits == s2_const.ARROW_TO_DIGITS, axis=-1))
    assert matches.size == 1
    return int(matches[0])


def test_public_only_all_exports() -> None:
    assert all(not name.startswith("_") for name in cycle_guard.__all__)
    for name in cycle_guard.__all__:
        assert name in sampling.__all__
        assert hasattr(sampling, name)


def test_cycle_validators_and_scope() -> None:
    assert cycle_guard.validate_cycle_penalty(0.0) == 0.0
    assert cycle_guard.validate_cycle_penalty(1.25) == pytest.approx(1.25)
    for bad in (
        -0.1,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        np.bool_(True),
    ):
        with pytest.raises(ValueError, match="cycle_penalty"):
            cycle_guard.validate_cycle_penalty(cast(Any, bad))

    assert cycle_guard.validate_cycle_max_penalty(0.0) == 0.0
    assert cycle_guard.validate_cycle_max_penalty(5.0) == pytest.approx(5.0)
    for bad in (-1.0, float("nan"), float("inf"), True, False, np.bool_(True)):
        with pytest.raises(ValueError, match="cycle_max_penalty"):
            cycle_guard.validate_cycle_max_penalty(cast(Any, bad))

    assert cycle_guard.validate_cycle_period_bounds(3, 16) == (3, 16)
    assert cycle_guard.validate_cycle_period_bounds(
        int(np.int64(4)), int(np.int64(8))
    ) == (4, 8)
    for bad_lo, bad_hi in ((2, 8), (True, 8), (3.5, 8), (4, 3), (4, False), (4, 8.5)):
        with pytest.raises(ValueError, match="cycle_"):
            cycle_guard.validate_cycle_period_bounds(
                cast(Any, bad_lo), cast(Any, bad_hi)
            )

    assert cycle_guard.validate_cycle_min_run(4) == 4
    for bad in (3, 0, -1, 4.5, True, False):
        with pytest.raises(ValueError, match="cycle_min_run"):
            cycle_guard.validate_cycle_min_run(cast(Any, bad))

    assert cycle_guard.validate_cycle_min_extra(1) == 1
    for bad in (0, -2, 1.5, True, False):
        with pytest.raises(ValueError, match="cycle_min_extra"):
            cycle_guard.validate_cycle_min_extra(cast(Any, bad))

    assert not sampling.get_active_cycle_guard().is_active
    with sampling.cycle_guard_scope(
        penalty=1.0,
        min_period=4,
        max_period=12,
        min_run=10,
        min_extra=5,
        max_penalty=4.0,
    ) as cfg:
        assert cfg.is_active
        assert sampling.get_active_cycle_guard() == cfg
        with sampling.cycle_guard_scope(penalty=1.0, max_penalty=0.0) as zero_cap:
            assert not zero_cap.is_active
        assert sampling.get_active_cycle_guard() == cfg
        with (
            pytest.raises(RuntimeError, match="boom"),
            sampling.cycle_guard_scope(penalty=2.0),
        ):
            assert sampling.get_active_cycle_guard().penalty == pytest.approx(2.0)
            raise RuntimeError("boom")
        assert sampling.get_active_cycle_guard() == cfg
    assert not sampling.get_active_cycle_guard().is_active


def test_detect_periodic_cycle_continuations_and_exclusions() -> None:
    l_c, d_c, u_c, r_c = _code("1000"), _code("0100"), _code("0010"), _code("0001")
    # Short history below min_run returns empty
    assert (
        cycle_guard.detect_periodic_cycle_continuations([l_c, d_c, u_c, r_c] * 2) == {}
    )

    # Exact period-8 candle loop of length 14 (trigger(8)=max(12, 8+6)=14): excess=1
    motif8 = [r_c, u_c, d_c, l_c, r_c, d_c, u_c, l_c]
    seq14 = motif8 + motif8[:6]
    assert cycle_guard.detect_periodic_cycle_continuations(seq14) == {motif8[6]: 1}
    # At length 15: excess=2 on motif8[7]
    seq15 = motif8 + motif8[:7]
    assert cycle_guard.detect_periodic_cycle_continuations(seq15) == {motif8[7]: 2}
    # At length 24 (3 full periods): both p=8 (excess=11) and p=16 (trigger=22, excess=3)
    # predict motif8[0]; max excess wins (=11).
    seq24 = motif8 * 3
    assert cycle_guard.detect_periodic_cycle_continuations(seq24) == {motif8[0]: 11}

    # Exact period-3 (odd) and period-4 (even) loops of length 12: excess=1
    motif3 = [l_c, d_c, u_c]
    assert cycle_guard.detect_periodic_cycle_continuations(motif3 * 4) == {motif3[0]: 1}
    motif4 = [l_c, d_c, u_c, r_c]
    assert cycle_guard.detect_periodic_cycle_continuations(motif4 * 3) == {motif4[0]: 1}

    # Broken prefix (only 13 steps of p=8 after a different start) does not fire
    seq_short = [u_c] + motif8 + motif8[:5]
    assert cycle_guard.detect_periodic_cycle_continuations(seq_short) == {}

    # Degenerate constant period-1 jack and pure period-2 trill are excluded
    assert cycle_guard.detect_periodic_cycle_continuations([l_c] * 20) == {}
    assert cycle_guard.detect_periodic_cycle_continuations([l_c, r_c] * 10) == {}

    # Out-of-range next_code is ignored safely
    bad_seq = [256, d_c, u_c, r_c] * 3
    assert cycle_guard.detect_periodic_cycle_continuations(bad_seq) == {}

    # Short sequence where n >= min_run but n < trigger(p) for larger p hits skip
    assert (
        cycle_guard.detect_periodic_cycle_continuations(
            motif8 + motif8[:4], min_period=8, max_period=12, min_run=12, min_extra=6
        )
        == {}
    )


def test_apply_cycle_damping_progressive_cap_and_klein4_equivariance() -> None:
    l_c, d_c, u_c, r_c = _code("1000"), _code("0100"), _code("0010"), _code("0001")
    motif8 = [r_c, u_c, d_c, l_c, r_c, d_c, u_c, l_c]
    seq14 = motif8 + motif8[:6]
    seq15 = motif8 + motif8[:7]
    seq20 = motif8 * 2 + motif8[:4]
    raw = np.linspace(-1.5, 1.5, s2_const.N_ARROW_CLASSES, dtype=np.float32)

    # Default inactive / zero max_penalty / short history are exact no-ops
    assert cycle_guard.apply_cycle_damping(raw, seq14) is raw
    assert (
        cycle_guard.apply_cycle_damping(raw, seq14, penalty=1.0, max_penalty=0.0) is raw
    )
    assert cycle_guard.apply_cycle_damping(raw, motif8, penalty=1.0) is raw
    assert cycle_guard.apply_cycle_damping(raw, [l_c] * 16, penalty=1.0) is raw
    # Truncated logits vector skips out-of-bounds target code cleanly
    tiny = np.zeros((1,), dtype=np.float32)
    assert cycle_guard.apply_cycle_damping(tiny, seq14, penalty=1.0) is tiny
    tiny_inp = tiny.copy()
    cycle_guard.apply_cycle_damping_inplace(tiny_inp, seq14, penalty=1.0)
    np.testing.assert_array_equal(tiny_inp, tiny)

    # Progressive scaling and cap
    out14 = cycle_guard.apply_cycle_damping(raw, seq14, penalty=1.25, max_penalty=3.0)
    assert out14[motif8[6]] == pytest.approx(raw[motif8[6]] - 1.25)
    out15 = cycle_guard.apply_cycle_damping(raw, seq15, penalty=1.25, max_penalty=3.0)
    assert out15[motif8[7]] == pytest.approx(raw[motif8[7]] - 2.50)
    out20 = cycle_guard.apply_cycle_damping(raw, seq20, penalty=1.25, max_penalty=3.0)
    assert out20[motif8[4]] == pytest.approx(raw[motif8[4]] - 3.0)

    # In-place matches out-of-place bit-exact
    inp = raw.copy()
    cycle_guard.apply_cycle_damping_inplace(inp, seq14, penalty=1.25, max_penalty=3.0)
    np.testing.assert_array_equal(inp, out14)
    inp_noop = raw.copy()
    cycle_guard.apply_cycle_damping_inplace(inp_noop, seq14)
    np.testing.assert_array_equal(inp_noop, raw)

    # Exact Klein-4 mirror equivariance across all 4 group elements
    for m in s2_const.MIRROR_MODES:
        perm = s2_const.MIRROR_TABLES[m]
        mir_seq = [int(perm[c]) for c in seq15]
        mir_raw = raw[perm]
        mir_out = cycle_guard.apply_cycle_damping(
            mir_raw, mir_seq, penalty=1.5, max_penalty=4.0
        )
        ref_out = cycle_guard.apply_cycle_damping(
            raw, seq15, penalty=1.5, max_penalty=4.0
        )
        np.testing.assert_array_equal(mir_out, ref_out[perm])


def test_single_vs_batched_cycle_guard_parity_and_validation() -> None:
    l_c, d_c, u_c, r_c = _code("1000"), _code("0100"), _code("0010"), _code("0001")
    motif8 = [r_c, u_c, d_c, l_c, r_c, d_c, u_c, l_c]
    seq14 = motif8 + motif8[:6]
    raw = np.linspace(-1.0, 1.0, s2_const.N_ARROW_CLASSES, dtype=np.float32)

    with sampling.cycle_guard_scope(penalty=1.5):
        single = sampling.score_step_logits(
            raw,
            generated=seq14,
            holding=np.zeros(4, dtype=np.float32),
            is_last_step=False,
            hold_start_bias=0.0,
            enforce_validity=False,
            repetition_penalty_base=1.0,
            hold_chain_penalty=0.0,
            streak_penalty=0.0,
        )

    ch = SimpleNamespace(
        beats=np.arange(16, dtype=np.float64) * 0.5,
        times_sec=np.arange(16, dtype=np.float64) * 0.25,
        s1_slot_probs=None,
        s1_hold_start_probs=None,
        s1_hold_end_probs=None,
        s1_jump_probs=None,
        stage2a_posteriors=None,
    )
    tracker = sbs.BatchStepTracker(2)
    z2 = np.zeros(2, dtype=np.float64)
    scored_b = sampling_batch_scoring.score_step_logits_batched(
        np.stack([raw, raw], axis=0),
        row_indices=np.array([0, 1], dtype=np.int64),
        ref_charts=[ch, ch],
        t=14,
        rate_ctrls=[None, None],
        generated_lists=[seq14, seq14],
        holding_mat=np.zeros((2, 4), dtype=np.float32),
        is_last_arr=np.array([False, False]),
        foot_states=[hold_state.FootStanceState(), hold_state.FootStanceState()],
        legal_np=np.ones((2, s2_const.N_ARROW_CLASSES), dtype=bool),
        crossed_full_np=np.zeros((2, s2_const.N_ARROW_CLASSES), dtype=np.float32),
        hold_start_bias=z2,
        enforce_validity=False,
        repetition_penalty_base=np.ones(2, dtype=np.float64),
        hold_chain_penalty=z2,
        crossover_penalty=z2,
        doublestep_penalty=z2,
        s1_hold_prior_alpha=z2,
        s1_hold_prior_center=np.full(2, 0.25, dtype=np.float64),
        s1_hold_prior_jump_guard=["none", "none"],
        s1_hold_end_alpha=z2,
        s1_hold_end_center=np.full(2, 0.68, dtype=np.float64),
        tracker=tracker,
        streak_penalty=0.0,
        cycle_penalty=np.array([1.5, 0.0], dtype=np.float64),
    )
    np.testing.assert_allclose(scored_b[0], single, atol=1e-6)
    np.testing.assert_allclose(scored_b[1], raw, atol=1e-6)

    # Active context scope fallback when cycle_penalty=None
    with sampling.cycle_guard_scope(penalty=1.5):
        scored_ctx = sampling_batch_scoring.score_step_logits_batched(
            np.stack([raw], axis=0),
            row_indices=np.array([0], dtype=np.int64),
            ref_charts=[ch],
            t=14,
            rate_ctrls=[None],
            generated_lists=[seq14],
            holding_mat=np.zeros((1, 4), dtype=np.float32),
            is_last_arr=np.array([False]),
            foot_states=[hold_state.FootStanceState()],
            legal_np=np.ones((1, s2_const.N_ARROW_CLASSES), dtype=bool),
            crossed_full_np=np.zeros((1, s2_const.N_ARROW_CLASSES), dtype=np.float32),
            hold_start_bias=np.zeros(1, dtype=np.float64),
            enforce_validity=False,
            repetition_penalty_base=np.ones(1, dtype=np.float64),
            hold_chain_penalty=np.zeros(1, dtype=np.float64),
            crossover_penalty=np.zeros(1, dtype=np.float64),
            doublestep_penalty=np.zeros(1, dtype=np.float64),
            s1_hold_prior_alpha=np.zeros(1, dtype=np.float64),
            s1_hold_prior_center=np.full(1, 0.25, dtype=np.float64),
            s1_hold_prior_jump_guard=["none"],
            s1_hold_end_alpha=np.zeros(1, dtype=np.float64),
            s1_hold_end_center=np.full(1, 0.68, dtype=np.float64),
            tracker=sbs.BatchStepTracker(1),
            streak_penalty=0.0,
            cycle_penalty=None,
        )
    np.testing.assert_allclose(scored_ctx[0], single, atol=1e-6)

    # Invalid batched cycle_penalty arrays rejected
    for bad_arr in (
        np.array([True], dtype=bool),
        np.array([-0.5], dtype=np.float64),
        np.array([float("nan")], dtype=np.float64),
    ):
        with pytest.raises(ValueError, match="cycle_penalty"):
            sampling_batch_scoring.score_step_logits_batched(
                np.stack([raw], axis=0),
                row_indices=np.array([0], dtype=np.int64),
                ref_charts=[ch],
                t=14,
                rate_ctrls=[None],
                generated_lists=[seq14],
                holding_mat=np.zeros((1, 4), dtype=np.float32),
                is_last_arr=np.array([False]),
                foot_states=[hold_state.FootStanceState()],
                legal_np=np.ones((1, s2_const.N_ARROW_CLASSES), dtype=bool),
                crossed_full_np=np.zeros(
                    (1, s2_const.N_ARROW_CLASSES), dtype=np.float32
                ),
                hold_start_bias=np.zeros(1, dtype=np.float64),
                enforce_validity=False,
                repetition_penalty_base=np.ones(1, dtype=np.float64),
                hold_chain_penalty=np.zeros(1, dtype=np.float64),
                crossover_penalty=np.zeros(1, dtype=np.float64),
                doublestep_penalty=np.zeros(1, dtype=np.float64),
                s1_hold_prior_alpha=np.zeros(1, dtype=np.float64),
                s1_hold_prior_center=np.full(1, 0.25, dtype=np.float64),
                s1_hold_prior_jump_guard=["none"],
                s1_hold_end_alpha=np.zeros(1, dtype=np.float64),
                s1_hold_end_center=np.full(1, 0.68, dtype=np.float64),
                tracker=sbs.BatchStepTracker(1),
                streak_penalty=0.0,
                cycle_penalty=bad_arr,
            )


def test_single_ensemble_and_lookahead_forward_row_cycle_penalty() -> None:
    assert hold_lookahead_state.beam_row_cycle_penalty_override(None) is None
    assert hold_lookahead_state.beam_row_cycle_penalty_override({}) is None
    assert hold_lookahead_state.beam_row_cycle_penalty_override(
        {"cycle_penalty": 1.25}
    ) == pytest.approx(1.25)

    seen: list[tuple[float, int, int, int, int, float]] = []

    def _fake_gen(*args: Any, **kwargs: Any) -> np.ndarray:
        del args, kwargs
        cfg = sampling.get_active_cycle_guard()
        seen.append(
            (
                cfg.penalty,
                cfg.min_period,
                cfg.max_period,
                cfg.min_run,
                cfg.min_extra,
                cfg.max_penalty,
            )
        )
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
        sampling.cycle_guard_scope(
            penalty=0.5,
            min_period=4,
            max_period=12,
            min_run=10,
            min_extra=5,
            max_penalty=4.0,
        ),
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
            per_chart_decoding=[{"cycle_penalty": 1.25}, {"cycle_penalty": 0.0}, None],
        )
    assert seen == [
        (1.25, 4, 12, 10, 5, 4.0),
        (0.0, 4, 12, 10, 5, 4.0),
        (0.5, 4, 12, 10, 5, 4.0),
    ]

    # Batched lookahead forwards per-row cycle_penalty at root and rollout steps
    la_cycle_seen: list[tuple[int, float | None]] = []
    orig_score_lp = hold_lookahead_state.score_chart_step_logprobs

    def _spy_score_lp(*args: Any, **kwargs: Any) -> tuple[np.ndarray, np.ndarray]:
        la_cycle_seen.append((int(kwargs["t_idx"]), kwargs.get("cycle_penalty")))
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
            row_decoding=[{"cycle_penalty": 1.25}],
        )
    assert 0 in decisions
    assert la_cycle_seen == [
        (4, pytest.approx(1.25)),
        (5, pytest.approx(1.25)),
        (5, pytest.approx(1.25)),
    ]


def test_batched_step_sampling_forwards_cycle_penalty() -> None:
    seen: list[np.ndarray | None] = []
    orig_score = sampling_batch.score_step_logits_batched

    def _spy(*args: Any, **kwargs: Any) -> np.ndarray:
        seen.append(kwargs.get("cycle_penalty"))
        return orig_score(*args, **kwargs)

    ch = SimpleNamespace(
        beats=np.arange(4, dtype=np.float64) * 0.5,
        times_sec=np.arange(4, dtype=np.float64) * 0.25,
        s1_slot_probs=None,
        s1_hold_start_probs=None,
        s1_hold_end_probs=None,
        s1_jump_probs=None,
        stage2a_posteriors=None,
    )
    prep = SimpleNamespace(
        real_b_cnt=2,
        ref_charts=[ch, ch],
        generated_codes_pad=np.zeros((2, 4), dtype=np.int64),
        consec_du_pad=np.zeros((2, 5), dtype=np.int64),
    )
    with mock.patch.object(
        sampling_batch, "score_step_logits_batched", side_effect=_spy, autospec=True
    ):
        sampling_batch.sample_step_and_advance_state_batched(
            cast(Any, prep),
            0,
            ens_logits_np=np.zeros((2, s2_const.N_ARROW_CLASSES), dtype=np.float32),
            active_mask=np.array([True, True]),
            is_last_arr=np.array([False, False]),
            rate_ctrls=[None, None],
            generated_lists=[[], []],
            prev_tok_np=np.zeros((2, 1), dtype=np.int64),
            consec_du_hists=[[0], [0]],
            holding_mat=np.zeros((2, 4), dtype=np.float32),
            last_active_mat=np.zeros((2, 4), dtype=np.float64),
            has_active_mat=np.zeros((2, 4), dtype=bool),
            foot_states=[hold_state.FootStanceState(), hold_state.FootStanceState()],
            legal_np=np.ones((2, s2_const.N_ARROW_CLASSES), dtype=bool),
            crossed_full_np=np.zeros((2, s2_const.N_ARROW_CLASSES), dtype=np.float32),
            rngs=[np.random.default_rng(0), np.random.default_rng(1)],
            greedy=True,
            temperature=1.0,
            top_p=1.0,
            kind_preserving_top_p=True,
            hold_start_bias=0.0,
            enforce_validity=False,
            repetition_penalty_base=1.0,
            hold_chain_penalty=0.0,
            crossover_penalty=0.0,
            doublestep_penalty=0.0,
            s1_hold_prior_alpha=0.0,
            s1_hold_prior_center=0.25,
            cycle_penalty=0.75,
            row_decoding=[{"cycle_penalty": 1.25}, None],
        )
    assert len(seen) == 1
    assert seen[0] is not None
    np.testing.assert_allclose(seen[0], [1.25, 0.75])
