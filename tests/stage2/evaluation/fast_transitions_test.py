from __future__ import annotations

import numpy as np

from stepcovnet.stage2 import constants
from stepcovnet.stage2.evaluation import sampling


def _code(row: str) -> int:
    digits = np.array([int(ch) for ch in row], dtype=constants.ARROW_TO_DIGITS.dtype)
    matches = np.flatnonzero(np.all(digits == constants.ARROW_TO_DIGITS, axis=-1))
    assert matches.size == 1
    return int(matches[0])


def _mirror_lr(row: str) -> str:
    return row[3] + row[1] + row[2] + row[0]


def _mirror_ud(row: str) -> str:
    return row[0] + row[2] + row[1] + row[3]


def test_fast_jack_guard_penalizes_rapid_same_panel_only() -> None:
    logits = np.zeros((constants.N_ARROW_CLASSES,), dtype=np.float32)
    times = np.array([1.000, 1.160], dtype=np.float64)  # 160ms < 180ms
    out = sampling.apply_fast_transition_guards(
        logits,
        [_code("0010")],
        times,
        1,
        fast_jack_penalty=2.0,
        fast_jump_overlap_penalty=0.0,
    )
    assert out[_code("0010")] == -2.0
    assert out[_code("0020")] == -2.0
    assert out[_code("0100")] == 0.0
    assert out[_code("1000")] == 0.0
    assert out[_code("0011")] == 0.0  # jump untouched by fast_jack_penalty alone

    # Slow spacing (>= 180ms) must remain completely untouched
    slow_times = np.array([1.000, 1.200], dtype=np.float64)
    out_slow = sampling.apply_fast_transition_guards(
        logits,
        [_code("0010")],
        slow_times,
        1,
        fast_jack_penalty=2.0,
        fast_jump_overlap_penalty=2.0,
    )
    np.testing.assert_array_equal(out_slow, logits)


def _group_lse(logits: np.ndarray, mask: np.ndarray) -> float:
    vals = logits[mask].astype(np.float64)
    m = float(np.max(vals))
    return m + float(np.log(np.sum(np.exp(vals - m))))


def test_fast_jump_overlap_guard_targets_overlapping_edges_only() -> None:
    logits = np.zeros((constants.N_ARROW_CLASSES,), dtype=np.float32)
    times = np.array([1.000, 1.170], dtype=np.float64)  # 170ms < 180ms
    pure_jump_m = constants.IS_JUMP_CLASS & ~constants.IS_HOLD_CLASS

    # Case A: single press -> overlapping jump penalized by 2.5 vs disjoint jump,
    # total P(jump) preserved via kind-preserving logsumexp, single taps untouched.
    lse_j_before = _group_lse(logits, pure_jump_m)
    out_a = sampling.apply_fast_transition_guards(
        logits,
        [_code("1000")],
        times,
        1,
        fast_jack_penalty=0.0,
        fast_jump_overlap_penalty=2.5,
    )
    assert np.isclose(_group_lse(out_a, pure_jump_m), lse_j_before, atol=1e-5)
    assert np.isclose(out_a[_code("0101")] - out_a[_code("1001")], 2.5, atol=1e-5)
    assert np.isclose(out_a[_code("0011")] - out_a[_code("1100")], 2.5, atol=1e-5)
    assert out_a[_code("0001")] == 0.0
    assert out_a[_code("1000")] == 0.0

    # Case B: jump -> overlapping single presses penalized by 2.5 vs disjoint presses,
    # total P(single tap) preserved, jump->jump and pure hold releases untouched.
    lse_t_before = _group_lse(logits, constants.IS_SINGLE_TAP_CLASS)
    out_b = sampling.apply_fast_transition_guards(
        logits,
        [_code("0110")],
        times,
        1,
        fast_jack_penalty=0.0,
        fast_jump_overlap_penalty=2.5,
    )
    assert np.isclose(
        _group_lse(out_b, constants.IS_SINGLE_TAP_CLASS), lse_t_before, atol=1e-5
    )
    assert np.isclose(out_b[_code("1000")] - out_b[_code("0100")], 2.5, atol=1e-5)
    assert np.isclose(out_b[_code("0001")] - out_b[_code("0010")], 2.5, atol=1e-5)
    assert out_b[_code("0101")] == 0.0  # jump->jump left untouched
    assert out_b[_code("1001")] == 0.0
    assert out_b[_code("0300")] == 0.0  # pure hold release is never penalized

    # Case C: jump-overlap uses at least 180ms even when max_dt_sec=0.140 for jacks
    out_c = sampling.apply_fast_transition_guards(
        logits,
        [_code("1000")],
        times,
        1,
        fast_jack_penalty=2.0,
        fast_jump_overlap_penalty=1.5,
        max_dt_sec=0.140,
    )
    assert out_c[_code("1000")] == 0.0  # 170ms > 140ms -> jack untouched
    assert np.isclose(out_c[_code("0101")] - out_c[_code("1001")], 1.5, atol=1e-5)

    # Case D: masked-out / NaN logits do not poison group renormalization
    masked = np.full((constants.N_ARROW_CLASSES,), -1e9, dtype=np.float32)
    masked[_code("1001")] = (
        0.0  # only overlapping jump legal (no disjoint legal) -> no-op
    )
    masked[_code("0101")] = np.nan
    out_d = sampling.apply_fast_transition_guards(
        masked,
        [_code("1000")],
        times,
        1,
        fast_jack_penalty=0.0,
        fast_jump_overlap_penalty=2.0,
    )
    assert out_d[_code("1001")] == 0.0
    assert np.isnan(out_d[_code("0101")])

    # Case E: Huge finite penalty (1e39) does not overflow float32 logits to inf/NaN,
    # and float64 logits retain float64 precision.
    out_huge = sampling.apply_fast_transition_guards(
        logits.copy(),
        [_code("1000")],
        times,
        1,
        fast_jack_penalty=1e39,
        fast_jump_overlap_penalty=1e39,
    )
    assert np.all(np.isfinite(out_huge))
    f64 = np.zeros((constants.N_ARROW_CLASSES,), dtype=np.float64)
    out_f64 = sampling.apply_fast_transition_guards(
        f64,
        [_code("1000")],
        times,
        1,
        fast_jack_penalty=0.0,
        fast_jump_overlap_penalty=1.5,
    )
    assert out_f64.dtype == np.float64
    assert np.isclose(
        _group_lse(out_f64, pure_jump_m), _group_lse(f64, pure_jump_m), atol=1e-12
    )

    # Case F: Legal-mask kind preservation through score_step_logits (enforce_validity=True)
    # guarantees exact dLSE == 0 across ALL legal note-kind buckets for both hold-free
    # and active-hold states (fixes P1 illegal-class leakage in logsumexp).
    rng = np.random.default_rng(123)
    for holding_vec, prev_str in (
        ([0.0, 0.0, 0.0, 0.0], "1000"),
        ([1.0, 0.0, 0.0, 0.0], "2000"),
        ([1.0, 0.0, 0.0, 0.0], "0110"),
    ):
        holding_arr = np.array(holding_vec, dtype=np.float32)
        raw_r = rng.normal(0.0, 2.0, size=(constants.N_ARROW_CLASSES,)).astype(
            np.float32
        )
        t_fast = np.array([0.0, 0.12], dtype=np.float64)
        with sampling.fast_transition_guard_scope(
            fast_jack_penalty=0.0, fast_jump_overlap_penalty=0.0, max_dt_sec=0.14
        ):
            base_s = sampling.score_step_logits(
                raw_r.copy(),
                generated=[_code(prev_str)],
                holding=holding_arr,
                is_last_step=False,
                hold_start_bias=0.0,
                enforce_validity=True,
                repetition_penalty_base=1.0,
                times_sec=t_fast,
                t_idx=1,
            )
        with sampling.fast_transition_guard_scope(
            fast_jack_penalty=0.0, fast_jump_overlap_penalty=1.5, max_dt_sec=0.14
        ):
            fjo_s = sampling.score_step_logits(
                raw_r.copy(),
                generated=[_code(prev_str)],
                holding=holding_arr,
                is_last_step=False,
                hold_start_bias=0.0,
                enforce_validity=True,
                repetition_penalty_base=1.0,
                times_sec=t_fast,
                t_idx=1,
            )
        legal_f = base_s > -1e8
        for kind_id in range(constants.N_ACTIVE_NOTE_KINDS):
            km = legal_f & np.equal(constants.ARROW_TO_NOTE_KIND, kind_id)
            if np.any(km):
                assert np.isclose(
                    _group_lse(fjo_s, km), _group_lse(base_s, km), atol=1e-4
                ), f"kind {kind_id} drifted for holding={holding_vec} prev={prev_str}"


def test_lookback_skips_intermediate_pure_hold_release() -> None:
    logits = np.zeros((constants.N_ARROW_CLASSES,), dtype=np.float32)
    times = np.array([1.000, 1.080, 1.150], dtype=np.float64)
    out = sampling.apply_fast_transition_guards(
        logits,
        [_code("1000"), _code("0003")],
        times,
        2,
        fast_jack_penalty=1.5,
        fast_jump_overlap_penalty=2.0,
    )
    assert out[_code("1000")] == -1.5
    assert np.isclose(out[_code("0101")] - out[_code("1001")], 2.0, atol=1e-5)


def test_klein4_mirror_equivariance_and_scope_bit_exact_default() -> None:
    logits = np.zeros((constants.N_ARROW_CLASSES,), dtype=np.float32)
    times = np.array([2.000, 2.150], dtype=np.float64)
    holding = np.zeros((4,), dtype=np.float32)

    # Default inactive scope must be bit-exact unchanged
    res_default = sampling.score_step_logits(
        logits,
        generated=[_code("1000")],
        holding=holding,
        is_last_step=False,
        hold_start_bias=0.0,
        enforce_validity=False,
        repetition_penalty_base=1.0,
        times_sec=times,
        t_idx=1,
    )
    np.testing.assert_array_equal(res_default, logits)

    # Active scope: L<->R and U<->D reflections match identically
    with sampling.fast_transition_guard_scope(
        fast_jack_penalty=1.75,
        fast_jump_overlap_penalty=2.25,
    ):
        for prev_str in ("1000", "0100", "1100", "0101"):
            base_out = sampling.apply_fast_transition_guards(
                logits, [_code(prev_str)], times, 1
            )
            lr_out = sampling.apply_fast_transition_guards(
                logits, [_code(_mirror_lr(prev_str))], times, 1
            )
            ud_out = sampling.apply_fast_transition_guards(
                logits, [_code(_mirror_ud(prev_str))], times, 1
            )
            for cand_str in (
                "1000",
                "0100",
                "0010",
                "0001",
                "1001",
                "0110",
                "1100",
                "0011",
            ):
                assert base_out[_code(cand_str)] == lr_out[_code(_mirror_lr(cand_str))]
                assert base_out[_code(cand_str)] == ud_out[_code(_mirror_ud(cand_str))]


def test_fast_transitions_validation_and_empty_lookback() -> None:
    import pytest

    with pytest.raises(ValueError, match="finite and >= 0.0"):
        sampling.validate_fast_transition_penalty(-1.0, name="p")
    with (
        pytest.raises(ValueError, match="max_dt_sec"),
        sampling.fast_transition_guard_scope(max_dt_sec=0.0),
    ):
        pass
    logits = np.zeros((constants.N_ARROW_CLASSES,), dtype=np.float32)
    # Out-of-bounds t_idx and all-empty generated history return untouched.
    np.testing.assert_array_equal(
        sampling.apply_fast_transition_guards(
            logits,
            [_code("1000")],
            np.array([0.0], dtype=np.float64),
            5,
            fast_jack_penalty=2.0,
        ),
        logits,
    )
    np.testing.assert_array_equal(
        sampling.apply_fast_transition_guards(
            logits,
            [_code("0000")],
            np.array([0.0, 0.1], dtype=np.float64),
            1,
            fast_jack_penalty=2.0,
        ),
        logits,
    )
    # No-op when inactive
    np.testing.assert_array_equal(
        sampling.apply_fast_transition_guards(
            logits, [], np.array([0.0], dtype=np.float64), 0, fast_jack_penalty=0.0
        ),
        logits,
    )
    # Cover non-finite penalty, out-of-range dt (>= max_dt_sec), and inplace API.
    with pytest.raises(ValueError, match="finite and >= 0.0"):
        sampling.validate_fast_transition_penalty(float("nan"), name="p")
    with (
        pytest.raises(ValueError, match="max_dt_sec"),
        sampling.fast_transition_guard_scope(max_dt_sec=float("inf")),
    ):
        pass
    assert sampling.get_active_fast_transition_guard().is_active is False

    inplace = np.zeros((constants.N_ARROW_CLASSES,), dtype=np.float32)
    # Inactive no-op
    sampling.apply_fast_transition_guards_inplace(
        inplace, [], np.array([0.0], dtype=np.float64), 0, fast_jack_penalty=0.0
    )
    np.testing.assert_array_equal(inplace, 0.0)
    # Too slow (prev_code is None branch)
    sampling.apply_fast_transition_guards_inplace(
        inplace,
        [_code("1000")],
        np.array([0.0, 0.5], dtype=np.float64),
        1,
        fast_jack_penalty=1.5,
        fast_jump_overlap_penalty=2.0,
    )
    np.testing.assert_array_equal(inplace, 0.0)
    # Active fast single-tap -> jack + overlapping jump penalized in place
    sampling.apply_fast_transition_guards_inplace(
        inplace,
        [_code("1000")],
        np.array([0.0, 0.12], dtype=np.float64),
        1,
        fast_jack_penalty=1.5,
        fast_jump_overlap_penalty=2.0,
    )
    assert inplace[_code("1000")] == -1.5
    assert np.isclose(inplace[_code("0101")] - inplace[_code("1001")], 2.0, atol=1e-5)
    # Jump prev -> fast_jack skips single-panel penalty while kind-preserving overlap applies
    inplace_j = np.zeros((constants.N_ARROW_CLASSES,), dtype=np.float32)
    sampling.apply_fast_transition_guards_inplace(
        inplace_j,
        [_code("1100")],
        np.array([0.0, 0.12], dtype=np.float64),
        1,
        fast_jack_penalty=1.5,
        fast_jump_overlap_penalty=2.0,
    )
    assert np.isclose(
        inplace_j[_code("0001")] - inplace_j[_code("1000")], 2.0, atol=1e-5
    )
    # Only fast_jack_penalty (no overlap penalty) and vice versa
    inplace_fj = np.zeros((constants.N_ARROW_CLASSES,), dtype=np.float32)
    sampling.apply_fast_transition_guards_inplace(
        inplace_fj,
        [_code("1000")],
        np.array([0.0, 0.12], dtype=np.float64),
        1,
        fast_jack_penalty=1.25,
        fast_jump_overlap_penalty=0.0,
    )
    assert inplace_fj[_code("1000")] == -1.25
    assert inplace_fj[_code("1001")] == 0.0
    inplace_fjo = np.zeros((constants.N_ARROW_CLASSES,), dtype=np.float32)
    sampling.apply_fast_transition_guards_inplace(
        inplace_fjo,
        [_code("1000")],
        np.array([0.0, 0.12], dtype=np.float64),
        1,
        fast_jack_penalty=0.0,
        fast_jump_overlap_penalty=1.75,
    )
    assert inplace_fjo[_code("1000")] == 0.0
    assert np.isclose(
        inplace_fjo[_code("0101")] - inplace_fjo[_code("1001")], 1.75, atol=1e-5
    )
