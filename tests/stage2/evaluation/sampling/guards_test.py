from __future__ import annotations

from stepcovnet.stage2.evaluation.sampling import guards


def test_resolve_pad_crossover_band_and_deadband_validation() -> None:
    lo, hi = guards.resolve_pad_crossover_band("hard")
    assert 0.0 <= lo <= hi <= 1.0
    assert guards.validate_crossover_deadband(0.05) == 0.05


def test_guards_edge_cases_and_validation() -> None:
    import numpy as np
    import pytest

    from stepcovnet.stage2 import hold_state

    logits = np.zeros(256, dtype=np.float32)
    # apply_same_panel_streak_guard with out-of-range last_code
    assert (
        guards.apply_same_panel_streak_guard(logits, [999], penalty=1.0, soft_start=1)
        is logits
    )
    # _compute_raw_probs with all-masked and non-finite exp total
    from unittest import mock

    assert guards._compute_raw_probs(np.full(256, -1e9, dtype=np.float32)) is None
    with mock.patch.object(
        guards.np,
        "exp",
        return_value=np.full(256, np.inf, dtype=np.float64),
        autospec=True,
    ):
        assert guards._compute_raw_probs(logits) is None
    # apply_crossover_penalty validation & negative bonus with no candidates
    with pytest.raises(ValueError, match="finite"):
        guards.apply_crossover_penalty(
            logits, hold_state.FootStanceState(), penalty=float("nan")
        )
    fs_held = hold_state.FootStanceState(
        held_owner=((0, "L"),), prev_panel=1, last_foot="L"
    )
    assert (
        guards.apply_crossover_penalty(
            np.full(256, -1e9, dtype=np.float32),
            fs_held,
            penalty=-0.5,
            min_raw_prob=0.9,
        )
        is not None
    )
    # Negative crossover_penalty with held_owner using valid_action_mask + out-of-range owner
    fs_oob = hold_state.FootStanceState(held_owner=((9, "L"),))
    out_oob = guards.apply_crossover_penalty(
        logits, fs_oob, penalty=-0.5, min_raw_prob=0.0
    )
    assert out_oob.shape == (256,)
    assert (
        guards.apply_doublestep_penalty(
            logits, hold_state.FootStanceState(), penalty=0.0
        )
        is logits
    )


def test_doublestep_penalty_guards_fast_hold_coincident_jacks_klein4() -> None:
    """Fast (<180ms) same-panel repeat while opposite foot is held is penalized cleanly."""
    import numpy as np
    import pytest

    from stepcovnet.stage2 import constants, hold_state

    # Left foot holds D (panel 1); Right foot just stepped L (panel 0) at t=1.000.
    fs = hold_state.FootStanceState(
        last_foot="R",
        foot_l_panel=1,
        foot_r_panel=0,
        held_owner=((1, "L"),),
        prev_panel=0,
        prev_single_time=1.000,
    )
    logits = np.zeros(256, dtype=np.float32)
    # Slow interval (250ms >= 180ms): L (64) stays unpenalized, U (4) is penalized.
    out_slow = guards.apply_doublestep_penalty(
        logits, fs, penalty=3.0, step_time_sec=1.250
    )
    assert float(out_slow[64]) == pytest.approx(0.0)
    assert float(out_slow[4]) == pytest.approx(-3.0)
    # Fast interval (172ms < 180ms, e.g. 174 BPM 8th): L keeping D held (64) IS penalized,
    # while releasing D + stepping L (112 = 1300) remains unpenalized.
    out_fast = guards.apply_doublestep_penalty(
        logits, fs, penalty=3.0, step_time_sec=1.172
    )
    assert float(out_fast[64]) == pytest.approx(-3.0)
    assert float(out_fast[4]) == pytest.approx(-3.0)
    assert float(out_fast[112]) == pytest.approx(0.0)
    # Exact 0.180s IEEE-754 boundary (1.18 - 1.00) does NOT penalize prev_panel.
    out_edge = guards.apply_doublestep_penalty(
        logits, fs, penalty=3.0, step_time_sec=1.180
    )
    assert float(out_edge[64]) == pytest.approx(0.0)
    for bad_pen in (float("nan"), True, np.True_):
        with pytest.raises(ValueError, match="doublestep_penalty"):
            guards.apply_doublestep_penalty(logits, fs, penalty=bad_pen)  # type: ignore[arg-type]
    # Exact Klein-4 mirror equivariance for fast hold-coincident mask.
    for mode in constants.MIRROR_MODES:
        perm = constants.MIRROR_PANEL_PERMS[mode]
        inv = {int(perm[c]): c for c in range(4)}
        swap_lr = mode in (1, 3)
        mir_fs = hold_state.FootStanceState(
            last_foot="L" if swap_lr else "R",
            foot_l_panel=inv[0] if swap_lr else inv[1],
            foot_r_panel=inv[1] if swap_lr else inv[0],
            held_owner=((inv[1], "R" if swap_lr else "L"),),
            prev_panel=inv[0],
            prev_single_time=1.000,
        )
        mir_out = guards.apply_doublestep_penalty(
            logits, mir_fs, penalty=3.0, step_time_sec=1.172
        )
        np.testing.assert_allclose(
            mir_out, out_fast[constants.MIRROR_TABLES[mode]], atol=1e-6
        )
