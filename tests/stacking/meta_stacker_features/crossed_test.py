from __future__ import annotations

import numpy as np

from stepcovnet.stacking.meta_stacker_features import crossed
from stepcovnet.stage2 import hold_state


def test_step_crossed_row_returns_256_float32() -> None:
    row = crossed.step_crossed_row(None, None, None)
    assert row.shape == (256,)
    assert row.dtype == np.float32
    assert float(row.sum()) == 0.0


def test_crossed_mask_for_candidates_with_held_owner_crossed() -> None:
    st_held = hold_state.FootStanceState(
        last_foot="L",
        foot_l_panel=0,
        foot_r_panel=3,
        held_owner=((3, "R"),),
        prev_panel=0,
        prev_single_beat=0.0,
        prev_single_time=0.0,
    )
    # Panel 3 held by R (x=+1), pressing panel 0 with L? Wait: pin R on panel 0 (x=-1) and press panel 3 -> L on panel 3 (x=+1) crosses R!
    st_cross = hold_state.FootStanceState(
        last_foot="L",
        foot_l_panel=0,
        foot_r_panel=0,
        held_owner=((0, "R"),),
        prev_panel=0,
        prev_single_beat=0.0,
        prev_single_time=0.0,
    )
    mask = crossed.crossed_mask_for_candidates(
        np.array([1, 64], dtype=np.int64), st_cross, 1.0, 0.5
    )
    assert mask[0] == 1.0
    assert crossed.crossed_mask_for_candidates(
        np.array([1], dtype=np.int64), st_held, 1.0, 0.5
    ).shape == (1,)


def test_step_crossed_row_jack_without_delta() -> None:
    st_jack = hold_state.FootStanceState(
        last_foot="L",
        foot_l_panel=1,
        foot_r_panel=2,
        held_owner=(),
        prev_panel=1,
        prev_single_beat=None,
        prev_single_time=None,
    )
    row_jack = crossed.step_crossed_row(st_jack, None, None)
    assert row_jack.shape == (256,)
