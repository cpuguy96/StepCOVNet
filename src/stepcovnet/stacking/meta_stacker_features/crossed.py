"""Foot-crossover and crossed-panel candidate bitmask features."""

from __future__ import annotations

import functools

import numpy as np

from stepcovnet.stacking.meta_stacker_features import constants as feat_const
from stepcovnet.stage2 import constants, hold_state

__all__ = [
    "crossed_mask_for_candidates",
    "fill_step_crossed_row",
    "step_crossed_row",
]


def _compute_crossed_bitmasks(
    foot_state: hold_state.FootStanceState,
    step_beat: float | None,
    step_time_sec: float | None,
) -> tuple[int, int, int]:
    """Compute 4-bit crossed masks for ``(base, pin_L->R, pin_R->L)`` over panels.

    Args:
        foot_state: Current foot stance and held-panel ownership state.
        step_beat: Beat position of the candidate step, or ``None``.
        step_time_sec: Timestamp in seconds of the candidate step, or ``None``.

    Returns:
        Tuple ``(base_4, pinl_4, pinr_4)`` of 4-bit panel masks indicating whether a
        single press on panel ``p`` produces a crossed stance under default release
        ordering or when ``L``/``R`` is pinned on an unrelated held panel.
    """
    fl = foot_state.foot_l_panel
    fr = foot_state.foot_r_panel
    last_foot = foot_state.last_foot
    prev_panel = foot_state.prev_panel
    delta_beats = (
        float(step_beat) - foot_state.prev_single_beat
        if (step_beat is not None and foot_state.prev_single_beat is not None)
        else None
    )
    delta_times = (
        float(step_time_sec) - foot_state.prev_single_time
        if (step_time_sec is not None and foot_state.prev_single_time is not None)
        else None
    )

    base_4 = 0
    pinl_4 = 0
    pinr_4 = 0
    for panel in range(constants.N_PANELS):
        # pin_L -> chosen = "R"
        if fl is not None and feat_const._PANEL_X[fl] > feat_const._PANEL_X[panel]:
            pinl_4 |= 1 << panel
        # pin_R -> chosen = "L"
        if fr is not None and feat_const._PANEL_X[panel] > feat_const._PANEL_X[fr]:
            pinr_4 |= 1 << panel

        if last_foot is not None:
            if prev_panel is not None and panel == prev_panel:
                if panel in (0, 3):
                    is_jack = True
                elif delta_beats is not None:
                    is_jack = delta_beats <= feat_const._FAST_JACK_MAX_BEATS
                elif delta_times is not None:
                    is_jack = delta_times <= feat_const._FAST_JACK_MAX_SEC
                else:
                    is_jack = False
                chosen = last_foot if is_jack else ("R" if last_foot == "L" else "L")
            else:
                chosen = "R" if last_foot == "L" else "L"
        elif panel == 0:
            chosen = "L"
        elif panel == 3:
            chosen = "R"
        elif fl in (0, 3) and fr in (1, 2):
            chosen = "R" if panel == fr else "L"
        elif fr in (0, 3) and fl in (1, 2):
            chosen = "L" if panel == fl else "R"
        else:
            chosen = None

        nl = panel if chosen == "L" else fl
        nr = panel if chosen == "R" else fr
        if (
            nl is not None
            and nr is not None
            and feat_const._PANEL_X[nl] > feat_const._PANEL_X[nr]
        ):
            base_4 |= 1 << panel
    return base_4, pinl_4, pinr_4


_ZERO_CROSSED_ROW: np.ndarray = np.zeros((constants.N_ARROW_CLASSES,), dtype=np.float32)
_ZERO_CROSSED_ROW.setflags(write=False)


@functools.lru_cache(maxsize=feat_const._CROSSED_ROW_CACHE_MAX)
def _cached_crossed_row(
    l_mask: int,
    r_mask: int,
    base_4: int,
    pinl_4: int,
    pinr_4: int,
) -> np.ndarray:
    """Build and cache a read-only ``(256,)`` crossed-stance row for held ownership."""
    row = np.zeros((constants.N_ARROW_CLASSES,), dtype=np.float32)
    for code_i, panel, not_rel_mask in feat_const._SINGLE_PRESS_CODE_ENTRIES:
        pl = (not_rel_mask & l_mask) != 0
        pr = (not_rel_mask & r_mask) != 0
        if pl and not pr:
            is_c = (pinl_4 >> panel) & 1
        elif pr and not pl:
            is_c = (pinr_4 >> panel) & 1
        else:
            is_c = (base_4 >> panel) & 1
        if is_c:
            row[code_i] = 1.0
    row.setflags(write=False)
    return row


def step_crossed_row(
    foot_state: hold_state.FootStanceState | None,
    step_beat: float | None,
    step_time_sec: float | None,
) -> np.ndarray:
    """Return a read-only ``(256,)`` crossed-stance indicator row for single presses."""
    if foot_state is None:
        return _ZERO_CROSSED_ROW
    base_4, pinl_4, pinr_4 = _compute_crossed_bitmasks(
        foot_state, step_beat, step_time_sec
    )
    if not foot_state.held_owner:
        return feat_const._BASE_CROSSED_LUT[base_4]

    l_mask = 0
    r_mask = 0
    for p_held, owner in foot_state.held_owner:
        if owner == "L":
            l_mask |= 1 << int(p_held)
        elif owner == "R":
            r_mask |= 1 << int(p_held)
    if l_mask == 0 and r_mask == 0:
        return feat_const._BASE_CROSSED_LUT[base_4]

    return _cached_crossed_row(l_mask, r_mask, base_4, pinl_4, pinr_4)


def fill_step_crossed_row(
    out_row: np.ndarray,
    foot_state: hold_state.FootStanceState | None,
    step_beat: float | None,
    step_time_sec: float | None,
) -> None:
    """Populate a ``(256,)`` crossed-stance indicator row for single-panel presses."""
    np.copyto(out_row, step_crossed_row(foot_state, step_beat, step_time_sec))


def crossed_mask_for_candidates(
    top_idx: np.ndarray,
    foot_state: hold_state.FootStanceState | None,
    step_beat: float | None,
    step_time_sec: float | None,
) -> np.ndarray:
    out = np.zeros((int(top_idx.shape[0]),), dtype=np.float32)
    if foot_state is None:
        return out
    if not foot_state.held_owner:
        panel_crossed = [
            hold_state.is_crossed_stance(
                hold_state.update_foot_stance_state(
                    foot_state,
                    feat_const._SINGLE_TAP_CODE_BY_PANEL[p],
                    step_beat,
                    step_time_sec,
                )
            )
            for p in range(constants.N_PANELS)
        ]
        for k_idx, code_i in enumerate(top_idx.tolist()):
            panel = feat_const._SINGLE_PRESS_PANEL_OF_CODE.get(int(code_i))
            if panel is not None and panel_crossed[panel]:
                out[k_idx] = 1.0
        return out

    for k_idx, code_i in enumerate(top_idx.tolist()):
        if int(code_i) in feat_const._SINGLE_PRESS_PANEL_OF_CODE:
            nxt = hold_state.update_foot_stance_state(
                foot_state, int(code_i), step_beat, step_time_sec
            )
            if hold_state.is_crossed_stance(nxt):
                out[k_idx] = 1.0
    return out
