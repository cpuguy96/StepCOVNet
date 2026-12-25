"""O(1) batch step state trackers, LUT masks, and decoding-config resolution."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from stepcovnet.stage2 import constants, hold_state, playability
from stepcovnet.stage2.evaluation import sampling

VALID_ACTION_MASK_LUT = hold_state.valid_action_mask_table()
HOLD_BITS_VEC_LUT = hold_state.hold_bits_vec_table()
HOLD_BITS_NEXT_LUT = hold_state.hold_bits_next_table()
_LOG1P_MAX_DELTA_BEATS = math.log1p(float(constants.MAX_DELTA_BEATS))
_SHORT_HOLD_MAX_BEATS = 0.5 + 1e-6
_SHORT_HOLD_CHAIN_WINDOW_BEATS = 1.0 + 1e-6
_HOLD_CHAIN_LOOKBACK_STEPS = 16

PRESS_DIGITS_MASK: np.ndarray = (constants.ARROW_TO_DIGITS == 1) | (
    constants.ARROW_TO_DIGITS == 2
)
IS_HOLD_CLASS: np.ndarray = constants.IS_HOLD_CLASS
SINGLE_PRESS_MASK: np.ndarray = np.sum(PRESS_DIGITS_MASK, axis=-1) == 1
PANEL_SINGLE_STEP_MASKS: tuple[np.ndarray, ...] = tuple(
    SINGLE_PRESS_MASK & PRESS_DIGITS_MASK[:, p] for p in range(constants.N_PANELS)
)
SINGLE_STEP_PANEL: np.ndarray = np.full(constants.N_ARROW_CLASSES, -1, dtype=np.int8)
for _p_i, _p_mask in enumerate(PANEL_SINGLE_STEP_MASKS):
    SINGLE_STEP_PANEL[_p_mask] = _p_i

# Precomputed per-code bitmasks:
# (is_hold_start, is_jump, is_single_press, has_press, rel_bits, start_bits)
CODE_INFO: tuple[tuple[bool, bool, bool, bool, int, int], ...] = tuple(
    (
        bool(constants.IS_HOLD_START_CLASS[c]),
        bool(constants.IS_JUMP_CLASS[c]),
        bool(SINGLE_PRESS_MASK[c]),
        bool(
            np.any(
                (constants.ARROW_TO_DIGITS[c] == 1)
                | (constants.ARROW_TO_DIGITS[c] == 2)
            )
        ),
        sum(
            (1 << p)
            for p in range(constants.N_PANELS)
            if int(constants.ARROW_TO_DIGITS[c, p]) == 3
        ),
        sum(
            (1 << p)
            for p in range(constants.N_PANELS)
            if int(constants.ARROW_TO_DIGITS[c, p]) == 2
        ),
    )
    for c in range(constants.N_ARROW_CLASSES)
)

_FLOAT_DECODING_FIELDS: tuple[str, ...] = (
    "temperature",
    "top_p",
    "hold_start_bias",
    "repetition_penalty_base",
    "hold_chain_penalty",
    "streak_penalty",
    "crossover_penalty",
    "doublestep_penalty",
    "extreme_twist_penalty",
    "fast_jack_penalty",
    "fast_jump_overlap_penalty",
    "fast_jack_max_ms",
    "fourgram_rep_penalty",
    "trill_penalty",
    "cycle_penalty",
    "s1_hold_prior_alpha",
    "s1_hold_prior_center",
    "s1_hold_end_alpha",
    "s1_hold_end_center",
    "s1_jump_prior_alpha",
    "s1_jump_prior_center",
    "s2a_logodds_beta",
    "s2a_jump_logodds_beta",
    "s2a_kind_pool_weight",
    "drum_repeat_jack_bonus",
    "note_kind_temperature",
)
_FLOAT_DECODING_FALLBACKS: dict[str, float] = {
    "extreme_twist_penalty": 0.0,
    "fast_jack_penalty": 0.0,
    "fast_jump_overlap_penalty": 0.0,
    "fast_jack_max_ms": float(sampling.DEFAULT_FAST_JACK_MAX_MS),
    "fourgram_rep_penalty": 0.0,
    "trill_penalty": float(sampling.DEFAULT_TRILL_PENALTY),
    "cycle_penalty": float(sampling.DEFAULT_CYCLE_PENALTY),
    "streak_penalty": float(sampling.DEFAULT_STREAK_PENALTY),
    "s1_jump_prior_alpha": float(sampling.DEFAULT_S1_JUMP_PRIOR_ALPHA),
    "s1_jump_prior_center": float(sampling.DEFAULT_S1_JUMP_PRIOR_CENTER),
    "s2a_logodds_beta": float(sampling.DEFAULT_S2A_LOGODDS_BETA),
    "s2a_jump_logodds_beta": float(sampling.DEFAULT_S2A_JUMP_LOGODDS_BETA),
    "s2a_kind_pool_weight": float(sampling.DEFAULT_S2A_POOL_WEIGHT),
    "drum_repeat_jack_bonus": float(sampling.DEFAULT_DRUM_REPEAT_JACK_BONUS),
}
_BOOL_DECODING_FIELDS: tuple[str, ...] = (
    "greedy",
    "kind_preserving_top_p",
    "drum_repeat_guard",
)


@dataclasses.dataclass
class BatchStepTracker:
    """Incremental O(1) per-chart state avoiding trailing-history Python scans.

    Attributes:
        b_cnt: Number of batch rows tracked.
        hold_bits: Per-row 4-bit active hold mask in ``0..15``.
        open_start_step: Step index of most recent hold start per panel (``-1`` if none).
        open_start_beat: Beat position of most recent hold start per panel.
        short_end_events: Per-row recent ``(end_step, end_beat, start_step)`` list.
        streak_panel: Trailing single-panel index in ``0..3``, or ``-1``.
        streak_len: Trailing consecutive single-step length on ``streak_panel``.
        synced_steps: Number of emitted steps reflected in each row's tracker.
        cached_row_cfg: Optional cached resolved per-row decoding arrays.
    """

    b_cnt: int
    hold_bits: np.ndarray = dataclasses.field(init=False)
    open_start_step: np.ndarray = dataclasses.field(init=False)
    open_start_beat: np.ndarray = dataclasses.field(init=False)
    short_end_events: list[list[tuple[int, float, int]]] = dataclasses.field(init=False)
    streak_panel: np.ndarray = dataclasses.field(init=False)
    streak_len: np.ndarray = dataclasses.field(init=False)
    synced_steps: np.ndarray = dataclasses.field(init=False)
    cached_row_cfg: tuple[Any, ...] | None = None
    biomech_states: list[playability.BioMechState] | None = None
    fourgram_buffers: list[sampling.FourgramRingBuffer] | None = None

    def __post_init__(self) -> None:
        self.hold_bits = np.zeros((self.b_cnt,), dtype=np.int64)
        self.open_start_step = np.full(
            (self.b_cnt, constants.N_PANELS), -1, dtype=np.int64
        )
        self.open_start_beat = np.zeros(
            (self.b_cnt, constants.N_PANELS), dtype=np.float64
        )
        self.short_end_events = [[] for _ in range(self.b_cnt)]
        self.streak_panel = np.full((self.b_cnt,), -1, dtype=np.int8)
        self.streak_len = np.zeros((self.b_cnt,), dtype=np.int32)
        self.synced_steps = np.zeros((self.b_cnt,), dtype=np.int64)

    def sync_row_if_needed(
        self,
        b: int,
        generated: Sequence[int],
        holding_row: np.ndarray,
        beats: np.ndarray | None,
    ) -> None:
        """Resynchronize row ``b`` if external history diverged from tracker state."""
        n_gen = len(generated)
        if n_gen == int(self.synced_steps[b]):
            return
        self.hold_bits[b] = (
            (1 if float(holding_row[0]) > 0.5 else 0)
            | (2 if float(holding_row[1]) > 0.5 else 0)
            | (4 if float(holding_row[2]) > 0.5 else 0)
            | (8 if float(holding_row[3]) > 0.5 else 0)
        )
        self.open_start_step[b].fill(-1)
        self.open_start_beat[b].fill(0.0)
        self.short_end_events[b].clear()
        if beats is not None:
            start = max(0, n_gen - _HOLD_CHAIN_LOOKBACK_STEPS)
            lim = min(n_gen, int(beats.shape[0]))
            for i in range(start, lim):
                c = int(generated[i])
                if 0 <= c < constants.N_ARROW_CLASSES and IS_HOLD_CLASS[c]:
                    self._record_hold_step(b, c, i, float(beats[i]))

        sp = -1
        sl = 0
        if n_gen > 0:
            last_c = int(generated[-1])
            if 0 <= last_c < constants.N_ARROW_CLASSES:
                sp = int(SINGLE_STEP_PANEL[last_c])
                if sp >= 0:
                    for c in reversed(generated):
                        ci = int(c)
                        if (
                            0 <= ci < constants.N_ARROW_CLASSES
                            and int(SINGLE_STEP_PANEL[ci]) == sp
                        ):
                            sl += 1
                        else:
                            break
        self.streak_panel[b] = sp
        self.streak_len[b] = sl
        if self.fourgram_buffers is not None:
            self.fourgram_buffers[b].rebuild(generated)
        self.synced_steps[b] = n_gen

    def _record_hold_step(
        self, b: int, code: int, step_idx: int, step_beat: float
    ) -> None:
        _, _, _, _, rel_bits, start_bits = CODE_INFO[code]
        if rel_bits:
            oss = self.open_start_step[b]
            osb = self.open_start_beat[b]
            for p in range(constants.N_PANELS):
                if (rel_bits & (1 << p)) and int(oss[p]) >= 0:
                    s_step = int(oss[p])
                    dur = step_beat - float(osb[p])
                    oss[p] = -1
                    if dur <= _SHORT_HOLD_MAX_BEATS:
                        ev = self.short_end_events[b]
                        ev.append((step_idx, step_beat, s_step))
                        max_events = constants.N_PANELS * _HOLD_CHAIN_LOOKBACK_STEPS
                        if len(ev) > max_events:
                            del ev[: len(ev) - max_events]
        if start_bits:
            oss = self.open_start_step[b]
            osb = self.open_start_beat[b]
            for p in range(constants.N_PANELS):
                if start_bits & (1 << p):
                    oss[p] = step_idx
                    osb[p] = step_beat

    def advance_row(self, b: int, code: int, step_idx: int, step_beat: float) -> None:
        """Advance row ``b`` O(1) trackers by one emitted arrow class."""
        if 0 <= code < constants.N_ARROW_CLASSES:
            self.hold_bits[b] = int(HOLD_BITS_NEXT_LUT[int(self.hold_bits[b]), code])
            if IS_HOLD_CLASS[code]:
                self._record_hold_step(b, code, step_idx, step_beat)
            panel = int(SINGLE_STEP_PANEL[code])
            if panel >= 0:
                if panel == int(self.streak_panel[b]):
                    self.streak_len[b] += 1
                else:
                    self.streak_panel[b] = panel
                    self.streak_len[b] = 1
            else:
                self.streak_panel[b] = -1
                self.streak_len[b] = 0
            if self.fourgram_buffers is not None:
                self.fourgram_buffers[b].push(code)
        else:
            self.streak_panel[b] = -1
            self.streak_len[b] = 0
        self.synced_steps[b] += 1

    def short_hold_chain_counts(
        self, b: int, *, t_idx: int, cur_beat: float
    ) -> tuple[bool, int]:
        """Return ``(has_active_short_hold, n_short_recent)`` matching ``sampling``."""
        start = max(0, t_idx - _HOLD_CHAIN_LOOKBACK_STEPS)
        has_active = False
        if int(self.hold_bits[b]) != 0:
            hb = int(self.hold_bits[b])
            oss = self.open_start_step[b]
            osb = self.open_start_beat[b]
            for p in range(constants.N_PANELS):
                if (
                    (hb & (1 << p))
                    and int(oss[p]) >= start
                    and (cur_beat - float(osb[p])) <= _SHORT_HOLD_MAX_BEATS
                ):
                    has_active = True
                    break
        n_short_recent = 0
        ev = self.short_end_events[b]
        if ev:
            ref_beat = cur_beat
            for end_step, eb, s_step in reversed(ev):
                if end_step < start:
                    break
                if s_step < start:
                    continue
                if 0.0 <= ref_beat - eb <= _SHORT_HOLD_CHAIN_WINDOW_BEATS:
                    n_short_recent += 1
                    ref_beat = eb
                else:
                    break
        return has_active, n_short_recent


def fill_valid_action_masks_batched(
    legal_out: np.ndarray,
    holding_mat: np.ndarray,
    *,
    active_mask: np.ndarray,
    is_last_arr: np.ndarray,
) -> None:
    """Populate ``legal_out[:real_b_cnt]`` via vectorized 4-bit hold-state LUT."""
    n_rows = int(active_mask.shape[0])
    h_sub = holding_mat[:n_rows]
    bits = (
        (h_sub[:, 0] > 0.5).astype(np.int64)
        | ((h_sub[:, 1] > 0.5).astype(np.int64) << 1)
        | ((h_sub[:, 2] > 0.5).astype(np.int64) << 2)
        | ((h_sub[:, 3] > 0.5).astype(np.int64) << 3)
    )
    masks = VALID_ACTION_MASK_LUT[bits, is_last_arr[:n_rows].astype(np.int64), 0]
    np.copyto(legal_out[:n_rows], masks)
    if not bool(np.all(active_mask)):
        legal_out[:n_rows][~active_mask] = True


def panel_recency_features_batched(
    last_active_mat: np.ndarray,
    has_active_mat: np.ndarray,
    current_beats: np.ndarray,
    *,
    max_beats: float = constants.MAX_DELTA_BEATS,
) -> np.ndarray:
    """Return vectorized ``(B, 4)`` float32 panel recency features."""
    n_rows = int(last_active_mat.shape[0])
    out = np.ones((n_rows, constants.N_PANELS), dtype=np.float32)
    if not bool(np.any(has_active_mat)):
        return out
    max_b = float(max_beats)
    delta = np.clip(current_beats[:, None] - last_active_mat, 0.0, max_b)
    vals = (np.log1p(delta) / _LOG1P_MAX_DELTA_BEATS).astype(np.float32)
    return np.where(has_active_mat, vals, np.float32(1.0))


def update_rate_controller_fast(
    rc: sampling.NoteKindRateController, code: int, *, is_crossover: bool
) -> None:
    """Update ``NoteKindRateController`` counters using O(1) precomputed code info."""
    rc.steps += 1
    if 0 <= code < constants.N_ARROW_CLASSES:
        is_hs, is_jmp, is_single, has_press, rel_bits, start_bits = CODE_INFO[code]
        if is_hs:
            rc.n_holds += 1
        if is_jmp:
            rc.n_jumps += 1
        if is_single:
            rc.n_single_steps += 1
            if is_crossover:
                rc.n_crossovers += 1
        if rel_bits:
            for p in range(constants.N_PANELS):
                if rel_bits & (1 << p):
                    rc.active_holds[p] = False
                    rc.taps_while_held[p] = 0
        if has_press:
            for p in range(constants.N_PANELS):
                if rc.active_holds[p]:
                    rc.taps_while_held[p] += 1
        if start_bits:
            for p in range(constants.N_PANELS):
                if start_bits & (1 << p):
                    rc.active_holds[p] = True
                    rc.taps_while_held[p] = 0


def _validate_float_decoding_field(key: str, value: Any) -> float:
    """Validate and coerce one float decoding parameter."""
    if key in ("fast_jack_penalty", "fast_jump_overlap_penalty"):
        return sampling.validate_fast_transition_penalty(value, name=key)
    if key == "fast_jack_max_ms":
        return sampling.validate_fast_jack_max_ms(value)
    if key == "s2a_jump_logodds_beta":
        return sampling.validate_s2a_jump_logodds_beta(value)
    if key == "drum_repeat_jack_bonus":
        return sampling.validate_drum_repeat_jack_bonus(value)
    return float(value)


def resolve_batch_decoding_arrays(
    real_b_cnt: int,
    *,
    tracker: BatchStepTracker,
    row_decoding: Sequence[dict[str, Any] | None] | None,
    defaults: dict[str, Any],
) -> dict[str, Any]:
    """Resolve and cache per-row decoding parameter arrays on ``tracker``."""
    sig = (real_b_cnt, id(row_decoding), *tuple(defaults.items()))
    if tracker.cached_row_cfg is not None and tracker.cached_row_cfg[0] == sig:
        return tracker.cached_row_cfg[1]

    float_defaults = {
        k: _validate_float_decoding_field(
            k, defaults[k] if k in defaults else _FLOAT_DECODING_FALLBACKS[k]
        )
        for k in _FLOAT_DECODING_FIELDS
    }
    cfg: dict[str, Any] = {}
    if row_decoding is None:
        for k, dflt in float_defaults.items():
            cfg[k] = np.full((real_b_cnt,), dflt, dtype=np.float64)
        for k in _BOOL_DECODING_FIELDS:
            cfg[k] = np.full((real_b_cnt,), bool(defaults.get(k, False)), dtype=bool)
        cfg["s1_hold_prior_jump_guard"] = [
            str(defaults["s1_hold_prior_jump_guard"])
        ] * real_b_cnt
        dflt_pm = sampling.validate_s2a_pool_mode(
            str(defaults.get("s2a_kind_pool_mode", sampling.DEFAULT_S2A_POOL_MODE))
        )
        cfg["s2a_kind_pool_mode"] = [dflt_pm] * real_b_cnt
    else:
        rds = [row_decoding[b] for b in range(real_b_cnt)]
        for k, dflt in float_defaults.items():
            if k == "drum_repeat_jack_bonus":
                continue
            cfg[k] = np.array(
                [
                    _validate_float_decoding_field(k, rd[k])
                    if (rd is not None and k in rd)
                    else dflt
                    for rd in rds
                ],
                dtype=np.float64,
            )
        for k in _BOOL_DECODING_FIELDS:
            if k == "drum_repeat_guard":
                continue
            dflt_b = bool(defaults.get(k, False))
            cfg[k] = np.array(
                [bool(rd.get(k, dflt_b)) if rd is not None else dflt_b for rd in rds],
                dtype=bool,
            )
        active_dr = sampling.DrumRepeatGuardConfig(
            enabled=bool(defaults.get("drum_repeat_guard", False)),
            jack_bonus=float_defaults["drum_repeat_jack_bonus"],
        )
        dr_en_list: list[bool] = []
        dr_jb_list: list[float] = []
        for rd in rds:
            ov = sampling.resolve_row_drum_repeat_override(rd, active=active_dr)
            if ov is not None:
                dr_en_list.append(ov[0])
                dr_jb_list.append(ov[1])
            else:
                dr_en_list.append(active_dr.enabled)
                dr_jb_list.append(active_dr.jack_bonus)
        cfg["drum_repeat_guard"] = np.array(dr_en_list, dtype=bool)
        cfg["drum_repeat_jack_bonus"] = np.array(dr_jb_list, dtype=np.float64)
        dflt_g = str(defaults["s1_hold_prior_jump_guard"])
        cfg["s1_hold_prior_jump_guard"] = [
            str(rd.get("s1_hold_prior_jump_guard", dflt_g))
            if rd is not None
            else dflt_g
            for rd in rds
        ]
        dflt_pm = sampling.validate_s2a_pool_mode(
            str(defaults.get("s2a_kind_pool_mode", sampling.DEFAULT_S2A_POOL_MODE))
        )
        cfg["s2a_kind_pool_mode"] = [
            sampling.validate_s2a_pool_mode(str(rd.get("s2a_kind_pool_mode", dflt_pm)))
            if rd is not None
            else dflt_pm
            for rd in rds
        ]
    tracker.cached_row_cfg = (sig, cfg)
    return cfg


__all__ = [
    "BatchStepTracker",
    "CODE_INFO",
    "HOLD_BITS_NEXT_LUT",
    "HOLD_BITS_VEC_LUT",
    "IS_HOLD_CLASS",
    "PANEL_SINGLE_STEP_MASKS",
    "PRESS_DIGITS_MASK",
    "SINGLE_PRESS_MASK",
    "SINGLE_STEP_PANEL",
    "VALID_ACTION_MASK_LUT",
    "fill_valid_action_masks_batched",
    "panel_recency_features_batched",
    "resolve_batch_decoding_arrays",
    "update_rate_controller_fast",
]
