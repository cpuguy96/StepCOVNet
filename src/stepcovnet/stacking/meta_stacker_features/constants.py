"""Shared constants, LUTs, and dataclasses for meta-stacker features."""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from stepcovnet.stage2 import constants

DEFAULT_META_TOP_K = 24
DEFAULT_META_SEQ_DIM = 64

_LOG_N_ARROW_CLASSES = math.log(float(constants.N_ARROW_CLASSES))
_LOG_N_NOTE_KINDS = math.log(float(constants.N_NOTE_KINDS))
_LOG_N_ACTIVE_NOTE_KINDS = math.log(float(constants.N_ACTIVE_NOTE_KINDS))
_LOG1P_MAX_BEATS = math.log1p(float(constants.MAX_DELTA_BEATS))
_KIND_CAL_CAND_EXTRA_DIM = 6
_KIND_CAL_STEP_EXTRA_DIM = 15
STAGE1_AUX_MODES: tuple[str, ...] = ("none", "jump", "jump_hold", "stage2a")
STAGE1_AUX_INPUT_DIM = 3
STAGE2A_AUX_INPUT_DIM = constants.N_ACTIVE_NOTE_KINDS + 1
AUX_PROB_EPS = 1e-5
AUX_LOGIT_SCALE = 6.0
STAGE2A_LOGP_MIN = -12.0
STAGE2A_LOGIT_MAX = 12.0
META_PROB_EPS = 1e-9
META_NORM_EPS = 1e-12
META_VAR_EPS = 1e-6
_STAGE1_AUX_INPUT_DIM_BY_MODE: dict[str, int] = {
    "none": 0,
    "jump": STAGE1_AUX_INPUT_DIM,
    "jump_hold": STAGE1_AUX_INPUT_DIM,
    "stage2a": STAGE2A_AUX_INPUT_DIM,
}
_STAGE1_AUX_CAND_DIM: dict[str, int] = {
    "none": 0,
    "jump": 3,
    "jump_hold": 3,
    "stage2a": 5,
}
_STAGE1_AUX_STEP_DIM: dict[str, int] = {
    "none": 0,
    "jump": 3,
    "jump_hold": 9,
    "stage2a": 11,
}

_PRESS_DIGITS_MASK: np.ndarray = (constants.ARROW_TO_DIGITS == 1) | (
    constants.ARROW_TO_DIGITS == 2
)
_ACTIVE_PANEL_FRAC: np.ndarray = np.sum(_PRESS_DIGITS_MASK, axis=-1).astype(
    np.float32
) / float(constants.N_PANELS)
_SINGLE_PRESS_MASK: np.ndarray = np.sum(_PRESS_DIGITS_MASK, axis=-1) == 1
_SINGLE_TAP_CODE_BY_PANEL: tuple[int, ...] = (64, 16, 4, 1)
_SINGLE_PRESS_PANEL_OF_CODE: dict[int, int] = {
    int(code): int(np.flatnonzero(_PRESS_DIGITS_MASK[code])[0])
    for code in np.flatnonzero(_SINGLE_PRESS_MASK)
}
_SINGLE_PRESS_CODES: tuple[int, ...] = tuple(sorted(_SINGLE_PRESS_PANEL_OF_CODE.keys()))
_SINGLE_PRESS_PANEL_ONEHOT_4X256: np.ndarray = np.zeros(
    (constants.N_PANELS, constants.N_ARROW_CLASSES), dtype=np.float32
)
for _code_i, _panel_i in _SINGLE_PRESS_PANEL_OF_CODE.items():
    _SINGLE_PRESS_PANEL_ONEHOT_4X256[_panel_i, _code_i] = 1.0
_BASE_CROSSED_LUT: tuple[np.ndarray, ...] = tuple(
    np.ascontiguousarray(
        np.array(
            [1.0 if (mask & (1 << p)) else 0.0 for p in range(constants.N_PANELS)],
            dtype=np.float32,
        )
        @ _SINGLE_PRESS_PANEL_ONEHOT_4X256
    )
    for mask in range(16)
)
for _arr in _BASE_CROSSED_LUT:
    _arr.setflags(write=False)


def _build_single_press_code_entries() -> tuple[tuple[int, int, int], ...]:
    """Precompute ``(code_i, panel, not_rel_mask)`` tuples for single-panel presses.

    Returns:
        Tuple of ``(code_i, panel, not_rel_mask)`` for all single-panel arrow codes,
        where ``not_rel_mask`` has bit ``p`` set when panel ``p`` is not released.
    """
    entries: list[tuple[int, int, int]] = []
    digits = constants.ARROW_TO_DIGITS
    for code_i in _SINGLE_PRESS_CODES:
        panel = _SINGLE_PRESS_PANEL_OF_CODE[code_i]
        not_rel_mask = 0
        for p_other in range(constants.N_PANELS):
            if p_other != panel and int(digits[code_i, p_other]) != 3:
                not_rel_mask |= 1 << p_other
        entries.append((code_i, panel, not_rel_mask))
    return tuple(entries)


_SINGLE_PRESS_CODE_ENTRIES: tuple[tuple[int, int, int], ...] = (
    _build_single_press_code_entries()
)
_CROSSED_ROW_CACHE_MAX = 4096
_PANEL_X: tuple[int, ...] = (-1, 0, 0, 1)
_FAST_JACK_MAX_BEATS = 0.25 + 1e-6
_FAST_JACK_MAX_SEC = 0.15 + 1e-6
_NOTE_KIND_ONEHOT: np.ndarray = np.eye(constants.N_NOTE_KINDS, dtype=np.float32)[
    constants.ARROW_TO_NOTE_KIND
]


def difficulty_to_index(difficulty: str) -> int:
    """Map a difficulty label to its canonical index in ``0..4``.

    Args:
        difficulty: StepMania difficulty name (case-insensitive).

    Returns:
        Index in ``{0, 1, 2, 3, 4}``, defaulting to ``3`` (``hard``).
    """
    key = str(difficulty).strip().lower()
    if key in constants.DIFFICULTY_LABELS:
        return int(constants.DIFFICULTY_LABELS.index(key))
    return 3


def normalize_stage1_aux_mode(mode: str | None) -> str:
    """Validate and canonicalize ``stage1_aux_mode``."""
    key = "none" if mode is None else str(mode).strip().lower()
    if not key:
        key = "none"
    if key not in STAGE1_AUX_MODES:
        raise ValueError(
            f"Unsupported stage1_aux_mode={mode!r}; expected one of {STAGE1_AUX_MODES}"
        )
    return key


def stage1_aux_input_dim(mode: str | None) -> int:
    """Return raw per-step input width for ``stage1_aux_mode``."""
    return int(_STAGE1_AUX_INPUT_DIM_BY_MODE[normalize_stage1_aux_mode(mode)])


def stage1_aux_cand_dim(mode: str | None) -> int:
    """Return per-candidate extra feature count for ``stage1_aux_mode``."""
    return int(_STAGE1_AUX_CAND_DIM[normalize_stage1_aux_mode(mode)])


def stage1_aux_step_dim(mode: str | None) -> int:
    """Return per-step scalar extra feature count for ``stage1_aux_mode``."""
    return int(_STAGE1_AUX_STEP_DIM[normalize_stage1_aux_mode(mode)])


def step_pool_mean_offset(
    *,
    use_kind_calibration_features: bool = False,
    stage1_aux_mode: str = "none",
) -> int:
    """Return starting column of ``pool_mean`` inside ``step_xf``."""
    return (
        21
        + (_KIND_CAL_STEP_EXTRA_DIM if use_kind_calibration_features else 0)
        + stage1_aux_step_dim(stage1_aux_mode)
    )


def cand_feature_dim(
    n_models: int,
    *,
    use_kind_calibration_features: bool = False,
    stage1_aux_mode: str = "none",
) -> int:
    """Return per-candidate feature count for ``n_models`` ensemble members.

    Args:
        n_models: Number of Stage-2 models combined by the meta-stacker.
        use_kind_calibration_features: Whether cross-backbone and note-kind
            calibration features are appended.
        stage1_aux_mode: Optional Stage-1 auxiliary prior mode
            (``"none"``, ``"jump"``, or ``"jump_hold"``).

    Returns:
        Integer candidate feature count.
    """
    extra = (_KIND_CAL_CAND_EXTRA_DIM if use_kind_calibration_features else 0) + (
        stage1_aux_cand_dim(stage1_aux_mode)
    )
    return 3 * int(n_models) + 21 + extra


def step_feature_dim(
    n_models: int,
    *,
    use_kind_calibration_features: bool = False,
    stage1_aux_mode: str = "none",
) -> int:
    """Return per-step context feature count for ``n_models`` ensemble members.

    Args:
        n_models: Number of Stage-2 models combined by the meta-stacker.
        use_kind_calibration_features: Whether cross-backbone and note-kind
            calibration features are appended.
        stage1_aux_mode: Optional Stage-1 auxiliary prior mode
            (``"none"``, ``"jump"``, or ``"jump_hold"``).

    Returns:
        Integer step context feature count.
    """
    base_scalars = step_pool_mean_offset(
        use_kind_calibration_features=use_kind_calibration_features,
        stage1_aux_mode=stage1_aux_mode,
    )
    return base_scalars + 2 * cand_feature_dim(
        n_models,
        use_kind_calibration_features=use_kind_calibration_features,
        stage1_aux_mode=stage1_aux_mode,
    )


@dataclasses.dataclass(frozen=True)
class StepMetaFeatures:
    """Causal candidate and step features extracted for a single decoding step.

    Attributes:
        top_idx: Descending Top-K arrow class indices of shape ``(K,)``.
        base_lp_topk: Weighted log-probabilities at ``top_idx`` of shape ``(K,)``.
        cand_xf: Per-candidate features of shape ``(K, F_cand)``.
        step_xf: Step-level context features of shape ``(F_step,)``.
        cand_valid: Legal StepMania action mask at ``top_idx`` of shape ``(K,)``.
        base_lp_full: Weighted log-probabilities across all 256 classes.
    """

    top_idx: np.ndarray
    base_lp_topk: np.ndarray
    cand_xf: np.ndarray
    step_xf: np.ndarray
    cand_valid: np.ndarray
    base_lp_full: np.ndarray


@dataclasses.dataclass(frozen=True)
class ChartStaticMetaFeatures:
    """State-independent vectorized features precomputed for a full chart.

    Attributes:
        top_idx: Descending Top-K arrow class indices of shape ``(T, K)``.
        base_lp_topk: Weighted log-probabilities at ``top_idx`` of shape ``(T, K)``.
        cand_xf: Per-candidate features of shape ``(T, K, F_cand)`` with
            dynamic ``cand_valid`` and ``crossed_k`` columns zero-initialized.
        step_xf: Step context features of shape ``(T, F_step)`` with dynamic
            ``hold_vec`` and dynamic pool entries zero-initialized.
        base_lp_full: Weighted log-probabilities across all 256 classes ``(T, 256)``.
        top_w: Normalized candidate weights ``softmax(base_lp_topk)`` ``(T, K)``.
    """

    top_idx: np.ndarray
    base_lp_topk: np.ndarray
    cand_xf: np.ndarray
    step_xf: np.ndarray
    base_lp_full: np.ndarray
    top_w: np.ndarray
