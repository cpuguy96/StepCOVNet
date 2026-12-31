"""Zero-dependency scalar validators for generation presets and decoding knobs."""

from __future__ import annotations

import collections.abc
import math
import numbers
import pathlib
import sys

VALID_ENSEMBLE_BLEND_MODES: tuple[str, ...] = ("probs", "logits")
VALID_LEARNED_VERIFIER_MODES: tuple[str, ...] = ("uwo", "wco", "mean")
DEFAULT_LEARNED_VERIFIER_MODE: str = "uwo"
DEFAULT_LEARNED_VERIFIER_BLEND: float = 1.0
DEFAULT_S1_INTRO_PREROLL_BEATS: int = 0
DEFAULT_S1_INTRO_THRESHOLD_BEATS: int = 16
MAX_S1_INTRO_PREROLL_BEATS: int = 64


def _is_bool_like(value: object) -> bool:
    """Return ``True`` for Python ``bool`` or ``numpy.bool_`` when NumPy is loaded."""
    if isinstance(value, bool):
        return True
    np_mod = sys.modules.get("numpy")
    return np_mod is not None and isinstance(value, np_mod.bool_)


def _is_int_like(value: object) -> bool:
    """Return ``True`` for non-bool Python ``int`` or ``numpy.integer`` scalars."""
    if _is_bool_like(value):
        return False
    if isinstance(value, int):
        return True
    np_mod = sys.modules.get("numpy")
    return np_mod is not None and isinstance(value, np_mod.integer)


def validate_s1_intro_preroll_beats(s1_intro_preroll_beats: int) -> int:
    """Validate non-negative bar-aligned Stage-1 silent intro pre-roll beats.

    Args:
        s1_intro_preroll_beats: Integer multiple of 4 in
            ``[0, MAX_S1_INTRO_PREROLL_BEATS]`` (``0`` disables).

    Returns:
        Validated integer pre-roll length in beats.

    Raises:
        ValueError: If the value is a bool, non-integer, negative, exceeds
            ``MAX_S1_INTRO_PREROLL_BEATS``, or is not divisible by 4.
    """
    if not _is_int_like(s1_intro_preroll_beats):
        raise ValueError(
            "s1_intro_preroll_beats must be an integer multiple of 4 in "
            f"[0, {MAX_S1_INTRO_PREROLL_BEATS}], got {s1_intro_preroll_beats!r}"
        )
    val = int(s1_intro_preroll_beats)
    if val < 0 or val > MAX_S1_INTRO_PREROLL_BEATS or (val % 4) != 0:
        raise ValueError(
            "s1_intro_preroll_beats must be an integer multiple of 4 in "
            f"[0, {MAX_S1_INTRO_PREROLL_BEATS}], got {s1_intro_preroll_beats!r}"
        )
    return val


def validate_s1_intro_threshold(
    s1_intro_threshold: float | None,
) -> float | None:
    """Validate optional Stage-1 onset probability threshold for opening beats 0..15.

    Args:
        s1_intro_threshold: Optional finite threshold in ``[0.0, 1.0]`` applied
            to the first :data:`DEFAULT_S1_INTRO_THRESHOLD_BEATS` real beats
            (``None`` disables and uses ``threshold`` uniformly).

    Returns:
        Validated float threshold or ``None``.

    Raises:
        ValueError: If the value is a bool, non-finite, or outside ``[0.0, 1.0]``.
    """
    if s1_intro_threshold is None:
        return None
    if _is_bool_like(s1_intro_threshold):
        raise ValueError(
            "s1_intro_threshold must be None or finite and in [0.0, 1.0], "
            f"got {s1_intro_threshold!r}"
        )
    val = float(s1_intro_threshold)
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError(
            "s1_intro_threshold must be None or finite and in [0.0, 1.0], "
            f"got {s1_intro_threshold!r}"
        )
    return val


def validate_subslot_offset_scale(subslot_offset_scale: float) -> float:
    """Validate and return a finite non-negative ``subslot_offset_scale``.

    Args:
        subslot_offset_scale: Multiplicative scale applied to clamped
            ``[-0.5, 0.5]`` sub-slot offsets (``0.0`` disables sub-slot shifting).

    Returns:
        Validated float scale.

    Raises:
        ValueError: If ``subslot_offset_scale`` is a bool, negative, or non-finite.
    """
    if _is_bool_like(subslot_offset_scale):
        raise ValueError(
            "subslot_offset_scale must be finite and >= 0.0, "
            f"got {subslot_offset_scale!r}"
        )
    scale = float(subslot_offset_scale)
    if not math.isfinite(scale) or scale < 0.0:
        raise ValueError(
            "subslot_offset_scale must be finite and >= 0.0, "
            f"got {subslot_offset_scale!r}"
        )
    return scale


def validate_s2a_logodds_beta(beta: float) -> float:
    """Validate Stage-2A prior-normalized log-odds fusion weight ``beta >= 0``."""
    beta_f = float(beta)
    if not math.isfinite(beta_f) or beta_f < 0.0:
        raise ValueError(f"s2a_logodds_beta must be finite and >= 0.0, got {beta!r}")
    return beta_f


def validate_s2a_jump_logodds_beta(beta: float) -> float:
    """Validate Stage-2A jump-only positive log-odds fusion weight ``beta >= 0``."""
    if _is_bool_like(beta):
        raise ValueError(
            f"s2a_jump_logodds_beta must be finite and >= 0.0, got {beta!r}"
        )
    beta_f = float(beta)
    if not math.isfinite(beta_f) or beta_f < 0.0:
        raise ValueError(
            f"s2a_jump_logodds_beta must be finite and >= 0.0, got {beta!r}"
        )
    return beta_f


def validate_s2a_pool_weight(weight: float) -> float:
    """Validate Stage-2A kind-marginal pooling weight ``weight in [0, 1]``."""
    w = float(weight)
    if not math.isfinite(w) or not (0.0 <= w <= 1.0):
        raise ValueError(
            f"s2a_kind_pool_weight must be finite and in [0.0, 1.0], got {weight!r}"
        )
    return w


def validate_drum_repeat_jack_bonus(value: float) -> float:
    """Validate that ``drum_repeat_jack_bonus`` is finite and non-negative."""
    if _is_bool_like(value):
        raise ValueError(
            f"drum_repeat_jack_bonus must be a finite float >= 0.0, got {value!r}"
        )
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(
            f"drum_repeat_jack_bonus must be finite and >= 0.0, got {value!r}"
        )
    return val


def validate_trill_penalty(value: float) -> float:
    """Validate that ``trill_penalty`` is finite and non-negative.

    Args:
        value: Per-step progressive logit penalty strength.

    Returns:
        Validated non-negative finite float.

    Raises:
        ValueError: If ``value`` is a ``bool``, non-finite, or negative.
    """
    if _is_bool_like(value):
        raise ValueError(f"trill_penalty must be a finite float >= 0.0, got {value!r}")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"trill_penalty must be finite and >= 0.0, got {value!r}")
    return val


def validate_cycle_penalty(value: float) -> float:
    """Validate that ``cycle_penalty`` is finite and non-negative.

    Args:
        value: Per-step progressive logit penalty strength.

    Returns:
        Validated non-negative finite float.

    Raises:
        ValueError: If ``value`` is a ``bool``, non-finite, or negative.
    """
    if _is_bool_like(value):
        raise ValueError(f"cycle_penalty must be a finite float >= 0.0, got {value!r}")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"cycle_penalty must be finite and >= 0.0, got {value!r}")
    return val


def validate_fast_transition_penalty(value: float, *, name: str) -> float:
    """Validate non-negative finite fast-transition logit penalty."""
    if _is_bool_like(value):
        raise ValueError(f"{name} must be a non-bool float >= 0.0, got {value!r}")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0.0, got {value!r}")
    return val


def validate_fast_jack_max_ms(value: float) -> float:
    """Validate that ``selection_fast_jack_max_ms`` is finite and strictly positive."""
    if _is_bool_like(value):
        raise ValueError(
            f"selection_fast_jack_max_ms must be a non-bool float > 0.0, got {value!r}"
        )
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(
            f"selection_fast_jack_max_ms must be finite and > 0.0, got {value!r}"
        )
    return val


def validate_fourgram_rep_penalty(value: float) -> float:
    """Validate that ``fourgram_rep_penalty`` is finite and non-negative."""
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(
            f"fourgram_rep_penalty must be finite and >= 0.0, got {value!r}"
        )
    return val


def validate_learned_verifier_path(value: object) -> str | None:
    """Validate optional learned BT verifier checkpoint path (``None`` or non-empty str)."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(
            f"selection_learned_verifier_path must be None or str, got {value!r}"
        )
    cleaned = value.strip()
    return cleaned if cleaned else None


def validate_learned_verifier_mode(value: object) -> str:
    """Validate learned BT verifier uncertainty aggregation mode."""
    if not isinstance(value, str) or value not in VALID_LEARNED_VERIFIER_MODES:
        raise ValueError(
            f"learned_verifier_mode must be one of "
            f"{VALID_LEARNED_VERIFIER_MODES}, got {value!r}"
        )
    return value


def validate_learned_verifier_blend(value: object) -> float:
    """Validate convex BT verifier blend weight ``alpha`` in ``[0.0, 1.0]``."""
    if _is_bool_like(value) or not isinstance(value, numbers.Real):
        raise ValueError(
            f"learned_verifier_blend must be a finite float in [0.0, 1.0], got {value!r}"
        )
    val = float(value)
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError(
            f"learned_verifier_blend must be a finite float in [0.0, 1.0], got {value!r}"
        )
    return val


def resolve_kind_planner_spec(
    path: str | pathlib.Path | None,
    paths: collections.abc.Sequence[str | pathlib.Path] | None = None,
    weights: collections.abc.Sequence[float] | None = None,
) -> tuple[tuple[str, ...], tuple[float, ...]]:
    """Resolve single or multi-model Stage-2A paths and normalized positive weights.

    If ``paths`` is non-empty, it takes precedence over ``path``; otherwise
    ``(path,)`` is used when non-empty; otherwise ``((), ())`` is returned.

    Args:
        path: Optional single Stage-2A checkpoint path.
        paths: Optional sequence of Stage-2A checkpoint paths.
        weights: Optional strictly positive finite ensemble weights (normalized
            to sum to ``1.0``; uniform when omitted).

    Returns:
        Tuple ``(resolved_paths, normalized_weights)``.

    Raises:
        ValueError: If ``paths`` is a bare string, contains empty entries,
            ``weights`` is passed with zero paths or mismatched length, or any
            weight is boolean, non-finite, or ``<= 0``.
    """
    raw_paths: tuple[str, ...] = ()
    if paths is not None:
        if isinstance(paths, (str, pathlib.Path)):
            raise ValueError(
                "selection_kind_planner_paths must be a sequence of paths, not a string"
            )
        cleaned: list[str] = []
        for idx, item in enumerate(paths):
            text = str(item).strip()
            if not text:
                raise ValueError(
                    f"selection_kind_planner_paths[{idx}] must be a non-empty path"
                )
            cleaned.append(text)
        raw_paths = tuple(cleaned)

    if raw_paths:
        chosen = raw_paths
    elif path is not None and str(path).strip():
        chosen = (str(path).strip(),)
    else:
        if weights is not None:
            raise ValueError(
                "selection_kind_planner_weights requires at least one kind planner path"
            )
        return ((), ())

    if weights is None:
        n = len(chosen)
        return chosen, tuple(1.0 / float(n) for _ in range(n))

    if isinstance(weights, (str, bytes)):
        raise ValueError(
            "selection_kind_planner_weights must be a sequence of positive floats"
        )
    w_list = list(weights)
    if len(w_list) != len(chosen):
        raise ValueError(
            f"selection_kind_planner_weights length ({len(w_list)}) must match "
            f"kind planner paths ({len(chosen)})"
        )
    vals: list[float] = []
    for idx, w in enumerate(w_list):
        if _is_bool_like(w) or not isinstance(w, numbers.Real):
            raise ValueError(
                f"selection_kind_planner_weights[{idx}] must be a positive finite float, got {w!r}"
            )
        wf = float(w)
        if not math.isfinite(wf) or wf <= 0.0:
            raise ValueError(
                f"selection_kind_planner_weights[{idx}] must be finite and > 0.0, got {w!r}"
            )
        vals.append(wf)
    total = sum(vals)
    return chosen, tuple(wf / total for wf in vals)


__all__ = [
    "DEFAULT_LEARNED_VERIFIER_BLEND",
    "DEFAULT_LEARNED_VERIFIER_MODE",
    "DEFAULT_S1_INTRO_PREROLL_BEATS",
    "DEFAULT_S1_INTRO_THRESHOLD_BEATS",
    "MAX_S1_INTRO_PREROLL_BEATS",
    "VALID_ENSEMBLE_BLEND_MODES",
    "VALID_LEARNED_VERIFIER_MODES",
    "resolve_kind_planner_spec",
    "validate_cycle_penalty",
    "validate_drum_repeat_jack_bonus",
    "validate_fast_jack_max_ms",
    "validate_fast_transition_penalty",
    "validate_fourgram_rep_penalty",
    "validate_learned_verifier_blend",
    "validate_learned_verifier_mode",
    "validate_learned_verifier_path",
    "validate_s1_intro_preroll_beats",
    "validate_s1_intro_threshold",
    "validate_s2a_jump_logodds_beta",
    "validate_s2a_logodds_beta",
    "validate_s2a_pool_weight",
    "validate_subslot_offset_scale",
    "validate_trill_penalty",
]
