"""Step- and candidate-level feature extraction for the ensemble meta-stacker."""

from __future__ import annotations

import collections.abc
import dataclasses
import math
import pathlib
from typing import Any

import numpy as np

from stepcovnet.selection import constants, datasets, hold_state

DEFAULT_META_TOP_K = 24
DEFAULT_META_SEQ_DIM = 64

_LOG_N_ARROW_CLASSES = math.log(float(constants.N_ARROW_CLASSES))
_LOG_N_NOTE_KINDS = math.log(float(constants.N_NOTE_KINDS))
_LOG1P_MAX_BEATS = math.log1p(float(constants.MAX_DELTA_BEATS))
_KIND_CAL_CAND_EXTRA_DIM = 6
_KIND_CAL_STEP_EXTRA_DIM = 15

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
_CROSSED_ROW_CACHE: dict[tuple[int, int, int, int, int], np.ndarray] = {}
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


def cand_feature_dim(
    n_models: int,
    *,
    use_kind_calibration_features: bool = False,
) -> int:
    """Return per-candidate feature count for ``n_models`` ensemble members.

    Args:
        n_models: Number of Stage-2 models combined by the meta-stacker.
        use_kind_calibration_features: Whether cross-backbone and note-kind
            calibration features are appended.

    Returns:
        Integer candidate feature count ``3 * n_models + 21`` (or ``+ 27``
        when ``use_kind_calibration_features`` is True).
    """
    extra = _KIND_CAL_CAND_EXTRA_DIM if use_kind_calibration_features else 0
    return 3 * int(n_models) + 21 + extra


def step_feature_dim(
    n_models: int,
    *,
    use_kind_calibration_features: bool = False,
) -> int:
    """Return per-step context feature count for ``n_models`` ensemble members.

    Args:
        n_models: Number of Stage-2 models combined by the meta-stacker.
        use_kind_calibration_features: Whether cross-backbone and note-kind
            calibration features are appended.

    Returns:
        Integer step context feature count.
    """
    base_scalars = 21 + (
        _KIND_CAL_STEP_EXTRA_DIM if use_kind_calibration_features else 0
    )
    return base_scalars + 2 * cand_feature_dim(
        n_models,
        use_kind_calibration_features=use_kind_calibration_features,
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


def normalize_weights(
    n_models: int, weights: collections.abc.Sequence[float] | None
) -> np.ndarray:
    """Return normalized float64 model weights summing to 1.0."""
    if n_models < 1:
        raise ValueError(f"Expected at least 1 model, got {n_models}")
    if weights is None:
        return np.full((n_models,), 1.0 / float(n_models), dtype=np.float64)
    if len(weights) != n_models:
        raise ValueError(
            f"weights length ({len(weights)}) must match models ({n_models})"
        )
    arr = np.asarray([float(w) for w in weights], dtype=np.float64)
    total = float(arr.sum())
    if np.any(arr < 0.0) or not np.all(np.isfinite(arr)) or total <= 0.0:
        raise ValueError(
            f"weights must be finite non-negative with positive sum: {arr}"
        )
    return arr / total


def resolve_family_groups(
    n_models: int,
    model_families: collections.abc.Sequence[str] | None,
) -> list[list[int]]:
    """Group model indices by family label when 2+ distinct families exist."""
    if not model_families:
        return []
    if len(model_families) != n_models:
        raise ValueError(
            f"model_families length ({len(model_families)}) must match models ({n_models})"
        )
    by_fam: dict[str, list[int]] = {}
    for idx, fam in enumerate(model_families):
        key = str(fam).strip().lower() or f"model_{idx}"
        by_fam.setdefault(key, []).append(idx)
    if len(by_fam) < 2:
        return []
    return list(by_fam.values())


def _backbone_sort_key(backbone: str) -> tuple[int, str]:
    """Order canonical single backbones (mert=0, muq=1) ahead of dual_ssl/others."""
    if backbone == "mert":
        return (0, backbone)
    if backbone == "muq":
        return (1, backbone)
    return (2, backbone)


def resolve_backbone_groups(
    n_models: int,
    model_backbones: collections.abc.Sequence[str] | None,
) -> list[list[int]]:
    """Group model indices by backbone tag when 2+ distinct backbones exist.

    Prioritizes ``("mert", "muq")`` at indices ``0`` and ``1`` when present
    so cross-backbone contrast features (``[0] - [1]``) preserve pure
    MERT-vs-MuQ disagreement even when ``"dual_ssl"`` or other tags are added.

    Args:
        n_models: Expected number of ensemble models.
        model_backbones: Optional sequence of backbone labels (e.g. ``"mert"``,
            ``"muq"``, ``"dual_ssl"``) aligned with ensemble members.

    Returns:
        Ordered list of model index lists when at least 2 distinct backbones
        are present; otherwise an empty list.

    Raises:
        ValueError: If ``model_backbones`` is non-empty and its length differs
            from ``n_models``.
    """
    if not model_backbones:
        return []
    if len(model_backbones) != n_models:
        raise ValueError(
            f"model_backbones length ({len(model_backbones)}) must match models ({n_models})"
        )
    by_bb: dict[str, list[int]] = {}
    for idx, bb in enumerate(model_backbones):
        key = str(bb).strip().lower() or f"backbone_{idx}"
        by_bb.setdefault(key, []).append(idx)
    if len(by_bb) < 2:
        return []
    return [by_bb[key] for key in sorted(by_bb.keys(), key=_backbone_sort_key)]


def compute_backbone_weights(
    n_models: int,
    w_arr: np.ndarray,
    backbone_groups: collections.abc.Sequence[collections.abc.Sequence[int]],
) -> np.ndarray | None:
    """Return ``(G, M)`` within-backbone normalized weights, or None if ``G < 2``.

    Args:
        n_models: Number of ensemble members ``M``.
        w_arr: Ensemble weights of shape ``(M,)``.
        backbone_groups: Grouped member indices from :func:`resolve_backbone_groups`.

    Returns:
        Float32 matrix of shape ``(G, M)`` where each row sums to ``1.0``, or
        ``None`` when fewer than 2 backbone groups exist.
    """
    if len(backbone_groups) < 2:
        return None
    bb_w = np.zeros((len(backbone_groups), int(n_models)), dtype=np.float64)
    for g_i, grp in enumerate(backbone_groups):
        if not grp:
            continue
        grp_idx = np.asarray(grp, dtype=np.int64)
        sub_w = np.maximum(np.asarray(w_arr[grp_idx], dtype=np.float64), 0.0)
        tot = float(sub_w.sum())
        if tot > 0.0:
            bb_w[g_i, grp_idx] = sub_w / tot
        else:
            bb_w[g_i, grp_idx] = 1.0 / float(len(grp_idx))
    return bb_w.astype(np.float32)


def infer_model_backbone(
    checkpoint_path: str | pathlib.Path,
    experiment_config: Any = None,
) -> str:
    """Infer canonical audio backbone tag (``"mert"``, ``"muq"``, ``"dual_ssl"``, etc.) from metadata.

    Args:
        checkpoint_path: Path to the Stage-2 model checkpoint.
        experiment_config: Optional loaded ``SelectionExperimentConfig`` object.

    Returns:
        Lowercase backbone string such as ``"dual_ssl"``, ``"muq"``, ``"mert"``,
        or ``"unknown"``.
    """
    ds = getattr(experiment_config, "dataset", None)
    sec_suffix = str(getattr(ds, "secondary_mert_file_suffix", "") or "").strip()
    if sec_suffix:
        return "dual_ssl"
    suffix = str(getattr(ds, "mert_file_suffix", "") or "").lower()
    if "muq" in suffix:
        return "muq"
    if "mert" in suffix:
        return "mert"
    path_str = pathlib.Path(checkpoint_path).as_posix().lower()
    if "muq" in path_str:
        return "muq"
    if "mert" in path_str:
        return "mert"
    audio_type = str(getattr(ds, "audio_feature_type", "") or "").lower()
    if audio_type and audio_type != "none":
        return audio_type
    return "unknown"


def _normalize_model_distributions(
    arrays: collections.abc.Sequence[np.ndarray] | np.ndarray,
    *,
    is_logits: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(probs, log_probs)`` of shape ``(M, 256)`` in float64."""
    mat = np.stack([np.asarray(a, dtype=np.float64) for a in arrays], axis=0)
    if is_logits:
        shifted = mat - np.max(mat, axis=-1, keepdims=True)
        exp_m = np.exp(shifted)
        probs = exp_m / np.maximum(np.sum(exp_m, axis=-1, keepdims=True), 1e-12)
    else:
        probs = np.maximum(mat, 0.0)
        probs = probs / np.maximum(np.sum(probs, axis=-1, keepdims=True), 1e-12)
    clipped = np.clip(probs, 1e-9, 1.0)
    return clipped, np.log(clipped)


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
        if fl is not None and _PANEL_X[fl] > _PANEL_X[panel]:
            pinl_4 |= 1 << panel
        # pin_R -> chosen = "L"
        if fr is not None and _PANEL_X[panel] > _PANEL_X[fr]:
            pinr_4 |= 1 << panel

        if last_foot is not None:
            if prev_panel is not None and panel == prev_panel:
                if panel in (0, 3):
                    is_jack = True
                elif delta_beats is not None:
                    is_jack = delta_beats <= _FAST_JACK_MAX_BEATS
                elif delta_times is not None:
                    is_jack = delta_times <= _FAST_JACK_MAX_SEC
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
        if nl is not None and nr is not None and _PANEL_X[nl] > _PANEL_X[nr]:
            base_4 |= 1 << panel
    return base_4, pinl_4, pinr_4


_ZERO_CROSSED_ROW: np.ndarray = np.zeros((constants.N_ARROW_CLASSES,), dtype=np.float32)
_ZERO_CROSSED_ROW.setflags(write=False)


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
        return _BASE_CROSSED_LUT[base_4]

    l_mask = 0
    r_mask = 0
    for p_held, owner in foot_state.held_owner:
        if owner == "L":
            l_mask |= 1 << int(p_held)
        elif owner == "R":
            r_mask |= 1 << int(p_held)
    if l_mask == 0 and r_mask == 0:
        return _BASE_CROSSED_LUT[base_4]

    cache_key = (l_mask, r_mask, base_4, pinl_4, pinr_4)
    cached = _CROSSED_ROW_CACHE.get(cache_key)
    if cached is not None:
        return cached

    row = np.zeros((constants.N_ARROW_CLASSES,), dtype=np.float32)
    for code_i, panel, not_rel_mask in _SINGLE_PRESS_CODE_ENTRIES:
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
    if len(_CROSSED_ROW_CACHE) >= _CROSSED_ROW_CACHE_MAX:
        _CROSSED_ROW_CACHE.clear()
    row.setflags(write=False)
    _CROSSED_ROW_CACHE[cache_key] = row
    return row


def fill_step_crossed_row(
    out_row: np.ndarray,
    foot_state: hold_state.FootStanceState | None,
    step_beat: float | None,
    step_time_sec: float | None,
) -> None:
    """Populate a ``(256,)`` crossed-stance indicator row for single-panel presses."""
    np.copyto(out_row, step_crossed_row(foot_state, step_beat, step_time_sec))


def _crossed_mask_for_candidates(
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
                    _SINGLE_TAP_CODE_BY_PANEL[p],
                    step_beat,
                    step_time_sec,
                )
            )
            for p in range(constants.N_PANELS)
        ]
        for k_idx, code_i in enumerate(top_idx.tolist()):
            panel = _SINGLE_PRESS_PANEL_OF_CODE.get(int(code_i))
            if panel is not None and panel_crossed[panel]:
                out[k_idx] = 1.0
        return out

    for k_idx, code_i in enumerate(top_idx.tolist()):
        if int(code_i) in _SINGLE_PRESS_PANEL_OF_CODE:
            nxt = hold_state.update_foot_stance_state(
                foot_state, int(code_i), step_beat, step_time_sec
            )
            if hold_state.is_crossed_stance(nxt):
                out[k_idx] = 1.0
    return out


def _compute_kind_calibration_extras(
    p_m: np.ndarray,
    base_p: np.ndarray,
    base_lp_k: np.ndarray,
    p_mk: np.ndarray,
    top_idx: np.ndarray,
    bb_weights: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute cross-backbone and 5-way note-kind calibration features."""
    k_val = int(top_idx.shape[0])
    nk_m = p_m @ _NOTE_KIND_ONEHOT.astype(np.float64)
    nk_base = np.clip(base_p @ _NOTE_KIND_ONEHOT.astype(np.float64), 1e-9, 1.0)
    nk_base_lp = np.log(nk_base)
    cand_nk_oh = _NOTE_KIND_ONEHOT[top_idx].astype(np.float64)

    cand_nk_base = cand_nk_oh @ nk_base
    cand_share_of_nk = np.exp(base_lp_k) / np.maximum(cand_nk_base, 1e-6)
    nk_m_std_cand = cand_nk_oh @ nk_m.std(axis=0)

    if bb_weights is not None:
        bb_w_f64 = bb_weights.astype(np.float64)
        p_bb_k = bb_w_f64 @ p_mk
        nk_bb = bb_w_f64 @ nk_m
        bb_cand_p_diff = p_bb_k[0] - p_bb_k[1]
        bb_cand_lp_diff = np.log(np.clip(p_bb_k[0], 1e-9, 1.0)) - np.log(
            np.clip(p_bb_k[1], 1e-9, 1.0)
        )
        bb_nk_diff = nk_bb[0] - nk_bb[1]
        cand_bb_nk_diff = cand_nk_oh @ bb_nk_diff
        bb_nk_l1 = 0.5 * float(np.sum(np.abs(bb_nk_diff)))
    else:
        bb_cand_p_diff = np.zeros((k_val,), dtype=np.float64)
        bb_cand_lp_diff = np.zeros((k_val,), dtype=np.float64)
        bb_nk_diff = np.zeros((constants.N_NOTE_KINDS,), dtype=np.float64)
        cand_bb_nk_diff = np.zeros((k_val,), dtype=np.float64)
        bb_nk_l1 = 0.0

    cand_extra = np.stack(
        [
            cand_nk_base,
            cand_share_of_nk,
            nk_m_std_cand,
            bb_cand_p_diff,
            bb_cand_lp_diff,
            cand_bb_nk_diff,
        ],
        axis=-1,
    ).astype(np.float32)

    nk_ent = float(-np.sum(nk_base * nk_base_lp) / _LOG_N_NOTE_KINDS)
    nk_sorted = np.sort(nk_base)[::-1]
    nk_top1_top2_margin = float(
        math.log(float(nk_sorted[0])) - math.log(float(nk_sorted[1]))
    )
    nk_hs_minus_tap_lp = float(nk_base_lp[2] - nk_base_lp[0])
    nk_jmp_minus_tap_lp = float(nk_base_lp[1] - nk_base_lp[0])
    step_extra = np.concatenate(
        [
            nk_base.astype(np.float32),
            np.array(
                [
                    nk_ent,
                    nk_top1_top2_margin,
                    nk_hs_minus_tap_lp,
                    nk_jmp_minus_tap_lp,
                ],
                dtype=np.float32,
            ),
            bb_nk_diff.astype(np.float32),
            np.array([bb_nk_l1], dtype=np.float32),
        ]
    ).astype(np.float32)
    return cand_extra, step_extra


def _extract_step_meta_features_from_dists(
    p_m: np.ndarray,
    lp_m: np.ndarray,
    *,
    w_arr: np.ndarray,
    fam_groups: list[list[int]],
    bb_weights: np.ndarray | None = None,
    use_kind_calibration_features: bool = False,
    holding: np.ndarray,
    is_last_step: bool,
    progress: float,
    delta_beat_prev: float,
    delta_beat_next: float,
    diff_onehot: np.ndarray,
    foot_state: hold_state.FootStanceState | None,
    step_beat: float | None,
    step_time_sec: float | None,
    top_k: int,
) -> StepMetaFeatures:
    k_val = max(1, min(int(top_k), constants.N_ARROW_CLASSES))

    base_p = np.einsum("m,mc->c", w_arr, p_m)
    base_p = base_p / max(float(base_p.sum()), 1e-12)
    base_lp_full = np.log(np.clip(base_p, 1e-12, 1.0)).astype(np.float32)

    top_idx = np.argsort(-base_lp_full, kind="stable")[:k_val].astype(np.int64)
    base_lp_k = base_lp_full[top_idx].astype(np.float64)

    p_mk = p_m[:, top_idx]
    lp_mk = lp_m[:, top_idx]
    lp_rel = lp_mk - base_lp_k[None, :]

    top1_cls = np.argmax(p_m, axis=-1)
    top3_k = min(3, constants.N_ARROW_CLASSES)
    top3_cls = np.argpartition(-p_m, top3_k - 1, axis=-1)[:, :top3_k]
    top1_vote = np.mean(top1_cls[:, None] == top_idx[None, :], axis=0)
    top3_vote = np.mean(
        np.any(top3_cls[:, :, None] == top_idx[None, None, :], axis=1),
        axis=0,
    )

    if fam_groups:
        fam_lp = np.stack([lp_mk[grp].mean(axis=0) for grp in fam_groups], axis=0)
        fam_range = fam_lp.max(axis=0) - fam_lp.min(axis=0)
        fam_std = fam_lp.std(axis=0)
        fam_top1_p = np.array([p_m[grp, int(top_idx[0])].mean() for grp in fam_groups])
        fam_top1_spread = float(fam_top1_p.std())
    else:
        fam_range = np.zeros((k_val,), dtype=np.float64)
        fam_std = np.zeros((k_val,), dtype=np.float64)
        fam_top1_spread = 0.0

    legal_full = hold_state.valid_action_mask(holding, is_last_step=is_last_step)
    cand_valid = legal_full[top_idx]
    crossed_k = _crossed_mask_for_candidates(
        top_idx, foot_state, step_beat, step_time_sec
    )

    rank_norm = np.arange(k_val, dtype=np.float32) / max(1.0, float(k_val - 1))
    gap_top1 = (base_lp_k - base_lp_k[0]).astype(np.float32)

    cand_xf_parts = [
        lp_mk.T.astype(np.float32),
        lp_rel.T.astype(np.float32),
        p_mk.T.astype(np.float32),
        np.stack(
            [
                lp_mk.mean(axis=0),
                lp_mk.std(axis=0),
                lp_mk.min(axis=0),
                lp_mk.max(axis=0),
                p_mk.mean(axis=0),
                p_mk.std(axis=0),
                p_mk.max(axis=0),
                top1_vote,
                top3_vote,
                fam_range,
                fam_std,
                rank_norm.astype(np.float64),
                gap_top1.astype(np.float64),
            ],
            axis=-1,
        ).astype(np.float32),
        _NOTE_KIND_ONEHOT[top_idx],
        _ACTIVE_PANEL_FRAC[top_idx, None],
        cand_valid.astype(np.float32)[:, None],
        crossed_k[:, None],
    ]
    step_extra_scalars: np.ndarray | None = None
    if use_kind_calibration_features:
        cand_extra, step_extra_scalars = _compute_kind_calibration_extras(
            p_m,
            base_p,
            base_lp_k,
            p_mk,
            top_idx,
            bb_weights,
        )
        cand_xf_parts.append(cand_extra)
    cand_xf = np.concatenate(cand_xf_parts, axis=-1).astype(np.float32)

    base_p_clip = np.clip(base_p, 1e-9, 1.0)
    mix_ent = float(-np.sum(base_p_clip * np.log(base_p_clip)) / _LOG_N_ARROW_CLASSES)
    m_ent = -np.sum(p_m * lp_m, axis=-1) / _LOG_N_ARROW_CLASSES
    ent_mean = float(m_ent.mean())
    ent_std = float(m_ent.std())
    js_div = max(0.0, mix_ent - ent_mean)
    top1_agree = float(np.mean(top1_cls == int(top_idx[0])))

    top1_top2_margin = float(base_lp_k[0] - base_lp_k[min(1, k_val - 1)])
    top1_top5_margin = float(base_lp_k[0] - base_lp_k[min(4, k_val - 1)])
    topk_mass = float(np.clip(base_p[top_idx].sum(), 0.0, 1.0))

    db_prev_norm = (
        math.log1p(
            min(max(float(delta_beat_prev), 0.0), float(constants.MAX_DELTA_BEATS))
        )
        / _LOG1P_MAX_BEATS
    )
    db_next_norm = (
        math.log1p(
            min(max(float(delta_beat_next), 0.0), float(constants.MAX_DELTA_BEATS))
        )
        / _LOG1P_MAX_BEATS
    )
    hold_vec = np.asarray(holding, dtype=np.float32).reshape(constants.N_PANELS)

    top_w = np.exp(base_lp_k - np.max(base_lp_k))
    top_w = top_w / max(float(top_w.sum()), 1e-12)
    pool_mean = np.sum(top_w[:, None] * cand_xf.astype(np.float64), axis=0)
    pool_var = np.sum(
        top_w[:, None] * (cand_xf.astype(np.float64) - pool_mean[None, :]) ** 2,
        axis=0,
    )
    pool_std = np.sqrt(np.maximum(pool_var, 0.0) + 1e-6)

    scalar_parts = [
        np.array(
            [
                float(progress),
                mix_ent,
                ent_mean,
                ent_std,
                js_div,
                top1_agree,
                fam_top1_spread,
                top1_top2_margin,
                top1_top5_margin,
                topk_mass,
                db_prev_norm,
                db_next_norm,
            ],
            dtype=np.float32,
        ),
        hold_vec,
        diff_onehot,
    ]
    if step_extra_scalars is not None:
        scalar_parts.append(step_extra_scalars)
    scalars = np.concatenate(scalar_parts)
    step_xf = np.concatenate(
        [
            scalars,
            pool_mean.astype(np.float32),
            pool_std.astype(np.float32),
        ]
    ).astype(np.float32)

    return StepMetaFeatures(
        top_idx=top_idx,
        base_lp_topk=base_lp_k.astype(np.float32),
        cand_xf=cand_xf,
        step_xf=step_xf,
        cand_valid=cand_valid,
        base_lp_full=base_lp_full,
    )


def build_step_cand_features(
    step_scores: collections.abc.Sequence[np.ndarray] | np.ndarray,
    *,
    weights: collections.abc.Sequence[float] | None = None,
    model_families: collections.abc.Sequence[str] | None = None,
    model_backbones: collections.abc.Sequence[str] | None = None,
    use_kind_calibration_features: bool = False,
    holding: np.ndarray,
    is_last_step: bool,
    progress: float,
    delta_beat_prev: float,
    delta_beat_next: float,
    difficulty: str | int,
    foot_state: hold_state.FootStanceState | None = None,
    step_beat: float | None = None,
    step_time_sec: float | None = None,
    top_k: int = DEFAULT_META_TOP_K,
    scores_are_logits: bool = True,
) -> StepMetaFeatures:
    """Build strictly causal candidate and step features for one decoding step.

    Args:
        step_scores: Sequence or stacked ``(M, 256)`` array of per-model scores.
        weights: Optional ensemble weights matching ``M``.
        model_families: Optional family names per model for cross-family spread.
        model_backbones: Optional audio backbone tags per model (e.g. ``"mert"``,
            ``"muq"``) for cross-backbone note-kind calibration features.
        use_kind_calibration_features: Whether to append cross-backbone and
            note-kind calibration features.
        holding: Active 4-panel hold vector prior to the current step.
        is_last_step: Whether this step is the final step of the chart.
        progress: Normalized chart position in ``[0.0, 1.0]``.
        delta_beat_prev: Beats since the preceding step.
        delta_beat_next: Beats until the following step.
        difficulty: Difficulty label or index in ``0..4``.
        foot_state: Causal 2-foot stance prior to the current step.
        step_beat: Optional current beat timestamp for jack/stance updates.
        step_time_sec: Optional current time in seconds for jack/stance updates.
        top_k: Number of Top-K candidate classes kept from the weighted blend.
        scores_are_logits: Set True when ``step_scores`` holds unnormalized
            logits; False when ``step_scores`` already holds probabilities.

    Returns:
        Populated :class:`StepMetaFeatures` bundle.
    """
    p_m, lp_m = _normalize_model_distributions(step_scores, is_logits=scores_are_logits)
    n_models = int(p_m.shape[0])
    w_arr = normalize_weights(n_models, weights)
    fam_groups = resolve_family_groups(n_models, model_families)
    bb_groups = (
        resolve_backbone_groups(n_models, model_backbones)
        if use_kind_calibration_features
        else []
    )
    bb_weights = compute_backbone_weights(n_models, w_arr, bb_groups)
    diff_idx = (
        int(difficulty)
        if isinstance(difficulty, (int, np.integer))
        else difficulty_to_index(difficulty)
    )
    diff_idx = min(max(diff_idx, 0), len(constants.DIFFICULTY_LABELS) - 1)
    diff_onehot = np.zeros((len(constants.DIFFICULTY_LABELS),), dtype=np.float32)
    diff_onehot[diff_idx] = 1.0

    return _extract_step_meta_features_from_dists(
        p_m,
        lp_m,
        w_arr=w_arr,
        fam_groups=fam_groups,
        bb_weights=bb_weights,
        use_kind_calibration_features=use_kind_calibration_features,
        holding=holding,
        is_last_step=is_last_step,
        progress=progress,
        delta_beat_prev=delta_beat_prev,
        delta_beat_next=delta_beat_next,
        diff_onehot=diff_onehot,
        foot_state=foot_state,
        step_beat=step_beat,
        step_time_sec=step_time_sec,
        top_k=top_k,
    )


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


def _compute_kind_calibration_extras_seq(
    probs_all: np.ndarray,
    base_p: np.ndarray,
    base_lp_k: np.ndarray,
    p_mk: np.ndarray,
    top_idx: np.ndarray,
    bb_weights: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute cross-backbone and 5-way note-kind calibration features over ``T``."""
    n_steps = int(top_idx.shape[0])
    k_val = int(top_idx.shape[1])
    nk_oh_f64 = _NOTE_KIND_ONEHOT.astype(np.float64)
    nk_m = probs_all @ nk_oh_f64  # (M, T, 5)
    nk_base = np.clip(base_p @ nk_oh_f64, 1e-9, 1.0)  # (T, 5)
    nk_base_lp = np.log(nk_base)  # (T, 5)
    cand_nk_oh = nk_oh_f64[top_idx]  # (T, K, 5)

    cand_nk_base = np.einsum("tkf,tf->tk", cand_nk_oh, nk_base)
    cand_share_of_nk = np.exp(base_lp_k) / np.maximum(cand_nk_base, 1e-6)
    nk_m_std_cand = np.einsum("tkf,tf->tk", cand_nk_oh, nk_m.std(axis=0))

    if bb_weights is not None:
        bb_w_f64 = bb_weights.astype(np.float64)
        p_bb_k = np.einsum("gm,mtk->gtk", bb_w_f64, p_mk)
        nk_bb = np.einsum("gm,mtf->gtf", bb_w_f64, nk_m)
        bb_cand_p_diff = p_bb_k[0] - p_bb_k[1]
        bb_cand_lp_diff = np.log(np.clip(p_bb_k[0], 1e-9, 1.0)) - np.log(
            np.clip(p_bb_k[1], 1e-9, 1.0)
        )
        bb_nk_diff = nk_bb[0] - nk_bb[1]
        cand_bb_nk_diff = np.einsum("tkf,tf->tk", cand_nk_oh, bb_nk_diff)
        bb_nk_l1 = 0.5 * np.sum(np.abs(bb_nk_diff), axis=-1)
    else:
        bb_cand_p_diff = np.zeros((n_steps, k_val), dtype=np.float64)
        bb_cand_lp_diff = np.zeros((n_steps, k_val), dtype=np.float64)
        bb_nk_diff = np.zeros((n_steps, constants.N_NOTE_KINDS), dtype=np.float64)
        cand_bb_nk_diff = np.zeros((n_steps, k_val), dtype=np.float64)
        bb_nk_l1 = np.zeros((n_steps,), dtype=np.float64)

    cand_extra = np.stack(
        [
            cand_nk_base,
            cand_share_of_nk,
            nk_m_std_cand,
            bb_cand_p_diff,
            bb_cand_lp_diff,
            cand_bb_nk_diff,
        ],
        axis=-1,
    ).astype(np.float32)

    nk_ent = -np.sum(nk_base * nk_base_lp, axis=-1) / _LOG_N_NOTE_KINDS
    nk_sorted = np.sort(nk_base, axis=-1)[:, ::-1]
    nk_top1_top2_margin = np.log(nk_sorted[:, 0]) - np.log(nk_sorted[:, 1])
    nk_hs_minus_tap_lp = nk_base_lp[:, 2] - nk_base_lp[:, 0]
    nk_jmp_minus_tap_lp = nk_base_lp[:, 1] - nk_base_lp[:, 0]
    step_extra = np.concatenate(
        [
            nk_base.astype(np.float32),
            np.stack(
                [
                    nk_ent,
                    nk_top1_top2_margin,
                    nk_hs_minus_tap_lp,
                    nk_jmp_minus_tap_lp,
                ],
                axis=-1,
            ).astype(np.float32),
            bb_nk_diff.astype(np.float32),
            bb_nk_l1[:, None].astype(np.float32),
        ],
        axis=-1,
    ).astype(np.float32)
    return cand_extra, step_extra


def build_chart_static_features(
    model_probs_list: collections.abc.Sequence[np.ndarray],
    chart: datasets.SelectionChart,
    *,
    weights: collections.abc.Sequence[float] | None = None,
    model_families: collections.abc.Sequence[str] | None = None,
    model_backbones: collections.abc.Sequence[str] | None = None,
    use_kind_calibration_features: bool = False,
    top_k: int = DEFAULT_META_TOP_K,
    scores_are_logits: bool = False,
) -> ChartStaticMetaFeatures:
    """Vectorized state-independent feature extraction over all steps of ``chart``.

    Args:
        model_probs_list: Sequence of ``M`` per-chart ``(T, 256)`` probability
            (or logit) arrays.
        chart: Ground-truth :class:`SelectionChart`.
        weights: Optional ensemble weights matching ``M``.
        model_families: Optional family names per model.
        model_backbones: Optional audio backbone tags per model.
        use_kind_calibration_features: Whether to append cross-backbone and
            note-kind calibration features.
        top_k: Candidate slate size per step.
        scores_are_logits: Set False for probability arrays, True for logits.

    Returns:
        :class:`ChartStaticMetaFeatures` with static features populated across
        all ``T`` steps and dynamic hold/stance slots zero-initialized.

    Raises:
        ValueError: If ``model_probs_list`` is empty or array shapes mismatch.
    """
    n_models = len(model_probs_list)
    if n_models < 1:
        raise ValueError("model_probs_list must contain at least one model array")
    n_steps = int(chart.n_steps)
    k_val = max(1, min(int(top_k), constants.N_ARROW_CLASSES))
    f_cand = cand_feature_dim(
        n_models, use_kind_calibration_features=use_kind_calibration_features
    )
    f_step = step_feature_dim(
        n_models, use_kind_calibration_features=use_kind_calibration_features
    )

    if n_steps == 0:
        return ChartStaticMetaFeatures(
            top_idx=np.zeros((0, k_val), dtype=np.int64),
            base_lp_topk=np.zeros((0, k_val), dtype=np.float32),
            cand_xf=np.zeros((0, k_val, f_cand), dtype=np.float32),
            step_xf=np.zeros((0, f_step), dtype=np.float32),
            base_lp_full=np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32),
            top_w=np.zeros((0, k_val), dtype=np.float32),
        )

    for arr in model_probs_list:
        if arr.shape != (n_steps, constants.N_ARROW_CLASSES):
            raise ValueError(
                f"Expected shape ({n_steps}, {constants.N_ARROW_CLASSES}), got {arr.shape}"
            )

    w_arr = normalize_weights(n_models, weights)
    fam_groups = resolve_family_groups(n_models, model_families)
    bb_groups = (
        resolve_backbone_groups(n_models, model_backbones)
        if use_kind_calibration_features
        else []
    )
    bb_weights = compute_backbone_weights(n_models, w_arr, bb_groups)
    diff_idx = difficulty_to_index(chart.difficulty)
    diff_onehot = np.zeros((len(constants.DIFFICULTY_LABELS),), dtype=np.float32)
    diff_onehot[diff_idx] = 1.0

    stacked = np.stack(
        [np.asarray(a, dtype=np.float64) for a in model_probs_list], axis=0
    )
    if scores_are_logits:
        shifted = stacked - np.max(stacked, axis=-1, keepdims=True)
        exp_m = np.exp(shifted)
        probs_all = exp_m / np.maximum(np.sum(exp_m, axis=-1, keepdims=True), 1e-12)
    else:
        probs_all = np.maximum(stacked, 0.0)
        probs_all = probs_all / np.maximum(
            np.sum(probs_all, axis=-1, keepdims=True), 1e-12
        )
    probs_all = np.clip(probs_all, 1e-9, 1.0)
    lp_all = np.log(probs_all)

    base_p = np.einsum("m,mtc->tc", w_arr, probs_all)
    base_p = base_p / np.maximum(base_p.sum(axis=-1, keepdims=True), 1e-12)
    base_lp_full = np.log(np.clip(base_p, 1e-12, 1.0)).astype(np.float32)

    top_idx = np.argsort(-base_lp_full, axis=-1, kind="stable")[:, :k_val].astype(
        np.int64
    )
    base_lp_k = np.take_along_axis(base_lp_full, top_idx, axis=-1).astype(np.float64)

    p_mk = np.take_along_axis(probs_all, top_idx[None, :, :], axis=-1)
    lp_mk = np.take_along_axis(lp_all, top_idx[None, :, :], axis=-1)
    lp_rel = lp_mk - base_lp_k[None, :, :]

    top1_cls = np.argmax(probs_all, axis=-1)
    top3_k = min(3, constants.N_ARROW_CLASSES)
    top3_cls = np.argpartition(-probs_all, top3_k - 1, axis=-1)[:, :, :top3_k]
    top1_vote = np.mean(top1_cls[:, :, None] == top_idx[None, :, :], axis=0)
    top3_vote = np.mean(
        np.any(top3_cls[:, :, :, None] == top_idx[None, :, None, :], axis=2),
        axis=0,
    )

    if fam_groups:
        fam_lp = np.stack([lp_mk[grp].mean(axis=0) for grp in fam_groups], axis=0)
        fam_range = fam_lp.max(axis=0) - fam_lp.min(axis=0)
        fam_std = fam_lp.std(axis=0)
        p_top1 = probs_all[:, np.arange(n_steps, dtype=np.int64), top_idx[:, 0]]
        fam_top1_p = np.stack([p_top1[grp].mean(axis=0) for grp in fam_groups], axis=0)
        fam_top1_spread = fam_top1_p.std(axis=0)
    else:
        fam_range = np.zeros((n_steps, k_val), dtype=np.float64)
        fam_std = np.zeros((n_steps, k_val), dtype=np.float64)
        fam_top1_spread = np.zeros((n_steps,), dtype=np.float64)

    rank_norm_1d = (
        np.arange(k_val, dtype=np.float32) / max(1.0, float(k_val - 1))
    ).astype(np.float64)
    rank_norm = np.broadcast_to(rank_norm_1d[None, :], (n_steps, k_val))
    gap_top1 = (base_lp_k - base_lp_k[:, :1]).astype(np.float32)

    cand_stats = np.stack(
        [
            lp_mk.mean(axis=0),
            lp_mk.std(axis=0),
            lp_mk.min(axis=0),
            lp_mk.max(axis=0),
            p_mk.mean(axis=0),
            p_mk.std(axis=0),
            p_mk.max(axis=0),
            top1_vote,
            top3_vote,
            fam_range,
            fam_std,
            rank_norm,
            gap_top1.astype(np.float64),
        ],
        axis=-1,
    ).astype(np.float32)

    zero_dyn = np.zeros((n_steps, k_val, 2), dtype=np.float32)
    cand_xf_parts = [
        np.transpose(lp_mk, (1, 2, 0)).astype(np.float32),
        np.transpose(lp_rel, (1, 2, 0)).astype(np.float32),
        np.transpose(p_mk, (1, 2, 0)).astype(np.float32),
        cand_stats,
        _NOTE_KIND_ONEHOT[top_idx],
        _ACTIVE_PANEL_FRAC[top_idx, None],
        zero_dyn,
    ]
    step_extra_scalars: np.ndarray | None = None
    if use_kind_calibration_features:
        cand_extra, step_extra_scalars = _compute_kind_calibration_extras_seq(
            probs_all,
            base_p,
            base_lp_k,
            p_mk,
            top_idx,
            bb_weights,
        )
        cand_xf_parts.append(cand_extra)
    cand_xf = np.concatenate(cand_xf_parts, axis=-1).astype(np.float32)

    base_p_clip = np.clip(base_p, 1e-9, 1.0)
    mix_ent = -np.sum(base_p_clip * np.log(base_p_clip), axis=-1) / _LOG_N_ARROW_CLASSES
    m_ent = -np.sum(probs_all * lp_all, axis=-1) / _LOG_N_ARROW_CLASSES
    ent_mean = m_ent.mean(axis=0)
    ent_std = m_ent.std(axis=0)
    js_div = np.maximum(0.0, mix_ent - ent_mean)
    top1_agree = np.mean(top1_cls == top_idx[:, 0][None, :], axis=0)

    top1_top2_margin = base_lp_k[:, 0] - base_lp_k[:, min(1, k_val - 1)]
    top1_top5_margin = base_lp_k[:, 0] - base_lp_k[:, min(4, k_val - 1)]
    topk_mass = np.clip(
        np.sum(np.take_along_axis(base_p, top_idx, axis=-1), axis=-1), 0.0, 1.0
    )

    progress = (
        np.arange(n_steps, dtype=np.float64) / float(max(1, n_steps - 1))
        if n_steps > 1
        else np.zeros((1,), dtype=np.float64)
    )
    db_prev_norm = (
        np.log1p(
            np.clip(
                np.asarray(chart.delta_beat_prev, dtype=np.float64),
                0.0,
                float(constants.MAX_DELTA_BEATS),
            )
        )
        / _LOG1P_MAX_BEATS
    )
    db_next_norm = (
        np.log1p(
            np.clip(
                np.asarray(chart.delta_beat_next, dtype=np.float64),
                0.0,
                float(constants.MAX_DELTA_BEATS),
            )
        )
        / _LOG1P_MAX_BEATS
    )
    hold_zeros = np.zeros((n_steps, constants.N_PANELS), dtype=np.float32)
    diff_oh_seq = np.broadcast_to(
        diff_onehot[None, :], (n_steps, len(constants.DIFFICULTY_LABELS))
    ).copy()

    top_w = np.exp(base_lp_k - np.max(base_lp_k, axis=-1, keepdims=True))
    top_w = top_w / np.maximum(np.sum(top_w, axis=-1, keepdims=True), 1e-12)
    cand_f64 = cand_xf.astype(np.float64)
    pool_mean = np.sum(top_w[:, :, None] * cand_f64, axis=1)
    pool_var = np.sum(
        top_w[:, :, None] * (cand_f64 - pool_mean[:, None, :]) ** 2,
        axis=1,
    )
    pool_std = np.sqrt(np.maximum(pool_var, 0.0) + 1e-6)

    scalar_head = np.stack(
        [
            progress,
            mix_ent,
            ent_mean,
            ent_std,
            js_div,
            top1_agree,
            fam_top1_spread,
            top1_top2_margin,
            top1_top5_margin,
            topk_mass,
            db_prev_norm,
            db_next_norm,
        ],
        axis=-1,
    ).astype(np.float32)
    scalar_parts = [scalar_head, hold_zeros, diff_oh_seq]
    if step_extra_scalars is not None:
        scalar_parts.append(step_extra_scalars)
    step_xf = np.concatenate(
        [
            *scalar_parts,
            pool_mean.astype(np.float32),
            pool_std.astype(np.float32),
        ],
        axis=-1,
    ).astype(np.float32)

    return ChartStaticMetaFeatures(
        top_idx=top_idx,
        base_lp_topk=base_lp_k.astype(np.float32),
        cand_xf=cand_xf,
        step_xf=step_xf,
        base_lp_full=base_lp_full,
        top_w=top_w.astype(np.float32),
    )


def build_chart_cand_features(
    model_probs_list: collections.abc.Sequence[np.ndarray],
    chart: datasets.SelectionChart,
    *,
    weights: collections.abc.Sequence[float] | None = None,
    model_families: collections.abc.Sequence[str] | None = None,
    model_backbones: collections.abc.Sequence[str] | None = None,
    use_kind_calibration_features: bool = False,
    top_k: int = DEFAULT_META_TOP_K,
    scores_are_logits: bool = False,
    history_codes: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal meta-stacker sequence tensors for an entire chart.

    Matches step-by-step :func:`build_step_cand_features` identically while
    advancing causal hold and 2-foot stance states from ``history_codes`` (or
    ``chart.arrow_codes`` by default).

    Args:
        model_probs_list: Sequence of ``M`` per-chart ``(T, 256)`` probability
            (or logit) arrays.
        chart: Ground-truth :class:`SelectionChart` supplying timings, beat gaps,
            difficulty, and arrow targets.
        weights: Optional ensemble weights matching ``M``.
        model_families: Optional family names per model.
        model_backbones: Optional audio backbone tags per model.
        use_kind_calibration_features: Whether to append cross-backbone and
            note-kind calibration features.
        top_k: Candidate slate size per step.
        scores_are_logits: Set False for probability arrays (default), True for logits.
        history_codes: Optional ``(T,)`` arrow code trajectory used to advance
            causal hold and stance state instead of ``chart.arrow_codes``.

    Returns:
        Tuple ``(top_idx, base_lp_topk, cand_xf, step_xf, cand_valid, base_lp_full)``
        with leading time dimension ``T = chart.n_steps``.

    Raises:
        ValueError: If model arrays have mismatched shapes or lengths.
    """
    n_models = len(model_probs_list)
    static = build_chart_static_features(
        model_probs_list,
        chart,
        weights=weights,
        model_families=model_families,
        model_backbones=model_backbones,
        use_kind_calibration_features=use_kind_calibration_features,
        top_k=top_k,
        scores_are_logits=scores_are_logits,
    )
    n_steps = int(chart.n_steps)
    k_val = int(static.top_idx.shape[1])
    if n_steps == 0:
        return (
            static.top_idx,
            static.base_lp_topk,
            static.cand_xf,
            static.step_xf,
            np.zeros((0, k_val), dtype=bool),
            static.base_lp_full,
        )

    state_codes = (
        np.asarray(history_codes, dtype=np.int64)
        if history_codes is not None
        else np.asarray(chart.arrow_codes, dtype=np.int64)
    )
    if state_codes.shape != (n_steps,):
        raise ValueError(
            f"Expected history_codes shape ({n_steps},), got {state_codes.shape}"
        )

    top_idx_seq = static.top_idx
    cand_xf_seq = static.cand_xf
    step_xf_seq = static.step_xf
    cand_valid_seq = np.empty((n_steps, k_val), dtype=bool)

    valid_col = 3 * n_models + 19
    crossed_col = 3 * n_models + 20
    f_cand = int(cand_xf_seq.shape[-1])
    pool_mean_off = 21 + (
        _KIND_CAL_STEP_EXTRA_DIM if use_kind_calibration_features else 0
    )
    pool_std_off = pool_mean_off + f_cand

    valid_lut = hold_state.valid_action_mask_table()
    hold_vec_lut = hold_state.hold_bits_vec_table()
    hold_next_lut = hold_state.hold_bits_next_table()

    hold_bits = 0
    foot_state = hold_state.FootStanceState()
    beats_arr = np.asarray(chart.beats, dtype=np.float64)
    times_arr = np.asarray(chart.times_sec, dtype=np.float64)

    for t in range(n_steps):
        t_idx_row = top_idx_seq[t]
        is_last_i = 1 if t == n_steps - 1 else 0
        c_valid = valid_lut[hold_bits, is_last_i, 0, t_idx_row]
        cand_valid_seq[t] = c_valid
        cand_xf_seq[t, :, valid_col] = c_valid
        b_val = float(beats_arr[t])
        t_val = float(times_arr[t])
        cand_xf_seq[t, :, crossed_col] = step_crossed_row(foot_state, b_val, t_val)[
            t_idx_row
        ]
        step_xf_seq[t, 12:16] = hold_vec_lut[hold_bits]

        state_code = int(state_codes[t])
        if 0 <= state_code < constants.N_ARROW_CLASSES:
            hold_bits = int(hold_next_lut[hold_bits, state_code])
        foot_state = hold_state.update_foot_stance_state(
            foot_state,
            state_code,
            b_val,
            t_val,
        )

    # Refresh pool_mean and pool_std strictly for the two dynamic columns.
    top_w_f64 = static.top_w.astype(np.float64)[:, :, None]
    dyn_2 = cand_xf_seq[:, :, valid_col : crossed_col + 1].astype(np.float64)
    dyn_mean = np.sum(top_w_f64 * dyn_2, axis=1)
    dyn_var = np.sum(top_w_f64 * (dyn_2 - dyn_mean[:, None, :]) ** 2, axis=1)
    dyn_std = np.sqrt(np.maximum(dyn_var, 0.0) + 1e-6)
    step_xf_seq[:, pool_mean_off + valid_col : pool_mean_off + crossed_col + 1] = (
        dyn_mean.astype(np.float32)
    )
    step_xf_seq[:, pool_std_off + valid_col : pool_std_off + crossed_col + 1] = (
        dyn_std.astype(np.float32)
    )

    return (
        top_idx_seq,
        static.base_lp_topk,
        cand_xf_seq,
        step_xf_seq,
        cand_valid_seq,
        static.base_lp_full,
    )


__all__ = [
    "ChartStaticMetaFeatures",
    "DEFAULT_META_SEQ_DIM",
    "DEFAULT_META_TOP_K",
    "StepMetaFeatures",
    "build_chart_cand_features",
    "build_chart_static_features",
    "build_step_cand_features",
    "cand_feature_dim",
    "compute_backbone_weights",
    "difficulty_to_index",
    "fill_step_crossed_row",
    "infer_model_backbone",
    "normalize_weights",
    "resolve_backbone_groups",
    "resolve_family_groups",
    "step_crossed_row",
    "step_feature_dim",
]
