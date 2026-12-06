"""Standalone causal GRU meta-stacker for Stage-2 multi-model ensembling."""

from __future__ import annotations

import collections.abc
import contextlib
import dataclasses
import math
import pathlib
import warnings
import weakref
from typing import Any

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.selection import constants, datasets, hold_state

META_STACKER_FORMAT = "stepcovnet_selection_meta_stacker_v1"
DEFAULT_META_TOP_K = 24
DEFAULT_META_SEQ_DIM = 64

_LOG_N_ARROW_CLASSES = math.log(float(constants.N_ARROW_CLASSES))
_LOG1P_MAX_BEATS = math.log1p(float(constants.MAX_DELTA_BEATS))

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


def cand_feature_dim(n_models: int) -> int:
    """Return per-candidate feature count for ``n_models`` ensemble members.

    Args:
        n_models: Number of Stage-2 models combined by the meta-stacker.

    Returns:
        Integer candidate feature count ``3 * n_models + 21``.
    """
    return 3 * int(n_models) + 21


def step_feature_dim(n_models: int) -> int:
    """Return per-step context feature count for ``n_models`` ensemble members.

    Args:
        n_models: Number of Stage-2 models combined by the meta-stacker.

    Returns:
        Integer step context feature count ``21 + 2 * cand_feature_dim(n_models)``.
    """
    return 21 + 2 * cand_feature_dim(n_models)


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


def _normalize_weights(
    n_models: int, weights: collections.abc.Sequence[float] | None
) -> np.ndarray:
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


def _resolve_family_groups(
    n_models: int,
    model_families: collections.abc.Sequence[str] | None,
) -> list[list[int]]:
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


def fill_step_crossed_row(
    out_row: np.ndarray,
    foot_state: hold_state.FootStanceState | None,
    step_beat: float | None,
    step_time_sec: float | None,
) -> None:
    """Populate a ``(256,)`` crossed-stance indicator row for single-panel presses."""
    out_row.fill(0.0)
    if foot_state is None:
        return
    if not foot_state.held_owner:
        panel_crossed = np.array(
            [
                1.0
                if hold_state.is_crossed_stance(
                    hold_state.update_foot_stance_state(
                        foot_state,
                        _SINGLE_TAP_CODE_BY_PANEL[p_i],
                        step_beat,
                        step_time_sec,
                    )
                )
                else 0.0
                for p_i in range(constants.N_PANELS)
            ],
            dtype=np.float32,
        )
        out_row[:] = panel_crossed @ _SINGLE_PRESS_PANEL_ONEHOT_4X256
    else:
        for code_i in _SINGLE_PRESS_CODES:
            nxt = hold_state.update_foot_stance_state(
                foot_state, code_i, step_beat, step_time_sec
            )
            if hold_state.is_crossed_stance(nxt):
                out_row[code_i] = 1.0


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


def _extract_step_meta_features_from_dists(
    p_m: np.ndarray,
    lp_m: np.ndarray,
    *,
    w_arr: np.ndarray,
    fam_groups: list[list[int]],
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

    cand_xf = np.concatenate(
        [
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
        ],
        axis=-1,
    ).astype(np.float32)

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

    scalars = np.concatenate(
        [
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
    )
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
    w_arr = _normalize_weights(n_models, weights)
    fam_groups = _resolve_family_groups(n_models, model_families)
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


def build_chart_cand_features(
    model_probs_list: collections.abc.Sequence[np.ndarray],
    chart: datasets.SelectionChart,
    *,
    weights: collections.abc.Sequence[float] | None = None,
    model_families: collections.abc.Sequence[str] | None = None,
    top_k: int = DEFAULT_META_TOP_K,
    scores_are_logits: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal meta-stacker sequence tensors for an entire chart.

    Matches step-by-step :func:`build_step_cand_features` identically while
    advancing causal hold and 2-foot stance states from ``chart.arrow_codes``.

    Args:
        model_probs_list: Sequence of ``M`` per-chart ``(T, 256)`` probability
            (or logit) arrays.
        chart: Ground-truth :class:`SelectionChart` supplying timings, beat gaps,
            difficulty, and arrow targets.
        weights: Optional ensemble weights matching ``M``.
        model_families: Optional family names per model.
        top_k: Candidate slate size per step.
        scores_are_logits: Set False for probability arrays (default), True for logits.

    Returns:
        Tuple ``(top_idx, base_lp_topk, cand_xf, step_xf, cand_valid, base_lp_full)``
        with leading time dimension ``T = chart.n_steps``.

    Raises:
        ValueError: If model arrays have mismatched shapes or lengths.
    """
    n_models = len(model_probs_list)
    if n_models < 1:
        raise ValueError("model_probs_list must contain at least one model array")
    n_steps = int(chart.n_steps)
    k_val = max(1, min(int(top_k), constants.N_ARROW_CLASSES))
    f_cand = cand_feature_dim(n_models)
    f_step = step_feature_dim(n_models)

    if n_steps == 0:
        return (
            np.zeros((0, k_val), dtype=np.int64),
            np.zeros((0, k_val), dtype=np.float32),
            np.zeros((0, k_val, f_cand), dtype=np.float32),
            np.zeros((0, f_step), dtype=np.float32),
            np.zeros((0, k_val), dtype=bool),
            np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32),
        )

    for arr in model_probs_list:
        if arr.shape != (n_steps, constants.N_ARROW_CLASSES):
            raise ValueError(
                f"Expected shape ({n_steps}, {constants.N_ARROW_CLASSES}), got {arr.shape}"
            )

    w_arr = _normalize_weights(n_models, weights)
    fam_groups = _resolve_family_groups(n_models, model_families)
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

    top_idx_seq = np.empty((n_steps, k_val), dtype=np.int64)
    base_lp_topk_seq = np.empty((n_steps, k_val), dtype=np.float32)
    cand_xf_seq = np.empty((n_steps, k_val, f_cand), dtype=np.float32)
    step_xf_seq = np.empty((n_steps, f_step), dtype=np.float32)
    cand_valid_seq = np.empty((n_steps, k_val), dtype=bool)
    base_lp_full_seq = np.empty((n_steps, constants.N_ARROW_CLASSES), dtype=np.float32)

    holding = np.zeros((constants.N_PANELS,), dtype=np.float32)
    foot_state = hold_state.FootStanceState()

    for t in range(n_steps):
        progress = float(t) / float(max(1, n_steps - 1)) if n_steps > 1 else 0.0
        feats = _extract_step_meta_features_from_dists(
            probs_all[:, t, :],
            lp_all[:, t, :],
            w_arr=w_arr,
            fam_groups=fam_groups,
            holding=holding,
            is_last_step=(t == n_steps - 1),
            progress=progress,
            delta_beat_prev=float(chart.delta_beat_prev[t]),
            delta_beat_next=float(chart.delta_beat_next[t]),
            diff_onehot=diff_onehot,
            foot_state=foot_state,
            step_beat=float(chart.beats[t]),
            step_time_sec=float(chart.times_sec[t]),
            top_k=k_val,
        )
        top_idx_seq[t] = feats.top_idx
        base_lp_topk_seq[t] = feats.base_lp_topk
        cand_xf_seq[t] = feats.cand_xf
        step_xf_seq[t] = feats.step_xf
        cand_valid_seq[t] = feats.cand_valid
        base_lp_full_seq[t] = feats.base_lp_full

        gt_code = int(chart.arrow_codes[t])
        holding = hold_state.update_hold_state(holding, gt_code)
        foot_state = hold_state.update_foot_stance_state(
            foot_state,
            gt_code,
            float(chart.beats[t]),
            float(chart.times_sec[t]),
        )

    return (
        top_idx_seq,
        base_lp_topk_seq,
        cand_xf_seq,
        step_xf_seq,
        cand_valid_seq,
        base_lp_full_seq,
    )


class CausalEnsembleMetaStacker(nn.Module):
    """Strictly causal chart-sequence Top-K residual neural meta-stacker."""

    def __init__(
        self,
        *,
        n_models: int,
        top_k: int = DEFAULT_META_TOP_K,
        seq_dim: int = DEFAULT_META_SEQ_DIM,
        model_families: collections.abc.Sequence[str] = (),
        weights: collections.abc.Sequence[float] = (),
        dropout: float = 0.3,
    ) -> None:
        """Initialize the causal GRU Top-K residual meta-stacker.

        Args:
            n_models: Number of Stage-2 ensemble members expected at inference.
            top_k: Number of Top-K candidates per step scored by the residual net.
            seq_dim: Hidden dimension of the 2-layer causal GRU backbone.
            model_families: Canonical family tags aligned with ensemble members.
            weights: Normalized Stage-0 ensemble weights matching members.
            dropout: Dropout probability across MLP and GRU layers.
        """
        super().__init__()
        self.n_models = int(n_models)
        self.top_k = int(top_k)
        self.seq_dim = max(8, int(seq_dim))
        self.dropout = float(dropout)
        self.n_cand_feats = cand_feature_dim(self.n_models)
        self.n_step_feats = step_feature_dim(self.n_models)
        self.model_families = tuple(str(f) for f in model_families) or tuple(
            f"model_{i}" for i in range(self.n_models)
        )
        self.weights = (
            tuple(float(w) for w in weights)
            if weights
            else tuple(1.0 / float(max(1, self.n_models)) for _ in range(self.n_models))
        )

        self.register_buffer(
            "mu_xf", torch.zeros(1, 1, self.n_cand_feats, dtype=torch.float32)
        )
        self.register_buffer(
            "sd_xf", torch.ones(1, 1, self.n_cand_feats, dtype=torch.float32)
        )
        self.register_buffer(
            "mu_sc", torch.zeros(1, 1, self.n_step_feats, dtype=torch.float32)
        )
        self.register_buffer(
            "sd_sc", torch.ones(1, 1, self.n_step_feats, dtype=torch.float32)
        )
        self._gpu_cache_dev: torch.device | None = None
        self._gpu_note_kind_onehot: torch.Tensor | None = None
        self._gpu_active_panel_frac: torch.Tensor | None = None
        self._gpu_rank_norm: torch.Tensor | None = None
        self._gpu_fam_groups = _resolve_family_groups(
            self.n_models, self.model_families
        )
        self._gpu_fam_weights: torch.Tensor | None = None
        self._gpu_weights_key: tuple[float, ...] | None = None
        self._gpu_weights_t: torch.Tensor | None = None

        d = self.seq_dim
        cand_hid = max(16, d // 2)
        self.cand_in = nn.Sequential(
            nn.Linear(self.n_cand_feats, cand_hid),
            nn.GELU(),
            nn.Dropout(self.dropout),
        )
        self.step_proj = nn.Sequential(
            nn.Linear(self.n_step_feats + cand_hid, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(self.dropout),
        )
        self.seq_gru = nn.GRU(
            d,
            d,
            num_layers=2,
            batch_first=True,
            dropout=self.dropout,
            bidirectional=False,
        )
        self.seq_norm = nn.LayerNorm(d)
        self.head = nn.Sequential(
            nn.Linear(cand_hid + d, d),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(d, 1),
        )
        last_linear = self.head[-1]
        assert isinstance(last_linear, nn.Linear)
        nn.init.zeros_(last_linear.weight)
        nn.init.zeros_(last_linear.bias)
        self.alpha = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

    def set_normalization(
        self,
        mu_xf: np.ndarray,
        sd_xf: np.ndarray,
        mu_sc: np.ndarray,
        sd_sc: np.ndarray,
    ) -> None:
        """Populate z-score normalization buffers from training statistics.

        Args:
            mu_xf: Candidate feature means matching ``n_cand_feats``.
            sd_xf: Candidate feature standard deviations matching ``n_cand_feats``.
            mu_sc: Step feature means matching ``n_step_feats``.
            sd_sc: Step feature standard deviations matching ``n_step_feats``.
        """
        device = self.alpha.device
        self.get_buffer("mu_xf").copy_(
            torch.as_tensor(mu_xf, dtype=torch.float32, device=device).reshape(
                1, 1, self.n_cand_feats
            )
        )
        self.get_buffer("sd_xf").copy_(
            torch.as_tensor(sd_xf, dtype=torch.float32, device=device)
            .clamp(min=1e-5)
            .reshape(1, 1, self.n_cand_feats)
        )
        self.get_buffer("mu_sc").copy_(
            torch.as_tensor(mu_sc, dtype=torch.float32, device=device).reshape(
                1, 1, self.n_step_feats
            )
        )
        self.get_buffer("sd_sc").copy_(
            torch.as_tensor(sd_sc, dtype=torch.float32, device=device)
            .clamp(min=1e-5)
            .reshape(1, 1, self.n_step_feats)
        )

    def _gru_single_step_eval(
        self,
        step_in: torch.Tensor,
        hidden: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return single-step GRU output and next hidden state using pure-GEMM ops.

        Args:
            step_in: Single-step projected input ``(B, 1, D)``.
            hidden: Optional previous GRU hidden state ``(L, B, D)``.
        """
        x = step_in[:, 0, :]
        b = int(x.shape[0])
        h_dim = int(self.seq_gru.hidden_size)
        next_hs: list[torch.Tensor] = []
        for layer_i in range(int(self.seq_gru.num_layers)):
            h_prev = hidden[layer_i] if hidden is not None else x.new_zeros((b, h_dim))
            w_ih = getattr(self.seq_gru, f"weight_ih_l{layer_i}")
            w_hh = getattr(self.seq_gru, f"weight_hh_l{layer_i}")
            b_ih = getattr(self.seq_gru, f"bias_ih_l{layer_i}", None)
            b_hh = getattr(self.seq_gru, f"bias_hh_l{layer_i}", None)
            gi = nn.functional.linear(x, w_ih, b_ih)
            gh = nn.functional.linear(h_prev, w_hh, b_hh)
            i_r, i_z, i_n = gi.chunk(3, dim=-1)
            h_r, h_z, h_n = gh.chunk(3, dim=-1)
            r_gate = torch.sigmoid(i_r + h_r)
            z_gate = torch.sigmoid(i_z + h_z)
            n_gate = torch.tanh(i_n + r_gate * h_n)
            h_new = n_gate + z_gate * (h_prev - n_gate)
            next_hs.append(h_new)
            x = h_new
        return x.unsqueeze(1), torch.stack(next_hs, dim=0)

    def _forward_seq(
        self,
        base_lp: torch.Tensor,
        cand_xf: torch.Tensor,
        step_xf: torch.Tensor,
        *,
        hidden: torch.Tensor | None = None,
        cand_valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Top-K residual deltas ``(B, T, K)`` and updated GRU hidden state."""
        mu_xf = torch.as_tensor(self.mu_xf)
        sd_xf = torch.as_tensor(self.sd_xf)
        mu_sc = torch.as_tensor(self.mu_sc)
        sd_sc = torch.as_tensor(self.sd_sc)
        c_norm = (cand_xf - mu_xf.unsqueeze(1)) / sd_xf.unsqueeze(1)
        s_norm = (step_xf - mu_sc) / sd_sc
        cand_emb = self.cand_in(c_norm)
        if cand_valid_mask is not None:
            row_has_valid = cand_valid_mask.any(dim=-1, keepdim=True)
            eff_mask: torch.Tensor | None = torch.where(
                row_has_valid, cand_valid_mask, True
            )
            masked_base = base_lp.masked_fill(~eff_mask, -1e9)
        else:
            eff_mask = None
            masked_base = base_lp
        p_k = torch.softmax(masked_base, dim=-1)
        cand_pool = torch.sum(p_k.unsqueeze(-1) * cand_emb, dim=-2)
        step_in = self.step_proj(torch.cat([s_norm, cand_pool], dim=-1))
        if (
            not self.training
            and int(step_in.shape[1]) == 1
            and not bool(self.seq_gru.bidirectional)
        ):
            seq_out, next_hidden = self._gru_single_step_eval(step_in, hidden)
        else:
            seq_out, next_hidden = self.seq_gru(step_in, hidden)
        h = self.seq_norm(step_in + seq_out)
        h_exp = h.unsqueeze(-2).expand(-1, -1, cand_emb.shape[-2], -1)
        delta_z = self.head(torch.cat([cand_emb, h_exp], dim=-1)).squeeze(-1)
        if eff_mask is not None:
            delta_z = delta_z.masked_fill(~eff_mask, 0.0)
        return delta_z, next_hidden

    def forward(
        self,
        base_lp: torch.Tensor,
        cand_xf: torch.Tensor,
        step_xf: torch.Tensor,
        cand_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return Top-K residual deltas ``(B, T, K)`` across a sequence.

        Args:
            base_lp: Weighted base Top-K log-probs ``(B, T, K)``.
            cand_xf: Candidate features ``(B, T, K, n_cand_feats)``.
            step_xf: Step context features ``(B, T, n_step_feats)``.
            cand_valid_mask: Optional boolean legal action mask ``(B, T, K)``.

        Returns:
            Additive residual logits ``delta_z`` of shape ``(B, T, K)``.
        """
        delta_z, _ = self._forward_seq(
            base_lp, cand_xf, step_xf, cand_valid_mask=cand_valid_mask
        )
        return delta_z

    def forward_step(
        self,
        base_lp: torch.Tensor,
        cand_xf: torch.Tensor,
        step_xf: torch.Tensor,
        *,
        hidden: torch.Tensor | None = None,
        cand_valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run a single causal decoding step and return ``(delta_z, next_hidden)``.

        Args:
            base_lp: Weighted base Top-K log-probs ``(B, K)``.
            cand_xf: Candidate features ``(B, K, n_cand_feats)``.
            step_xf: Step context features ``(B, n_step_feats)``.
            hidden: Optional GRU hidden state ``(2, B, seq_dim)``.
            cand_valid_mask: Optional boolean legal action mask ``(B, K)``.

        Returns:
            Tuple ``(delta_z, next_hidden)`` with shapes ``(B, K)`` and
            ``(2, B, seq_dim)``.
        """
        delta_seq, next_hidden = self._forward_seq(
            base_lp.unsqueeze(1),
            cand_xf.unsqueeze(1),
            step_xf.unsqueeze(1),
            hidden=hidden,
            cand_valid_mask=(
                cand_valid_mask.unsqueeze(1) if cand_valid_mask is not None else None
            ),
        )
        return delta_seq[:, 0, :], next_hidden

    def apply_full_logits(
        self,
        base_lp_full: torch.Tensor,
        top_idx: torch.Tensor,
        delta_z: torch.Tensor,
    ) -> torch.Tensor:
        """Apply ``alpha * base_lp_full + scatter_add(top_idx, delta_z)``.

        Args:
            base_lp_full: Full 256-class log-probs ``(..., 256)``.
            top_idx: Candidate class indices ``(..., K)``.
            delta_z: Residual logits ``(..., K)``.

        Returns:
            Updated 256-class logits matching ``base_lp_full.shape``.
        """
        out = self.alpha * base_lp_full
        return out.scatter_add(-1, top_idx, delta_z)

    @torch.inference_mode()
    def refine_step_logits(
        self,
        step_logits: collections.abc.Sequence[np.ndarray] | np.ndarray,
        *,
        weights: collections.abc.Sequence[float] | None = None,
        holding: np.ndarray,
        is_last_step: bool,
        progress: float,
        delta_beat_prev: float,
        delta_beat_next: float,
        difficulty: str | int,
        foot_state: hold_state.FootStanceState | None = None,
        step_beat: float | None = None,
        step_time_sec: float | None = None,
        hidden: torch.Tensor | None = None,
        device: torch.device | None = None,
    ) -> tuple[np.ndarray, torch.Tensor]:
        """Score one free-run step and return updated 256-class logits + GRU hidden.

        Args:
            step_logits: Per-model ``(256,)`` logit vectors at step ``t``.
            weights: Optional ensemble weight override (defaults to stored weights).
            holding: Active 4-panel hold vector prior to step ``t``.
            is_last_step: Whether step ``t`` is the final step.
            progress: Normalized chart position in ``[0.0, 1.0]``.
            delta_beat_prev: Beat gap since preceding step.
            delta_beat_next: Beat gap until next step.
            difficulty: Difficulty label or index.
            foot_state: Causal 2-foot stance prior to step ``t``.
            step_beat: Optional current beat timestamp.
            step_time_sec: Optional current timestamp in seconds.
            hidden: Optional GRU hidden state ``(2, 1, seq_dim)``.
            device: Optional target device override.

        Returns:
            Tuple ``(refined_logits_256, next_hidden)``.

        Raises:
            ValueError: If ``len(step_logits) != self.n_models``.
        """
        if len(step_logits) != self.n_models:
            raise ValueError(
                f"CausalEnsembleMetaStacker expects {self.n_models} models, "
                f"got {len(step_logits)}"
            )
        target_dev = device if device is not None else self.alpha.device
        eff_weights = weights if weights is not None else self.weights
        feats = build_step_cand_features(
            step_logits,
            weights=eff_weights,
            model_families=self.model_families,
            holding=holding,
            is_last_step=is_last_step,
            progress=progress,
            delta_beat_prev=delta_beat_prev,
            delta_beat_next=delta_beat_next,
            difficulty=difficulty,
            foot_state=foot_state,
            step_beat=step_beat,
            step_time_sec=step_time_sec,
            top_k=self.top_k,
            scores_are_logits=True,
        )
        t_base = torch.from_numpy(feats.base_lp_topk[None, :]).to(target_dev)
        t_cand = torch.from_numpy(feats.cand_xf[None, :, :]).to(target_dev)
        t_step = torch.from_numpy(feats.step_xf[None, :]).to(target_dev)
        t_valid = torch.from_numpy(feats.cand_valid[None, :]).to(target_dev)
        delta_z, next_hidden = self.forward_step(
            t_base,
            t_cand,
            t_step,
            hidden=hidden,
            cand_valid_mask=t_valid,
        )
        delta_np = delta_z[0].float().detach().cpu().numpy()
        alpha_f = float(self.alpha.item())
        out_logits = (feats.base_lp_full * alpha_f).astype(np.float32, copy=True)
        np.add.at(out_logits, feats.top_idx, delta_np.astype(np.float32))
        return out_logits, next_hidden

    def _ensure_gpu_meta_buffers(
        self,
        device: torch.device,
        weights: collections.abc.Sequence[float],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        k_val = max(1, min(int(self.top_k), constants.N_ARROW_CLASSES))
        if (
            self._gpu_cache_dev != device
            or self._gpu_note_kind_onehot is None
            or self._gpu_active_panel_frac is None
            or self._gpu_rank_norm is None
        ):
            self._gpu_cache_dev = device
            self._gpu_note_kind_onehot = torch.from_numpy(_NOTE_KIND_ONEHOT).to(
                device=device, dtype=torch.float32
            )
            self._gpu_active_panel_frac = torch.from_numpy(_ACTIVE_PANEL_FRAC).to(
                device=device, dtype=torch.float32
            )
            self._gpu_rank_norm = torch.arange(
                k_val, device=device, dtype=torch.float32
            ) / max(1.0, float(k_val - 1))
            if self._gpu_fam_groups:
                fw_np = np.zeros(
                    (len(self._gpu_fam_groups), self.n_models), dtype=np.float32
                )
                for fi, grp in enumerate(self._gpu_fam_groups):
                    if grp:
                        fw_np[fi, grp] = 1.0 / float(len(grp))
                self._gpu_fam_weights = torch.from_numpy(fw_np).to(device=device)
            else:
                self._gpu_fam_weights = None
        w_key = tuple(float(w) for w in weights)
        if (
            self._gpu_weights_t is None
            or self._gpu_weights_key != w_key
            or self._gpu_weights_t.device != device
        ):
            w_np = _normalize_weights(self.n_models, w_key).astype(np.float32)
            self._gpu_weights_key = w_key
            self._gpu_weights_t = torch.from_numpy(w_np).to(device=device)
        assert (
            self._gpu_weights_t is not None
            and self._gpu_note_kind_onehot is not None
            and self._gpu_active_panel_frac is not None
            and self._gpu_rank_norm is not None
        )
        return (
            self._gpu_weights_t,
            self._gpu_note_kind_onehot,
            self._gpu_active_panel_frac,
            self._gpu_rank_norm,
        )

    def _refine_step_logits_from_gpu_inputs(
        self,
        step_logits_gpu: torch.Tensor,
        *,
        w_t: torch.Tensor,
        nk_onehot: torch.Tensor,
        act_frac: torch.Tensor,
        rank_norm: torch.Tensor,
        legal_t: torch.Tensor,
        crossed_full: torch.Tensor,
        cpu_tail_t: torch.Tensor,
        hidden_t: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure-GPU step feature extraction and residual refinement."""
        b = int(step_logits_gpu.shape[0])
        k_val = int(rank_norm.shape[0])
        target_dev = step_logits_gpu.device

        logits_f = step_logits_gpu.float()
        probs = torch.softmax(logits_f, dim=-1).clamp(min=1e-9)
        log_probs = torch.log(probs)
        base_p = torch.einsum("m,bmc->bc", w_t, probs)
        base_p = base_p / base_p.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        base_lp_full = torch.log(base_p.clamp(min=1e-12))

        base_lp_k, top_idx = torch.topk(base_lp_full, k=k_val, dim=-1, sorted=True)
        idx_exp = top_idx.unsqueeze(1).expand(b, self.n_models, k_val)
        p_mk = torch.gather(probs, -1, idx_exp)
        lp_mk = torch.gather(log_probs, -1, idx_exp)
        lp_rel = lp_mk - base_lp_k.unsqueeze(1)

        top1_cls = probs.argmax(dim=-1, keepdim=True)
        top1_vote = (top1_cls == top_idx.unsqueeze(1)).float().mean(dim=1)
        top3_k = min(3, constants.N_ARROW_CLASSES)
        top3_cls = torch.topk(probs, k=top3_k, dim=-1, sorted=False).indices
        top3_vote = (
            (top3_cls.unsqueeze(-1) == top_idx.unsqueeze(1).unsqueeze(2))
            .any(dim=2)
            .float()
            .mean(dim=1)
        )

        fam_w = self._gpu_fam_weights
        if fam_w is not None:
            fam_lp = torch.einsum("fm,bmk->bfk", fam_w, lp_mk)
            fam_range = fam_lp.max(dim=1).values - fam_lp.min(dim=1).values
            fam_std = fam_lp.std(dim=1, unbiased=False)
            top1_p_all = torch.gather(
                probs, -1, top_idx[:, :1].unsqueeze(1).expand(b, self.n_models, 1)
            ).squeeze(-1)
            fam_top1_p = torch.einsum("fm,bm->bf", fam_w, top1_p_all)
            fam_top1_spread = fam_top1_p.std(dim=1, unbiased=False)
        else:
            fam_range = torch.zeros((b, k_val), device=target_dev, dtype=torch.float32)
            fam_std = torch.zeros((b, k_val), device=target_dev, dtype=torch.float32)
            fam_top1_spread = torch.zeros((b,), device=target_dev, dtype=torch.float32)

        cand_valid = torch.gather(legal_t, -1, top_idx)
        crossed_k = torch.gather(crossed_full, -1, top_idx)

        gap_top1 = base_lp_k - base_lp_k[:, :1]
        cand_stats = torch.stack(
            [
                lp_mk.mean(dim=1),
                lp_mk.std(dim=1, unbiased=False),
                lp_mk.min(dim=1).values,
                lp_mk.max(dim=1).values,
                p_mk.mean(dim=1),
                p_mk.std(dim=1, unbiased=False),
                p_mk.max(dim=1).values,
                top1_vote,
                top3_vote,
                fam_range,
                fam_std,
                rank_norm.unsqueeze(0).expand(b, k_val),
                gap_top1,
            ],
            dim=-1,
        )
        cand_xf = torch.cat(
            [
                lp_mk.transpose(1, 2),
                lp_rel.transpose(1, 2),
                p_mk.transpose(1, 2),
                cand_stats,
                nk_onehot[top_idx],
                act_frac[top_idx].unsqueeze(-1),
                cand_valid.float().unsqueeze(-1),
                crossed_k.unsqueeze(-1),
            ],
            dim=-1,
        )

        mix_ent = (
            -(base_p.clamp(min=1e-9) * torch.log(base_p.clamp(min=1e-9))).sum(dim=-1)
            / _LOG_N_ARROW_CLASSES
        )
        m_ent = -(probs * log_probs).sum(dim=-1) / _LOG_N_ARROW_CLASSES
        ent_mean = m_ent.mean(dim=1)
        ent_std = m_ent.std(dim=1, unbiased=False)
        js_div = torch.clamp(mix_ent - ent_mean, min=0.0)
        top1_agree = (top1_cls.squeeze(-1) == top_idx[:, :1]).float().mean(dim=1)
        top1_top2_margin = base_lp_k[:, 0] - base_lp_k[:, min(1, k_val - 1)]
        top1_top5_margin = base_lp_k[:, 0] - base_lp_k[:, min(4, k_val - 1)]
        topk_mass = torch.gather(base_p, -1, top_idx).sum(dim=-1).clamp(0.0, 1.0)

        top_w = torch.softmax(base_lp_k, dim=-1)
        pool_mean = (top_w.unsqueeze(-1) * cand_xf).sum(dim=1)
        pool_var = (top_w.unsqueeze(-1) * (cand_xf - pool_mean.unsqueeze(1)) ** 2).sum(
            dim=1
        )
        pool_std = torch.sqrt(torch.clamp(pool_var, min=0.0) + 1e-6)

        scalars = torch.stack(
            [
                cpu_tail_t[:, 0],
                mix_ent,
                ent_mean,
                ent_std,
                js_div,
                top1_agree,
                fam_top1_spread,
                top1_top2_margin,
                top1_top5_margin,
                topk_mass,
                cpu_tail_t[:, 1],
                cpu_tail_t[:, 2],
            ],
            dim=-1,
        )
        step_xf = torch.cat([scalars, cpu_tail_t[:, 3:], pool_mean, pool_std], dim=-1)
        delta_z, next_hidden = self.forward_step(
            base_lp_k,
            cand_xf,
            step_xf,
            hidden=hidden_t,
            cand_valid_mask=cand_valid,
        )
        out_logits = self.apply_full_logits(base_lp_full, top_idx, delta_z)
        return out_logits, next_hidden

    @torch.inference_mode()
    def refine_step_logits_batched(
        self,
        step_logits_gpu: torch.Tensor,
        *,
        weights: collections.abc.Sequence[float] | None = None,
        holding: np.ndarray,
        is_last_step: np.ndarray,
        progress: np.ndarray,
        delta_beat_prev: np.ndarray,
        delta_beat_next: np.ndarray,
        diff_onehot: np.ndarray,
        foot_states: collections.abc.Sequence[hold_state.FootStanceState | None]
        | None = None,
        step_beats: np.ndarray | None = None,
        step_times_sec: np.ndarray | None = None,
        hidden: torch.Tensor | None = None,
        use_cudagraph: bool = True,
        precomputed_legal_np: np.ndarray | None = None,
        precomputed_crossed_np: np.ndarray | None = None,
        precomputed_tail_np: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Batched GPU meta-stacker refinement over stacked logits ``(B, M, 256)``."""
        if step_logits_gpu.ndim != 3 or int(step_logits_gpu.shape[1]) != self.n_models:
            raise ValueError(
                f"Expected step_logits_gpu shape (B, {self.n_models}, 256), "
                f"got {tuple(step_logits_gpu.shape)}"
            )
        b = int(step_logits_gpu.shape[0])
        target_dev = step_logits_gpu.device
        eff_weights = weights if weights is not None else self.weights
        w_t, nk_onehot, act_frac, rank_norm = self._ensure_gpu_meta_buffers(
            target_dev, eff_weights
        )

        # Build tiny per-chart legality and crossed single-tap panel masks on CPU (< 2 KB).
        if precomputed_legal_np is not None:
            legal_np = precomputed_legal_np
        else:
            legal_np = np.empty((b, constants.N_ARROW_CLASSES), dtype=bool)
            for bi in range(b):
                legal_np[bi] = hold_state.valid_action_mask(
                    holding[bi], is_last_step=bool(is_last_step[bi])
                )

        if precomputed_crossed_np is not None:
            crossed_full_np = precomputed_crossed_np
        else:
            crossed_full_np = np.empty((b, constants.N_ARROW_CLASSES), dtype=np.float32)
            for bi in range(b):
                fs = foot_states[bi] if foot_states is not None else None
                sb = float(step_beats[bi]) if step_beats is not None else None
                st = float(step_times_sec[bi]) if step_times_sec is not None else None
                fill_step_crossed_row(crossed_full_np[bi], fs, sb, st)

        if precomputed_tail_np is not None:
            cpu_tail_np = precomputed_tail_np
        else:
            db_prev_np = (
                np.log1p(
                    np.clip(
                        np.asarray(delta_beat_prev, dtype=np.float32),
                        0.0,
                        float(constants.MAX_DELTA_BEATS),
                    )
                )
                / _LOG1P_MAX_BEATS
            ).astype(np.float32)
            db_next_np = (
                np.log1p(
                    np.clip(
                        np.asarray(delta_beat_next, dtype=np.float32),
                        0.0,
                        float(constants.MAX_DELTA_BEATS),
                    )
                )
                / _LOG1P_MAX_BEATS
            ).astype(np.float32)
            cpu_tail_np = np.concatenate(
                [
                    np.asarray(progress, dtype=np.float32).reshape(b, 1),
                    db_prev_np.reshape(b, 1),
                    db_next_np.reshape(b, 1),
                    np.asarray(holding, dtype=np.float32).reshape(
                        b, constants.N_PANELS
                    ),
                    np.asarray(diff_onehot, dtype=np.float32).reshape(
                        b, len(constants.DIFFICULTY_LABELS)
                    ),
                ],
                axis=-1,
            )

        if use_cudagraph and target_dev.type == "cuda":
            runner = _get_or_create_meta_cg_runner(
                self,
                batch_size=b,
                device=target_dev,
                weights_key=tuple(float(x) for x in eff_weights),
                w_t=w_t,
                nk_onehot=nk_onehot,
                act_frac=act_frac,
                rank_norm=rank_norm,
                tail_dim=int(cpu_tail_np.shape[1]),
            )
            if runner is not None:
                return runner.run_step(
                    step_logits_gpu,
                    legal_np=legal_np,
                    crossed_full_np=crossed_full_np,
                    cpu_tail_np=cpu_tail_np,
                    hidden=hidden,
                )

        legal_t = torch.from_numpy(legal_np).to(device=target_dev)
        crossed_full = torch.from_numpy(crossed_full_np).to(device=target_dev)
        cpu_tail_t = torch.from_numpy(cpu_tail_np).to(device=target_dev)
        return self._refine_step_logits_from_gpu_inputs(
            step_logits_gpu,
            w_t=w_t,
            nk_onehot=nk_onehot,
            act_frac=act_frac,
            rank_norm=rank_norm,
            legal_t=legal_t,
            crossed_full=crossed_full,
            cpu_tail_t=cpu_tail_t,
            hidden_t=hidden,
        )


class _MetaStackerCudaGraphRunner:
    """Reusable CUDAGraph step runner for :meth:`CausalEnsembleMetaStacker.refine_step_logits_batched`."""

    def __init__(
        self,
        meta_stacker: CausalEnsembleMetaStacker,
        *,
        batch_size: int,
        device: torch.device,
        w_t: torch.Tensor,
        nk_onehot: torch.Tensor,
        act_frac: torch.Tensor,
        rank_norm: torch.Tensor,
        tail_dim: int,
    ) -> None:
        self.meta_stacker = meta_stacker
        self.batch_size = int(batch_size)
        self.device = device
        self.logits_buf = torch.zeros(
            (self.batch_size, meta_stacker.n_models, constants.N_ARROW_CLASSES),
            device=device,
            dtype=torch.float32,
        )
        self.legal_buf = torch.zeros(
            (self.batch_size, constants.N_ARROW_CLASSES),
            device=device,
            dtype=torch.bool,
        )
        self.crossed_buf = torch.zeros(
            (self.batch_size, constants.N_ARROW_CLASSES),
            device=device,
            dtype=torch.float32,
        )
        self.tail_buf = torch.zeros(
            (self.batch_size, tail_dim),
            device=device,
            dtype=torch.float32,
        )
        gru_layers = int(meta_stacker.seq_gru.num_layers)
        gru_hidden = int(meta_stacker.seq_gru.hidden_size)
        self.hidden_buf = torch.zeros(
            (gru_layers, self.batch_size, gru_hidden),
            device=device,
            dtype=torch.float32,
        )
        self.out_buf = torch.empty(
            (self.batch_size, constants.N_ARROW_CLASSES),
            device=device,
            dtype=torch.float32,
        )

        ms = meta_stacker
        logits_b = self.logits_buf
        legal_b = self.legal_buf
        crossed_b = self.crossed_buf
        tail_b = self.tail_buf
        hid_b = self.hidden_buf

        def _gpu_step() -> torch.Tensor:
            out_l, next_h = ms._refine_step_logits_from_gpu_inputs(
                logits_b,
                w_t=w_t,
                nk_onehot=nk_onehot,
                act_frac=act_frac,
                rank_norm=rank_norm,
                legal_t=legal_b,
                crossed_full=crossed_b,
                cpu_tail_t=tail_b,
                hidden_t=hid_b,
            )
            hid_b.copy_(next_h)
            return out_l

        self._step_fn: collections.abc.Callable[[], torch.Tensor] = _gpu_step
        try:
            import torch._dynamo as dynamo  # noqa: PLC0415
            import torch._inductor.config as inductor_cfg  # noqa: PLC0415

            dynamo.config.cache_size_limit = max(
                64, int(dynamo.config.cache_size_limit)
            )
            dynamo.config.accumulated_cache_size_limit = max(
                256, int(dynamo.config.accumulated_cache_size_limit)
            )
            step_fn = torch.compile(_gpu_step, mode="default", fullgraph=False)
            cm: Any = inductor_cfg.patch(freezing=True)
        except Exception:  # noqa: BLE001
            step_fn = _gpu_step
            cm = contextlib.nullcontext()

        side = torch.cuda.Stream(device=device)
        side.wait_stream(torch.cuda.current_stream(device))
        with torch.no_grad(), cm:
            with torch.cuda.stream(side):
                for _ in range(4):
                    self.out_buf.copy_(step_fn())
            torch.cuda.current_stream(device).wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                self.out_buf.copy_(step_fn())
            side.synchronize()
            torch.cuda.current_stream(device).wait_stream(side)
            torch.cuda.current_stream(device).synchronize()
        self.hidden_buf.zero_()
        self._graph = graph

    def run_step(
        self,
        step_logits_gpu: torch.Tensor,
        *,
        legal_np: np.ndarray,
        crossed_full_np: np.ndarray,
        cpu_tail_np: np.ndarray,
        hidden: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Copy CPU/GPU inputs, synchronize hidden state, and replay captured graph."""
        if hidden is None:
            self.hidden_buf.zero_()
        elif hidden is not self.hidden_buf:
            self.hidden_buf.copy_(hidden)
        self.logits_buf.copy_(step_logits_gpu.float(), non_blocking=True)
        self.legal_buf.copy_(torch.from_numpy(legal_np))
        self.crossed_buf.copy_(torch.from_numpy(crossed_full_np))
        self.tail_buf.copy_(torch.from_numpy(cpu_tail_np))
        self._graph.replay()
        return self.out_buf, self.hidden_buf


_META_CG_CACHE: weakref.WeakKeyDictionary[
    CausalEnsembleMetaStacker, dict[tuple[Any, ...], _MetaStackerCudaGraphRunner | None]
] = weakref.WeakKeyDictionary()


def _get_or_create_meta_cg_runner(
    meta_stacker: CausalEnsembleMetaStacker,
    *,
    batch_size: int,
    device: torch.device,
    weights_key: tuple[float, ...],
    w_t: torch.Tensor,
    nk_onehot: torch.Tensor,
    act_frac: torch.Tensor,
    rank_norm: torch.Tensor,
    tail_dim: int,
) -> _MetaStackerCudaGraphRunner | None:
    """Lookup or lazily build static CUDAGraph runner for ``meta_stacker``."""
    per_ms = _META_CG_CACHE.get(meta_stacker)
    if per_ms is None:
        per_ms = {}
        _META_CG_CACHE[meta_stacker] = per_ms
    key = (int(batch_size), str(device), weights_key, int(tail_dim))
    if key in per_ms:
        return per_ms[key]
    try:
        runner: _MetaStackerCudaGraphRunner | None = _MetaStackerCudaGraphRunner(
            meta_stacker,
            batch_size=batch_size,
            device=device,
            w_t=w_t,
            nk_onehot=nk_onehot,
            act_frac=act_frac,
            rank_norm=rank_norm,
            tail_dim=tail_dim,
        )
    except Exception as exc:  # noqa: BLE001
        warnings.warn(
            f"MetaStacker CUDAGraph capture failed; falling back to eager GPU path: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        runner = None
    per_ms[key] = runner
    return runner


def is_meta_stacker_checkpoint(checkpoint_path: str | pathlib.Path) -> bool:
    """Return True if ``checkpoint_path`` holds a saved Stage-2 meta-stacker.

    Args:
        checkpoint_path: Path to a candidate ``.pt`` file.

    Returns:
        True iff the file exists and carries :data:`META_STACKER_FORMAT`.
    """
    path = pathlib.Path(checkpoint_path)
    if not path.is_file():
        return False
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:  # noqa: BLE001
        return False
    return isinstance(payload, dict) and payload.get("format") == META_STACKER_FORMAT


def save_meta_stacker_checkpoint(
    path: str | pathlib.Path,
    model: CausalEnsembleMetaStacker,
    *,
    extra: dict[str, Any] | None = None,
) -> pathlib.Path:
    """Save a trained :class:`CausalEnsembleMetaStacker` checkpoint to ``path``.

    Args:
        path: Output ``.pt`` file path.
        model: Trained meta-stacker module.
        extra: Optional metadata dictionary persisted alongside weights.

    Returns:
        Resolved :class:`pathlib.Path` written to disk.
    """
    out_path = pathlib.Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format": META_STACKER_FORMAT,
        "config": {
            "n_models": int(model.n_models),
            "top_k": int(model.top_k),
            "seq_dim": int(model.seq_dim),
            "model_families": list(model.model_families),
            "weights": list(model.weights),
            "dropout": float(model.dropout),
        },
        "state_dict": model.state_dict(),
    }
    if extra is not None:
        payload["extra"] = extra
    torch.save(payload, out_path)
    return out_path


def load_meta_stacker_checkpoint(
    checkpoint_path: str | pathlib.Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[CausalEnsembleMetaStacker, dict[str, Any]]:
    """Load a :class:`CausalEnsembleMetaStacker` checkpoint from ``checkpoint_path``.

    Args:
        checkpoint_path: Path to a saved ``stepcovnet_selection_meta_stacker_v1`` ``.pt``.
        device: Target compute device (defaults to ``"cpu"``).

    Returns:
        Tuple ``(model, extra)`` with ``model`` set to ``eval()`` on ``device``.

    Raises:
        ValueError: If ``checkpoint_path`` is missing or has an invalid format.
    """
    target_device = (
        runtime.resolve_device(device) if isinstance(device, str) else device
    )
    payload = torch.load(
        pathlib.Path(checkpoint_path), map_location="cpu", weights_only=False
    )
    if (
        not isinstance(payload, dict)
        or payload.get("format") != META_STACKER_FORMAT
        or not isinstance(payload.get("config"), dict)
        or not isinstance(payload.get("state_dict"), dict)
    ):
        raise ValueError(
            f"Unsupported Stage-2 meta-stacker checkpoint: {checkpoint_path}"
        )
    cfg = payload["config"]
    model = CausalEnsembleMetaStacker(
        n_models=int(cfg["n_models"]),
        top_k=int(cfg.get("top_k", DEFAULT_META_TOP_K)),
        seq_dim=int(cfg.get("seq_dim", DEFAULT_META_SEQ_DIM)),
        model_families=cfg.get("model_families", ()),
        weights=cfg.get("weights", ()),
        dropout=float(cfg.get("dropout", 0.3)),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(target_device)
    model.eval()
    extra = payload.get("extra", {})
    return model, extra if isinstance(extra, dict) else {}
