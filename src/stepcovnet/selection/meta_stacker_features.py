"""Step- and candidate-level feature extraction for the ensemble meta-stacker."""

from __future__ import annotations

import collections.abc
import dataclasses
import math

import numpy as np

from stepcovnet.selection import constants, datasets, hold_state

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
    w_arr = normalize_weights(n_models, weights)
    fam_groups = resolve_family_groups(n_models, model_families)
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

    w_arr = normalize_weights(n_models, weights)
    fam_groups = resolve_family_groups(n_models, model_families)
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


__all__ = [
    "DEFAULT_META_SEQ_DIM",
    "DEFAULT_META_TOP_K",
    "StepMetaFeatures",
    "build_chart_cand_features",
    "build_step_cand_features",
    "cand_feature_dim",
    "difficulty_to_index",
    "fill_step_crossed_row",
    "normalize_weights",
    "resolve_family_groups",
    "step_feature_dim",
]
