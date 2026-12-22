"""Pre-assembly Stage-1 grid-drop augmentation and aux consistency helpers."""

from __future__ import annotations

import numpy as np

from stepcovnet.stage2 import config, constants, hold_state, motif

FAST_INTO_GAP_MAX_PREV_BEATS: float = 0.26
FAST_INTO_GAP_MIN_NEXT_BEATS: float = 0.75
ACTIVE_HOLD_THRESH: float = 0.5
MIN_GRID_DROP_WINDOW: int = 3
MIN_BPM: float = 1.0
SEC_PER_MIN: float = 60.0


def select_grid_drop_kept_rel(
    codes: np.ndarray,
    start: int,
    end: int,
    drop_prob: float,
    rng: np.random.Generator,
    *,
    active_hold_mask: np.ndarray | None = None,
) -> np.ndarray | None:
    """Return sorted relative indices in ``[0, end - start)`` after dropping eligible taps.

    Protects slice boundaries, blanks, out-of-range codes, holds, hold-ends,
    active-hold spans, and jumps. Returns ``None`` when no step is dropped.
    """
    length = end - start
    if length < MIN_GRID_DROP_WINDOW or drop_prob <= 0.0:
        return None
    inner = codes[start + 1 : end - 1]
    in_bounds = (inner > 0) & (inner < constants.N_ARROW_CLASSES)
    safe_inner = np.where(in_bounds, inner, 0)
    eligible = (
        in_bounds
        & (~constants.IS_HOLD_CLASS[safe_inner])
        & (~constants.IS_JUMP_CLASS[safe_inner])
    )
    if active_hold_mask is not None:
        eligible = eligible & (~active_hold_mask[start + 1 : end - 1])
    if not bool(np.any(eligible)):
        return None
    drop_inner = eligible & (rng.random(length - 2) < float(drop_prob))
    if not bool(np.any(drop_inner)):
        return None
    keep_mask = np.ones((length,), dtype=bool)
    keep_mask[1 : length - 1] = ~drop_inner
    return np.flatnonzero(keep_mask)


def compute_jittered_beats_and_bounds(
    *,
    beats_slice: np.ndarray,
    times_slice: np.ndarray,
    jittered_times_slice: np.ndarray,
    bpm: float,
    kept_rel: np.ndarray,
    start: int,
    end: int,
    n_total: int,
    orig_bound_prev_b: float,
    orig_bound_next_b: float,
) -> tuple[np.ndarray, float, float]:
    """Derive jitter-consistent kept beat coords and slice boundary deltas."""
    d_beats_full = (jittered_times_slice - times_slice) * (
        max(MIN_BPM, float(bpm)) / SEC_PER_MIN
    )
    j_beats_kept = beats_slice[kept_rel] + d_beats_full[kept_rel]
    bound_prev_b = (
        max(0.0, float(orig_bound_prev_b) + float(d_beats_full[0]))
        if start > 0
        else 0.0
    )
    bound_next_b = (
        max(0.0, float(orig_bound_next_b) - float(d_beats_full[-1]))
        if end < n_total
        else 0.0
    )
    return j_beats_kept, bound_prev_b, bound_next_b


def refresh_dropped_aux_columns(
    aux_row: np.ndarray,
    raw_kept_codes: np.ndarray,
    kept_beats: np.ndarray,
    kept_times: np.ndarray,
    dataset_config: config.SelectionDatasetConfig,
    *,
    bound_prev_b: float,
    bound_next_b: float,
    octave_scale: float,
    mirror_mode: int = 0,
    prefix_raw_codes: np.ndarray | None = None,
    prefix_beats: np.ndarray | None = None,
    prefix_times: np.ndarray | None = None,
) -> None:
    """Recompute dynamic rhythm, recency, stance, sustain, and lookahead aux cols.

    Preserves causal pre-window history when ``prefix_*`` arrays are supplied
    for ``start > 0``, mirrors ``panel_recency`` and ``foot_stance`` after
    computing on unmirrored codes for Klein-4 parity with ``aux_features``, and
    refreshes ``sustain_to_next[:, 2:6]`` to match ``aux_features.py``.
    """
    new_len = int(raw_kept_codes.shape[0])
    dt_prev = np.empty((new_len,), dtype=np.float32)
    dt_next = np.empty((new_len,), dtype=np.float32)
    if new_len > 1:
        diffs = np.clip(
            np.maximum(0.0, np.diff(kept_beats)) * octave_scale,
            0.0,
            constants.MAX_DELTA_BEATS,
        ).astype(np.float32)
        dt_prev[1:] = diffs
        dt_next[:-1] = diffs
    dt_prev[0] = float(
        np.clip(bound_prev_b * octave_scale, 0.0, constants.MAX_DELTA_BEATS)
    )
    dt_next[-1] = float(
        np.clip(bound_next_b * octave_scale, 0.0, constants.MAX_DELTA_BEATS)
    )
    aux_row[:new_len, 0] = dt_prev
    aux_row[:new_len, 1] = dt_next

    if prefix_raw_codes is not None and (
        dataset_config.use_panel_recency_input or dataset_config.use_foot_stance_input
    ):
        assert prefix_beats is not None and prefix_times is not None
        hist_codes = np.concatenate([prefix_raw_codes, raw_kept_codes])
        hist_beats_s = np.concatenate([prefix_beats, kept_beats]) * octave_scale
        hist_times = np.concatenate([prefix_times, kept_times])
        p_len = int(prefix_raw_codes.shape[0])
    else:
        hist_codes = raw_kept_codes
        hist_beats_s = kept_beats * octave_scale
        hist_times = kept_times
        p_len = 0

    col = 2
    if dataset_config.use_beat_phase:
        col += 1
    if dataset_config.use_hold_state_input:
        col += constants.N_PANELS
    if dataset_config.use_panel_recency_input:
        pr = hold_state.compute_causal_panel_recency(hist_codes, hist_beats_s)[p_len:]
        pr = hold_state.mirror_panel_features(pr, mirror_mode)
        aux_row[:new_len, col : col + constants.N_PANELS] = pr.astype(
            np.float32, copy=False
        )
        col += constants.N_PANELS
    if dataset_config.use_difficulty_input:
        col += 2
    if dataset_config.use_density_input:
        col += 1
    if dataset_config.use_mert_accent_input:
        col += constants.MERT_ACCENT_DIM
    if dataset_config.use_motif_input:
        col += int(dataset_config.motif_feature_dim)
    if dataset_config.use_foot_stance_input:
        fs = hold_state.compute_causal_foot_stance(
            hist_codes, hist_beats_s, hist_times
        )[p_len:]
        fs = hold_state.mirror_foot_stance_features(fs, mirror_mode)
        aux_row[:new_len, col : col + constants.FOOT_STANCE_DIM] = fs.astype(
            np.float32, copy=False
        )
        col += constants.FOOT_STANCE_DIM
    if dataset_config.use_sustain_to_next_input:
        denom = float(np.log1p(constants.MAX_DELTA_BEATS))
        dn_enc = (np.log1p(dt_next) / denom).astype(np.float32)
        aux_row[:new_len, col + 2] = dn_enc
        aux_row[:new_len, col + 3] = 0.0
        aux_row[:new_len, col + 4] = 0.0
        if new_len > 1:
            aux_row[: new_len - 1, col + 3] = dn_enc[1:]
        if new_len > 2:
            aux_row[: new_len - 2, col + 4] = dn_enc[2:]
        aux_row[:new_len, col + 5] = (
            (dt_prev > 0.0)
            & (dt_prev <= FAST_INTO_GAP_MAX_PREV_BEATS)
            & (dt_next >= FAST_INTO_GAP_MIN_NEXT_BEATS)
        ).astype(np.float32)
        col += constants.SUSTAIN_TO_NEXT_DIM
    if dataset_config.use_future_rhythm_lookahead:
        fr = motif.compute_future_rhythm_lookahead_features(dt_prev, dt_next)
        aux_row[:new_len, col : col + fr.shape[1]] = fr


def mask_motif_after_drops(
    aux_row: np.ndarray,
    kept_abs: np.ndarray,
    dataset_config: config.SelectionDatasetConfig,
    *,
    cand_feats: np.ndarray | None = None,
    cand_valid: np.ndarray | None = None,
) -> None:
    """Zero motif aux/candidate inputs on positions immediately after dropped steps."""
    post_drop_pos = np.flatnonzero(kept_abs[1:] != (kept_abs[:-1] + 1)) + 1
    if post_drop_pos.size == 0:
        return
    motif_sl = dataset_config.motif_slice
    if motif_sl is not None:
        aux_row[post_drop_pos, motif_sl[0] : motif_sl[1]] = 0.0
    if cand_feats is not None and cand_valid is not None:
        cand_feats[post_drop_pos] = 0.0
        cand_valid[post_drop_pos] = False


__all__ = [
    "ACTIVE_HOLD_THRESH",
    "FAST_INTO_GAP_MAX_PREV_BEATS",
    "FAST_INTO_GAP_MIN_NEXT_BEATS",
    "MIN_BPM",
    "MIN_GRID_DROP_WINDOW",
    "SEC_PER_MIN",
    "compute_jittered_beats_and_bounds",
    "mask_motif_after_drops",
    "refresh_dropped_aux_columns",
    "select_grid_drop_kept_rel",
]
