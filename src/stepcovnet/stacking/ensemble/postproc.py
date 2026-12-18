"""Action validity masking, causal KNN smoothing, temperature scaling, and song calibration."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

try:
    from scipy import optimize as scipy_optimize
except ImportError:  # pragma: no cover - optional dependency guard
    scipy_optimize = None  # type: ignore[assignment]
from stepcovnet.stacking.ensemble import common
from stepcovnet.stage2 import config, constants, datasets, hold_state


def chart_valid_action_mask_matrix(chart: datasets.SelectionChart) -> np.ndarray:
    """Return vectorized ``(N, 256)`` hold-validity boolean mask for ``chart``."""
    n = chart.n_steps
    if n == 0:
        return np.zeros((0, constants.N_ARROW_CLASSES), dtype=bool)
    h_bits = (
        (chart.hold_states[:, 0] > 0.5).astype(np.int64)
        | ((chart.hold_states[:, 1] > 0.5).astype(np.int64) << 1)
        | ((chart.hold_states[:, 2] > 0.5).astype(np.int64) << 2)
        | ((chart.hold_states[:, 3] > 0.5).astype(np.int64) << 3)
    )
    is_last = np.zeros((n,), dtype=np.int64)
    is_last[-1] = 1
    return hold_state.valid_action_mask_table()[h_bits, is_last, 0]


def apply_chart_valid_action_mask(
    chart: datasets.SelectionChart, probs: np.ndarray
) -> np.ndarray:
    """Zero illegal hold-state transitions via ``hold_state.valid_action_mask``."""
    n = chart.n_steps
    if n == 0:
        return probs
    legal = chart_valid_action_mask_matrix(chart)
    masked = np.where(legal, probs, 0.0).astype(np.float32)
    row_sums = masked.sum(axis=-1, keepdims=True)
    safe_probs = np.where(
        row_sums > 1e-12,
        masked / np.maximum(row_sums, 1e-12),
        probs,
    )
    return safe_probs.astype(np.float32)


def compute_chart_causal_knn_probs(
    chart: datasets.SelectionChart,
    feature_chart: datasets.SelectionChart,
    base_probs: np.ndarray,
    *,
    dataset_config: config.SelectionDatasetConfig | None = None,
    knn_k: int = 16,
    knn_temp: float = 0.05,
) -> np.ndarray:
    """Compute strictly causal within-song kNN arrow distribution over ``j < t``."""
    n = chart.n_steps
    if n <= 1:
        return base_probs.copy()
    eff_ds = (
        dataset_config
        if dataset_config is not None
        else config.SelectionDatasetConfig(training_index_path="")
    )
    eff_radius = int(eff_ds.audio_radius)
    acc = feature_chart.get_mert_accent_features(radius=eff_radius).astype(np.float32)
    s2n = feature_chart.get_sustain_to_next_features(radius=eff_radius).astype(
        np.float32
    )
    phase = 2.0 * np.pi * feature_chart.beat_phase.astype(np.float32)
    rhy = np.stack(
        [
            np.log1p(np.maximum(0.0, feature_chart.delta_beat_prev)),
            np.log1p(np.maximum(0.0, feature_chart.delta_beat_next)),
            np.sin(phase),
            np.cos(phase),
        ],
        axis=-1,
    ).astype(np.float32)
    hs = chart.hold_states.astype(np.float32)
    fs = (
        chart.foot_stance
        if chart.foot_stance is not None
        else hold_state.compute_causal_foot_stance(
            chart.arrow_codes, chart.beats, chart.times_sec
        )
    ).astype(np.float32)
    keys = np.concatenate([0.5 * acc, 0.5 * s2n, rhy, hs, fs], axis=-1)
    keys_n = keys / (np.linalg.norm(keys, axis=-1, keepdims=True) + 1e-6)
    sim = keys_n @ keys_n.T  # (N, N)

    k_max = max(1, int(knn_k))
    temp_val = max(1e-4, float(knn_temp))
    p_knn = np.empty_like(base_probs)
    p_knn[0] = base_probs[0]
    for t in range(1, n):
        row_s = sim[t, :t]
        if t > k_max:
            top_j = np.argpartition(-row_s, k_max - 1)[:k_max]
        else:
            top_j = np.arange(t)
        scaled = row_s[top_j] / temp_val
        w_top = np.exp(scaled - float(np.max(scaled)))
        w_top /= float(np.sum(w_top))
        dist = np.zeros((constants.N_ARROW_CLASSES,), dtype=np.float32)
        np.add.at(dist, chart.arrow_codes[top_j], w_top)
        p_knn[t] = dist
    return p_knn


def postproc_chart_logits_sequence(
    ref_charts: Sequence[datasets.SelectionChart],
    logits_seq: Sequence[np.ndarray],
    *,
    apply_valid_action_mask: bool = False,
    knn_cache_lam: float = 0.0,
    knn_k: int = 16,
    knn_temp: float = 0.05,
    feature_charts: Sequence[datasets.SelectionChart] | None = None,
    dataset_config: config.SelectionDatasetConfig | None = None,
) -> list[np.ndarray]:
    """Apply optional causal kNN-LM blending and/or valid-action hold masking."""
    lam = float(knn_cache_lam)
    if not apply_valid_action_mask and lam <= 0.0:
        return list(logits_seq)
    f_charts = ref_charts if feature_charts is None else feature_charts
    out: list[np.ndarray] = []
    for ch, f_ch, logits in zip(ref_charts, f_charts, logits_seq, strict=True):
        if ch.n_steps == 0:
            out.append(logits)
            continue
        p = common.logits_to_probs(logits)
        if lam > 0.0:
            p_knn = compute_chart_causal_knn_probs(
                ch,
                f_ch,
                p,
                dataset_config=dataset_config,
                knn_k=knn_k,
                knn_temp=knn_temp,
            )
            if ch.n_steps > 1:
                p_mix = p.copy()
                p_mix[1:] = (1.0 - lam) * p[1:] + lam * p_knn[1:]
                p = p_mix
        if apply_valid_action_mask:
            p = apply_chart_valid_action_mask(ch, p)
        out.append(np.log(np.clip(p, 1e-12, 1.0)).astype(np.float32))
    return out


def apply_oof_temperature_scaling(
    ref_charts: Sequence[datasets.SelectionChart],
    chart_logits: Sequence[np.ndarray],
    *,
    n_folds: int = 5,
) -> tuple[list[np.ndarray], list[float]]:
    """Scale chart logits by song-grouped OOF temperatures fitted on train folds."""
    unique_songs = sorted({c.song_key for c in ref_charts if c.n_steps > 0})
    if len(unique_songs) < 2:
        raise ValueError(
            f"oof_temperature requires >= 2 unique songs, got {len(unique_songs)}"
        )
    eff_folds = max(2, min(int(n_folds), len(unique_songs)))
    song_to_fold = {sk: idx % eff_folds for idx, sk in enumerate(unique_songs)}
    scaled: list[np.ndarray] = [
        np.zeros((ch.n_steps, constants.N_ARROW_CLASSES), dtype=np.float32)
        for ch in ref_charts
    ]
    fold_temps: list[float] = []
    for fold_idx in range(eff_folds):
        tr_idx = [
            i
            for i, ch in enumerate(ref_charts)
            if ch.n_steps > 0 and song_to_fold[ch.song_key] != fold_idx
        ]
        va_idx = [
            i
            for i, ch in enumerate(ref_charts)
            if ch.n_steps > 0 and song_to_fold[ch.song_key] == fold_idx
        ]
        tr_logits = np.concatenate([chart_logits[i] for i in tr_idx], axis=0)
        tr_targets = np.concatenate([ref_charts[i].arrow_codes for i in tr_idx], axis=0)
        t_val = common.fit_temperature_scalar(tr_logits, tr_targets)
        fold_temps.append(round(t_val, 4))
        for ci in va_idx:
            scaled[ci] = (chart_logits[ci] / t_val).astype(np.float32)
    return scaled, fold_temps


def apply_oof_causal_song_cal(
    ref_charts: Sequence[datasets.SelectionChart],
    logits_seq: Sequence[np.ndarray],
    *,
    n_folds: int = 5,
    lam_b_grid: Sequence[float] = (80.0, 120.0, 180.0, 250.0),
    lam_nk_grid: Sequence[float] = (15.0, 40.0, 80.0, 1e9),
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Apply strictly causal (0..t-1) per-song 2nd-order Newton calibration OOF.

    Uses only ground-truth arrow codes strictly before step ``t`` (``0..t-1``) to
    compute inverse-temperature ``beta_t`` and 5-class note-kind logit biases
    ``delta_{t,k}``, selecting damping lambdas strictly inside song-grouped CV
    folds. Strictly for teacher-forced / OOF evaluation (never free-run).
    """
    unique_songs = sorted({c.song_key for c in ref_charts if c.n_steps > 0})
    if len(unique_songs) < 2:
        raise ValueError(
            f"oof_causal_song_cal requires >= 2 unique songs, got {len(unique_songs)}"
        )
    eff_folds = max(2, min(int(n_folds), len(unique_songs)))
    song_to_fold = {sk: idx % eff_folds for idx, sk in enumerate(unique_songs)}
    kind_of_cls = np.asarray(constants.ARROW_TO_NOTE_KIND, dtype=np.int64)
    nk_eye = np.eye(constants.N_NOTE_KINDS, dtype=np.float32)
    nk_oh_cls = nk_eye[kind_of_cls]

    lp_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    fold_parts: list[np.ndarray] = []
    cum_gb_parts: list[np.ndarray] = []
    cum_hb_parts: list[np.ndarray] = []
    cum_gnk_parts: list[np.ndarray] = []
    cum_hnk_parts: list[np.ndarray] = []

    for ch, arr in zip(ref_charts, logits_seq, strict=True):
        n = ch.n_steps
        if n == 0:
            continue
        p = common.logits_to_probs(arr)
        lp = np.log(np.clip(p, 1e-12, 1.0)).astype(np.float32)
        y = ch.arrow_codes.astype(np.int64)
        nll = -lp[np.arange(n, dtype=np.int64), y]
        ent = -np.sum(p * lp, axis=-1)
        grad_b = nll - ent
        hess_b = np.sum(p * ((-lp - ent[:, None]) ** 2), axis=-1)
        p_nk = p @ nk_oh_cls
        grad_nk = p_nk - nk_oh_cls[y]
        hess_nk = p_nk * (1.0 - p_nk)

        c_gb = np.zeros((n,), dtype=np.float32)
        c_hb = np.zeros((n,), dtype=np.float32)
        c_gnk = np.zeros((n, constants.N_NOTE_KINDS), dtype=np.float32)
        c_hnk = np.zeros((n, constants.N_NOTE_KINDS), dtype=np.float32)
        if n > 1:
            c_gb[1:] = np.cumsum(grad_b[:-1], dtype=np.float32)
            c_hb[1:] = np.cumsum(hess_b[:-1], dtype=np.float32)
            c_gnk[1:] = np.cumsum(grad_nk[:-1], axis=0, dtype=np.float32)
            c_hnk[1:] = np.cumsum(hess_nk[:-1], axis=0, dtype=np.float32)

        lp_parts.append(lp)
        y_parts.append(y)
        fold_parts.append(np.full(n, song_to_fold[ch.song_key], dtype=np.int64))
        cum_gb_parts.append(c_gb)
        cum_hb_parts.append(c_hb)
        cum_gnk_parts.append(c_gnk)
        cum_hnk_parts.append(c_hnk)

    lp_all = np.concatenate(lp_parts, axis=0)
    y_all = np.concatenate(y_parts, axis=0)
    fold_all = np.concatenate(fold_parts, axis=0)
    gb_all = np.concatenate(cum_gb_parts, axis=0)
    hb_all = np.concatenate(cum_hb_parts, axis=0)
    gnk_all = np.concatenate(cum_gnk_parts, axis=0)
    hnk_all = np.concatenate(cum_hnk_parts, axis=0)

    out_all = np.empty_like(lp_all)
    chosen_b: list[float] = []
    chosen_nk: list[float] = []

    for fold_idx in range(eff_folds):
        tr = fold_all != fold_idx
        va = fold_all == fold_idx
        lp_tr = lp_all[tr]
        y_tr = y_all[tr]
        gb_tr, hb_tr = gb_all[tr], hb_all[tr]
        best_lb = float(lam_b_grid[0])
        best_loss = float("inf")
        for lb in lam_b_grid:
            b_tr = np.clip(1.0 - gb_tr / (float(lb) + hb_tr), 0.70, 1.35)[:, None]
            loss_b = common.mean_ce_chunked(lp_tr * b_tr, y_tr)
            if loss_b < best_loss:
                best_loss = loss_b
                best_lb = float(lb)
        chosen_b.append(best_lb)

        b_tr_best = np.clip(1.0 - gb_tr / (best_lb + hb_tr), 0.70, 1.35)[:, None]
        base_tr = lp_tr * b_tr_best
        gnk_tr, hnk_tr = gnk_all[tr], hnk_all[tr]
        best_lnk = float(lam_nk_grid[-1])
        best_nk_loss = float("inf")
        for lnk in lam_nk_grid:
            dnk = np.clip(-gnk_tr / (float(lnk) + hnk_tr), -0.8, 0.8)
            loss_nk = common.mean_ce_chunked(base_tr + dnk[:, kind_of_cls], y_tr)
            if loss_nk < best_nk_loss:
                best_nk_loss = loss_nk
                best_lnk = float(lnk)
        chosen_nk.append(best_lnk)

        b_va = np.clip(1.0 - gb_all[va] / (best_lb + hb_all[va]), 0.70, 1.35)[:, None]
        dnk_va = np.clip(-gnk_all[va] / (best_lnk + hnk_all[va]), -0.8, 0.8)
        out_all[va] = (lp_all[va] * b_va + dnk_va[:, kind_of_cls]).astype(np.float32)

    out_charts: list[np.ndarray] = []
    off = 0
    for ch in ref_charts:
        n = ch.n_steps
        if n == 0:
            out_charts.append(
                np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)
            )
            continue
        out_charts.append(out_all[off : off + n])
        off += n
    return out_charts, {"chosen_lam_b": chosen_b, "chosen_lam_nk": chosen_nk}


__all__ = [
    "chart_valid_action_mask_matrix",
    "apply_chart_valid_action_mask",
    "compute_chart_causal_knn_probs",
    "postproc_chart_logits_sequence",
    "apply_oof_temperature_scaling",
    "apply_oof_causal_song_cal",
]
