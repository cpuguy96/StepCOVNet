"""Batched step-wise Motif v1/v2 feature extraction for autoregressive decoding."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

import numpy as np

from stepcovnet.selection import constants, motif, motif_index, motif_v3

_BAG_ARROWS_16 = motif._BAG_OF_ARROWS_16
_INV_LOG1P_256 = motif_v3._INV_LOG1P_256
_MIRROR_TABLES = constants.MIRROR_TABLES
_NOTE_KIND_TABLE = constants.ARROW_TO_NOTE_KIND


@dataclasses.dataclass
class MotifV2GroupBatchTables:
    """Pre-stacked per-step Motif v1/v2 lookup tables for a batch of charts."""

    has_motif: np.ndarray
    match_idx_nb: np.ndarray
    match_sim_scaled_nb: np.ndarray
    match_lag_scaled_nb: np.ndarray
    k_cap: int
    cand_idx_nbk: np.ndarray
    cand_eligible_nbk: np.ndarray
    cand_sim_scaled_nbk: np.ndarray
    cand_lag_scaled_nbk: np.ndarray
    b_col: np.ndarray


def _scale_sim_f64(vals: np.ndarray, min_sim_f: float, denom: float) -> np.ndarray:
    return np.clip((vals - min_sim_f) / denom, 0.0, 1.0).astype(np.float32)


def _scale_lag_f64(vals: np.ndarray) -> np.ndarray:
    return np.where(
        vals <= 0.0,
        0.0,
        np.minimum(1.0, np.log1p(np.maximum(0.0, vals)) * _INV_LOG1P_256),
    ).astype(np.float32)


def build_v2_group_batch_tables(
    motif_idxs: Sequence[motif_index.CausalMotifIndex | None],
    *,
    real_b_cnt: int,
    max_n: int,
    min_sim: float,
) -> MotifV2GroupBatchTables | None:
    """Pre-stack and normalize per-chart Motif v1/v2 lookup tables once per batch."""
    active_idxs = list(motif_idxs[:real_b_cnt])
    if real_b_cnt <= 0 or max_n <= 0 or not any(m is not None for m in active_idxs):
        return None
    k_cap = 1
    for m_idx in active_idxs:
        if (
            m_idx is not None
            and m_idx.cand_idx is not None
            and m_idx.cand_sim is not None
            and m_idx.cand_beat_lag is not None
        ):
            k_cap = max(k_cap, int(m_idx.cand_idx.shape[1]))

    has_motif = np.zeros((real_b_cnt,), dtype=bool)
    match_idx_nb = np.full((max_n, real_b_cnt), -1, dtype=np.int64)
    match_sim_scaled_nb = np.zeros((max_n, real_b_cnt), dtype=np.float32)
    match_lag_scaled_nb = np.zeros((max_n, real_b_cnt), dtype=np.float32)
    cand_idx_nbk = np.full((max_n, real_b_cnt, k_cap), -1, dtype=np.int64)
    cand_eligible_nbk = np.zeros((max_n, real_b_cnt, k_cap), dtype=bool)
    cand_sim_scaled_nbk = np.zeros((max_n, real_b_cnt, k_cap), dtype=np.float32)
    cand_lag_scaled_nbk = np.zeros((max_n, real_b_cnt, k_cap), dtype=np.float32)

    min_sim_f = float(min_sim)
    denom = max(1.0 - min_sim_f, 1e-6)
    near_min = float(motif._MOTIF_V2_NEAR_BEST_MIN_SIM)
    near_margin = float(motif._MOTIF_V2_NEAR_BEST_MARGIN)

    for b, m_idx in enumerate(active_idxs):
        if m_idx is None:
            continue
        has_motif[b] = True
        ns = min(max_n, int(m_idx.match_idx.shape[0]))
        if ns <= 0:
            continue
        mi_slice = m_idx.match_idx[:ns]
        ms_raw = m_idx.match_sim[:ns].astype(np.float64)
        ml_raw = m_idx.match_beat_lag[:ns].astype(np.float64)
        match_idx_nb[:ns, b] = mi_slice
        match_sim_scaled_nb[:ns, b] = _scale_sim_f64(ms_raw, min_sim_f, denom)
        match_lag_scaled_nb[:ns, b] = _scale_lag_f64(ml_raw)

        if (
            m_idx.cand_idx is not None
            and m_idx.cand_sim is not None
            and m_idx.cand_beat_lag is not None
        ):
            ci = m_idx.cand_idx[:ns]
            cs = m_idx.cand_sim[:ns].astype(np.float64)
            cl = m_idx.cand_beat_lag[:ns].astype(np.float64)
            k_m = int(ci.shape[1])
            cand_idx_nbk[:ns, b, :k_m] = ci
            near_thresh = np.maximum(near_min, ms_raw - near_margin)[:, np.newaxis]
            k_cols = np.arange(k_m, dtype=np.int64)[np.newaxis, :]
            cand_eligible_nbk[:ns, b, :k_m] = (ci >= 0) & (
                (k_cols == 0) | (cs >= near_thresh)
            )
            cand_sim_scaled_nbk[:ns, b, :k_m] = _scale_sim_f64(cs, min_sim_f, denom)
            cand_lag_scaled_nbk[:ns, b, :k_m] = _scale_lag_f64(cl)
        else:
            cand_idx_nbk[:ns, b, 0] = mi_slice
            cand_eligible_nbk[:ns, b, 0] = mi_slice >= 0
            cand_sim_scaled_nbk[:ns, b, 0] = match_sim_scaled_nb[:ns, b]
            cand_lag_scaled_nbk[:ns, b, 0] = match_lag_scaled_nb[:ns, b]

    return MotifV2GroupBatchTables(
        has_motif=has_motif,
        match_idx_nb=match_idx_nb,
        match_sim_scaled_nb=match_sim_scaled_nb,
        match_lag_scaled_nb=match_lag_scaled_nb,
        k_cap=k_cap,
        cand_idx_nbk=cand_idx_nbk,
        cand_eligible_nbk=cand_eligible_nbk,
        cand_sim_scaled_nbk=cand_sim_scaled_nbk,
        cand_lag_scaled_nbk=cand_lag_scaled_nbk,
        b_col=np.arange(real_b_cnt, dtype=np.int64)[:, np.newaxis],
    )


def fill_v2_features_step_batch(
    tables: MotifV2GroupBatchTables,
    t_idx: int,
    *,
    active_mask: np.ndarray,
    codes_mat: np.ndarray,
    version: int,
    out_feats: np.ndarray,
) -> None:
    """Populate step-``t_idx`` Motif v1/v2 feature vectors across a batch in place."""
    ver = int(version)
    out_feats.fill(0.0)
    if t_idx <= 0 or t_idx >= int(tables.match_idx_nb.shape[0]):
        return

    j_audio = tables.match_idx_nb[t_idx]
    valid_b = active_mask & tables.has_motif & (j_audio >= 0) & (j_audio < t_idx)
    if not np.any(valid_b):
        return

    b_cnt = int(valid_b.shape[0])
    b_row = np.arange(b_cnt, dtype=np.int64)
    safe_j = np.where(valid_b, j_audio, 0)
    code_j = codes_mat[b_row, safe_j]
    lr_code_j = _MIRROR_TABLES[1, code_j]

    out_feats[:, 0] = valid_b
    out_feats[:, 1] = np.where(valid_b, tables.match_sim_scaled_nb[t_idx], 0.0)
    out_feats[:, 2] = np.where(valid_b, tables.match_lag_scaled_nb[t_idx], 0.0)
    out_feats[valid_b, 3:19] = _BAG_ARROWS_16[code_j[valid_b]]
    out_feats[valid_b, 19:35] = _BAG_ARROWS_16[lr_code_j[valid_b]]

    has_p1 = valid_b & (j_audio >= 1)
    if np.any(has_p1):
        prev1_t = codes_mat[:, t_idx - 1]
        prev1_j = codes_mat[b_row, np.where(has_p1, j_audio - 1, 0)]
        p1_0 = has_p1 & (prev1_t == prev1_j)
        p1_1 = has_p1 & (prev1_t == _MIRROR_TABLES[1, prev1_j])
        p1_2 = has_p1 & (prev1_t == _MIRROR_TABLES[2, prev1_j])
        p1_3 = has_p1 & (prev1_t == _MIRROR_TABLES[3, prev1_j])
        out_feats[:, 35] = p1_0
        out_feats[:, 36] = p1_1
        out_feats[:, 37] = p1_2
        out_feats[:, 38] = p1_3
        out_feats[:, 39] = has_p1 & (
            _NOTE_KIND_TABLE[prev1_t] == _NOTE_KIND_TABLE[prev1_j]
        )
    else:
        p1_0 = p1_1 = p1_2 = p1_3 = np.zeros((b_cnt,), dtype=bool)

    if ver == 1:
        return

    if t_idx >= 2:
        has_p2 = valid_b & (j_audio >= 2)
        if np.any(has_p2):
            prev2_t = codes_mat[:, t_idx - 2]
            prev2_j = codes_mat[b_row, np.where(has_p2, j_audio - 2, 0)]
            p2_0 = has_p2 & (prev2_t == prev2_j)
            p2_1 = has_p2 & (prev2_t == _MIRROR_TABLES[1, prev2_j])
            p2_2 = has_p2 & (prev2_t == _MIRROR_TABLES[2, prev2_j])
            p2_3 = has_p2 & (prev2_t == _MIRROR_TABLES[3, prev2_j])
            out_feats[:, 40] = p2_0
            out_feats[:, 41] = p2_1
            out_feats[:, 42] = (
                (p1_0 & p2_0) | (p1_1 & p2_1) | (p1_2 & p2_2) | (p1_3 & p2_3)
            )
            out_feats[:, 43] = has_p2 & (
                _NOTE_KIND_TABLE[prev2_t] == _NOTE_KIND_TABLE[prev2_j]
            )

    c_idx = tables.cand_idx_nbk[t_idx]
    c_elig = valid_b[:, np.newaxis] & tables.cand_eligible_nbk[t_idx] & (c_idx < t_idx)
    scores = np.where(c_elig, 0, -1).astype(np.int8)
    m_stars = np.full(c_idx.shape, -1, dtype=np.int8)

    can_p1 = c_elig & (c_idx >= 1)
    if np.any(can_p1):
        p1_t_grid = codes_mat[:, t_idx - 1 : t_idx]
        p1_j_grid = codes_mat[tables.b_col, np.where(can_p1, c_idx - 1, 0)]
        q0 = can_p1 & (p1_t_grid == p1_j_grid)
        q1 = can_p1 & (p1_t_grid == _MIRROR_TABLES[1, p1_j_grid])
        q2 = can_p1 & (p1_t_grid == _MIRROR_TABLES[2, p1_j_grid])
        q3 = can_p1 & (p1_t_grid == _MIRROR_TABLES[3, p1_j_grid])
        scores = np.where(q3, 1, scores)
        m_stars = np.where(q3, 3, m_stars)
        scores = np.where(q2, 1, scores)
        m_stars = np.where(q2, 2, m_stars)
        scores = np.where(q1, 2, scores)
        m_stars = np.where(q1, 1, m_stars)
        scores = np.where(q0, 2, scores)
        m_stars = np.where(q0, 0, m_stars)

        if t_idx >= 2:
            can_p2 = can_p1 & (c_idx >= 2)
            if np.any(can_p2):
                p2_t_grid = codes_mat[:, t_idx - 2 : t_idx - 1]
                p2_j_grid = codes_mat[tables.b_col, np.where(can_p2, c_idx - 2, 0)]
                for m_val, q_m in ((3, q3), (2, q2), (1, q1), (0, q0)):
                    both_m = (
                        can_p2 & q_m & (p2_t_grid == _MIRROR_TABLES[m_val, p2_j_grid])
                    )
                    scores = np.where(both_m, 3, scores)
                    m_stars = np.where(both_m, m_val, m_stars)

    best_k = np.argmax(scores, axis=1)
    has_any_elig = scores[b_row, best_k] >= 0
    best_j = np.where(has_any_elig, c_idx[b_row, best_k], safe_j)
    best_m = np.where(has_any_elig, m_stars[b_row, best_k], -1)
    best_sim_s = np.where(
        has_any_elig,
        tables.cand_sim_scaled_nbk[t_idx, b_row, best_k],
        tables.match_sim_scaled_nb[t_idx],
    )
    best_lag_s = np.where(
        has_any_elig,
        tables.cand_lag_scaled_nbk[t_idx, b_row, best_k],
        tables.match_lag_scaled_nb[t_idx],
    )

    apply_m = np.where(best_m >= 0, best_m, 0)
    aligned_code = _MIRROR_TABLES[
        apply_m, codes_mat[b_row, np.where(valid_b, best_j, 0)]
    ]
    aligned_lr_code = _MIRROR_TABLES[1, aligned_code]

    out_feats[:, 44] = valid_b
    out_feats[:, 45] = valid_b & (best_j != j_audio)
    out_feats[:, 46] = np.where(valid_b, best_sim_s, 0.0)
    out_feats[:, 47] = np.where(valid_b, best_lag_s, 0.0)
    out_feats[valid_b, 48:64] = _BAG_ARROWS_16[aligned_code[valid_b]]
    out_feats[valid_b, 64:80] = _BAG_ARROWS_16[aligned_lr_code[valid_b]]
    has_m = valid_b & (best_m >= 0)
    if np.any(has_m):
        out_feats[b_row[has_m], 80 + best_m[has_m]] = 1.0


def build_v2_group_step_features(
    grp: dict[str, Any],
    t: int,
    *,
    real_b_cnt: int,
    max_n: int,
    active_mask: np.ndarray,
    generated_lists: Sequence[Sequence[int]],
    generated_codes_pad: np.ndarray,
    step_cache: dict[tuple[Any, ...], np.ndarray],
) -> np.ndarray | None:
    """Compute or reuse batched Motif v1/v2 step-``t`` features for an aux group."""
    mot_sl = grp["mot_sl"]
    if mot_sl is None:
        return None
    m_idxs = grp["motif_idxs"]
    mot_sim = float(grp["motif_min_sim"])
    mot_ver = int(grp["motif_version"])
    cache_key = (
        tuple(id(m) for m in m_idxs[:real_b_cnt]),
        mot_sim,
        mot_ver,
    )
    cached = step_cache.get(cache_key)
    if cached is not None:
        return cached

    dim = motif.motif_feature_dim(mot_ver)
    out = np.zeros((real_b_cnt, dim), dtype=np.float32)
    need_fallback = False
    for b in range(real_b_cnt):
        if not active_mask[b]:
            continue
        if len(generated_lists[b]) < t:
            need_fallback = True
            break
        if t > 0 and generated_codes_pad[b, t - 1] < 0:
            generated_codes_pad[b, :t] = generated_lists[b][:t]

    if "motif_v2_tables" not in grp:
        grp["motif_v2_tables"] = build_v2_group_batch_tables(
            m_idxs,
            real_b_cnt=real_b_cnt,
            max_n=max_n,
            min_sim=mot_sim,
        )
    tables: MotifV2GroupBatchTables | None = grp["motif_v2_tables"]
    if tables is None:
        step_cache[cache_key] = out
        return out

    if not need_fallback:
        fill_v2_features_step_batch(
            tables,
            t,
            active_mask=active_mask[:real_b_cnt],
            codes_mat=generated_codes_pad,
            version=mot_ver,
            out_feats=out,
        )
    else:
        for b in range(real_b_cnt):
            if not active_mask[b]:
                continue
            m_idx = m_idxs[b]
            if m_idx is not None:
                out[b] = motif.motif_features_for_step(
                    t,
                    generated_lists[b],
                    m_idx,
                    min_sim=mot_sim,
                    version=mot_ver,
                )
    step_cache[cache_key] = out
    return out


__all__ = [
    "MotifV2GroupBatchTables",
    "build_v2_group_batch_tables",
    "build_v2_group_step_features",
    "fill_v2_features_step_batch",
]
