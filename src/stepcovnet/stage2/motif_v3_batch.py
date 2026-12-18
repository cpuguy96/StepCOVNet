"""Batched step-wise Motif v3 candidate extraction for autoregressive decoding."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

import numpy as np

from stepcovnet.stage2 import constants, datasets, motif_v3
from stepcovnet.stage2 import motif_index as motif_index_mod

_BAG_ARROWS_16 = motif_v3._BAG_ARROWS_16
_INV_LOG1P_256 = motif_v3._INV_LOG1P_256
_MIRROR_TABLES = constants.MIRROR_TABLES
_NOTE_KIND_TABLE = constants.ARROW_TO_NOTE_KIND


@dataclasses.dataclass
class MotifV3GroupBatchTables:
    """Pre-stacked per-step candidate tables for a batch of charts.

    Attributes:
        has_motif: Boolean mask ``(B,)`` marking charts with a motif index.
        k_cap: Base candidate slot count ``K`` per step.
        total_k: Total candidate slots ``K_tot`` including ``prev_cont`` slots.
        cand_idx_nbk: Stacked candidate indices ``(L, B, K)`` int64.
        sim_scaled_nbk: Pre-normalized similarities ``(L, B, K)`` float32.
        lag_scaled_nbk: Pre-normalized beat lags ``(L, B, K)`` float32.
        rank_all: Precomputed rank feature row ``(1, K_tot)`` float32.
        b_col: Column index vector ``(B, 1)`` int64.
    """

    has_motif: np.ndarray
    k_cap: int
    total_k: int
    cand_idx_nbk: np.ndarray
    sim_scaled_nbk: np.ndarray
    lag_scaled_nbk: np.ndarray
    rank_all: np.ndarray
    b_col: np.ndarray


def build_v3_group_batch_tables(
    motif_idxs: Sequence[motif_index_mod.CausalMotifIndex | None],
    *,
    real_b_cnt: int,
    max_n: int,
    min_sim: float,
    include_prev_cont: bool,
) -> MotifV3GroupBatchTables | None:
    """Pre-stack and normalize per-chart Motif v3 lookup tables once per superbatch."""
    active_idxs = list(motif_idxs[:real_b_cnt])
    if real_b_cnt <= 0 or max_n <= 0 or not any(m is not None for m in active_idxs):
        return None
    k_cap = 0
    raw_tables: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = []
    for m_idx in active_idxs:
        if m_idx is None:
            raw_tables.append(None)
            continue
        ci, cs, cl = motif_index_mod._candidate_tables(m_idx)
        k_cap = max(k_cap, int(ci.shape[1]))
        raw_tables.append((ci, cs, cl))
    if k_cap <= 0:
        return None

    n_cont = constants.MOTIF_V3_PREV_CONT_SLOTS if include_prev_cont else 0
    total_k = k_cap + n_cont
    cand_idx_nbk = np.full((max_n, real_b_cnt, k_cap), -1, dtype=np.int64)
    sim_scaled_nbk = np.zeros((max_n, real_b_cnt, k_cap), dtype=np.float32)
    lag_scaled_nbk = np.zeros((max_n, real_b_cnt, k_cap), dtype=np.float32)
    min_sim_f = float(min_sim)
    denom = max(1.0 - min_sim_f, 1e-6)
    has_motif = np.zeros((real_b_cnt,), dtype=bool)
    for b, tbl in enumerate(raw_tables):
        if tbl is None:
            continue
        has_motif[b] = True
        ci, cs, cl = tbl
        ns = min(max_n, int(ci.shape[0]))
        if ns <= 0:
            continue
        cand_idx_nbk[:ns, b, :] = ci[:ns]
        sim_scaled_nbk[:ns, b, :] = np.clip(
            (cs[:ns].astype(np.float64) - min_sim_f) / denom, 0.0, 1.0
        ).astype(np.float32)
        lag_scaled_nbk[:ns, b, :] = np.clip(
            np.log1p(np.maximum(0.0, cl[:ns].astype(np.float64))) * _INV_LOG1P_256,
            0.0,
            1.0,
        ).astype(np.float32)

    base_ranks = 1.0 - np.arange(k_cap, dtype=np.float32) / float(max(1, k_cap))
    if n_cont > 0:
        slots = min(n_cont, k_cap)
        cont_ranks = -0.5 * (np.arange(slots, dtype=np.float32) + 1.0)
        rank_row = np.concatenate([base_ranks, cont_ranks])
        if slots < n_cont:
            rank_row = np.pad(rank_row, (0, n_cont - slots))
    else:
        rank_row = base_ranks

    return MotifV3GroupBatchTables(
        has_motif=has_motif,
        k_cap=k_cap,
        total_k=total_k,
        cand_idx_nbk=cand_idx_nbk,
        sim_scaled_nbk=sim_scaled_nbk,
        lag_scaled_nbk=lag_scaled_nbk,
        rank_all=rank_row[np.newaxis, :],
        b_col=np.arange(real_b_cnt, dtype=np.int64)[:, np.newaxis],
    )


def _resolve_m_star_batch(
    codes_mat: np.ndarray,
    b_col: np.ndarray,
    t_prev: int,
    j_prev: np.ndarray,
    cont_valid: np.ndarray,
) -> np.ndarray:
    """Resolve batched Klein-4 symmetry ``m_star`` for continuation slots."""
    m_star = np.zeros(j_prev.shape, dtype=np.int64)
    if not np.any(cont_valid):
        return m_star
    safe_jp = np.where(cont_valid, j_prev, 0)
    pt1 = codes_mat[:, t_prev : t_prev + 1]
    pj1 = codes_mat[b_col, safe_jp]
    matched = np.zeros(j_prev.shape, dtype=bool)
    both_prev = cont_valid & (j_prev >= 1)
    if t_prev >= 1 and np.any(both_prev):
        pt2 = codes_mat[:, t_prev - 1 : t_prev]
        pj2 = codes_mat[b_col, np.where(both_prev, j_prev - 1, 0)]
        for m in (3, 2, 1, 0):
            hit = (
                both_prev
                & (pt1 == _MIRROR_TABLES[m, pj1])
                & (pt2 == _MIRROR_TABLES[m, pj2])
            )
            m_star = np.where(hit, m, m_star)
            matched |= hit
    rem = cont_valid & ~matched
    if np.any(rem):
        for m in (3, 2, 1, 0):
            hit = rem & (pt1 == _MIRROR_TABLES[m, pj1])
            m_star = np.where(hit, m, m_star)
    return m_star


def fill_v3_candidates_step_batch(
    tables: MotifV3GroupBatchTables,
    t_idx: int,
    *,
    active_mask: np.ndarray,
    codes_mat: np.ndarray,
    bar_phase_pad: np.ndarray,
    consec_du_mat: np.ndarray,
    include_prev_cont: bool,
    include_rhythm_context: bool,
    out_feats: np.ndarray,
    out_targets: np.ndarray,
    out_valid: np.ndarray,
) -> None:
    """Populate step-``t_idx`` Motif v3 candidate tensors across a batch in place.

    Produces bit-exact outputs to calling :func:`motif_v3.motif_v3_candidates_for_step`
    for each active chart ``b`` in ``0 .. B - 1``.

    Args:
        tables: Pre-stacked batch tables from :func:`build_v3_group_batch_tables`.
        t_idx: Current autoregressive step index ``t``.
        active_mask: Boolean mask ``(B,)`` of charts active at step ``t_idx``.
        codes_mat: Int64 generated arrow codes ``(B, L)`` covering ``[0 .. t_idx - 1]``.
        bar_phase_pad: Precomputed ``beats % 4.0`` float64 matrix ``(B, L)``.
        consec_du_mat: Uncapped trailing single D/U counts ``(B, L + 1)`` int64.
        include_prev_cont: Append top-2 ``j_{t-1} + 1`` continuation rows.
        include_rhythm_context: Populate 4 causal copy-trap gating cues (55 -> 59 dims).
        out_feats: Preallocated float32 output buffer ``(B, K_tot, D_cand)``.
        out_targets: Preallocated int64 output buffer ``(B, K_tot, 4)``.
        out_valid: Preallocated bool output buffer ``(B, K_tot)``.
    """
    out_feats.fill(0.0)
    out_targets.fill(0)
    out_valid.fill(False)
    if t_idx <= 0 or t_idx >= int(tables.cand_idx_nbk.shape[0]):
        return

    row_active = active_mask & tables.has_motif
    if not np.any(row_active):
        return

    k_cap = tables.k_cap
    total_k = tables.total_k
    b_cnt = int(row_active.shape[0])
    b_col = tables.b_col

    jk = tables.cand_idx_nbk[t_idx]
    sk = tables.sim_scaled_nbk[t_idx]
    lk = tables.lag_scaled_nbk[t_idx]
    v_base = row_active[:, np.newaxis] & (jk >= 0) & (jk < t_idx)

    slots = min(constants.MOTIF_V3_PREV_CONT_SLOTS, k_cap) if include_prev_cont else 0
    if slots > 0 and t_idx >= 2:
        jp = tables.cand_idx_nbk[t_idx - 1, :, :slots]
        sp = tables.sim_scaled_nbk[t_idx - 1, :, :slots]
        lp = tables.lag_scaled_nbk[t_idx - 1, :, :slots]
        v_cont = row_active[:, np.newaxis] & (jp >= 0) & (jp < (t_idx - 1))
        m_star = _resolve_m_star_batch(codes_mat, b_col, t_idx - 1, jp, v_cont)
        j_all = np.concatenate([jk, jp + 1], axis=1)
        s_all = np.concatenate([sk, sp], axis=1)
        l_all = np.concatenate([lk, lp], axis=1)
        v_all = np.concatenate([v_base, v_cont], axis=1)
        a_all = np.zeros((b_cnt, k_cap + slots), dtype=np.int64)
        a_all[:, k_cap : k_cap + slots] = m_star
        rank_slice = tables.rank_all[:, : k_cap + slots]
    elif slots > 0:
        j_all = jk
        s_all = sk
        l_all = lk
        v_all = v_base
        a_all = np.zeros((b_cnt, k_cap), dtype=np.int64)
        rank_slice = tables.rank_all[:, :k_cap]
    else:
        j_all = jk
        s_all = sk
        l_all = lk
        v_all = v_base
        a_all = np.zeros((b_cnt, total_k), dtype=np.int64)
        rank_slice = tables.rank_all

    if not np.any(v_all):
        return

    w_k = int(v_all.shape[1])
    out_valid[:, :w_k] = v_all
    safe_j = np.where(v_all, j_all, 0)
    code_j = _MIRROR_TABLES[a_all, codes_mat[b_col, safe_j]]
    k4_t = _MIRROR_TABLES[:, code_j].transpose(1, 2, 0)
    out_targets[:, :w_k] = np.where(v_all[..., np.newaxis], k4_t, 0)

    feats_view = out_feats[:, :w_k, :]
    feats_view[..., 0] = v_all
    feats_view[..., 1] = np.where(v_all, s_all, 0.0)
    feats_view[..., 2] = np.where(v_all, l_all, 0.0)
    feats_view[..., 3] = np.where(v_all, rank_slice, 0.0)

    m_eq_list: list[np.ndarray | None] = [None, None, None]
    for off_idx, offset in enumerate((1, 2, 3)):
        if t_idx < offset:
            break
        can_po = v_all & (j_all >= offset)
        if not np.any(can_po):
            continue
        pt = codes_mat[:, t_idx - offset : t_idx - offset + 1]
        safe_jp = np.where(can_po, j_all - offset, 0)
        pj = _MIRROR_TABLES[a_all, codes_mat[b_col, safe_jp]]
        feats_view[..., 4 + off_idx] = can_po
        base = 7 + off_idx * 4
        m_eq = can_po[..., np.newaxis] & (
            pt[..., np.newaxis] == _MIRROR_TABLES[:, pj].transpose(1, 2, 0)
        )
        m_eq_list[off_idx] = m_eq
        feats_view[..., base : base + 4] = m_eq
        feats_view[..., 19 + off_idx] = can_po & (
            _NOTE_KIND_TABLE[pt] == _NOTE_KIND_TABLE[pj]
        )

    feats_view[..., 22:38] = np.where(
        v_all[..., np.newaxis], _BAG_ARROWS_16[code_j], 0.0
    )
    has_next = v_all & ((j_all + 1) < t_idx)
    if np.any(has_next):
        safe_jn = np.where(has_next, j_all + 1, 0)
        code_jn = _MIRROR_TABLES[a_all, codes_mat[b_col, safe_jn]]
        feats_view[..., 38] = has_next
        feats_view[..., 39:55] = np.where(
            has_next[..., np.newaxis], _BAG_ARROWS_16[code_jn], 0.0
        )

    if include_rhythm_context:
        m0, m1, m2 = m_eq_list
        if m0 is not None and m1 is not None:
            p12_mask = m0 & m1
            feats_view[..., 55] = v_all & np.any(p12_mask, axis=-1)
            if m2 is not None:
                feats_view[..., 56] = v_all & np.any(p12_mask & m2, axis=-1)
        feats_view[..., 57] = v_all & (
            np.minimum(consec_du_mat[:, t_idx : t_idx + 1], 3)
            == np.minimum(consec_du_mat[b_col, safe_j], 3)
        )
        b_diff = np.abs(
            bar_phase_pad[:, t_idx : t_idx + 1] - bar_phase_pad[b_col, safe_j]
        )
        feats_view[..., 58] = v_all & (np.minimum(b_diff, 4.0 - b_diff) <= 0.125)


def build_v3_group_step_inputs(
    v3_groups: Sequence[dict[str, Any]],
    t: int,
    *,
    real_b_cnt: int,
    max_n: int,
    active_mask: np.ndarray,
    generated_lists: Sequence[Sequence[int]],
    consec_du_hists: Sequence[Sequence[int]],
    generated_codes_pad: np.ndarray,
    consec_du_pad: np.ndarray,
    bar_phase_pad: np.ndarray,
    ref_charts: Sequence[datasets.SelectionChart],
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Populate step-``t`` Motif v3 candidate inputs across all deduplicated groups."""
    v3_np_by_grp: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    if not v3_groups:
        return v3_np_by_grp
    need_fallback = False
    for b in range(real_b_cnt):
        if not active_mask[b]:
            continue
        if len(generated_lists[b]) < t:
            need_fallback = True
            break
        if t > 0 and generated_codes_pad[b, t - 1] < 0:
            generated_codes_pad[b, :t] = generated_lists[b][:t]
            if len(consec_du_hists[b]) > t:
                consec_du_pad[b, : t + 1] = consec_du_hists[b][: t + 1]
    for grp in v3_groups:
        cf_np = grp["cf_np"]
        ct_np = grp["ct_np"]
        cv_np = grp["cv_np"]
        mot_sim = grp["motif_min_sim"]
        use_pc = grp["use_prev_cont"]
        use_rc = grp["use_rhythm_context"]
        if "batch_tables" not in grp:
            grp["batch_tables"] = build_v3_group_batch_tables(
                grp["motif_idxs"],
                real_b_cnt=real_b_cnt,
                max_n=max_n,
                min_sim=mot_sim,
                include_prev_cont=use_pc,
            )
        tables = grp["batch_tables"]
        if tables is None:
            cv_np[:real_b_cnt].fill(False)
        elif not need_fallback:
            fill_v3_candidates_step_batch(
                tables,
                t,
                active_mask=active_mask[:real_b_cnt],
                codes_mat=generated_codes_pad,
                bar_phase_pad=bar_phase_pad,
                consec_du_mat=consec_du_pad,
                include_prev_cont=use_pc,
                include_rhythm_context=use_rc,
                out_feats=cf_np[:real_b_cnt, 0],
                out_targets=ct_np[:real_b_cnt, 0],
                out_valid=cv_np[:real_b_cnt, 0],
            )
        else:
            m_idxs = grp["motif_idxs"]
            cv_np[:real_b_cnt].fill(False)
            for b in range(real_b_cnt):
                if not active_mask[b]:
                    continue
                m_idx = m_idxs[b]
                if m_idx is not None:
                    motif_v3.motif_v3_candidates_for_step(
                        t,
                        generated_lists[b],
                        m_idx,
                        min_sim=mot_sim,
                        include_prev_cont=use_pc,
                        include_rhythm_context=use_rc,
                        beats=ref_charts[b].beats,
                        consec_du=consec_du_hists[b],
                        out_feats=cf_np[b, 0],
                        out_targets=ct_np[b, 0],
                        out_valid=cv_np[b, 0],
                    )
        v3_np_by_grp.append((cf_np, ct_np, cv_np))
    return v3_np_by_grp


__all__ = [
    "MotifV3GroupBatchTables",
    "build_v3_group_batch_tables",
    "build_v3_group_step_inputs",
    "fill_v3_candidates_step_batch",
]
