"""Motif v3 Klein-4 equivariant candidate tensor construction and rhythm context."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from stepcovnet.stage2 import constants
from stepcovnet.stage2 import motif_index as motif_index_mod

MOTIF_V3_CAND_DIM = constants.MOTIF_V3_CAND_DIM
MOTIF_V3_RHYTHM_CONTEXT_DIM = constants.MOTIF_V3_RHYTHM_CONTEXT_DIM
MOTIF_V3_CAND_PLUS_DIM = constants.MOTIF_V3_CAND_PLUS_DIM
_INV_LOG1P_256 = 1.0 / math.log1p(256.0)
_MIRROR_TUPLES: tuple[tuple[int, ...], ...] = tuple(
    tuple(int(x) for x in constants.MIRROR_TABLES[m]) for m in range(4)
)
_NOTE_KIND_TUPLE: tuple[int, ...] = tuple(int(x) for x in constants.ARROW_TO_NOTE_KIND)
_BAG_ARROWS_16: np.ndarray = np.ascontiguousarray(
    constants.BAG_OF_ARROWS_TABLE[:, :16], dtype=np.float32
)


def _build_du_step_transition_table() -> np.ndarray:
    """Build ``(256,)`` lookup: +1 single D/U, 0 release-only/empty, -1 other.

    Returns:
        Int64 lookup table of length ``constants.N_ARROW_CLASSES``.
    """
    tbl = np.zeros((constants.N_ARROW_CLASSES,), dtype=np.int64)
    for code in range(constants.N_ARROW_CLASSES):
        row = constants.ARROW_TO_DIGITS[code]
        pressed = [p for p in range(constants.N_PANELS) if int(row[p]) in (1, 2)]
        if not pressed:
            tbl[code] = 0
        elif len(pressed) == 1 and pressed[0] in (1, 2):
            tbl[code] = 1
        else:
            tbl[code] = -1
    return tbl


_DU_STEP_TRANSITION: np.ndarray = _build_du_step_transition_table()


def _scale_sim(sim: float, min_sim: float) -> float:
    denom = 1.0 - float(min_sim)
    if denom < 1e-6:
        denom = 1e-6
    val = (float(sim) - float(min_sim)) / denom
    if val <= 0.0:
        return 0.0
    if val >= 1.0:
        return 1.0
    return val


def _scale_lag(beat_lag: float) -> float:
    lag = float(beat_lag)
    if lag <= 0.0:
        return 0.0
    val = math.log1p(lag) * _INV_LOG1P_256
    return 1.0 if val >= 1.0 else val


def update_consec_du(prev_count: int, code: int) -> int:
    """Return uncapped causal trailing single D/U count after emitting ``code``."""
    c = int(code)
    if 0 <= c < constants.N_ARROW_CLASSES:
        tr = int(_DU_STEP_TRANSITION[c])
        if tr > 0:
            return int(prev_count) + 1
        if tr < 0:
            return 0
    return int(prev_count)


def _causal_consec_du_counts(
    codes: np.ndarray | Sequence[int],
    n_steps: int,
) -> np.ndarray:
    """Compute strictly causal capped trailing single D/U counts before each step.

    Args:
        codes: Arrow code history covering at least ``0..n_steps-1`` (only
            indices ``< s`` are read to produce ``out[s]``).
        n_steps: Number of step entries to produce.

    Returns:
        Int64 array of shape ``(n_steps,)`` containing ``min(consec_du[s], 3)``.
    """
    out = np.zeros((n_steps,), dtype=np.int64)
    cur = 0
    n_codes = len(codes)
    for s in range(n_steps):
        out[s] = cur if cur < 3 else 3
        if s + 1 >= n_steps or s >= n_codes:
            break
        c = int(codes[s])
        if 0 <= c < constants.N_ARROW_CLASSES:
            tr = int(_DU_STEP_TRANSITION[c])
            if tr > 0:
                cur += 1
            elif tr < 0:
                cur = 0
    return out


def _resolve_m_star_step(
    past_arrow_codes: np.ndarray | Sequence[int],
    t_prev: int,
    j_prev: int,
) -> int:
    """Resolve Klein-4 symmetry ``m_star`` aligning step ``j_prev`` to ``t_prev``.

    Args:
        past_arrow_codes: Causal arrow code sequence up to ``t_prev``.
        t_prev: Anchor step index ``t - 1``.
        j_prev: Matched motif index for step ``t - 1``.

    Returns:
        Klein-4 mirror mode ``m_star`` in ``0..3`` (``0`` if no exact K4 match).
    """
    pt1 = int(past_arrow_codes[t_prev])
    pj1 = int(past_arrow_codes[j_prev])
    if t_prev >= 1 and j_prev >= 1:
        pt2 = int(past_arrow_codes[t_prev - 1])
        pj2 = int(past_arrow_codes[j_prev - 1])
        for m in range(4):
            if pt1 == int(constants.MIRROR_TABLES[m, pj1]) and pt2 == int(
                constants.MIRROR_TABLES[m, pj2]
            ):
                return m
    for m in range(4):
        if pt1 == int(constants.MIRROR_TABLES[m, pj1]):
            return m
    return 0


def _resolve_m_star_seq(
    codes: np.ndarray,
    t_prev: np.ndarray,
    j_prev: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    """Vectorized Klein-4 alignment ``m_star`` for continuation pairs.

    Matches :func:`_resolve_m_star_step` bit-for-bit over ``(N, S)``.

    Args:
        codes: Int64 chart arrow codes ``(N,)``.
        t_prev: Safe anchor indices ``t - 1`` broadcastable to ``valid``.
        j_prev: Safe matched motif indices ``(N, S)``.
        valid: Boolean validity mask ``(N, S)``.

    Returns:
        Int64 array of ``m_star`` values in ``0..3`` of shape ``valid.shape``.
    """
    m_star = np.zeros(valid.shape, dtype=np.int64)
    matched = np.zeros(valid.shape, dtype=bool)
    both_prev = valid & (t_prev >= 1) & (j_prev >= 1)
    safe_tp = np.where(valid, t_prev, 0)
    safe_jp = np.where(valid, j_prev, 0)
    pt1 = codes[safe_tp]
    pj1 = codes[safe_jp]

    if np.any(both_prev):
        safe_tp2 = np.where(both_prev, t_prev - 1, 0)
        safe_jp2 = np.where(both_prev, j_prev - 1, 0)
        pt2 = codes[safe_tp2]
        pj2 = codes[safe_jp2]
        for m in (3, 2, 1, 0):
            hit = (
                both_prev
                & (pt1 == constants.MIRROR_TABLES[m, pj1])
                & (pt2 == constants.MIRROR_TABLES[m, pj2])
            )
            m_star = np.where(hit, m, m_star)
            matched = matched | hit

    rem = valid & (~matched)
    if np.any(rem):
        for m in (3, 2, 1, 0):
            hit = rem & (pt1 == constants.MIRROR_TABLES[m, pj1])
            m_star = np.where(hit, m, m_star)
    return m_star


def _fill_v3_candidate_row(
    cand_feats: np.ndarray,
    cand_targets: np.ndarray,
    cand_valid: np.ndarray,
    slot: int,
    *,
    t_idx: int,
    j_cand: int,
    sim_val: float,
    lag_val: float,
    rank_val: float,
    past_arrow_codes: np.ndarray | Sequence[int],
    n_past: int,
    min_sim: float,
    align_m: int = 0,
    consec_du: np.ndarray | Sequence[int] | None = None,
    beats: np.ndarray | Sequence[float] | None = None,
) -> None:
    """Populate one Motif v3 candidate slot for step ``t_idx``.

    Args:
        cand_feats: Target feature matrix ``(K_tot, D_cand)`` modified in place.
        cand_targets: Target K4 matrix ``(K_tot, 4)`` modified in place.
        cand_valid: Target boolean mask ``(K_tot,)`` modified in place.
        slot: Candidate row index to write.
        t_idx: Current step index ``t``.
        j_cand: Strictly causal candidate index ``< min(t_idx, n_past)``.
        sim_val: Raw motif cosine similarity.
        lag_val: Beat lag scalar.
        rank_val: Normalized candidate rank feature.
        past_arrow_codes: Causal arrow sequence covering ``[0 .. t_idx - 1]``.
        n_past: Length of ``past_arrow_codes``.
        min_sim: Similarity floor used to normalize ``sim_scaled``.
        align_m: Klein-4 alignment transform applied to candidate arrows.
        consec_du: Optional causal capped trailing single D/U counts ``[0..t_idx]``.
        beats: Optional step beat positions for exact ``same_bar_phase``.
    """
    row = cand_feats[slot]
    cand_valid[slot] = True
    align_t = _MIRROR_TUPLES[align_m]
    m0_t, m1_t, m2_t, m3_t = _MIRROR_TUPLES
    raw_j = int(past_arrow_codes[j_cand])
    code_j = align_t[raw_j]
    cand_targets[slot] = constants.MIRROR_TABLES[:, code_j]
    row[0] = 1.0
    row[1] = _scale_sim(sim_val, min_sim)
    row[2] = _scale_lag(lag_val)
    row[3] = rank_val

    m_masks = [0, 0, 0]
    nk_t = _NOTE_KIND_TUPLE
    for off_idx, offset in enumerate((1, 2, 3)):
        if t_idx >= offset and j_cand >= offset and (t_idx - offset) < n_past:
            pt = int(past_arrow_codes[t_idx - offset])
            pj = align_t[int(past_arrow_codes[j_cand - offset])]
            row[4 + off_idx] = 1.0
            base = 7 + off_idx * 4
            mm = 0
            if pt == m0_t[pj]:
                row[base] = 1.0
                mm |= 1
            if pt == m1_t[pj]:
                row[base + 1] = 1.0
                mm |= 2
            if pt == m2_t[pj]:
                row[base + 2] = 1.0
                mm |= 4
            if pt == m3_t[pj]:
                row[base + 3] = 1.0
                mm |= 8
            m_masks[off_idx] = mm
            if nk_t[pt] == nk_t[pj]:
                row[19 + off_idx] = 1.0

    row[22:38] = _BAG_ARROWS_16[code_j]
    if (j_cand + 1) < t_idx and (j_cand + 1) < n_past:
        code_j_next = align_t[int(past_arrow_codes[j_cand + 1])]
        row[38] = 1.0
        row[39:55] = _BAG_ARROWS_16[code_j_next]

    if cand_feats.shape[1] >= MOTIF_V3_CAND_PLUS_DIM:
        m12 = m_masks[0] & m_masks[1]
        p12 = bool(m12)
        p123 = bool(m12 & m_masks[2])
        row[55] = 1.0 if p12 else 0.0
        row[56] = 1.0 if p123 else 0.0
        if consec_du is not None and t_idx < len(consec_du) and j_cand < len(consec_du):
            du_t = min(int(consec_du[t_idx]), 3)
            du_j = min(int(consec_du[j_cand]), 3)
            row[57] = 1.0 if du_t == du_j else 0.0
        if beats is not None and t_idx < len(beats) and j_cand < len(beats):
            b_diff = abs((float(beats[t_idx]) % 4.0) - (float(beats[j_cand]) % 4.0))
        else:
            b_diff = float(max(0.0, lag_val)) % 4.0
        row[58] = 1.0 if min(b_diff, 4.0 - b_diff) <= 0.125 else 0.0


def _fill_v3_candidates_vectorized(
    codes: np.ndarray,
    idx: np.ndarray,
    j_mat: np.ndarray,
    sim_mat: np.ndarray,
    lag_mat: np.ndarray,
    valid_mat: np.ndarray,
    rank_vals: np.ndarray,
    *,
    min_sim: float,
    align_m: int | np.ndarray = 0,
    include_rhythm_context: bool = False,
    consec_du: np.ndarray | None = None,
    beats: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build ``(N, M, D_cand)`` Motif v3 candidate features and K4 targets.

    Args:
        codes: Int64 chart arrow codes ``(N,)``.
        idx: Column vector ``arange(N)[:, None]``.
        j_mat: Candidate step indices ``(N, M)``.
        sim_mat: Raw candidate cosine similarities ``(N, M)``.
        lag_mat: Candidate beat lags ``(N, M)``.
        valid_mat: Strictly causal candidate validity mask ``(N, M)``.
        rank_vals: Broadcastable rank feature array ``(1, M)``.
        min_sim: Similarity floor used to normalize ``sim_scaled``.
        align_m: Scalar ``0`` or ``(N, M)`` Klein-4 alignment mode array.
        include_rhythm_context: Append 4 causal copy-trap gating cues (55 -> 59 dims).
        consec_du: Optional causal capped trailing single D/U counts ``(N,)``.
        beats: Optional step beat positions ``(N,)`` for exact ``same_bar_phase``.

    Returns:
        Tuple ``(cand_feats, cand_targets, cand_valid)`` with shapes
        ``(N, M, D_cand)``, ``(N, M, 4)``, and ``(N, M)``.
    """
    n_steps, m_slots = j_mat.shape
    cand_dim = MOTIF_V3_CAND_PLUS_DIM if include_rhythm_context else MOTIF_V3_CAND_DIM
    cand_feats = np.zeros((n_steps, m_slots, cand_dim), dtype=np.float32)
    cand_targets = np.zeros((n_steps, m_slots, 4), dtype=np.int64)
    cand_valid = valid_mat.copy()
    if not np.any(valid_mat):
        return cand_feats, cand_targets, cand_valid

    safe_j = np.where(valid_mat, j_mat, 0)
    code_j = constants.MIRROR_TABLES[align_m, codes[safe_j]]
    k4_targets = constants.MIRROR_TABLES[:, code_j].transpose(1, 2, 0)
    cand_targets[:] = np.where(valid_mat[..., np.newaxis], k4_targets, 0)

    denom = max(1.0 - float(min_sim), 1e-6)
    sim_scaled = np.clip((sim_mat - float(min_sim)) / denom, 0.0, 1.0).astype(
        np.float32
    )
    lag_scaled = np.clip(
        np.log1p(np.maximum(0.0, lag_mat)) / np.log1p(256.0), 0.0, 1.0
    ).astype(np.float32)

    cand_feats[..., 0] = valid_mat.astype(np.float32)
    cand_feats[..., 1] = np.where(valid_mat, sim_scaled, 0.0)
    cand_feats[..., 2] = np.where(valid_mat, lag_scaled, 0.0)
    cand_feats[..., 3] = np.where(valid_mat, rank_vals, 0.0)

    for off_idx, offset in enumerate((1, 2, 3)):
        can_po = valid_mat & (idx >= offset) & (j_mat >= offset)
        if not np.any(can_po):
            continue
        safe_t = np.maximum(idx - offset, 0)
        safe_jp = np.where(can_po, j_mat - offset, 0)
        pt = codes[safe_t]
        pj = constants.MIRROR_TABLES[align_m, codes[safe_jp]]
        cand_feats[..., 4 + off_idx] = can_po.astype(np.float32)
        base = 7 + off_idx * 4
        for m in range(4):
            match_m = can_po & (pt == constants.MIRROR_TABLES[m, pj])
            cand_feats[..., base + m] = match_m.astype(np.float32)
        same_k = can_po & (
            constants.ARROW_TO_NOTE_KIND[pt] == constants.ARROW_TO_NOTE_KIND[pj]
        )
        cand_feats[..., 19 + off_idx] = same_k.astype(np.float32)

    bag_j = constants.BAG_OF_ARROWS_TABLE[code_j, :16]
    cand_feats[..., 22:38] = np.where(valid_mat[..., np.newaxis], bag_j, 0.0)

    has_next = valid_mat & ((j_mat + 1) < idx)
    if np.any(has_next):
        safe_j_next = np.where(has_next, j_mat + 1, 0)
        code_j_next = constants.MIRROR_TABLES[align_m, codes[safe_j_next]]
        bag_j_next = constants.BAG_OF_ARROWS_TABLE[code_j_next, :16]
        cand_feats[..., 38] = has_next.astype(np.float32)
        cand_feats[..., 39:55] = np.where(has_next[..., np.newaxis], bag_j_next, 0.0)

    if include_rhythm_context:
        p1_m = cand_feats[..., 7:11] > 0.5
        p2_m = cand_feats[..., 11:15] > 0.5
        p3_m = cand_feats[..., 15:19] > 0.5
        p12 = np.any(p1_m & p2_m, axis=-1)
        p123 = np.any(p1_m & p2_m & p3_m, axis=-1)
        cand_feats[..., 55] = (valid_mat & p12).astype(np.float32)
        cand_feats[..., 56] = (valid_mat & p123).astype(np.float32)
        if consec_du is not None:
            cand_feats[..., 57] = (
                valid_mat & (consec_du[idx] == consec_du[safe_j])
            ).astype(np.float32)
        if beats is not None:
            bar_phase = np.mod(beats, 4.0)
            b_diff = np.abs(bar_phase[idx] - bar_phase[safe_j])
        else:
            b_diff = np.mod(np.maximum(0.0, lag_mat), 4.0)
        cand_feats[..., 58] = (
            valid_mat & (np.minimum(b_diff, 4.0 - b_diff) <= 0.125)
        ).astype(np.float32)

    return cand_feats, cand_targets, cand_valid


def motif_v3_candidates_for_step(
    t_idx: int,
    past_arrow_codes: np.ndarray | Sequence[int],
    motif_index: motif_index_mod.CausalMotifIndex,
    *,
    min_sim: float = motif_index_mod.DEFAULT_MOTIF_MIN_SIM,
    include_prev_cont: bool = False,
    include_rhythm_context: bool = False,
    beats: np.ndarray | Sequence[float] | None = None,
    consec_du: np.ndarray | Sequence[int] | None = None,
    out_feats: np.ndarray | None = None,
    out_targets: np.ndarray | None = None,
    out_valid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build all-``K`` causal Motif v3 candidate features and K4 copy targets.

    Features per candidate ``k in 0..K_tot-1`` (``55`` or ``59`` dims):
      - ``[0]``: ``cand_valid`` (``1.0`` iff strictly causal)
      - ``[1]``: ``sim_scaled``
      - ``[2]``: ``lag_scaled``
      - ``[3]``: ``rank_score = 1.0 - k / K`` (or ``-0.5 * (r + 1)`` for ``prev_cont``)
      - ``[4:7]``: ``[has_prev1, has_prev2, has_prev3]``
      - ``[7:11]``: ``prev1`` Klein-4 alignment masks for ``m in 0..3``
      - ``[11:15]``: ``prev2`` Klein-4 alignment masks for ``m in 0..3``
      - ``[15:19]``: ``prev3`` Klein-4 alignment masks for ``m in 0..3``
      - ``[19:22]``: ``[prev1_same_kind, prev2_same_kind, prev3_same_kind]``
      - ``[22:38]``: 16-dim bag-of-arrows for candidate arrow (``m_star``-aligned
        for ``prev_cont`` slots)
      - ``[38]``: ``has_next`` (``1.0`` iff ``j + 1 < t_idx`` — strictly causal!)
      - ``[39:55]``: 16-dim bag-of-arrows for ``arrow[j + 1]`` when ``j + 1 < t_idx``
      - Optional ``[55:59]`` (``include_rhythm_context=True``):
        ``[p12_same_m, p123_same_m, consec_du_match, same_bar_phase]``

    When ``include_prev_cont=True``, appends ``MOTIF_V3_PREV_CONT_SLOTS`` (2)
    sequential continuation rows ``j_{t-1} + 1`` from step ``t - 1``'s top-2
    candidates, Klein-4 aligned by ``t - 1``'s ``m_star`` and strictly masked
    unless ``t >= 2`` and ``0 <= j_prev < t - 1`` (so ``j_prev + 1 < t``).

    Args:
        t_idx: Current step index ``t``.
        past_arrow_codes: Previously placed/generated arrow codes covering
            ``[0 .. t_idx - 1]``.
        motif_index: Precomputed :class:`CausalMotifIndex` for this chart.
        min_sim: Similarity floor used to normalize ``sim_scaled``.
        include_prev_cont: Append top-2 ``j_{t-1} + 1`` continuation rows.
        include_rhythm_context: Append 4 causal copy-trap gating cues (55 -> 59 dims).
        beats: Optional step beat positions for exact ``same_bar_phase``.
        consec_du: Optional consecutive D/U alternation counts aligned with ``past_arrow_codes``.
        out_feats: Optional preallocated ``(K_tot, D_cand)`` float32 buffer filled in-place.
        out_targets: Optional preallocated ``(K_tot, 4)`` int64 buffer filled in-place.
        out_valid: Optional preallocated ``(K_tot,)`` bool buffer filled in-place.

    Returns:
        Tuple ``(cand_feats, cand_targets, cand_valid)`` with shapes
        ``(K_tot, D_cand)`` float32, ``(K_tot, 4)`` int64, and ``(K_tot,)`` bool.
    """
    cand_idx_all, cand_sim_all, cand_lag_all = motif_index_mod._candidate_tables(
        motif_index
    )
    k_cap = int(cand_idx_all.shape[1])
    n_cont = constants.MOTIF_V3_PREV_CONT_SLOTS if include_prev_cont else 0
    total_k = k_cap + n_cont
    cand_dim = MOTIF_V3_CAND_PLUS_DIM if include_rhythm_context else MOTIF_V3_CAND_DIM
    if out_feats is not None:
        cand_feats = out_feats
        cand_feats.fill(0.0)
    else:
        cand_feats = np.zeros((total_k, cand_dim), dtype=np.float32)
    if out_targets is not None:
        cand_targets = out_targets
        cand_targets.fill(0)
    else:
        cand_targets = np.zeros((total_k, 4), dtype=np.int64)
    if out_valid is not None:
        cand_valid = out_valid
        cand_valid.fill(False)
    else:
        cand_valid = np.zeros((total_k,), dtype=bool)
    n_past = len(past_arrow_codes)
    if t_idx <= 0 or n_past <= 0:
        return cand_feats, cand_targets, cand_valid

    if not include_rhythm_context:
        resolved_consec_du: np.ndarray | Sequence[int] | None = None
    elif consec_du is not None:
        resolved_consec_du = consec_du
    else:
        resolved_consec_du = _causal_consec_du_counts(
            past_arrow_codes, min(t_idx, n_past) + 1
        )

    for k in range(k_cap):
        jk = int(cand_idx_all[t_idx, k])
        if jk < 0 or jk >= t_idx or jk >= n_past:
            continue
        _fill_v3_candidate_row(
            cand_feats,
            cand_targets,
            cand_valid,
            k,
            t_idx=t_idx,
            j_cand=jk,
            sim_val=float(cand_sim_all[t_idx, k]),
            lag_val=float(cand_lag_all[t_idx, k]),
            rank_val=1.0 - float(k) / float(max(1, k_cap)),
            past_arrow_codes=past_arrow_codes,
            n_past=n_past,
            min_sim=min_sim,
            align_m=0,
            consec_du=resolved_consec_du,
            beats=beats,
        )

    if include_prev_cont and t_idx >= 2 and (t_idx - 1) < n_past:
        slots = min(constants.MOTIF_V3_PREV_CONT_SLOTS, k_cap)
        for r in range(slots):
            j_prev = int(cand_idx_all[t_idx - 1, r])
            if j_prev < 0 or j_prev >= (t_idx - 1) or (j_prev + 1) >= n_past:
                continue
            m_star = _resolve_m_star_step(past_arrow_codes, t_idx - 1, j_prev)
            _fill_v3_candidate_row(
                cand_feats,
                cand_targets,
                cand_valid,
                k_cap + r,
                t_idx=t_idx,
                j_cand=j_prev + 1,
                sim_val=float(cand_sim_all[t_idx - 1, r]),
                lag_val=float(cand_lag_all[t_idx - 1, r]),
                rank_val=-0.5 * float(r + 1),
                past_arrow_codes=past_arrow_codes,
                n_past=n_past,
                min_sim=min_sim,
                align_m=m_star,
                consec_du=resolved_consec_du,
                beats=beats,
            )

    return cand_feats, cand_targets, cand_valid


def compute_motif_v3_candidates_sequence(
    arrow_codes: np.ndarray,
    motif_index: motif_index_mod.CausalMotifIndex,
    *,
    min_sim: float = motif_index_mod.DEFAULT_MOTIF_MIN_SIM,
    include_prev_cont: bool = False,
    include_rhythm_context: bool = False,
    beats: np.ndarray | Sequence[float] | None = None,
    consec_du: np.ndarray | Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized all-``K`` causal Motif v3 candidate features and K4 targets.

    Produces bit-exact outputs to calling :func:`motif_v3_candidates_for_step`
    across ``t = 0 .. N - 1``.

    Args:
        arrow_codes: Int64 chart arrow sequence of shape ``(N,)`` (already
            mirrored if training with mirror augmentation).
        motif_index: Precomputed :class:`CausalMotifIndex` for this chart.
        min_sim: Similarity floor used to normalize ``sim_scaled``.
        include_prev_cont: Append top-2 ``j_{t-1} + 1`` continuation rows.
        include_rhythm_context: Append 4 causal copy-trap gating cues (55 -> 59 dims).
        beats: Optional step beat positions ``(N,)`` for exact ``same_bar_phase``.

    Returns:
        Tuple ``(cand_feats, cand_targets, cand_valid)`` with shapes
        ``(N, K_tot, D_cand)`` float32, ``(N, K_tot, 4)`` int64, and ``(N, K_tot)`` bool.
    """
    codes = np.asarray(arrow_codes, dtype=np.int64).reshape(-1)
    n_steps = int(codes.shape[0])
    c_idx, c_sim, c_lag = motif_index_mod._candidate_tables(motif_index)
    k_cap = int(c_idx.shape[1])
    n_cont = constants.MOTIF_V3_PREV_CONT_SLOTS if include_prev_cont else 0
    total_k = k_cap + n_cont
    cand_dim = MOTIF_V3_CAND_PLUS_DIM if include_rhythm_context else MOTIF_V3_CAND_DIM

    if n_steps <= 1:
        return (
            np.zeros((n_steps, total_k, cand_dim), dtype=np.float32),
            np.zeros((n_steps, total_k, 4), dtype=np.int64),
            np.zeros((n_steps, total_k), dtype=bool),
        )

    beat_arr = (
        np.asarray(beats, dtype=np.float64).reshape(-1) if beats is not None else None
    )
    consec_du = (
        _causal_consec_du_counts(codes, n_steps) if include_rhythm_context else None
    )

    idx = np.arange(n_steps, dtype=np.int64)[:, np.newaxis]
    valid = (c_idx >= 0) & (c_idx < idx)
    rank_vals = (1.0 - np.arange(k_cap, dtype=np.float32) / float(max(1, k_cap)))[
        np.newaxis, :
    ]
    base_feats, base_targets, base_valid = _fill_v3_candidates_vectorized(
        codes,
        idx,
        c_idx,
        c_sim,
        c_lag,
        valid,
        rank_vals,
        min_sim=min_sim,
        align_m=0,
        include_rhythm_context=include_rhythm_context,
        consec_du=consec_du,
        beats=beat_arr,
    )
    if not include_prev_cont:
        return base_feats, base_targets, base_valid

    cand_feats = np.zeros((n_steps, total_k, cand_dim), dtype=np.float32)
    cand_targets = np.zeros((n_steps, total_k, 4), dtype=np.int64)
    cand_valid = np.zeros((n_steps, total_k), dtype=bool)
    cand_feats[:, :k_cap] = base_feats
    cand_targets[:, :k_cap] = base_targets
    cand_valid[:, :k_cap] = base_valid

    slots = min(constants.MOTIF_V3_PREV_CONT_SLOTS, k_cap)
    if n_steps > 2 and slots > 0:
        prev_t = np.maximum(idx - 1, 0)
        j_prev = np.where(idx >= 2, c_idx[prev_t[:, 0], :slots], -1)
        s_prev = np.where(idx >= 2, c_sim[prev_t[:, 0], :slots], 0.0)
        l_prev = np.where(idx >= 2, c_lag[prev_t[:, 0], :slots], 0.0)
        cont_valid = (idx >= 2) & (j_prev >= 0) & (j_prev < (idx - 1))
        if np.any(cont_valid):
            m_star = _resolve_m_star_seq(codes, prev_t, j_prev, cont_valid)
            cont_ranks = (-0.5 * (np.arange(slots, dtype=np.float32) + 1.0))[
                np.newaxis, :
            ]
            c_feats, c_targets, c_valid_out = _fill_v3_candidates_vectorized(
                codes,
                idx,
                j_prev + 1,
                s_prev,
                l_prev,
                cont_valid,
                cont_ranks,
                min_sim=min_sim,
                align_m=m_star,
                include_rhythm_context=include_rhythm_context,
                consec_du=consec_du,
                beats=beat_arr,
            )
            cand_feats[:, k_cap : k_cap + slots] = c_feats
            cand_targets[:, k_cap : k_cap + slots] = c_targets
            cand_valid[:, k_cap : k_cap + slots] = c_valid_out

    return cand_feats, cand_targets, cand_valid


__all__ = [
    "MOTIF_V3_CAND_DIM",
    "MOTIF_V3_CAND_PLUS_DIM",
    "MOTIF_V3_RHYTHM_CONTEXT_DIM",
    "compute_motif_v3_candidates_sequence",
    "motif_v3_candidates_for_step",
    "update_consec_du",
]
