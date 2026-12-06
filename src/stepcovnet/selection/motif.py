"""Causal phrase-MERT motif retrieval (v1 & v2) and facade re-exports."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from stepcovnet.selection import constants
from stepcovnet.selection.motif_audio import (
    _ACCENT_Z_CLIP as _ACCENT_Z_CLIP,
)
from stepcovnet.selection.motif_audio import (
    FUTURE_RHYTHM_LOOKAHEAD_DIM as FUTURE_RHYTHM_LOOKAHEAD_DIM,
)
from stepcovnet.selection.motif_audio import (
    MERT_ACCENT_DIM as MERT_ACCENT_DIM,
)
from stepcovnet.selection.motif_audio import (
    SUSTAIN_TO_NEXT_DIM as SUSTAIN_TO_NEXT_DIM,
)
from stepcovnet.selection.motif_audio import (
    _circular_phase_diff as _circular_phase_diff,
)
from stepcovnet.selection.motif_audio import (
    _clipped_zscore as _clipped_zscore,
)
from stepcovnet.selection.motif_audio import (
    _l2_normalize_rows as _l2_normalize_rows,
)
from stepcovnet.selection.motif_audio import (
    compute_future_rhythm_lookahead_features as compute_future_rhythm_lookahead_features,
)
from stepcovnet.selection.motif_audio import (
    compute_mert_accent_features as compute_mert_accent_features,
)
from stepcovnet.selection.motif_audio import (
    compute_sustain_to_next_features as compute_sustain_to_next_features,
)
from stepcovnet.selection.motif_index import (
    _MOTIF_BEAT_OFFSETS as _MOTIF_BEAT_OFFSETS,
)
from stepcovnet.selection.motif_index import (
    _MOTIF_PHASE_TOL as _MOTIF_PHASE_TOL,
)
from stepcovnet.selection.motif_index import (
    _MOTIF_RHYTHM_TOL as _MOTIF_RHYTHM_TOL,
)
from stepcovnet.selection.motif_index import (
    DEFAULT_MOTIF_FALLBACK_MIN_LAG_BEATS as DEFAULT_MOTIF_FALLBACK_MIN_LAG_BEATS,
)
from stepcovnet.selection.motif_index import (
    DEFAULT_MOTIF_FALLBACK_MIN_SIM as DEFAULT_MOTIF_FALLBACK_MIN_SIM,
)
from stepcovnet.selection.motif_index import (
    DEFAULT_MOTIF_MIN_LAG_BEATS as DEFAULT_MOTIF_MIN_LAG_BEATS,
)
from stepcovnet.selection.motif_index import (
    DEFAULT_MOTIF_MIN_SIM as DEFAULT_MOTIF_MIN_SIM,
)
from stepcovnet.selection.motif_index import (
    DEFAULT_MOTIF_TOP_K as DEFAULT_MOTIF_TOP_K,
)
from stepcovnet.selection.motif_index import (
    DEFAULT_MOTIF_V3_TOP_K as DEFAULT_MOTIF_V3_TOP_K,
)
from stepcovnet.selection.motif_index import (
    CausalMotifIndex as CausalMotifIndex,
)
from stepcovnet.selection.motif_index import (
    _candidate_tables as _candidate_tables,
)
from stepcovnet.selection.motif_index import (
    _select_top_k_masked as _select_top_k_masked,
)
from stepcovnet.selection.motif_index import (
    compute_causal_motif_index as compute_causal_motif_index,
)
from stepcovnet.selection.motif_v3 import (
    _DU_STEP_TRANSITION as _DU_STEP_TRANSITION,
)
from stepcovnet.selection.motif_v3 import (
    _INV_LOG1P_256 as _INV_LOG1P_256,
)
from stepcovnet.selection.motif_v3 import (
    MOTIF_V3_CAND_DIM as MOTIF_V3_CAND_DIM,
)
from stepcovnet.selection.motif_v3 import (
    MOTIF_V3_CAND_PLUS_DIM as MOTIF_V3_CAND_PLUS_DIM,
)
from stepcovnet.selection.motif_v3 import (
    MOTIF_V3_RHYTHM_CONTEXT_DIM as MOTIF_V3_RHYTHM_CONTEXT_DIM,
)
from stepcovnet.selection.motif_v3 import (
    _build_du_step_transition_table as _build_du_step_transition_table,
)
from stepcovnet.selection.motif_v3 import (
    _causal_consec_du_counts as _causal_consec_du_counts,
)
from stepcovnet.selection.motif_v3 import (
    _fill_v3_candidate_row as _fill_v3_candidate_row,
)
from stepcovnet.selection.motif_v3 import (
    _fill_v3_candidates_vectorized as _fill_v3_candidates_vectorized,
)
from stepcovnet.selection.motif_v3 import (
    _resolve_m_star_seq as _resolve_m_star_seq,
)
from stepcovnet.selection.motif_v3 import (
    _resolve_m_star_step as _resolve_m_star_step,
)
from stepcovnet.selection.motif_v3 import (
    _scale_lag as _scale_lag,
)
from stepcovnet.selection.motif_v3 import (
    _scale_sim as _scale_sim,
)
from stepcovnet.selection.motif_v3 import (
    compute_motif_v3_candidates_sequence as compute_motif_v3_candidates_sequence,
)
from stepcovnet.selection.motif_v3 import (
    motif_v3_candidates_for_step as motif_v3_candidates_for_step,
)
from stepcovnet.selection.motif_v3 import (
    update_consec_du as update_consec_du,
)

MOTIF_FEATURE_DIM = constants.MOTIF_FEATURE_DIM
MOTIF_V2_FEATURE_DIM = constants.MOTIF_V2_FEATURE_DIM
_MOTIF_V2_NEAR_BEST_MARGIN = 0.05
_MOTIF_V2_NEAR_BEST_MIN_SIM = 0.80
_BAG_OF_ARROWS_16: np.ndarray = np.ascontiguousarray(
    constants.BAG_OF_ARROWS_TABLE[:, :16]
)


def motif_feature_dim(version: int = 1) -> int:
    """Return motif feature vector width for ``version`` (1 -> 40, 2/3 -> 84).

    Args:
        version: Motif feature schema version (``1``, ``2``, or ``3``).

    Returns:
        Feature vector width in float32 scalars.

    Raises:
        ValueError: If ``version`` is not supported.
    """
    ver = int(version)
    if ver == 1:
        return MOTIF_FEATURE_DIM
    if ver in (2, 3):
        return MOTIF_V2_FEATURE_DIM
    raise ValueError(
        f"motif version must be in {constants.VALID_MOTIF_VERSIONS}, got {version!r}"
    )


def _score_candidate_step(
    t_idx: int,
    j_idx: int,
    past_arrow_codes: np.ndarray | Sequence[int],
) -> tuple[int, int]:
    """Score one causal candidate ``j_idx`` by prev-1/prev-2 Klein-4 alignment.

    Returns ``(score, m_star)`` where ``score`` is:
      - ``3``: 2-step Klein-4 lock (``t-1`` and ``t-2`` match via same ``m``)
      - ``2``: 1-step exact (``m=0``) or L<->R mirror (``m=1``)
      - ``1``: 1-step D<->U mirror (``m=2``) or 180-deg mirror (``m=3``)
      - ``0``: no Klein-4 prev-step alignment (``m_star=-1``)

    Args:
        t_idx: Current step index.
        j_idx: Strictly earlier candidate step index.
        past_arrow_codes: Previously placed/generated arrow codes.

    Returns:
        Tuple ``(score, m_star)``.
    """
    n_past = len(past_arrow_codes)
    if t_idx < 1 or j_idx < 1 or (t_idx - 1) >= n_past:
        return 0, -1
    prev1_t = int(past_arrow_codes[t_idx - 1])
    prev1_j = int(past_arrow_codes[j_idx - 1])
    p1 = (
        prev1_t == prev1_j,
        prev1_t == int(constants.MIRROR_TABLES[1, prev1_j]),
        prev1_t == int(constants.MIRROR_TABLES[2, prev1_j]),
        prev1_t == int(constants.MIRROR_TABLES[3, prev1_j]),
    )
    if t_idx >= 2 and j_idx >= 2:
        prev2_t = int(past_arrow_codes[t_idx - 2])
        prev2_j = int(past_arrow_codes[j_idx - 2])
        for m in range(4):
            if p1[m] and prev2_t == int(constants.MIRROR_TABLES[m, prev2_j]):
                return 3, m
    if p1[0]:
        return 2, 0
    if p1[1]:
        return 2, 1
    if p1[2]:
        return 1, 2
    if p1[3]:
        return 1, 3
    return 0, -1


def motif_features_for_step(
    t_idx: int,
    past_arrow_codes: np.ndarray | Sequence[int],
    motif_index: CausalMotifIndex,
    *,
    min_sim: float = DEFAULT_MOTIF_MIN_SIM,
    version: int = 1,
) -> np.ndarray:
    """Build the causal motif feature vector (40-dim v1 or 84-dim v2) for ``t_idx``.

    Version 1 layout (40 float32 scalars):
      - ``[0:3]``: ``[has_match, sim_scaled, log_beat_lag]``
      - ``[3:19]``: 16-dim bag-of-arrows for ``past_arrow_codes[j]``
      - ``[19:35]``: 16-dim bag-of-arrows for ``mirror_LR(past_arrow_codes[j])``
      - ``[35:40]``: prev-1 alignment flags ``(t-1 vs j-1)``:
        ``[exact, lr_mirror, du_mirror, rot180_mirror, same_note_kind]``

    Version 2 layout (84 float32 scalars):
      - ``[0:40]``: identical to Version 1 for top-audio candidate ``j_audio``
      - ``[40:44]``: prev-2 alignment flags ``(t-2 vs j_audio-2)``:
        ``[p2_exact, p2_lr, p2_consistent_k4_lock, p2_same_kind]``
      - ``[44:48]``: prev-aligned candidate metadata:
        ``[has_aligned, aligned_switched, aligned_sim_scaled, aligned_log_lag]``
      - ``[48:64]``: 16-dim bag-of-arrows for ``M*(past_arrow_codes[j_aligned])``
      - ``[64:80]``: 16-dim bag-of-arrows for ``mirror_LR(M*(past[j_aligned]))``
      - ``[80:84]``: one-hot Klein-4 transform ``M*`` (``[id, LR, DU, rot180]``;
        all zeros if no prev-step Klein-4 match was found)

    Args:
        t_idx: Target step index ``t``.
        past_arrow_codes: Previously placed/generated arrow codes covering at
            least ``[0 .. t_idx - 1]``.
        motif_index: Precomputed :class:`CausalMotifIndex` for this chart.
        min_sim: Similarity floor used to normalize ``sim_scaled``.
        version: Motif schema version (``1`` or ``2``).

    Returns:
        Float32 array of shape ``(motif_feature_dim(version),)``.
    """
    ver = int(version)
    dim = motif_feature_dim(ver)
    out = np.zeros((dim,), dtype=np.float32)
    j_audio = int(motif_index.match_idx[t_idx])
    n_past = len(past_arrow_codes)
    if j_audio < 0 or j_audio >= t_idx or j_audio >= n_past:
        return out

    code_j = int(past_arrow_codes[j_audio])
    mirror_tbl = constants.MIRROR_TABLES
    note_kind_tbl = constants.ARROW_TO_NOTE_KIND
    lr_code_j = int(mirror_tbl[1, code_j])
    sim_audio = float(motif_index.match_sim[t_idx])
    lag_audio = float(motif_index.match_beat_lag[t_idx])
    min_sim_f = float(min_sim)
    denom = max(1.0 - min_sim_f, 1e-6)

    s_scaled = (sim_audio - min_sim_f) / denom
    out[0] = 1.0
    out[1] = 0.0 if s_scaled <= 0.0 else (1.0 if s_scaled >= 1.0 else s_scaled)
    out[2] = (
        0.0 if lag_audio <= 0.0 else min(1.0, math.log1p(lag_audio) * _INV_LOG1P_256)
    )
    out[3:19] = _BAG_OF_ARROWS_16[code_j]
    out[19:35] = _BAG_OF_ARROWS_16[lr_code_j]

    p1_0 = p1_1 = p1_2 = p1_3 = False
    has_t1 = t_idx >= 1 and (t_idx - 1) < n_past
    prev1_t = int(past_arrow_codes[t_idx - 1]) if has_t1 else -1
    if has_t1 and j_audio >= 1:
        prev1_j = int(past_arrow_codes[j_audio - 1])
        p1_0 = prev1_t == prev1_j
        p1_1 = prev1_t == int(mirror_tbl[1, prev1_j])
        p1_2 = prev1_t == int(mirror_tbl[2, prev1_j])
        p1_3 = prev1_t == int(mirror_tbl[3, prev1_j])
        if p1_0:
            out[35] = 1.0
        if p1_1:
            out[36] = 1.0
        if p1_2:
            out[37] = 1.0
        if p1_3:
            out[38] = 1.0
        if int(note_kind_tbl[prev1_t]) == int(note_kind_tbl[prev1_j]):
            out[39] = 1.0

    if ver == 1:
        return out

    # Block 1 extension: prev-2 alignment flags on j_audio.
    has_t2 = t_idx >= 2 and (t_idx - 1) < n_past
    prev2_t = int(past_arrow_codes[t_idx - 2]) if has_t2 else -1
    if has_t2 and j_audio >= 2:
        prev2_j = int(past_arrow_codes[j_audio - 2])
        p2_0 = prev2_t == prev2_j
        p2_1 = prev2_t == int(mirror_tbl[1, prev2_j])
        p2_2 = prev2_t == int(mirror_tbl[2, prev2_j])
        p2_3 = prev2_t == int(mirror_tbl[3, prev2_j])
        if p2_0:
            out[40] = 1.0
        if p2_1:
            out[41] = 1.0
        if (p1_0 and p2_0) or (p1_1 and p2_1) or (p1_2 and p2_2) or (p1_3 and p2_3):
            out[42] = 1.0
        if int(note_kind_tbl[prev2_t]) == int(note_kind_tbl[prev2_j]):
            out[43] = 1.0

    # Block 2: strictly causal prev-aligned multi-candidate reranking + Klein-4 transform.
    cand_idx_arr = motif_index.cand_idx
    best_m = -1
    best_j = j_audio
    best_sim = sim_audio
    best_lag = lag_audio
    if (
        cand_idx_arr is not None
        and motif_index.cand_sim is not None
        and motif_index.cand_beat_lag is not None
    ):
        c_idx_row = cand_idx_arr[t_idx]
        c_sim_row = motif_index.cand_sim[t_idx]
        c_lag_row = motif_index.cand_beat_lag[t_idx]
        k_cap = int(c_idx_row.shape[0])
        near_thresh = max(
            _MOTIF_V2_NEAR_BEST_MIN_SIM, sim_audio - _MOTIF_V2_NEAR_BEST_MARGIN
        )
        best_score = -1
        for k in range(k_cap):
            jk = int(c_idx_row[k])
            if jk < 0 or jk >= t_idx or jk >= n_past:
                continue
            sk = float(c_sim_row[k])
            if k > 0 and sk < near_thresh:
                continue
            score = 0
            m_star = -1
            if has_t1 and jk >= 1:
                pj1 = int(past_arrow_codes[jk - 1])
                q0 = prev1_t == pj1
                q1 = prev1_t == int(mirror_tbl[1, pj1])
                q2 = prev1_t == int(mirror_tbl[2, pj1])
                q3 = prev1_t == int(mirror_tbl[3, pj1])
                if has_t2 and jk >= 2:
                    pj2 = int(past_arrow_codes[jk - 2])
                    if q0 and prev2_t == pj2:
                        score, m_star = 3, 0
                    elif q1 and prev2_t == int(mirror_tbl[1, pj2]):
                        score, m_star = 3, 1
                    elif q2 and prev2_t == int(mirror_tbl[2, pj2]):
                        score, m_star = 3, 2
                    elif q3 and prev2_t == int(mirror_tbl[3, pj2]):
                        score, m_star = 3, 3
                if score == 0:
                    if q0:
                        score, m_star = 2, 0
                    elif q1:
                        score, m_star = 2, 1
                    elif q2:
                        score, m_star = 1, 2
                    elif q3:
                        score, m_star = 1, 3
            if score > best_score:
                best_score = score
                best_m = m_star
                best_j = jk
                best_sim = sk
                best_lag = float(c_lag_row[k])
    elif has_t1 and j_audio >= 1:
        if has_t2 and j_audio >= 2:
            if p1_0 and out[40] > 0.0:
                best_m = 0
            elif p1_1 and out[41] > 0.0:
                best_m = 1
            elif p1_2 and prev2_t == int(
                mirror_tbl[2, int(past_arrow_codes[j_audio - 2])]
            ):
                best_m = 2
            elif p1_3 and prev2_t == int(
                mirror_tbl[3, int(past_arrow_codes[j_audio - 2])]
            ):
                best_m = 3
        if best_m < 0:
            if p1_0:
                best_m = 0
            elif p1_1:
                best_m = 1
            elif p1_2:
                best_m = 2
            elif p1_3:
                best_m = 3

    apply_m = best_m if best_m >= 0 else 0
    aligned_code = int(mirror_tbl[apply_m, int(past_arrow_codes[best_j])])
    aligned_lr_code = int(mirror_tbl[1, aligned_code])

    bs_scaled = (best_sim - min_sim_f) / denom
    out[44] = 1.0
    if best_j != j_audio:
        out[45] = 1.0
    out[46] = 0.0 if bs_scaled <= 0.0 else (1.0 if bs_scaled >= 1.0 else bs_scaled)
    out[47] = (
        0.0 if best_lag <= 0.0 else min(1.0, math.log1p(best_lag) * _INV_LOG1P_256)
    )
    out[48:64] = _BAG_OF_ARROWS_16[aligned_code]
    out[64:80] = _BAG_OF_ARROWS_16[aligned_lr_code]
    if best_m >= 0:
        out[80 + best_m] = 1.0
    return out


def compute_motif_features_sequence(
    arrow_codes: np.ndarray,
    motif_index: CausalMotifIndex,
    *,
    min_sim: float = DEFAULT_MOTIF_MIN_SIM,
    version: int = 1,
) -> np.ndarray:
    """Vectorized causal motif features ``(N, D)`` for teacher-forced training/eval.

    Produces bit-exact outputs to calling :func:`motif_features_for_step` across
    ``t = 0 .. N - 1``. Because ``arrow_codes`` should already have any mirror
    augmentation applied and the 4-way Klein-4 mirror group is Abelian, the
    resulting features are strictly mirror-equivariant for both v1 and v2.

    Args:
        arrow_codes: Int64 chart arrow sequence of shape ``(N,)`` (already
            mirrored if training with mirror augmentation).
        motif_index: Precomputed :class:`CausalMotifIndex` for this chart.
        min_sim: Similarity floor used to normalize ``sim_scaled``.
        version: Motif schema version (``1`` -> 40 dims, ``2`` -> 84 dims).

    Returns:
        Float32 array of shape ``(N, motif_feature_dim(version))``.
    """
    ver = int(version)
    dim = motif_feature_dim(ver)
    codes = np.asarray(arrow_codes, dtype=np.int64).reshape(-1)
    n_steps = int(codes.shape[0])
    out = np.zeros((n_steps, dim), dtype=np.float32)
    if n_steps == 0:
        return out

    idx = np.arange(n_steps, dtype=np.int64)
    j = motif_index.match_idx
    valid = (j >= 0) & (j < idx)
    if not np.any(valid):
        return out

    v_t = idx[valid]
    v_j = j[valid]
    code_j = codes[v_j]
    lr_code_j = constants.MIRROR_TABLES[1, code_j]

    denom = max(1.0 - float(min_sim), 1e-6)
    sim_scaled = np.clip(
        (motif_index.match_sim[v_t] - float(min_sim)) / denom, 0.0, 1.0
    ).astype(np.float32)
    lag_scaled = np.clip(
        np.log1p(np.maximum(0.0, motif_index.match_beat_lag[v_t])) / np.log1p(256.0),
        0.0,
        1.0,
    ).astype(np.float32)

    out[v_t, 0] = 1.0
    out[v_t, 1] = sim_scaled
    out[v_t, 2] = lag_scaled
    out[v_t, 3:19] = _BAG_OF_ARROWS_16[code_j]
    out[v_t, 19:35] = _BAG_OF_ARROWS_16[lr_code_j]

    prev_valid = (v_t >= 1) & (v_j >= 1)
    if np.any(prev_valid):
        pt_idx = v_t[prev_valid]
        pj_idx = v_j[prev_valid]
        prev1_t = codes[pt_idx - 1]
        prev1_j = codes[pj_idx - 1]
        out[pt_idx, 35] = (prev1_t == prev1_j).astype(np.float32)
        out[pt_idx, 36] = (prev1_t == constants.MIRROR_TABLES[1, prev1_j]).astype(
            np.float32
        )
        out[pt_idx, 37] = (prev1_t == constants.MIRROR_TABLES[2, prev1_j]).astype(
            np.float32
        )
        out[pt_idx, 38] = (prev1_t == constants.MIRROR_TABLES[3, prev1_j]).astype(
            np.float32
        )
        out[pt_idx, 39] = (
            constants.ARROW_TO_NOTE_KIND[prev1_t]
            == constants.ARROW_TO_NOTE_KIND[prev1_j]
        ).astype(np.float32)

    if ver == 1:
        return out

    # Block 1 extension: prev-2 alignment flags on j_audio.
    prev2_valid = (v_t >= 2) & (v_j >= 2)
    if np.any(prev2_valid):
        p2t_idx = v_t[prev2_valid]
        p2j_idx = v_j[prev2_valid]
        p1_t = codes[p2t_idx - 1]
        p1_j = codes[p2j_idx - 1]
        p2_t = codes[p2t_idx - 2]
        p2_j = codes[p2j_idx - 2]
        p2_0 = p2_t == p2_j
        p2_1 = p2_t == constants.MIRROR_TABLES[1, p2_j]
        p2_2 = p2_t == constants.MIRROR_TABLES[2, p2_j]
        p2_3 = p2_t == constants.MIRROR_TABLES[3, p2_j]
        k4_lock = (
            ((p1_t == p1_j) & p2_0)
            | ((p1_t == constants.MIRROR_TABLES[1, p1_j]) & p2_1)
            | ((p1_t == constants.MIRROR_TABLES[2, p1_j]) & p2_2)
            | ((p1_t == constants.MIRROR_TABLES[3, p1_j]) & p2_3)
        )
        out[p2t_idx, 40] = p2_0.astype(np.float32)
        out[p2t_idx, 41] = p2_1.astype(np.float32)
        out[p2t_idx, 42] = k4_lock.astype(np.float32)
        out[p2t_idx, 43] = (
            constants.ARROW_TO_NOTE_KIND[p2_t] == constants.ARROW_TO_NOTE_KIND[p2_j]
        ).astype(np.float32)

    # Block 2: vectorized top-K causal prev-aligned reranking + Klein-4 transform.
    cand_idx_all, cand_sim_all, cand_lag_all = _candidate_tables(motif_index)
    c_idx = cand_idx_all[v_t]  # (M, K)
    c_sim = cand_sim_all[v_t]  # (M, K)
    c_lag = cand_lag_all[v_t]  # (M, K)
    m_count, k_cap = int(c_idx.shape[0]), int(c_idx.shape[1])

    near_thresh = np.maximum(
        np.float32(_MOTIF_V2_NEAR_BEST_MIN_SIM),
        motif_index.match_sim[v_t] - np.float32(_MOTIF_V2_NEAR_BEST_MARGIN),
    )
    k_cols = np.arange(k_cap, dtype=np.int64)[np.newaxis, :]
    c_valid = (c_idx >= 0) & (c_idx < v_t[:, np.newaxis])
    c_eligible = c_valid & ((k_cols == 0) | (c_sim >= near_thresh[:, np.newaxis]))

    scores = np.where(c_eligible, 0, -1).astype(np.int8)
    m_stars = np.full((m_count, k_cap), -1, dtype=np.int8)

    can_p1 = c_eligible & (v_t[:, np.newaxis] >= 1) & (c_idx >= 1)
    safe_t1 = np.maximum(v_t[:, np.newaxis] - 1, 0)
    safe_j1 = np.maximum(c_idx - 1, 0)
    p1_t_grid = codes[safe_t1]
    p1_j_grid = codes[safe_j1]
    p1_m0 = can_p1 & (p1_t_grid == p1_j_grid)
    p1_m1 = can_p1 & (p1_t_grid == constants.MIRROR_TABLES[1, p1_j_grid])
    p1_m2 = can_p1 & (p1_t_grid == constants.MIRROR_TABLES[2, p1_j_grid])
    p1_m3 = can_p1 & (p1_t_grid == constants.MIRROR_TABLES[3, p1_j_grid])

    # Apply scores in ascending priority order so higher-priority matches win.
    # Priority: score 1 (m=3 < m=2), score 2 (m=1 < m=0), score 3 (m=3 < m=2 < m=1 < m=0).
    scores = np.where(p1_m3, 1, scores)
    m_stars = np.where(p1_m3, 3, m_stars)
    scores = np.where(p1_m2, 1, scores)
    m_stars = np.where(p1_m2, 2, m_stars)
    scores = np.where(p1_m1, 2, scores)
    m_stars = np.where(p1_m1, 1, m_stars)
    scores = np.where(p1_m0, 2, scores)
    m_stars = np.where(p1_m0, 0, m_stars)

    can_p2 = can_p1 & (v_t[:, np.newaxis] >= 2) & (c_idx >= 2)
    safe_t2 = np.maximum(v_t[:, np.newaxis] - 2, 0)
    safe_j2 = np.maximum(c_idx - 2, 0)
    p2_t_grid = codes[safe_t2]
    p2_j_grid = codes[safe_j2]
    for m_val, p1_m in ((3, p1_m3), (2, p1_m2), (1, p1_m1), (0, p1_m0)):
        both_m = (
            can_p2 & p1_m & (p2_t_grid == constants.MIRROR_TABLES[m_val, p2_j_grid])
        )
        scores = np.where(both_m, 3, scores)
        m_stars = np.where(both_m, m_val, m_stars)

    best_k = np.argmax(scores, axis=1)
    row_i = np.arange(m_count, dtype=np.int64)
    best_j = c_idx[row_i, best_k]
    best_sim = c_sim[row_i, best_k]
    best_lag = c_lag[row_i, best_k]
    best_m = m_stars[row_i, best_k]

    apply_m = np.where(best_m >= 0, best_m, 0)
    aligned_code = constants.MIRROR_TABLES[apply_m, codes[best_j]]
    aligned_lr_code = constants.MIRROR_TABLES[1, aligned_code]

    out[v_t, 44] = 1.0
    out[v_t, 45] = (best_j != v_j).astype(np.float32)
    out[v_t, 46] = np.clip((best_sim - float(min_sim)) / denom, 0.0, 1.0).astype(
        np.float32
    )
    out[v_t, 47] = np.clip(
        np.log1p(np.maximum(0.0, best_lag)) * _INV_LOG1P_256, 0.0, 1.0
    ).astype(np.float32)
    out[v_t, 48:64] = _BAG_OF_ARROWS_16[aligned_code]
    out[v_t, 64:80] = _BAG_OF_ARROWS_16[aligned_lr_code]
    has_m = best_m >= 0
    if np.any(has_m):
        out[v_t[has_m], 80 + best_m[has_m]] = 1.0

    return out


__all__ = [
    "CausalMotifIndex",
    "DEFAULT_MOTIF_FALLBACK_MIN_LAG_BEATS",
    "DEFAULT_MOTIF_FALLBACK_MIN_SIM",
    "DEFAULT_MOTIF_MIN_LAG_BEATS",
    "DEFAULT_MOTIF_MIN_SIM",
    "DEFAULT_MOTIF_TOP_K",
    "DEFAULT_MOTIF_V3_TOP_K",
    "FUTURE_RHYTHM_LOOKAHEAD_DIM",
    "MERT_ACCENT_DIM",
    "MOTIF_FEATURE_DIM",
    "MOTIF_V2_FEATURE_DIM",
    "MOTIF_V3_CAND_DIM",
    "MOTIF_V3_CAND_PLUS_DIM",
    "MOTIF_V3_RHYTHM_CONTEXT_DIM",
    "SUSTAIN_TO_NEXT_DIM",
    "compute_causal_motif_index",
    "compute_future_rhythm_lookahead_features",
    "compute_mert_accent_features",
    "compute_motif_features_sequence",
    "compute_motif_v3_candidates_sequence",
    "compute_sustain_to_next_features",
    "motif_feature_dim",
    "motif_features_for_step",
    "motif_v3_candidates_for_step",
    "update_consec_du",
]
