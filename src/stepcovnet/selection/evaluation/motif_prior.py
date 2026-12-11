"""Inference-time Klein-4 audio-motif wave prior for Stage-2 arrow decoding."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from stepcovnet.selection import constants, motif

DEFAULT_MOTIF_PRIOR_MIN_SIM: float = 0.78
DEFAULT_MOTIF_PRIOR_MIN_LAG_BEATS: float = 4.0
DEFAULT_MOTIF_PRIOR_TOP_K: int = 4
_PHRASE_START_MIN_SIM: float = 0.82


def validate_motif_prior_alpha(alpha: float) -> float:
    """Validate Stage-2 Klein-4 audio-motif logit bonus scale ``alpha``.

    Args:
        alpha: Non-negative finite logit bonus scale in ``[0.0, 6.0]``
            (``0.0`` disables).

    Returns:
        Validated float ``alpha``.

    Raises:
        ValueError: If ``alpha`` is non-finite or outside ``[0.0, 6.0]``.
    """
    val = float(alpha)
    if not math.isfinite(val) or val < 0.0 or val > 6.0:
        raise ValueError(
            f"selection_motif_alpha must be finite in [0.0, 6.0], got {alpha!r}"
        )
    return val


def _is_legal_and_non_jack(
    code: int,
    *,
    j_idx: int,
    generated: Sequence[int],
    legal_mask: np.ndarray | None,
) -> bool:
    """Check token validity, legal mask, and unintentional-jack prevention."""
    if code <= 0 or code >= constants.N_ARROW_CLASSES:
        return False
    if legal_mask is not None and not bool(legal_mask[code]):
        return False
    prev1 = int(generated[-1]) if generated else -1
    # Only repeat the exact same arrow if the source motif also repeated there.
    return code != prev1 or (
        j_idx >= 1 and int(generated[j_idx]) == int(generated[j_idx - 1])
    )


def compute_motif_step_bonus(
    t_idx: int,
    generated: Sequence[int],
    raw_logits: np.ndarray,
    legal_mask: np.ndarray | None,
    motif_index: motif.CausalMotifIndex,
    *,
    alpha: float,
    min_sim: float = DEFAULT_MOTIF_PRIOR_MIN_SIM,
) -> tuple[int | None, float, int]:
    """Resolve the Klein-4 aligned motif token and logit bonus for step ``t_idx``.

    Finds the strongest causal phrase-MERT match ``j < t_idx`` above
    ``min_sim``, prioritizes matches whose preceding 1–2 generated arrows
    already lock under a Klein-4 symmetry ``m in {0, 1, 2, 3}`` (``0=id``,
    ``1=L<->R``, ``2=D<->U``, ``3=180 deg``), and maps ``generated[j]``
    through that symmetry so repeated musical riffs form recognizable
    repeating or mirrored wave motifs.

    Args:
        t_idx: Current step index in the chart.
        generated: Strictly earlier generated arrow codes ``0..t_idx-1``.
        raw_logits: 1-D logit array of length ``N_ARROW_CLASSES`` for ``t_idx``.
        legal_mask: Optional boolean legality mask of length ``N_ARROW_CLASSES``.
        motif_index: Precomputed :class:`CausalMotifIndex` for the chart audio.
        alpha: Validated motif logit bonus scale ``> 0.0``.
        min_sim: Minimum cosine phrase similarity to apply a motif bonus.

    Returns:
        Tuple ``(target_code, bonus, lock_score)`` where ``target_code`` is
        ``None`` when no valid causal motif match exists.
    """
    a = validate_motif_prior_alpha(alpha)
    n_idx_steps = int(motif_index.match_idx.shape[0])
    if a <= 0.0 or t_idx <= 0 or t_idx >= n_idx_steps:
        return None, 0.0, 0
    n_gen = len(generated)
    if n_gen < t_idx:
        return None, 0.0, 0

    if motif_index.cand_idx is not None and motif_index.cand_sim is not None:
        cand_list = motif_index.cand_idx[t_idx].tolist()
        sim_list = motif_index.cand_sim[t_idx].tolist()
    else:
        cand_list = [int(motif_index.match_idx[t_idx])]
        sim_list = [float(motif_index.match_sim[t_idx])]
    best_key: tuple[int, float] = (-1, -1.0)
    best_choice: tuple[int, float, int] | None = None

    for j_raw, sim_raw in zip(cand_list, sim_list, strict=True):
        j_idx = int(j_raw)
        sim = float(sim_raw)
        if j_idx < 0 or j_idx >= n_gen or sim < float(min_sim):
            continue
        src_code = int(generated[j_idx])
        if src_code <= 0 or src_code >= constants.N_ARROW_CLASSES:
            continue

        lock_score, m_star = motif._score_candidate_step(t_idx, j_idx, generated)
        if lock_score >= 1 and m_star in constants.MIRROR_MODES:
            cand_code = int(constants.MIRROR_TABLES[m_star, src_code])
            if not _is_legal_and_non_jack(
                cand_code,
                j_idx=j_idx,
                generated=generated,
                legal_mask=legal_mask,
            ):
                continue
        elif sim >= max(float(min_sim), _PHRASE_START_MIN_SIM):
            # At a fresh phrase entry, allow identity or L<->R mirror cleanly
            # depending on whichever foot / action raw_logits prefers.
            best_m_code: int | None = None
            best_m_logit = -math.inf
            for m_mode in (0, 1):
                c_try = int(constants.MIRROR_TABLES[m_mode, src_code])
                if not _is_legal_and_non_jack(
                    c_try,
                    j_idx=j_idx,
                    generated=generated,
                    legal_mask=legal_mask,
                ):
                    continue
                logit_val = float(raw_logits[c_try])
                if logit_val > best_m_logit:
                    best_m_logit = logit_val
                    best_m_code = c_try
            if best_m_code is None:
                continue
            cand_code = best_m_code
        else:
            continue

        key = (int(lock_score), sim)
        if key > best_key:
            best_key = key
            best_choice = (cand_code, sim, int(lock_score))

    if best_choice is None:
        return None, 0.0, 0

    target_code, best_sim, best_lock = best_choice
    sim_denom = max(1.0 - float(min_sim), 1e-4)
    sim_w = float(np.clip((best_sim - float(min_sim)) / sim_denom, 0.0, 1.0))
    lock_mult = 1.0 if best_lock >= 3 else (0.75 if best_lock == 2 else 0.55)
    bonus = float(a * (0.35 + 0.65 * sim_w) * lock_mult)
    return int(target_code), bonus, int(best_lock)


def apply_motif_prior_row_inplace(
    logits_row: np.ndarray,
    *,
    t_idx: int,
    generated: Sequence[int],
    legal_mask: np.ndarray | None,
    chart: Any,
) -> int | None:
    """Apply cached chart-level Klein-4 motif wave bonus to ``logits_row`` in-place.

    Returns immediately when ``chart`` is ``None`` or has ``motif_prior_alpha <= 0.0``.
    """
    if chart is None or not callable(getattr(chart, "get_motif_index", None)):
        return None
    alpha = float(getattr(chart, "motif_prior_alpha", 0.0))
    if alpha <= 0.0:
        return None
    min_sim = float(getattr(chart, "motif_prior_min_sim", DEFAULT_MOTIF_PRIOR_MIN_SIM))
    try:
        motif_index = chart.get_motif_index(
            min_lag_beats=DEFAULT_MOTIF_PRIOR_MIN_LAG_BEATS,
            min_sim=min_sim,
            top_k=DEFAULT_MOTIF_PRIOR_TOP_K,
        )
    except (FileNotFoundError, OSError, ValueError, RuntimeError):
        return None
    target_code, bonus, _lock = compute_motif_step_bonus(
        t_idx,
        generated,
        logits_row,
        legal_mask,
        motif_index,
        alpha=alpha,
        min_sim=min_sim,
    )
    if target_code is None or bonus <= 0.0:
        return None
    logits_row[int(target_code)] += np.float32(bonus)
    return int(target_code)


__all__ = [
    "DEFAULT_MOTIF_PRIOR_MIN_LAG_BEATS",
    "DEFAULT_MOTIF_PRIOR_MIN_SIM",
    "DEFAULT_MOTIF_PRIOR_TOP_K",
    "apply_motif_prior_row_inplace",
    "compute_motif_step_bonus",
    "validate_motif_prior_alpha",
]
