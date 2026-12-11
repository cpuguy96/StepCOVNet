from __future__ import annotations

import types

import numpy as np
import pytest

from stepcovnet.selection import constants, motif_index
from stepcovnet.selection.evaluation import motif_prior


def _code(left: int = 0, d: int = 0, u: int = 0, r: int = 0) -> int:
    return int(left * 64 + d * 16 + u * 4 + r)


def test_public_only_all_exports() -> None:
    expected = {
        "apply_motif_prior_row_inplace",
        "compute_motif_step_bonus",
        "validate_motif_prior_alpha",
    }
    assert expected.issubset(set(motif_prior.__all__))
    assert all(not sym.startswith("_") for sym in motif_prior.__all__)


def test_validate_motif_prior_alpha_bounds() -> None:
    assert motif_prior.validate_motif_prior_alpha(0.0) == 0.0
    assert motif_prior.validate_motif_prior_alpha(1.5) == 1.5
    with pytest.raises(ValueError, match="selection_motif_alpha"):
        motif_prior.validate_motif_prior_alpha(-0.1)
    with pytest.raises(ValueError, match="selection_motif_alpha"):
        motif_prior.validate_motif_prior_alpha(6.5)


def test_klein4_mirrored_wave_lock_and_legality_guards() -> None:
    # Earlier motif at steps 0..3: L, D, U, R (generated wave)
    # Current motif at steps 4..6 starts mirrored L<->R: R, U, D -> next must be L!
    l_code = _code(left=1)
    d_code = _code(d=1)
    u_code = _code(u=1)
    r_code = _code(r=1)
    generated = [l_code, d_code, u_code, r_code, r_code, u_code]

    n_steps = 7
    cand_idx = np.full((n_steps, 4), -1, dtype=np.int64)
    cand_sim = np.zeros((n_steps, 4), dtype=np.float32)
    cand_beat_lag = np.zeros((n_steps, 4), dtype=np.float32)
    # At step t=6, audio matches step j=2 (U) with strong sim=0.95
    cand_idx[6, 0] = 2
    cand_sim[6, 0] = 0.95
    idx = motif_index.CausalMotifIndex(
        match_idx=cand_idx[:, 0],
        match_sim=cand_sim[:, 0],
        match_beat_lag=cand_beat_lag[:, 0],
        cand_idx=cand_idx,
        cand_sim=cand_sim,
        cand_beat_lag=cand_beat_lag,
    )

    raw_logits = np.zeros((constants.N_ARROW_CLASSES,), dtype=np.float32)
    legal_mask = np.ones((constants.N_ARROW_CLASSES,), dtype=bool)

    # t-2..t-1 = (R, U) is 180-deg Klein-4 mirror (mode 3: L<->R and D<->U) of j-2..j-1 = (L, D),
    # so mode 3 applied to j=2 (U) cleanly predicts D!
    target, bonus, lock = motif_prior.compute_motif_step_bonus(
        6, generated, raw_logits, legal_mask, idx, alpha=2.0
    )
    assert lock == 3
    assert target == int(constants.MIRROR_TABLES[3, u_code])
    assert target == d_code
    assert bonus == pytest.approx(
        2.0 * (0.35 + 0.65 * ((0.95 - 0.78) / 0.22)), abs=1e-4
    )

    # Now test L<->R horizontal mirror (j=3 was R, so mode 1 maps R -> L)
    cand_idx2 = np.full((8, 4), -1, dtype=np.int64)
    cand_sim2 = np.zeros((8, 4), dtype=np.float32)
    cand_idx2[7, 0] = 3
    cand_sim2[7, 0] = 0.95
    lag2 = np.zeros((8, 4), dtype=np.float32)
    idx2 = motif_index.CausalMotifIndex(
        match_idx=cand_idx2[:, 0],
        match_sim=cand_sim2[:, 0],
        match_beat_lag=lag2[:, 0],
        cand_idx=cand_idx2,
        cand_sim=cand_sim2,
        cand_beat_lag=lag2,
    )
    generated3 = [l_code, d_code, u_code, r_code, r_code, d_code, u_code]
    t3, _, lock3 = motif_prior.compute_motif_step_bonus(
        7, generated3, raw_logits, legal_mask, idx2, alpha=2.0
    )
    assert lock3 >= 1
    # Must never mirror into illegal code
    legal_blocked = legal_mask.copy()
    assert t3 is not None
    legal_blocked[t3] = False
    t_blocked, b_blocked, _ = motif_prior.compute_motif_step_bonus(
        7, generated3, raw_logits, legal_blocked, idx2, alpha=2.0
    )
    assert t_blocked is None or t_blocked != t3
    if t_blocked is None:
        assert b_blocked == 0.0

    # Apply-in-place no-ops safely when motif_prior_alpha <= 0.0
    logits_copy = raw_logits.copy()
    chart_off = types.SimpleNamespace(
        motif_prior_alpha=0.0, get_motif_index=lambda **kw: idx
    )
    assert (
        motif_prior.apply_motif_prior_row_inplace(
            logits_copy,
            t_idx=6,
            generated=generated,
            legal_mask=legal_mask,
            chart=chart_off,
        )
        is None
    )
    np.testing.assert_allclose(logits_copy, raw_logits)

    chart_on = types.SimpleNamespace(
        motif_prior_alpha=2.0,
        motif_prior_min_sim=0.78,
        get_motif_index=lambda **kw: idx,
    )
    applied = motif_prior.apply_motif_prior_row_inplace(
        logits_copy,
        t_idx=6,
        generated=generated,
        legal_mask=legal_mask,
        chart=chart_on,
    )
    assert applied == d_code
    assert logits_copy[d_code] > raw_logits[d_code]
