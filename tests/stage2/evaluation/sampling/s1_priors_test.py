from __future__ import annotations

from stepcovnet.stage2.evaluation.sampling import s1_priors


def test_s1_hold_prior_validation_and_params() -> None:
    assert s1_priors.validate_s1_hold_prior_jump_guard("none") == "none"
    alpha, center = s1_priors.resolve_s1_hold_prior_params(
        "hard", alpha=0.5, center=0.3
    )
    assert alpha == 0.5
    assert center == 0.3


def test_s1_priors_edge_cases_and_validation() -> None:
    import types

    import numpy as np
    import pytest

    # Unknown difficulty falls back to default (alpha, center).
    assert s1_priors.resolve_s1_hold_prior_params(
        "unknown_diff", alpha=0.5, center=0.3, per_difficulty=True
    ) == (0.5, 0.3)
    # compute_s1_slot_confidence_gate guards: gate<=0, nan prob, width<=0.
    assert s1_priors.compute_s1_slot_confidence_gate(0.5, slot_gate=0.0) == 1.0
    assert s1_priors.compute_s1_slot_confidence_gate(float("nan"), slot_gate=0.5) == 1.0
    assert (
        s1_priors.compute_s1_slot_confidence_gate(
            0.8, slot_gate=0.5, slot_gate_width=0.0
        )
        == 1.0
    )
    assert (
        s1_priors.compute_s1_slot_confidence_gate(
            0.2, slot_gate=0.5, slot_gate_width=0.0
        )
        == 0.0
    )
    # calibrate_s1_hold_start_probs: mismatched len, empty, width<=0.
    with pytest.raises(ValueError, match="must match"):
        s1_priors.calibrate_s1_hold_start_probs(
            np.array([0.5, 0.5]), np.array([0.5]), slot_gate=0.5
        )
    assert (
        s1_priors.calibrate_s1_hold_start_probs(
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
            slot_gate=0.5,
        ).size
        == 0
    )
    cal_step = s1_priors.calibrate_s1_hold_start_probs(
        np.array([0.5, 0.5], dtype=np.float32),
        np.array([0.2, 0.8], dtype=np.float32),
        slot_gate=0.5,
        slot_gate_width=0.0,
    )
    assert cal_step is not None
    np.testing.assert_allclose(cal_step, [0.0, 0.5])

    # validate_s1_hold_end_params & validate_s1_jump_prior_params
    with pytest.raises(ValueError, match="s1_hold_end_alpha"):
        s1_priors.validate_s1_hold_end_params(-0.1, 0.5)
    with pytest.raises(ValueError, match="s1_hold_end_center"):
        s1_priors.validate_s1_hold_end_params(0.1, 1.5)
    assert (
        s1_priors.compute_s1_hold_end_bias(
            np.array([float("nan")], dtype=np.float32),
            0,
            holding=np.array([1.0, 0.0, 0.0, 0.0]),
            alpha=1.0,
        )
        == 0.0
    )
    with pytest.raises(ValueError, match="s1_jump_prior_alpha"):
        s1_priors.validate_s1_jump_prior_params(-1.0, 0.5)
    with pytest.raises(ValueError, match="s1_jump_prior_center"):
        s1_priors.validate_s1_jump_prior_params(1.0, 2.0)
    assert s1_priors.compute_s1_jump_prior_delta(None, 0, alpha=1.0) == 0.0
    assert s1_priors.compute_s1_jump_prior_delta(np.array([0.5]), 5, alpha=1.0) == 0.0

    # apply_s1_hold_prior_with_jump_guard: delta=0, all-masked, scale_non_jump=0, shift!=0
    logits = np.zeros(256, dtype=np.float32)
    assert (
        s1_priors.apply_s1_hold_prior_with_jump_guard(logits, 0.0, jump_guard="none")
        is logits
    )
    assert s1_priors.apply_s1_hold_prior_with_jump_guard(
        np.full(256, -1e9, dtype=np.float32), 1.0, jump_guard="scale_non_jump"
    ).shape == (256,)
    jump_only = np.full(256, -1e9, dtype=np.float32)
    jump_only[65] = 5.0
    assert (
        s1_priors.apply_s1_hold_prior_with_jump_guard(
            jump_only, 1.0, jump_guard="scale_non_jump"
        )
        is jump_only
    )
    assert s1_priors.apply_s1_jump_prior(logits, 0.0) is logits
    # jump_shift == 0 when delta=0 handled; preserve_jump_odds with p_hold > 0 & delta very tiny (332->334)
    mix_p = np.full(256, -1e9, dtype=np.float32)
    mix_p[128] = -10.0  # non-jump hold start
    mix_p[0] = 10.0  # non-jump blank
    mix_p[65] = 0.0  # jump
    out_tiny = s1_priors.apply_s1_hold_prior_with_jump_guard(
        mix_p, 1e-320, jump_guard="preserve_jump_odds"
    )
    assert out_tiny.shape == (256,)
    # score_step_logits: motif_chart with logits_v already copied (469->471), hold_start_bias=0 w/ guard (487->494),
    # hold_dur_release_bias with non-matching shape (517->525), panel not held (521->518), tiny bias (523)
    fake_chart = types.SimpleNamespace(
        motif_prior_alpha=1.0, motif_prior_min_sim=0.5, get_motif_index=None
    )
    out_sc2 = s1_priors.score_step_logits(
        logits,
        t_idx=1,
        generated=[64, 64, 64, 64, 64],
        holding=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        is_last_step=False,
        enforce_validity=False,
        repetition_penalty_base=1.2,
        hold_start_bias=0.0,
        s1_hold_prior_bias=0.0,
        s1_hold_prior_jump_guard="scale_non_jump",
        hold_dur_release_bias=np.array([0.5, 0.5], dtype=np.float32),
        motif_chart=fake_chart,
    )
    assert out_sc2.shape == (256,)
    out_sc3 = s1_priors.score_step_logits(
        logits,
        t_idx=1,
        generated=[64],
        holding=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        is_last_step=False,
        enforce_validity=False,
        repetition_penalty_base=1.0,
        hold_start_bias=0.0,
        hold_dur_release_bias=np.array([1e-9, 0.0, 0.0, 0.0], dtype=np.float32),
    )
    assert out_sc3.shape == (256,)
    out_sc4 = s1_priors.score_step_logits(
        logits,
        t_idx=1,
        generated=[64],
        holding=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        is_last_step=False,
        enforce_validity=False,
        repetition_penalty_base=1.0,
        hold_start_bias=0.0,
        hold_dur_release_bias=np.array([0.5, 0.0, 0.0, 0.0], dtype=np.float32),
    )
    assert out_sc4.shape == (256,)

    # score_step_logits with motif_chart & hold_dur_release_bias
    out_hd = s1_priors.score_step_logits(
        logits,
        t_idx=1,
        generated=[64],
        holding=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        is_last_step=False,
        enforce_validity=False,
        repetition_penalty_base=1.0,
        hold_start_bias=0.5,
        s1_hold_prior_bias=0.2,
        s1_hold_prior_jump_guard="scale_non_jump",
        s1_hold_end_bias=0.1,
        s1_jump_prior_bias=0.1,
        hold_dur_release_bias=np.array([0.5, 0.0, 0.0, 0.0], dtype=np.float32),
        motif_chart=fake_chart,
    )
    assert out_hd.shape == (256,)
