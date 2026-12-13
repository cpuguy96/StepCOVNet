from __future__ import annotations

from stepcovnet.stage2.evaluation.sampling import s1_priors


def test_s1_hold_prior_validation_and_params() -> None:
    assert s1_priors.validate_s1_hold_prior_jump_guard("none") == "none"
    alpha, center = s1_priors.resolve_s1_hold_prior_params(
        "hard", alpha=0.5, center=0.3
    )
    assert alpha == 0.5
    assert center == 0.3
