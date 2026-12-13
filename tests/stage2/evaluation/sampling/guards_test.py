from __future__ import annotations

from stepcovnet.stage2.evaluation.sampling import guards


def test_resolve_pad_crossover_band_and_deadband_validation() -> None:
    lo, hi = guards.resolve_pad_crossover_band("hard")
    assert 0.0 <= lo <= hi <= 1.0
    assert guards.validate_crossover_deadband(0.05) == 0.05
