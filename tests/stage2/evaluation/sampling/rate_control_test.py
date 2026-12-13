from __future__ import annotations

from stepcovnet.stage2.evaluation.sampling import rate_control


def test_rate_control_bands_scope_and_validation() -> None:
    assert rate_control.validate_rate_control_bands("v4") == "v4"
    with rate_control.rate_control_bands_scope("cp0"):
        spec = rate_control.resolve_pad_rate_control_spec("hard")
        assert isinstance(spec, tuple) and len(spec) == 3
