from __future__ import annotations

import pytest

from stepcovnet.stacking.meta_stacker_training import losses


def test_stage1_jitter_config_validation_and_active() -> None:
    inactive = losses.Stage1JitterConfig()
    assert inactive.is_active is False
    active = losses.Stage1JitterConfig(dt_jitter_sec=0.01)
    assert active.is_active is True
    with pytest.raises(ValueError, match="dt_jitter_sec"):
        losses.Stage1JitterConfig(dt_jitter_sec=-0.1)
