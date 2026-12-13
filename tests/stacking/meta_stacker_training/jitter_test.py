from __future__ import annotations

import inspect

from stepcovnet.stacking.meta_stacker_training import jitter


def test_apply_stage1_chart_jitter_exposed() -> None:
    sig = inspect.signature(jitter.apply_stage1_chart_jitter)
    assert "jitter_cfg" in sig.parameters
