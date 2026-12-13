from __future__ import annotations

import inspect

from stepcovnet.stacking.meta_stacker_training import rollout


def test_rollout_entrypoints_exposed() -> None:
    assert callable(rollout.build_rollout_chart_item)
    assert callable(rollout.run_batched_rollout)
    sig = inspect.signature(rollout.build_rollout_chart_item)
    assert "model" in sig.parameters
