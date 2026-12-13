from __future__ import annotations

import inspect

from stepcovnet.stacking.meta_stacker_features import step_features


def test_build_step_cand_features_signature() -> None:
    sig = inspect.signature(step_features.build_step_cand_features)
    assert "step_scores" in sig.parameters
