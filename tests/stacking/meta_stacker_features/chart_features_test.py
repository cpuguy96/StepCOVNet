from __future__ import annotations

import inspect

from stepcovnet.stacking.meta_stacker_features import chart_features


def test_build_chart_feature_entrypoints_exposed() -> None:
    assert callable(chart_features.build_chart_static_features)
    assert callable(chart_features.build_chart_cand_features)
    sig = inspect.signature(chart_features.build_chart_static_features)
    assert "chart" in sig.parameters
