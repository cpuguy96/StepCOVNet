from __future__ import annotations

import numpy as np
import pytest

from stepcovnet.generator import joint_rerank_types


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_candidates": 0},
        {"max_candidates": 9},
        {"p_low": 0.5, "threshold": 0.5},
        {"threshold": 0.7, "p_high": 0.7},
        {"beats_per_window": 0},
        {"max_ambiguous_per_window": 0},
        {"length_norm_gamma": 1.1},
        {"top_m": 0},
        {"eps": 0.5},
        {"play_penalty_unit": -0.1},
    ],
)
def test_rerank_config_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        joint_rerank_types.RerankConfig(**kwargs)  # type: ignore[arg-type]


def test_rerank_config_defaults_and_dataclasses() -> None:
    cfg = joint_rerank_types.RerankConfig()
    assert cfg.max_candidates == joint_rerank_types.DEFAULT_MAX_CANDIDATES == 4
    assert cfg.p_low == 0.30
    assert cfg.p_high == 0.70
    assert cfg.beats_per_window == 8
    assert cfg.length_norm_gamma == 0.85
    assert cfg.top_m == 2

    mask = np.zeros((8,), dtype=bool)
    win = joint_rerank_types.ActiveWindow(0, 0, 8, (2,), (mask,))
    assert win.window_index == 0
    assert win.ambiguous_slots == (2,)
    assert (
        joint_rerank_types.WindowBatchScorer.__call__(
            object(),  # type: ignore[arg-type]
            [],
            [],
            None,
            np.zeros(0),
            np.zeros(0),
            None,
            0,
        )
        is None
    )
