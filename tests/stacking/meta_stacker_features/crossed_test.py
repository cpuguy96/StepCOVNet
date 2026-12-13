from __future__ import annotations

import numpy as np

from stepcovnet.stacking.meta_stacker_features import crossed


def test_step_crossed_row_returns_256_float32() -> None:
    row = crossed.step_crossed_row(None, None, None)
    assert row.shape == (256,)
    assert row.dtype == np.float32
    assert float(row.sum()) == 0.0
