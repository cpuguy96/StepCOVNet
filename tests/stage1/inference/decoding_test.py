from __future__ import annotations

import numpy as np

from stepcovnet.stage1.inference import decoding


def test_apply_beat_trim_or_pad_and_validators() -> None:
    arr = np.arange(12, dtype=np.float32).reshape(4, 3)
    trimmed = decoding.apply_beat_trim_or_pad(arr, trim_start=1, left_pad=0)
    assert trimmed.shape == (3, 3)
    padded = decoding.apply_beat_trim_or_pad(arr, trim_start=0, left_pad=2)
    assert padded.shape == (6, 3)
    assert decoding.validate_s1_beat_card_weight(0.5) == 0.5
