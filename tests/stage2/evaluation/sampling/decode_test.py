from __future__ import annotations

import numpy as np

from stepcovnet.stage2.evaluation.sampling import decode


def test_normalize_ensemble_weights_and_greedy_sample() -> None:
    w = decode.normalize_ensemble_weights(2, [1.0, 3.0])
    assert np.allclose(w, [0.25, 0.75])
    logits = np.full(256, -10.0, dtype=np.float32)
    logits[64] = 5.0
    valid = np.ones(256, dtype=bool)
    choice = decode.sample_from_logits(logits, valid, temperature=0.0)
    assert choice == 64
