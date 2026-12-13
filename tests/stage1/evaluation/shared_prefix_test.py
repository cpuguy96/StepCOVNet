from __future__ import annotations

import types

import numpy as np
import torch

from stepcovnet.stage1 import constants
from stepcovnet.stage1.evaluation import shared_prefix


def test_pack_scalar_cond_tensors_shapes() -> None:
    charts = [
        types.SimpleNamespace(
            meter=5,
            n_beats=4,
            slots=np.zeros((4, 48), dtype=np.float32),
            difficulty="hard",
            stream=np.full((4, 2), 120.0, dtype=np.float32),
        )
    ]
    t0, t1, flag = shared_prefix.pack_scalar_cond_tensors(
        charts,  # type: ignore[arg-type]
        padded_len=8,
        diff_src=constants.DIFFICULTY_SOURCE_METER,
        device=torch.device("cpu"),
    )
    assert t0.shape[0] == 1
    assert t1.shape[0] == 1
    assert isinstance(flag, bool)
