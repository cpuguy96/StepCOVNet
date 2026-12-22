from __future__ import annotations

import numpy as np
import pytest
import torch

from stepcovnet.stacking.meta_stacker_training import losses
from stepcovnet.stage2 import constants


def test_stage1_jitter_config_validation_and_active() -> None:
    inactive = losses.Stage1JitterConfig()
    assert inactive.is_active is False
    active = losses.Stage1JitterConfig(dt_jitter_sec=0.01)
    assert active.is_active is True
    with pytest.raises(ValueError, match="dt_jitter_sec"):
        losses.Stage1JitterConfig(dt_jitter_sec=-0.1)


def test_trajectory_weights_shorter_second_hold_and_dpo_all_negatives() -> None:
    # Code 160 = (2, 0, 2, 0) hold start on panels 0 and 2.
    # Panel 0 held across 4 steps; panel 2 ends after 1 step -> span <= max_span branch.
    codes = np.array([160, 12, 0, 192], dtype=np.int64)
    w = losses.compute_trajectory_step_weights(codes, hold_span_bonus=0.5)
    assert w[0] > 1.0

    logits = torch.zeros((1, 2, constants.N_ARROW_CLASSES), dtype=torch.float32)
    base_lp = torch.zeros_like(logits)
    tgt = torch.tensor([[64, 192]], dtype=torch.long)
    cfg = losses.MetaStackerLossConfig(dpo_weight=0.25, dpo_tap_neg_only=False)
    loss = losses.compute_meta_stacker_loss(logits, base_lp, tgt, loss_cfg=cfg)
    assert torch.isfinite(loss)
