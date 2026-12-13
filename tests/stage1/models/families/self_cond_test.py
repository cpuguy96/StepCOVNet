from __future__ import annotations

import torch

from stepcovnet.stage1.models.families import self_cond


def test_build_self_cond_draft_probs_applies_mask() -> None:
    logits = torch.zeros(2, 4, 48)
    inputs = {"audio": torch.ones(2, 4, 24, 8)}
    probs, remasked = self_cond.build_self_cond_draft_probs(logits, inputs)
    assert probs.shape == (2, 4, 48)
    assert remasked is None
    assert torch.allclose(probs, torch.full_like(probs, 0.5))
