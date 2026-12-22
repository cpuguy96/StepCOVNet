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


def test_self_cond_validation_and_audio_nonzero_fallback() -> None:
    import types

    import pytest

    logits = torch.zeros(1, 2, 48)
    with pytest.raises(ValueError, match="mask_top_ratio"):
        self_cond.build_self_cond_draft_probs(
            logits, {"audio": torch.ones(1, 2, 2, 2)}, mask_top_ratio=1.0
        )

    dummy = types.SimpleNamespace()
    with pytest.raises(ValueError, match="self_cond_prob"):
        self_cond.init_self_conditioning(dummy, beat_width=8, self_cond_prob=1.5)
    with pytest.raises(ValueError, match="self_cond_dropout"):
        self_cond.init_self_conditioning(dummy, beat_width=8, self_cond_dropout=1.0)
    with pytest.raises(ValueError, match="self_cond_mask_top_ratio"):
        self_cond.init_self_conditioning(
            dummy, beat_width=8, self_cond_mask_top_ratio=1.0
        )

    self_cond.init_self_conditioning(dummy, beat_width=8, self_cond_prob=1.0)
    out = self_cond.apply_draft_conditioning(
        dummy,
        torch.zeros(1, 2, 8),
        torch.zeros(1, 2, 48),
        torch.ones(1, 2, dtype=torch.bool),
        torch.ones(1, 2, 4, 4),
        audio_nonzero=None,
    )
    assert out.shape == (1, 2, 8)
