from __future__ import annotations

import types

import torch

from stepcovnet.stage1.models.families import aux_heads


def test_add_slot48_transient_logits_noop_when_none() -> None:
    dummy = types.SimpleNamespace(
        transient_stem=None,
        slot48_transient_head=None,
        slot48_tr_logit_scale=None,
    )
    logits = torch.randn(2, 4, 48)
    h_sub24 = torch.zeros(2, 4, 24, 8)
    beat_mask = torch.ones(2, 4, dtype=torch.bool)
    out = aux_heads.add_slot48_transient_logits(dummy, logits, h_sub24, None, beat_mask)
    assert torch.equal(out, logits)
