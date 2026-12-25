from __future__ import annotations

import pytest
import torch
from torch import nn

from stepcovnet.stage2 import constants
from stepcovnet.stage2.models.families.gla import layers as gla_layers
from stepcovnet.stage2.rloo import lora as rloo_lora


class _DummyAttentionModel(nn.Module):
    def __init__(self, *, with_in_proj: bool = False, list_heads: bool = True) -> None:
        super().__init__()
        self.layers = nn.ModuleList([nn.Sequential(), nn.Module()])
        self.layers[0].q_proj = nn.Linear(8, 8, bias=True)  # type: ignore[attr-defined]
        head = gla_layers.K4EquivariantHead(
            in_dim=8 if with_in_proj else None,
            hidden_channels=2,
        )
        if list_heads:
            self.heads = nn.ModuleList([head, nn.Linear(8, constants.N_ARROW_CLASSES)])
        else:
            self.heads = head  # type: ignore[assignment]


def test_rloo_lora_validation_and_orbit_head_paths() -> None:
    lin = nn.Linear(8, 8, bias=True)
    with pytest.raises(ValueError, match="rank r"):
        rloo_lora.LoRALinear(lin, r=0)
    with pytest.raises(ValueError, match="dropout"):
        rloo_lora.LoRALinear(lin, dropout=1.0)

    head = gla_layers.K4EquivariantHead(hidden_channels=2)
    with pytest.raises(ValueError, match="rank r"):
        rloo_lora.LoRAOrbitHead(head, r=0)

    # in_proj flattening and flat (..., 4 * d_g) flattening + bad shape error.
    head_proj = gla_layers.K4EquivariantHead(in_dim=10, hidden_channels=2)
    lora_h = rloo_lora.LoRAOrbitHead(head_proj, r=2, alpha=4.0)
    lora_h.clear_base_cache()
    assert lora_h.base._eval_head_key is None
    y_proj = lora_h(torch.randn(2, 10))
    assert y_proj.shape == (2, constants.N_ARROW_CLASSES)
    y_flat = lora_h(torch.randn(2, 10))
    assert y_flat.shape == (2, constants.N_ARROW_CLASSES)

    head_no_proj = gla_layers.K4EquivariantHead(hidden_channels=2)
    lora_h_np = rloo_lora.LoRAOrbitHead(head_no_proj, r=2, alpha=4.0)
    assert lora_h_np(torch.randn(2, 8)).shape == (2, constants.N_ARROW_CLASSES)
    # Invalid shape raises ValueError in _flatten_input (after base passes or direct).
    with pytest.raises(ValueError, match="Expected shape"):
        lora_h_np._flatten_input(torch.randn(2, 3))

    # Inject twice hits already-wrapped LoRALinear; non-ModuleList heads skipped;
    # mixed ModuleList skips non-K4EquivariantHead; bias linear preserved in merge.
    m = _DummyAttentionModel(with_in_proj=True, list_heads=True)
    ad1 = rloo_lora.inject_lora(m, r=2, alpha=4.0, dropout=0.0, lora_head=True)
    ad2 = rloo_lora.inject_lora(m, r=2, alpha=4.0, dropout=0.0, lora_head=True)
    assert len(ad1) == 1
    assert len(ad2) == 1
    assert isinstance(m.heads[0], rloo_lora.LoRAOrbitHead)
    assert isinstance(m.heads[1], nn.Linear)

    sd = rloo_lora.lora_state_dict(m)
    assert any(k.endswith(".lora_head_a") for k in sd)
    assert any(k.endswith(".lora_head_b") for k in sd)

    merged = rloo_lora.merge_and_state_dict(m)
    assert "layers.0.q_proj.bias" in merged
    assert "layers.0.q_proj.weight" in merged

    m_nonlist = _DummyAttentionModel(list_heads=False)
    ad_nl = rloo_lora.inject_lora(m_nonlist, r=2, lora_head=True)
    assert len(ad_nl) == 1
