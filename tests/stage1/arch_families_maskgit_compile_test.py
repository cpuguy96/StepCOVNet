from __future__ import annotations

from unittest import mock

import pytest
import torch

from stepcovnet.stage1 import constants
from stepcovnet.stage1.models import families as arch_families
from tests.stage1._arch_families_helpers import (
    _forbid_tensor_item,
    _make_inputs,
    _small_model_kwargs,
)


@pytest.mark.parametrize(
    "arch",
    [
        arch_families.ARCH_DELTANET_CONFORMER,
        arch_families.ARCH_UNET_BIGLA,
    ],
)
def test_maskgit_self_cond_grounding_and_compile(arch: str) -> None:
    zeros_in = {
        "audio": torch.zeros(1, 32, constants.CNN_FRAMES_OUT, 16),
        "bpm": torch.tensor([[140.0]]),
        "difficulty": torch.tensor([[6.0]]),
        "beat_mask": torch.ones(1, 32, dtype=torch.bool),
    }
    extra_kw: dict[str, object] = (
        {
            "d_sub24": 8,
            "d_sub6": 12,
            "d_beat": 16,
            "n_heads": 2,
            "n_layers": 2,
            "conformer_interval": 2,
            "gla_chunk_size": 4,
        }
        if arch == arch_families.ARCH_UNET_BIGLA
        else {
            "d_model": 16,
            "n_heads": 2,
            "n_layers": 2,
            "conformer_interval": 2,
            "gla_chunk_size": 4,
        }
    )
    m = arch_families.build_arch_model(
        arch,
        **_small_model_kwargs(
            arch,
            **extra_kw,
            drop_path_rate=0.0,
            self_cond_prob=1.0,
            self_cond_dropout=0.0,
            self_cond_mask_top_ratio=0.35,
        ),
    )
    cfg = m.model_config()
    assert cfg["self_cond_mask_top_ratio"] == 0.35
    rebuilt = arch_families.build_arch_model(**cfg)  # type: ignore[arg-type]
    rebuilt.load_state_dict(m.state_dict(), strict=True)

    with torch.no_grad():
        assert m.draft_proj is not None
        m.draft_proj.weight.normal_(0.0, 0.25)
        head_bias = (
            m.beat_resid_head.bias
            if hasattr(m, "beat_resid_head")
            else m.onset_head.bias  # type: ignore[attr-defined]
        )
        head_bias.fill_(-3.5)
    m.eval()
    with torch.no_grad():
        zp1, _ = m._forward_with_draft(zeros_in, None)  # type: ignore[attr-defined]
        zp2, _ = m.forward_with_aux(zeros_in)
    assert float((zp2 - zp1).abs().max().item()) < 1e-6
    assert int((torch.sigmoid(zp2) > 0.5).sum().item()) == 0

    inp = _make_inputs(batch_size=1, n_beats=8, feature_dim=16)
    try:
        with mock.patch.object(
            torch.Tensor,
            "item",
            new=_forbid_tensor_item,
        ):
            compiled_eval = torch.compile(
                m.forward_with_aux, backend="eager", fullgraph=True
            )
            with torch.no_grad():
                eval_out, _ = compiled_eval(inp)
            assert tuple(eval_out.shape) == (1, 8, constants.N_SLOTS)

            m.train()
            compiled_train = torch.compile(
                m.forward_with_aux, backend="eager", fullgraph=True
            )
            with torch.no_grad():
                d_logits, _ = compiled_train(inp)
            d_probs, _ = (
                arch_families._BaseStage1PlacementModel.build_self_cond_draft_probs(
                    d_logits,
                    inp,
                    dropout_p=0.0,
                    mask_top_ratio=0.35,
                )
            )
            train_out, _ = compiled_train(inp, draft_probs=d_probs)
            m.zero_grad(set_to_none=True)
            train_out.square().mean().backward()
        assert all(
            torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None
        )
    finally:
        torch._dynamo.reset()
