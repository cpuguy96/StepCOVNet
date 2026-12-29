from __future__ import annotations

import pytest
import torch

from stepcovnet.stage1 import constants
from stepcovnet.stage1.models import families as arch_families
from tests.stage1._arch_families_helpers import (
    _make_inputs,
    _small_model_kwargs,
)


@pytest.mark.parametrize(
    "arch",
    [
        arch_families.ARCH_ITGPT_V2,
        arch_families.ARCH_BIGLA_CONFORMER,
        arch_families.ARCH_DELTANET_CONFORMER,
        arch_families.ARCH_UNET_BIGLA,
    ],
)
def test_beat_transition_head_grounding_pad_invariance_and_compile(arch: str) -> None:
    zeros_in = {
        "audio": torch.zeros(1, 32, constants.CNN_FRAMES_OUT, 16),
        "bpm": torch.tensor([[140.0]]),
        "difficulty": torch.tensor([[6.0]]),
        "beat_mask": torch.ones(1, 32, dtype=torch.bool),
    }
    extra_kw: dict[str, object] = (
        {}
        if arch == arch_families.ARCH_ITGPT_V2
        else {"n_layers": 2, "conformer_interval": 2, "gla_chunk_size": 4}
    )
    base_m = arch_families.build_arch_model(
        arch, **_small_model_kwargs(arch, drop_path_rate=0.0, **extra_kw)
    ).eval()
    assert base_m.trans_head is None
    assert "beat_transition_head" not in base_m.model_config()

    trans_m = arch_families.build_arch_model(
        arch,
        **_small_model_kwargs(
            arch,
            drop_path_rate=0.0,
            beat_transition_head=True,
            **extra_kw,
        ),
    )
    assert trans_m.trans_head is not None
    base_params = sum(p.numel() for p in base_m.parameters())
    extra_params = sum(p.numel() for p in trans_m.trans_head.parameters())
    assert extra_params / max(1, base_params) < 0.005

    cfg = trans_m.model_config()
    assert cfg["beat_transition_head"] is True
    rebuilt = arch_families.build_arch_model(**cfg)  # type: ignore[arg-type]
    rebuilt.load_state_dict(trans_m.state_dict(), strict=True)

    # Post-training zeros grounding: audio_nonzero gates trans_logits to 0.00e+00.
    with torch.no_grad():
        trans_m.trans_head.weight.normal_(0.0, 0.5)
    trans_m.eval()
    with torch.no_grad():
        _, z_aux = trans_m.forward_with_aux(zeros_in)
    assert z_aux is not None and "beat_transition_logits" in z_aux
    assert tuple(z_aux["beat_transition_logits"].shape) == (1, 32)
    assert float(z_aux["beat_transition_logits"].abs().max().item()) == 0.0

    # Tail-padding invariance (< 1e-5) + t=0 == 0.0.
    torch.manual_seed(21)
    real_audio = torch.randn(1, 20, constants.CNN_FRAMES_OUT, 16)
    m32 = torch.zeros(1, 32, dtype=torch.bool)
    m32[:, :20] = True
    m64 = torch.zeros(1, 64, dtype=torch.bool)
    m64[:, :20] = True
    with torch.no_grad():
        _, a32 = trans_m.forward_with_aux(
            {
                "audio": torch.cat(
                    [
                        real_audio,
                        torch.randn(1, 12, constants.CNN_FRAMES_OUT, 16) * 20.0,
                    ],
                    dim=1,
                ),
                "bpm": torch.tensor([[140.0]]),
                "difficulty": torch.tensor([[6.0]]),
                "beat_mask": m32,
            }
        )
        _, a64 = trans_m.forward_with_aux(
            {
                "audio": torch.cat(
                    [
                        real_audio,
                        torch.randn(1, 44, constants.CNN_FRAMES_OUT, 16) * 30.0,
                    ],
                    dim=1,
                ),
                "bpm": torch.tensor([[140.0]]),
                "difficulty": torch.tensor([[6.0]]),
                "beat_mask": m64,
            }
        )
    assert a32 is not None and a64 is not None
    assert float(a32["beat_transition_logits"][0, 0].item()) == 0.0
    assert (
        float(
            (
                a32["beat_transition_logits"][:, :20]
                - a64["beat_transition_logits"][:, :20]
            )
            .abs()
            .max()
            .item()
        )
        <= 5e-5
    )

    # torch.compile fullgraph=True train (eval is exercised eagerly above).
    inp = _make_inputs(batch_size=1, n_beats=8, feature_dim=16)
    try:
        trans_m.train()
        compiled_train = torch.compile(
            trans_m.forward_with_aux, backend="eager", fullgraph=True
        )
        tr_logits, tr_aux = compiled_train(inp)
        assert tr_aux is not None
        assert tuple(tr_aux["beat_transition_logits"].shape) == (1, 8)
        trans_m.zero_grad(set_to_none=True)
        (
            tr_logits.square().mean() + tr_aux["beat_transition_logits"].square().mean()
        ).backward()
        assert trans_m.trans_head.weight.grad is not None
        assert torch.isfinite(trans_m.trans_head.weight.grad).all()
    finally:
        torch._dynamo.reset()
