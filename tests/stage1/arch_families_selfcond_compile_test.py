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
        arch_families.ARCH_ITGPT_V2,
        arch_families.ARCH_BIGLA_CONFORMER,
        arch_families.ARCH_UNET_BIGLA,
    ],
)
def test_self_conditioning_zero_params_grounding_and_grad_flow(arch: str) -> None:
    torch.manual_seed(0)
    zeros_in = {
        "audio": torch.zeros(1, 32, constants.CNN_FRAMES_OUT, 16),
        "bpm": torch.tensor([[140.0]]),
        "difficulty": torch.tensor([[6.0]]),
        "beat_mask": torch.ones(1, 32, dtype=torch.bool),
    }
    if arch == arch_families.ARCH_ITGPT_V2:
        extra_kw: dict[str, object] = {"d_model": 16, "n_heads": 2}
    elif arch == arch_families.ARCH_UNET_BIGLA:
        extra_kw = {
            "d_sub24": 8,
            "d_sub6": 12,
            "d_beat": 16,
            "n_heads": 2,
            "n_layers": 2,
            "conformer_interval": 2,
            "gla_chunk_size": 4,
        }
    else:
        extra_kw = {
            "d_model": 16,
            "n_heads": 2,
            "n_layers": 2,
            "conformer_interval": 2,
            "gla_chunk_size": 4,
        }
    # 1. self_cond_prob=0.0 registers zero extra draft_proj parameters.
    m_off = arch_families.build_arch_model(
        arch,
        **_small_model_kwargs(arch, drop_path_rate=0.0, **extra_kw),
    )
    assert m_off.draft_proj is None
    assert "draft_proj.weight" not in m_off.state_dict()
    if arch != arch_families.ARCH_UNET_BIGLA:
        assert "self_cond_prob" not in m_off.model_config()

    # 2. self_cond_prob=1.0 preserves exact 0.0 logits on zeros audio
    #    across Pass 1 and Pass 2, plus padding invariance.
    m_on = arch_families.build_arch_model(
        arch,
        **_small_model_kwargs(
            arch,
            drop_path_rate=0.0,
            use_audio_context=True,
            use_song_progress=False,
            self_cond_prob=1.0,
            self_cond_dropout=0.15,
            **extra_kw,
        ),
    )
    assert m_on.draft_proj is not None
    assert m_on.draft_proj.in_features == constants.N_SLOTS + 2
    assert "draft_proj.weight" in m_on.state_dict()
    assert m_on.model_config()["self_cond_prob"] == 1.0

    m_on.eval()
    with torch.no_grad():
        z_pass1, _ = m_on._forward_with_draft(zeros_in, None)  # type: ignore[attr-defined]
        z_pass2, _ = m_on.forward_with_aux(zeros_in)
    assert torch.isfinite(z_pass1).all()
    assert (z_pass2 - z_pass1).abs().max().item() < 1e-6

    m_on.train()
    with torch.no_grad():
        z_train, _ = m_on.forward_with_aux(zeros_in, draft_probs=torch.sigmoid(z_pass1))
    assert (z_train - z_pass1).abs().max().item() < 1e-6
    if arch in (
        arch_families.ARCH_BIGLA_CONFORMER,
        arch_families.ARCH_UNET_BIGLA,
    ):
        assert float(z_pass1.abs().max().item()) < 1e-6
        assert float(z_pass2.abs().max().item()) < 1e-6
        assert float(z_train.abs().max().item()) < 1e-6

    # torch.compile(..., fullgraph=True) succeeds in both eval and train.
    comp_zeros = {
        k: v[:, :8] if v.ndim >= 2 and v.shape[1] == 32 else v
        for k, v in zeros_in.items()
    }
    m_on.eval()
    try:
        compiled_eval = torch.compile(
            m_on.forward_with_aux, backend="eager", fullgraph=True
        )
        with torch.no_grad():
            c_eval, _ = compiled_eval(comp_zeros)
        assert tuple(c_eval.shape) == (1, 8, constants.N_SLOTS)

        # Padding invariance in eval 2-pass mode.
        m_on.eval()
        real_in = _make_inputs(batch_size=1, n_beats=48, feature_dim=16)
        bm = torch.zeros(1, 48, dtype=torch.bool)
        bm[:, :24] = True
        real_in["beat_mask"] = bm
        corrupt_in = {k: v.clone() for k, v in real_in.items()}
        corrupt_in["audio"][:, 24:] = 80.0
        with torch.no_grad():
            out_clean, _ = m_on.forward_with_aux(real_in)
            out_corrupt, _ = m_on.forward_with_aux(corrupt_in)
        assert (
            float((out_clean[:, :24] - out_corrupt[:, :24]).abs().max().item()) <= 1e-5
        )

        # Fresh model with N(0, 0.2) draft_proj weights must still predict 0 on zeros_in.
        with torch.no_grad():
            orig_draft_w = m_on.draft_proj.weight.detach().clone()
            m_on.draft_proj.weight.normal_(0.0, 0.2)
            m_on.eval()
            z_rand_1, _ = m_on._forward_with_draft(zeros_in, None)  # type: ignore[attr-defined]
            z_rand_2, _ = m_on.forward_with_aux(zeros_in)
            assert float((z_rand_2 - z_rand_1).abs().max().item()) < 1e-6
            if arch in (
                arch_families.ARCH_BIGLA_CONFORMER,
                arch_families.ARCH_UNET_BIGLA,
            ):
                assert int((torch.sigmoid(z_rand_2) > 0.5).sum().item()) == 0
            m_on.draft_proj.weight.copy_(orig_draft_w)

        # 3. 2-step gradient flow into draft_proj (explicit train Pass 2)
        #    with zero Tensor.item() calls and post-training zeros gate.
        before = m_on.draft_proj.weight.detach().clone()
        opt = torch.optim.AdamW(m_on.parameters(), lr=1e-2)
        m_on.train()
        train_in = _make_inputs(batch_size=1, n_beats=8, feature_dim=16)
        targets = torch.zeros(1, 8, constants.N_SLOTS)
        compiled_train = torch.compile(
            m_on.forward_with_aux, backend="eager", fullgraph=True
        )
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            with mock.patch.object(
                torch.Tensor,
                "item",
                new=_forbid_tensor_item,
            ):
                with torch.no_grad():
                    logits_d1, _ = compiled_train(train_in)
                p_d1 = torch.sigmoid(logits_d1).detach()
                logits, _ = compiled_train(train_in, draft_probs=p_d1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
            loss.backward()
            assert all(
                torch.isfinite(p.grad).all()
                for p in m_on.parameters()
                if p.grad is not None
            )
            opt.step()
        assert float((m_on.draft_proj.weight - before).abs().max().item()) > 1e-6
    finally:
        torch._dynamo.reset()

    # Post-training zeros grounding: even with N(0, 0.2) draft_proj weights,
    # audio_nonzero gate ensures Pass 2 == Pass 1 and zeros_n_pred == 0.
    with torch.no_grad():
        m_on.draft_proj.weight.normal_(0.0, 0.2)
        m_on.eval()
        zp1, _ = m_on._forward_with_draft(zeros_in, None)  # type: ignore[attr-defined]
        zp2, _ = m_on.forward_with_aux(zeros_in)
        assert float((zp2 - zp1).abs().max().item()) < 1e-6
        # With a trained negative output prior, Pass 2 preserves zeros_n_pred == 0.
        head_bias = (
            m_on.beat_resid_head.bias
            if hasattr(m_on, "beat_resid_head")
            else m_on.onset_head.bias  # type: ignore[attr-defined]
        )
        head_bias.fill_(-5.0)
        zp1_neg, _ = m_on._forward_with_draft(zeros_in, None)  # type: ignore[attr-defined]
        zp2_neg, _ = m_on.forward_with_aux(zeros_in)
        assert float((zp2_neg - zp1_neg).abs().max().item()) < 1e-6
        assert int((torch.sigmoid(zp1_neg) > 0.5).sum().item()) == 0
        assert int((torch.sigmoid(zp2_neg) > 0.5).sum().item()) == 0
