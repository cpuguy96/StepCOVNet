"""Tests for UNet-DeltaNet contract, self-conditioning, fullgraph compile, and transition head."""

from __future__ import annotations

import unittest
from unittest import mock

import pytest
import torch

from stepcovnet.itgpt import arch_families, constants
from tests.itgpt._arch_families_helpers import (
    _forbid_tensor_item,
    _make_inputs,
    _small_model_kwargs,
)


class ArchFamiliesUnetDeltanetTest(unittest.TestCase):
    """Tests for UNet-DeltaNet grounding, bf16, and torch.compile."""

    def test_unet_deltanet_full_contract_grounding_bf16_and_compile(self) -> None:
        default_m = arch_families.Stage1HybridUNetDeltaNet()
        self.assertEqual(default_m.d_sub24, 192)
        self.assertEqual(default_m.d_sub6, 256)
        self.assertEqual(default_m.conformer_interval, 3)
        self.assertEqual(default_m.gla_chunk_size, 32)
        keys_def = list(default_m.state_dict().keys())
        self.assertTrue(any(".delta_fwd." in k for k in keys_def))
        self.assertTrue(any(".delta_bwd." in k for k in keys_def))

        m = arch_families.build_arch_model(
            arch_families.ARCH_UNET_DELTANET,
            **_small_model_kwargs(
                arch_families.ARCH_UNET_DELTANET,
                d_sub24=8,
                d_sub6=12,
                d_beat=16,
                n_heads=2,
                n_layers=2,
                conformer_interval=2,
                gla_chunk_size=16,
                drop_path_rate=0.0,
                beat_aux_head=True,
                hold_event_head=True,
                use_audio_context=True,
                self_cond_prob=1.0,
                self_cond_dropout=0.0,
                self_cond_mask_top_ratio=0.35,
                beat_vocab_size=126,
                beat_cardinality_head=True,
                beat_transition_head=True,
            ),
        )
        cfg = m.model_config()
        self.assertEqual(cfg["arch"], arch_families.ARCH_UNET_DELTANET)
        self.assertEqual(cfg["gla_chunk_size"], 16)
        self.assertEqual(cfg["beat_vocab_size"], 126)
        self.assertTrue(cfg["beat_cardinality_head"])
        self.assertTrue(cfg["beat_transition_head"])
        rebuilt = arch_families.build_arch_model(**cfg)  # type: ignore[arg-type]
        rebuilt.load_state_dict(m.state_dict(), strict=True)

        patterns = torch.zeros((127, constants.N_SLOTS))
        patterns[1, 0] = 1.0
        m.set_beat_vocab_patterns(patterns)

        # Post-training zeros grounding (zeros_n_pred == 0 and beat_transition_logits == 0.0).
        zeros_in = {
            "audio": torch.zeros(1, 32, constants.CNN_FRAMES_OUT, 16),
            "bpm": torch.tensor([[140.0]]),
            "difficulty": torch.tensor([[6.0]]),
            "beat_mask": torch.ones(1, 32, dtype=torch.bool),
        }
        with torch.no_grad():
            assert m.draft_proj is not None and m.trans_head is not None
            m.draft_proj.weight.normal_(0.0, 0.25)
            m.trans_head.weight.normal_(0.0, 0.5)
            m.beat_resid_head.bias.fill_(-3.5)
            m.eval()
            zp1, _ = m._forward_with_draft(zeros_in, None)
            zp2, z_aux = m.forward_with_aux(zeros_in)
            assert z_aux is not None
            self.assertLess(float((zp2 - zp1).abs().max().item()), 1e-6)
            self.assertEqual(int((torch.sigmoid(zp2) > 0.5).sum().item()), 0)
            self.assertEqual(
                float(z_aux["beat_transition_logits"].abs().max().item()), 0.0
            )

        # Tail-padding invariance (< 5e-5).
        torch.manual_seed(37)
        real_audio = torch.randn(1, 30, constants.CNN_FRAMES_OUT, 16)
        m48 = torch.zeros(1, 48, dtype=torch.bool)
        m48[:, :30] = True
        m96 = torch.zeros(1, 96, dtype=torch.bool)
        m96[:, :30] = True
        with torch.no_grad():
            l48, _ = m.forward_with_aux(
                {
                    "audio": torch.cat(
                        [
                            real_audio,
                            torch.randn(1, 18, constants.CNN_FRAMES_OUT, 16) * 20.0,
                        ],
                        dim=1,
                    ),
                    "bpm": torch.tensor([[145.0]]),
                    "difficulty": torch.tensor([[7.0]]),
                    "beat_mask": m48,
                }
            )
            l96, _ = m.forward_with_aux(
                {
                    "audio": torch.cat(
                        [
                            real_audio,
                            torch.randn(1, 66, constants.CNN_FRAMES_OUT, 16) * 35.0,
                        ],
                        dim=1,
                    ),
                    "bpm": torch.tensor([[145.0]]),
                    "difficulty": torch.tensor([[7.0]]),
                    "beat_mask": m96,
                }
            )
        self.assertLessEqual(
            float((l48[:, :30] - l96[:, :30]).abs().max().item()), 5e-5
        )

        # bf16 autocast stability + fullgraph torch.compile fwd/bwd.
        inp = _make_inputs(batch_size=2, n_beats=48, feature_dim=16)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            bf16_logits, _ = m.forward_with_aux(inp)
            bf16_loss = bf16_logits.square().mean()
        self.assertTrue(torch.isfinite(bf16_loss))
        bf16_loss.backward()
        self.assertTrue(
            all(
                torch.isfinite(p.grad).all()
                for p in m.parameters()
                if p.grad is not None
            )
        )
        m.zero_grad(set_to_none=True)

        inp_comp = _make_inputs(batch_size=1, n_beats=32, feature_dim=16)
        try:
            compiled_eval = torch.compile(
                m.forward_with_aux, backend="eager", fullgraph=True
            )
            with torch.no_grad():
                ev_logits, _ = compiled_eval(inp_comp)
            self.assertEqual(tuple(ev_logits.shape), (1, 32, constants.N_SLOTS))

            m.train()
            compiled_train = torch.compile(
                m.forward_with_aux, backend="eager", fullgraph=True
            )
            with torch.no_grad():
                d_logits, _ = compiled_train(inp_comp)
            d_probs, _ = m.build_self_cond_draft_probs(
                d_logits, inp_comp, dropout_p=0.0, mask_top_ratio=0.35
            )
            tr_logits, _ = compiled_train(inp_comp, draft_probs=d_probs)
            tr_logits.square().mean().backward()
            self.assertTrue(
                all(
                    torch.isfinite(p.grad).all()
                    for p in m.parameters()
                    if p.grad is not None
                )
            )
        finally:
            torch._dynamo.reset()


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


@pytest.mark.parametrize(
    "arch",
    [
        arch_families.ARCH_BIGLA_CONFORMER,
        arch_families.ARCH_UNET_BIGLA,
    ],
)
def test_bigla_packed_fullgraph_compile(arch: str) -> None:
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
    model = arch_families.build_arch_model(
        arch,
        **_small_model_kwargs(
            arch,
            drop_path_rate=0.0,
            **extra_kw,
        ),
    )
    keys = list(model.state_dict().keys())
    assert any(".gla_fwd." in k for k in keys)
    assert any(".gla_bwd." in k for k in keys)

    inp = _make_inputs(batch_size=1, n_beats=8, feature_dim=16)
    try:
        model.train()
        compiled_train = torch.compile(
            model.forward_with_aux, backend="eager", fullgraph=True
        )
        out_train, _ = compiled_train(inp)
        assert tuple(out_train.shape) == (1, 8, constants.N_SLOTS)
        model.zero_grad(set_to_none=True)
        out_train.square().mean().backward()
        assert all(
            torch.isfinite(p.grad).all()
            for p in model.parameters()
            if p.grad is not None
        )
    finally:
        torch._dynamo.reset()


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


if __name__ == "__main__":
    unittest.main()
