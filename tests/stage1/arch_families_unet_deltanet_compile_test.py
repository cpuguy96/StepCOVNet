from __future__ import annotations

import unittest

import pytest
import torch

from stepcovnet.stage1 import constants
from stepcovnet.stage1.models import families as arch_families
from tests.stage1._arch_families_helpers import (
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
