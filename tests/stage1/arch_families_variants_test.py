from __future__ import annotations

import unittest
from unittest import mock

import torch

from stepcovnet import runtime
from stepcovnet.stage1 import constants, losses
from stepcovnet.stage1.models import families as arch_families
from tests.stage1._arch_families_helpers import (
    _make_inputs,
    _small_model_kwargs,
)


class ArchFamiliesVariantsTest(unittest.TestCase):
    """Tests for BiGLA, DeltaNet Conformer, MaskGIT, and beat cardinality heads."""

    def test_subbeat_skip_multiscale_and_film_grad_flow(self) -> None:
        inp = _make_inputs(batch_size=2, n_beats=32, feature_dim=16)
        for arch in (
            arch_families.ARCH_ITGPT_V2,
            arch_families.ARCH_CONFORMER,
            arch_families.ARCH_BIGLA_CONFORMER,
        ):
            with self.subTest(arch=arch):
                model = arch_families.build_arch_model(
                    arch,
                    **_small_model_kwargs(
                        arch,
                        d_skip=16,
                        drop_path_rate=0.0,
                        subbeat_skip_multiscale=True,
                        subbeat_skip_film=True,
                    ),
                )
                cfg = model.model_config()
                self.assertEqual(cfg["d_skip"], 16)
                self.assertTrue(cfg["subbeat_skip_multiscale"])
                self.assertTrue(cfg["subbeat_skip_film"])

                skip = model.subbeat_skip  # type: ignore[attr-defined]
                assert skip is not None
                assert skip.dw_conv_d2 is not None
                assert skip.skip_film is not None
                dw2_before = skip.dw_conv_d2.weight.detach().clone()
                film_before = skip.skip_film.proj.weight.detach().clone()

                opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
                model.train()
                # Step 1 un-zeroes skip_head so step 2 propagates nonzero grads
                # through dw_conv_d2 and zero-init skip_film.
                for _ in range(2):
                    opt.zero_grad(set_to_none=True)
                    logits, _ = model.forward_with_aux(inp)
                    loss = logits.square().mean()
                    loss.backward()
                    opt.step()

                self.assertGreater(
                    float((skip.dw_conv_d2.weight - dw2_before).abs().max()), 1e-6
                )
                self.assertGreater(
                    float((skip.skip_film.proj.weight - film_before).abs().max()), 1e-6
                )

    def test_itgpt_v2_chunk_phase_aug_skipped_on_tpu(self) -> None:
        model = arch_families.build_arch_model(
            arch_families.ARCH_ITGPT_V2,
            **_small_model_kwargs(
                arch_families.ARCH_ITGPT_V2,
                chunk_phase_aug_max_shift=15,
                drop_path_rate=0.0,
            ),
        )
        model.train()
        inp = _make_inputs(batch_size=1, n_beats=64, feature_dim=16)
        with (
            mock.patch.object(
                runtime, "is_tpu_device", return_value=True, autospec=True
            ) as spy_tpu,
            mock.patch.object(
                torch,
                "randint",
                side_effect=AssertionError("torch.randint/.item() must not run on TPU"),
                autospec=True,
            ),
        ):
            logits, _ = model.forward_with_aux(inp)
        self.assertGreaterEqual(spy_tpu.call_count, 1)
        self.assertEqual(tuple(logits.shape), (1, 64, constants.N_SLOTS))
        self.assertTrue(torch.isfinite(logits).all())
        logits.square().mean().backward()

    def test_bigla_gla_chunk_size_optional_model_config(self) -> None:
        m_default = arch_families.build_arch_model(
            arch_families.ARCH_BIGLA_CONFORMER,
            **_small_model_kwargs(
                arch_families.ARCH_BIGLA_CONFORMER, gla_chunk_size=16
            ),
        )
        self.assertNotIn("gla_chunk_size", m_default.model_config())
        m_custom = arch_families.build_arch_model(
            arch_families.ARCH_BIGLA_CONFORMER,
            **_small_model_kwargs(
                arch_families.ARCH_BIGLA_CONFORMER, gla_chunk_size=32
            ),
        )
        self.assertEqual(m_custom.model_config().get("gla_chunk_size"), 32)

    def test_unet_bigla_interior_roll_equivariance_and_mask_invariance(self) -> None:
        torch.manual_seed(29)
        clip = torch.randn(1, 24, constants.CNN_FRAMES_OUT, 16)
        a_shift0 = torch.zeros(1, 48, constants.CNN_FRAMES_OUT, 16)
        a_shift3 = torch.zeros(1, 48, constants.CNN_FRAMES_OUT, 16)
        a_shift0[:, 4:28] = clip
        a_shift3[:, 7:31] = clip
        bm0 = torch.zeros(1, 48, dtype=torch.bool)
        bm0[:, 4:28] = True
        bm3 = torch.zeros(1, 48, dtype=torch.bool)
        bm3[:, 7:31] = True

        m = arch_families.build_arch_model(
            arch_families.ARCH_UNET_BIGLA,
            **_small_model_kwargs(
                arch_families.ARCH_UNET_BIGLA,
                use_audio_context=False,
                use_song_progress=False,
                drop_path_rate=0.0,
            ),
        ).eval()
        with torch.no_grad():
            o0 = m.forward_logits(
                {
                    "audio": a_shift0,
                    "bpm": torch.tensor([[150.0]]),
                    "difficulty": torch.tensor([[5.0]]),
                    "beat_mask": bm0,
                }
            )
            o3 = m.forward_logits(
                {
                    "audio": a_shift3,
                    "bpm": torch.tensor([[150.0]]),
                    "difficulty": torch.tensor([[5.0]]),
                    "beat_mask": bm3,
                }
            )
        shift_diff = float((o0[:, 4:28] - o3[:, 7:31]).abs().max().item())
        self.assertLessEqual(shift_diff, 1e-5)

        # Padding invariance with corrupted tail and self_cond active.
        m_sc = arch_families.build_arch_model(
            arch_families.ARCH_UNET_BIGLA,
            **_small_model_kwargs(
                arch_families.ARCH_UNET_BIGLA,
                use_audio_context=True,
                use_song_progress=True,
                drop_path_rate=0.0,
                self_cond_prob=0.5,
                self_cond_dropout=0.15,
            ),
        ).eval()
        real_audio = torch.randn(1, 20, constants.CNN_FRAMES_OUT, 16)
        pad_clean = torch.zeros(1, 40, constants.CNN_FRAMES_OUT, 16)
        pad_corrupt = torch.randn(1, 40, constants.CNN_FRAMES_OUT, 16) * 80.0
        bm_pad = torch.zeros(1, 60, dtype=torch.bool)
        bm_pad[:, :20] = True
        with torch.no_grad():
            p_clean = m_sc.forward_logits(
                {
                    "audio": torch.cat([real_audio, pad_clean], dim=1),
                    "bpm": torch.tensor([[145.0]]),
                    "difficulty": torch.tensor([[9.0]]),
                    "beat_mask": bm_pad,
                }
            )
            p_corrupt = m_sc.forward_logits(
                {
                    "audio": torch.cat([real_audio, pad_corrupt], dim=1),
                    "bpm": torch.tensor([[145.0]]),
                    "difficulty": torch.tensor([[9.0]]),
                    "beat_mask": bm_pad,
                }
            )
        self.assertLessEqual(
            float((p_clean[:, :20] - p_corrupt[:, :20]).abs().max().item()), 1e-5
        )

    def test_beat_vocab_and_cardinality_heads_compat_and_grounding(self) -> None:
        zeros_in = {
            "audio": torch.zeros(1, 32, constants.CNN_FRAMES_OUT, 16),
            "bpm": torch.tensor([[140.0]]),
            "difficulty": torch.tensor([[6.0]]),
            "beat_mask": torch.ones(1, 32, dtype=torch.bool),
        }
        for arch in (
            arch_families.ARCH_ITGPT_V2,
            arch_families.ARCH_BIGLA_CONFORMER,
            arch_families.ARCH_UNET_BIGLA,
        ):
            with self.subTest(arch=arch):
                base_m = arch_families.build_arch_model(
                    arch, **_small_model_kwargs(arch, drop_path_rate=0.0)
                ).eval()
                self.assertIsNone(base_m.vocab_head)
                self.assertIsNone(base_m.card_head)
                self.assertIsNone(base_m.beat_vocab_patterns)
                self.assertNotIn("beat_vocab_size", base_m.model_config())
                self.assertNotIn("beat_cardinality_head", base_m.model_config())

                torch.manual_seed(0)
                base_m = arch_families.build_arch_model(
                    arch, **_small_model_kwargs(arch, drop_path_rate=0.0)
                ).eval()
                torch.manual_seed(0)
                vocab_m = arch_families.build_arch_model(
                    arch,
                    **_small_model_kwargs(
                        arch,
                        drop_path_rate=0.0,
                        beat_vocab_size=126,
                    ),
                ).eval()
                self.assertIsNotNone(vocab_m.vocab_head)
                self.assertIsNotNone(vocab_m.card_head)
                self.assertIsNotNone(vocab_m.beat_vocab_patterns)
                assert vocab_m.vocab_head is not None
                assert vocab_m.card_head is not None
                assert vocab_m.beat_vocab_patterns is not None
                self.assertEqual(vocab_m.vocab_head.out_features, 128)
                self.assertIsNone(vocab_m.vocab_head.bias)
                self.assertEqual(vocab_m.card_head.out_features, 6)
                self.assertIsNone(vocab_m.card_head.bias)
                self.assertEqual(tuple(vocab_m.beat_vocab_patterns.shape), (127, 48))
                self.assertEqual(vocab_m.model_config()["beat_vocab_size"], 126)
                self.assertTrue(vocab_m.model_config()["beat_cardinality_head"])

                # Populate pattern buffer and verify roundtrip + purely auxiliary logits.
                patterns = torch.zeros(127, constants.N_SLOTS)
                patterns[1, 0] = 1.0
                patterns[2, 24] = 1.0
                vocab_m.set_beat_vocab_patterns(patterns)
                rebuilt = arch_families.build_arch_model(
                    **vocab_m.model_config()  # type: ignore[arg-type]
                )
                rebuilt.load_state_dict(vocab_m.state_dict(), strict=True)
                assert rebuilt.beat_vocab_patterns is not None
                torch.testing.assert_close(rebuilt.beat_vocab_patterns, patterns)

                inp = _make_inputs(batch_size=1, n_beats=32, feature_dim=16)
                # Copy shared weights from base_m so slot logits parity is exact.
                vocab_m.load_state_dict(base_m.state_dict(), strict=False)
                with torch.no_grad():
                    base_logits, _ = base_m.forward_with_aux(inp)
                    voc_logits, voc_aux = vocab_m.forward_with_aux(inp)
                assert voc_aux is not None
                self.assertEqual(
                    tuple(voc_aux["beat_vocab_logits"].shape), (1, 32, 128)
                )
                self.assertEqual(tuple(voc_aux["beat_card_logits"].shape), (1, 32, 6))
                torch.testing.assert_close(
                    voc_logits, base_logits, atol=1e-6, rtol=1e-6
                )

                # Decode blend preserves exact zero delta on zeros_in.
                with torch.no_grad():
                    z_logits, z_aux = vocab_m.forward_with_aux(zeros_in)
                    assert z_aux is not None
                    blended_z = losses.apply_beat_vocab_decode_blend(
                        z_logits,
                        z_aux["beat_vocab_logits"],
                        patterns,
                        zeros_in["audio"],
                        blend_weight=0.5,
                    )
                torch.testing.assert_close(blended_z, z_logits, atol=1e-6, rtol=1e-6)
                if arch in (
                    arch_families.ARCH_BIGLA_CONFORMER,
                    arch_families.ARCH_UNET_BIGLA,
                ):
                    self.assertEqual(
                        int((torch.sigmoid(blended_z) > 0.5).sum().item()), 0
                    )

    def test_bigla_block_packed_bidirectional_parity(
        self,
    ) -> None:
        import copy

        torch.manual_seed(73)
        block_pack = arch_families._AdaLNZeroBiGLABlock(
            d_model=32,
            n_heads=2,
            cond_dim=16,
            chunk_size=16,
            dropout=0.0,
            drop_path=0.0,
        )
        block_ref = copy.deepcopy(block_pack)
        x_p = torch.randn(2, 48, 32, requires_grad=True)
        x_r = x_p.detach().clone().requires_grad_(True)
        cond = torch.randn(2, 16)
        vm = torch.ones((2, 48), dtype=torch.bool)
        vm[1, 35:] = False
        am = torch.ones((2, 48, 48), dtype=torch.bool)

        with torch.no_grad():
            y_pack = block_pack(x_p, cond, valid_mask=vm, attn_mask=am)
            vm_f = vm.to(dtype=x_r.dtype).unsqueeze(-1)
            s1, b1, g1, s2, b2, g2, s3, b3, g3 = (
                block_ref.ada_proj(cond.to(x_r.dtype)).unsqueeze(1).chunk(9, dim=-1)
            )
            h1 = (block_ref.norm_gla(x_r) * (1.0 + s1) + b1) * vm_f
            fwd_ref = block_ref.gla_fwd(h1, valid_mask=vm)
            bwd_ref = torch.flip(
                block_ref.gla_bwd(
                    torch.flip(h1, dims=[1]), valid_mask=torch.flip(vm, dims=[1])
                ),
                dims=[1],
            )
            xr_mid = (x_r + g1 * (0.5 * (fwd_ref + bwd_ref) * vm_f)) * vm_f
            h2 = (block_ref.norm_conv(xr_mid) * (1.0 + s2) + b2) * vm_f
            xr_conv = (xr_mid + g2 * block_ref.conv(h2, vm_f)) * vm_f
            h3 = (block_ref.norm_ff(xr_conv) * (1.0 + s3) + b3) * vm_f
            xr_ff = (xr_conv + g3 * (block_ref.ffn(h3) * vm_f)) * vm_f
            y_ref = block_ref.final_norm(xr_ff) * vm_f
        self.assertLess(float((y_pack - y_ref).abs().max().item()), 1e-5)

        y_pack = block_pack(x_p, cond, valid_mask=vm, attn_mask=am)
        y_pack.square().mean().backward()
        vm_f = vm.to(dtype=x_r.dtype).unsqueeze(-1)
        s1, b1, g1, s2, b2, g2, s3, b3, g3 = (
            block_ref.ada_proj(cond.to(x_r.dtype)).unsqueeze(1).chunk(9, dim=-1)
        )
        h1 = (block_ref.norm_gla(x_r) * (1.0 + s1) + b1) * vm_f
        fwd_ref = block_ref.gla_fwd(h1, valid_mask=vm)
        bwd_ref = torch.flip(
            block_ref.gla_bwd(
                torch.flip(h1, dims=[1]), valid_mask=torch.flip(vm, dims=[1])
            ),
            dims=[1],
        )
        xr_mid = (x_r + g1 * (0.5 * (fwd_ref + bwd_ref) * vm_f)) * vm_f
        h2 = (block_ref.norm_conv(xr_mid) * (1.0 + s2) + b2) * vm_f
        xr_conv = (xr_mid + g2 * block_ref.conv(h2, vm_f)) * vm_f
        h3 = (block_ref.norm_ff(xr_conv) * (1.0 + s3) + b3) * vm_f
        xr_ff = (xr_conv + g3 * (block_ref.ffn(h3) * vm_f)) * vm_f
        y_ref = block_ref.final_norm(xr_ff) * vm_f
        y_ref.square().mean().backward()
        assert x_p.grad is not None and x_r.grad is not None
        self.assertLess(float((x_p.grad - x_r.grad).abs().max().item()), 1e-5)
        for (name, pp), (_, pr) in zip(
            block_pack.named_parameters(), block_ref.named_parameters(), strict=True
        ):
            assert pp.grad is not None and pr.grad is not None
            self.assertLess(
                float((pp.grad - pr.grad).abs().max().item()),
                1e-5,
                msg=f"Gradient mismatch on {name}",
            )

    def test_deltanet_conformer_full_contract_grounding_pad_invariance_and_compile(
        self,
    ) -> None:
        default_m = arch_families.Stage1DeltaConformer()
        self.assertEqual(default_m.conformer_interval, 3)
        self.assertEqual(default_m.gla_chunk_size, 32)
        self.assertNotIn("gla_chunk_size", default_m.model_config())

        custom_m = arch_families.build_arch_model(
            arch_families.ARCH_DELTANET_CONFORMER,
            **_small_model_kwargs(
                arch_families.ARCH_DELTANET_CONFORMER,
                gla_chunk_size=16,
                beat_aux_head=True,
                hold_event_head=True,
                use_subbeat_skip=True,
                use_audio_context=True,
                self_cond_prob=0.5,
                beat_vocab_size=126,
                beat_cardinality_head=True,
            ),
        )
        cfg = custom_m.model_config()
        self.assertEqual(cfg["arch"], arch_families.ARCH_DELTANET_CONFORMER)
        self.assertEqual(cfg["gla_chunk_size"], 16)
        self.assertEqual(cfg["beat_vocab_size"], 126)
        self.assertTrue(cfg["beat_cardinality_head"])
        rebuilt = arch_families.build_arch_model(**cfg)  # type: ignore[arg-type]
        rebuilt.load_state_dict(custom_m.state_dict(), strict=True)

        patterns = torch.zeros(127, constants.N_SLOTS)
        patterns[1, 0] = 1.0
        custom_m.set_beat_vocab_patterns(patterns)
        custom_m.eval()

        zeros_in = {
            "audio": torch.zeros(1, 32, constants.CNN_FRAMES_OUT, 16),
            "bpm": torch.tensor([[140.0]]),
            "difficulty": torch.tensor([[6.0]]),
            "beat_mask": torch.ones(1, 32, dtype=torch.bool),
        }
        with torch.no_grad():
            z_logits, z_aux = custom_m.forward_with_aux(zeros_in)
            assert z_aux is not None
            z_blended = losses.apply_beat_vocab_decode_blend(
                z_logits,
                z_aux["beat_vocab_logits"],
                patterns,
                zeros_in["audio"],
                blend_weight=0.5,
                vocab_temp=0.75,
            )
        torch.testing.assert_close(z_blended, z_logits, atol=1e-6, rtol=1e-6)
        self.assertEqual(int((torch.sigmoid(z_blended) > 0.5).sum().item()), 0)

        # Tail-padding invariance (< 1e-5) with non-zero perturbed tail.
        torch.manual_seed(17)
        real_audio = torch.randn(1, 40, constants.CNN_FRAMES_OUT, 16)
        m64 = torch.zeros(1, 64, dtype=torch.bool)
        m64[:, :40] = True
        m128 = torch.zeros(1, 128, dtype=torch.bool)
        m128[:, :40] = True
        inp64 = {
            "audio": torch.cat(
                [real_audio, torch.randn(1, 24, constants.CNN_FRAMES_OUT, 16) * 15.0],
                dim=1,
            ),
            "bpm": torch.tensor([[152.0]]),
            "difficulty": torch.tensor([[9.0]]),
            "beat_mask": m64,
        }
        inp128 = {
            "audio": torch.cat(
                [real_audio, torch.randn(1, 88, constants.CNN_FRAMES_OUT, 16) * 35.0],
                dim=1,
            ),
            "bpm": torch.tensor([[152.0]]),
            "difficulty": torch.tensor([[9.0]]),
            "beat_mask": m128,
        }
        with torch.no_grad():
            l64, a64 = custom_m.forward_with_aux(inp64)
            l128, a128 = custom_m.forward_with_aux(inp128)
        self.assertLessEqual(
            float((l64[:, :40] - l128[:, :40]).abs().max().item()), 1e-5
        )
        assert a64 is not None and a128 is not None
        self.assertLessEqual(
            float(
                (a64["beat_vocab_logits"][:, :40] - a128["beat_vocab_logits"][:, :40])
                .abs()
                .max()
                .item()
            ),
            1e-5,
        )

        # Full-graph torch.compile fwd+bwd in train (eval is exercised eagerly above).
        compile_m = arch_families.build_arch_model(
            arch_families.ARCH_DELTANET_CONFORMER,
            **_small_model_kwargs(
                arch_families.ARCH_DELTANET_CONFORMER,
                d_model=16,
                n_heads=2,
                n_layers=2,
                conformer_interval=2,
                gla_chunk_size=4,
                drop_path_rate=0.0,
                beat_aux_head=True,
                hold_event_head=True,
                beat_vocab_size=126,
                beat_cardinality_head=True,
            ),
        )
        keys = list(compile_m.state_dict().keys())
        self.assertTrue(any(".delta_fwd." in k for k in keys))
        self.assertTrue(any(".delta_bwd." in k for k in keys))
        inp = _make_inputs(batch_size=1, n_beats=8, feature_dim=16)
        try:
            compile_m.train()
            compiled_train = torch.compile(
                compile_m.forward_with_aux, backend="eager", fullgraph=True
            )
            out_train, _ = compiled_train(inp)
            self.assertEqual(tuple(out_train.shape), (1, 8, constants.N_SLOTS))
            compile_m.zero_grad(set_to_none=True)
            out_train.square().mean().backward()
            self.assertTrue(
                all(
                    torch.isfinite(p.grad).all()
                    for p in compile_m.parameters()
                    if p.grad is not None
                )
            )
        finally:
            torch._dynamo.reset()

    def test_maskgit_entropy_anchor_selection_and_pad_invariance(self) -> None:
        # 1. Rank-exact Bernoulli entropy anchor selection + tail-pad invariance.
        logits_64 = torch.full((1, 64, constants.N_SLOTS), -5.0)
        # Active beats: 0..19 (20 active beats). Beats 3, 7, 11, 15, 19 are highly
        # uncertain (~0 logits); remaining active beats are confident low-entropy.
        uncertain_idx = [3, 7, 11, 15, 19]
        logits_64[0, uncertain_idx, :] = 0.0
        # Give padded tail 20..63 max entropy too; it must NOT displace active ranks.
        logits_64[0, 20:, :] = 0.0
        audio_64 = torch.ones((1, 64, constants.CNN_FRAMES_OUT, 16))
        audio_64[0, 20:] = 99.0
        bm_64 = torch.zeros((1, 64), dtype=torch.bool)
        bm_64[0, :20] = True
        p64, remask64 = (
            arch_families._BaseStage1PlacementModel.build_self_cond_draft_probs(
                logits_64,
                {"audio": audio_64, "beat_mask": bm_64},
                dropout_p=0.0,
                mask_top_ratio=0.25,  # ceil(0.25 * 20) == 5 uncertain beats masked
            )
        )
        assert remask64 is not None
        self.assertEqual(int(remask64.sum().item()), 5)
        self.assertTrue(bool(remask64[0, uncertain_idx].all()))
        self.assertEqual(float(p64[0, uncertain_idx].abs().max().item()), 0.0)
        self.assertEqual(float(p64[0, 20:].abs().max().item()), 0.0)
        self.assertGreater(float(p64[0, 0].sum().item()), 0.0)

        logits_128 = torch.cat(
            [logits_64, torch.zeros((1, 64, constants.N_SLOTS))], dim=1
        )
        audio_128 = torch.cat(
            [audio_64, torch.full((1, 64, constants.CNN_FRAMES_OUT, 16), -50.0)], dim=1
        )
        bm_128 = torch.cat([bm_64, torch.zeros((1, 64), dtype=torch.bool)], dim=1)
        p128, remask128 = (
            arch_families._BaseStage1PlacementModel.build_self_cond_draft_probs(
                logits_128,
                {"audio": audio_128, "beat_mask": bm_128},
                dropout_p=0.0,
                mask_top_ratio=0.25,
            )
        )
        assert remask128 is not None
        torch.testing.assert_close(p64[:, :20], p128[:, :20], atol=0.0, rtol=0.0)
        self.assertTrue(torch.equal(remask64[:, :20], remask128[:, :20]))

    def test_deltanet_conformer_25_step_adamw_bf16_l1024_stability(self) -> None:
        torch.manual_seed(13)
        m = arch_families.build_arch_model(
            arch_families.ARCH_DELTANET_CONFORMER,
            **_small_model_kwargs(
                arch_families.ARCH_DELTANET_CONFORMER,
                d_model=16,
                n_heads=2,
                n_layers=2,
                conformer_interval=2,
                gla_chunk_size=64,
                drop_path_rate=0.0,
                beat_vocab_size=126,
                beat_cardinality_head=True,
                use_audio_context=True,
            ),
        )
        patterns = torch.zeros((127, constants.N_SLOTS))
        patterns[1, 0] = 1.0
        m.set_beat_vocab_patterns(patterns)
        opt = torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=0.01)
        crit = losses.ItgptPlacementLoss()
        for step in range(25):
            opt.zero_grad()
            audio = torch.randn((1, 1024, constants.CNN_FRAMES_OUT, 16))
            bm = torch.ones((1, 1024), dtype=torch.bool)
            bm[0, 777:] = False
            audio[0, 777:] = 0.0
            if step > 0 and step % 8 == 0:
                audio[0, :32] = 0.0
            inp = {
                "audio": audio,
                "bpm": torch.tensor([[140.0]]),
                "difficulty": torch.tensor([[8.0]]),
                "beat_mask": bm,
            }
            tgt = torch.zeros((1, 1024, constants.N_SLOTS))
            tgt[:, :64, 0] = 1.0
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                logits, aux = m.forward_with_aux(inp)
                assert aux is not None
                loss = crit(logits, tgt, bm) + 0.25 * losses.compute_beat_vocab_loss(
                    aux["beat_vocab_logits"], logits, tgt, bm, patterns
                )
            self.assertTrue(torch.isfinite(loss), msg=f"non-finite loss at step {step}")
            loss.backward()
            for name, param in m.named_parameters():
                if param.grad is not None:
                    self.assertTrue(
                        torch.isfinite(param.grad).all(),
                        msg=f"non-finite grad on {name} at step {step}",
                    )
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()


if __name__ == "__main__":
    unittest.main()
