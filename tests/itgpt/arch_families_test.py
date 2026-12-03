from __future__ import annotations

import json
import time
import unittest
from unittest import mock

import torch

from stepcovnet import runtime
from stepcovnet.itgpt import arch_families, audio_context, constants, losses


def _small_model_kwargs(arch: str, **overrides: object) -> dict[str, object]:
    base: dict[str, object]
    if arch == arch_families.ARCH_SUBBEAT_UNET_BIGRU:
        base = {
            "d_sub24": 16,
            "d_sub6": 24,
            "d_beat": 32,
            "gru_layers": 2,
            "cnn_hidden": 4,
            "dropout_rate": 0.0,
            "cond_dim": 8,
            "feature_dim": 16,
        }
    elif arch in (arch_families.ARCH_UNET_BIGLA, arch_families.ARCH_UNET_DELTANET):
        base = {
            "d_sub24": 16,
            "d_sub6": 24,
            "d_beat": 32,
            "n_heads": 4,
            "n_layers": 3,
            "cnn_hidden": 4,
            "dropout_rate": 0.0,
            "drop_path_rate": 0.1,
            "cond_dim": 8,
            "conformer_interval": 3,
            "gla_chunk_size": 8,
            "feature_dim": 16,
        }
    elif arch == arch_families.ARCH_ITGPT_V2:
        base = {
            "d_model": 32,
            "n_heads": 4,
            "n_enc_layers": 2,
            "cnn_hidden": 4,
            "dropout_rate": 0.0,
            "drop_path_rate": 0.1,
            "cond_dim": 8,
            "d_skip": 8,
            "max_beats": 128,
            "feature_dim": 16,
        }
    else:
        base = {
            "d_model": 32,
            "n_heads": 4,
            "n_layers": 3,
            "cnn_hidden": 4,
            "dropout_rate": 0.0,
            "drop_path_rate": 0.1,
            "cond_dim": 8,
            "d_skip": 8,
            "feature_dim": 16,
        }
        if arch in (
            arch_families.ARCH_BIGLA_CONFORMER,
            arch_families.ARCH_DELTANET_CONFORMER,
        ):
            base["gla_chunk_size"] = 8
    base.update(overrides)
    return base


def _make_inputs(
    batch_size: int = 1,
    n_beats: int = 32,
    feature_dim: int = 16,
    *,
    n_mert_layers: int = 1,
    audio_feature_type: str = "mert",
    seed: int = 0,
    include_beat_act: bool = False,
    beat_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    if audio_feature_type == "logmel":
        audio = torch.randn(
            batch_size,
            n_beats,
            constants.N_FRAMES_PER_BEAT,
            constants.N_MELS,
            constants.N_CHANNELS,
            generator=gen,
        )
    elif n_mert_layers > 1:
        audio = torch.randn(
            batch_size,
            n_beats,
            constants.CNN_FRAMES_OUT,
            n_mert_layers,
            feature_dim,
            generator=gen,
        )
    else:
        audio = torch.randn(
            batch_size, n_beats, constants.CNN_FRAMES_OUT, feature_dim, generator=gen
        )
    out: dict[str, torch.Tensor] = {
        "audio": audio,
        "bpm": torch.full((batch_size, 1), 145.0, dtype=torch.float32),
        "difficulty": torch.full((batch_size, 1), 9.0, dtype=torch.float32),
    }
    if include_beat_act:
        out["beat_act"] = torch.rand(
            batch_size, n_beats, constants.CNN_FRAMES_OUT, 2, generator=gen
        )
    if beat_mask is not None:
        out["song_progress"] = audio_context.masked_song_progress(beat_mask)
    return out


class ArchFamiliesTest(unittest.TestCase):
    def test_contract_shapes_zeros_and_config_roundtrip_all_arches(self) -> None:
        runtime.set_seed(0)
        for arch in arch_families.SUPPORTED_ARCHES:
            with self.subTest(arch=arch):
                kwargs = _small_model_kwargs(
                    arch,
                    beat_aux_head=True,
                    hold_event_head=True,
                    hold_event_temporal_conv=True,
                    use_song_progress=True,
                )
                model = arch_families.build_arch_model(arch, **kwargs).eval()
                inputs = _make_inputs(batch_size=2, n_beats=40, feature_dim=16)
                with torch.no_grad():
                    logits, aux = model.forward_with_aux(inputs)
                    probs, hs_probs, he_probs = model.forward_with_hold_probs(inputs)
                    logits_direct = model.forward_logits(inputs)
                    probs_direct = model(inputs)

                self.assertEqual(tuple(logits.shape), (2, 40, constants.N_SLOTS))
                self.assertEqual(logits.dtype, torch.float32)
                self.assertTrue(torch.allclose(logits, logits_direct, atol=1e-6))
                self.assertTrue(torch.allclose(probs, probs_direct, atol=1e-6))
                assert aux is not None
                self.assertEqual(tuple(aux["beat_active_logit"].shape), (2, 40))
                self.assertEqual(tuple(aux["beat_count_pred"].shape), (2, 40))
                self.assertEqual(
                    tuple(aux["hold_start_logits"].shape), (2, 40, constants.N_SLOTS)
                )
                self.assertEqual(
                    tuple(aux["hold_end_logits"].shape), (2, 40, constants.N_SLOTS)
                )
                assert hs_probs is not None and he_probs is not None
                self.assertEqual(tuple(hs_probs.shape), (2, 40, constants.N_SLOTS))
                self.assertEqual(tuple(he_probs.shape), (2, 40, constants.N_SLOTS))

                # Without aux/hold heads, aux is None and hold probs are None.
                bare_model = arch_families.build_arch_model(
                    arch, **_small_model_kwargs(arch)
                ).eval()
                with torch.no_grad():
                    bare_logits, bare_aux = bare_model.forward_with_aux(inputs)
                    _, bare_hs, bare_he = bare_model.forward_with_hold_probs(inputs)
                self.assertIsNone(bare_aux)
                self.assertIsNone(bare_hs)
                self.assertIsNone(bare_he)
                self.assertEqual(tuple(bare_logits.shape), (2, 40, constants.N_SLOTS))

                # Zeros-input sanity: finite bounded probabilities & zero AudioContext.
                zeros_in = {
                    "audio": torch.zeros(1, 32, constants.CNN_FRAMES_OUT, 16),
                    "bpm": torch.tensor([[140.0]]),
                    "difficulty": torch.tensor([[6.0]]),
                }
                with torch.no_grad():
                    z_probs = model(zeros_in)
                    z_ctx_b, z_ctx_s = audio_context.extract_audio_context(
                        zeros_in["audio"]
                    )
                self.assertTrue(torch.isfinite(z_probs).all())
                self.assertTrue(
                    bool(((z_probs >= 0.0) & (z_probs <= 1.0)).all().item())
                )
                self.assertEqual(float(z_ctx_b.abs().max().item()), 0.0)
                self.assertEqual(float(z_ctx_s.abs().max().item()), 0.0)

                # JSON-serializable model_config round-trip.
                cfg_json = json.dumps(model.model_config())
                rebuilt = arch_families.build_arch_model(**json.loads(cfg_json)).eval()
                rebuilt.load_state_dict(model.state_dict())
                with torch.no_grad():
                    rebuilt_logits, _ = rebuilt.forward_with_aux(inputs)
                self.assertTrue(torch.allclose(logits, rebuilt_logits, atol=1e-6))

    def test_mask_invariance_under_arbitrary_padding_and_mixed_batch(self) -> None:
        torch.manual_seed(13)
        real_audio = torch.randn(1, 40, constants.CNN_FRAMES_OUT, 16)
        garb64 = torch.randn(1, 24, constants.CNN_FRAMES_OUT, 16) * 50.0
        garb128 = torch.randn(1, 88, constants.CNN_FRAMES_OUT, 16) * 80.0
        m64 = torch.zeros(1, 64, dtype=torch.bool)
        m64[:, :40] = True
        m128 = torch.zeros(1, 128, dtype=torch.bool)
        m128[:, :40] = True
        inp64 = {
            "audio": torch.cat([real_audio, garb64], dim=1),
            "bpm": torch.tensor([[160.0]]),
            "difficulty": torch.tensor([[11.0]]),
            "song_progress": audio_context.masked_song_progress(m64),
        }
        inp128 = {
            "audio": torch.cat([real_audio, garb128], dim=1),
            "bpm": torch.tensor([[160.0]]),
            "difficulty": torch.tensor([[11.0]]),
            "song_progress": audio_context.masked_song_progress(m128),
        }

        configs = [
            (arch_families.ARCH_ITGPT_V2, {}),
            (arch_families.ARCH_SUBBEAT_UNET_BIGRU, {}),
            (arch_families.ARCH_CONFORMER, {}),
            (arch_families.ARCH_BIGLA_CONFORMER, {}),
            (arch_families.ARCH_BIGLA_CONFORMER, {"conformer_interval": 0}),
        ]
        for arch, extra in configs:
            with self.subTest(arch=arch, extra=extra):
                model = arch_families.build_arch_model(
                    arch,
                    **_small_model_kwargs(
                        arch,
                        use_song_progress=True,
                        beat_aux_head=True,
                        hold_event_head=True,
                        **extra,
                    ),
                )
                # Perturb zero-init heads slightly to verify non-zero weights still mask cleanly.
                with torch.no_grad():
                    for p in model.parameters():
                        p.add_(torch.randn_like(p) * 0.02)
                model.eval()
                with torch.no_grad():
                    l64, a64 = model.forward_with_aux(inp64)
                    l128, a128 = model.forward_with_aux(inp128)
                pad_diff = float((l64[:, :40] - l128[:, :40]).abs().max().item())
                self.assertLessEqual(pad_diff, 1e-5)
                assert a64 is not None and a128 is not None
                hs_diff = float(
                    (
                        a64["hold_start_logits"][:, :40]
                        - a128["hold_start_logits"][:, :40]
                    )
                    .abs()
                    .max()
                    .item()
                )
                self.assertLessEqual(hs_diff, 1e-5)

        # Also check B=2 mixed-length packed BiGRU mask invariance.
        bigru = arch_families.build_arch_model(
            arch_families.ARCH_SUBBEAT_UNET_BIGRU,
            **_small_model_kwargs(arch_families.ARCH_SUBBEAT_UNET_BIGRU),
        ).eval()
        r0 = torch.randn(1, 20, constants.CNN_FRAMES_OUT, 16)
        r1 = torch.randn(1, 35, constants.CNN_FRAMES_OUT, 16)
        b_pad48 = torch.cat(
            [
                torch.cat(
                    [r0, torch.randn(1, 28, constants.CNN_FRAMES_OUT, 16) * 40.0], dim=1
                ),
                torch.cat(
                    [r1, torch.randn(1, 13, constants.CNN_FRAMES_OUT, 16) * 40.0], dim=1
                ),
            ],
            dim=0,
        )
        b_pad64 = torch.cat(
            [
                torch.cat(
                    [r0, torch.randn(1, 44, constants.CNN_FRAMES_OUT, 16) * 70.0], dim=1
                ),
                torch.cat(
                    [r1, torch.randn(1, 29, constants.CNN_FRAMES_OUT, 16) * 70.0], dim=1
                ),
            ],
            dim=0,
        )
        bm48 = torch.zeros(2, 48, dtype=torch.bool)
        bm48[0, :20] = True
        bm48[1, :35] = True
        bm64 = torch.zeros(2, 64, dtype=torch.bool)
        bm64[0, :20] = True
        bm64[1, :35] = True
        with torch.no_grad():
            o48 = bigru.forward_logits(
                {
                    "audio": b_pad48,
                    "bpm": torch.full((2, 1), 130.0),
                    "difficulty": torch.full((2, 1), 7.0),
                    "beat_mask": bm48,
                }
            )
            o64 = bigru.forward_logits(
                {
                    "audio": b_pad64,
                    "bpm": torch.full((2, 1), 130.0),
                    "difficulty": torch.full((2, 1), 7.0),
                    "beat_mask": bm64,
                }
            )
        self.assertLessEqual(
            float((o48[0, :20] - o64[0, :20]).abs().max().item()), 1e-5
        )
        self.assertLessEqual(
            float((o48[1, :35] - o64[1, :35]).abs().max().item()), 1e-5
        )

    def test_backward_gradients_aux_variants_and_autocast(self) -> None:
        runtime.set_seed(5)
        criterion = losses.ItgptPlacementLoss()
        for arch in arch_families.SUPPORTED_ARCHES:
            with self.subTest(arch=arch):
                model = arch_families.build_arch_model(
                    arch,
                    **_small_model_kwargs(
                        arch,
                        n_mert_layers=3,
                        mert_time_mask_max_frames=3,
                        mert_channel_dropout=0.1,
                        mert_time_mask_preserve_downbeat=True,
                        beat_aux_head=True,
                        hold_event_head=True,
                        difficulty_source=constants.DIFFICULTY_SOURCE_DENSITY,
                        use_song_progress=True,
                        use_beat_this_activations=True,
                        beat_this_channels=constants.BEAT_THIS_CHANNELS_BEAT,
                    ),
                )
                model.train()
                inputs = _make_inputs(
                    batch_size=2,
                    n_beats=32,
                    feature_dim=16,
                    n_mert_layers=3,
                    include_beat_act=True,
                )
                targets = torch.zeros(2, 32, constants.N_SLOTS)
                targets[:, ::2, 0] = 1.0
                hold_targets = torch.zeros(2, 32, constants.N_SLOTS, 2)
                hold_targets[:, 4, 12, 0] = 1.0
                hold_targets[:, 8, 12, 1] = 1.0
                mask = torch.ones(2, 32)

                logits, aux = model.forward_with_aux(inputs)
                assert aux is not None
                loss = criterion(logits, targets, mask)
                loss = loss + 0.1 * losses.compute_beat_aux_loss(
                    aux["beat_active_logit"], aux["beat_count_pred"], targets, mask
                )
                loss = loss + 0.1 * losses.compute_hold_event_loss(
                    aux["hold_start_logits"], aux["hold_end_logits"], hold_targets, mask
                )
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                missing_grads = [
                    name
                    for name, param in model.named_parameters()
                    if param.requires_grad and param.grad is None
                ]
                self.assertEqual(missing_grads, [])

                model.eval()
                with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
                    bf16_logits = model.forward_logits(inputs)
                self.assertEqual(bf16_logits.dtype, torch.float32)
                self.assertTrue(torch.isfinite(bf16_logits).all())

    def test_logmel_and_beat_this_channel_variants(self) -> None:
        for arch in arch_families.SUPPORTED_ARCHES:
            with self.subTest(arch=arch):
                model = arch_families.build_arch_model(
                    arch,
                    **_small_model_kwargs(
                        arch,
                        audio_feature_type="logmel",
                        n_frames_per_beat=constants.N_FRAMES_PER_BEAT,
                        use_beat_this_activations=True,
                        beat_this_channels=constants.BEAT_THIS_CHANNELS_DOWNBEAT,
                    ),
                ).eval()
                inputs = _make_inputs(
                    batch_size=1,
                    n_beats=24,
                    audio_feature_type="logmel",
                    include_beat_act=True,
                )
                with torch.no_grad():
                    probs = model(inputs)
                self.assertEqual(tuple(probs.shape), (1, 24, constants.N_SLOTS))
                self.assertTrue(torch.isfinite(probs).all())

    def test_shift_invariance_family_b_c_and_rope_itgpt_v2(self) -> None:
        # ITGPT-v2 defaults to RoPE without absolute level6_pos embedding.
        v2 = arch_families.ItgptPlacementV2(
            **_small_model_kwargs(arch_families.ARCH_ITGPT_V2)
        )
        self.assertTrue(v2.use_rope)
        self.assertFalse(v2.use_abs_pos)
        self.assertIsNone(v2.level6_pos)

        # Family B has zero absolute beat embeddings -> equivariant on interior beats under roll.
        torch.manual_seed(99)
        base_audio = torch.randn(1, 160, constants.CNN_FRAMES_OUT, 16)
        rolled_audio = torch.roll(base_audio, shifts=3, dims=1)
        m_bigru = arch_families.build_arch_model(
            arch_families.ARCH_SUBBEAT_UNET_BIGRU,
            **_small_model_kwargs(
                arch_families.ARCH_SUBBEAT_UNET_BIGRU, use_audio_context=False
            ),
        ).eval()
        with torch.no_grad():
            out_base = m_bigru.forward_logits(
                {
                    "audio": base_audio,
                    "bpm": torch.tensor([[150.0]]),
                    "difficulty": torch.tensor([[5.0]]),
                }
            )
            out_roll = m_bigru.forward_logits(
                {
                    "audio": rolled_audio,
                    "bpm": torch.tensor([[150.0]]),
                    "difficulty": torch.tensor([[5.0]]),
                }
            )
        self.assertLess(
            float(
                (
                    out_roll[:, 56:104]
                    - torch.roll(out_base, shifts=3, dims=1)[:, 56:104]
                )
                .abs()
                .max()
                .item()
            ),
            1e-2,
        )

        # Family C (RoPE Conformer & BiGLA-Conformer) is strictly shift-equivariant
        # with zero boundary wrap when active beats shift inside a masked buffer.
        clip = torch.randn(1, 24, constants.CNN_FRAMES_OUT, 16)
        a_shift0 = torch.zeros(1, 48, constants.CNN_FRAMES_OUT, 16)
        a_shift3 = torch.zeros(1, 48, constants.CNN_FRAMES_OUT, 16)
        a_shift0[:, 4:28] = clip
        a_shift3[:, 7:31] = clip
        bm0 = torch.zeros(1, 48, dtype=torch.bool)
        bm0[:, 4:28] = True
        bm3 = torch.zeros(1, 48, dtype=torch.bool)
        bm3[:, 7:31] = True
        for arch in (
            arch_families.ARCH_CONFORMER,
            arch_families.ARCH_BIGLA_CONFORMER,
        ):
            with self.subTest(arch=arch):
                m = arch_families.build_arch_model(
                    arch,
                    **_small_model_kwargs(arch),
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

    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            arch_families.build_arch_model("unknown_arch")
        with self.assertRaises(ValueError):
            arch_families.DropPath(-0.1)
        with self.assertRaises(ValueError):
            arch_families.ItgptPlacementV2(d_model=32, n_heads=3)
        with self.assertRaises(ValueError):
            arch_families.ItgptPlacementV2(d_model=12, n_heads=4, use_rope=True)
        with self.assertRaises(ValueError):
            arch_families.ItgptPlacementV2(n_enc_layers=0)
        with self.assertRaises(ValueError):
            arch_families.ItgptPlacementV2(drop_path_rate=1.0)
        with self.assertRaises(ValueError):
            arch_families.ItgptPlacementV2(d_skip=2)
        with self.assertRaises(ValueError):
            arch_families.ItgptPlacementV2(cond_dim=2)
        with self.assertRaises(ValueError):
            arch_families.ItgptPlacementV2(audio_feature_type="invalid")
        with self.assertRaises(ValueError):
            arch_families.ItgptPlacementV2(
                audio_feature_type="mert", n_frames_per_beat=16
            )
        with self.assertRaises(ValueError):
            arch_families.ItgptPlacementV2(feature_dim=0)
        with self.assertRaises(ValueError):
            arch_families.ItgptPlacementV2(n_mert_layers=0)
        with self.assertRaises(ValueError):
            arch_families.ItgptPlacementV2(mert_time_mask_max_frames=-1)
        with self.assertRaises(ValueError):
            arch_families.ItgptPlacementV2(mert_channel_dropout=1.0)
        with self.assertRaises(ValueError):
            arch_families.ItgptPlacementV2(difficulty_source="bad")
        with self.assertRaises(ValueError):
            arch_families.ItgptPlacementV2(beat_this_channels="bad")
        with self.assertRaises(ValueError):
            arch_families.Stage1SubBeatUNetBiGRU(d_beat=31)
        with self.assertRaises(ValueError):
            arch_families.Stage1SubBeatUNetBiGRU(gru_layers=0)
        with self.assertRaises(ValueError):
            arch_families.Stage1Conformer(d_model=32, n_heads=3)
        with self.assertRaises(ValueError):
            arch_families.Stage1Conformer(d_model=12, n_heads=4)
        with self.assertRaises(ValueError):
            arch_families.Stage1Conformer(n_layers=0)
        with self.assertRaises(ValueError):
            arch_families.Stage1Conformer(drop_path_rate=1.0)
        with self.assertRaises(ValueError):
            arch_families.Stage1Conformer(d_skip=2)
        with self.assertRaises(ValueError):
            arch_families.Stage1BiGLAConformer(conformer_interval=-1)

    def test_param_counts_and_512_beat_latency_smoke(self) -> None:
        inputs_512 = _make_inputs(batch_size=1, n_beats=512, feature_dim=16)
        for arch in arch_families.SUPPORTED_ARCHES:
            with self.subTest(arch=arch):
                model = arch_families.build_arch_model(
                    arch,
                    **_small_model_kwargs(
                        arch, beat_aux_head=True, hold_event_head=True
                    ),
                ).eval()
                n_params = sum(p.numel() for p in model.parameters())
                self.assertGreater(n_params, 0)
                with torch.no_grad():
                    t0 = time.perf_counter()
                    probs, hs, he = model.forward_with_hold_probs(inputs_512)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.assertEqual(tuple(probs.shape), (1, 512, constants.N_SLOTS))
                self.assertIsNotNone(hs)
                self.assertIsNotNone(he)
                self.assertLess(elapsed_ms, 5000.0)
                if torch.cuda.is_available():
                    model_gpu = model.cuda()
                    gpu_in = {k: v.cuda() for k, v in inputs_512.items()}
                    with (
                        torch.no_grad(),
                        torch.amp.autocast("cuda", dtype=torch.float16),
                    ):
                        g_probs, _, _ = model_gpu.forward_with_hold_probs(gpu_in)
                    self.assertEqual(tuple(g_probs.shape), (1, 512, constants.N_SLOTS))
                    self.assertTrue(torch.isfinite(g_probs).all())

    def test_long_sequence_depthwise_conv_fp16_safety(self) -> None:
        conv = torch.nn.Conv1d(16, 16, kernel_size=5, padding=2, groups=16, bias=False)
        x_cpu = torch.randn(1, 16, 256)
        self.assertTrue(
            torch.allclose(arch_families._depthwise_conv1d(conv, x_cpu), conv(x_cpu))
        )

        if torch.cuda.is_available():
            dw_gpu = torch.nn.Conv1d(
                256, 256, kernel_size=5, padding=2, groups=256, bias=False
            ).cuda()
            x_long = torch.randn(1, 256, 24576, device="cuda")
            with torch.amp.autocast("cuda", dtype=torch.float16):
                y_eager = arch_families._depthwise_conv1d(dw_gpu, x_long.half())
                y_eager.sum().backward()
            self.assertEqual(y_eager.dtype, torch.float16)
            self.assertTrue(torch.isfinite(y_eager).all())
            dw_gpu.zero_grad(set_to_none=True)

            compiled_dw = torch.compile(
                lambda t: arch_families._depthwise_conv1d(dw_gpu, t)
            )
            with torch.amp.autocast("cuda", dtype=torch.float16):
                y_comp = compiled_dw(x_long.half())
                y_comp.sum().backward()
            self.assertEqual(y_comp.dtype, torch.float16)
            self.assertTrue(torch.isfinite(y_comp).all())

            # Full Stage1BiGLAConformer at T=1024 (L=24576) fwd+bwd in fp16 autocast.
            bigla = (
                arch_families.Stage1BiGLAConformer(
                    d_model=256,
                    n_heads=8,
                    n_layers=2,
                    cond_dim=64,
                    d_skip=64,
                    feature_dim=32,
                    beat_aux_head=True,
                    hold_event_head=True,
                )
                .cuda()
                .train()
            )
            inp_1024 = _make_inputs(batch_size=1, n_beats=1024, feature_dim=32)
            inp_1024_gpu = {k: v.cuda() for k, v in inp_1024.items()}
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits, aux = bigla.forward_with_aux(inp_1024_gpu)
                assert aux is not None
                loss = (
                    logits.sum()
                    + aux["beat_active_logit"].sum()
                    + aux["hold_start_logits"].sum()
                )
            loss.backward()
            torch.cuda.synchronize()
            self.assertEqual(tuple(logits.shape), (1, 1024, constants.N_SLOTS))
            self.assertTrue(torch.isfinite(logits).all())
            self.assertTrue(torch.isfinite(loss))

    def test_wave1_backward_compat_and_state_dict_parity(self) -> None:
        for arch in (
            arch_families.ARCH_ITGPT_V2,
            arch_families.ARCH_CONFORMER,
            arch_families.ARCH_BIGLA_CONFORMER,
        ):
            with self.subTest(arch=arch):
                model = arch_families.build_arch_model(
                    arch, **_small_model_kwargs(arch, d_skip=8)
                )
                sd = model.state_dict()
                self.assertFalse(any("dw_conv_d2" in k for k in sd))
                self.assertFalse(any("skip_film" in k for k in sd))
                wave1_cfg = dict(model.model_config())
                for k in (
                    "chunk_phase_aug_max_shift",
                    "subbeat_skip_multiscale",
                    "subbeat_skip_film",
                ):
                    wave1_cfg.pop(k, None)
                rebuilt = arch_families.build_arch_model(**wave1_cfg)  # type: ignore[arg-type]
                incompat = rebuilt.load_state_dict(sd, strict=True)
                self.assertEqual(incompat.missing_keys, [])
                self.assertEqual(incompat.unexpected_keys, [])

    def test_chunk_phase_aug_train_vs_eval_and_mask_invariance(self) -> None:
        model = arch_families.build_arch_model(
            arch_families.ARCH_ITGPT_V2,
            **_small_model_kwargs(
                arch_families.ARCH_ITGPT_V2,
                drop_path_rate=0.0,
                chunk_phase_aug_max_shift=15,
                beat_aux_head=True,
                hold_event_head=True,
                use_audio_context=True,
            ),
        )
        cfg = model.model_config()
        self.assertEqual(cfg["chunk_phase_aug_max_shift"], 15)

        for n_beats, n_real in ((64, 64), (40, 24)):
            with self.subTest(n_beats=n_beats, n_real=n_real):
                mask = torch.zeros(1, n_beats, dtype=torch.float32)
                mask[:, :n_real] = 1.0
                inp_a = _make_inputs(
                    batch_size=1, n_beats=n_beats, feature_dim=16, beat_mask=mask
                )
                inp_b = {k: v.clone() for k, v in inp_a.items()}
                if n_real < n_beats:
                    inp_b["audio"][:, n_real:] = 50.0

                model.eval()
                with torch.no_grad():
                    logits_a, aux_a = model.forward_with_aux(inp_a)
                    logits_b, aux_b = model.forward_with_aux(inp_b)
                self.assertEqual(tuple(logits_a.shape), (1, n_beats, constants.N_SLOTS))
                assert aux_a is not None and aux_b is not None
                self.assertEqual(tuple(aux_a["beat_active_logit"].shape), (1, n_beats))
                self.assertEqual(
                    tuple(aux_a["hold_start_logits"].shape),
                    (1, n_beats, constants.N_SLOTS),
                )
                self.assertLessEqual(
                    float((logits_a[:, :n_real] - logits_b[:, :n_real]).abs().max()),
                    1e-5,
                )

                model.train()
                torch.manual_seed(7)
                saw_shifted = False
                for _ in range(16):
                    logits_tr, aux_tr = model.forward_with_aux(inp_a)
                    self.assertEqual(
                        tuple(logits_tr.shape), (1, n_beats, constants.N_SLOTS)
                    )
                    assert aux_tr is not None
                    if (logits_tr - logits_a).abs().max().item() > 1e-5:
                        saw_shifted = True
                        loss = (
                            logits_tr[:, :n_real].square().mean()
                            + aux_tr["beat_active_logit"][:, :n_real].square().mean()
                            + aux_tr["hold_start_logits"][:, :n_real].square().mean()
                        )
                        model.zero_grad(set_to_none=True)
                        loss.backward()
                        self.assertTrue(
                            all(
                                torch.isfinite(p.grad).all()
                                for p in model.parameters()
                                if p.grad is not None
                            )
                        )
                        break
                self.assertTrue(saw_shifted)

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
            mock.patch.object(runtime, "is_tpu_device", return_value=True) as spy_tpu,
            mock.patch.object(
                torch,
                "randint",
                side_effect=AssertionError("torch.randint/.item() must not run on TPU"),
            ),
        ):
            logits, _ = model.forward_with_aux(inp)
        spy_tpu.assert_called_once()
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

    def test_self_conditioning_zero_params_grounding_and_grad_flow(self) -> None:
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
                # 1. self_cond_prob=0.0 registers zero extra draft_proj parameters.
                m_off = arch_families.build_arch_model(
                    arch,
                    **_small_model_kwargs(arch, drop_path_rate=0.0),
                )
                self.assertIsNone(m_off.draft_proj)
                self.assertNotIn("draft_proj.weight", m_off.state_dict())
                if arch != arch_families.ARCH_UNET_BIGLA:
                    self.assertNotIn("self_cond_prob", m_off.model_config())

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
                    ),
                )
                self.assertIsNotNone(m_on.draft_proj)
                assert m_on.draft_proj is not None
                self.assertEqual(m_on.draft_proj.in_features, constants.N_SLOTS + 2)
                self.assertIn("draft_proj.weight", m_on.state_dict())
                self.assertEqual(m_on.model_config()["self_cond_prob"], 1.0)

                m_on.eval()
                with torch.no_grad():
                    z_pass1, _ = m_on._forward_with_draft(zeros_in, None)  # type: ignore[attr-defined]
                    z_pass2, _ = m_on.forward_with_aux(zeros_in)
                self.assertTrue(torch.isfinite(z_pass1).all())
                self.assertLess((z_pass2 - z_pass1).abs().max().item(), 1e-6)

                m_on.train()
                with torch.no_grad():
                    z_train, _ = m_on.forward_with_aux(
                        zeros_in, draft_probs=torch.sigmoid(z_pass1)
                    )
                self.assertLess((z_train - z_pass1).abs().max().item(), 1e-6)
                if arch in (
                    arch_families.ARCH_BIGLA_CONFORMER,
                    arch_families.ARCH_UNET_BIGLA,
                ):
                    self.assertLess(float(z_pass1.abs().max().item()), 1e-6)
                    self.assertLess(float(z_pass2.abs().max().item()), 1e-6)
                    self.assertLess(float(z_train.abs().max().item()), 1e-6)

                # torch.compile(..., fullgraph=True) succeeds in both eval and train.
                m_on.eval()
                compiled_eval = torch.compile(
                    m_on.forward_with_aux, backend="eager", fullgraph=True
                )
                with torch.no_grad():
                    c_eval, _ = compiled_eval(zeros_in)
                self.assertEqual(tuple(c_eval.shape), (1, 32, constants.N_SLOTS))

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
                self.assertLessEqual(
                    float((out_clean[:, :24] - out_corrupt[:, :24]).abs().max().item()),
                    1e-5,
                )

                # Fresh model with N(0, 0.2) draft_proj weights must still predict 0 on zeros_in.
                with torch.no_grad():
                    orig_draft_w = m_on.draft_proj.weight.detach().clone()
                    m_on.draft_proj.weight.normal_(0.0, 0.2)
                    m_on.eval()
                    z_rand_1, _ = m_on._forward_with_draft(zeros_in, None)  # type: ignore[attr-defined]
                    z_rand_2, _ = m_on.forward_with_aux(zeros_in)
                    self.assertLess(
                        float((z_rand_2 - z_rand_1).abs().max().item()), 1e-6
                    )
                    if arch in (
                        arch_families.ARCH_BIGLA_CONFORMER,
                        arch_families.ARCH_UNET_BIGLA,
                    ):
                        self.assertEqual(
                            int((torch.sigmoid(z_rand_2) > 0.5).sum().item()), 0
                        )
                    m_on.draft_proj.weight.copy_(orig_draft_w)

                # 3. 2-step gradient flow into draft_proj (explicit train Pass 2)
                #    with zero Tensor.item() calls and post-training zeros gate.
                before = m_on.draft_proj.weight.detach().clone()
                opt = torch.optim.AdamW(m_on.parameters(), lr=1e-2)
                m_on.train()
                train_in = _make_inputs(batch_size=2, n_beats=32, feature_dim=16)
                targets = torch.zeros(2, 32, constants.N_SLOTS)
                compiled_train = torch.compile(
                    m_on.forward_with_aux, backend="eager", fullgraph=True
                )
                for _ in range(2):
                    opt.zero_grad(set_to_none=True)
                    with mock.patch.object(
                        torch.Tensor,
                        "item",
                        side_effect=AssertionError("unexpected Tensor.item()"),
                    ):
                        with torch.no_grad():
                            logits_d1, _ = compiled_train(train_in)
                        p_d1 = torch.sigmoid(logits_d1).detach()
                        logits, _ = compiled_train(train_in, draft_probs=p_d1)
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(
                        logits, targets
                    )
                    loss.backward()
                    self.assertTrue(
                        all(
                            torch.isfinite(p.grad).all()
                            for p in m_on.parameters()
                            if p.grad is not None
                        )
                    )
                    opt.step()
                self.assertGreater(
                    float((m_on.draft_proj.weight - before).abs().max().item()), 1e-6
                )

                # Post-training zeros grounding: even with N(0, 0.2) draft_proj weights,
                # audio_nonzero gate ensures Pass 2 == Pass 1 and zeros_n_pred == 0.
                with torch.no_grad():
                    m_on.draft_proj.weight.normal_(0.0, 0.2)
                    m_on.eval()
                    zp1, _ = m_on._forward_with_draft(zeros_in, None)  # type: ignore[attr-defined]
                    zp2, _ = m_on.forward_with_aux(zeros_in)
                    self.assertLess(float((zp2 - zp1).abs().max().item()), 1e-6)
                    # With a trained negative output prior, Pass 2 preserves zeros_n_pred == 0.
                    head_bias = (
                        m_on.beat_resid_head.bias
                        if hasattr(m_on, "beat_resid_head")
                        else m_on.onset_head.bias  # type: ignore[attr-defined]
                    )
                    head_bias.fill_(-3.5)
                    zp1_neg, _ = m_on._forward_with_draft(zeros_in, None)  # type: ignore[attr-defined]
                    zp2_neg, _ = m_on.forward_with_aux(zeros_in)
                    self.assertLess(float((zp2_neg - zp1_neg).abs().max().item()), 1e-6)
                    self.assertEqual(
                        int((torch.sigmoid(zp2_neg) > 0.5).sum().item()), 0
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

    def test_bigla_block_packed_bidirectional_parity_and_fullgraph_compile(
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

        for arch in (
            arch_families.ARCH_BIGLA_CONFORMER,
            arch_families.ARCH_UNET_BIGLA,
        ):
            with self.subTest(arch=arch):
                model = arch_families.build_arch_model(
                    arch, **_small_model_kwargs(arch, drop_path_rate=0.0)
                )
                keys = list(model.state_dict().keys())
                self.assertTrue(any(".gla_fwd." in k for k in keys))
                self.assertTrue(any(".gla_bwd." in k for k in keys))

                inp = _make_inputs(batch_size=2, n_beats=32, feature_dim=16)
                try:
                    model.eval()
                    compiled_eval = torch.compile(
                        model.forward_with_aux, backend="eager", fullgraph=True
                    )
                    with torch.no_grad():
                        out_eval, _ = compiled_eval(inp)
                    self.assertEqual(tuple(out_eval.shape), (2, 32, constants.N_SLOTS))

                    model.train()
                    compiled_train = torch.compile(
                        model.forward_with_aux, backend="eager", fullgraph=True
                    )
                    out_train, _ = compiled_train(inp)
                    model.zero_grad(set_to_none=True)
                    out_train.square().mean().backward()
                    self.assertTrue(
                        all(
                            torch.isfinite(p.grad).all()
                            for p in model.parameters()
                            if p.grad is not None
                        )
                    )
                finally:
                    torch._dynamo.reset()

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

        # Full-graph torch.compile fwd+bwd in eval & train.
        compile_m = arch_families.build_arch_model(
            arch_families.ARCH_DELTANET_CONFORMER,
            **_small_model_kwargs(
                arch_families.ARCH_DELTANET_CONFORMER,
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
        inp = _make_inputs(batch_size=2, n_beats=40, feature_dim=16)
        try:
            compile_m.eval()
            compiled_eval = torch.compile(
                compile_m.forward_with_aux, backend="eager", fullgraph=True
            )
            with torch.no_grad():
                out_eval, _ = compiled_eval(inp)
            self.assertEqual(tuple(out_eval.shape), (2, 40, constants.N_SLOTS))

            compile_m.train()
            compiled_train = torch.compile(
                compile_m.forward_with_aux, backend="eager", fullgraph=True
            )
            out_train, _ = compiled_train(inp)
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

    def test_maskgit_entropy_anchor_self_cond_grounding_pad_and_compile(self) -> None:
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

        # 2. Full contract on Stage1DeltaConformer + Stage1HybridUNetBiGLA:
        # model_config roundtrip, post-training zeros grounding, and fullgraph compile.
        zeros_in = {
            "audio": torch.zeros(1, 32, constants.CNN_FRAMES_OUT, 16),
            "bpm": torch.tensor([[140.0]]),
            "difficulty": torch.tensor([[6.0]]),
            "beat_mask": torch.ones(1, 32, dtype=torch.bool),
        }
        for arch in (
            arch_families.ARCH_DELTANET_CONFORMER,
            arch_families.ARCH_UNET_BIGLA,
        ):
            with self.subTest(arch=arch):
                m = arch_families.build_arch_model(
                    arch,
                    **_small_model_kwargs(
                        arch,
                        drop_path_rate=0.0,
                        self_cond_prob=1.0,
                        self_cond_dropout=0.0,
                        self_cond_mask_top_ratio=0.35,
                    ),
                )
                cfg = m.model_config()
                self.assertEqual(cfg["self_cond_mask_top_ratio"], 0.35)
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
                self.assertLess(float((zp2 - zp1).abs().max().item()), 1e-6)
                self.assertEqual(int((torch.sigmoid(zp2) > 0.5).sum().item()), 0)

                inp = _make_inputs(batch_size=2, n_beats=32, feature_dim=16)
                try:
                    with mock.patch.object(
                        torch.Tensor,
                        "item",
                        side_effect=AssertionError("unexpected Tensor.item()"),
                    ):
                        compiled_eval = torch.compile(
                            m.forward_with_aux, backend="eager", fullgraph=True
                        )
                        with torch.no_grad():
                            eval_out, _ = compiled_eval(inp)
                        self.assertEqual(
                            tuple(eval_out.shape), (2, 32, constants.N_SLOTS)
                        )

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
                    self.assertTrue(
                        all(
                            torch.isfinite(p.grad).all()
                            for p in m.parameters()
                            if p.grad is not None
                        )
                    )
                finally:
                    torch._dynamo.reset()

    def test_deltanet_conformer_25_step_adamw_bf16_l1024_stability(self) -> None:
        torch.manual_seed(13)
        m = arch_families.build_arch_model(
            arch_families.ARCH_DELTANET_CONFORMER,
            **_small_model_kwargs(
                arch_families.ARCH_DELTANET_CONFORMER,
                gla_chunk_size=32,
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

    def test_beat_transition_head_grounding_pad_invariance_and_compile(self) -> None:
        zeros_in = {
            "audio": torch.zeros(1, 32, constants.CNN_FRAMES_OUT, 16),
            "bpm": torch.tensor([[140.0]]),
            "difficulty": torch.tensor([[6.0]]),
            "beat_mask": torch.ones(1, 32, dtype=torch.bool),
        }
        for arch in (
            arch_families.ARCH_ITGPT_V2,
            arch_families.ARCH_BIGLA_CONFORMER,
            arch_families.ARCH_DELTANET_CONFORMER,
            arch_families.ARCH_UNET_BIGLA,
        ):
            with self.subTest(arch=arch):
                base_m = arch_families.build_arch_model(
                    arch, **_small_model_kwargs(arch, drop_path_rate=0.0)
                ).eval()
                self.assertIsNone(base_m.trans_head)
                self.assertNotIn("beat_transition_head", base_m.model_config())

                trans_m = arch_families.build_arch_model(
                    arch,
                    **_small_model_kwargs(
                        arch,
                        drop_path_rate=0.0,
                        beat_transition_head=True,
                    ),
                )
                assert trans_m.trans_head is not None
                base_params = sum(p.numel() for p in base_m.parameters())
                extra_params = sum(p.numel() for p in trans_m.trans_head.parameters())
                self.assertLess(extra_params / max(1, base_params), 0.005)

                cfg = trans_m.model_config()
                self.assertTrue(cfg["beat_transition_head"])
                rebuilt = arch_families.build_arch_model(**cfg)  # type: ignore[arg-type]
                rebuilt.load_state_dict(trans_m.state_dict(), strict=True)

                # Post-training zeros grounding: audio_nonzero gates trans_logits to 0.00e+00.
                with torch.no_grad():
                    trans_m.trans_head.weight.normal_(0.0, 0.5)
                trans_m.eval()
                with torch.no_grad():
                    _, z_aux = trans_m.forward_with_aux(zeros_in)
                assert z_aux is not None and "beat_transition_logits" in z_aux
                self.assertEqual(tuple(z_aux["beat_transition_logits"].shape), (1, 32))
                self.assertEqual(
                    float(z_aux["beat_transition_logits"].abs().max().item()), 0.0
                )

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
                                    torch.randn(1, 12, constants.CNN_FRAMES_OUT, 16)
                                    * 20.0,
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
                                    torch.randn(1, 44, constants.CNN_FRAMES_OUT, 16)
                                    * 30.0,
                                ],
                                dim=1,
                            ),
                            "bpm": torch.tensor([[140.0]]),
                            "difficulty": torch.tensor([[6.0]]),
                            "beat_mask": m64,
                        }
                    )
                assert a32 is not None and a64 is not None
                self.assertEqual(float(a32["beat_transition_logits"][0, 0].item()), 0.0)
                self.assertLessEqual(
                    float(
                        (
                            a32["beat_transition_logits"][:, :20]
                            - a64["beat_transition_logits"][:, :20]
                        )
                        .abs()
                        .max()
                        .item()
                    ),
                    5e-5,
                )

                # torch.compile fullgraph=True eval + train.
                inp = _make_inputs(batch_size=2, n_beats=32, feature_dim=16)
                try:
                    compiled_eval = torch.compile(
                        trans_m.forward_with_aux, backend="eager", fullgraph=True
                    )
                    with torch.no_grad():
                        _, ev_aux = compiled_eval(inp)
                    assert ev_aux is not None
                    self.assertEqual(
                        tuple(ev_aux["beat_transition_logits"].shape), (2, 32)
                    )

                    trans_m.train()
                    compiled_train = torch.compile(
                        trans_m.forward_with_aux, backend="eager", fullgraph=True
                    )
                    tr_logits, tr_aux = compiled_train(inp)
                    assert tr_aux is not None
                    trans_m.zero_grad(set_to_none=True)
                    (
                        tr_logits.square().mean()
                        + tr_aux["beat_transition_logits"].square().mean()
                    ).backward()
                    assert trans_m.trans_head.weight.grad is not None
                    self.assertTrue(
                        torch.isfinite(trans_m.trans_head.weight.grad).all()
                    )
                finally:
                    torch._dynamo.reset()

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

        try:
            compiled_eval = torch.compile(
                m.forward_with_aux, backend="eager", fullgraph=True
            )
            with torch.no_grad():
                ev_logits, _ = compiled_eval(inp)
            self.assertEqual(tuple(ev_logits.shape), (2, 48, constants.N_SLOTS))

            m.train()
            compiled_train = torch.compile(
                m.forward_with_aux, backend="eager", fullgraph=True
            )
            with torch.no_grad():
                d_logits, _ = compiled_train(inp)
            d_probs, _ = m.build_self_cond_draft_probs(
                d_logits, inp, dropout_p=0.0, mask_top_ratio=0.35
            )
            tr_logits, _ = compiled_train(inp, draft_probs=d_probs)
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


if __name__ == "__main__":
    unittest.main()
