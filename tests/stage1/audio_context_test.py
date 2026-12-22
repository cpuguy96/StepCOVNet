from __future__ import annotations

import unittest

import torch

from stepcovnet.stage1 import audio_context, constants


class AudioContextTest(unittest.TestCase):
    def test_shapes_for_mert_multilayer_and_logmel(self) -> None:
        torch.manual_seed(0)
        x_mert = torch.randn(2, 32, constants.CNN_FRAMES_OUT, 16)
        beat_ctx, sub_ctx = audio_context.extract_audio_context(x_mert)
        self.assertEqual(tuple(beat_ctx.shape), (2, 32, audio_context.BEAT_CONTEXT_DIM))
        self.assertEqual(
            tuple(sub_ctx.shape),
            (2, 32, constants.CNN_FRAMES_OUT, audio_context.SUBBEAT_CONTEXT_DIM),
        )
        self.assertEqual(beat_ctx.dtype, torch.float32)
        self.assertEqual(sub_ctx.dtype, torch.float32)

        x_multi = torch.randn(1, 20, constants.CNN_FRAMES_OUT, 4, 16)
        beat_m, sub_m = audio_context.extract_audio_context(x_multi)
        beat_mean, sub_mean = audio_context.extract_audio_context(x_multi.mean(dim=-2))
        self.assertTrue(torch.allclose(beat_m, beat_mean, atol=1e-6))
        self.assertTrue(torch.allclose(sub_m, sub_mean, atol=1e-6))

        x_logmel = torch.randn(
            1, 16, constants.N_FRAMES_PER_BEAT, constants.N_MELS, constants.N_CHANNELS
        )
        beat_l, sub_l = audio_context.extract_audio_context(x_logmel)
        self.assertEqual(tuple(beat_l.shape), (1, 16, audio_context.BEAT_CONTEXT_DIM))
        self.assertEqual(
            tuple(sub_l.shape),
            (1, 16, constants.CNN_FRAMES_OUT, audio_context.SUBBEAT_CONTEXT_DIM),
        )

        beat_empty, sub_empty = audio_context.extract_audio_context(
            torch.zeros(1, 0, constants.CNN_FRAMES_OUT, 16)
        )
        self.assertEqual(
            tuple(beat_empty.shape), (1, 0, audio_context.BEAT_CONTEXT_DIM)
        )
        self.assertEqual(
            tuple(sub_empty.shape),
            (1, 0, constants.CNN_FRAMES_OUT, audio_context.SUBBEAT_CONTEXT_DIM),
        )

        with self.assertRaises(ValueError):
            audio_context.extract_audio_context(torch.zeros(1, 8, 16))

    def test_zeros_input_exact_zero_no_cosine_artifact(self) -> None:
        zeros = torch.zeros(2, 64, constants.CNN_FRAMES_OUT, 32)
        mask = torch.ones(2, 64, dtype=torch.bool)
        beat_ctx, sub_ctx = audio_context.extract_audio_context(zeros, mask)
        self.assertEqual(float(beat_ctx.abs().max().item()), 0.0)
        self.assertEqual(float(sub_ctx.abs().max().item()), 0.0)
        self.assertTrue(torch.isfinite(beat_ctx).all())
        self.assertTrue(torch.isfinite(sub_ctx).all())

    def test_padding_invariance_zero_leakage(self) -> None:
        torch.manual_seed(7)
        real = torch.randn(2, 40, constants.CNN_FRAMES_OUT, 32)
        pad64 = torch.cat(
            [real, torch.randn(2, 24, constants.CNN_FRAMES_OUT, 32) * 50.0], dim=1
        )
        pad128 = torch.cat(
            [real, torch.randn(2, 88, constants.CNN_FRAMES_OUT, 32) * 90.0], dim=1
        )
        m64 = torch.zeros(2, 64, dtype=torch.bool)
        m64[:, :40] = True
        m128 = torch.zeros(2, 128, dtype=torch.bool)
        m128[:, :40] = True

        b64, s64 = audio_context.extract_audio_context(pad64, m64)
        b128, s128 = audio_context.extract_audio_context(pad128, m128)
        self.assertEqual(float((b64[:, :40] - b128[:, :40]).abs().max().item()), 0.0)
        self.assertEqual(float((s64[:, :40] - s128[:, :40]).abs().max().item()), 0.0)
        self.assertEqual(float(b64[:, 40:].abs().max().item()), 0.0)
        self.assertEqual(float(s64[:, 40:].abs().max().item()), 0.0)
        self.assertEqual(float(b128[:, 40:].abs().max().item()), 0.0)
        self.assertEqual(float(s128[:, 40:].abs().max().item()), 0.0)

    def test_motif_recurrence_foote_novelty_and_flux_signals(self) -> None:
        torch.manual_seed(11)
        # Song structure: 16 beats coherent motif A + 16 beats motif B + 16 beats motif A.
        base_a = torch.randn(1, 1, constants.CNN_FRAMES_OUT, 32)
        base_b = torch.randn(1, 1, constants.CNN_FRAMES_OUT, 32)
        motif_a = base_a + 0.1 * torch.randn(1, 16, constants.CNN_FRAMES_OUT, 32)
        motif_b = base_b + 0.1 * torch.randn(1, 16, constants.CNN_FRAMES_OUT, 32)
        song = torch.cat([motif_a, motif_b, motif_a], dim=1)
        beat_ctx, _ = audio_context.extract_audio_context(song)
        # Channel 11 is causal_motif_max (j <= t - 4); repeated motif_a at [32:48] matches [0:16].
        causal_motif = beat_ctx[0, :, 11]
        self.assertGreater(float(causal_motif[32:48].mean().item()), 0.8)
        # Channel 12 is future_motif_max (j >= t + 4); first motif_a [0:16] matches [32:48].
        future_motif = beat_ctx[0, :, 12]
        self.assertGreater(float(future_motif[0:16].mean().item()), 0.8)
        # Channel 14 is foote_nov_w4; boundary at beat 16 exceeds interior [6:12].
        foote_w4 = beat_ctx[0, :, 14]
        self.assertGreater(
            float(foote_w4[16].item()), float(foote_w4[6:12].mean().item())
        )

        # Transient beat vs steady beat: sharp jump at frame 12 yields higher beat_flux_max.
        steady = torch.ones(1, 2, constants.CNN_FRAMES_OUT, 16)
        steady[0, 1, 12:, :] = -1.0
        b_flux, s_flux = audio_context.extract_audio_context(steady)
        self.assertGreater(float(b_flux[0, 1, 5].item()), float(b_flux[0, 0, 5].item()))
        self.assertGreater(float(s_flux[0, 1, 12, 0].item()), 0.5)

    def test_resolve_beat_mask_and_masked_song_progress(self) -> None:
        audio = torch.zeros(1, 64, constants.CNN_FRAMES_OUT, 8)
        m_default, hint_default = audio_context.resolve_beat_mask_with_hint(
            {"audio": audio}, audio
        )
        self.assertTrue(hint_default)
        self.assertTrue(bool(m_default.all().item()))

        sp = torch.zeros(1, 64, 2)
        sp[:, :40, 0] = 0.5
        sp[:, :40, 1] = 0.5
        m_sp, hint_sp = audio_context.resolve_beat_mask_with_hint(
            {"audio": audio, "song_progress": sp}, audio
        )
        self.assertFalse(hint_sp)
        self.assertEqual(int(m_sp.sum().item()), 40)

        explicit_mask = torch.zeros(1, 64, dtype=torch.float32)
        explicit_mask[:, :12] = 1.0
        m_exp = audio_context.resolve_beat_mask(
            {"audio": audio, "mask": explicit_mask, "song_progress": sp}, audio
        )
        self.assertEqual(int(m_exp.sum().item()), 12)

        bm_override = torch.zeros(1, 64, dtype=torch.bool)
        bm_override[:, :5] = True
        m_bm = audio_context.resolve_beat_mask(
            {
                "audio": audio,
                "beat_mask": bm_override,
                "mask": explicit_mask,
                "song_progress": sp,
            },
            audio,
        )
        self.assertEqual(int(m_bm.sum().item()), 5)

        m64 = torch.zeros(1, 64, dtype=torch.bool)
        m64[:, :40] = True
        m128 = torch.zeros(1, 128, dtype=torch.bool)
        m128[:, :40] = True
        p64 = audio_context.masked_song_progress(m64)
        p128 = audio_context.masked_song_progress(m128)
        self.assertTrue(torch.allclose(p64[:, :40], p128[:, :40], atol=0.0))
        self.assertEqual(float(p64[:, 40:].abs().max().item()), 0.0)
        self.assertEqual(
            tuple(
                audio_context.masked_song_progress(
                    torch.zeros(1, 0, dtype=torch.bool)
                ).shape
            ),
            (1, 0, 2),
        )

    def test_audio_context_fp16_chunked_and_novelty_branches(self) -> None:
        from unittest import mock

        # 4D float16 chunked dot products (n_total_sub > chunk_sub with tiny feat_dim=2)
        x_f16 = torch.randn(1, 140, 2, 2, dtype=torch.float16)
        b_f16, s_f16, nov_f16 = audio_context.extract_audio_context_and_novelty(
            x_f16, beat_mask=None
        )
        self.assertEqual(b_f16.shape, (1, 140, audio_context.BEAT_CONTEXT_DIM))
        self.assertEqual(s_f16.shape, (1, 140, 2, audio_context.SUBBEAT_CONTEXT_DIM))
        self.assertEqual(nov_f16.shape, (1, 140, audio_context.NOVELTY_CONTEXT_DIM))

        # n_total_sub == 1 (1 beat, 1 frame)
        b1, s1, n1 = audio_context.extract_audio_context_and_novelty(
            torch.randn(1, 1, 1, 2, dtype=torch.float32)
        )
        self.assertEqual(b1.shape, (1, 1, audio_context.BEAT_CONTEXT_DIM))
        self.assertEqual(s1.shape, (1, 1, 1, audio_context.SUBBEAT_CONTEXT_DIM))
        self.assertEqual(n1.shape, (1, 1, audio_context.NOVELTY_CONTEXT_DIM))

        # n_beats == 0 novelty
        self.assertEqual(
            audio_context.extract_acoustic_novelty(
                torch.empty(1, 0, 2, 2), torch.empty(1, 0, dtype=torch.bool)
            ).shape,
            (1, 0, audio_context.NOVELTY_CONTEXT_DIM),
        )

        # TPU fallback branch in extract_audio_context_and_novelty
        with mock.patch.object(
            audio_context.runtime, "is_tpu_device", return_value=True, autospec=True
        ):
            bt, st, nt = audio_context.extract_audio_context_and_novelty(
                torch.randn(1, 4, 2, 2)
            )
            self.assertEqual(bt.shape[1], 4)
            self.assertEqual(st.shape[1], 4)
            self.assertEqual(nt.shape[1], 4)

        # 5D large tensor triggers chunked 5D paths (real CUDA when available; CPU-backed fake device tag on CPU CI)
        from collections.abc import Callable
        from typing import Any

        class _FakeCudaTagTensor(torch.Tensor):
            @staticmethod
            def __new__(cls, data: torch.Tensor) -> _FakeCudaTagTensor:
                return torch.Tensor._make_subclass(cls, data, False)  # type: ignore[return-value]

            @property
            def device(self) -> torch.device:  # type: ignore[override]
                return torch.device("cuda", 0)

            @classmethod
            def __torch_function__(
                cls,
                func: Callable[..., Any],
                types: tuple[type, ...],
                args: tuple[Any, ...] = (),
                kwargs: dict[str, Any] | None = None,
            ) -> Any:
                def _unwrap(obj: Any) -> Any:
                    if isinstance(obj, cls):
                        return obj.as_subclass(torch.Tensor)
                    if isinstance(obj, torch.device) and obj.type == "cuda":
                        return torch.device("cpu")
                    if isinstance(obj, list):
                        return [_unwrap(x) for x in obj]
                    if isinstance(obj, tuple):
                        return tuple(_unwrap(x) for x in obj)
                    return obj

                u_args = _unwrap(args)
                u_kwargs = {k: _unwrap(v) for k, v in (kwargs or {}).items()}
                res = func(*u_args, **u_kwargs)
                if func is torch.Tensor.__getitem__ and isinstance(res, torch.Tensor):
                    return cls(res)
                return res

        def _run_5d_and_cpu_parity(use_fake_cuda: bool) -> None:
            def _wrap(t: torch.Tensor) -> torch.Tensor:
                return _FakeCudaTagTensor(t) if use_fake_cuda else t.to("cuda")

            real_zeros = torch.zeros

            def _zeros_cpu(*args: Any, **kwargs: Any) -> torch.Tensor:
                if (
                    isinstance(kwargs.get("device"), torch.device)
                    and kwargs["device"].type == "cuda"
                ):
                    kwargs = dict(kwargs)
                    kwargs["device"] = torch.device("cpu")
                return real_zeros(*args, **kwargs)

            import contextlib

            cm = (
                mock.patch.object(torch, "zeros", side_effect=_zeros_cpu, autospec=True)
                if use_fake_cuda
                else contextlib.nullcontext()
            )
            with cm:
                x5 = _wrap(torch.zeros(1, 40, 24, 4, 1050, dtype=torch.float16))
                bm5 = _wrap(torch.ones(1, 40, dtype=torch.bool))
                nov5 = audio_context.extract_acoustic_novelty(x5, bm5)
                self.assertEqual(nov5.shape, (1, 40, audio_context.NOVELTY_CONTEXT_DIM))
                b5, s5 = audio_context.extract_audio_context(x5, bm5)
                self.assertEqual(b5.shape, (1, 40, audio_context.BEAT_CONTEXT_DIM))
                self.assertEqual(
                    s5.shape, (1, 40, 24, audio_context.SUBBEAT_CONTEXT_DIM)
                )
                # Also cover >1 chunk (chunk_beats=128) on 5D CUDA + n_total_sub==1
                x5_multi = _wrap(torch.zeros(1, 130, 16, 4, 500, dtype=torch.float16))
                bm5_multi = _wrap(torch.ones(1, 130, dtype=torch.bool))
                b5m, _ = audio_context.extract_audio_context(x5_multi, bm5_multi)
                self.assertEqual(b5m.shape[1], 130)
                # 5D non-logmel single-subbeat tensor (>4M numel) triggers chunked 5D n_total_sub==1 (426->440, 451-454)
                b5_1, s5_1 = audio_context.extract_audio_context(
                    _wrap(torch.zeros(1, 1, 1, 2001, 2000, dtype=torch.float16)),
                    _wrap(torch.ones(1, 1, dtype=torch.bool)),
                )
                self.assertEqual(b5_1.shape[1], 1)
                self.assertEqual(s5_1.shape[1:3], (1, 1))

        # CPU-only branches (never gated on torch.cuda.is_available())
        # 4D extract_acoustic_novelty (890-900) + extract_audio_context_and_novelty w/ explicit mask & 0 beats (809, 811-813)
        nov4 = audio_context.extract_acoustic_novelty(
            torch.randn(1, 4, 2, 4, dtype=torch.float32),
            torch.ones(1, 4, dtype=torch.bool),
        )
        self.assertEqual(nov4.shape, (1, 4, audio_context.NOVELTY_CONTEXT_DIM))
        b_m, s_m, n_m = audio_context.extract_audio_context_and_novelty(
            torch.randn(1, 4, 2, 4, dtype=torch.float32),
            torch.ones(1, 4, dtype=torch.bool),
        )
        self.assertEqual(b_m.shape[1], 4)
        self.assertEqual(s_m.shape[1], 4)
        self.assertEqual(n_m.shape[1], 4)
        b_0, s_0, n_0 = audio_context.extract_audio_context_and_novelty(
            torch.zeros(1, 0, 2, 4, dtype=torch.float32),
            torch.zeros(1, 0, dtype=torch.bool),
        )
        self.assertEqual((b_0.shape[1], s_0.shape[1], n_0.shape[1]), (0, 0, 0))
        # 3D invalid shape raises ValueError
        with self.assertRaises(ValueError):
            audio_context.extract_audio_context(
                torch.zeros(1, 4, 8), torch.ones(1, 4, dtype=torch.bool)
            )
        # Compiling fp16 branch on 4D tensor (321)
        with mock.patch.object(
            torch.compiler, "is_compiling", return_value=True, autospec=True
        ):
            bc, _, _ = audio_context.extract_audio_context_and_novelty(
                torch.ones(1, 4, 2, 4, dtype=torch.float16),
                torch.ones(1, 4, dtype=torch.bool),
            )
            self.assertEqual(bc.shape[1], 4)
        # Chunked fp16 tail of length 1 (129 beats * 1 frame = 128 + 1) covers 312->318
        b_tail, _, _ = audio_context.extract_audio_context_and_novelty(
            torch.randn(1, 129, 1, 2, dtype=torch.float16)
        )
        self.assertEqual(b_tail.shape[1], 129)

        _run_5d_and_cpu_parity(use_fake_cuda=not torch.cuda.is_available())
