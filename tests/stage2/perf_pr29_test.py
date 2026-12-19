from __future__ import annotations

import logging
import types
import unittest
from collections.abc import Iterator
from unittest import mock

import torch

from stepcovnet import runtime
from stepcovnet.baselines.ddcl import models as ddcl_models
from stepcovnet.stage2 import config, constants, evaluation, models
from stepcovnet.stage2.models.families import gla as gla_model


def _reference_convlstm_forward(
    mod: ddcl_models.ConvLSTM2d, inputs: torch.Tensor
) -> torch.Tensor:
    batch_size, seq_len = int(inputs.shape[0]), int(inputs.shape[1])
    steps = range(seq_len - 1, -1, -1) if mod.go_backwards else range(seq_len)
    h_state: torch.Tensor | None = None
    c_state: torch.Tensor | None = None
    outputs: list[torch.Tensor] = []
    for t_idx in steps:
        x_conv = mod.input_conv(inputs[:, t_idx])
        if h_state is None or c_state is None:
            h_state = torch.zeros(
                (batch_size, mod.out_channels, x_conv.shape[2], x_conv.shape[3]),
                dtype=x_conv.dtype,
                device=x_conv.device,
            )
            c_state = torch.zeros_like(h_state)
        gates = x_conv + mod.recurrent_conv(h_state)
        i_gate, f_gate, c_cand, o_gate = gates.chunk(4, dim=1)
        c_state = torch.sigmoid(f_gate) * c_state + torch.sigmoid(i_gate) * torch.tanh(
            c_cand
        )
        h_state = torch.sigmoid(o_gate) * torch.tanh(c_state)
        outputs.append(h_state)
    return torch.stack(outputs, dim=1)


def _build_small_ddcl_cfg(
    *, audio_type: str = constants.AUDIO_TYPE_MERT
) -> config.SelectionExperimentConfig:
    return config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="unused.json",
            audio_feature_type=audio_type,
            audio_radius=2,
            context_len=16,
            ddcl_audio_steps=4,
            ddcl_target_steps=4,
            use_beat_phase=True,
            use_hold_state_input=True,
            use_panel_recency_input=True,
            use_density_input=True,
            use_difficulty_input=True,
            use_mert_accent_input=True,
            use_motif_input=True,
            motif_version=3,
            motif_top_k=4,
            use_motif_v3_prev_cont=True,
            use_motif_v3_rhythm_context=True,
            use_future_rhythm_lookahead=True,
            use_foot_stance_input=True,
            use_sustain_to_next_input=True,
            batch_size=2,
        ),
        model=config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_DDCL,
            mert_dim=16,
            lstm_units=32,
            lstm_layers=2,
            lstm_dropout=0.0,
            fc_dims=(32, 16),
            fc_dropout=0.0,
            use_ddcl_future_rhythm=True,
            use_ddcl_target_aux_skip=True,
            ddcl_target_aux_skip_dim=16,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            motif_v3_dim=8,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_causal_song_memory=True,
            causal_song_memory_dim=8,
            use_k4_equivariant_head=True,
            mtp_horizons=2,
        ),
        run=config.SelectionRunConfig(),
    )


class PerfPr29Test(unittest.TestCase):
    def test_convlstm2d_vectorized_input_parity_and_grads(self) -> None:
        torch.manual_seed(7)
        for go_backwards in (False, True):
            mod = ddcl_models.ConvLSTM2d(3, 4, (3, 3), go_backwards=go_backwards)
            x = torch.randn(2, 5, 3, 7, 9, requires_grad=True)
            x_ref = x.detach().clone().requires_grad_(True)

            out = mod(x)
            out_ref = _reference_convlstm_forward(mod, x_ref)
            self.assertTrue(torch.allclose(out, out_ref, atol=1e-5, rtol=1e-5))

            out.sum().backward()
            grad_opt = [
                p.grad.detach().clone() for p in mod.parameters() if p.grad is not None
            ]
            mod.zero_grad()
            out_ref.sum().backward()
            grad_ref = [
                p.grad.detach().clone() for p in mod.parameters() if p.grad is not None
            ]
            assert x.grad is not None and x_ref.grad is not None
            self.assertTrue(torch.allclose(x.grad, x_ref.grad, atol=1e-5, rtol=1e-5))
            for g_o, g_r in zip(grad_opt, grad_ref, strict=True):
                self.assertTrue(torch.allclose(g_o, g_r, atol=1e-5, rtol=1e-5))

    def test_gla_tril_buffer_non_persistent_and_recurrent_parity(self) -> None:
        torch.manual_seed(11)
        for chunk_size in (16, 32, 64):
            attn = gla_model.ChunkedGatedLinearAttention(
                d_model=32, n_heads=4, chunk_size=chunk_size, dropout=0.0
            )
            self.assertNotIn("_tril_mask", attn.state_dict())
            # Old checkpoints have no _tril_mask key and must load strictly.
            attn_copy = gla_model.ChunkedGatedLinearAttention(
                d_model=32, n_heads=4, chunk_size=chunk_size, dropout=0.0
            )
            attn_copy.load_state_dict(attn.state_dict(), strict=True)

            x = torch.randn(2, 70, 32)
            mask = torch.ones((2, 70), dtype=torch.bool)
            mask[1, 55:] = False
            with torch.no_grad():
                y_chunk = attn(x, valid_mask=mask)
                y_rec = attn.forward_recurrent(x, valid_mask=mask)
            self.assertTrue(torch.allclose(y_chunk, y_rec, atol=1e-4, rtol=1e-4))

    def test_ddcl_multi_target_parity_and_no_dynamo_recompiles(self) -> None:
        torch.manual_seed(23)
        cfg = _build_small_ddcl_cfg()
        model = models.build_selection_model(cfg)
        assert isinstance(model, models.DdclSelectionModel)
        model.eval()

        b, ctx, k_tgt, aud_s, k_m = 2, 16, 4, 4, 4
        prev_tokens = torch.randint(1, constants.VOCAB_SIZE, (b, ctx))
        aux = torch.randn(b, ctx, model.aux_dim)
        past_audio = torch.randn(b, k_tgt, aud_s, 2, 16)
        future_audio = torch.randn(b, k_tgt, aud_s, 2, 16)
        future_rhythm = torch.randn(b, k_tgt, aud_s, constants.DDCL_FUTURE_RHYTHM_DIM)
        cand_feats = torch.randn(b, k_tgt, k_m, constants.MOTIF_V3_CAND_PLUS_DIM)
        cand_targets = torch.randint(0, constants.VOCAB_SIZE, (b, k_tgt, k_m, 4))
        cand_valid = torch.ones((b, k_tgt, k_m), dtype=torch.bool)

        with torch.no_grad():
            out_k = model(
                prev_tokens,
                aux,
                past_audio=past_audio,
                future_audio=future_audio,
                future_rhythm=future_rhythm,
                motif_cand_feats=cand_feats,
                motif_cand_targets=cand_targets,
                motif_cand_valid=cand_valid,
                return_future=True,
                target_steps=k_tgt,
            )
            self.assertEqual(
                tuple(out_k["logits"].shape), (b, k_tgt, constants.N_ARROW_CLASSES)
            )
            self.assertEqual(len(out_k["future_logits"]), 2)
            # Final target position must match single-step k_tgt=1 forward exactly.
            out_1 = model(
                prev_tokens,
                aux,
                past_audio=past_audio[:, -1],
                future_audio=future_audio[:, -1],
                future_rhythm=future_rhythm[:, -1],
                motif_cand_feats=cand_feats[:, -1],
                motif_cand_targets=cand_targets[:, -1],
                motif_cand_valid=cand_valid[:, -1],
                return_future=True,
            )
            self.assertTrue(
                torch.allclose(out_k["logits"][:, -1], out_1["logits"], atol=1e-5)
            )

        if hasattr(torch, "compile"):
            try:
                compiled = torch.compile(model, backend="eager")
            except (RuntimeError, TypeError):
                return
            dynamo_log = logging.getLogger("torch._dynamo")
            records: list[str] = []

            class _Capture(logging.Handler):
                def emit(self, record: logging.LogRecord) -> None:
                    records.append(record.getMessage())

            handler = _Capture()
            dynamo_log.addHandler(handler)
            try:
                with torch.no_grad():
                    for _step in range(4):
                        _ = compiled(
                            prev_tokens,
                            aux,
                            past_audio=past_audio,
                            future_audio=future_audio,
                            future_rhythm=future_rhythm,
                            motif_cand_feats=cand_feats,
                            motif_cand_targets=cand_targets,
                            motif_cand_valid=cand_valid,
                            return_future=True,
                            target_steps=k_tgt,
                        )
            finally:
                dynamo_log.removeHandler(handler)
            self.assertFalse(any("recompile_limit" in msg for msg in records))

    def test_configure_cuda_perf_and_compile_kwargs(self) -> None:
        cpu_dev = torch.device("cpu")
        self.assertFalse(runtime.configure_cuda_performance(cpu_dev))
        orig_det = torch.backends.cudnn.deterministic
        orig_bench = torch.backends.cudnn.benchmark
        try:
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = False
            with (
                mock.patch("torch.cuda.is_available", return_value=True, autospec=True),
                mock.patch(
                    "torch.cuda.get_device_capability",
                    return_value=(7, 5),
                    autospec=True,
                ),
            ):
                applied_tf32 = runtime.configure_cuda_performance(
                    torch.device("cuda:0")
                )
                self.assertFalse(applied_tf32)
                self.assertTrue(torch.backends.cudnn.benchmark)

            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            with (
                mock.patch("torch.cuda.is_available", return_value=True, autospec=True),
                mock.patch(
                    "torch.cuda.get_device_capability",
                    return_value=(8, 0),
                    autospec=True,
                ),
            ):
                applied_tf32 = runtime.configure_cuda_performance(
                    torch.device("cuda:0")
                )
                self.assertTrue(applied_tf32)
                self.assertFalse(torch.backends.cudnn.benchmark)
        finally:
            torch.backends.cudnn.deterministic = orig_det
            torch.backends.cudnn.benchmark = orig_bench

        mod = torch.nn.Linear(4, 4)
        with mock.patch("torch.compile", return_value=mod, autospec=True) as m_compile:
            runtime.compile_for_device(mod, cpu_dev, enable=True)
            m_compile.assert_called_once_with(mod)
        with mock.patch("torch.compile", return_value=mod, autospec=True) as m_compile:
            runtime.compile_for_device(
                mod, torch.device("cuda:0"), enable=True, dynamic=True
            )
            m_compile.assert_called_once_with(mod, dynamic=True)

    def test_dual_ema_cache_scaling_and_prefetch_iter(self) -> None:
        self.assertEqual(
            evaluation._resolve_dual_ema_cache_bytes(torch.device("cpu")),
            evaluation._DUAL_EMA_HOST_CACHE_BYTES,
        )
        with mock.patch(
            "torch.cuda.get_device_properties",
            return_value=types.SimpleNamespace(total_memory=40 * 1024**3),
            autospec=True,
        ):
            self.assertEqual(
                evaluation._resolve_dual_ema_cache_bytes(torch.device("cuda:0")),
                evaluation._DUAL_EMA_MAX_CUDA_CACHE_BYTES,
            )
        with mock.patch(
            "torch.cuda.get_device_properties",
            return_value=types.SimpleNamespace(total_memory=8 * 1024**3),
            autospec=True,
        ):
            self.assertEqual(
                evaluation._resolve_dual_ema_cache_bytes(torch.device("cuda:0")),
                512 * 1024**2,
            )

        self.assertEqual(
            list(evaluation._prefetch_iter(range(10), maxsize=2)), list(range(10))
        )

        # Verify early termination stops clean without hanging.
        it = evaluation._prefetch_iter(range(1000), maxsize=2)
        assert isinstance(it, types.GeneratorType)
        first = next(it)
        self.assertEqual(first, 0)
        it.close()

        def _failing() -> Iterator[int]:
            yield 1
            raise ValueError("boom_in_producer")

        with self.assertRaisesRegex(ValueError, "boom_in_producer"):
            list(evaluation._prefetch_iter(_failing(), maxsize=2))
