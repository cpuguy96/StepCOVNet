from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.selection import (
    config,
    constants,
    datasets,
    evaluation,
    hold_state,
    losses,
    models,
)


class SelectionTpuStaticAndPaddedEvalTest(unittest.TestCase):
    def test_itgpt_padded_eval_window_matches_unpadded_logits(self) -> None:
        """Right-padding an ITGPT eval window to static ctx preserves valid logits."""
        torch.manual_seed(7)
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="unused.json",
                audio_feature_type="mert",
                audio_radius=2,
                context_len=16,
                use_beat_phase=True,
                use_hold_state_input=True,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_ITGPT,
                d_model=32,
                n_heads=4,
                n_audio_layers=1,
                n_pre_cross_layers=1,
                n_cross_layers=1,
                n_post_cross_layers=1,
                dropout_rate=0.0,
                audio_dropout=0.0,
                use_aligned_audio_fusion=True,
                use_factored_step_input=True,
                use_mert_attack_sustain=False,
                use_abs_pos=False,
            ),
            run=config.SelectionRunConfig(),
        )
        model = models.build_selection_model(exp)
        model.eval()
        win_len = 7
        prev = np.array([constants.START_TOKEN_ID, 1, 2, 4, 8, 3, 12], dtype=np.int64)
        aux = (
            np.random.default_rng(11)
            .normal(size=(win_len, exp.dataset.aux_dim))
            .astype(np.float32)
        )
        aud = (
            np.random.default_rng(12)
            .normal(
                size=(win_len, 2 * exp.dataset.audio_radius + 1, constants.MERT_DIM)
            )
            .astype(np.float32)
        )

        with torch.no_grad():
            unpadded = evaluation._run_itgpt_window(
                model,
                prev,
                aux,
                aud,
                ctx=16,
                device=torch.device("cpu"),
                pad_to_ctx=False,
                amp_dtype=None,
            )
            padded = evaluation._run_itgpt_window(
                model,
                prev,
                aux,
                aud,
                ctx=16,
                device=torch.device("cpu"),
                pad_to_ctx=True,
                amp_dtype=None,
            )
        self.assertEqual(unpadded.shape, (win_len, constants.N_ARROW_CLASSES))
        self.assertEqual(padded.shape, (win_len, constants.N_ARROW_CLASSES))
        np.testing.assert_allclose(padded, unpadded, atol=1e-4, rtol=1e-4)

    def test_tpu_explicit_attention_and_static_losses_match_standard_paths(self):
        """TPU explicit attention matches SDPA and masked static losses handle all-ignore."""
        from unittest import mock  # noqa: PLC0415

        from torch.nn import functional as nn_func  # noqa: PLC0415

        torch.manual_seed(13)
        q = torch.randn((2, 4, 12, 16))
        k = torch.randn((2, 4, 12, 16))
        v = torch.randn((2, 4, 12, 16))
        bias = torch.randn((1, 4, 12, 12))
        ref = nn_func.scaled_dot_product_attention(
            q, k, v, attn_mask=bias, dropout_p=0.0, is_causal=False
        )
        with mock.patch(
            "stepcovnet.selection.models.runtime.is_tpu_device", return_value=True
        ):
            tpu_out = models._tpu_or_sdpa_attention(
                q, k, v, attn_mask=bias, dropout_p=0.0, training=False
            )
        torch.testing.assert_close(tpu_out, ref, atol=1e-5, rtol=1e-5)

        logits_a = torch.randn((2, 5, constants.N_ARROW_CLASSES), requires_grad=True)
        logits_b = torch.randn((2, 5, constants.N_ARROW_CLASSES), requires_grad=True)
        all_ignored = torch.full((2, 5), -100, dtype=torch.long)
        ce_ign = losses.selection_cross_entropy(logits_a, all_ignored)
        kl_ign = losses.selection_rdrop_kl(logits_a, logits_b, all_ignored)
        paux_ign = losses.selection_panel_marginal_ce(logits_a, all_ignored)
        self.assertEqual(float(ce_ign.item()), 0.0)
        self.assertEqual(float(kl_ign.item()), 0.0)
        self.assertEqual(float(paux_ign.item()), 0.0)
        (ce_ign + kl_ign + paux_ign).backward()
        assert logits_a.grad is not None
        self.assertTrue(torch.isfinite(logits_a.grad).all())

    def test_tpu_eval_static_shapes_itgpt_mask_and_ddcl_tail_pad(self) -> None:
        """TPU eval always passes fixed valid_mask for ITGPT and pads DDCL tail batches."""
        import contextlib  # noqa: PLC0415
        from unittest import mock  # noqa: PLC0415

        torch.manual_seed(21)
        exp_itgpt = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="unused.json",
                audio_feature_type="none",
                context_len=8,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_ITGPT,
                d_model=32,
                n_heads=4,
                n_audio_layers=1,
                n_pre_cross_layers=1,
                n_cross_layers=1,
                n_post_cross_layers=1,
                dropout_rate=0.0,
                audio_dropout=0.0,
                use_abs_pos=False,
            ),
            run=config.SelectionRunConfig(),
        )
        base_itgpt = models.build_selection_model(exp_itgpt)
        base_itgpt.eval()
        seen_masks: list[tuple[torch.Tensor | None, tuple[int, ...]]] = []

        class _MaskSpy(torch.nn.Module):
            def __init__(self, inner: torch.nn.Module) -> None:
                super().__init__()
                self.inner = inner

            def forward(self, prev_tokens, aux, valid_mask=None, **kwargs):
                seen_masks.append((valid_mask, tuple(prev_tokens.shape)))
                return self.inner(prev_tokens, aux, valid_mask=valid_mask, **kwargs)

        spy = _MaskSpy(base_itgpt)
        spy.eval()
        for win_len in (5, 8):
            prev = np.full((win_len,), constants.START_TOKEN_ID, dtype=np.int64)
            aux = np.zeros((win_len, exp_itgpt.dataset.aux_dim), dtype=np.float32)
            with torch.no_grad():
                evaluation._run_itgpt_window(
                    spy,
                    prev,
                    aux,
                    None,
                    ctx=8,
                    device=torch.device("cpu"),
                    pad_to_ctx=True,
                    amp_dtype=None,
                )
        self.assertEqual(len(seen_masks), 2)
        mask_short, shape_short = seen_masks[0]
        mask_full, shape_full = seen_masks[1]
        assert mask_short is not None and mask_full is not None
        self.assertEqual(shape_short, (1, 8))
        self.assertEqual(shape_full, (1, 8))
        self.assertEqual(tuple(mask_short.shape), (1, 8))
        self.assertEqual(tuple(mask_full.shape), (1, 8))
        self.assertTrue(
            bool(mask_short[0, :5].all()) and not bool(mask_short[0, 5:].any())
        )
        self.assertTrue(bool(mask_full.all()))

        exp_ddcl = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="unused.json",
                audio_feature_type="none",
                context_len=8,
                ddcl_audio_steps=4,
                use_beat_phase=True,
                use_hold_state_input=True,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=16,
                lstm_layers=1,
                convlstm_filters=(4, 8),
                fc_dims=(32, 16),
                fc_dropout=0.0,
                lstm_dropout=0.0,
                use_ddcl_future_rhythm=True,
            ),
            run=config.SelectionRunConfig(),
        )
        ddcl_base = models.build_selection_model(exp_ddcl)
        ddcl_base.eval()
        codes = np.array([1, 2, 4, 8, 1, 2, 4, 8, 3, 12], dtype=np.int64)
        beats = np.arange(codes.size, dtype=np.float64) * 0.5
        chart = datasets.SelectionChart(
            song_key="pack/ddcl_tpu_pad",
            difficulty="challenge",
            meter=10,
            bpm=120.0,
            density=2.0,
            times_sec=beats * 0.5,
            beats=beats,
            arrow_codes=codes,
            delta_beat_prev=np.ones(codes.size, dtype=np.float32) * 0.5,
            delta_beat_next=np.ones(codes.size, dtype=np.float32) * 0.5,
            beat_phase=np.zeros(codes.size, dtype=np.float32),
            hold_states=hold_state.compute_causal_hold_states(codes),
            audio_path="",
        )
        ref_logits = evaluation.predict_chart_logits(
            ddcl_base, chart, exp_ddcl, device=torch.device("cpu"), ddcl_batch_size=4
        )
        seen_batch_sizes: list[int] = []

        class _DdclSpy(torch.nn.Module):
            def __init__(self, inner: torch.nn.Module) -> None:
                super().__init__()
                self.inner = inner

            def forward(self, prev_tokens, aux, **kwargs):
                seen_batch_sizes.append(int(prev_tokens.shape[0]))
                return self.inner(prev_tokens, aux, **kwargs)

        ddcl_spy = _DdclSpy(ddcl_base)
        ddcl_spy.eval()
        with (
            mock.patch(
                "stepcovnet.selection.evaluation.runtime.is_tpu_device",
                return_value=True,
            ),
            mock.patch(
                "stepcovnet.selection.evaluation.runtime.autocast_context",
                side_effect=lambda *_args, **_kwargs: contextlib.nullcontext(),
            ),
        ):
            tpu_logits = evaluation.predict_chart_logits(
                ddcl_spy, chart, exp_ddcl, device=torch.device("cpu"), ddcl_batch_size=4
            )
        self.assertEqual(seen_batch_sizes, [4, 4, 4])
        self.assertEqual(tpu_logits.shape, ref_logits.shape)
        np.testing.assert_allclose(tpu_logits, ref_logits, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
