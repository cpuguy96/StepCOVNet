from __future__ import annotations

import functools
import types
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.stage2 import config, constants, evaluation, models
from tests.stage2._ddcl_gpu_eval_helpers import (
    _make_chart,
    _make_ddcl_exp,
    _run_dispatch_with_capture,
)


class DdclGpuEvalTest(unittest.TestCase):
    """Unit tests for PR #41 GPU-side unfold DDCL validation and dual-EMA parity."""

    def test_ddcl_unfold_input_and_output_parity_mert_all_features(self) -> None:
        """Unfold path matches legacy inputs and logits < 1e-5 across corruptions."""
        torch.manual_seed(4101)
        exp = _make_ddcl_exp(
            model_type=constants.MODEL_TYPE_DDCL,
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            context_len=8,
            ddcl_audio_steps=4,
        )
        model = models.build_selection_model(exp).eval()
        rng = np.random.default_rng(7)
        # Mixed lengths: n < k_steps (3), n < ctx (6), n == ctx (8), n > step_bs (15).
        lengths = [3, 6, 8, 15]
        charts = [
            _make_chart(
                f"s_{i}",
                ln,
                100 + i,
                song_audio=rng.normal(0.0, 1.0, size=(100, 16)).astype(np.float32),
            )
            for i, ln in enumerate(lengths)
        ]
        # Force ddcl_batch_size=16 with m_cnt=4 -> step_bs=4 (< chart lengths 6, 8, 15).
        for corr in (
            constants.GROUNDING_NONE,
            constants.GROUNDING_SHUFFLE,
            constants.GROUNDING_ZEROS,
        ):
            fin_u, m0_u, cap_u = _run_dispatch_with_capture(
                model,
                charts,
                exp,
                use_unfold=True,
                k4_tta=True,
                audio_corruption=corr,
                ddcl_batch_size=16,
            )
            # Also test single-chart chunking vs legacy single-chunk parity on inputs.
            fin_l, m0_l, _ = _run_dispatch_with_capture(
                model,
                charts,
                exp,
                use_unfold=False,
                k4_tta=True,
                audio_corruption=corr,
                ddcl_batch_size=16,
            )
            for a, b in zip(fin_u, fin_l, strict=True):
                self.assertLessEqual(float(np.max(np.abs(a - b))), 1e-5)
            for a, b in zip(m0_u, m0_l, strict=True):
                self.assertLessEqual(float(np.max(np.abs(a - b))), 1e-5)

            # Verify input tensor parity directly per chart with ddcl_batch_size=1024
            # (so both paths evaluate 1 full chart per batch in identical mode order).
            for ch_one in charts:
                fin_1u, _, cap_1u = _run_dispatch_with_capture(
                    model,
                    [ch_one],
                    exp,
                    use_unfold=True,
                    k4_tta=True,
                    audio_corruption=corr,
                    ddcl_batch_size=1024,
                )
                fin_1l, _, cap_1l = _run_dispatch_with_capture(
                    model,
                    [ch_one],
                    exp,
                    use_unfold=False,
                    k4_tta=True,
                    audio_corruption=corr,
                    ddcl_batch_size=1024,
                )
                self.assertEqual(set(cap_1u.keys()), set(cap_1l.keys()))
                for key in cap_1u:
                    t_u = torch.cat(cap_1u[key], dim=0)
                    t_l = torch.cat(cap_1l[key], dim=0)
                    self.assertEqual(t_u.shape, t_l.shape)
                    if t_u.dtype.is_floating_point:
                        self.assertLessEqual(
                            float((t_u - t_l).abs().max().item()), 1e-6
                        )
                    else:
                        self.assertTrue(torch.equal(t_u, t_l))
                self.assertLessEqual(float(np.max(np.abs(fin_1u[0] - fin_1l[0]))), 1e-5)

    def test_k4_ddcl_attn_unfold_parity_and_low_vram_batch_cap(self) -> None:
        """K4StreamDdclSelectionModel w/ ddcl_attn_layers=2 parity & <20GiB cap."""
        torch.manual_seed(4102)
        exp = _make_ddcl_exp(
            model_type=constants.MODEL_TYPE_K4_DDCL,
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            context_len=8,
            ddcl_audio_steps=4,
            ddcl_attn_layers=2,
            ddcl_attn_heads=8,
        )
        model = models.build_selection_model(exp).eval()
        rng = np.random.default_rng(19)
        charts = [
            _make_chart(
                f"k4_{i}",
                ln,
                200 + i,
                song_audio=rng.normal(0.0, 1.0, size=(80, 16)).astype(np.float32),
            )
            for i, ln in enumerate([5, 11])
        ]
        fin_u, m0_u, _ = _run_dispatch_with_capture(
            model, charts, exp, use_unfold=True, k4_tta=False, ddcl_batch_size=4
        )
        fin_l, m0_l, _ = _run_dispatch_with_capture(
            model, charts, exp, use_unfold=False, k4_tta=False, ddcl_batch_size=4
        )
        for a, b in zip(fin_u, fin_l, strict=True):
            self.assertLessEqual(float(np.max(np.abs(a - b))), 1e-5)
        for a, b in zip(m0_u, m0_l, strict=True):
            self.assertLessEqual(float(np.max(np.abs(a - b))), 1e-5)

        # Verify #1249 low-VRAM (<20 GiB) cap for k4_ddcl with ddcl_attn_layers > 0.
        cuda_dev = torch.device("cuda", 0)
        mc_no_attn = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_DDCL,
            lstm_units=128,
            ddcl_attn_layers=0,
        )
        with (
            mock.patch("torch.cuda.is_available", return_value=True, autospec=True),
            mock.patch(
                "torch.cuda.get_device_properties",
                return_value=types.SimpleNamespace(total_memory=15 * (1024**3)),
                autospec=True,
            ),
        ):
            self.assertEqual(
                evaluation._resolve_ddcl_eval_batch_size(
                    cuda_dev, None, model_config=exp.model
                ),
                256,
            )
            self.assertEqual(
                evaluation._resolve_ddcl_eval_batch_size(
                    cuda_dev, None, model_config=mc_no_attn
                ),
                1024,
            )
            self.assertEqual(
                evaluation._resolve_ddcl_eval_batch_size(
                    cuda_dev, 512, model_config=exp.model
                ),
                512,
            )
        with (
            mock.patch("torch.cuda.is_available", return_value=True, autospec=True),
            mock.patch(
                "torch.cuda.get_device_properties",
                return_value=types.SimpleNamespace(total_memory=40 * (1024**3)),
                autospec=True,
            ),
        ):
            self.assertEqual(
                evaluation._resolve_ddcl_eval_batch_size(
                    cuda_dev, None, model_config=exp.model
                ),
                1024,
            )
        mc_wide_no_attn = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_DDCL,
            lstm_units=2048,
            ddcl_attn_layers=0,
        )
        mc_wide_1024 = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_DDCL,
            lstm_units=1024,
            ddcl_attn_layers=0,
        )
        with (
            mock.patch("torch.cuda.is_available", return_value=True, autospec=True),
            mock.patch(
                "torch.cuda.get_device_properties",
                return_value=types.SimpleNamespace(total_memory=8 * (1024**3)),
                autospec=True,
            ),
        ):
            self.assertEqual(
                evaluation._resolve_ddcl_eval_batch_size(
                    cuda_dev, None, model_config=exp.model
                ),
                64,
            )
            self.assertEqual(
                evaluation._resolve_ddcl_eval_batch_size(
                    cuda_dev, None, model_config=mc_wide_no_attn
                ),
                64,
            )
            self.assertEqual(
                evaluation._resolve_ddcl_eval_batch_size(
                    cuda_dev, None, model_config=mc_wide_1024
                ),
                64,
            )
            self.assertEqual(
                evaluation._resolve_ddcl_eval_batch_size(
                    cuda_dev, None, model_config=mc_no_attn
                ),
                1024,
            )
        with (
            mock.patch("torch.cuda.is_available", return_value=True, autospec=True),
            mock.patch(
                "torch.cuda.get_device_properties",
                return_value=types.SimpleNamespace(total_memory=15 * (1024**3)),
                autospec=True,
            ),
        ):
            self.assertEqual(
                evaluation._resolve_ddcl_eval_batch_size(
                    cuda_dev, None, model_config=mc_wide_no_attn
                ),
                256,
            )
        with (
            mock.patch("torch.cuda.is_available", return_value=True, autospec=True),
            mock.patch(
                "torch.cuda.get_device_properties",
                side_effect=RuntimeError("mock prop error"),
                autospec=True,
            ),
        ):
            self.assertEqual(
                evaluation._resolve_ddcl_eval_batch_size(
                    cuda_dev, None, model_config=mc_wide_no_attn
                ),
                256,
            )

    def test_dual_ema_unfold_superchunks_parity(self) -> None:
        """evaluate_selection_charts_with_ema matches exact between unfold & legacy."""
        torch.manual_seed(4103)
        exp = _make_ddcl_exp(
            model_type=constants.MODEL_TYPE_DDCL,
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            context_len=8,
            ddcl_audio_steps=4,
        )
        model = models.build_selection_model(exp).eval()
        ema = runtime.ModelEMA(model, momentum=0.9)
        for p in model.parameters():
            with torch.no_grad():
                p.add_(0.05)

        rng = np.random.default_rng(29)
        charts = [
            _make_chart(
                f"ema_{i}",
                ln,
                300 + i,
                song_audio=rng.normal(0.0, 1.0, size=(100, 16)).astype(np.float32),
                difficulty="hard" if i % 2 == 0 else "medium",
            )
            for i, ln in enumerate([4, 8, 13, 19])
        ]

        orig_dispatch = evaluation._dispatch_ddcl_charts_flattened
        with (
            mock.patch.object(
                evaluation,
                "_resolve_dual_ema_cache_bytes",
                return_value=4096,
                autospec=True,
            ),
            mock.patch.object(
                evaluation,
                "_dispatch_ddcl_charts_flattened",
                side_effect=functools.partial(orig_dispatch, _use_unfold_path=True),
                autospec=True,
            ),
        ):
            raw_u, ema_u = evaluation.evaluate_selection_charts_with_ema(
                model,
                charts,
                exp,
                ema=ema,
                device=torch.device("cpu"),
                k4_tta=True,
                k4_tta_keep_step0=True,
                eval_chart_batch_size=8,
            )

        with (
            mock.patch.object(
                evaluation,
                "_resolve_dual_ema_cache_bytes",
                return_value=4096,
                autospec=True,
            ),
            mock.patch.object(
                evaluation,
                "_dispatch_ddcl_charts_flattened",
                side_effect=functools.partial(orig_dispatch, _use_unfold_path=False),
                autospec=True,
            ),
        ):
            raw_l, ema_l = evaluation.evaluate_selection_charts_with_ema(
                model,
                charts,
                exp,
                ema=ema,
                device=torch.device("cpu"),
                k4_tta=True,
                k4_tta_keep_step0=True,
                eval_chart_batch_size=8,
            )

        for rep_u, rep_l in ((raw_u, raw_l), (ema_u, ema_l)):
            for k in ("loss", "top1_acc", "hold_acc", "jump_acc", "arrow_dist_match"):
                self.assertAlmostEqual(
                    float(rep_u["micro"][k]), float(rep_l["micro"][k]), places=5
                )
            for k in ("loss", "top1_acc", "hold_acc"):
                self.assertAlmostEqual(
                    float(rep_u["macro"][k]), float(rep_l["macro"][k]), places=5
                )

    def test_ddcl_unfold_parity_audio_none_and_mel(self) -> None:
        """Unfold path matches legacy across AUDIO_TYPE_NONE and AUDIO_TYPE_MEL."""
        torch.manual_seed(4104)
        exp_none = _make_ddcl_exp(
            model_type=constants.MODEL_TYPE_DDCL,
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=6,
            ddcl_audio_steps=4,
            use_future_rhythm=True,
        )
        m_none = models.build_selection_model(exp_none).eval()
        charts_none = [
            _make_chart(f"none_{i}", ln, 400 + i) for i, ln in enumerate([3, 9])
        ]
        fin_nu, m0_nu, _ = _run_dispatch_with_capture(
            m_none,
            charts_none,
            exp_none,
            use_unfold=True,
            k4_tta=False,
            ddcl_batch_size=4,
        )
        fin_nl, m0_nl, _ = _run_dispatch_with_capture(
            m_none,
            charts_none,
            exp_none,
            use_unfold=False,
            k4_tta=False,
            ddcl_batch_size=4,
        )
        for a, b in zip(fin_nu + m0_nu, fin_nl + m0_nl, strict=True):
            self.assertLessEqual(float(np.max(np.abs(a - b))), 1e-5)

        for use_cnn in (False, True):
            torch.manual_seed(4105 + int(use_cnn))
            exp_mel = _make_ddcl_exp(
                model_type=constants.MODEL_TYPE_DDCL,
                audio_feature_type=constants.AUDIO_TYPE_MEL,
                audio_radius=3,
                context_len=6,
                ddcl_audio_steps=4,
                use_cnn_audio=use_cnn,
                use_future_rhythm=True,
            )
            m_mel = models.build_selection_model(exp_mel).eval()
            rng = np.random.default_rng(37 + int(use_cnn))
            charts_mel = [
                _make_chart(
                    f"mel_{i}",
                    ln,
                    500 + i,
                    song_audio=rng.normal(
                        0.0,
                        1.0,
                        size=(250, constants.MEL_N_MELS, constants.MEL_N_CHANNELS),
                    ).astype(np.float32),
                )
                for i, ln in enumerate([3, 9])
            ]
            fin_mu, m0_mu, _ = _run_dispatch_with_capture(
                m_mel,
                charts_mel,
                exp_mel,
                use_unfold=True,
                k4_tta=True,
                ddcl_batch_size=16,
            )
            fin_ml, m0_ml, _ = _run_dispatch_with_capture(
                m_mel,
                charts_mel,
                exp_mel,
                use_unfold=False,
                k4_tta=True,
                ddcl_batch_size=16,
            )
            for a, b in zip(fin_mu + m0_mu, fin_ml + m0_ml, strict=True):
                self.assertLessEqual(float(np.max(np.abs(a - b))), 1e-5)


if __name__ == "__main__":
    unittest.main()
