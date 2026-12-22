from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.core import metrics
from stepcovnet.stage2 import config, constants, datasets, models
from stepcovnet.stage2.evaluation import batch_dispatch


def _toy_chart(n_steps: int = 5) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key="song_batch",
        difficulty="Hard",
        meter=8,
        bpm=130.0,
        density=3.0,
        times_sec=np.linspace(0.0, 1.0, n_steps, dtype=np.float64),
        beats=np.linspace(0.0, 2.0, n_steps, dtype=np.float64),
        arrow_codes=np.ones((n_steps,), dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


class BatchDispatchTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in batch_dispatch.__all__))
        for sym in batch_dispatch.__all__:
            self.assertTrue(hasattr(batch_dispatch, sym), sym)

    def test_predict_batched_and_accumulate_metrics(self) -> None:
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=6,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDC,
                lstm_units=8,
                lstm_layers=1,
            ),
            run=config.SelectionRunConfig(),
        )
        mdl = models.build_selection_model(exp).eval()
        dev = torch.device("cpu")
        charts = [_toy_chart(5), _toy_chart(4)]

        logits_list = batch_dispatch.predict_charts_logits_batched(
            mdl, charts, exp, device=dev, k4_tta=False
        )
        self.assertEqual([x.shape for x in logits_list], [(5, 256), (4, 256)])

        k4_list, m0_list = batch_dispatch.predict_charts_logits_single_and_k4_batched(
            mdl, charts, exp, device=dev, blend_mode="logits"
        )
        self.assertEqual(len(k4_list), 2)
        self.assertEqual(len(m0_list), 2)

        totals: dict[str, float] = {
            "n_steps": 0.0,
            "loss_sum": 0.0,
            "top1_hits": 0.0,
        }
        macro_lists: dict[str, list[float]] = {
            "top1_acc": [],
            "top2_acc": [],
            "hold_acc": [],
        }
        by_diff: dict[str, dict[str, float]] = {}
        batch_dispatch.accumulate_chart_eval_metrics(
            charts[0],
            logits_list[0],
            totals,
            macro_lists,
            by_diff,
            metrics.ArrowDistributionMatchMetric(),
            metrics.ArrowNoteKindDistributionMetric(),
        )
        self.assertEqual(totals["n_steps"], 5.0)
        self.assertIn("Hard", by_diff)

    def test_dispatch_charts_logits_batched_edge_cases_and_exact_k4(self) -> None:
        from unittest import mock

        exp_ddc = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=6,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDC, lstm_units=8, lstm_layers=1
            ),
            run=config.SelectionRunConfig(),
        )
        mdl_ddc = models.build_selection_model(exp_ddc).eval()
        dev = torch.device("cpu")

        # Empty charts list & invalid blend mode & TPU + dual-EMA guard
        collected: list[int] = []
        batch_dispatch.dispatch_charts_logits_batched(
            mdl_ddc,
            [],
            exp_ddc,
            device=dev,
            audio_corruption=constants.GROUNDING_NONE,
            seed=0,
            k4_tta=False,
            k4_tta_blend_mode="logits",
            k4_tta_keep_step0=True,
            precision=None,
            eval_chart_batch_size=2,
            ddcl_batch_size=None,
            tpu_itgpt_window_batch_size=2,
            on_chart_logits=lambda i, _c, _f, _m: collected.append(i),
        )
        self.assertEqual(collected, [])
        with self.assertRaises(ValueError):
            batch_dispatch.dispatch_charts_logits_batched(
                mdl_ddc,
                [_toy_chart(3)],
                exp_ddc,
                device=dev,
                audio_corruption=constants.GROUNDING_NONE,
                seed=0,
                k4_tta=True,
                k4_tta_blend_mode="invalid",
                k4_tta_keep_step0=True,
                precision=None,
                eval_chart_batch_size=2,
                ddcl_batch_size=None,
                tpu_itgpt_window_batch_size=2,
                on_chart_logits=lambda *_a: None,
            )
        ema_sw = mock.MagicMock(spec=["__enter__", "__exit__"])
        with (
            mock.patch.object(
                batch_dispatch.runtime,
                "is_tpu_device",
                return_value=True,
                autospec=True,
            ),
            self.assertRaises(ValueError),
        ):
            batch_dispatch.dispatch_charts_logits_batched(
                mdl_ddc,
                [_toy_chart(3)],
                exp_ddc,
                device=dev,
                audio_corruption=constants.GROUNDING_NONE,
                seed=0,
                k4_tta=False,
                k4_tta_blend_mode="logits",
                k4_tta_keep_step0=True,
                precision=None,
                eval_chart_batch_size=2,
                ddcl_batch_size=None,
                tpu_itgpt_window_batch_size=2,
                on_chart_logits=lambda *_a: None,
                ema_swapper=ema_sw,
                on_ema_chart_logits=lambda *_a: None,
            )

        # Only empty charts emits empty arrays to both live and EMA callbacks.
        live_emp: list[np.ndarray] = []
        ema_emp: list[np.ndarray] = []
        batch_dispatch.dispatch_charts_logits_batched(
            mdl_ddc,
            [_toy_chart(0)],
            exp_ddc,
            device=dev,
            audio_corruption=constants.GROUNDING_NONE,
            seed=0,
            k4_tta=False,
            k4_tta_blend_mode="logits",
            k4_tta_keep_step0=True,
            precision=None,
            eval_chart_batch_size=2,
            ddcl_batch_size=None,
            tpu_itgpt_window_batch_size=2,
            on_chart_logits=lambda _i, _c, f, _m: live_emp.append(f),
            ema_swapper=ema_sw,
            on_ema_chart_logits=lambda _i, _c, f, _m: ema_emp.append(f),
        )
        self.assertEqual(live_emp[0].shape, (0, 256))
        self.assertEqual(ema_emp[0].shape, (0, 256))

        # Exact K4 dedup wrapper with dual EMA on K4_ITGPT.
        exp_k4 = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=6,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_K4_ITGPT,
                d_model=32,
                n_heads=4,
                n_pre_cross_layers=1,
                n_cross_layers=0,
                n_post_cross_layers=0,
            ),
            run=config.SelectionRunConfig(),
        )
        mdl_k4 = models.build_selection_model(exp_k4).eval()
        from stepcovnet import runtime
        from stepcovnet.stage2.evaluation import eval_common

        sw_real = eval_common.EmaParamSwapper(mdl_k4, runtime.ModelEMA(mdl_k4, 0.9))
        live_k4: list[np.ndarray] = []
        ema_k4: list[np.ndarray] = []
        batch_dispatch.dispatch_charts_logits_batched(
            mdl_k4,
            [_toy_chart(3)],
            exp_k4,
            device=dev,
            audio_corruption=constants.GROUNDING_NONE,
            seed=0,
            k4_tta=True,
            k4_tta_blend_mode="probs",
            k4_tta_keep_step0=True,
            precision=None,
            eval_chart_batch_size=1,
            ddcl_batch_size=None,
            tpu_itgpt_window_batch_size=2,
            on_chart_logits=lambda _i, _c, f, _m: live_k4.append(f),
            ema_swapper=sw_real,
            on_ema_chart_logits=lambda _i, _c, f, _m: ema_k4.append(f),
        )
        self.assertEqual(live_k4[0].shape, (3, 256))
        self.assertEqual(ema_k4[0].shape, (3, 256))

    def test_dispatch_tpu_ddcl_long_itgpt_and_dual_ema_branches(self) -> None:
        from unittest import mock

        from stepcovnet import runtime
        from stepcovnet.stage2.evaluation import eval_common

        dev = torch.device("cpu")
        ch_short = _toy_chart(3)
        ch_long = _toy_chart(8)
        exp_it = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=4,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_ITGPT,
                d_model=16,
                n_heads=2,
                n_audio_layers=0,
                n_pre_cross_layers=1,
                n_cross_layers=0,
                n_post_cross_layers=1,
            ),
            run=config.SelectionRunConfig(),
        )
        mdl_it = models.build_selection_model(exp_it).eval()
        sw_it = eval_common.EmaParamSwapper(mdl_it, runtime.ModelEMA(mdl_it, 0.9))

        # Long ITGPT batched window path with dual EMA
        live_l: dict[int, np.ndarray] = {}
        ema_l: dict[int, np.ndarray] = {}
        batch_dispatch.dispatch_charts_logits_batched(
            mdl_it,
            [ch_short, ch_long],
            exp_it,
            device=dev,
            audio_corruption=constants.GROUNDING_NONE,
            seed=0,
            k4_tta=False,
            k4_tta_blend_mode="logits",
            k4_tta_keep_step0=True,
            precision=None,
            eval_chart_batch_size=2,
            ddcl_batch_size=None,
            tpu_itgpt_window_batch_size=2,
            on_chart_logits=lambda i, _c, f, _m: live_l.__setitem__(i, f),
            ema_swapper=sw_it,
            on_ema_chart_logits=lambda i, _c, f, _m: ema_l.__setitem__(i, f),
        )
        self.assertEqual(set(live_l.keys()), {0, 1})
        self.assertEqual(set(ema_l.keys()), {0, 1})

        # Single pair fallback (eval_chart_batch_size=1) with k4_tta=False + dual EMA
        live_s: list[np.ndarray] = []
        ema_s: list[np.ndarray] = []
        batch_dispatch.dispatch_charts_logits_batched(
            mdl_it,
            [ch_short],
            exp_it,
            device=dev,
            audio_corruption=constants.GROUNDING_NONE,
            seed=0,
            k4_tta=False,
            k4_tta_blend_mode="logits",
            k4_tta_keep_step0=True,
            precision=None,
            eval_chart_batch_size=1,
            ddcl_batch_size=None,
            tpu_itgpt_window_batch_size=2,
            on_chart_logits=lambda _i, _c, f, _m: live_s.append(f),
            ema_swapper=sw_it,
            on_ema_chart_logits=lambda _i, _c, f, _m: ema_s.append(f),
        )
        self.assertEqual(live_s[0].shape, (3, 256))
        self.assertEqual(ema_s[0].shape, (3, 256))

        # TPU compile + SEQ_ATTN window batch dispatch
        live_tpu: list[np.ndarray] = []
        with (
            mock.patch.object(
                batch_dispatch.runtime,
                "is_tpu_device",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                batch_dispatch.runtime,
                "compile_for_device",
                return_value=mdl_it,
                autospec=True,
            ) as spy_comp,
        ):
            batch_dispatch.dispatch_charts_logits_batched(
                mdl_it,
                [ch_short],
                exp_it,
                device=dev,
                audio_corruption=constants.GROUNDING_NONE,
                seed=0,
                k4_tta=False,
                k4_tta_blend_mode="logits",
                k4_tta_keep_step0=True,
                precision=None,
                eval_chart_batch_size=2,
                ddcl_batch_size=None,
                tpu_itgpt_window_batch_size=2,
                on_chart_logits=lambda _i, _c, f, _m: live_tpu.append(f),
            )
        spy_comp.assert_called_once()
        self.assertEqual(live_tpu[0].shape, (3, 256))

        # DDCL eff_bs > 1 path
        exp_ddcl = config.SelectionExperimentConfig(
            dataset=exp_it.dataset,
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=8,
                lstm_layers=1,
                convlstm_filters=(4, 4),
            ),
            run=exp_it.run,
        )
        mdl_ddcl = models.build_selection_model(exp_ddcl).eval()
        live_d: list[np.ndarray] = []
        batch_dispatch.dispatch_charts_logits_batched(
            mdl_ddcl,
            [ch_short],
            exp_ddcl,
            device=dev,
            audio_corruption=constants.GROUNDING_NONE,
            seed=0,
            k4_tta=False,
            k4_tta_blend_mode="logits",
            k4_tta_keep_step0=True,
            precision=None,
            eval_chart_batch_size=2,
            ddcl_batch_size=4,
            tpu_itgpt_window_batch_size=2,
            on_chart_logits=lambda _i, _c, f, _m: live_d.append(f),
        )
        self.assertEqual(live_d[0].shape, (3, 256))

        # Zero-step chart skipped by accumulate_chart_eval_metrics
        totals: dict[str, float] = {"n_steps": 0.0}
        batch_dispatch.accumulate_chart_eval_metrics(
            _toy_chart(0),
            np.zeros((0, 256), dtype=np.float32),
            totals,
            {},
            {},
            metrics.ArrowDistributionMatchMetric(),
            metrics.ArrowNoteKindDistributionMetric(),
        )
        self.assertEqual(totals["n_steps"], 0.0)

        # emit_single_pair_logits with k4_tta=True (lines 90-104)
        k4_emitted: list[tuple[int, np.ndarray, np.ndarray]] = []
        batch_dispatch.emit_single_pair_logits(
            mdl_it,
            [(0, ch_short)],
            exp_it,
            device=dev,
            audio_corruption=constants.GROUNDING_NONE,
            seed=0,
            k4_tta=True,
            k4_tta_blend_mode="logits",
            k4_tta_keep_step0=True,
            precision=None,
            ddcl_batch_size=None,
            tpu_itgpt_window_batch_size=2,
            on_chart_logits=lambda i, _c, f, m: k4_emitted.append((i, f, m)),
        )
        self.assertEqual(len(k4_emitted), 1)
        self.assertEqual(k4_emitted[0][1].shape, (3, 256))

        # Exact K4 model with dual EMA and empty chart (branches 184->180, 209->212, 217->220)
        exp_k4 = config.SelectionExperimentConfig(
            dataset=exp_it.dataset,
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_K4_ITGPT,
                d_model=32,
                n_heads=4,
                n_pre_cross_layers=1,
                n_cross_layers=0,
                n_post_cross_layers=0,
            ),
            run=exp_it.run,
        )
        mdl_k4 = models.build_selection_model(exp_k4).eval()
        sw_k4 = eval_common.EmaParamSwapper(mdl_k4, runtime.ModelEMA(mdl_k4, 0.9))
        live_k4e: list[np.ndarray] = []
        ema_k4e: list[np.ndarray] = []
        batch_dispatch.dispatch_charts_logits_batched(
            mdl_k4,
            [_toy_chart(0), ch_short],
            exp_k4,
            device=dev,
            audio_corruption=constants.GROUNDING_NONE,
            seed=0,
            k4_tta=True,
            k4_tta_blend_mode="probs",
            k4_tta_keep_step0=False,
            precision=None,
            eval_chart_batch_size=1,
            ddcl_batch_size=None,
            tpu_itgpt_window_batch_size=2,
            on_chart_logits=lambda _i, _c, f, _m: live_k4e.append(f),
            ema_swapper=sw_k4,
            on_ema_chart_logits=lambda _i, _c, f, _m: ema_k4e.append(f),
        )
        self.assertEqual(len(live_k4e), 2)
        self.assertEqual(len(ema_k4e), 2)
        # Exact K4 model with empty chart and NO ema callback (branches 184->180, 217->220)
        live_k4_no_ema: list[np.ndarray] = []
        batch_dispatch.dispatch_charts_logits_batched(
            mdl_k4,
            [_toy_chart(0), ch_short],
            exp_k4,
            device=dev,
            audio_corruption=constants.GROUNDING_NONE,
            seed=0,
            k4_tta=True,
            k4_tta_blend_mode="probs",
            k4_tta_keep_step0=False,
            precision=None,
            eval_chart_batch_size=1,
            ddcl_batch_size=None,
            tpu_itgpt_window_batch_size=2,
            on_chart_logits=lambda _i, _c, f, _m: live_k4_no_ema.append(f),
        )
        self.assertEqual(len(live_k4_no_ema), 2)


if __name__ == "__main__":
    unittest.main()
