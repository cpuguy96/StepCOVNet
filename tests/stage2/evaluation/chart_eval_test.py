from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.stage2 import config, constants, datasets, models
from stepcovnet.stage2.evaluation import chart_eval


def _toy_chart(n_steps: int = 5) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key="song_chart",
        difficulty="Challenge",
        meter=10,
        bpm=150.0,
        density=4.0,
        times_sec=np.linspace(0.0, 1.0, n_steps, dtype=np.float64),
        beats=np.linspace(0.0, 2.0, n_steps, dtype=np.float64),
        arrow_codes=np.ones((n_steps,), dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


class ChartEvalTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in chart_eval.__all__))
        for sym in chart_eval.__all__:
            self.assertTrue(hasattr(chart_eval, sym), sym)

    def test_predict_chart_k4_tta_and_score(self) -> None:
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
        ch = _toy_chart(5)

        logits = chart_eval.predict_chart_logits(mdl, ch, exp, device=dev)
        self.assertEqual(logits.shape, (5, constants.N_ARROW_CLASSES))

        k4_logits = chart_eval.predict_chart_logits_k4_tta(
            mdl, ch, exp, device=dev, blend_mode="logits"
        )
        self.assertEqual(k4_logits.shape, (5, constants.N_ARROW_CLASSES))

        score = chart_eval.score_chart_logits(logits, ch.arrow_codes)
        self.assertIn("loss", score)
        self.assertIn("top1_hits", score)

        fin_list, m0_list = chart_eval.predict_selection_chart_batch(
            mdl,
            [(0, ch)],
            exp,
            device=dev,
            audio_corruption=constants.GROUNDING_NONE,
            seed=0,
            k4_tta=False,
            k4_tta_blend_mode="logits",
            k4_tta_keep_step0=True,
            eval_amp=None,
            ema_swapper=None,
        )
        assert fin_list is not None
        self.assertIsNone(m0_list)
        self.assertEqual(len(fin_list), 1)

    def test_chart_eval_errors_empty_tpu_ddcl_and_motif_v3_branches(self) -> None:
        from unittest import mock

        dev = torch.device("cpu")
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
        ch = _toy_chart(4)
        ch_empty = _toy_chart(0)

        with self.assertRaises(ValueError):
            chart_eval.predict_chart_logits(
                mdl_ddc, ch, exp_ddc, device=dev, mirror_mode=9
            )
        self.assertEqual(
            chart_eval.predict_chart_logits(
                mdl_ddc, ch_empty, exp_ddc, device=dev
            ).shape,
            (0, constants.N_ARROW_CLASSES),
        )
        with self.assertRaises(ValueError):
            chart_eval.predict_chart_logits_k4_with_m0(
                mdl_ddc, ch, exp_ddc, device=dev, mirror_modes=()
            )
        with self.assertRaises(ValueError):
            chart_eval.predict_chart_logits_k4_with_m0(
                mdl_ddc, ch, exp_ddc, device=dev, mirror_modes=(7,)
            )
        b_e, m_e = chart_eval.predict_chart_logits_k4_with_m0(
            mdl_ddc, ch_empty, exp_ddc, device=dev
        )
        self.assertEqual((b_e.shape, m_e.shape), ((0, 256), (0, 256)))

        # Single mode return & keep_step0=True
        b1, m1 = chart_eval.predict_chart_logits_k4_with_m0(
            mdl_ddc, ch, exp_ddc, device=dev, mirror_modes=(0,)
        )
        np.testing.assert_array_equal(b1, m1)
        b_k0, m_k0 = chart_eval.predict_chart_logits_k4_with_m0(
            mdl_ddc, ch, exp_ddc, device=dev, keep_step0=True
        )
        np.testing.assert_array_equal(b_k0[0], m_k0[0])

        # TPU DDCL padding branch
        exp_ddcl = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=6,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=8,
                lstm_layers=1,
                convlstm_filters=(4, 4),
            ),
            run=config.SelectionRunConfig(),
        )
        mdl_ddcl = models.build_selection_model(exp_ddcl).eval()
        with mock.patch.object(
            chart_eval.runtime, "is_tpu_device", return_value=True, autospec=True
        ):
            self.assertEqual(
                chart_eval.predict_chart_logits(
                    mdl_ddcl, ch, exp_ddcl, device=dev, ddcl_batch_size=8
                ).shape,
                (4, 256),
            )
        # Non-TPU DDCL K4-TTA
        self.assertEqual(
            chart_eval.predict_chart_logits_k4_tta(
                mdl_ddcl, ch, exp_ddcl, device=dev, ddcl_batch_size=8
            ).shape,
            (4, 256),
        )

        # DDC with step_mert + motif_v3 for single, K4, and batch
        ds_av3 = config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            audio_radius=1,
            context_len=6,
            use_motif_input=True,
            motif_version=3,
            motif_top_k=2,
        )
        mc_ddc_m = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_DDC,
            lstm_units=8,
            lstm_layers=1,
            mert_dim=4,
            use_ddc_step_mert=True,
            ddc_step_mert_dim=4,
            use_motif_v3_attention=True,
        )
        exp_ddc_m = config.SelectionExperimentConfig(
            dataset=ds_av3, model=mc_ddc_m, run=config.SelectionRunConfig()
        )
        mdl_ddc_m = models.build_selection_model(exp_ddc_m).eval()
        cdim = config.effective_motif_v3_cand_dim(ds_av3, mc_ddc_m)
        with (
            mock.patch.object(
                datasets.SelectionChart,
                "get_ddcl_mert_pooled",
                return_value=np.zeros((4, 3, 4), dtype=np.float32),
                autospec=True,
            ),
            mock.patch.object(
                datasets.SelectionChart,
                "get_motif_v3_candidates",
                return_value=(
                    np.zeros((4, 2, cdim), dtype=np.float32),
                    np.zeros((4, 2, 4), dtype=np.int64),
                    np.zeros((4, 2), dtype=bool),
                ),
                autospec=True,
            ),
        ):
            self.assertEqual(
                chart_eval.predict_chart_logits(
                    mdl_ddc_m, ch, exp_ddc_m, device=dev
                ).shape,
                (4, 256),
            )
            self.assertEqual(
                chart_eval.predict_chart_logits_k4_tta(
                    mdl_ddc_m, ch, exp_ddc_m, device=dev
                ).shape,
                (4, 256),
            )
            r_b, e_b = chart_eval.predict_selection_chart_batch(
                mdl_ddc_m,
                [(0, ch)],
                exp_ddc_m,
                device=dev,
                audio_corruption=constants.GROUNDING_NONE,
                seed=0,
                k4_tta=False,
                k4_tta_blend_mode="logits",
                k4_tta_keep_step0=True,
                eval_amp=None,
            )
            self.assertEqual(len(r_b), 1)
            self.assertIsNone(e_b)

        # score_chart_logits empty chart
        self.assertEqual(
            chart_eval.score_chart_logits(
                np.zeros((0, 256), dtype=np.float32), np.zeros((0,), dtype=np.int64)
            ),
            {"n_steps": 0.0},
        )
        # Single-step chart (n=1) + ITGPT K4-TTA (lines 368-375) + motif_v3 batch
        ch1 = _toy_chart(1)
        exp_it = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=6,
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
        self.assertEqual(
            chart_eval.predict_chart_logits(mdl_it, ch1, exp_it, device=dev).shape,
            (1, 256),
        )
        self.assertEqual(
            chart_eval.predict_chart_logits_k4_tta(
                mdl_it, ch1, exp_it, device=dev
            ).shape,
            (1, 256),
        )
        # predict_selection_chart_batch with motif_v3 + n=1 + n=4
        with (
            mock.patch.object(
                datasets.SelectionChart,
                "get_ddcl_mert_pooled",
                side_effect=lambda self, **_kw: np.zeros(
                    (self.n_steps, 3, 4), dtype=np.float32
                ),
                autospec=True,
            ),
            mock.patch.object(
                datasets.SelectionChart,
                "get_motif_v3_candidates",
                side_effect=lambda self, *_a, **_kw: (
                    np.zeros((self.n_steps, 2, cdim), dtype=np.float32),
                    np.zeros((self.n_steps, 2, 4), dtype=np.int64),
                    np.zeros((self.n_steps, 2), dtype=bool),
                ),
                autospec=True,
            ),
        ):
            r_m2, _ = chart_eval.predict_selection_chart_batch(
                mdl_ddc_m,
                [(0, ch1), (1, ch)],
                exp_ddc_m,
                device=dev,
                audio_corruption=constants.GROUNDING_NONE,
                seed=0,
                k4_tta=False,
                k4_tta_blend_mode="logits",
                k4_tta_keep_step0=True,
                eval_amp=None,
            )
            self.assertEqual(len(r_m2), 2)
        # TPU DDCL padding branch (97->99)
        exp_ddcl = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=6,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=8,
                lstm_layers=1,
                convlstm_filters=(4, 4),
            ),
            run=config.SelectionRunConfig(),
        )
        mdl_ddcl = models.build_selection_model(exp_ddcl).eval()
        with mock.patch.object(
            chart_eval.runtime, "is_tpu_device", return_value=True, autospec=True
        ):
            self.assertEqual(
                chart_eval.predict_chart_logits(
                    mdl_ddcl, ch, exp_ddcl, device=dev, ddcl_batch_size=4
                ).shape,
                (4, 256),
            )


if __name__ == "__main__":
    unittest.main()
