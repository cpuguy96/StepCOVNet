from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.stacking.ensemble import oof_mlp_fit
from stepcovnet.stage2 import constants, datasets


def _toy_chart(song_key: str, n_steps: int = 4) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key=song_key,
        difficulty="Hard",
        meter=8,
        bpm=132.0,
        density=3.0,
        times_sec=np.linspace(0.0, 0.8, n_steps, dtype=np.float64),
        beats=np.linspace(0.0, 1.5, n_steps, dtype=np.float64),
        arrow_codes=np.ones((n_steps,), dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


class OofMlpFitTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in oof_mlp_fit.__all__))
        for sym in oof_mlp_fit.__all__:
            self.assertTrue(hasattr(oof_mlp_fit, sym), sym)

    def test_temperatures_alpha_and_residual_mlp_fit(self) -> None:
        charts = [_toy_chart("s0"), _toy_chart("s1")]
        m_logits = np.zeros((4, constants.N_ARROW_CLASSES), dtype=np.float32)
        m_probs = np.full(
            (4, constants.N_ARROW_CLASSES),
            1.0 / constants.N_ARROW_CLASSES,
            dtype=np.float32,
        )
        per_model_logits = [[m_logits, m_logits], [m_logits, m_logits]]
        per_model_probs = [[m_probs, m_probs], [m_probs, m_probs]]

        temps = oof_mlp_fit.fit_fold_temperatures(charts, per_model_logits, [0], 2)
        self.assertEqual(len(temps), 2)

        y_tr = oof_mlp_fit.collect_fold_prob_targets(
            charts, per_model_logits, per_model_probs, [0], temps
        )
        self.assertEqual(y_tr.shape, (4, 2))
        logp_tr = oof_mlp_fit.collect_fold_logp_inputs(per_model_logits, [0], temps)
        self.assertEqual(logp_tr.shape, (4, 2, constants.N_ARROW_CLASSES))

        alpha, temp = oof_mlp_fit.fit_hybrid_alpha_t(
            m_probs, m_probs, np.ones(4, dtype=np.int64)
        )
        self.assertTrue(0.0 <= alpha <= 1.0)
        self.assertGreater(temp, 0.0)

        x_tr = np.zeros((4, 3), dtype=np.float32)
        mlp = oof_mlp_fit.fit_residual_mlp_module(
            x_tr,
            np.zeros((3, 2), dtype=np.float32),
            np.zeros((2,), dtype=np.float32),
            y_tr_np=y_tr,
            logp_tr_np=None,
            targets_np=None,
            hidden_dim=4,
            dropout=0.0,
            l2_reg=0.01,
            epochs=2,
            seed=7,
        )
        self.assertIsInstance(mlp, torch.nn.Module)

    def test_select_mlp_residual_scale_and_fit_fold_gate_model_mlp(self) -> None:
        charts = [_toy_chart("s0"), _toy_chart("s1"), _toy_chart("s2")]
        m_logits = np.zeros((4, constants.N_ARROW_CLASSES), dtype=np.float32)
        m_probs = np.full(
            (4, constants.N_ARROW_CLASSES),
            1.0 / constants.N_ARROW_CLASSES,
            dtype=np.float32,
        )
        per_model_logits = [[m_logits, m_logits] for _ in charts]
        per_model_probs = [[m_probs, m_probs] for _ in charts]
        feats = [np.zeros((4, 3), dtype=np.float32) for _ in charts]
        prior = torch.zeros((2,), dtype=torch.float32)

        # Single song returns 1.0 directly.
        self.assertEqual(
            oof_mlp_fit.select_mlp_residual_scale_inner_cv(
                ref_charts=charts,
                per_chart_model_logits=per_model_logits,
                chart_uncal_probs=per_model_probs,
                chart_feats=feats,
                tr_idx=[0],
                prior_bias=prior,
                l2_reg=0.1,
                use_sum_l2=False,
                blend_mode="probs",
                temp_scale=False,
                mlp_hidden_dim=4,
                mlp_dropout=0.0,
            ),
            1.0,
        )
        for mode in ("probs", "logits"):
            scale = oof_mlp_fit.select_mlp_residual_scale_inner_cv(
                ref_charts=charts,
                per_chart_model_logits=per_model_logits,
                chart_uncal_probs=per_model_probs,
                chart_feats=feats,
                tr_idx=[0, 1, 2],
                prior_bias=prior,
                l2_reg=0.1,
                use_sum_l2=False,
                blend_mode=mode,
                temp_scale=False,
                mlp_hidden_dim=4,
                mlp_dropout=0.0,
                seed=3,
            )
            self.assertIn(scale, (0.0, 0.25, 0.5, 1.0))

        x_tr = np.zeros((8, 3), dtype=np.float32)
        gate_zero = oof_mlp_fit.fit_fold_gate_model(
            ref_charts=charts,
            per_chart_model_logits=per_model_logits,
            chart_uncal_probs=per_model_probs,
            chart_feats=feats,
            tr_idx=[0, 1],
            x_tr_scaled=x_tr,
            prior_bias=prior,
            l2_reg=0.1,
            use_sum_l2=False,
            blend_mode="probs",
            temp_scale=False,
            temps=[1.0, 1.0],
            use_mlp=True,
            mlp_hidden_dim=4,
            mlp_dropout=0.0,
            mlp_residual_scale=0.0,
            seed=5,
            note_kind=False,
        )
        self.assertIsNone(gate_zero.mlp)

        gate_cv = oof_mlp_fit.fit_fold_gate_model(
            ref_charts=charts,
            per_chart_model_logits=per_model_logits,
            chart_uncal_probs=per_model_probs,
            chart_feats=feats,
            tr_idx=[0, 1],
            x_tr_scaled=x_tr,
            prior_bias=prior,
            l2_reg=0.1,
            use_sum_l2=False,
            blend_mode="probs",
            temp_scale=False,
            temps=[1.0, 1.0],
            use_mlp=True,
            mlp_hidden_dim=4,
            mlp_dropout=0.0,
            mlp_residual_scale=None,
            seed=5,
            note_kind=False,
        )
        self.assertIn(gate_cv.residual_scale, (0.0, 0.25, 0.5, 1.0))

        gate_pos = oof_mlp_fit.fit_fold_gate_model(
            ref_charts=charts,
            per_chart_model_logits=per_model_logits,
            chart_uncal_probs=per_model_probs,
            chart_feats=feats,
            tr_idx=[0, 1],
            x_tr_scaled=x_tr,
            prior_bias=prior,
            l2_reg=0.1,
            use_sum_l2=False,
            blend_mode="probs",
            temp_scale=False,
            temps=[1.0, 1.0],
            use_mlp=True,
            mlp_hidden_dim=4,
            mlp_dropout=0.0,
            mlp_residual_scale=0.5,
            seed=5,
            note_kind=False,
        )
        self.assertIn(gate_pos.residual_scale, (0.5,))
        self.assertIsNotNone(gate_pos.mlp)


if __name__ == "__main__":
    unittest.main()
