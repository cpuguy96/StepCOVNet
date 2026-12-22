from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.stacking.ensemble import oof_fold, router_features
from stepcovnet.stage2 import constants, datasets


def _toy_chart(song_key: str, n_steps: int = 4) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key=song_key,
        difficulty="Challenge",
        meter=10,
        bpm=140.0,
        density=4.0,
        times_sec=np.linspace(0.0, 0.8, n_steps, dtype=np.float64),
        beats=np.linspace(0.0, 1.5, n_steps, dtype=np.float64),
        arrow_codes=np.ones((n_steps,), dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


class OofFoldTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in oof_fold.__all__))
        for sym in oof_fold.__all__:
            self.assertTrue(hasattr(oof_fold, sym), sym)

    def test_eval_single_and_hybrid_oof_fold(self) -> None:
        charts = [_toy_chart("s0"), _toy_chart("s1")]
        m_logits = np.zeros((4, constants.N_ARROW_CLASSES), dtype=np.float32)
        m_probs = np.full(
            (4, constants.N_ARROW_CLASSES),
            1.0 / constants.N_ARROW_CLASSES,
            dtype=np.float32,
        )
        per_logits = [[m_logits, m_logits], [m_logits, m_logits]]
        per_probs = [[m_probs, m_probs], [m_probs, m_probs]]
        feats = [
            router_features.build_meta_router_features(
                ch, p, rich_features=False, dataset_config=None
            )
            for ch, p in zip(charts, per_probs, strict=True)
        ]

        va_out, _f_temps, _f_hyb, _f_scale, _f_t = oof_fold.eval_single_oof_fold(
            ref_charts=charts,
            per_chart_model_logits=per_logits,
            chart_uncal_probs=per_probs,
            chart_feats=feats,
            tr_idx=[0],
            va_idx=[1],
            prior_bias=torch.zeros(2, dtype=torch.float32),
            l2_reg=0.01,
            bias_l2_reg=0.0,
            slsqp_prior=False,
            blend_mode="probs",
            rich_features=False,
            temp_scale=False,
            hybrid=False,
            mlp=False,
            mlp_hidden_dim=4,
            mlp_dropout=0.0,
            mlp_residual_scale=0.0,
            seed=7,
            note_kind=False,
            eff_prob_alpha=1.0,
            oof_temperature=False,
        )
        self.assertEqual(len(va_out), 1)

        va_hyb, _hyb_temps, _hyb_meta = oof_fold.eval_hybrid_meta_router_fold(
            charts,
            per_logits,
            per_probs,
            feats,
            [0],
            [1],
            torch.zeros(2, dtype=torch.float32),
            0.01,
            False,
            mlp=False,
            mlp_hidden_dim=4,
            mlp_dropout=0.0,
            mlp_residual_scale=0.0,
            seed=7,
            note_kind=False,
            prob_temp_alpha=1.0,
            bias_l2_reg=0.0,
        )
        self.assertEqual(len(va_hyb), 1)

        fam_logits, fam_probs, fam_feats, _fam_bias, _fam_map = (
            oof_fold.build_hierarchical_family_fold_inputs(
                ref_charts=charts,
                f_charts=charts,
                per_chart_model_logits=per_logits,
                chart_uncal_probs=per_probs,
                tr_idx=[0],
                va_idx=[1],
                fam_names=["ddcl", "itgpt"],
                fam_groups=[[0], [1]],
                prior_weights=[0.5, 0.5],
                collapse_mode="probs",
                rich_features=False,
                dataset_config=None,
            )
        )
        self.assertEqual(len(fam_logits), 2)
        self.assertEqual(len(fam_probs), 2)
        self.assertEqual(len(fam_feats), 2)

    def test_eval_single_and_hybrid_oof_fold_with_mlp_and_prob_alpha(self) -> None:
        charts = [_toy_chart("s0"), _toy_chart("s1")]
        m_logits = np.zeros((4, constants.N_ARROW_CLASSES), dtype=np.float32)
        m_probs = np.full(
            (4, constants.N_ARROW_CLASSES),
            1.0 / constants.N_ARROW_CLASSES,
            dtype=np.float32,
        )
        per_logits = [[m_logits, m_logits], [m_logits, m_logits]]
        per_probs = [[m_probs, m_probs], [m_probs, m_probs]]
        feats = [
            router_features.build_meta_router_features(
                ch, p, rich_features=False, dataset_config=None
            )
            for ch, p in zip(charts, per_probs, strict=True)
        ]

        va_hyb, _hyb_temps, hyb_meta = oof_fold.eval_hybrid_meta_router_fold(
            charts,
            per_logits,
            per_probs,
            feats,
            [0],
            [1],
            torch.zeros(2, dtype=torch.float32),
            0.01,
            False,
            mlp=True,
            mlp_hidden_dim=4,
            mlp_dropout=0.0,
            mlp_residual_scale=0.5,
            seed=7,
            note_kind=False,
            prob_temp_alpha=1.0,
            bias_l2_reg=0.0,
        )
        self.assertEqual(len(va_hyb), 1)
        self.assertIn("mlp_scale_prob", hyb_meta)

        va_out, f_temps, _, _, _ = oof_fold.eval_single_oof_fold(
            ref_charts=charts,
            per_chart_model_logits=per_logits,
            chart_uncal_probs=per_probs,
            chart_feats=feats,
            tr_idx=[0],
            va_idx=[1],
            prior_bias=torch.zeros(2, dtype=torch.float32),
            l2_reg=0.01,
            bias_l2_reg=0.0,
            slsqp_prior=False,
            blend_mode="probs",
            rich_features=False,
            temp_scale=False,
            hybrid=False,
            mlp=False,
            mlp_hidden_dim=4,
            mlp_dropout=0.0,
            mlp_residual_scale=0.0,
            seed=7,
            note_kind=False,
            eff_prob_alpha=0.5,
            oof_temperature=False,
        )
        self.assertEqual(len(va_out), 1)
        self.assertEqual(len(f_temps), 2)


if __name__ == "__main__":
    unittest.main()
