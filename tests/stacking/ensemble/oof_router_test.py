from __future__ import annotations

import unittest

import numpy as np

from stepcovnet.stacking.ensemble import oof_router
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


class OofRouterTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in oof_router.__all__))
        for sym in oof_router.__all__:
            self.assertTrue(hasattr(oof_router, sym), sym)

    def test_evaluate_oof_meta_router(self) -> None:
        charts = [_toy_chart("s0"), _toy_chart("s1"), _toy_chart("s2")]
        m_logits = np.zeros((4, constants.N_ARROW_CLASSES), dtype=np.float32)
        per_logits = [[m_logits.copy(), m_logits.copy()] for _ in charts]

        rep = oof_router.evaluate_oof_meta_router(
            charts,
            per_logits,
            [0.5, 0.5],
            n_folds=2,
            l2_reg=0.05,
            blend_mode="probs",
            rich_features=False,
        )
        self.assertIn("micro", rep)
        self.assertEqual(rep["n_folds"], 2)

    def test_oof_router_wires_rich_v2_and_cand_guard_mv3_prev_cont(self) -> None:
        charts = [_toy_chart("s0"), _toy_chart("s1"), _toy_chart("s2")]
        m_logits = np.zeros((4, constants.N_ARROW_CLASSES), dtype=np.float32)
        m_logits[:, 1] = 2.0
        per_logits = [[m_logits.copy(), m_logits.copy()] for _ in charts]

        rep_default = oof_router.evaluate_oof_meta_router(
            charts,
            per_logits,
            [0.5, 0.5],
            n_folds=2,
            l2_reg=0.05,
            rich_features=True,
            top16_cand_stacker="lin",
            top16_cand_mlp_epochs=1,
        )
        rep_explicit = oof_router.evaluate_oof_meta_router(
            charts,
            per_logits,
            [0.5, 0.5],
            n_folds=2,
            l2_reg=0.05,
            rich_features=True,
            rich_router_feature_version=1,
            top16_cand_stacker="lin",
            top16_cand_mlp_epochs=1,
            top16_cand_guard_mv3_prev_cont=False,
        )
        self.assertEqual(rep_default["micro"], rep_explicit["micro"])

        rep_v2 = oof_router.evaluate_oof_meta_router(
            charts,
            per_logits,
            [0.5, 0.5],
            n_folds=2,
            l2_reg=0.05,
            rich_features=True,
            rich_router_feature_version=2,
            top16_cand_stacker="lin",
            top16_cand_mlp_epochs=1,
            top16_cand_guard_mv3_prev_cont=True,
        )
        self.assertEqual(rep_v2["rich_router_feature_version"], 2)
        self.assertTrue(rep_v2["top16_cand_guard_mv3_prev_cont"])


if __name__ == "__main__":
    unittest.main()
