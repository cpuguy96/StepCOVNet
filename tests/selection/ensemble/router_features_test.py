"""Public-API tests for stepcovnet.selection.ensemble.router_features."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.selection import constants, datasets
from stepcovnet.selection.ensemble import router_features


def _toy_chart(song_key: str = "s_rf", n_steps: int = 4) -> datasets.SelectionChart:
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


class RouterFeaturesTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in router_features.__all__))
        for sym in router_features.__all__:
            self.assertTrue(hasattr(router_features, sym), sym)

    def test_features_gates_and_routers(self) -> None:
        ch = _toy_chart(n_steps=4)
        p1 = np.full(
            (4, constants.N_ARROW_CLASSES),
            1.0 / constants.N_ARROW_CLASSES,
            dtype=np.float32,
        )
        p2 = p1.copy()
        feats = router_features.build_meta_router_features(
            ch, [p1, p2], rich_features=False, dataset_config=None
        )
        self.assertEqual(feats.shape[0], 4)

        y_prob = np.stack([p1[:, 1], p2[:, 1]], axis=-1)
        w_slsqp = router_features.fit_fold_slsqp_weights(y_prob)
        self.assertAlmostEqual(float(w_slsqp.sum()), 1.0, places=4)

        w_lin, b_lin = router_features.fit_fold_linear_meta_router(
            feats,
            np.stack([p1, p2], axis=0)[:, :, 1].T,
            torch.zeros(2, dtype=torch.float32),
            0.01,
        )
        self.assertEqual(w_lin.shape, (feats.shape[1], 2))

        mlp = router_features.ResidualMlpMetaRouter(
            w_lin, b_lin, hidden_dim=8, dropout=0.0
        )
        out = mlp(torch.from_numpy(feats).float(), residual_scale=0.1)
        self.assertEqual(tuple(out.shape), (4, 2))

        gate = router_features.FoldGateModel(w=w_lin, b=b_lin)
        gw = router_features.predict_fold_gate_weights(feats, gate)
        self.assertEqual(gw.shape, (4, 2))
        m_logits = np.zeros((4, constants.N_ARROW_CLASSES), dtype=np.float32)
        blended = router_features.apply_fold_gate_to_chart(
            feats, gate, [m_logits, m_logits], [p1, p2], blend_mode="probs", temps=None
        )
        self.assertEqual(blended.shape, (4, constants.N_ARROW_CLASSES))


if __name__ == "__main__":
    unittest.main()
