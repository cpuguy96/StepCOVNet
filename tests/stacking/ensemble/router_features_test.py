from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.stacking.ensemble import router_features
from stepcovnet.stage2 import constants, datasets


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

    def test_build_rich_meta_router_cols_n_unique_matches_set_count(self) -> None:
        ch = _toy_chart(n_steps=4)
        p0 = np.full((4, constants.N_ARROW_CLASSES), 1e-4, dtype=np.float32)
        p1 = p0.copy()
        p2 = p0.copy()
        # Step 0: all agree (1); step 1: 2 unique; step 2: 3 unique; step 3: all agree (1)
        for p, cls_list in zip(
            (p0, p1, p2),
            ([1, 1, 1, 4], [1, 4, 4, 4], [1, 1, 16, 4]),
            strict=True,
        ):
            for t_i, c_i in enumerate(cls_list):
                p[t_i, c_i] = 0.9
            p /= p.sum(axis=-1, keepdims=True)
        cols = router_features.build_rich_meta_router_cols(ch, [p0, p1, p2])
        # n_unique sits immediately after 3 * (4 + 5) = 27 per-model columns.
        n_unique_col = cols[27]
        np.testing.assert_allclose(
            n_unique_col,
            np.array([1.0 / 3.0, 2.0 / 3.0, 1.0, 1.0 / 3.0], dtype=np.float32),
            atol=1e-6,
        )

    def test_rich_router_feature_version_default_and_v2_k4_invariance(self) -> None:
        from stepcovnet.stage2 import hold_state

        codes = np.array([64, 16, 4, 1, 64, 1, 0, 8], dtype=np.int64)
        n_steps = len(codes)

        def _make_ch(c: np.ndarray) -> datasets.SelectionChart:
            return datasets.SelectionChart(
                song_key="s_k4",
                difficulty="Challenge",
                meter=10,
                bpm=140.0,
                density=4.0,
                times_sec=np.linspace(0.0, 1.4, n_steps, dtype=np.float64),
                beats=np.linspace(0.0, 2.8, n_steps, dtype=np.float64),
                arrow_codes=c,
                delta_beat_prev=np.full((n_steps,), 0.4, dtype=np.float32),
                delta_beat_next=np.full((n_steps,), 0.4, dtype=np.float32),
                beat_phase=np.zeros((n_steps,), dtype=np.float32),
                hold_states=hold_state.compute_causal_hold_states(c),
                audio_path="",
            )

        ch0 = _make_ch(codes)
        p0 = np.full(
            (n_steps, constants.N_ARROW_CLASSES),
            1.0 / constants.N_ARROW_CLASSES,
            dtype=np.float32,
        )
        f_default = router_features.build_meta_router_features(
            ch0, [p0], rich_features=True
        )
        f_v1 = router_features.build_meta_router_features(
            ch0, [p0], rich_features=True, rich_router_feature_version=1
        )
        np.testing.assert_array_equal(f_default, f_v1)

        f_v2_m0 = router_features.build_meta_router_features(
            ch0, [p0], rich_features=True, rich_router_feature_version=2
        )
        for mode in (1, 2, 3):
            ch_m = _make_ch(constants.MIRROR_TABLES[mode, codes])
            p_m = p0[:, constants.MIRROR_TABLES[mode]]
            f_v2_m = router_features.build_meta_router_features(
                ch_m, [p_m], rich_features=True, rich_router_feature_version=2
            )
            np.testing.assert_allclose(f_v2_m0, f_v2_m, atol=1e-5)

        with self.assertRaises(ValueError):
            router_features.build_meta_router_features(
                ch0, [p0], rich_features=True, rich_router_feature_version=3
            )

    def test_router_features_slsqp_fallback_mlp_and_nk_logits_bias(self) -> None:
        from unittest import mock

        y_prob = np.full((4, 2), 0.5, dtype=np.float32)
        self.assertEqual(
            router_features.fit_fold_slsqp_weights(y_prob[:, :1]).tolist(), [1.0]
        )
        with mock.patch.object(router_features, "scipy_optimize", None):
            w_fb = router_features.fit_fold_slsqp_weights(y_prob)
        self.assertAlmostEqual(float(w_fb.sum()), 1.0, places=4)

        import types

        with mock.patch.object(
            router_features.scipy_optimize,
            "minimize",
            return_value=types.SimpleNamespace(x=np.zeros((2,), dtype=np.float64)),
            autospec=True,
        ):
            w_fb2 = router_features.fit_fold_slsqp_weights(y_prob)
        self.assertAlmostEqual(float(w_fb2.sum()), 1.0, places=4)

        gw = router_features.predict_gate_weights(
            np.zeros((4, 2), dtype=np.float32),
            np.zeros((2, 2), dtype=np.float32),
            np.zeros((2,), dtype=np.float32),
        )
        np.testing.assert_allclose(gw, 0.5)

        w = np.zeros((2, 2), dtype=np.float32)
        b = np.zeros((2,), dtype=np.float32)
        mlp = router_features.ResidualMlpMetaRouter(w, b, hidden_dim=4, dropout=0.0)
        x = np.zeros((4, 2), dtype=np.float32)
        out_zero = mlp(torch.from_numpy(x), residual_scale=0.0)
        self.assertEqual(tuple(out_zero.shape), (4, 2))
        gate = router_features.FoldGateModel(
            w=w,
            b=b,
            mlp=mlp,
            residual_scale=0.5,
            theta_nk=np.zeros((constants.N_NOTE_KINDS, 2), dtype=np.float32),
            nk_bias=np.zeros((constants.N_NOTE_KINDS,), dtype=np.float32),
        )
        logits = np.zeros((4, constants.N_ARROW_CLASSES), dtype=np.float32)
        probs = np.full(
            (4, constants.N_ARROW_CLASSES),
            1.0 / constants.N_ARROW_CLASSES,
            dtype=np.float32,
        )
        out_l = router_features.apply_fold_gate_to_chart(
            x,
            gate,
            [logits, logits],
            [probs, probs],
            blend_mode="logits",
            temps=[1.0, 1.0],
        )
        self.assertEqual(out_l.shape, (4, constants.N_ARROW_CLASSES))

        gate_no_bias = router_features.FoldGateModel(
            w=w,
            b=b,
            theta_nk=np.zeros((constants.N_NOTE_KINDS, 2), dtype=np.float32),
            nk_bias=None,
        )
        out_nb = router_features.apply_fold_gate_to_chart(
            x,
            gate_no_bias,
            [logits, logits],
            [probs, probs],
            blend_mode="logits",
            temps=[1.0, 1.0],
        )
        self.assertEqual(out_nb.shape, (4, constants.N_ARROW_CLASSES))


if __name__ == "__main__":
    unittest.main()
