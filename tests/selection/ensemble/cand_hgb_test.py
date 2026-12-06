"""Public-API tests for stepcovnet.selection.ensemble.cand_hgb."""

from __future__ import annotations

import unittest

import numpy as np

from stepcovnet.selection.ensemble import cand_hgb


class CandHgbTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in cand_hgb.__all__))
        for sym in cand_hgb.__all__:
            self.assertTrue(hasattr(cand_hgb, sym), sym)

    def test_variant_oof_and_ab_lbfgs(self) -> None:
        n_steps, k, feat_d = 12, 4, 3
        rng = np.random.default_rng(7)
        x_cand = rng.normal(size=(n_steps, k, feat_d)).astype(np.float32)
        top_idx = np.tile(np.arange(k, dtype=np.int64), (n_steps, 1))
        base_lp = np.zeros((n_steps, k), dtype=np.float32)
        gt_k = np.zeros((n_steps,), dtype=np.int64)
        has_gt = np.ones((n_steps,), dtype=bool)
        fold_of_step = np.array([i % 2 for i in range(n_steps)], dtype=np.int64)

        out = cand_hgb.score_cand_stacker_variant_oof(
            x_cand,
            top_idx,
            base_lp,
            gt_k,
            has_gt,
            fold_of_step,
            2,
            use_mlp=False,
            seeds=[0],
            mlp_hidden=8,
            epochs=2,
            use_cosine=False,
            weight_decay=None,
            fold_x_fn=None,
        )
        self.assertEqual(out.shape, (n_steps, k))

        a_hat, b_hat = cand_hgb.fit_cand_ab_lbfgs(
            base_lp, np.zeros_like(base_lp), np.eye(k, dtype=np.float64)[gt_k]
        )
        self.assertTrue(np.isfinite(a_hat))
        self.assertTrue(np.isfinite(b_hat))


if __name__ == "__main__":
    unittest.main()
