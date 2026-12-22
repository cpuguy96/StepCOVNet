from __future__ import annotations

import unittest

import numpy as np

from stepcovnet.stacking.ensemble import cand_hgb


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

    def test_hgb_missing_sklearn_and_invalid_target_mode(self) -> None:
        from unittest import mock

        n_steps, k, feat_d = 6, 4, 3
        x_cand = np.zeros((n_steps, k, feat_d), dtype=np.float32)
        top_idx = np.tile(np.arange(k, dtype=np.int64), (n_steps, 1))
        base_lp = np.zeros((n_steps, k), dtype=np.float32)
        gt_k = np.zeros((n_steps,), dtype=np.int64)
        has_gt = np.ones((n_steps,), dtype=bool)
        # Put all steps in fold 0 -> empty train fold skip branch.
        fold_zero = np.zeros((n_steps,), dtype=np.int64)
        out_skip = cand_hgb.score_cand_stacker_variant_oof(
            x_cand,
            top_idx,
            base_lp,
            gt_k,
            has_gt,
            fold_zero,
            2,
            use_mlp=False,
            seeds=[0],
            mlp_hidden=4,
            epochs=1,
            use_cosine=False,
            weight_decay=0.0,
            fold_x_fn=None,
        )
        np.testing.assert_array_equal(out_skip, base_lp)

        class _FakeReg:
            def __init__(self, **_kwargs):
                pass

            def fit(self, _x, _y, sample_weight=None):
                del sample_weight
                return self

            def predict(self, x):
                return np.zeros((x.shape[0],), dtype=np.float64)

        with mock.patch.object(cand_hgb, "HistGradientBoostingRegressor", _FakeReg):
            with self.assertRaisesRegex(ValueError, "Unknown fast HGB target_mode"):
                cand_hgb.fit_cand_hgb_fast_delta(
                    x_cand,
                    base_lp,
                    gt_k,
                    x_cand,
                    target_mode="bad",
                    n_rounds=1,
                    step_lr=0.1,
                    max_iter=1,
                    learning_rate=0.1,
                    max_leaf_nodes=4,
                    min_samples_leaf=8,
                    l2_regularization=0.0,
                    max_features=1.0,
                    seed=0,
                )
            with self.assertRaisesRegex(ValueError, "hgb_mode must be one of"):
                cand_hgb.score_cand_stacker_hgb_cal_heads_oof(
                    x_cand,
                    top_idx,
                    base_lp,
                    gt_k,
                    has_gt,
                    fold_zero,
                    fold_zero,
                    2,
                    hgb_mode="newton_raw",
                )
            out_hgb_skip = cand_hgb.fit_single_cal_hgb_oof(
                x_cand,
                top_idx,
                base_lp,
                gt_k,
                has_gt,
                fold_zero,
                fold_zero,
                2,
                target_mode="grad",
                n_rounds=1,
                step_lr=0.1,
                max_iter=1,
                l2_regularization=0.0,
                max_features=1.0,
                seed=0,
            )
            np.testing.assert_array_equal(out_hgb_skip, base_lp)
            # Single song in train skips inner CV A/B split.
            fold_split = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
            song_split = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
            out_one_song = cand_hgb.fit_single_cal_hgb_oof(
                x_cand,
                top_idx,
                base_lp,
                gt_k,
                has_gt,
                fold_split,
                song_split,
                2,
                target_mode="grad",
                n_rounds=1,
                step_lr=0.1,
                max_iter=1,
                l2_regularization=0.0,
                max_features=1.0,
                seed=0,
            )
            self.assertEqual(out_one_song.shape, base_lp.shape)

            # Empty train fold skip in score_cand_stacker_hgb_oof + gc.collect() at >=4096 rows.
            np.testing.assert_array_equal(
                cand_hgb.score_cand_stacker_hgb_oof(
                    x_cand,
                    top_idx,
                    base_lp,
                    gt_k,
                    has_gt,
                    fold_zero,
                    2,
                    n_rounds=1,
                    max_iter=1,
                ),
                base_lp,
            )
            big_n = 4096
            x_big = np.zeros((big_n, 2, 2), dtype=np.float32)
            ti_big = np.tile(np.arange(2, dtype=np.int64), (big_n, 1))
            lp_big = np.zeros((big_n, 2), dtype=np.float32)
            gt_big = np.zeros((big_n,), dtype=np.int64)
            hg_big = np.ones((big_n,), dtype=bool)
            f_big = np.zeros((big_n,), dtype=np.int64)
            f_big[big_n // 2 :] = 1
            s_big = f_big.copy()
            cand_hgb.score_cand_stacker_hgb_oof(
                x_big, ti_big, lp_big, gt_big, hg_big, f_big, 2, n_rounds=1, max_iter=1
            )
            cand_hgb.fit_single_cal_hgb_oof(
                x_big,
                ti_big,
                lp_big,
                gt_big,
                hg_big,
                f_big,
                s_big,
                2,
                target_mode="grad",
                n_rounds=1,
                step_lr=0.1,
                max_iter=1,
                l2_regularization=0.0,
                max_features=1.0,
                seed=0,
            )

        with (
            mock.patch.object(cand_hgb, "HistGradientBoostingRegressor", None),
            self.assertRaises(ImportError),
        ):
            cand_hgb.score_cand_stacker_hgb_cal_heads_oof(
                x_cand, top_idx, base_lp, gt_k, has_gt, fold_zero, fold_zero, 2
            )


if __name__ == "__main__":
    unittest.main()
