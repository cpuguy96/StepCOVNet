from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.stacking.ensemble import cand_features
from stepcovnet.stage2 import config, constants, datasets


def _toy_chart(n_steps: int = 4) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key="s_cf",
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


class CandFeaturesTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in cand_features.__all__))
        for sym in cand_features.__all__:
            self.assertTrue(hasattr(cand_features, sym), sym)

    def test_stacker_module_and_feature_builders(self) -> None:
        net = cand_features.CandTopKStacker(4, use_mlp=True, mlp_hidden=8)
        base_lp = torch.zeros((2, 4), dtype=torch.float32)
        xf = torch.randn((2, 4, 4), dtype=torch.float32)
        self.assertEqual(tuple(net(base_lp, xf).shape), (2, 4))

        ch = _toy_chart(n_steps=4)
        logits = np.zeros((4, constants.N_ARROW_CLASSES), dtype=np.float32)
        x_cand, top_idx, base_lp_all, gt_k, has_gt = (
            cand_features.build_top16_cand_features(
                [ch],
                [logits],
                [[logits, logits]],
                top_k=8,
                model_families=["ddcl", "itgpt"],
            )
        )
        self.assertEqual(x_cand.shape[:2], (4, 8))
        self.assertEqual(top_idx.shape, (4, 8))
        self.assertEqual(base_lp_all.shape, (4, constants.N_ARROW_CLASSES))
        self.assertEqual(gt_k.shape, (4,))
        self.assertEqual(has_gt.shape, (4,))

        step_ctx = cand_features.build_cand_seq_step_context(
            [ch], x_cand, [[logits, logits]], model_families=["ddcl", "itgpt"]
        )
        self.assertEqual(step_ctx.shape[0], 4)

    def test_build_top16_cand_features_supports_full_vocab_top_k(self) -> None:
        ch = _toy_chart(n_steps=4)
        logits = np.zeros((4, constants.N_ARROW_CLASSES), dtype=np.float32)
        logits[:, 1] = 2.0
        x_cand, top_idx, _, gt_k, has_gt = cand_features.build_top16_cand_features(
            [ch],
            [logits],
            [[logits, logits]],
            top_k=constants.N_ARROW_CLASSES,
        )
        self.assertEqual(x_cand.shape[:2], (4, constants.N_ARROW_CLASSES))
        self.assertEqual(top_idx.shape, (4, constants.N_ARROW_CLASSES))
        self.assertTrue(np.all(has_gt))
        self.assertTrue(np.all(gt_k == 0))

    def test_cand_guard_mv3_prev_cont_default_and_opt_in(self) -> None:
        n_steps = 8
        codes = np.array([1, 4, 16, 64, 1, 4, 16, 64], dtype=np.int64)
        ch = datasets.SelectionChart(
            song_key="s_mv3",
            difficulty="Challenge",
            meter=10,
            bpm=140.0,
            density=4.0,
            times_sec=np.linspace(0.0, 1.4, n_steps, dtype=np.float64),
            beats=np.linspace(0.0, 2.8, n_steps, dtype=np.float64),
            arrow_codes=codes,
            delta_beat_prev=np.full((n_steps,), 0.4, dtype=np.float32),
            delta_beat_next=np.full((n_steps,), 0.4, dtype=np.float32),
            beat_phase=np.zeros((n_steps,), dtype=np.float32),
            hold_states=np.zeros((n_steps, 4), dtype=np.float32),
            audio_path="",
        )
        ds_no_cont = config.SelectionDatasetConfig(
            training_index_path="",
            use_motif_input=True,
            motif_version=3,
            motif_top_k=4,
            use_motif_v3_prev_cont=False,
        )
        # Seed synthetic motif v3 cache with 3 candidates (no prev_cont slots).
        cf = np.zeros((n_steps, 3, 2), dtype=np.float32)
        cf[:, :, 1] = 0.9
        ct = np.full((n_steps, 3, 4), 1, dtype=np.int64)
        ct[:, 0, :] = 64
        ct[:, 1, :] = 16
        ct[:, 2, :] = 4
        cv = np.ones((n_steps, 3), dtype=bool)
        ch._motif_v3_cand_cache[(0, 4, 4.0, 0.75, 2.0, False, False)] = (cf, ct, cv)

        logits = np.zeros((n_steps, constants.N_ARROW_CLASSES), dtype=np.float32)
        logits[:, 4] = 3.0
        logits[:, 16] = 2.0
        logits[:, 64] = 1.0
        logits[:, 1] = 0.5

        x_default, top_idx, _, _, _ = cand_features.build_top16_cand_features(
            [ch],
            [logits],
            [[logits, logits]],
            dataset_config=ds_no_cont,
            top_k=4,
        )
        x_false, _, _, _, _ = cand_features.build_top16_cand_features(
            [ch],
            [logits],
            [[logits, logits]],
            dataset_config=ds_no_cont,
            top_k=4,
            cand_guard_mv3_prev_cont=False,
        )
        np.testing.assert_array_equal(x_default, x_false)
        # Legacy path reads ct[:, -2:]={16, 4} as continuation even with prev_cont=False.
        self.assertGreater(float(x_default[:, :, 23].sum()), 0.0)

        x_guarded, _, _, _, _ = cand_features.build_top16_cand_features(
            [ch],
            [logits],
            [[logits, logits]],
            dataset_config=ds_no_cont,
            top_k=4,
            cand_guard_mv3_prev_cont=True,
        )
        np.testing.assert_array_equal(
            x_guarded[:, :, 23], np.zeros((n_steps, 4), dtype=np.float32)
        )
        self.assertEqual(top_idx.shape, (n_steps, 4))

        ds_with_cont = config.SelectionDatasetConfig(
            training_index_path="",
            use_motif_input=True,
            motif_version=3,
            motif_top_k=4,
            use_motif_v3_prev_cont=True,
        )
        ch._motif_v3_cand_cache[(0, 4, 4.0, 0.75, 2.0, True, False)] = (cf, ct, cv)
        x_cont_guarded, _, _, _, _ = cand_features.build_top16_cand_features(
            [ch],
            [logits],
            [[logits, logits]],
            dataset_config=ds_with_cont,
            top_k=4,
            cand_guard_mv3_prev_cont=True,
        )
        self.assertGreater(float(x_cont_guarded[:, :, 23].sum()), 0.0)

    def test_cand_features_empty_single_step_and_same_family(self) -> None:
        ch_empty = _toy_chart(n_steps=0)
        ch_one = _toy_chart(n_steps=1)
        l0 = np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)
        l1 = np.zeros((1, constants.N_ARROW_CLASSES), dtype=np.float32)
        x_cand, top_idx, _, _, _ = cand_features.build_top16_cand_features(
            [ch_empty, ch_one],
            [l0, l1],
            [[l0, l0], [l1, l1]],
            top_k=4,
            model_families=["itgpt", "itgpt"],
            cand_v3=True,
        )
        self.assertEqual(x_cand.shape[:2], (1, 4))
        self.assertEqual(top_idx.shape, (1, 4))
        ctx = cand_features.build_cand_seq_step_context(
            [ch_empty, ch_one],
            x_cand,
            [[l0, l0], [l1, l1]],
            model_families=["itgpt", "itgpt"],
        )
        self.assertEqual(ctx.shape[0], 1)

        # Explicitly seed an empty motif v3 candidate table to hit ct.shape[1] == 0.
        ch_no_mv3 = _toy_chart(n_steps=2)
        ds_mv3 = config.SelectionDatasetConfig(
            training_index_path="", use_motif_input=True, motif_version=3, motif_top_k=4
        )
        ch_no_mv3._motif_v3_cand_cache[(0, 4, 4.0, 0.75, 2.0, False, False)] = (
            np.zeros((2, 0, 2), dtype=np.float32),
            np.zeros((2, 0, 4), dtype=np.int64),
            np.zeros((2, 0), dtype=bool),
        )
        l2 = np.zeros((2, constants.N_ARROW_CLASSES), dtype=np.float32)
        x_empty_mv3, _, _, _, _ = cand_features.build_top16_cand_features(
            [ch_no_mv3], [l2], [[l2, l2]], dataset_config=ds_mv3, top_k=4
        )
        self.assertEqual(x_empty_mv3.shape[:2], (2, 4))


if __name__ == "__main__":
    unittest.main()
