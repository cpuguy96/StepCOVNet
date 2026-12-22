from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.stacking.ensemble import cand_seq
from stepcovnet.stage2 import constants, datasets


def _toy_chart(song_key: str, n_steps: int = 4) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key=song_key,
        difficulty="Hard",
        meter=8,
        bpm=130.0,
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


class CandSeqTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in cand_seq.__all__))
        for sym in cand_seq.__all__:
            self.assertTrue(hasattr(cand_seq, sym), sym)

    def test_seq_net_oof_and_slsqp_blend(self) -> None:
        net = cand_seq.SeqCandResidualNet(4, 3, seq_dim=8, dropout=0.0)
        base_lp = torch.zeros((1, 4, 4), dtype=torch.float32)
        cand_xf = torch.randn((1, 4, 4, 4), dtype=torch.float32)
        step_xf = torch.randn((1, 4, 3), dtype=torch.float32)
        out = net(base_lp, cand_xf, step_xf, None)
        self.assertEqual(tuple(out.shape), (1, 4, 4))

        charts = [_toy_chart("s0"), _toy_chart("s1")]
        x_cand = np.zeros((8, 4, 4), dtype=np.float32)
        step_ctx = np.zeros((8, 3), dtype=np.float32)
        top_idx = np.tile(np.arange(4, dtype=np.int64), (8, 1))
        base_np = np.zeros((8, 4), dtype=np.float32)
        gt_k = np.zeros((8,), dtype=np.int64)
        has_gt = np.ones((8,), dtype=bool)
        fold_of_step = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)

        seq_oof = cand_seq.score_cand_seq_neural_oof(
            charts,
            x_cand,
            step_ctx,
            top_idx,
            base_np,
            gt_k,
            has_gt,
            fold_of_step,
            2,
            epochs=1,
            seq_dim=8,
            seq_device="cpu",
        )
        self.assertEqual(seq_oof.shape, (8, 4))

        head_lp = np.zeros((8, constants.N_ARROW_CLASSES), dtype=np.float32)
        blended = cand_seq.blend_oof_cand_heads_slsqp(
            [head_lp, head_lp], gt_k, fold_of_step, 2
        )
        self.assertEqual(blended.shape, (8, constants.N_ARROW_CLASSES))

    def test_seq_oof_empty_chart_fold_x_fn_and_single_head_blend(self) -> None:
        charts = [_toy_chart("s0", 0), _toy_chart("s1", 4), _toy_chart("s2", 4)]
        x_cand = np.zeros((8, 4, 4), dtype=np.float32)
        step_ctx = np.zeros((8, 3), dtype=np.float32)
        top_idx = np.tile(np.arange(4, dtype=np.int64), (8, 1))
        base_np = np.zeros((8, 4), dtype=np.float32)
        gt_k = np.zeros((8,), dtype=np.int64)
        has_gt = np.ones((8,), dtype=bool)
        fold_of_step = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)

        out = cand_seq.score_cand_seq_neural_oof(
            charts,
            x_cand,
            step_ctx,
            top_idx,
            base_np,
            gt_k,
            has_gt,
            fold_of_step,
            2,
            epochs=1,
            seq_dim=8,
            seq_device="cpu",
            fold_x_fn=lambda _f, idx: x_cand[idx],
        )
        self.assertEqual(out.shape, (8, 4))

        # Empty train fold skip + single-head passthrough + 3-fold with one empty fold.
        head_lp = np.zeros((8, constants.N_ARROW_CLASSES), dtype=np.float32)
        self.assertIs(
            cand_seq.blend_oof_cand_heads_slsqp([head_lp], gt_k, fold_of_step, 2),
            head_lp,
        )
        blended3 = cand_seq.blend_oof_cand_heads_slsqp(
            [head_lp, head_lp], gt_k, fold_of_step, 3
        )
        self.assertEqual(blended3.shape, (8, constants.N_ARROW_CLASSES))
        blended_all0 = cand_seq.blend_oof_cand_heads_slsqp(
            [head_lp, head_lp], gt_k, np.zeros((8,), dtype=np.int64), 2
        )
        self.assertEqual(blended_all0.shape, (8, constants.N_ARROW_CLASSES))

        out_skip = cand_seq.score_cand_seq_neural_oof(
            charts,
            x_cand,
            step_ctx,
            top_idx,
            base_np,
            gt_k,
            has_gt,
            np.zeros((8,), dtype=np.int64),
            2,
            epochs=1,
            seq_dim=8,
            seq_device="cpu",
        )
        np.testing.assert_array_equal(out_skip, base_np)


if __name__ == "__main__":
    unittest.main()
