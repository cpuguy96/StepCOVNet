from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

from stepcovnet.stacking.ensemble import cand_stacker
from stepcovnet.stage2 import constants, datasets, hold_state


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


class CandStackerTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in cand_stacker.__all__))
        for sym in cand_stacker.__all__:
            self.assertTrue(hasattr(cand_stacker, sym), sym)

    def test_apply_oof_top16_cand_stacker_linear(self) -> None:
        charts = [_toy_chart("s0"), _toy_chart("s1")]
        logits = [
            np.zeros((4, constants.N_ARROW_CLASSES), dtype=np.float32) for _ in charts
        ]
        per_model = [[x.copy(), x.copy()] for x in logits]

        out = cand_stacker.apply_oof_top16_cand_stacker(
            charts,
            logits,
            per_model,
            mode="lin",
            n_folds=2,
            top_k=4,
            cand_mlp_epochs=2,
        )
        self.assertEqual([a.shape for a in out], [a.shape for a in logits])

    def test_apply_oof_top16_cand_stacker_seq_neural_uses_vectorized_mask_lut(
        self,
    ) -> None:
        charts = [_toy_chart("s0", n_steps=4), _toy_chart("s1", n_steps=4)]
        logits = [
            np.zeros((4, constants.N_ARROW_CLASSES), dtype=np.float32) for _ in charts
        ]
        per_model = [[x.copy(), x.copy()] for x in logits]
        with mock.patch.object(
            hold_state,
            "valid_action_mask",
            side_effect=AssertionError("should use vectorized LUT"),
            autospec=True,
        ):
            out = cand_stacker.apply_oof_top16_cand_stacker(
                charts,
                logits,
                per_model,
                mode="none",
                n_folds=2,
                top_k=4,
                apply_valid_action_mask=True,
                cand_seq_neural=True,
                cand_seq_epochs=1,
                cand_seq_dim=8,
                cand_seq_device="cpu",
            )
        self.assertEqual([a.shape for a in out], [a.shape for a in logits])

    def test_apply_oof_top16_cand_stacker_validation_and_newton_raw(self) -> None:
        charts = [_toy_chart("s0"), _toy_chart("s1")]
        logits = [
            np.zeros((4, constants.N_ARROW_CLASSES), dtype=np.float32) for _ in charts
        ]
        per_model = [[x.copy(), x.copy()] for x in logits]

        with self.assertRaisesRegex(ValueError, "top16_cand_stacker must be"):
            cand_stacker.apply_oof_top16_cand_stacker(
                charts, logits, per_model, mode="bad"
            )
        with self.assertRaisesRegex(ValueError, "cand_seq_epochs"):
            cand_stacker.apply_oof_top16_cand_stacker(
                charts,
                logits,
                per_model,
                mode="none",
                cand_seq_neural=True,
                cand_seq_epochs=0,
            )
        with self.assertRaisesRegex(ValueError, "top16_cand_hgb_mode"):
            cand_stacker.apply_oof_top16_cand_stacker(
                charts, logits, per_model, mode="lin", cand_hgb_mode="bad"
            )
        with self.assertRaisesRegex(ValueError, "top16_cand_hgb_weight"):
            cand_stacker.apply_oof_top16_cand_stacker(
                charts, logits, per_model, mode="lin", cand_hgb_weight=1.5
            )
        with self.assertRaisesRegex(ValueError, ">= 2 unique songs"):
            cand_stacker.apply_oof_top16_cand_stacker(
                [charts[0]], [logits[0]], [per_model[0]], mode="lin"
            )

        fake_hgb = np.zeros((8, constants.N_ARROW_CLASSES), dtype=np.float32)
        with mock.patch.object(
            cand_stacker.cand_hgb,
            "score_cand_stacker_hgb_oof",
            return_value=fake_hgb,
            autospec=True,
        ):
            out = cand_stacker.apply_oof_top16_cand_stacker(
                charts,
                logits,
                per_model,
                mode="blend_hgb",
                cand_hgb_mode="newton_raw",
                cand_slsqp_heads=True,
                top_k=4,
                cand_mlp_epochs=1,
            )
        self.assertEqual([a.shape for a in out], [a.shape for a in logits])

        ch_empty = _toy_chart("s_empty", 0)
        l_empty = np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)
        with mock.patch.object(
            cand_stacker.cand_hgb,
            "score_cand_stacker_hgb_cal_heads_oof",
            return_value=[fake_hgb, fake_hgb],
            autospec=True,
        ):
            out_hgb_slsqp = cand_stacker.apply_oof_top16_cand_stacker(
                [ch_empty, *charts],
                [l_empty, *logits],
                [[l_empty, l_empty], *per_model],
                mode="hgb",
                cand_hgb_mode="dual_cal",
                cand_slsqp_heads=True,
                apply_valid_action_mask=True,
                top_k=4,
                cand_seq_neural=True,
                cand_seq_epochs=1,
                cand_seq_dim=4,
                cand_seq_device="cpu",
            )
        self.assertEqual(out_hgb_slsqp[0].shape, (0, constants.N_ARROW_CLASSES))

        out_blend_slsqp = cand_stacker.apply_oof_top16_cand_stacker(
            charts,
            logits,
            per_model,
            mode="blend",
            cand_slsqp_heads=True,
            top_k=4,
            cand_mlp_epochs=1,
        )
        self.assertEqual([a.shape for a in out_blend_slsqp], [a.shape for a in logits])


if __name__ == "__main__":
    unittest.main()
