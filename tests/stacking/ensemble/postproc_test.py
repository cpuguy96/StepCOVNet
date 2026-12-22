from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

from stepcovnet.stacking.ensemble import postproc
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
        arrow_codes=np.full((n_steps,), 4, dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


class PostprocTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in postproc.__all__))
        for sym in postproc.__all__:
            self.assertTrue(hasattr(postproc, sym), sym)

    def test_mask_knn_postproc_and_oof_calibration(self) -> None:
        charts = [_toy_chart(f"song_{i}") for i in range(3)]
        logits_seq = [
            np.zeros((4, constants.N_ARROW_CLASSES), dtype=np.float32) for _ in charts
        ]

        probs = np.full(
            (4, constants.N_ARROW_CLASSES),
            1.0 / constants.N_ARROW_CLASSES,
            dtype=np.float32,
        )
        masked = postproc.apply_chart_valid_action_mask(charts[0], probs)
        self.assertTrue(np.allclose(masked.sum(axis=-1), 1.0, atol=1e-5))

        knn_p = postproc.compute_chart_causal_knn_probs(
            charts[0], charts[0], masked, dataset_config=None, knn_k=2, knn_temp=1.0
        )
        self.assertEqual(knn_p.shape, masked.shape)

        pp = postproc.postproc_chart_logits_sequence(
            charts,
            logits_seq,
            apply_valid_action_mask=True,
            knn_cache_lam=0.1,
            knn_k=2,
            knn_temp=1.0,
            feature_charts=charts,
            dataset_config=None,
        )
        self.assertEqual(len(pp), 3)

        scaled, _temps = postproc.apply_oof_temperature_scaling(
            charts, logits_seq, n_folds=2
        )
        self.assertEqual(len(scaled), 3)

        cal, _meta = postproc.apply_oof_causal_song_cal(charts, logits_seq, n_folds=2)
        self.assertEqual(len(cal), 3)

    def test_apply_chart_valid_action_mask_uses_lut_and_matches_per_step(self) -> None:
        rng = np.random.default_rng(7)
        n_steps = 10
        hold_states = rng.integers(0, 2, size=(n_steps, 4)).astype(np.float32)
        ch = datasets.SelectionChart(
            song_key="lut_song",
            difficulty="Challenge",
            meter=10,
            bpm=140.0,
            density=4.0,
            times_sec=np.linspace(0.0, 2.0, n_steps, dtype=np.float64),
            beats=np.linspace(0.0, 4.0, n_steps, dtype=np.float64),
            arrow_codes=np.full((n_steps,), 4, dtype=np.int64),
            delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
            delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
            beat_phase=np.zeros((n_steps,), dtype=np.float32),
            hold_states=hold_states,
            audio_path="",
        )
        probs = rng.uniform(
            0.01, 1.0, size=(n_steps, constants.N_ARROW_CLASSES)
        ).astype(np.float32)
        probs /= probs.sum(axis=-1, keepdims=True)
        expected = np.empty_like(probs)
        for t in range(n_steps):
            legal = hold_state.valid_action_mask(
                hold_states[t], is_last_step=(t == n_steps - 1)
            )
            masked_t = np.where(legal, probs[t], 0.0).astype(np.float32)
            expected[t] = masked_t / max(float(masked_t.sum()), 1e-12)

        with mock.patch.object(
            hold_state,
            "valid_action_mask",
            side_effect=AssertionError("should use vectorized LUT"),
            autospec=True,
        ):
            actual = postproc.apply_chart_valid_action_mask(ch, probs)
        np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_postproc_empty_single_step_and_validation_errors(self) -> None:
        ch_empty = _toy_chart("e0", 0)
        ch_one = _toy_chart("e1", 1)
        l0 = np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)
        p0 = np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)
        l1 = np.zeros((1, constants.N_ARROW_CLASSES), dtype=np.float32)
        p1 = np.full(
            (1, constants.N_ARROW_CLASSES),
            1.0 / constants.N_ARROW_CLASSES,
            dtype=np.float32,
        )
        assert postproc.chart_valid_action_mask_matrix(ch_empty).shape == (0, 256)
        assert postproc.apply_chart_valid_action_mask(ch_empty, p0) is p0
        np.testing.assert_allclose(
            postproc.compute_chart_causal_knn_probs(ch_one, ch_one, p1), p1
        )
        out = postproc.postproc_chart_logits_sequence(
            [ch_empty, ch_one],
            [l0, l1],
            apply_valid_action_mask=True,
            knn_cache_lam=0.2,
            feature_charts=[ch_empty, ch_one],
        )
        self.assertEqual(out[0].shape, (0, 256))
        self.assertEqual(out[1].shape, (1, 256))

        ch_two = _toy_chart("s2", 2)
        l2 = np.zeros((2, constants.N_ARROW_CLASSES), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, ">= 2 unique songs"):
            postproc.apply_oof_temperature_scaling([ch_two], [l2])
        with self.assertRaisesRegex(ValueError, ">= 2 unique songs"):
            postproc.apply_oof_causal_song_cal([ch_two], [l2])
        cal_with_empty, _ = postproc.apply_oof_causal_song_cal(
            [ch_empty, ch_one, _toy_chart("a", 2), _toy_chart("b", 2)],
            [l0, l1, l2, l2],
            n_folds=2,
        )
        self.assertEqual(cal_with_empty[0].shape, (0, 256))


if __name__ == "__main__":
    unittest.main()
