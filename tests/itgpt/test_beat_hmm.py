"""Tests for Soft Forward-Backward HMM beat-pattern marginal decoding."""

from __future__ import annotations

import itertools
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet.ddcl import constants as ddcl_constants
from stepcovnet.ddcl import datasets as ddcl_datasets
from stepcovnet.itgpt import (
    arch_families,
    beat_hmm,
    config,
    constants,
    evaluation,
)


def _synthetic_chart(
    slots: np.ndarray,
    *,
    song_key: str = "bundle/song",
    audio_val: float = 0.25,
) -> ddcl_datasets.DdclChart:
    n_beats = int(slots.shape[0])
    return ddcl_datasets.DdclChart(
        song_key=song_key,
        difficulty="hard",
        meter=8,
        beat_audio=np.full((n_beats, 24, 16), audio_val, dtype=np.float16),
        stream=np.full((n_beats, ddcl_constants.STREAM_DIM), 140.0, dtype=np.float32),
        slots=slots.astype(np.float32),
        memlen=0,
    )


class BeatHmmTest(unittest.TestCase):
    """Verify exactness, numerical stability, split leakage guard, and zero grounding."""

    def test_soft_forward_backward_matches_brute_force_enumeration(self) -> None:
        vocab_patterns = np.zeros((3, constants.N_SLOTS), dtype=np.float64)
        vocab_patterns[1, 0] = 1.0
        vocab_patterns[2, 24] = 1.0
        log_uni = np.log(np.array([0.5, 0.3, 0.2], dtype=np.float64))
        trans = np.array(
            [
                [0.6, 0.25, 0.15],
                [0.2, 0.55, 0.25],
                [0.15, 0.35, 0.5],
            ],
            dtype=np.float64,
        )
        log_trans = np.log(trans)
        rng = np.random.default_rng(123)
        seq_len = 4
        logits = rng.normal(0.0, 1.5, size=(seq_len, constants.N_SLOTS))
        gamma = 0.25

        # Exact brute-force enumeration over all K^L = 3^4 = 81 paths.
        emit = logits @ vocab_patterns.T
        path_weights = np.zeros(3**seq_len, dtype=np.float64)
        paths = list(itertools.product(range(3), repeat=seq_len))
        log_scores = np.empty(len(paths), dtype=np.float64)
        for p_idx, path in enumerate(paths):
            score = gamma * log_uni[path[0]] + emit[0, path[0]]
            for t in range(1, seq_len):
                score += gamma * log_trans[path[t - 1], path[t]] + emit[t, path[t]]
            log_scores[p_idx] = score
        log_scores -= float(np.max(log_scores))
        path_weights = np.exp(log_scores)
        path_weights /= float(path_weights.sum())

        brute_post = np.zeros((seq_len, 3), dtype=np.float64)
        for path, w in zip(paths, path_weights, strict=True):
            for t, s in enumerate(path):
                brute_post[t, s] += w
        brute_probs = np.clip(brute_post @ vocab_patterns, 1e-6, 1.0 - 1e-6)

        fast_probs = beat_hmm.soft_forward_backward_hmm_probs(
            logits, vocab_patterns, log_uni, log_trans, gamma=gamma
        )
        np.testing.assert_allclose(fast_probs, brute_probs, atol=1e-12, rtol=1e-12)

    def test_long_sequence_log_space_stability_and_wrappers(self) -> None:
        s0 = np.zeros((6, constants.N_SLOTS), dtype=np.float32)
        s0[0, 0] = 1.0
        s0[1, 24] = 1.0
        s0[2, 0] = 1.0
        s0[3, [0, 12]] = 1.0  # rare / extra pattern
        chart = _synthetic_chart(s0)
        vocab, log_uni, log_trans = beat_hmm.mine_beat_vocab_transitions(
            [chart], vocab_size=2, smoothing=1.0
        )
        self.assertEqual(vocab.shape, (3, constants.N_SLOTS))
        self.assertEqual(log_uni.shape, (3,))
        self.assertEqual(log_trans.shape, (3, 3))
        self.assertTrue(np.isfinite(log_uni).all())
        self.assertTrue(np.isfinite(log_trans).all())

        rng = np.random.default_rng(7)
        extreme_logits = rng.uniform(-25.0, 25.0, size=(2000, constants.N_SLOTS))
        probs = beat_hmm.soft_forward_backward_hmm_probs(
            extreme_logits, vocab, log_uni, log_trans, gamma=0.20
        )
        self.assertEqual(probs.shape, (2000, constants.N_SLOTS))
        self.assertTrue(np.isfinite(probs).all())
        self.assertGreaterEqual(float(probs.min()), 1e-6)
        self.assertLessEqual(float(probs.max()), 1.0 - 1e-6)

        # Torch 3D + NumPy 2D/flat batch parity.
        l_np = rng.normal(0.0, 1.0, size=(2, 12, constants.N_SLOTS)).astype(np.float32)
        l_t = torch.from_numpy(l_np.copy())
        out_t = beat_hmm.soft_forward_backward_hmm_blend(
            l_t, vocab, log_uni, log_trans, gamma=0.15, alpha=0.35
        )
        self.assertIsInstance(out_t, torch.Tensor)
        self.assertEqual(out_t.dtype, torch.float32)
        out_np_0 = beat_hmm.soft_forward_backward_hmm_blend(
            l_np[0], vocab, log_uni, log_trans, gamma=0.15, alpha=0.35
        )
        out_np_1 = beat_hmm.soft_forward_backward_hmm_blend(
            l_np[1], vocab, log_uni, log_trans, gamma=0.15, alpha=0.35
        )
        np.testing.assert_allclose(out_t[0].numpy(), out_np_0, atol=1e-5)
        np.testing.assert_allclose(out_t[1].numpy(), out_np_1, atol=1e-5)

        p_in = 1.0 / (1.0 + np.exp(-l_np.reshape(24, constants.N_SLOTS)))
        nz_flat = np.ones((24,), dtype=bool)
        nz_flat[12:15] = False
        p_flat_out = beat_hmm.apply_soft_hmm_prob_blend_flat(
            p_in,
            np.array([0, 12, 24], dtype=np.int64),
            vocab,
            log_uni,
            log_trans,
            gamma=0.15,
            alpha=0.35,
            audio_nonzero=nz_flat,
        )
        np.testing.assert_allclose(p_flat_out[12:15], p_in[12:15], atol=0.0)

    def test_mine_transitions_refuses_val_test_splits(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ds_cfg = config.ItgptDatasetConfig(
                training_index_path=f"{tmpdir}/missing.json",
                lazy_mert_cache_size=0,
                cache_features=True,
            )
            for bad_split in ("val", "test", "VAL"):
                with self.assertRaises(ValueError):
                    beat_hmm.mine_transitions_for_split(ds_cfg, split=bad_split)

            s = np.zeros((4, constants.N_SLOTS), dtype=np.float32)
            s[0, 0] = 1.0
            chart = _synthetic_chart(s)
            with mock.patch.object(
                beat_hmm.datasets,
                "load_split_charts",
                return_value=[chart],
            ) as spy_load:
                vocab, _, _ = beat_hmm.mine_transitions_for_split(ds_cfg, split="train")
            self.assertEqual(vocab.shape, (127, constants.N_SLOTS))
            loaded_cfg = spy_load.call_args.args[0]
            self.assertEqual(spy_load.call_args.args[1], "train")
            self.assertFalse(loaded_cfg.cache_features)
            self.assertGreaterEqual(loaded_cfg.lazy_mert_cache_size, 1)

    def test_audio_nonzero_preserves_zeros_grounding_and_eval_integration(
        self,
    ) -> None:
        s = np.zeros((8, constants.N_SLOTS), dtype=np.float32)
        s[0, 0] = 1.0
        s[2, 24] = 1.0
        chart = _synthetic_chart(s, audio_val=0.3)
        vocab, log_uni, log_trans = beat_hmm.mine_beat_vocab_transitions(
            [chart], vocab_size=4, smoothing=1.0
        )

        # audio_nonzero=False leaves slot_logits verbatim.
        logits = torch.full((2, 8, constants.N_SLOTS), -3.0, dtype=torch.float32)
        nz_mask = torch.ones((2, 8), dtype=torch.bool)
        nz_mask[1, :] = False
        blended = beat_hmm.soft_forward_backward_hmm_blend(
            logits,
            vocab,
            log_uni,
            log_trans,
            gamma=0.20,
            alpha=0.50,
            audio_nonzero=nz_mask,
        )
        torch.testing.assert_close(blended[1], logits[1], atol=0.0, rtol=0.0)
        self.assertFalse(torch.allclose(blended[0], logits[0]))

        # End-to-end grounding with BiGLAConformer keeps zeros_n_pred == 0.
        torch.manual_seed(5)
        model = arch_families.build_arch_model(
            arch_families.ARCH_BIGLA_CONFORMER,
            d_model=16,
            n_heads=2,
            n_layers=1,
            cnn_hidden=4,
            dropout_rate=0.0,
            drop_path_rate=0.0,
            cond_dim=8,
            d_skip=8,
            audio_feature_type="mert",
            feature_dim=16,
        ).eval()
        none_preds, _, _ = evaluation.predict_charts_slots_and_holds(
            model,
            [chart],
            max_beats=constants.CHUNK_ALIGN,
            beat_hmm_alpha=0.35,
            beat_hmm_gamma=0.15,
            beat_hmm_params=(vocab, log_uni, log_trans),
        )
        report = evaluation.evaluate_audio_grounding(
            model,
            [chart],
            max_beats=constants.CHUNK_ALIGN,
            none_predictions=none_preds,
            beat_hmm_alpha=0.35,
            beat_hmm_gamma=0.15,
            beat_hmm_params=(vocab, log_uni, log_trans),
        )
        self.assertEqual(report.conditions["zeros"].n_pred, 0)


if __name__ == "__main__":
    unittest.main()
