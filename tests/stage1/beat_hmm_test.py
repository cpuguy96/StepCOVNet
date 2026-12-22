from __future__ import annotations

import itertools
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import beat_hmm, config, constants, evaluation
from stepcovnet.stage1.models import families as arch_families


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
                autospec=True,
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

    def test_dynamic_gamma_t_matches_brute_force_and_batch_flat(self) -> None:
        vocab_patterns = np.zeros((3, constants.N_SLOTS), dtype=np.float64)
        vocab_patterns[1, 0] = 1.0
        vocab_patterns[2, 24] = 1.0
        log_uni = np.log(np.array([0.5, 0.3, 0.2], dtype=np.float64))
        log_trans = np.log(
            np.array(
                [
                    [0.6, 0.25, 0.15],
                    [0.2, 0.55, 0.25],
                    [0.15, 0.35, 0.5],
                ],
                dtype=np.float64,
            )
        )
        rng = np.random.default_rng(456)
        seq_len = 4
        logits = rng.normal(0.0, 1.4, size=(seq_len, constants.N_SLOTS))
        p_same = np.array([0.5, 0.05, 0.92, 0.18], dtype=np.float64)
        gamma0 = 0.15
        g_min = 0.02
        g_max = 0.35
        gamma_t = g_min + (g_max - g_min) * p_same

        emit = logits @ vocab_patterns.T
        paths = list(itertools.product(range(3), repeat=seq_len))
        log_scores = np.empty(len(paths), dtype=np.float64)
        for p_idx, path in enumerate(paths):
            score = gamma0 * log_uni[path[0]] + emit[0, path[0]]
            for t in range(1, seq_len):
                score += gamma_t[t] * log_trans[path[t - 1], path[t]] + emit[t, path[t]]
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
            logits,
            vocab_patterns,
            log_uni,
            log_trans,
            gamma=gamma0,
            same_pattern_probs=p_same,
            gamma_min=g_min,
            gamma_max=g_max,
        )
        np.testing.assert_allclose(fast_probs, brute_probs, atol=1e-12, rtol=1e-12)

        # Equal bounds reduce identically to static gamma.
        static_probs = beat_hmm.soft_forward_backward_hmm_probs(
            logits, vocab_patterns, log_uni, log_trans, gamma=0.20
        )
        const_dyn = beat_hmm.soft_forward_backward_hmm_probs(
            logits,
            vocab_patterns,
            log_uni,
            log_trans,
            gamma=0.20,
            same_pattern_probs=p_same,
            gamma_min=0.20,
            gamma_max=0.20,
        )
        np.testing.assert_allclose(const_dyn, static_probs, atol=1e-12, rtol=1e-12)

        # Torch 3D blend + flat-offset blend parity and ~audio_nonzero gating.
        logits_2 = rng.normal(0.0, 1.0, size=(2, seq_len, constants.N_SLOTS)).astype(
            np.float32
        )
        p_same_2 = np.stack([p_same, p_same[::-1]], axis=0).astype(np.float32)
        nz_2 = np.ones((2, seq_len), dtype=bool)
        nz_2[1, 2:] = False
        out_t = beat_hmm.soft_forward_backward_hmm_blend(
            torch.from_numpy(logits_2),
            vocab_patterns,
            log_uni,
            log_trans,
            gamma=gamma0,
            alpha=0.4,
            audio_nonzero=torch.from_numpy(nz_2),
            same_pattern_probs=torch.from_numpy(p_same_2),
            gamma_min=g_min,
            gamma_max=g_max,
        )
        torch.testing.assert_close(
            out_t[1, 2:], torch.from_numpy(logits_2[1, 2:]), atol=0.0, rtol=0.0
        )
        p_in_flat = 1.0 / (1.0 + np.exp(-logits_2.reshape(2 * seq_len, -1)))
        p_flat = beat_hmm.apply_soft_hmm_prob_blend_flat(
            p_in_flat,
            np.array([0, seq_len, 2 * seq_len], dtype=np.int64),
            vocab_patterns,
            log_uni,
            log_trans,
            gamma=gamma0,
            alpha=0.4,
            audio_nonzero=nz_2.reshape(-1),
            same_pattern_probs=p_same_2.reshape(-1),
            gamma_min=g_min,
            gamma_max=g_max,
        )
        np.testing.assert_allclose(
            p_flat[seq_len + 2 :], p_in_flat[seq_len + 2 :], atol=0.0
        )

        with self.assertRaises(ValueError):
            beat_hmm.soft_forward_backward_hmm_probs(
                logits,
                vocab_patterns,
                log_uni,
                log_trans,
                same_pattern_probs=p_same,
                gamma_min=0.02,
            )

    def test_dynamic_hmm_transition_head_grounding_and_npz_roundtrip(self) -> None:
        s = np.zeros((8, constants.N_SLOTS), dtype=np.float32)
        s[0, 0] = 1.0
        s[1, 0] = 1.0
        s[3, 24] = 1.0
        chart = _synthetic_chart(s, audio_val=0.35)
        vocab, log_uni, log_trans = beat_hmm.mine_beat_vocab_transitions(
            [chart], vocab_size=4, smoothing=1.0
        )
        torch.manual_seed(11)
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
            beat_vocab_size=4,
            beat_transition_head=True,
        ).eval()
        out_aux: dict[str, list[np.ndarray]] = {}
        none_preds, _, _ = evaluation.predict_charts_slots_and_holds(
            model,
            [chart],
            max_beats=constants.CHUNK_ALIGN,
            beat_hmm_alpha=0.45,
            beat_hmm_gamma=0.15,
            beat_hmm_params=(vocab, log_uni, log_trans),
            beat_hmm_gamma_min=0.02,
            beat_hmm_gamma_max=0.35,
            out_aux=out_aux,
        )
        self.assertIn("beat_transition_probs", out_aux)
        trans_probs = out_aux["beat_transition_probs"]
        self.assertEqual(len(trans_probs), 1)
        self.assertEqual(trans_probs[0].shape, (8,))
        self.assertTrue(np.all((trans_probs[0] >= 0.0) & (trans_probs[0] <= 1.0)))

        report = evaluation.evaluate_audio_grounding(
            model,
            [chart],
            max_beats=constants.CHUNK_ALIGN,
            none_predictions=none_preds,
            beat_hmm_alpha=0.45,
            beat_hmm_gamma=0.15,
            beat_hmm_params=(vocab, log_uni, log_trans),
            beat_hmm_gamma_min=0.02,
            beat_hmm_gamma_max=0.35,
        )
        self.assertEqual(report.conditions["zeros"].n_pred, 0)

        with tempfile.TemporaryDirectory() as tmpdir:
            npz_path = f"{tmpdir}/dyn_val.npz"
            evaluation.save_val_probs_npz(
                npz_path,
                [chart],
                none_preds,
                beat_transition_probs=trans_probs,
            )
            with np.load(npz_path, allow_pickle=False) as loaded:
                self.assertIn("beat_transition_probs", loaded)
                self.assertEqual(loaded["beat_transition_probs"].dtype, np.float16)
                self.assertEqual(loaded["beat_transition_probs"].shape, (8,))

    def test_beat_hmm_validation_and_edge_cases(self) -> None:
        s = np.zeros((4, constants.N_SLOTS), dtype=np.float32)
        s[0, 0] = 1.0
        chart = _synthetic_chart(s, audio_val=0.5)
        vocab = np.zeros((2, constants.N_SLOTS), dtype=np.float64)
        vocab[1, 0] = 1.0
        log_uni = np.log(np.array([0.5, 0.5], dtype=np.float64))
        log_trans = np.log(np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.float64))

        # mine_beat_vocab_transitions errors & empty chart skip & numpy vocab
        with self.assertRaises(ValueError):
            beat_hmm.mine_beat_vocab_transitions([])
        with self.assertRaises(ValueError):
            beat_hmm.mine_beat_vocab_transitions([chart], smoothing=0.0)
        with self.assertRaises(ValueError):
            beat_hmm.mine_beat_vocab_transitions(
                [chart], vocab_patterns=np.zeros((2, 4))
            )
        with self.assertRaises(ValueError):
            beat_hmm.mine_beat_vocab_transitions(
                [chart], vocab_patterns=np.zeros((0, 48))
            )
        empty_ch = _synthetic_chart(np.empty((0, 48), dtype=np.float32))
        one_beat_ch = _synthetic_chart(np.zeros((1, 48), dtype=np.float32))
        v, lu, lt = beat_hmm.mine_beat_vocab_transitions(
            [empty_ch, one_beat_ch, chart], vocab_patterns=torch.from_numpy(vocab)
        )
        self.assertEqual(v.shape, (2, 48))

        # mine_transitions_for_split refuses non-train
        from stepcovnet.stage1 import config as s1_config

        with self.assertRaises(ValueError):
            beat_hmm.mine_transitions_for_split(
                s1_config.ItgptDatasetConfig(training_index_path="x.json"),
                split="val",
            )

        # resolve_gamma_bounds & validate_beat_card_weight
        with self.assertRaises(ValueError):
            beat_hmm.resolve_gamma_bounds(-0.1, 0.2)
        with self.assertRaises(ValueError):
            beat_hmm.validate_beat_card_weight(-0.1)

        # soft_forward_backward_hmm_probs validation & seq_len==0
        with self.assertRaises(ValueError):
            beat_hmm.soft_forward_backward_hmm_probs(
                np.zeros((2, 4)), vocab, log_uni, log_trans
            )
        with self.assertRaises(ValueError):
            beat_hmm.soft_forward_backward_hmm_probs(
                np.zeros((2, 48)), vocab, log_uni, log_trans, gamma=-1.0
            )
        with self.assertRaises(ValueError):
            beat_hmm.soft_forward_backward_hmm_probs(
                np.zeros((2, 48)),
                vocab,
                log_uni,
                log_trans,
                same_pattern_probs=np.zeros((3,)),
            )
        with self.assertRaises(ValueError):
            beat_hmm.soft_forward_backward_hmm_probs(
                np.zeros((2, 48)),
                vocab,
                log_uni,
                log_trans,
                same_pattern_probs=np.array([np.nan, 0.5]),
            )
        with self.assertRaises(ValueError):
            beat_hmm.soft_forward_backward_hmm_probs(
                np.zeros((2, 48)),
                vocab,
                log_uni,
                log_trans,
                beat_card_logits=np.zeros((3, 2)),
                beat_card_weight=0.5,
            )
        with self.assertRaises(ValueError):
            beat_hmm.soft_forward_backward_hmm_probs(
                np.zeros((2, 48)),
                vocab,
                log_uni,
                log_trans,
                beat_card_logits=np.array([[np.nan, 0.0], [0.0, 0.0]]),
                beat_card_weight=0.5,
            )
        empty_out = beat_hmm.soft_forward_backward_hmm_probs(
            np.empty((0, 48)),
            vocab,
            log_uni,
            log_trans,
            beat_card_logits=np.empty((0, 2)),
            beat_card_weight=0.5,
        )
        self.assertEqual(empty_out.shape, (0, 48))

        # soft_forward_backward_hmm_blend errors & alpha==0
        raw = np.zeros((2, 48), dtype=np.float32)
        with self.assertRaises(ValueError):
            beat_hmm.soft_forward_backward_hmm_blend(
                raw, vocab, log_uni, log_trans, alpha=1.5
            )
        with self.assertRaises(ValueError):
            beat_hmm.soft_forward_backward_hmm_blend(
                raw, vocab, log_uni, log_trans, gamma=-0.1
            )
        self.assertIs(
            beat_hmm.soft_forward_backward_hmm_blend(
                raw, vocab, log_uni, log_trans, alpha=0.0
            ),
            raw,
        )
        with self.assertRaises(ValueError):
            beat_hmm.soft_forward_backward_hmm_blend(
                np.zeros((2, 4)), vocab, log_uni, log_trans
            )
        with self.assertRaises(ValueError):
            beat_hmm.soft_forward_backward_hmm_blend(
                raw, vocab, log_uni, log_trans, audio_nonzero=np.ones((3,), dtype=bool)
            )
        with self.assertRaises(ValueError):
            beat_hmm.soft_forward_backward_hmm_blend(
                raw, vocab, log_uni, log_trans, same_pattern_probs=np.ones((3,))
            )
        with self.assertRaises(ValueError):
            beat_hmm.soft_forward_backward_hmm_blend(
                raw,
                vocab,
                log_uni,
                log_trans,
                same_pattern_probs=np.array([np.nan, 0.0]),
            )
        with self.assertRaises(ValueError):
            beat_hmm.soft_forward_backward_hmm_blend(
                raw,
                vocab,
                log_uni,
                log_trans,
                beat_card_logits=np.zeros((3, 2)),
                beat_card_weight=0.5,
            )

        # blend_prob_array alpha==0 and empty
        p_in = np.full((2, 48), 0.5, dtype=np.float32)
        self.assertIs(
            beat_hmm.blend_prob_array(p_in, vocab, log_uni, log_trans, alpha=0.0), p_in
        )
        self.assertEqual(
            beat_hmm.blend_prob_array(
                np.empty((0, 48)), vocab, log_uni, log_trans, alpha=0.5
            ).shape,
            (0, 48),
        )

        # apply_soft_hmm_prob_blend_flat validation errors
        with self.assertRaises(ValueError):
            beat_hmm.apply_soft_hmm_prob_blend_flat(
                p_in, np.array([0]), vocab, log_uni, log_trans, alpha=0.5
            )
        with self.assertRaises(ValueError):
            beat_hmm.apply_soft_hmm_prob_blend_flat(
                p_in,
                np.array([0, 2]),
                vocab,
                log_uni,
                log_trans,
                alpha=0.5,
                same_pattern_probs=np.zeros((5,)),
            )
        with self.assertRaises(ValueError):
            beat_hmm.apply_soft_hmm_prob_blend_flat(
                p_in,
                np.array([0, 2]),
                vocab,
                log_uni,
                log_trans,
                alpha=0.5,
                beat_card_logits=np.zeros((5, 2)),
                beat_card_weight=0.5,
            )

        # blend_chart_prob_predictions validation errors & chart without beat_audio
        with self.assertRaises(ValueError):
            beat_hmm.blend_chart_prob_predictions(
                [chart], [], vocab, log_uni, log_trans
            )
        with self.assertRaises(ValueError):
            beat_hmm.blend_chart_prob_predictions(
                [chart], [p_in], vocab, log_uni, log_trans, same_pattern_probs=[]
            )
        with self.assertRaises(ValueError):
            beat_hmm.blend_chart_prob_predictions(
                [chart], [p_in], vocab, log_uni, log_trans, beat_card_logits=[]
            )
        no_audio_ch = types.SimpleNamespace(beat_audio=None)
        out_na = beat_hmm.blend_chart_prob_predictions(
            [no_audio_ch], [p_in], vocab, log_uni, log_trans, alpha=0.3
        )
        self.assertEqual(out_na[0].shape, (2, 48))
        # Valid beat_card_logits with non-empty sequence covers 248, 328-333, 500->503, 506->512
        card_out = beat_hmm.soft_forward_backward_hmm_probs(
            np.zeros((2, 48), dtype=np.float64),
            vocab,
            log_uni,
            log_trans,
            beat_card_logits=np.zeros((2, 3), dtype=np.float64),
            beat_card_weight=0.5,
        )
        self.assertEqual(card_out.shape, (2, 48))
        # blend_prob_array without audio_nonzero covers 598; flat alpha=0 covers 627
        b_no_nz = beat_hmm.blend_prob_array(p_in, vocab, log_uni, log_trans, alpha=0.3)
        self.assertEqual(b_no_nz.shape, (2, 48))
        b_flat_0 = beat_hmm.apply_soft_hmm_prob_blend_flat(
            p_in, np.array([0, 2]), vocab, log_uni, log_trans, alpha=0.0
        )
        np.testing.assert_array_equal(b_flat_0, p_in)
        # flat with valid card_logits covers 648->653
        b_flat_c = beat_hmm.apply_soft_hmm_prob_blend_flat(
            p_in,
            np.array([0, 2]),
            vocab,
            log_uni,
            log_trans,
            alpha=0.3,
            beat_card_logits=np.zeros((2, 3), dtype=np.float64),
            beat_card_weight=0.5,
        )
        self.assertEqual(b_flat_c.shape, (2, 48))
        # same_pattern_probs with audio_nonzero=None covers 500->503
        b_sp_nonz = beat_hmm.soft_forward_backward_hmm_blend(
            raw,
            vocab,
            log_uni,
            log_trans,
            alpha=0.3,
            same_pattern_probs=np.array([0.2, 0.8], dtype=np.float64),
        )
        self.assertEqual(b_sp_nonz.shape, (2, 48))
        out_a0 = beat_hmm.blend_chart_prob_predictions(
            [no_audio_ch], [p_in], vocab, log_uni, log_trans, alpha=0.0
        )
        self.assertEqual(out_a0[0].shape, (2, 48))


if __name__ == "__main__":
    unittest.main()
