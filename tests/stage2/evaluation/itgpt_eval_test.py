from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.stage2 import config, constants, datasets, models
from stepcovnet.stage2.evaluation import itgpt_eval


def _toy_chart(n_steps: int = 6) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key="song_a",
        difficulty="Challenge",
        meter=10,
        bpm=140.0,
        density=4.0,
        times_sec=np.linspace(0.0, 1.0, n_steps, dtype=np.float64),
        beats=np.linspace(0.0, 2.0, n_steps, dtype=np.float64),
        arrow_codes=np.ones((n_steps,), dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


class ItgptEvalTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in itgpt_eval.__all__))
        for sym in itgpt_eval.__all__:
            self.assertTrue(hasattr(itgpt_eval, sym), sym)

    def test_sliding_windows_and_chart_batch(self) -> None:
        wins = itgpt_eval.compute_itgpt_sliding_windows(7, 4)
        self.assertGreaterEqual(len(wins), 2)
        self.assertEqual(wins[0], (0, 4, 0))

        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=4,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_ITGPT,
                d_model=16,
                n_heads=2,
                n_audio_layers=1,
                n_pre_cross_layers=1,
                n_cross_layers=1,
                n_post_cross_layers=1,
            ),
            run=config.SelectionRunConfig(),
        )
        mdl = models.build_selection_model(exp).eval()
        dev = torch.device("cpu")
        ch = _toy_chart(6)
        aux_dim = datasets.build_aux_features(ch, exp.dataset).shape[1]
        prev_win = np.zeros((4,), dtype=np.int64)
        aux_win = np.zeros((4, aux_dim), dtype=np.float32)
        out = itgpt_eval.run_itgpt_window(
            mdl,
            prev_win,
            aux_win,
            None,
            ctx=4,
            device=dev,
            pad_to_ctx=False,
            amp_dtype=None,
        )
        self.assertEqual(out.shape, (4, constants.N_ARROW_CLASSES))

        logits = itgpt_eval.predict_itgpt_chart_batch(
            mdl,
            np.zeros((1, 6), dtype=np.int64),
            np.zeros((1, 6, aux_dim), dtype=np.float32),
            None,
            ctx=4,
            device=dev,
            pad_to_ctx=False,
            amp_dtype=None,
        )
        self.assertEqual(logits.shape, (1, 6, constants.N_ARROW_CLASSES))

        recorded: list[tuple[int, np.ndarray]] = []
        itgpt_eval.dispatch_itgpt_charts_window_batched(
            mdl,
            [(0, _toy_chart(6))],
            exp,
            device=dev,
            audio_corruption=constants.GROUNDING_NONE,
            seed=0,
            k4_tta=False,
            k4_tta_blend_mode="logits",
            k4_tta_keep_step0=True,
            eval_amp=None,
            window_batch_size=4,
            pad_to_ctx=False,
            on_chart_logits=lambda idx, _c, fin, _m0: recorded.append((idx, fin)),
        )
        self.assertEqual(len(recorded), 1)
        self.assertEqual(recorded[0][1].shape, (6, constants.N_ARROW_CLASSES))

    def test_full_left_context_opt_in_preserves_default_and_fixes_overlap(self) -> None:
        # Default (full_left_context=False) preserves exact legacy sliding windows.
        self.assertEqual(
            itgpt_eval.compute_itgpt_sliding_windows(7, 4),
            [(0, 4, 0), (2, 6, 0), (3, 7, 1)],
        )
        self.assertEqual(
            itgpt_eval.compute_itgpt_sliding_windows(7, 4, full_left_context=False),
            [(0, 4, 0), (2, 6, 0), (3, 7, 1)],
        )
        # Opt-in full_left_context=True never overwrites previously scored steps.
        self.assertEqual(
            itgpt_eval.compute_itgpt_sliding_windows(7, 4, full_left_context=True),
            [(0, 4, 0), (2, 6, 2), (3, 7, 3)],
        )
        self.assertEqual(
            itgpt_eval.compute_itgpt_sliding_windows(800, 512, full_left_context=True),
            [(0, 512, 0), (256, 768, 256), (288, 800, 480)],
        )

        # Verify bit-identical default path and left-context preservation when enabled.
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=4,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_ITGPT,
                d_model=16,
                n_heads=2,
                n_audio_layers=1,
                n_pre_cross_layers=1,
                n_cross_layers=1,
                n_post_cross_layers=1,
            ),
            run=config.SelectionRunConfig(),
        )
        torch.manual_seed(17)
        mdl = models.build_selection_model(exp).eval()
        dev = torch.device("cpu")
        ch = _toy_chart(7)
        aux_seq = datasets.build_aux_features(ch, exp.dataset)
        prev_seq = np.array(
            [constants.START_TOKEN_ID, 1, 2, 3, 4, 5, 6], dtype=np.int64
        )

        win0_logits = itgpt_eval.run_itgpt_window(
            mdl,
            prev_seq[:4],
            aux_seq[:4],
            None,
            ctx=4,
            device=dev,
            pad_to_ctx=False,
            amp_dtype=None,
        )
        default_logits = itgpt_eval.predict_itgpt_chart_batch(
            mdl,
            prev_seq[np.newaxis, :],
            aux_seq[np.newaxis, :, :],
            None,
            ctx=4,
            device=dev,
            pad_to_ctx=False,
            amp_dtype=None,
        )[0]
        explicit_false_logits = itgpt_eval.predict_itgpt_chart_batch(
            mdl,
            prev_seq[np.newaxis, :],
            aux_seq[np.newaxis, :, :],
            None,
            ctx=4,
            device=dev,
            pad_to_ctx=False,
            amp_dtype=None,
            full_left_context=False,
        )[0]
        full_ctx_logits = itgpt_eval.predict_itgpt_chart_batch(
            mdl,
            prev_seq[np.newaxis, :],
            aux_seq[np.newaxis, :, :],
            None,
            ctx=4,
            device=dev,
            pad_to_ctx=False,
            amp_dtype=None,
            full_left_context=True,
        )[0]
        np.testing.assert_array_equal(default_logits, explicit_false_logits)
        # Default path overwrites index 2 with window (2, 6) step 0 (0 left context).
        self.assertFalse(np.allclose(default_logits[2], win0_logits[2]))
        # full_left_context=True preserves window (0, 4) predictions across [0:4].
        np.testing.assert_allclose(full_ctx_logits[:4], win0_logits, atol=1e-6)

        # Verify dispatch_itgpt_charts_window_batched & evaluation wrappers.
        from stepcovnet.stage2 import eval as stage2_eval
        from stepcovnet.stage2 import evaluation

        bat_def = evaluation.predict_charts_logits_batched(
            mdl, [ch], exp, device=dev, precision="fp32", eval_chart_batch_size=4
        )[0]
        bat_full = evaluation.predict_charts_logits_batched(
            mdl,
            [ch],
            exp,
            device=dev,
            precision="fp32",
            eval_chart_batch_size=4,
            full_left_context=True,
        )[0]
        sin_def = evaluation.predict_chart_logits(
            mdl, ch, exp, device=dev, precision="fp32"
        )
        sin_full = evaluation.predict_chart_logits(
            mdl, ch, exp, device=dev, precision="fp32", full_left_context=True
        )
        np.testing.assert_allclose(bat_def, sin_def, atol=1e-6)
        np.testing.assert_allclose(bat_full, sin_full, atol=1e-6)
        self.assertFalse(np.allclose(bat_def, bat_full))

        parser = stage2_eval.build_eval_parser()
        self.assertFalse(parser.parse_args([]).full_left_context)
        self.assertTrue(parser.parse_args(["--full_left_context"]).full_left_context)
        rep_def = stage2_eval.evaluate_loaded_model(
            mdl,
            [ch],
            exp,
            checkpoint_label="test.pt",
            checkpoint_extra={},
            split="val",
            device=dev,
            seed=42,
            precision="fp32",
            diagnose_grounding=False,
            diagnose_freerun=False,
            freerun_batch_size=4,
            freerun_greedy=False,
            freerun_rep_penalty=1.0,
            k4_tta=False,
            k4_tta_blend_mode="probs",
            k4_tta_keep_step0=False,
            corpus_breakdown=False,
        )
        rep_full = stage2_eval.evaluate_loaded_model(
            mdl,
            [ch],
            exp,
            checkpoint_label="test.pt",
            checkpoint_extra={},
            split="val",
            device=dev,
            seed=42,
            precision="fp32",
            diagnose_grounding=False,
            diagnose_freerun=False,
            freerun_batch_size=4,
            freerun_greedy=False,
            freerun_rep_penalty=1.0,
            k4_tta=False,
            k4_tta_blend_mode="probs",
            k4_tta_keep_step0=False,
            corpus_breakdown=False,
            full_left_context=True,
        )
        self.assertNotEqual(
            rep_def["eval"]["micro"]["loss"],
            rep_full["eval"]["micro"]["loss"],
        )


if __name__ == "__main__":
    unittest.main()
