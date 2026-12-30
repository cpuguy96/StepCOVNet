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

    def test_itgpt_eval_pad_to_ctx_audio_motif_v3_and_empty_branches(self) -> None:
        from unittest import mock

        dev = torch.device("cpu")
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                context_len=6,
                use_motif_input=True,
                motif_version=3,
                motif_top_k=2,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_ITGPT,
                d_model=16,
                n_heads=2,
                n_audio_layers=1,
                n_pre_cross_layers=1,
                n_cross_layers=0,
                n_post_cross_layers=1,
                mert_dim=4,
                use_motif_v3_attention=True,
            ),
            run=config.SelectionRunConfig(),
        )
        mdl = models.build_selection_model(exp).eval()
        # Empty windows early return + empty dispatch early return
        self.assertEqual(
            itgpt_eval.run_itgpt_windows_batched(
                mdl,
                np.zeros((0, 0), dtype=np.int64),
                np.zeros((0, 0, exp.dataset.aux_dim), dtype=np.float32),
                None,
                ctx=6,
                device=dev,
                pad_to_ctx=True,
                amp_dtype=None,
            ).shape,
            (0, 0, constants.N_ARROW_CLASSES),
        )
        itgpt_eval.dispatch_itgpt_charts_window_batched(
            mdl,
            [],
            exp,
            device=dev,
            audio_corruption=constants.GROUNDING_NONE,
            seed=0,
            k4_tta=False,
            k4_tta_blend_mode="logits",
            k4_tta_keep_step0=True,
            eval_amp=None,
            window_batch_size=2,
            pad_to_ctx=True,
            on_chart_logits=lambda *_a: None,
        )
        self.assertEqual(itgpt_eval.compute_itgpt_sliding_windows(0, 4), [])
        self.assertEqual(
            itgpt_eval.compute_itgpt_sliding_windows(5, 1),
            [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 5, 0)],
        )

        # pad_to_ctx=True with win_len < ctx AND actual < eff_bs, audio, and motif_v3
        out_pad = itgpt_eval.run_itgpt_windows_batched(
            mdl,
            np.zeros((1, 3), dtype=np.int64),
            np.zeros((1, 3, exp.dataset.aux_dim), dtype=np.float32),
            np.zeros((1, 3, 1, 4), dtype=np.float32),
            ctx=6,
            device=dev,
            pad_to_ctx=True,
            amp_dtype=None,
            cand_feats_wins=np.zeros(
                (1, 3, 2, config.effective_motif_v3_cand_dim(exp.dataset, exp.model)),
                dtype=np.float32,
            ),
            cand_targets_wins=np.zeros((1, 3, 2, 4), dtype=np.int64),
            cand_valid_wins=np.zeros((1, 3, 2), dtype=bool),
            tpu_window_batch_size=4,
        )
        self.assertEqual(out_pad.shape, (1, 3, constants.N_ARROW_CLASSES))

        # dispatch_itgpt_charts_window_batched with pad_to_ctx=True, audio, motif_v3, short win_len < ctx
        ch_short = _toy_chart(3)
        cdim = config.effective_motif_v3_cand_dim(exp.dataset, exp.model)
        got: list[np.ndarray] = []
        with (
            mock.patch.object(
                itgpt_eval.eval_common,
                "gather_itgpt_step_audio",
                return_value=np.zeros((3, 1, 4), dtype=np.float32),
                autospec=True,
            ),
            mock.patch.object(
                datasets.SelectionChart,
                "get_motif_v3_candidates",
                return_value=(
                    np.zeros((3, 2, cdim), dtype=np.float32),
                    np.zeros((3, 2, 4), dtype=np.int64),
                    np.zeros((3, 2), dtype=bool),
                ),
                autospec=True,
            ),
        ):
            itgpt_eval.dispatch_itgpt_charts_window_batched(
                mdl,
                [(0, ch_short)],
                exp,
                device=dev,
                audio_corruption=constants.GROUNDING_NONE,
                seed=0,
                k4_tta=False,
                k4_tta_blend_mode="logits",
                k4_tta_keep_step0=True,
                eval_amp=None,
                window_batch_size=3,
                pad_to_ctx=True,
                on_chart_logits=lambda _i, _c, fin, _m0: got.append(fin),
            )
        self.assertEqual(got[0].shape, (3, constants.N_ARROW_CLASSES))
        # Multi-window full_left_context + exact win_len == ctx + pad_to_ctx=False
        self.assertGreaterEqual(
            len(
                itgpt_eval.compute_itgpt_sliding_windows(10, 4, full_left_context=True)
            ),
            2,
        )
        # Single-step window / exact ctx without audio/motif (branches 69->73..124->129)
        exp_plain = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=6,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_ITGPT,
                d_model=16,
                n_heads=2,
                n_audio_layers=0,
                n_pre_cross_layers=1,
                n_cross_layers=0,
                n_post_cross_layers=1,
            ),
            run=config.SelectionRunConfig(),
        )
        mdl_plain = models.build_selection_model(exp_plain).eval()
        out_plain = itgpt_eval.run_itgpt_windows_batched(
            mdl_plain,
            np.zeros((1, 6), dtype=np.int64),
            np.zeros((1, 6, exp_plain.dataset.aux_dim), dtype=np.float32),
            None,
            ctx=6,
            device=dev,
            pad_to_ctx=True,
            amp_dtype=None,
            tpu_window_batch_size=2,
        )
        self.assertEqual(out_plain.shape, (1, 6, constants.N_ARROW_CLASSES))
        # Short window with pad_to_ctx=True and no motif_v3 (69->73, 73->77, 77->82)
        out_short_nom = itgpt_eval.run_itgpt_windows_batched(
            mdl_plain,
            np.zeros((1, 3), dtype=np.int64),
            np.zeros((1, 3, exp_plain.dataset.aux_dim), dtype=np.float32),
            None,
            ctx=6,
            device=dev,
            pad_to_ctx=True,
            amp_dtype=None,
            tpu_window_batch_size=2,
        )
        self.assertEqual(out_short_nom.shape, (1, 3, constants.N_ARROW_CLASSES))
        # dispatch_itgpt_charts_window_batched: win_bs=1 + 1-step + exact-ctx + 2 charts w/ motif_v3
        ch_1 = _toy_chart(1)
        ch_ctx = _toy_chart(6)
        got_m: dict[int, np.ndarray] = {}
        with (
            mock.patch.object(
                itgpt_eval.eval_common,
                "gather_itgpt_step_audio",
                side_effect=[
                    np.zeros((1, 1, 4), dtype=np.float32),
                    np.zeros((6, 1, 4), dtype=np.float32),
                ],
                autospec=True,
            ),
            mock.patch.object(
                datasets.SelectionChart,
                "get_motif_v3_candidates",
                side_effect=[
                    (
                        np.zeros((1, 2, cdim), dtype=np.float32),
                        np.zeros((1, 2, 4), dtype=np.int64),
                        np.zeros((1, 2), dtype=bool),
                    ),
                    (
                        np.zeros((6, 2, cdim), dtype=np.float32),
                        np.zeros((6, 2, 4), dtype=np.int64),
                        np.zeros((6, 2), dtype=bool),
                    ),
                ],
                autospec=True,
            ),
        ):
            itgpt_eval.dispatch_itgpt_charts_window_batched(
                mdl,
                [(0, ch_1), (1, ch_ctx)],
                exp,
                device=dev,
                audio_corruption=constants.GROUNDING_NONE,
                seed=0,
                k4_tta=False,
                k4_tta_blend_mode="logits",
                k4_tta_keep_step0=True,
                eval_amp=None,
                window_batch_size=1,
                pad_to_ctx=True,
                on_chart_logits=lambda i, _c, fin, _m0: got_m.__setitem__(i, fin),
            )
        self.assertEqual(got_m[0].shape, (1, constants.N_ARROW_CLASSES))
        self.assertEqual(got_m[1].shape, (6, constants.N_ARROW_CLASSES))

    def test_tpu_default_batch32_async_pipeline_order_parity_q8_and_cleanup(
        self,
    ) -> None:
        import inspect
        from typing import Any
        from unittest import mock

        from stepcovnet.stage2.datasets import aux_pooled_q8
        from stepcovnet.stage2.evaluation import (
            batch_dispatch,
            chart_eval,
            metrics_eval,
        )

        # Verify default TPU window batch size raised from 8 -> 32 everywhere.
        for fn, param in (
            (itgpt_eval.run_itgpt_windows_batched, "tpu_window_batch_size"),
            (itgpt_eval.predict_itgpt_chart_batch, "tpu_window_batch_size"),
            (metrics_eval.evaluate_selection_charts, "tpu_itgpt_window_batch_size"),
            (
                metrics_eval.evaluate_selection_charts_k4_and_m0,
                "tpu_itgpt_window_batch_size",
            ),
            (
                metrics_eval.evaluate_selection_charts_with_ema,
                "tpu_itgpt_window_batch_size",
            ),
            (
                batch_dispatch.predict_charts_logits_batched,
                "tpu_itgpt_window_batch_size",
            ),
            (
                batch_dispatch.predict_charts_logits_single_and_k4_batched,
                "tpu_itgpt_window_batch_size",
            ),
            (chart_eval.predict_chart_logits, "tpu_itgpt_window_batch_size"),
            (chart_eval.predict_chart_logits_k4_with_m0, "tpu_itgpt_window_batch_size"),
            (chart_eval.predict_chart_logits_k4_tta, "tpu_itgpt_window_batch_size"),
        ):
            self.assertEqual(
                inspect.signature(fn).parameters[param].default,
                32,
                f"{fn.__name__}.{param}",
            )

        # Build small ITGPT model with MERT attack/sustain pooled audio.
        dev = torch.device("cpu")
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                context_len=4,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_ITGPT,
                d_model=16,
                n_heads=2,
                n_audio_layers=1,
                n_pre_cross_layers=1,
                n_cross_layers=0,
                n_post_cross_layers=1,
                mert_dim=64,
                use_mert_attack_sustain=True,
                dropout_rate=0.0,
                audio_dropout=0.0,
            ),
            run=config.SelectionRunConfig(),
        )
        torch.manual_seed(11)
        mdl = models.build_selection_model(exp).eval()
        rng = np.random.default_rng(7)
        charts: list[tuple[int, datasets.SelectionChart]] = []
        for idx, n_steps in enumerate((4, 4, 3, 6, 4)):
            ch = _toy_chart(n_steps)
            ch.song_key = f"song_{idx}"
            raw = rng.normal(0.0, 0.5, size=(n_steps, 2, 64)).astype(np.float16)
            q, sc = aux_pooled_q8.quantize_chunk_blockwise(raw, 64)
            ch._ddcl_mert_pooled_cache = (
                exp.dataset.audio_radius,
                aux_pooled_q8.QuantizedPooledView(q, sc, 64),  # type: ignore[assignment]
            )
            charts.append((idx, ch))

        # Verify sync bs=1 & sync same-bs vs async TPU mock (multi-chart + partial batch + QuantizedPooledView).
        for use_k4 in (False, True):
            bs_async = 2 if not use_k4 else 3
            sync1_out: dict[int, np.ndarray] = {}
            sync_same_out: dict[int, np.ndarray] = {}
            for bs_ref, out_ref in ((1, sync1_out), (bs_async, sync_same_out)):
                with mock.patch.object(
                    itgpt_eval.runtime,
                    "is_tpu_device",
                    return_value=False,
                    autospec=True,
                ):
                    itgpt_eval.dispatch_itgpt_charts_window_batched(
                        mdl,
                        charts,
                        exp,
                        device=dev,
                        audio_corruption=constants.GROUNDING_NONE,
                        seed=5,
                        k4_tta=use_k4,
                        k4_tta_blend_mode="probs",
                        k4_tta_keep_step0=False,
                        eval_amp=None,
                        window_batch_size=bs_ref,
                        pad_to_ctx=True,
                        on_chart_logits=lambda i, _c, fin, _m0, _out=out_ref: (
                            _out.__setitem__(i, fin.copy())
                        ),
                    )
            async_out: dict[int, np.ndarray] = {}
            events: list[str] = []
            launch_idx = 0
            orig_fwd = mdl.forward

            def _spy_fwd(
                *args: Any,
                _ev: list[str] = events,
                _orig: Any = orig_fwd,
                **kwargs: Any,
            ) -> Any:
                nonlocal launch_idx
                _ev.append(f"launch:{launch_idx}")
                launch_idx += 1
                return _orig(*args, **kwargs)

            def _on_chart(
                i: int,
                _c: datasets.SelectionChart,
                fin: np.ndarray,
                _m0: np.ndarray,
                _ev: list[str] = events,
                _out: dict[int, np.ndarray] = async_out,
            ) -> None:
                _ev.append(f"emit:{i}")
                _out[i] = fin.copy()

            with (
                mock.patch.object(
                    itgpt_eval.runtime,
                    "is_tpu_device",
                    return_value=True,
                    autospec=True,
                ),
                mock.patch.object(mdl, "forward", side_effect=_spy_fwd, autospec=True),
            ):
                itgpt_eval.dispatch_itgpt_charts_window_batched(
                    mdl,
                    charts,
                    exp,
                    device=dev,
                    audio_corruption=constants.GROUNDING_NONE,
                    seed=5,
                    k4_tta=use_k4,
                    k4_tta_blend_mode="probs",
                    k4_tta_keep_step0=False,
                    eval_amp=None,
                    window_batch_size=bs_async,
                    pad_to_ctx=True,
                    on_chart_logits=_on_chart,
                )
            self.assertEqual(set(async_out.keys()), set(sync1_out.keys()))
            for k in sync1_out:
                # Mocking runtime.is_tpu_device switches itgpt_attention to manual
                # matmul+softmax (matching XLA), so compare within 1e-5 fp32 tolerance.
                # Exact 0.0 pipeline parity is verified directly below with isolated mock.
                self.assertLessEqual(
                    float(np.max(np.abs(async_out[k] - sync_same_out[k]))),
                    1e-5,
                    f"same-bs k4={use_k4} chart={k}",
                )
                self.assertLessEqual(
                    float(np.max(np.abs(async_out[k] - sync1_out[k]))),
                    1e-5,
                    f"bs1 k4={use_k4} chart={k}",
                )
            # Strictly verify 1-deep async overlap: launch:1 occurs before emit:0.
            self.assertLess(events.index("launch:1"), events.index("emit:0"))

        # Isolate pipeline mock from model attention so async vs sync is bit-exact 0.0.
        import types

        fake_rt = types.SimpleNamespace(
            is_tpu_device=lambda _d: True,
            autocast_context=itgpt_eval.runtime.autocast_context,
        )
        iso_async: dict[int, np.ndarray] = {}
        iso_sync: dict[int, np.ndarray] = {}
        with mock.patch.object(itgpt_eval, "runtime", fake_rt):
            itgpt_eval.dispatch_itgpt_charts_window_batched(
                mdl,
                charts,
                exp,
                device=dev,
                audio_corruption=constants.GROUNDING_NONE,
                seed=5,
                k4_tta=False,
                k4_tta_blend_mode="probs",
                k4_tta_keep_step0=False,
                eval_amp=None,
                window_batch_size=2,
                pad_to_ctx=True,
                on_chart_logits=lambda i, _c, fin, _m0: iso_async.__setitem__(
                    i, fin.copy()
                ),
            )
        itgpt_eval.dispatch_itgpt_charts_window_batched(
            mdl,
            charts,
            exp,
            device=dev,
            audio_corruption=constants.GROUNDING_NONE,
            seed=5,
            k4_tta=False,
            k4_tta_blend_mode="probs",
            k4_tta_keep_step0=False,
            eval_amp=None,
            window_batch_size=2,
            pad_to_ctx=True,
            on_chart_logits=lambda i, _c, fin, _m0: iso_sync.__setitem__(i, fin.copy()),
        )
        for k in iso_sync:
            self.assertEqual(
                float(np.max(np.abs(iso_async[k] - iso_sync[k]))),
                0.0,
                f"isolated async vs sync chart={k}",
            )

        # Single-batch async TPU path (1 launch, 1 final drain).
        single_out: dict[int, np.ndarray] = {}
        with mock.patch.object(
            itgpt_eval.runtime, "is_tpu_device", return_value=True, autospec=True
        ):
            itgpt_eval.dispatch_itgpt_charts_window_batched(
                mdl,
                charts[:1],
                exp,
                device=dev,
                audio_corruption=constants.GROUNDING_NONE,
                seed=5,
                k4_tta=False,
                k4_tta_blend_mode="probs",
                k4_tta_keep_step0=False,
                eval_amp=None,
                window_batch_size=4,
                pad_to_ctx=True,
                on_chart_logits=lambda i, _c, fin, _m0: single_out.__setitem__(
                    i, fin.copy()
                ),
            )
        self.assertEqual(single_out[0].shape, (4, constants.N_ARROW_CLASSES))

        # QuantizedPooledView with GROUNDING_SHUFFLE corruption works cleanly.
        shuf_out: dict[int, np.ndarray] = {}
        with mock.patch.object(
            itgpt_eval.runtime, "is_tpu_device", return_value=True, autospec=True
        ):
            itgpt_eval.dispatch_itgpt_charts_window_batched(
                mdl,
                charts[:2],
                exp,
                device=dev,
                audio_corruption=constants.GROUNDING_SHUFFLE,
                seed=9,
                k4_tta=False,
                k4_tta_blend_mode="probs",
                k4_tta_keep_step0=False,
                eval_amp=None,
                window_batch_size=2,
                pad_to_ctx=True,
                on_chart_logits=lambda i, _c, fin, _m0: shuf_out.__setitem__(
                    i, fin.copy()
                ),
            )
        self.assertEqual(set(shuf_out.keys()), {0, 1})

        # Exception on batch 1 launch while batch 0 is in flight propagates cleanly.
        calls = 0
        orig_fwd_exc = mdl.forward

        def _boom_on_second(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("tpu launch boom")
            return orig_fwd_exc(*args, **kwargs)

        with (
            mock.patch.object(
                itgpt_eval.runtime, "is_tpu_device", return_value=True, autospec=True
            ),
            mock.patch.object(
                mdl, "forward", side_effect=_boom_on_second, autospec=True
            ),
            self.assertRaisesRegex(RuntimeError, "tpu launch boom"),
        ):
            itgpt_eval.dispatch_itgpt_charts_window_batched(
                mdl,
                charts[:3],
                exp,
                device=dev,
                audio_corruption=constants.GROUNDING_NONE,
                seed=5,
                k4_tta=False,
                k4_tta_blend_mode="probs",
                k4_tta_keep_step0=False,
                eval_amp=None,
                window_batch_size=1,
                pad_to_ctx=True,
                on_chart_logits=lambda *_a: None,
            )

        # Non-contiguous slice branch inside _as_contig_tensor.
        nc_prev = np.zeros((2, 8), dtype=np.int64)[:, ::2]
        nc_aux = np.zeros((2, 8, exp.dataset.aux_dim), dtype=np.float32)[:, ::2]
        self.assertFalse(nc_prev.flags.c_contiguous)
        t_nc = itgpt_eval._as_contig_tensor(nc_prev, dev)
        self.assertTrue(t_nc.is_contiguous())
        self.assertEqual(tuple(t_nc.shape), (2, 4))
        self.assertEqual(
            tuple(itgpt_eval._as_contig_tensor(nc_aux, dev).shape),
            (2, 4, exp.dataset.aux_dim),
        )

        # Explicit valid_wins with pad_to_ctx=True branch (run_itgpt_windows_batched).
        out_vm = itgpt_eval.run_itgpt_windows_batched(
            mdl,
            np.zeros((1, 4), dtype=np.int64),
            np.zeros((1, 4, exp.dataset.aux_dim), dtype=np.float32),
            np.zeros((1, 4, 2, 64), dtype=np.float16),
            ctx=4,
            device=dev,
            pad_to_ctx=True,
            amp_dtype=None,
            valid_wins=np.ones((1, 4), dtype=bool),
            tpu_window_batch_size=1,
        )
        self.assertEqual(out_vm.shape, (1, 4, constants.N_ARROW_CLASSES))

    def test_as_contig_tensor_copies_readonly_array(self) -> None:
        ro = np.arange(6, dtype=np.float32).reshape(2, 3)
        ro.setflags(write=False)
        t = itgpt_eval._as_contig_tensor(ro, torch.device("cpu"))
        self.assertEqual(tuple(t.shape), (2, 3))
        np.testing.assert_array_equal(t.numpy(), ro)
        t[0, 0] = 99.0
        self.assertEqual(float(ro[0, 0]), 0.0)


if __name__ == "__main__":
    unittest.main()
