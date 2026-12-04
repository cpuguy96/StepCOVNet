"""Tests for ITGPT ``M-slot48`` evaluation helpers."""

from __future__ import annotations

import dataclasses
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.ddcl import constants as ddcl_constants
from stepcovnet.ddcl import datasets as ddcl_datasets
from stepcovnet.itgpt import (
    arch_families,
    constants,
    datasets,
    evaluation,
    models,
)


class _ConstPredictor:
    """Return a constant slot probability tensor."""

    def __init__(self, value: float, *, squeeze_batch: bool = False) -> None:
        """Store the fill value.

        Args:
            value: Probability written to every slot.
            squeeze_batch: If True, return ``(beats, 48)``.
        """
        self.value = value
        self.squeeze_batch = squeeze_batch

    def predict(self, inputs: object, verbose: int = 0) -> np.ndarray:
        """Return filled slot probabilities.

        Args:
            inputs: Packed chart dict with ``audio``.
            verbose: Unused verbosity flag.

        Returns:
            Constant probabilities.
        """
        del verbose
        n_beats = int(inputs["audio"].shape[1])  # type: ignore[index]
        pred = np.full((1, n_beats, constants.N_SLOTS), self.value, dtype=np.float32)
        if self.squeeze_batch:
            return pred[0]
        return pred


def _chart(*, n_beats: int = 8) -> ddcl_datasets.DdclChart:
    """Build a tiny labeled chart.

    Args:
        n_beats: Integer-beat length.

    Returns:
        Chart with one occupied 16th slot.
    """
    slots = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
    slots[0, 0] = 1.0
    stream = np.zeros((n_beats, ddcl_constants.STREAM_DIM), dtype=np.float32)
    stream[:, 1] = 140.0
    return ddcl_datasets.DdclChart(
        song_key="bundle/song",
        difficulty="easy",
        meter=5,
        beat_audio=np.zeros(
            (
                n_beats,
                constants.N_FRAMES_PER_BEAT,
                constants.N_MELS,
                constants.N_CHANNELS,
            ),
            dtype=np.float32,
        ),
        stream=stream,
        slots=slots,
        memlen=0,
    )


class _AudioSensitivePredictor:
    """Predict slot 0 occupied whenever beat audio mean exceeds 0.5."""

    def predict(self, inputs: object, verbose: int = 0) -> np.ndarray:
        """Return audio-conditioned slot probabilities.

        Args:
            inputs: Packed chart dict with ``audio``.
            verbose: Unused verbosity flag.

        Returns:
            Probabilities ``(1, beats, 48)``.
        """
        del verbose
        audio = np.asarray(inputs["audio"], dtype=np.float32)  # type: ignore[index]
        beat_means = audio.mean(axis=tuple(range(2, audio.ndim)))
        pred = np.full(
            (audio.shape[0], audio.shape[1], constants.N_SLOTS), 0.05, dtype=np.float32
        )
        pred[:, :, 0] = np.where(beat_means > 0.5, 0.95, 0.05)
        return pred


def _mert_grounding_chart(*, n_beats: int = 8) -> ddcl_datasets.DdclChart:
    """Build a small MERT chart with audio correlated to beat-level onsets.

    Args:
        n_beats: Integer-beat length.

    Returns:
        Chart with BPM segments and ``gt_times_sec``.
    """
    slots = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
    active_beats = [0, 2, 5, 7]
    for beat in active_beats:
        if beat < n_beats:
            slots[beat, 0] = 1.0
    beat_audio = np.zeros((n_beats, 24, 4), dtype=np.float32)
    for beat in active_beats:
        if beat < n_beats:
            beat_audio[beat] = 1.0
    stream = np.zeros((n_beats, ddcl_constants.STREAM_DIM), dtype=np.float32)
    stream[:, 0] = 8.0
    stream[:, 1] = 120.0
    gt_times = np.asarray([beat * 0.5 for beat in active_beats if beat < n_beats])
    return ddcl_datasets.DdclChart(
        song_key="bundle/mert_grounding",
        difficulty="hard",
        meter=8,
        beat_audio=beat_audio,
        stream=stream,
        slots=slots,
        memlen=0,
        bpm_segments=(prep_models.BpmSegment(start_beat=0.0, bpm=120.0),),
        offset_sec=0.0,
        gt_times_sec=gt_times,
    )


class ItgptEvaluationTest(unittest.TestCase):
    def test_evaluate_slot48_rejects_empty(self):
        with self.assertRaises(ValueError):
            evaluation.evaluate_slot48(_ConstPredictor(0.9), [])

    def test_predict_and_report_cite_table2(self):
        chart = _chart()
        pred = evaluation.predict_chart_slots(
            _ConstPredictor(0.9, squeeze_batch=True), chart
        )
        self.assertEqual(pred.shape, (chart.n_beats, constants.N_SLOTS))
        report = evaluation.evaluate_slot48(
            _ConstPredictor(0.9),
            [chart],
            max_beats=constants.CHUNK_ALIGN,
        )
        self.assertGreater(report.f1_at_05, 0.0)
        mixed = evaluation.evaluate_slot48(
            _ConstPredictor(0.2),
            [chart],
            max_beats=constants.CHUNK_ALIGN,
        )
        self.assertGreater(mixed.f1_max, mixed.f1_at_05)
        payload = evaluation.report_as_dict(report, weights="last")
        self.assertEqual(payload["citation"], "omalley2026itgpt")
        self.assertEqual(payload["weights"], "last")
        self.assertEqual(
            payload["published_f1_at_05_expanded_fraxtil"],
            constants.PUBLISHED_F1_AT_05_EXPANDED,
        )

    def test_evaluate_audio_grounding_detects_audio_drop(self):
        chart = _mert_grounding_chart()
        report = evaluation.evaluate_audio_grounding(
            _AudioSensitivePredictor(),
            [chart],
            max_beats=constants.CHUNK_ALIGN,
            seed=42,
        )
        self.assertAlmostEqual(report.conditions["none"].slot_f1_at_05, 1.0)
        self.assertGreater(report.slot_f1_drop_shuffle, 0.0)
        self.assertAlmostEqual(report.conditions["zeros"].slot_f1_at_05, 0.0)
        self.assertAlmostEqual(report.slot_f1_drop_zeros, 1.0)
        precomputed = [
            evaluation.predict_chart_slots(
                _AudioSensitivePredictor(),
                chart,
                max_beats=constants.CHUNK_ALIGN,
            )
        ]
        reused = evaluation.evaluate_audio_grounding(
            _AudioSensitivePredictor(),
            [chart],
            max_beats=constants.CHUNK_ALIGN,
            seed=42,
            none_predictions=precomputed,
        )
        self.assertAlmostEqual(
            reused.conditions["none"].slot_f1_at_05,
            report.conditions["none"].slot_f1_at_05,
        )
        with self.assertRaises(ValueError):
            evaluation.evaluate_audio_grounding(
                _AudioSensitivePredictor(),
                [chart],
                max_beats=constants.CHUNK_ALIGN,
                none_predictions=[],
            )
        with self.assertRaises(ValueError):
            evaluation.evaluate_audio_grounding(_AudioSensitivePredictor(), [])
        with self.assertRaises(ValueError):
            evaluation.evaluate_audio_grounding(
                _AudioSensitivePredictor(),
                [_mert_grounding_chart(n_beats=70)],
                max_beats=constants.CHUNK_ALIGN,
            )

    def test_evaluate_slot48_slices_partitions_overall_counts(self):
        chart = _mert_grounding_chart()
        slices = evaluation.evaluate_slot48_slices(
            _AudioSensitivePredictor(),
            [chart],
            max_beats=constants.CHUNK_ALIGN,
        )
        overall = slices["overall"]
        assert isinstance(overall, dict)
        self.assertAlmostEqual(float(overall["f1"]), 1.0)
        by_sub = slices["by_subdivision"]
        assert isinstance(by_sub, dict)
        self.assertEqual(
            sum(int(v["tp"]) for v in by_sub.values()),
            int(overall["tp"]),
        )
        by_pos = slices["by_position"]
        assert isinstance(by_pos, dict)
        self.assertEqual(
            sum(int(v["tp"]) for v in by_pos.values()),
            int(overall["tp"]),
        )
        by_meter = slices["by_meter"]
        assert isinstance(by_meter, dict)
        self.assertIn("<=8", by_meter)
        by_pack = slices["by_pack"]
        assert isinstance(by_pack, dict)
        self.assertEqual(
            sum(int(v["tp"]) for v in by_pack.values()),
            int(overall["tp"]),
        )

    def test_density_difficulty_source_packed_and_evaluated(self):
        chart = _mert_grounding_chart(n_beats=16)
        expected_density = float(chart.slots.sum()) / float(chart.n_beats)
        inputs_meter, _, _ = datasets.pack_chart(
            chart,
            max_beats=constants.CHUNK_ALIGN,
            difficulty_source=constants.DIFFICULTY_SOURCE_METER,
        )
        inputs_density, _, _ = datasets.pack_chart(
            chart,
            max_beats=constants.CHUNK_ALIGN,
            difficulty_source=constants.DIFFICULTY_SOURCE_DENSITY,
        )
        self.assertAlmostEqual(
            float(inputs_meter["difficulty"][0, 0]), float(chart.meter)
        )
        self.assertAlmostEqual(
            float(inputs_density["difficulty"][0, 0]), expected_density
        )

        captured: list[float] = []

        class _DensityCapturePredictor:
            difficulty_source = constants.DIFFICULTY_SOURCE_DENSITY

            def predict(self, inputs: object, verbose: int = 0) -> np.ndarray:
                del verbose
                assert isinstance(inputs, dict)
                captured.append(float(inputs["difficulty"][0, 0]))
                n_beats = int(inputs["audio"].shape[1])
                return np.zeros((1, n_beats, constants.N_SLOTS), dtype=np.float32)

        evaluation.evaluate_slot48(
            _DensityCapturePredictor(),
            [chart],
            max_beats=constants.CHUNK_ALIGN,
        )
        evaluation.predict_chart_slots(
            _DensityCapturePredictor(),
            chart,
            max_beats=constants.CHUNK_ALIGN,
        )
        self.assertEqual(len(captured), 2)
        for val in captured:
            self.assertAlmostEqual(val, expected_density)

    def test_decode_topk_and_evaluate_decoding_strategies(self):
        scores = np.array([[0.1, 0.9, 0.4, 0.7]], dtype=np.float32)
        topk = evaluation.decode_topk_slots(scores, 2)
        np.testing.assert_array_equal(topk, np.array([[0.0, 1.0, 0.0, 1.0]]))

        chart_a = _mert_grounding_chart(n_beats=16)
        import dataclasses

        chart_b = dataclasses.replace(chart_a, song_key="pack_b/song_2")

        class _LowScalePredictor:
            def predict(self, inputs: object, verbose: int = 0) -> np.ndarray:
                del verbose
                assert isinstance(inputs, dict)
                probs = _AudioSensitivePredictor().predict(inputs)
                return probs * 0.4

        report = evaluation.evaluate_decoding_strategies(
            _LowScalePredictor(),
            [chart_a, chart_b],
            max_beats=constants.CHUNK_ALIGN,
        )
        strategies = report["strategies"]
        assert isinstance(strategies, dict)
        self.assertEqual(
            set(strategies.keys()),
            {
                "fixed_05",
                "topk_density",
                "topk_clamped",
                "loso_subdiv",
                "loso_subdiv_topk",
            },
        )
        self.assertAlmostEqual(float(strategies["fixed_05"]["overall"]["f1"]), 0.0)
        self.assertAlmostEqual(float(strategies["topk_density"]["overall"]["f1"]), 1.0)
        self.assertAlmostEqual(
            float(strategies["topk_density"]["overall"]["density_ratio"]), 1.0
        )

    def test_single_pass_evaluate_slot48_and_holds_and_batched_fp16(self):
        n_beats = 8
        chart_a = _mert_grounding_chart(n_beats=n_beats)
        hs = np.zeros_like(chart_a.slots)
        he = np.zeros_like(chart_a.slots)
        hs[0, 0] = 1.0
        he[2, 0] = 1.0
        chart_a = dataclasses.replace(
            chart_a,
            beat_audio=chart_a.beat_audio.astype(np.float16),
            hold_start_slots=hs,
            hold_end_slots=he,
        )
        chart_b = dataclasses.replace(chart_a, song_key="bundle/mert_b")
        model = models.build_itgpt_placement_model(
            d_model=16,
            n_heads=4,
            n_enc_layers=1,
            dropout_rate=0.0,
            max_beats=constants.CHUNK_ALIGN,
            audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
            n_frames_per_beat=24,
            feature_dim=4,
            hold_event_head=True,
        ).eval()

        # TorchSlotPredictor handles float16 audio on CPU fp32 models cleanly.
        pred_fp16 = evaluation.predict_chart_slots(
            model, chart_a, max_beats=constants.CHUNK_ALIGN
        )
        self.assertEqual(pred_fp16.shape, (n_beats, constants.N_SLOTS))
        self.assertTrue(np.isfinite(pred_fp16).all())

        # Single-pass evaluate_slot48_and_holds calls forward_with_hold_probs once
        # for a batch of 2 charts of matching bucket length (no duplicate pass!).
        orig_hold_fwd = model.forward_with_hold_probs
        with mock.patch.object(
            model,
            "forward_with_hold_probs",
            wraps=orig_hold_fwd,
        ) as spy_hold_fwd:
            slot_rep_b2, hold_m_b2 = evaluation.evaluate_slot48_and_holds(
                model,
                [chart_a, chart_b],
                max_beats=constants.CHUNK_ALIGN,
                device=torch.device("cpu"),
                batch_size=2,
            )
            self.assertEqual(spy_hold_fwd.call_count, 1)

        slot_rep_b1, hold_m_b1 = evaluation.evaluate_slot48_and_holds(
            model,
            [chart_a, chart_b],
            max_beats=constants.CHUNK_ALIGN,
            device=torch.device("cpu"),
            batch_size=1,
        )
        self.assertAlmostEqual(slot_rep_b2.f1_at_05, slot_rep_b1.f1_at_05, places=5)
        self.assertAlmostEqual(
            hold_m_b2["hold_start_f1"], hold_m_b1["hold_start_f1"], places=5
        )
        self.assertAlmostEqual(
            hold_m_b2["hold_end_f1"], hold_m_b1["hold_end_f1"], places=5
        )

    def test_save_val_probs_npz_compact_schema(self):
        chart_a = _mert_grounding_chart(n_beats=6)
        chart_b = dataclasses.replace(
            _mert_grounding_chart(n_beats=8),
            song_key="pack_b/song_b",
            difficulty="challenge",
            meter=11,
        )
        onset_a = np.full((6, constants.N_SLOTS), 0.25, dtype=np.float32)
        onset_b = np.full((8, constants.N_SLOTS), 0.75, dtype=np.float32)
        hs_a = np.full((6, constants.N_SLOTS), 0.1, dtype=np.float32)
        hs_b = np.full((8, constants.N_SLOTS), 0.2, dtype=np.float32)
        he_a = np.full((6, constants.N_SLOTS), 0.3, dtype=np.float32)
        he_b = np.full((8, constants.N_SLOTS), 0.4, dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            npz_path = pathlib.Path(tmpdir) / "nested" / "val_probs.npz"
            written = evaluation.save_val_probs_npz(
                npz_path,
                [chart_a, chart_b],
                [onset_a, onset_b],
                hold_start_probs=[hs_a, hs_b],
                hold_end_probs=[he_a, he_b],
            )
            self.assertTrue(written.is_file())
            with np.load(written, allow_pickle=False) as loaded:
                self.assertEqual(loaded["onset_probs"].dtype, np.float16)
                self.assertEqual(loaded["onset_probs"].shape, (14, constants.N_SLOTS))
                self.assertEqual(loaded["hold_start_probs"].dtype, np.float16)
                self.assertEqual(loaded["hold_end_probs"].dtype, np.float16)
                self.assertEqual(loaded["targets"].shape, (14, constants.N_SLOTS))
                np.testing.assert_array_equal(loaded["n_beats"], [6, 8])
                np.testing.assert_array_equal(loaded["chart_offsets"], [0, 6, 14])
                np.testing.assert_array_equal(loaded["meters"], [8, 11])
                self.assertEqual(
                    list(loaded["song_keys"]),
                    ["bundle/mert_grounding", "pack_b/song_b"],
                )
                self.assertEqual(list(loaded["difficulties"]), ["hard", "challenge"])
                self.assertEqual(loaded["target_density"].dtype, np.float32)
                self.assertAlmostEqual(
                    float(loaded["target_density"][0]),
                    float(chart_a.slots.sum()) / 6.0,
                    places=5,
                )

    def test_evaluation_forwards_beat_mask_under_zeros_and_shuffle(self):
        chart = _mert_grounding_chart(n_beats=10)
        captured_masks: list[tuple[np.ndarray, float]] = []

        class _MaskSpyPredictor:
            def predict(self, inputs: object, verbose: int = 0) -> np.ndarray:
                del verbose
                assert isinstance(inputs, dict)
                bm = np.asarray(inputs["beat_mask"], dtype=np.float32).copy()
                audio_abs = float(np.abs(inputs["audio"]).max())
                captured_masks.append((bm, audio_abs))
                return np.full(
                    (bm.shape[0], bm.shape[1], constants.N_SLOTS),
                    0.25,
                    dtype=np.float32,
                )

        # predict_chart_slots
        _ = evaluation.predict_chart_slots(
            _MaskSpyPredictor(), chart, max_beats=constants.CHUNK_ALIGN
        )
        self.assertEqual(len(captured_masks), 1)
        bm_single, _ = captured_masks[0]
        np.testing.assert_array_equal(bm_single[0, :10], 1.0)
        np.testing.assert_array_equal(bm_single[0, 10:], 0.0)

        # evaluate_audio_grounding: none, shuffle, and zeros must all forward
        # beat_mask=1.0 on real beats (even when audio is all zeros!).
        captured_masks.clear()
        grounding = evaluation.evaluate_audio_grounding(
            _MaskSpyPredictor(),
            [chart],
            max_beats=constants.CHUNK_ALIGN,
            seed=3,
        )
        self.assertEqual(set(grounding.conditions.keys()), {"none", "shuffle", "zeros"})
        self.assertEqual(len(captured_masks), 3)
        for kind_idx, kind in enumerate(("none", "shuffle", "zeros")):
            bm_k, audio_abs = captured_masks[kind_idx]
            np.testing.assert_array_equal(bm_k[0, :10], 1.0)
            np.testing.assert_array_equal(bm_k[0, 10:], 0.0)
            if kind == "zeros":
                self.assertEqual(audio_abs, 0.0)
            else:
                self.assertGreater(audio_abs, 0.0)

        # Arch-family model with use_audio_context=True through predict_charts_slots_and_holds
        arch_model = arch_families.build_arch_model(
            "conformer",
            d_model=16,
            n_heads=2,
            n_layers=1,
            cnn_hidden=4,
            dropout_rate=0.0,
            cond_dim=8,
            d_skip=8,
            audio_feature_type="mert",
            feature_dim=int(chart.beat_audio.shape[-1]),
            hold_event_head=True,
            use_audio_context=True,
        ).eval()
        orig_fwd = arch_model.forward_with_hold_probs
        seen_batch_masks: list[torch.Tensor] = []

        def _spy_fwd(inp: dict[str, torch.Tensor]):
            seen_batch_masks.append(inp["beat_mask"].clone())
            return orig_fwd(inp)

        with mock.patch.object(
            arch_model, "forward_with_hold_probs", side_effect=_spy_fwd
        ):
            zeroed = evaluation.corrupt_chart_audio(chart, "zeros", seed=0)
            preds, hs, he = evaluation.predict_charts_slots_and_holds(
                arch_model,
                [chart, zeroed],
                max_beats=constants.CHUNK_ALIGN,
                batch_size=2,
                include_hold_probs=True,
            )
        self.assertEqual(len(seen_batch_masks), 1)
        np.testing.assert_array_equal(seen_batch_masks[0][:, :10].numpy(), 1.0)
        np.testing.assert_array_equal(seen_batch_masks[0][:, 10:].numpy(), 0.0)
        self.assertEqual(len(preds), 2)
        self.assertIsNotNone(hs)
        self.assertIsNotNone(he)
        self.assertFalse(np.allclose(preds[0], preds[1], atol=1e-4))

    def test_predict_charts_largest_bucket_first_preserves_order(self) -> None:
        short_chart = _mert_grounding_chart(n_beats=6)
        long_chart = dataclasses.replace(
            _mert_grounding_chart(n_beats=70),
            song_key="bundle/long_song",
        )
        seen_seq_lens: list[int] = []

        class _SeqLenRecordingModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.dummy = torch.nn.Parameter(torch.zeros(1))

            def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
                b, seq_len = inputs["audio"].shape[:2]
                seen_seq_lens.append(int(seq_len))
                return torch.zeros((b, seq_len, constants.N_SLOTS), dtype=torch.float32)

        mdl = _SeqLenRecordingModel()
        preds, _, _ = evaluation.predict_charts_slots_and_holds(
            mdl,
            [short_chart, long_chart],
            max_beats=128,
            device=torch.device("cpu"),
            batch_size=4,
        )
        self.assertEqual(seen_seq_lens, [128, 64])
        self.assertEqual([p.shape[0] for p in preds], [6, 70])

    def test_predict_and_grounding_with_beat_vocab_decode_blend(self) -> None:
        chart = _mert_grounding_chart(n_beats=12)
        mdl = arch_families.build_arch_model(
            arch_families.ARCH_DELTANET_CONFORMER,
            d_model=16,
            n_heads=2,
            n_layers=1,
            cnn_hidden=4,
            dropout_rate=0.0,
            drop_path_rate=0.0,
            cond_dim=8,
            d_skip=8,
            gla_chunk_size=8,
            audio_feature_type="mert",
            feature_dim=int(chart.beat_audio.shape[-1]),
            hold_event_head=True,
            beat_vocab_size=4,
        )
        patterns = torch.zeros(5, constants.N_SLOTS)
        patterns[1, 0] = 1.0
        mdl.set_beat_vocab_patterns(patterns)
        with torch.no_grad():
            mdl.onset_head.bias.fill_(-3.0)
            assert mdl.vocab_head is not None
            mdl.vocab_head.weight.add_(0.5)
        mdl.eval()

        base_preds, _, _ = evaluation.predict_charts_slots_and_holds(
            mdl,
            [chart],
            max_beats=constants.CHUNK_ALIGN,
            device=torch.device("cpu"),
        )
        zero_w_preds, _, _ = evaluation.predict_charts_slots_and_holds(
            mdl,
            [chart],
            max_beats=constants.CHUNK_ALIGN,
            device=torch.device("cpu"),
            beat_vocab_blend_weight=0.0,
            beat_vocab_temp=0.7,
        )
        np.testing.assert_allclose(base_preds[0], zero_w_preds[0], atol=1e-7)

        blended_preds, hs, he = evaluation.predict_charts_slots_and_holds(
            mdl,
            [chart],
            max_beats=constants.CHUNK_ALIGN,
            device=torch.device("cpu"),
            include_hold_probs=True,
            beat_vocab_blend_weight=0.35,
            beat_vocab_temp=0.7,
        )
        self.assertIsNotNone(hs)
        self.assertIsNotNone(he)
        self.assertGreater(float(np.abs(blended_preds[0] - base_preds[0]).max()), 1e-4)

        report = evaluation.evaluate_audio_grounding(
            mdl,
            [chart],
            max_beats=constants.CHUNK_ALIGN,
            device=torch.device("cpu"),
            none_predictions=blended_preds,
            beat_vocab_blend_weight=0.35,
            beat_vocab_temp=0.7,
        )
        self.assertEqual(report.conditions["zeros"].n_pred, 0)

        with self.assertRaises(ValueError):
            evaluation.predict_charts_slots_and_holds(
                mdl,
                [chart],
                max_beats=constants.CHUNK_ALIGN,
                beat_vocab_blend_weight=0.25,
                beat_vocab_temp=0.0,
            )

    def test_self_cond_iterative_refinement_all_families_vocab_hmm_and_zeros(
        self,
    ) -> None:
        chart = _mert_grounding_chart(n_beats=12)
        zeroed_chart = evaluation.corrupt_chart_audio(chart, "zeros", seed=0)
        patterns = torch.zeros(5, constants.N_SLOTS)
        patterns[1, 0] = 1.0
        patterns[2, 24] = 1.0
        log_uni = np.log(np.array([0.6, 0.25, 0.15, 0.05, 0.05], dtype=np.float64))
        log_uni = log_uni - np.log(np.sum(np.exp(log_uni)))
        trans = np.full((5, 5), 0.1, dtype=np.float64)
        np.fill_diagonal(trans, 0.6)
        log_trans = np.log(trans)
        hmm_params = (patterns.numpy().astype(np.float64), log_uni, log_trans)

        family_specs: list[tuple[str, dict[str, object]]] = [
            (
                constants.MODEL_ARCH_UNET_DELTANET,
                {
                    "d_sub24": 16,
                    "d_sub6": 16,
                    "d_beat": 16,
                    "n_heads": 2,
                    "n_layers": 2,
                    "conformer_interval": 2,
                    "gla_chunk_size": 8,
                },
            ),
            (
                constants.MODEL_ARCH_UNET_BIGLA,
                {
                    "d_sub24": 16,
                    "d_sub6": 16,
                    "d_beat": 16,
                    "n_heads": 2,
                    "n_layers": 2,
                    "conformer_interval": 2,
                    "gla_chunk_size": 8,
                },
            ),
            (
                constants.MODEL_ARCH_DELTANET_CONFORMER,
                {
                    "d_model": 16,
                    "n_heads": 2,
                    "n_layers": 2,
                    "conformer_interval": 2,
                    "gla_chunk_size": 8,
                    "d_skip": 8,
                },
            ),
            (
                constants.MODEL_ARCH_ITGPT_V2,
                {
                    "d_model": 16,
                    "n_heads": 2,
                    "n_enc_layers": 1,
                    "max_beats": constants.CHUNK_ALIGN,
                    "d_skip": 8,
                },
            ),
            (
                constants.MODEL_ARCH_BIGLA_CONFORMER,
                {
                    "d_model": 16,
                    "n_heads": 2,
                    "n_layers": 2,
                    "conformer_interval": 2,
                    "gla_chunk_size": 8,
                    "d_skip": 8,
                },
            ),
        ]

        for arch, arch_kwargs in family_specs:
            torch.manual_seed(23)
            mdl = arch_families.build_arch_model(
                arch,
                cnn_hidden=4,
                dropout_rate=0.0,
                drop_path_rate=0.0,
                cond_dim=8,
                audio_feature_type="mert",
                feature_dim=4,
                beat_vocab_size=4,
                beat_transition_head=True,
                hold_event_head=True,
                self_cond_prob=1.0,
                self_cond_dropout=0.0,
                self_cond_mask_top_ratio=0.0,
                **arch_kwargs,
            )
            mdl.set_beat_vocab_patterns(patterns)
            with torch.no_grad():
                out_head = getattr(mdl, "onset_head", None)
                if out_head is None:
                    out_head = getattr(mdl, "beat_resid_head", None)
                assert out_head is not None
                out_head.bias.fill_(-3.5)
                assert mdl.draft_proj is not None
                mdl.draft_proj.weight.normal_(mean=0.0, std=0.25)
            mdl.eval()

            # passes=1 parity with baseline default call.
            base_preds, _, _ = evaluation.predict_charts_slots_and_holds(
                mdl,
                [chart],
                max_beats=constants.CHUNK_ALIGN,
                device=torch.device("cpu"),
            )
            p1_preds, _, _ = evaluation.predict_charts_slots_and_holds(
                mdl,
                [chart],
                max_beats=constants.CHUNK_ALIGN,
                device=torch.device("cpu"),
                self_cond_passes=1,
            )
            np.testing.assert_allclose(p1_preds[0], base_preds[0], atol=0.0, rtol=0.0)

            # passes=2 invokes forward_with_aux with draft_probs cleanly.
            seen_drafts: list[torch.Tensor | None] = []
            orig_fwd_aux = mdl.forward_with_aux

            def _spy_fwd_aux(
                inputs: dict[str, torch.Tensor],
                *,
                draft_probs: torch.Tensor | None = None,
                _orig=orig_fwd_aux,
                _log=seen_drafts,
            ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
                _log.append(draft_probs)
                return _orig(inputs, draft_probs=draft_probs)

            with mock.patch.object(mdl, "forward_with_aux", side_effect=_spy_fwd_aux):
                p2_preds, hs2, he2 = evaluation.predict_charts_slots_and_holds(
                    mdl,
                    [chart],
                    max_beats=constants.CHUNK_ALIGN,
                    device=torch.device("cpu"),
                    include_hold_probs=True,
                    self_cond_passes=2,
                    self_cond_mask_ratio=0.5,
                    self_cond_blend=1.0,
                )
            self.assertEqual(len(seen_drafts), 2)
            self.assertIsNotNone(seen_drafts[0])
            self.assertEqual(float(seen_drafts[0].abs().max().item()), 0.0)
            self.assertIsNotNone(seen_drafts[1])
            # mask_ratio=0.5 zeros at least half of the 12 active beats in Pass-2 draft.
            zero_beats = (seen_drafts[1][0, :12].abs().sum(dim=-1) == 0.0).sum().item()
            self.assertGreaterEqual(zero_beats, 6)
            self.assertIsNotNone(hs2)
            self.assertIsNotNone(he2)
            self.assertGreater(float(np.abs(p2_preds[0] - base_preds[0]).max()), 1e-6)

            # Zeros input stays invariant and keeps zeros_n_pred == 0 under passes >= 2.
            seen_drafts.clear()
            with mock.patch.object(mdl, "forward_with_aux", side_effect=_spy_fwd_aux):
                z_p2, _, _ = evaluation.predict_charts_slots_and_holds(
                    mdl,
                    [zeroed_chart],
                    max_beats=constants.CHUNK_ALIGN,
                    device=torch.device("cpu"),
                    self_cond_passes=2,
                    self_cond_mask_ratio=0.5,
                    self_cond_blend=0.7,
                )
            self.assertEqual(len(seen_drafts), 2)
            assert seen_drafts[1] is not None
            self.assertEqual(float(seen_drafts[1].abs().max().item()), 0.0)
            z_p1, _, _ = evaluation.predict_charts_slots_and_holds(
                mdl,
                [zeroed_chart],
                max_beats=constants.CHUNK_ALIGN,
                device=torch.device("cpu"),
                self_cond_passes=1,
            )
            np.testing.assert_allclose(z_p2[0], z_p1[0], atol=1e-6)

            # Combined passes=3 + beat_vocab_blend + dynamic HMM + grounding.
            combo_aux: dict[str, list[np.ndarray]] = {}
            combo_preds, _, _ = evaluation.predict_charts_slots_and_holds(
                mdl,
                [chart],
                max_beats=constants.CHUNK_ALIGN,
                device=torch.device("cpu"),
                beat_vocab_blend_weight=0.35,
                beat_hmm_alpha=0.40,
                beat_hmm_gamma=0.15,
                beat_hmm_params=hmm_params,
                beat_hmm_gamma_min=0.02,
                beat_hmm_gamma_max=0.35,
                self_cond_passes=3,
                self_cond_mask_ratio=0.4,
                self_cond_blend=0.75,
                out_aux=combo_aux,
            )
            self.assertIn("beat_transition_probs", combo_aux)
            report = evaluation.evaluate_audio_grounding(
                mdl,
                [chart],
                max_beats=constants.CHUNK_ALIGN,
                device=torch.device("cpu"),
                none_predictions=combo_preds,
                beat_vocab_blend_weight=0.35,
                beat_hmm_alpha=0.40,
                beat_hmm_gamma=0.15,
                beat_hmm_params=hmm_params,
                beat_hmm_gamma_min=0.02,
                beat_hmm_gamma_max=0.35,
                self_cond_passes=3,
                self_cond_mask_ratio=0.4,
                self_cond_blend=0.75,
            )
            self.assertEqual(report.conditions["zeros"].n_pred, 0)

        # blend=0.0 returns Pass-1 logits even when passes >= 2.
        zero_blend_preds, _, _ = evaluation.predict_charts_slots_and_holds(
            mdl,
            [chart],
            max_beats=constants.CHUNK_ALIGN,
            device=torch.device("cpu"),
            self_cond_passes=2,
            self_cond_mask_ratio=0.5,
            self_cond_blend=0.0,
        )
        with torch.no_grad():
            inputs_t, _, mask_t = datasets.pack_charts_tensors(
                [chart], max_beats=constants.CHUNK_ALIGN
            )
            z_draft = torch.zeros(
                (1, int(inputs_t["audio"].shape[1]), constants.N_SLOTS)
            )
            pass1_logits, _ = mdl.forward_with_aux(inputs_t, draft_probs=z_draft)
            n_real = int(mask_t[0].sum().item())
            pass1_probs = torch.sigmoid(pass1_logits[0, :n_real]).numpy()
        np.testing.assert_allclose(zero_blend_preds[0], pass1_probs, atol=1e-6)

        # Invalid hyperparameter & unsupported-model guards.
        with self.assertRaises(ValueError):
            evaluation.predict_charts_slots_and_holds(
                mdl, [chart], max_beats=constants.CHUNK_ALIGN, self_cond_passes=0
            )
        with self.assertRaises(ValueError):
            evaluation.predict_charts_slots_and_holds(
                mdl, [chart], max_beats=constants.CHUNK_ALIGN, self_cond_mask_ratio=1.0
            )
        with self.assertRaises(ValueError):
            evaluation.predict_charts_slots_and_holds(
                mdl, [chart], max_beats=constants.CHUNK_ALIGN, self_cond_blend=1.2
            )
        legacy = models.build_itgpt_placement_model(
            d_model=16,
            n_heads=2,
            n_enc_layers=1,
            cnn_hidden=4,
            dropout_rate=0.0,
            max_beats=constants.CHUNK_ALIGN,
            audio_feature_type="mert",
            n_frames_per_beat=constants.CNN_FRAMES_OUT,
            feature_dim=4,
        )
        with self.assertRaises(ValueError):
            evaluation.predict_charts_slots_and_holds(
                legacy, [chart], max_beats=constants.CHUNK_ALIGN, self_cond_passes=2
            )


if __name__ == "__main__":
    unittest.main()
