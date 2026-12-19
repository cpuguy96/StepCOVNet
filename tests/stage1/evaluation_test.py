from __future__ import annotations

import dataclasses
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.stage1 import constants, datasets, evaluation
from stepcovnet.stage1.models import families as arch_families
from stepcovnet.stage1.models.baselines import itgpt as models
from tests.stage1._evaluation_test_helpers import (
    _AudioSensitivePredictor,
    _chart,
    _ConstPredictor,
    _mert_grounding_chart,
)


class ItgptEvaluationTest(unittest.TestCase):
    """Core M-slot48 metric, grounding, decoding, and beat mask evaluation tests."""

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
            autospec=True,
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
            arch_model,
            "forward_with_hold_probs",
            side_effect=_spy_fwd,
            autospec=True,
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

    def test_predict_charts_subslot_offset_out_aux_and_parity(self):
        chart = _mert_grounding_chart(n_beats=8)
        feat_dim = int(chart.beat_audio.shape[-1])
        m_no = arch_families.build_arch_model(
            "conformer",
            d_model=16,
            n_heads=2,
            n_layers=1,
            cnn_hidden=4,
            dropout_rate=0.0,
            cond_dim=8,
            d_skip=8,
            audio_feature_type="mert",
            feature_dim=feat_dim,
            hold_event_head=True,
            subslot_offset_head=False,
        ).eval()
        m_yes = arch_families.build_arch_model(
            "conformer",
            d_model=16,
            n_heads=2,
            n_layers=1,
            cnn_hidden=4,
            dropout_rate=0.0,
            cond_dim=8,
            d_skip=8,
            audio_feature_type="mert",
            feature_dim=feat_dim,
            hold_event_head=True,
            subslot_offset_head=True,
        ).eval()
        m_yes.load_state_dict(m_no.state_dict(), strict=False)
        assert m_yes.offset_head is not None and m_yes.offset_head.bias is not None
        with torch.no_grad():
            m_yes.offset_head.bias.fill_(0.8)  # 0.5 * tanh(0.8) > 0

        self.assertFalse(evaluation.supports_subslot_offset(m_no))
        self.assertTrue(evaluation.supports_subslot_offset(m_yes))
        self.assertFalse(evaluation.supports_subslot_offset(_ConstPredictor(0.5)))

        aux_no: dict[str, list[np.ndarray]] = {}
        preds_no, hs_no, he_no = evaluation.predict_charts_slots_and_holds(
            m_no,
            [chart],
            max_beats=constants.CHUNK_ALIGN,
            include_hold_probs=True,
            out_aux=aux_no,
        )
        self.assertNotIn("subslot_offset", aux_no)

        aux_yes: dict[str, list[np.ndarray]] = {}
        with mock.patch.object(
            m_yes,
            "forward_with_aux",
            wraps=m_yes.forward_with_aux,
            autospec=True,
        ) as spy_aux:
            preds_yes, hs_yes, he_yes = evaluation.predict_charts_slots_and_holds(
                m_yes,
                [chart],
                max_beats=constants.CHUNK_ALIGN,
                include_hold_probs=True,
                out_aux=aux_yes,
            )
            self.assertEqual(spy_aux.call_count, 1)
        np.testing.assert_allclose(preds_yes[0], preds_no[0], atol=1e-6)
        assert hs_no is not None and hs_yes is not None
        assert he_no is not None and he_yes is not None
        np.testing.assert_allclose(hs_yes[0], hs_no[0], atol=1e-6)
        np.testing.assert_allclose(he_yes[0], he_no[0], atol=1e-6)
        self.assertIn("subslot_offset", aux_yes)
        off_arr = aux_yes["subslot_offset"][0]
        self.assertEqual(off_arr.shape, (chart.n_beats, constants.N_SLOTS))
        expected_val = float(0.5 * np.tanh(0.8))
        np.testing.assert_allclose(off_arr, expected_val, atol=1e-5)
        self.assertLessEqual(float(np.abs(off_arr).max()), 0.5 + 1e-6)


if __name__ == "__main__":
    unittest.main()
