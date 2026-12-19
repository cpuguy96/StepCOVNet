from __future__ import annotations

import dataclasses
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet.stage1 import constants, datasets, evaluation
from stepcovnet.stage1.models import families as arch_families
from stepcovnet.stage1.models.baselines import itgpt as models
from tests.stage1._evaluation_test_helpers import (
    _mert_grounding_chart,
)


class ItgptEvaluationRefinementTest(unittest.TestCase):
    """Tests for largest-bucket inference, beat-vocab HMM decode, and self-cond refinement."""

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

            with mock.patch.object(
                mdl, "forward_with_aux", side_effect=_spy_fwd_aux, autospec=True
            ):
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
            with mock.patch.object(
                mdl, "forward_with_aux", side_effect=_spy_fwd_aux, autospec=True
            ):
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
