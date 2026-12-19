from __future__ import annotations

import pathlib
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from torch import nn

from stepcovnet.beat_tracking import beat_grid
from stepcovnet.e2e_eval import eval_cli as e2e_eval_cli
from stepcovnet.e2e_eval import stage1_cache, stage_helpers
from stepcovnet.e2e_eval import types as e2e_types
from stepcovnet.generator import cli as gen_cli
from stepcovnet.stage1 import beat_hmm, config, constants, eval_cli, inference
from stepcovnet.stage1 import inference as onset_models


def _simple_hmm_params() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Patterns: 0=empty(0), 1=quarter(1), 2=jump(2), 3=dense6(6 -> clamped to 5)
    vocab = np.zeros((4, constants.N_SLOTS), dtype=np.float64)
    vocab[1, 0] = 1.0
    vocab[2, [0, 24]] = 1.0
    vocab[3, [0, 8, 16, 24, 32, 40]] = 1.0
    log_uni = np.log(np.full((4,), 0.25, dtype=np.float64))
    log_trans = np.log(np.full((4, 4), 0.25, dtype=np.float64))
    return vocab, log_uni, log_trans


class _CardMemberStub(nn.Module):
    """Minimal Stage-1 stub with configurable ``card_head`` and slot logits."""

    def __init__(
        self,
        *,
        slot_logits_val: np.ndarray,
        beat_card_logits_val: np.ndarray | None,
    ) -> None:
        super().__init__()
        self.n_frames_per_beat = 24
        self.max_beats = 64
        self.audio_feature_type = "mert"
        self.slot_logits_val = np.asarray(slot_logits_val, dtype=np.float32)
        self.beat_cardinality_head = beat_card_logits_val is not None
        self.card_head = nn.Linear(4, 6) if beat_card_logits_val is not None else None
        self.beat_card_logits_val = (
            np.asarray(beat_card_logits_val, dtype=np.float32)
            if beat_card_logits_val is not None
            else None
        )

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        logits, _ = self.forward_with_aux(inputs)
        return torch.sigmoid(logits)

    def forward_with_aux(
        self, inputs: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        ref = inputs.get("audio")
        if ref is None:
            ref = inputs["beat_audio"]
        b, n_b = ref.shape[:2]
        src_l = (
            torch.from_numpy(self.slot_logits_val[:n_b]).unsqueeze(0).expand(b, -1, -1)
        )
        logits = src_l.clone()
        aux: dict[str, torch.Tensor] = {}
        if self.beat_card_logits_val is not None:
            src_c = (
                torch.from_numpy(self.beat_card_logits_val[:n_b])
                .unsqueeze(0)
                .expand(b, -1, -1)
            )
            aux["beat_card_logits"] = src_c.clone()
        return logits, aux


class BeatCardHmmTest(unittest.TestCase):
    """Verify ``beat_card_logits`` emission weighting, ensemble pooling, and CLI."""

    def test_beat_card_weight_zero_parity_and_cardinality_shift(self) -> None:
        vocab, log_uni, log_trans = _simple_hmm_params()
        slot_logits = np.zeros((3, constants.N_SLOTS), dtype=np.float64)
        card_logits = np.array(
            [
                [-5.0, 6.0, -5.0, -5.0, -5.0, -5.0],  # target card 1 -> slot 0
                [-5.0, -5.0, 6.0, -5.0, -5.0, -5.0],  # target card 2 -> slots 0, 24
                [-5.0, -5.0, -5.0, -5.0, -5.0, 6.0],  # target card 5+ (clamped 6->5)
            ],
            dtype=np.float64,
        )

        p_base = beat_hmm.soft_forward_backward_hmm_probs(
            slot_logits, vocab, log_uni, log_trans, gamma=0.15
        )
        p_zero = beat_hmm.soft_forward_backward_hmm_probs(
            slot_logits,
            vocab,
            log_uni,
            log_trans,
            gamma=0.15,
            beat_card_logits=card_logits,
            beat_card_weight=0.0,
        )
        np.testing.assert_array_equal(p_zero, p_base)

        p_card = beat_hmm.soft_forward_backward_hmm_probs(
            slot_logits,
            vocab,
            log_uni,
            log_trans,
            gamma=0.15,
            beat_card_logits=card_logits,
            beat_card_weight=1.0,
        )
        # Beat 0 favors card=1 (slot 0 high, slot 24 low).
        self.assertGreater(p_card[0, 0], p_base[0, 0])
        self.assertLess(p_card[0, 24], p_base[0, 24])
        # Beat 1 favors card=2 (slot 24 high, slot 8 low).
        self.assertGreater(p_card[1, 24], p_base[1, 24])
        self.assertLess(p_card[1, 8], p_base[1, 8])
        # Beat 2 favors card>=5 (clamped to index 5 -> dense6 slots active).
        self.assertGreater(p_card[2, 8], p_base[2, 8])
        self.assertGreater(p_card[2, 40], p_base[2, 40])

        # Blend parity at weight=0.0 vs non-zero shift and validation errors.
        b_base = beat_hmm.soft_forward_backward_hmm_blend(
            slot_logits, vocab, log_uni, log_trans, alpha=0.4
        )
        b_zero = beat_hmm.soft_forward_backward_hmm_blend(
            slot_logits,
            vocab,
            log_uni,
            log_trans,
            alpha=0.4,
            beat_card_logits=card_logits,
            beat_card_weight=0.0,
        )
        np.testing.assert_array_equal(b_zero, b_base)
        with self.assertRaises(ValueError):
            beat_hmm.soft_forward_backward_hmm_probs(
                slot_logits,
                vocab,
                log_uni,
                log_trans,
                beat_card_logits=card_logits,
                beat_card_weight=-0.1,
            )
        with self.assertRaises(ValueError):
            beat_hmm.soft_forward_backward_hmm_probs(
                slot_logits,
                vocab,
                log_uni,
                log_trans,
                beat_card_logits=card_logits[:2],
                beat_card_weight=1.0,
            )

    def test_ensemble_averages_beat_card_logits_over_card_head_members(self) -> None:
        vocab, log_uni, log_trans = _simple_hmm_params()
        hmm_params = (vocab, log_uni, log_trans)
        bt = np.arange(3, dtype=np.float64) * 0.5
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )
        mert = np.ones((3, 24, 16), dtype=np.float32) * 0.25

        # Slightly negative slot-24 logits so threshold=0.55 only activates slot 0
        # unless beat_card_logits boosts cardinality=2 (slot 0 + slot 24).
        base_logits = np.full((3, constants.N_SLOTS), -3.0, dtype=np.float32)
        base_logits[:, 0] = 2.0
        base_logits[:, 24] = -0.3
        card_a = np.tile(np.array([[-5.0, -5.0, 8.0, -5.0, -5.0, -5.0]]), (3, 1))
        card_b = np.tile(np.array([[-5.0, -5.0, 4.0, -5.0, -5.0, -5.0]]), (3, 1))
        m_card_a = _CardMemberStub(
            slot_logits_val=base_logits, beat_card_logits_val=card_a
        )
        m_card_b = _CardMemberStub(
            slot_logits_val=base_logits, beat_card_logits_val=card_b
        )
        m_no_card = _CardMemberStub(
            slot_logits_val=base_logits, beat_card_logits_val=None
        )
        ens = onset_models.OnsetEnsembleModelWrapper(
            models=(m_card_a, m_card_b, m_no_card),
            weights=(0.25, 0.25, 0.50),
        )

        # Single-chart path: without beat_card_weight, threshold=0.55 produces only slot 0.
        times_off = inference.predict_itgpt_onsets_for_mert(
            "card_ens",
            mert,
            grid,
            ens,
            difficulty="Challenge",
            target_density=1.0,
            meter=10,
            threshold=0.55,
            max_beats=64,
            device=torch.device("cpu"),
            align_downbeat=False,
            s1_beat_hmm_alpha=0.8,
            beat_hmm_params=hmm_params,
            s1_beat_card_weight=0.0,
        )
        # With card weight > 0, ensemble averages card_a & card_b (ignoring m_no_card)
        # -> strong card=2 -> slot 0 and slot 24 activate -> 2 onsets per beat!
        with mock.patch.object(
            beat_hmm,
            "soft_forward_backward_hmm_probs",
            wraps=beat_hmm.soft_forward_backward_hmm_probs,
            autospec=True,
        ) as spy_hmm:
            times_on = inference.predict_itgpt_onsets_for_mert(
                "card_ens",
                mert,
                grid,
                ens,
                difficulty="Challenge",
                target_density=1.0,
                meter=10,
                threshold=0.55,
                max_beats=64,
                device=torch.device("cpu"),
                align_downbeat=False,
                s1_beat_hmm_alpha=0.8,
                beat_hmm_params=hmm_params,
                s1_beat_card_weight=1.0,
            )
        self.assertEqual(spy_hmm.call_count, 1)
        expected_avg_card = 0.5 * card_a + 0.5 * card_b
        np.testing.assert_allclose(
            spy_hmm.call_args.kwargs["beat_card_logits"],
            expected_avg_card,
            atol=1e-5,
        )
        self.assertGreater(times_on.size, times_off.size)

        # Pack path also ensemble-averages beat_card_logits (including with bar-phase TTA).
        presets = (
            onset_models.DifficultyPreset(
                name="challenge",
                meter=10,
                target_density=1.0,
                allowed_slots=onset_models.SLOTS_16TH_24TH,
            ),
        )
        with (
            mock.patch.object(
                onset_models,
                "prepare_beat_ssl_for_onset_model",
                return_value=(mert, {24: mert}, {(".mert_l2_6_10_16.npy", 24): mert}),
                autospec=True,
            ),
            mock.patch.object(
                onset_models,
                "extract_optional_spectral48",
                return_value=None,
                autospec=True,
            ),
            mock.patch.object(
                beat_hmm,
                "soft_forward_backward_hmm_probs",
                wraps=beat_hmm.soft_forward_backward_hmm_probs,
                autospec=True,
            ) as spy_pack_hmm,
        ):
            pack_on, _ = inference.predict_itgpt_pack_from_audio(
                "dummy.ogg",
                ens,
                difficulties=presets,
                beat_grid=grid,
                device=torch.device("cpu"),
                filter_silence=False,
                s1_bar_phase_tta=True,
                s1_beat_hmm_alpha=0.8,
                beat_hmm_params=hmm_params,
                s1_beat_card_weight=1.0,
            )
        self.assertEqual(spy_pack_hmm.call_count, 1)
        self.assertEqual(
            spy_pack_hmm.call_args.kwargs["beat_card_logits"].shape, (3, 6)
        )
        self.assertGreater(pack_on["challenge"].size, 0)

    def test_cli_plumbing_for_s1_beat_card_weight(self) -> None:
        # e2e_eval_cli parser + fingerprint + stage1_cache + stage_helpers
        e2e_parser = e2e_eval_cli.build_parser()
        parsed_def = e2e_parser.parse_args(["--training_index_paths", "idx.json"])
        self.assertAlmostEqual(parsed_def.s1_beat_card_weight, 0.0)
        parsed_set = e2e_parser.parse_args(
            ["--training_index_paths", "idx.json", "--s1_beat_card_weight", "0.4"]
        )
        self.assertAlmostEqual(parsed_set.s1_beat_card_weight, 0.4)

        fp0 = e2e_eval_cli.compute_onset_fingerprint(
            onset_paths=["m.pt"],
            onset_weights=None,
            threshold=0.5,
            beat_tracker="auto",
            snap_beats=True,
            s1_beat_card_weight=0.0,
        )
        fp1 = e2e_eval_cli.compute_onset_fingerprint(
            onset_paths=["m.pt"],
            onset_weights=None,
            threshold=0.5,
            beat_tracker="auto",
            snap_beats=True,
            s1_beat_card_weight=0.4,
        )
        self.assertNotEqual(fp0, fp1)
        self.assertEqual(
            stage1_cache.extend_onset_fingerprint("base", s1_beat_card_weight=0.0),
            "base",
        )
        self.assertNotEqual(
            stage1_cache.extend_onset_fingerprint("base", s1_beat_card_weight=0.4),
            "base",
        )
        pack_kw: dict[str, object] = {}
        stage_helpers.append_s1_pack_kwargs(
            pack_kw, e2e_types.E2eDecodingConfig(s1_beat_card_weight=0.4)
        )
        self.assertAlmostEqual(float(pack_kw["s1_beat_card_weight"]), 0.4)  # type: ignore[arg-type]

        with self.assertRaises(SystemExit):
            e2e_eval_cli.validate_cli_args(
                e2e_parser,
                e2e_parser.parse_args(
                    [
                        "--training_index_paths",
                        "idx.json",
                        "--s1_beat_card_weight",
                        "-0.1",
                    ]
                ),
            )

        # generator CLI parser & validation
        gen_def = gen_cli.PARSER.parse_args(
            ["--audio_path", "a.ogg", "--output_file", "out.sm"]
        )
        self.assertAlmostEqual(gen_def.s1_beat_card_weight, 0.0)
        gen_set = gen_cli.PARSER.parse_args(
            [
                "--audio_path",
                "a.ogg",
                "--output_file",
                "out.sm",
                "--s1_beat_card_weight",
                "0.35",
            ]
        )
        self.assertAlmostEqual(gen_set.s1_beat_card_weight, 0.35)
        with self.assertRaises(SystemExit):
            gen_cli.main(
                [
                    "--audio_path",
                    "a.ogg",
                    "--output_file",
                    "out.sm",
                    "--s1_beat_card_weight",
                    "-0.5",
                ]
            )

        # itgpt.eval_cli --beat_card_weight forwarding
        sentinel_hmm = _simple_hmm_params()
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            cfg_path = root / "cfg.json"
            out_path = root / "out.json"
            exp = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path="idx.json", max_beats=64
                ),
                model=config.ItgptModelConfig(),
                run=config.ItgptRunConfig(model_output_dir=str(root / "m")),
            )
            exp.to_json(cfg_path)
            with (
                mock.patch.object(
                    eval_cli,
                    "resolve_model_path",
                    return_value="dummy.pt",
                    autospec=True,
                ),
                mock.patch.object(
                    eval_cli.trainers,
                    "load_placement_model",
                    return_value=SimpleNamespace(),
                    autospec=True,
                ),
                mock.patch.object(
                    eval_cli.datasets,
                    "load_split_charts",
                    return_value=[],
                    autospec=True,
                ),
                mock.patch.object(
                    eval_cli.beat_hmm,
                    "mine_transitions_for_split",
                    return_value=sentinel_hmm,
                    autospec=True,
                ),
                mock.patch.object(
                    eval_cli.evaluation,
                    "predict_charts_slots_and_holds",
                    return_value=([], None, None),
                    autospec=True,
                ) as spy_pred,
                mock.patch.object(
                    eval_cli.evaluation,
                    "evaluate_slot48",
                    return_value=SimpleNamespace(),
                    autospec=True,
                ),
                mock.patch.object(
                    eval_cli.evaluation,
                    "report_as_dict",
                    return_value={"f1_at_05": 0.5},
                    autospec=True,
                ),
            ):
                rc = eval_cli.main(
                    [
                        "--config",
                        str(cfg_path),
                        "--device",
                        "cpu",
                        "--beat_hmm_alpha",
                        "0.3",
                        "--beat_card_weight",
                        "0.6",
                        "--output",
                        str(out_path),
                    ]
                )
        self.assertEqual(rc, 0)
        self.assertAlmostEqual(spy_pred.call_args.kwargs["beat_card_weight"], 0.6)


if __name__ == "__main__":
    unittest.main()
