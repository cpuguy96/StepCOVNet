import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet import beat_tracking, generator
from stepcovnet.core import metrics
from stepcovnet.generator import cli as generate_script
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage2 import config as sel_config
from stepcovnet.stage2 import constants as sel_constants
from stepcovnet.stage2 import models as sel_models
from tests.generator._generator_test_helpers import (
    _fake_grid,
    _tiny_itgpt_onset_model,
)


class GeneratorHelpersTest(unittest.TestCase):
    def test_int_to_base4_string(self):
        self.assertEqual(generator._int_to_base4_string(0, min_digits=4), "0000")
        self.assertEqual(generator._int_to_base4_string(1, min_digits=4), "0001")
        self.assertEqual(generator._int_to_base4_string(64, min_digits=4), "1000")
        with self.assertRaises(ValueError):
            generator._int_to_base4_string(-1)

    def test_output_data_generate_txt_output(self):
        out = generator.OutputData(
            title="Test Song",
            bpm=120,
            notes={"Challenge": [("0.5", "0001"), ("1.0", "1000")]},
        )
        text = out.generate_txt_output()
        self.assertIn("TITLE Test Song\n", text)
        self.assertIn("BPM 120\n", text)
        self.assertIn("DIFFICULTY Challenge\n", text)
        self.assertIn("0001 0.5\n", text)
        self.assertIn("1000 1.0\n", text)


class GeneratorEndToEndTest(unittest.TestCase):
    def test_generate_output_data_raises_when_no_onsets_or_bad_models(self):
        onset_model = _tiny_itgpt_onset_model()
        grid = _fake_grid()
        empty_onsets = np.zeros((0,), dtype=np.float64)
        exp = sel_config.SelectionExperimentConfig(
            dataset=sel_config.SelectionDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="none",
                context_len=8,
            ),
            model=sel_config.SelectionModelConfig(
                model_type=sel_constants.MODEL_TYPE_ITGPT,
                d_model=16,
                n_heads=2,
                n_audio_layers=1,
                n_pre_cross_layers=1,
                n_cross_layers=1,
                n_post_cross_layers=1,
                dropout_rate=0.0,
                use_abs_pos=False,
            ),
            run=sel_config.SelectionRunConfig(),
        )
        arrow_model = generator.SelectionArrowModelWrapper(
            model=sel_models.build_selection_model(exp).eval(),
            experiment=exp,
        )
        with (
            mock.patch.object(
                generator.stage1_inference,
                "predict_itgpt_onsets_from_audio",
                return_value=(empty_onsets, grid),
                autospec=True,
            ),
            self.assertRaises(ValueError),
        ):
            generator.generate_output_data(
                audio_path="dummy.ogg",
                song_title="Empty",
                bpm=120,
                onset_model=onset_model,
                arrow_model=arrow_model,
            )

        with self.assertRaises(ValueError):
            generator.generate_output_data(
                audio_path="dummy.ogg",
                song_title="BadOnset",
                bpm=120,
                onset_model=torch.nn.Linear(4, 4),
                arrow_model=arrow_model,
            )
        with self.assertRaises(ValueError):
            generator.generate_output_data(
                audio_path="dummy.ogg",
                song_title="BadArrow",
                bpm=120,
                onset_model=onset_model,
                arrow_model=torch.nn.Linear(4, 4),
            )

    def test_stage2_selection_checkpoint_generate_single_pack_and_sm_valid(self):
        onset_model = _tiny_itgpt_onset_model()
        grid = _fake_grid()
        fake_onsets = np.array([0.5, 1.0, 1.5, 2.0, 2.5], dtype=np.float64)
        fake_pack = {
            p.name: fake_onsets for p in stage1_inference.DEFAULT_DIFFICULTY_PACK
        }
        fake_mert = np.random.randn(400, 16).astype(np.float32)
        fake_mel = np.random.randn(400, 80, 3).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            mert_exp = sel_config.SelectionExperimentConfig(
                dataset=sel_config.SelectionDatasetConfig(
                    training_index_path="dummy.json",
                    audio_feature_type="mert",
                    audio_radius=2,
                    context_len=16,
                    use_beat_phase=True,
                    use_hold_state_input=True,
                    use_panel_recency_input=True,
                    use_density_input=True,
                ),
                model=sel_config.SelectionModelConfig(
                    model_type=sel_constants.MODEL_TYPE_ITGPT,
                    d_model=32,
                    n_heads=4,
                    n_audio_layers=1,
                    n_pre_cross_layers=1,
                    n_cross_layers=1,
                    n_post_cross_layers=1,
                    dropout_rate=0.0,
                    use_mert_attack_sustain=True,
                    use_abs_pos=False,
                    mert_dim=16,
                ),
                run=sel_config.SelectionRunConfig(),
            )
            mert_model = sel_models.build_selection_model(mert_exp)
            mert_ckpt = root / "itgpt_sel.pt"
            sel_models.save_selection_checkpoint(mert_model, mert_exp, mert_ckpt)

            self.assertTrue(sel_models.is_selection_checkpoint(mert_ckpt))
            legacy_ckpt = root / "legacy.pt"
            torch.save({"model_config": {"model_type": "transformer"}}, legacy_ckpt)
            self.assertFalse(sel_models.is_selection_checkpoint(legacy_ckpt))
            with self.assertRaises(ValueError):
                generator.load_arrow_model_auto(legacy_ckpt, device="cpu")

            wrapper = generator.load_arrow_model_auto(mert_ckpt, device="cpu")
            self.assertIsInstance(wrapper, generator.SelectionArrowModelWrapper)

            with (
                mock.patch.object(
                    generator.stage1_inference,
                    "predict_itgpt_onsets_from_audio",
                    return_value=(fake_onsets, grid),
                    autospec=True,
                ) as mock_single_onsets,
                mock.patch.object(
                    generator.stage1_inference,
                    "predict_itgpt_pack_from_audio",
                    return_value=(fake_pack, grid),
                    autospec=True,
                ) as mock_pack_onsets,
                mock.patch.object(
                    generator.stage1_inference,
                    "load_or_extract_mert_for_audio",
                    return_value=fake_mert,
                    autospec=True,
                ) as mock_mert,
            ):
                out_single = generator.generate_output_data(
                    audio_path="dummy.ogg",
                    song_title="Stage2 Song",
                    bpm=120,
                    onset_model=onset_model,
                    arrow_model=wrapper,
                    selection_greedy=True,
                    s1_bar_phase_tta=True,
                    s1_beat_vocab_blend_weight=0.2,
                    s1_beat_hmm_alpha=0.1,
                    s1_density_clamp_band=0.04,
                    s1_density_clamp_max_shift=0.9,
                    s1_gap4_nms_prob_cap=0.75,
                    s1_quiet_rel_db=-18.0,
                    s1_quiet_window_sec=0.3,
                )
                self.assertTrue(mock_single_onsets.call_args.kwargs["s1_bar_phase_tta"])
                self.assertAlmostEqual(
                    mock_single_onsets.call_args.kwargs["s1_beat_vocab_blend_weight"],
                    0.2,
                )
                self.assertAlmostEqual(
                    mock_single_onsets.call_args.kwargs["s1_beat_hmm_alpha"], 0.1
                )
                self.assertAlmostEqual(
                    mock_single_onsets.call_args.kwargs["s1_density_clamp_band"], 0.04
                )
                self.assertAlmostEqual(
                    mock_single_onsets.call_args.kwargs["s1_density_clamp_max_shift"],
                    0.9,
                )
                self.assertAlmostEqual(
                    mock_single_onsets.call_args.kwargs["s1_gap4_nms_prob_cap"], 0.75
                )
                self.assertAlmostEqual(
                    mock_single_onsets.call_args.kwargs["s1_quiet_rel_db"], -18.0
                )
                self.assertAlmostEqual(
                    mock_single_onsets.call_args.kwargs["s1_quiet_window_sec"], 0.3
                )
                self.assertIn("Challenge", out_single.notes)
                codes_single = np.array(
                    [int(arrow, 4) for _, arrow in out_single.notes["Challenge"]],
                    dtype=np.int64,
                )
                self.assertGreater(codes_single.size, 0)
                viol, _, _ = metrics.compute_chart_validity_violations(codes_single)
                self.assertEqual(viol, 0)
                sm_text = out_single.generate_sm_output(music_filename="dummy.ogg")
                self.assertIn("#NOTES:", sm_text)
                self.assertEqual(mock_mert.call_count, 1)

                mock_mert.reset_mock()
                out_pack = generator.generate_output_data(
                    audio_path="dummy.ogg",
                    song_title="Stage2 Pack",
                    bpm=128,
                    onset_model=onset_model,
                    arrow_model=(wrapper.model, wrapper.experiment),
                    all_difficulties=True,
                    selection_greedy=False,
                    s1_bar_phase_tta=True,
                    s1_beat_vocab_blend_weight=0.25,
                    s1_beat_hmm_alpha=0.15,
                    s1_density_clamp_band=0.04,
                    s1_density_clamp_max_shift=0.85,
                    s1_gap4_nms_prob_cap=0.7,
                    s1_quiet_rel_db=-18.0,
                    s1_quiet_window_sec=0.35,
                    seed=7,
                )
                self.assertTrue(mock_pack_onsets.call_args.kwargs["s1_bar_phase_tta"])
                self.assertAlmostEqual(
                    mock_pack_onsets.call_args.kwargs["s1_beat_vocab_blend_weight"],
                    0.25,
                )
                self.assertAlmostEqual(
                    mock_pack_onsets.call_args.kwargs["s1_beat_hmm_alpha"], 0.15
                )
                self.assertAlmostEqual(
                    mock_pack_onsets.call_args.kwargs["s1_density_clamp_band"], 0.04
                )
                self.assertAlmostEqual(
                    mock_pack_onsets.call_args.kwargs["s1_density_clamp_max_shift"],
                    0.85,
                )
                self.assertAlmostEqual(
                    mock_pack_onsets.call_args.kwargs["s1_gap4_nms_prob_cap"], 0.7
                )
                self.assertAlmostEqual(
                    mock_pack_onsets.call_args.kwargs["s1_quiet_rel_db"], -18.0
                )
                self.assertAlmostEqual(
                    mock_pack_onsets.call_args.kwargs["s1_quiet_window_sec"], 0.35
                )
                self.assertEqual(mock_mert.call_count, 1)
                self.assertEqual(len(out_pack.notes), 5)
                for diff_name, rows in out_pack.notes.items():
                    self.assertGreater(len(rows), 0, msg=diff_name)
                    codes = np.array(
                        [int(arrow, 4) for _, arrow in rows], dtype=np.int64
                    )
                    d_viol, _, _ = metrics.compute_chart_validity_violations(codes)
                    self.assertEqual(d_viol, 0, msg=diff_name)

            mel_exp = sel_config.SelectionExperimentConfig(
                dataset=sel_config.SelectionDatasetConfig(
                    training_index_path="dummy.json",
                    audio_feature_type="mel",
                    audio_radius=7,
                    context_len=16,
                    ddcl_audio_steps=4,
                    use_hold_state_input=True,
                ),
                model=sel_config.SelectionModelConfig(
                    model_type=sel_constants.MODEL_TYPE_DDCL,
                    lstm_units=16,
                    lstm_layers=1,
                    convlstm_filters=(4, 8),
                    fc_dims=(32, 16),
                    use_ddcl_future_rhythm=True,
                ),
                run=sel_config.SelectionRunConfig(),
            )
            mel_model = sel_models.build_selection_model(mel_exp)
            with (
                mock.patch.object(
                    generator.stage1_inference,
                    "predict_itgpt_onsets_from_audio",
                    return_value=(fake_onsets, grid),
                    autospec=True,
                ),
                mock.patch.object(
                    generator.ddc_features,
                    "load_or_compute_ddc_logmel",
                    return_value=fake_mel,
                    autospec=True,
                ),
            ):
                out_mel = generator.generate_output_data(
                    audio_path="dummy.ogg",
                    song_title="DDCL Mel",
                    bpm=130,
                    onset_model=onset_model,
                    arrow_model=(mel_model, mel_exp),
                    selection_greedy=True,
                )
                codes_mel = np.array(
                    [int(arrow, 4) for _, arrow in out_mel.notes["Challenge"]],
                    dtype=np.int64,
                )
                mel_viol, _, _ = metrics.compute_chart_validity_violations(codes_mel)
                self.assertEqual(mel_viol, 0)

        parsed = generate_script.PARSER.parse_args(
            [
                "--audio_path",
                "a.ogg",
                "--output_file",
                "out.sm",
                "--selection_greedy",
                "--no-selection_kind_preserving_top_p",
                "--selection_hold_bias",
                "0.75",
                "--selection_rep_penalty",
                "1.05",
            ]
        )
        self.assertTrue(parsed.selection_greedy)
        self.assertFalse(parsed.selection_kind_preserving_top_p)
        self.assertAlmostEqual(parsed.selection_hold_bias, 0.75)
        self.assertAlmostEqual(parsed.selection_rep_penalty, 1.05)

        parsed_defaults = generate_script.PARSER.parse_args(
            ["--audio_path", "a.ogg", "--output_file", "out.sm"]
        )
        self.assertAlmostEqual(parsed_defaults.selection_temperature, 1.0)
        self.assertAlmostEqual(parsed_defaults.selection_note_kind_temperature, 1.0)
        self.assertAlmostEqual(parsed_defaults.selection_top_p, 0.95)
        self.assertTrue(parsed_defaults.selection_kind_preserving_top_p)
        self.assertTrue(parsed_defaults.selection_rate_control)
        self.assertAlmostEqual(parsed_defaults.selection_hold_bias, 0.0)
        self.assertAlmostEqual(parsed_defaults.selection_crossover_penalty, 0.0)
        self.assertAlmostEqual(parsed_defaults.selection_crossover_deadband, 0.0)
        self.assertAlmostEqual(parsed_defaults.selection_doublestep_penalty, 3.0)

        parsed_no_rc = generate_script.PARSER.parse_args(
            [
                "--audio_path",
                "a.ogg",
                "--output_file",
                "out.sm",
                "--no-selection_rate_control",
                "--selection_crossover_penalty",
                "-0.75",
                "--selection_crossover_deadband",
                "1.5",
                "--selection_doublestep_penalty",
                "0.0",
                "--selection_note_kind_temperature",
                "0.55",
            ]
        )
        self.assertFalse(parsed_no_rc.selection_rate_control)
        self.assertAlmostEqual(parsed_no_rc.selection_crossover_penalty, -0.75)
        self.assertAlmostEqual(parsed_no_rc.selection_crossover_deadband, 1.5)
        self.assertAlmostEqual(parsed_no_rc.selection_doublestep_penalty, 0.0)
        self.assertAlmostEqual(parsed_no_rc.selection_note_kind_temperature, 0.55)
        self.assertEqual(parsed_defaults.selection_rate_control_bands, "v4")
        self.assertAlmostEqual(parsed_defaults.selection_s1_hold_rate_control, 0.0)
        self.assertAlmostEqual(parsed_defaults.selection_s1_hold_rc_gate, 0.0)
        self.assertFalse(parsed_defaults.selection_s1_hold_prior_per_diff)
        self.assertAlmostEqual(parsed_defaults.selection_s1_slot_prob_gate, 0.0)
        self.assertFalse(parsed_defaults.s1_bar_phase_tta)
        self.assertAlmostEqual(parsed_defaults.s1_beat_vocab_blend_weight, 0.0)
        self.assertAlmostEqual(parsed_defaults.s1_beat_hmm_alpha, 0.0)
        self.assertAlmostEqual(parsed_defaults.s1_density_clamp_band, 0.0)
        self.assertAlmostEqual(parsed_defaults.s1_density_clamp_max_shift, 0.8)
        self.assertAlmostEqual(parsed_defaults.s1_gap4_nms_prob_cap, 0.0)
        self.assertIsNone(parsed_defaults.s1_quiet_rel_db)
        self.assertAlmostEqual(parsed_defaults.s1_quiet_window_sec, 0.25)

        parsed_s1 = generate_script.PARSER.parse_args(
            [
                "--audio_path",
                "a.ogg",
                "--output_file",
                "out.sm",
                "--s1_bar_phase_tta",
                "--s1_beat_vocab_blend_weight",
                "0.25",
                "--s1_beat_hmm_alpha",
                "0.3",
                "--s1_density_clamp_band",
                "0.04",
                "--s1_density_clamp_max_shift",
                "0.9",
                "--s1_gap4_nms_prob_cap",
                "0.75",
                "--s1_quiet_rel_db",
                "-18.0",
                "--s1_quiet_window_sec",
                "0.3",
            ]
        )
        self.assertTrue(parsed_s1.s1_bar_phase_tta)
        self.assertAlmostEqual(parsed_s1.s1_beat_vocab_blend_weight, 0.25)
        self.assertAlmostEqual(parsed_s1.s1_beat_hmm_alpha, 0.3)
        self.assertAlmostEqual(parsed_s1.s1_density_clamp_band, 0.04)
        self.assertAlmostEqual(parsed_s1.s1_density_clamp_max_shift, 0.9)
        self.assertAlmostEqual(parsed_s1.s1_gap4_nms_prob_cap, 0.75)
        self.assertAlmostEqual(parsed_s1.s1_quiet_rel_db, -18.0)
        self.assertAlmostEqual(parsed_s1.s1_quiet_window_sec, 0.3)

        for band_preset in ("cp0", "cp0_hihold", "cp0_hihold2"):
            parsed_band = generate_script.PARSER.parse_args(
                [
                    "--audio_path",
                    "a.ogg",
                    "--output_file",
                    "out.sm",
                    "--selection_rate_control_bands",
                    band_preset,
                ]
            )
            self.assertEqual(parsed_band.selection_rate_control_bands, band_preset)

        for bad_nk in ("0.0", "-0.1", "nan", "inf", "-inf"):
            with self.assertRaises(SystemExit):
                generate_script.main(
                    [
                        "--audio_path",
                        "a.ogg",
                        "--output_file",
                        "out.sm",
                        "--selection_note_kind_temperature",
                        bad_nk,
                    ]
                )
        with self.assertRaises(SystemExit):
            generate_script.main(
                [
                    "--audio_path",
                    "a.ogg",
                    "--output_file",
                    "out.sm",
                    "--selection_s1_slot_prob_gate",
                    "1.5",
                ]
            )
        with self.assertRaises(SystemExit):
            generate_script.main(
                [
                    "--audio_path",
                    "a.ogg",
                    "--output_file",
                    "out.sm",
                    "--s1_beat_vocab_blend_weight",
                    "-0.2",
                ]
            )
        with self.assertRaises(SystemExit):
            generate_script.main(
                [
                    "--audio_path",
                    "a.ogg",
                    "--output_file",
                    "out.sm",
                    "--s1_beat_hmm_alpha",
                    "1.2",
                ]
            )
        with self.assertRaises(SystemExit):
            generate_script.main(
                [
                    "--audio_path",
                    "a.ogg",
                    "--output_file",
                    "out.sm",
                    "--s1_density_clamp_band",
                    "-0.1",
                ]
            )
        with self.assertRaises(SystemExit):
            generate_script.main(
                [
                    "--audio_path",
                    "a.ogg",
                    "--output_file",
                    "out.sm",
                    "--s1_gap4_nms_prob_cap",
                    "1.5",
                ]
            )
        with self.assertRaises(SystemExit):
            generate_script.main(
                [
                    "--audio_path",
                    "a.ogg",
                    "--output_file",
                    "out.sm",
                    "--s1_quiet_rel_db",
                    "1.0",
                ]
            )
        with self.assertRaises(SystemExit):
            generate_script.main(
                [
                    "--audio_path",
                    "a.ogg",
                    "--output_file",
                    "out.sm",
                    "--s1_quiet_window_sec",
                    "-0.1",
                ]
            )

    def test_preload_and_decode_arrows_for_onsets_solo_ensemble_and_empty(self):
        grid = _fake_grid()
        fake_onsets = np.array([0.5, 1.0, 1.5, 2.0, 2.5], dtype=np.float64)
        exp = sel_config.SelectionExperimentConfig(
            dataset=sel_config.SelectionDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="none",
                context_len=8,
            ),
            model=sel_config.SelectionModelConfig(
                model_type=sel_constants.MODEL_TYPE_ITGPT,
                d_model=16,
                n_heads=2,
                n_audio_layers=1,
                n_pre_cross_layers=1,
                n_cross_layers=1,
                n_post_cross_layers=1,
                dropout_rate=0.0,
                use_abs_pos=False,
            ),
            run=sel_config.SelectionRunConfig(),
        )
        wrapper = generator.SelectionArrowModelWrapper(
            model=sel_models.build_selection_model(exp).eval(),
            experiment=exp,
        )
        with self.assertRaises(ValueError):
            generator.preload_selection_audio_for_song(
                "dummy.ogg", torch.nn.Linear(4, 4)
            )

        preloaded = generator.preload_selection_audio_for_song("dummy.ogg", wrapper)
        empty_t, empty_c = generator.decode_arrows_for_onsets(
            np.zeros((0,), dtype=np.float64),
            arrow_model=wrapper,
            audio_path="dummy.ogg",
            bpm=120,
            beat_grid=grid,
            difficulty="challenge",
            meter=10,
            target_density=2.0,
            preloaded_audio=preloaded,
        )
        self.assertEqual(empty_t.size, 0)
        self.assertEqual(empty_c.size, 0)

        solo_t, solo_c = generator.decode_arrows_for_onsets(
            fake_onsets,
            arrow_model=wrapper,
            audio_path="dummy.ogg",
            bpm=120,
            beat_grid=grid,
            difficulty="challenge",
            meter=10,
            target_density=2.0,
            preloaded_audio=preloaded,
            selection_greedy=True,
        )
        self.assertEqual(solo_t.shape, solo_c.shape)
        self.assertGreater(solo_c.size, 0)
        self.assertTrue(np.all(solo_c != 0))

        ens = generator.SelectionEnsembleArrowModelWrapper(
            members=(wrapper, wrapper),
            weights=(0.5, 0.5),
            blend_mode="probs",
        )
        ens_t, ens_c = generator.decode_arrows_for_onsets(
            fake_onsets,
            arrow_model=ens,
            audio_path="dummy.ogg",
            bpm=120,
            beat_grid=grid,
            difficulty="challenge",
            meter=10,
            target_density=2.0,
            selection_greedy=True,
        )
        self.assertEqual(ens_t.shape, ens_c.shape)
        self.assertGreater(ens_c.size, 0)

        specs = [
            (fake_onsets, "easy", 4, 1.0),
            (fake_onsets, "challenge", 10, 2.0),
        ]
        pack_solo = generator.decode_pack_arrows_for_onsets(
            specs,
            arrow_model=wrapper,
            audio_path="dummy.ogg",
            bpm=120,
            beat_grid=grid,
            preloaded_audio=preloaded,
            selection_greedy=True,
            selection_doublestep_penalty=3.0,
            seed=42,
        )
        self.assertEqual(len(pack_solo), 2)
        for idx, (onsets_i, diff_i, meter_i, dens_i) in enumerate(specs):
            ref_t, ref_c = generator.decode_arrows_for_onsets(
                onsets_i,
                arrow_model=wrapper,
                audio_path="dummy.ogg",
                bpm=120,
                beat_grid=grid,
                difficulty=diff_i,
                meter=meter_i,
                target_density=dens_i,
                preloaded_audio=preloaded,
                selection_greedy=True,
                selection_doublestep_penalty=3.0,
                seed=42 + idx,
            )
            np.testing.assert_allclose(pack_solo[idx][0], ref_t)
            np.testing.assert_array_equal(pack_solo[idx][1], ref_c)

        mixed_specs = [
            (np.zeros((0,), dtype=np.float64), "beginner", 2, 0.5),
            (fake_onsets, "challenge", 10, 2.0),
        ]
        mixed_res = generator.decode_pack_arrows_for_onsets(
            mixed_specs,
            arrow_model=wrapper,
            audio_path="dummy.ogg",
            bpm=120,
            beat_grid=grid,
            preloaded_audio=preloaded,
            selection_greedy=True,
            seed=42,
        )
        self.assertEqual(mixed_res[0][0].size, 0)
        self.assertGreater(mixed_res[1][1].size, 0)

        pack_ens = generator.decode_pack_arrows_for_onsets(
            specs,
            arrow_model=ens,
            audio_path="dummy.ogg",
            bpm=120,
            beat_grid=grid,
            selection_greedy=True,
            selection_doublestep_penalty=3.0,
            seed=42,
        )
        self.assertEqual(len(pack_ens), 2)
        for idx, (onsets_i, diff_i, meter_i, dens_i) in enumerate(specs):
            ref_t, ref_c = generator.decode_arrows_for_onsets(
                onsets_i,
                arrow_model=ens,
                audio_path="dummy.ogg",
                bpm=120,
                beat_grid=grid,
                difficulty=diff_i,
                meter=meter_i,
                target_density=dens_i,
                selection_greedy=True,
                selection_doublestep_penalty=3.0,
                seed=42 + idx,
            )
            np.testing.assert_allclose(pack_ens[idx][0], ref_t)
            np.testing.assert_array_equal(pack_ens[idx][1], ref_c)

        # Verify explicit beat_grids, explicit seeds, and max_batch_size=2 chunking match serial
        grid_alt = beat_tracking.BeatGrid(
            beat_times=np.arange(16, dtype=np.float64) * 0.4,
            downbeat_times=np.arange(0, 16, 4, dtype=np.float64) * 0.4,
            bpm=150.0,
            tracker="fake",
        )
        multi_specs = [
            (fake_onsets, "easy", 3, 1.0),
            (fake_onsets, "challenge", 10, 2.0),
            (fake_onsets, "hard", 8, 1.5),
        ]
        multi_grids = [grid, grid_alt, grid]
        multi_seeds = [101, 202, 303]
        for target_model, pre_arg in [(wrapper, preloaded), (ens, None)]:
            chunked = generator.decode_pack_arrows_for_onsets(
                multi_specs,
                arrow_model=target_model,
                audio_path="dummy.ogg",
                bpm=120,
                beat_grid=grid,
                beat_grids=multi_grids,
                preloaded_audio=pre_arg,
                selection_greedy=False,
                selection_temperature=0.9,
                selection_doublestep_penalty=3.0,
                seeds=multi_seeds,
                max_batch_size=2,
            )
            self.assertEqual(len(chunked), 3)
            for idx, (onsets_i, diff_i, meter_i, dens_i) in enumerate(multi_specs):
                ref_t, ref_c = generator.decode_arrows_for_onsets(
                    onsets_i,
                    arrow_model=target_model,
                    audio_path="dummy.ogg",
                    bpm=int(round(multi_grids[idx].bpm)),
                    beat_grid=multi_grids[idx],
                    difficulty=diff_i,
                    meter=meter_i,
                    target_density=dens_i,
                    preloaded_audio=pre_arg,
                    selection_greedy=False,
                    selection_temperature=0.9,
                    selection_doublestep_penalty=3.0,
                    seed=multi_seeds[idx],
                )
                np.testing.assert_allclose(chunked[idx][0], ref_t)
                np.testing.assert_array_equal(chunked[idx][1], ref_c)

    def test_preload_dual_ssl_selection_audio_concat_and_cache_key(self):
        single_exp = sel_config.SelectionExperimentConfig(
            dataset=sel_config.SelectionDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="mert",
                mert_file_suffix=".mert_l2_6_10_16.npy",
            ),
            model=sel_config.SelectionModelConfig(
                model_type=sel_constants.MODEL_TYPE_DDC,
                lstm_units=8,
                lstm_layers=1,
                use_ddc_step_mert=True,
                mert_dim=4,
            ),
            run=sel_config.SelectionRunConfig(),
        )
        dual_exp = sel_config.SelectionExperimentConfig(
            dataset=sel_config.SelectionDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="mert",
                mert_file_suffix=".mert_l2_6_10_16.npy",
                secondary_mert_file_suffix=".muq.npy",
            ),
            model=sel_config.SelectionModelConfig(
                model_type=sel_constants.MODEL_TYPE_DDC,
                lstm_units=8,
                lstm_layers=1,
                use_ddc_step_mert=True,
                mert_dim=7,
            ),
            run=sel_config.SelectionRunConfig(),
        )
        ens = generator.SelectionEnsembleArrowModelWrapper(
            members=(
                generator.SelectionArrowModelWrapper(
                    model=sel_models.build_selection_model(single_exp).eval(),
                    experiment=single_exp,
                ),
                generator.SelectionArrowModelWrapper(
                    model=sel_models.build_selection_model(dual_exp).eval(),
                    experiment=dual_exp,
                ),
            ),
            weights=(0.5, 0.5),
            blend_mode="probs",
        )
        p_arr = np.full((31, 4), 1.5, dtype=np.float32)
        s_arr = np.full((28, 3), 2.5, dtype=np.float32)
        with mock.patch.object(
            stage1_inference,
            "load_or_extract_mert_for_audio",
            side_effect=lambda *_a, mert_cache_suffix, **_kw: (
                p_arr if mert_cache_suffix == ".mert_l2_6_10_16.npy" else s_arr
            ),
            autospec=True,
        ):
            preloaded = generator.preload_selection_audio_for_song("song.ogg", ens)
        assert preloaded.song_audio_map is not None
        self.assertIn(("mert", ".mert_l2_6_10_16.npy"), preloaded.song_audio_map)
        self.assertIn(
            ("mert", ".mert_l2_6_10_16.npy+.muq.npy"), preloaded.song_audio_map
        )
        dual_audio = preloaded.song_audio_map[("mert", ".mert_l2_6_10_16.npy+.muq.npy")]
        assert dual_audio is not None
        self.assertEqual(dual_audio.shape, (28, 7))
        np.testing.assert_allclose(dual_audio[:, :4], 1.5)
        np.testing.assert_allclose(dual_audio[:, 4:], 2.5)

    def test_lazy_package_exports_dir_private_alias_and_unknown_attr(self) -> None:
        names = dir(generator)
        self.assertIn("generate_output_data", names)
        self.assertIn("_sanitize_sm_tag", names)
        self.assertIs(generator._sanitize_sm_tag, generator.sanitize_sm_tag)
        self.assertIsNotNone(generator.beat_tracking)
        with self.assertRaises(AttributeError):
            _ = generator.__getattr__("not_a_real_generator_export")


if __name__ == "__main__":
    unittest.main()
