import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from scripts import generate as generate_script
from stepcovnet import beat_tracking, generator, metrics
from stepcovnet.itgpt import models as itgpt_models
from stepcovnet.selection import config as sel_config
from stepcovnet.selection import constants as sel_constants
from stepcovnet.selection import models as sel_models


def _tiny_itgpt_onset_model() -> torch.nn.Module:
    return itgpt_models.build_itgpt_placement_model(
        d_model=32,
        n_heads=4,
        n_enc_layers=1,
        dropout_rate=0.0,
        max_beats=64,
        audio_feature_type="mert",
        n_frames_per_beat=24,
        feature_dim=16,
        difficulty_source="density",
        beat_aux_head=True,
    ).eval()


def _fake_grid() -> beat_tracking.BeatGrid:
    return beat_tracking.BeatGrid(
        beat_times=np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0], dtype=np.float64),
        downbeat_times=np.array([0.5, 2.5], dtype=np.float64),
        bpm=120.0,
        tracker=beat_tracking.TRACKER_BEAT_THIS,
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
                generator.beat_tracking,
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
        fake_pack = {p.name: fake_onsets for p in beat_tracking.DEFAULT_DIFFICULTY_PACK}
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
                    generator.beat_tracking,
                    "predict_itgpt_onsets_from_audio",
                    return_value=(fake_onsets, grid),
                    autospec=True,
                ),
                mock.patch.object(
                    generator.beat_tracking,
                    "predict_itgpt_pack_from_audio",
                    return_value=(fake_pack, grid),
                    autospec=True,
                ),
                mock.patch.object(
                    generator.beat_tracking,
                    "_load_or_extract_mert_for_audio",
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
                    seed=7,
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
                    generator.beat_tracking,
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
        self.assertAlmostEqual(parsed_defaults.selection_top_p, 0.95)
        self.assertTrue(parsed_defaults.selection_kind_preserving_top_p)
        self.assertTrue(parsed_defaults.selection_rate_control)
        self.assertAlmostEqual(parsed_defaults.selection_hold_bias, 0.0)
        self.assertAlmostEqual(parsed_defaults.selection_crossover_penalty, 1.0)
        self.assertAlmostEqual(parsed_defaults.selection_doublestep_penalty, 3.0)

        parsed_no_rc = generate_script.PARSER.parse_args(
            [
                "--audio_path",
                "a.ogg",
                "--output_file",
                "out.sm",
                "--no-selection_rate_control",
                "--selection_crossover_penalty",
                "0.0",
                "--selection_doublestep_penalty",
                "0.0",
            ]
        )
        self.assertFalse(parsed_no_rc.selection_rate_control)
        self.assertAlmostEqual(parsed_no_rc.selection_crossover_penalty, 0.0)
        self.assertAlmostEqual(parsed_no_rc.selection_doublestep_penalty, 0.0)

    def test_stage2_3family_motif_v2_ensemble_generate_and_cli(self):
        onset_model = _tiny_itgpt_onset_model()
        grid = _fake_grid()
        fake_onsets = np.array([0.5, 1.0, 1.5, 2.0, 2.5], dtype=np.float64)
        fake_pack = {p.name: fake_onsets for p in beat_tracking.DEFAULT_DIFFICULTY_PACK}
        fake_mert = np.random.randn(400, 16).astype(np.float32)

        def _base_ds(context_len: int = 16) -> sel_config.SelectionDatasetConfig:
            return sel_config.SelectionDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="mert",
                audio_radius=2,
                context_len=context_len,
                ddcl_audio_steps=4,
                use_beat_phase=True,
                use_hold_state_input=True,
                use_panel_recency_input=True,
                use_density_input=True,
                use_motif_input=True,
                motif_version=2,
                use_mert_accent_input=True,
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            ddcl_exp = sel_config.SelectionExperimentConfig(
                dataset=_base_ds(context_len=16),
                model=sel_config.SelectionModelConfig(
                    model_type=sel_constants.MODEL_TYPE_DDCL,
                    lstm_units=16,
                    lstm_layers=1,
                    convlstm_filters=(4, 8),
                    fc_dims=(32, 16),
                    use_ddcl_future_rhythm=True,
                    mert_dim=16,
                    ddcl_mert_hidden_dim=16,
                ),
                run=sel_config.SelectionRunConfig(),
            )
            ddc_exp = sel_config.SelectionExperimentConfig(
                dataset=_base_ds(context_len=16),
                model=sel_config.SelectionModelConfig(
                    model_type=sel_constants.MODEL_TYPE_DDC,
                    lstm_units=16,
                    lstm_layers=1,
                    use_ddc_aux_head_skip=True,
                    ddc_aux_head_skip_dim=16,
                    mert_dim=16,
                ),
                run=sel_config.SelectionRunConfig(),
            )
            itgpt_exp = sel_config.SelectionExperimentConfig(
                dataset=_base_ds(context_len=16),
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
                    use_itgpt_aux_head_skip=True,
                    itgpt_aux_head_skip_dim=16,
                    mert_dim=16,
                ),
                run=sel_config.SelectionRunConfig(),
            )
            paths: list[pathlib.Path] = []
            for idx, exp in enumerate((ddcl_exp, ddc_exp, itgpt_exp)):
                mdl = sel_models.build_selection_model(exp)
                ckpt = root / f"sel_{idx}.pt"
                sel_models.save_selection_checkpoint(mdl, exp, ckpt)
                paths.append(ckpt)

            legacy_ckpt = root / "legacy.pt"
            torch.save({"model_config": {"model_type": "transformer"}}, legacy_ckpt)
            with self.assertRaises(ValueError):
                generator.load_arrow_models_auto([paths[0], legacy_ckpt], device="cpu")

            ens = generator.load_arrow_models_auto(
                paths, weights=[0.5, 0.25, 0.25], blend_mode="probs", device="cpu"
            )
            self.assertIsInstance(ens, generator.SelectionEnsembleArrowModelWrapper)
            self.assertEqual(len(ens.members), 3)
            self.assertAlmostEqual(sum(ens.weights), 1.0)

            ens_logits = generator.load_arrow_models_auto(
                paths, weights=[2.0, 1.0, 1.0], blend_mode="logits", device="cpu"
            )
            self.assertEqual(ens_logits.blend_mode, "logits")

            with (
                mock.patch.object(
                    generator.beat_tracking,
                    "predict_itgpt_onsets_from_audio",
                    return_value=(fake_onsets, grid),
                    autospec=True,
                ),
                mock.patch.object(
                    generator.beat_tracking,
                    "predict_itgpt_pack_from_audio",
                    return_value=(fake_pack, grid),
                    autospec=True,
                ),
                mock.patch.object(
                    generator.beat_tracking,
                    "_load_or_extract_mert_for_audio",
                    return_value=fake_mert,
                    autospec=True,
                ) as mock_mert,
            ):
                out_single = generator.generate_output_data(
                    audio_path="dummy.ogg",
                    song_title="Ens3Fam",
                    bpm=128,
                    onset_model=onset_model,
                    arrow_model=ens,
                    selection_temperature=0.90,
                    selection_top_p=0.9,
                    selection_kind_preserving_top_p=True,
                    selection_hold_bias=0.5,
                    selection_rate_control=True,
                    seed=42,
                )
                self.assertEqual(mock_mert.call_count, 1)
                codes_single = np.array(
                    [int(arrow, 4) for _, arrow in out_single.notes["Challenge"]],
                    dtype=np.int64,
                )
                self.assertGreater(codes_single.size, 0)
                viol_s, _, _ = metrics.compute_chart_validity_violations(codes_single)
                self.assertEqual(viol_s, 0)

                mock_mert.reset_mock()
                out_pack = generator.generate_output_data(
                    audio_path="dummy.ogg",
                    song_title="Ens3FamPack",
                    bpm=128,
                    onset_model=onset_model,
                    arrow_model=ens_logits,
                    all_difficulties=True,
                    selection_greedy=True,
                    seed=9,
                )
                self.assertEqual(mock_mert.call_count, 1)
                self.assertEqual(len(out_pack.notes), 5)
                for diff_name, rows in out_pack.notes.items():
                    self.assertGreater(len(rows), 0, msg=diff_name)
                    codes = np.array(
                        [int(arrow, 4) for _, arrow in rows], dtype=np.int64
                    )
                    viol_p, _, _ = metrics.compute_chart_validity_violations(codes)
                    self.assertEqual(viol_p, 0, msg=diff_name)

            out_sm = root / "ens.sm"
            with (
                mock.patch.object(
                    generate_script.pretrained,
                    "resolve_onset_model_path",
                    return_value=str(root / "onset.pt"),
                ),
                mock.patch.object(
                    generate_script,
                    "_load_onset_model_auto",
                    return_value=onset_model,
                ),
                mock.patch.object(
                    generator.beat_tracking,
                    "predict_itgpt_onsets_from_audio",
                    return_value=(fake_onsets, grid),
                    autospec=True,
                ),
                mock.patch.object(
                    generator.beat_tracking,
                    "predict_itgpt_pack_from_audio",
                    return_value=(fake_pack, grid),
                    autospec=True,
                ),
                mock.patch.object(
                    generator.beat_tracking,
                    "_load_or_extract_mert_for_audio",
                    return_value=fake_mert,
                    autospec=True,
                ),
            ):
                generate_script.main(
                    [
                        "--audio_path",
                        "dummy.ogg",
                        "--bpm",
                        "128",
                        "--arrow_model_paths",
                        *(str(p) for p in paths),
                        "--arrow_weights",
                        "0.5",
                        "0.25",
                        "0.25",
                        "--arrow_blend_mode",
                        "probs",
                        "--device",
                        "cpu",
                        "--output_file",
                        str(out_sm),
                    ]
                )
            self.assertTrue(out_sm.is_file())
            self.assertIn("#NOTES:", out_sm.read_text(encoding="utf-8"))

            with self.assertRaises(SystemExit):
                generate_script.main(
                    [
                        "--audio_path",
                        "dummy.ogg",
                        "--arrow_model_path",
                        str(paths[0]),
                        "--arrow_model_paths",
                        *(str(p) for p in paths[:2]),
                        "--output_file",
                        str(out_sm),
                    ]
                )

            with self.assertRaises(SystemExit):
                generate_script.main(
                    [
                        "--audio_path",
                        "dummy.ogg",
                        "--onset_model_path",
                        "a.pt",
                        "--onset_model_paths",
                        "a.pt",
                        "b.pt",
                        "--output_file",
                        str(out_sm),
                    ]
                )

            with self.assertRaises(SystemExit):
                generate_script.main(
                    [
                        "--audio_path",
                        "dummy.ogg",
                        "--onset_weights",
                        "0.5",
                        "0.5",
                        "--output_file",
                        str(out_sm),
                    ]
                )

            onset_ens = generator.beat_tracking.OnsetEnsembleModelWrapper(
                models=(onset_model, onset_model),
                weights=(0.6, 0.4),
            )
            self.assertTrue(generator._is_itgpt_placement_model(onset_ens))
            self.assertEqual(generator._model_device(onset_ens), torch.device("cpu"))

            out_ens_sm = root / "onset_ens.sm"
            with (
                mock.patch.object(
                    generate_script.beat_tracking,
                    "load_onset_models_auto",
                    return_value=onset_ens,
                ) as mock_load_onset_ens,
                mock.patch.object(
                    generator.beat_tracking,
                    "predict_itgpt_onsets_from_audio",
                    return_value=(fake_onsets, grid),
                    autospec=True,
                ),
                mock.patch.object(
                    generator.beat_tracking,
                    "predict_itgpt_pack_from_audio",
                    return_value=(fake_pack, grid),
                    autospec=True,
                ),
                mock.patch.object(
                    generator.beat_tracking,
                    "_load_or_extract_mert_for_audio",
                    return_value=fake_mert,
                    autospec=True,
                ),
                mock.patch.object(
                    generator,
                    "generate_output_data",
                    wraps=generator.generate_output_data,
                ) as mock_gen_out,
            ):
                generate_script.main(
                    [
                        "--audio_path",
                        "dummy.ogg",
                        "--bpm",
                        "128",
                        "--onset_model_paths",
                        "s1_a.pt",
                        "s1_b.pt",
                        "--onset_weights",
                        "0.6",
                        "0.4",
                        "--arrow_model_paths",
                        *(str(p) for p in paths),
                        "--selection_crossover_penalty",
                        "1.25",
                        "--selection_doublestep_penalty",
                        "2.5",
                        "--device",
                        "cpu",
                        "--output_file",
                        str(out_ens_sm),
                    ]
                )
            mock_load_onset_ens.assert_called_once()
            self.assertEqual(
                mock_load_onset_ens.call_args.kwargs["weights"], [0.6, 0.4]
            )
            self.assertAlmostEqual(
                mock_gen_out.call_args.kwargs["selection_crossover_penalty"], 1.25
            )
            self.assertAlmostEqual(
                mock_gen_out.call_args.kwargs["selection_doublestep_penalty"], 2.5
            )
            self.assertTrue(out_ens_sm.is_file())

            with self.assertRaises(SystemExit):
                generate_script.main(
                    [
                        "--audio_path",
                        "dummy.ogg",
                        "--arrow_meta_stacker_path",
                        "meta.pt",
                        "--output_file",
                        str(out_sm),
                    ]
                )

            from stepcovnet.selection import meta_stacker as sel_meta_stacker

            meta_ckpt = root / "meta_3m.pt"
            meta_mdl = sel_meta_stacker.CausalEnsembleMetaStacker(
                n_models=3,
                top_k=16,
                seq_dim=16,
                model_families=("ddcl_convlstm", "ddc_lstm", "itgpt_transformer"),
                weights=(0.5, 0.25, 0.25),
            )
            sel_meta_stacker.save_meta_stacker_checkpoint(meta_ckpt, meta_mdl)
            with self.assertRaises(ValueError):
                generator.load_arrow_models_auto(
                    paths[:2], meta_stacker_path=meta_ckpt, device="cpu"
                )
            ens_meta = generator.load_arrow_models_auto(
                paths,
                weights=[0.5, 0.25, 0.25],
                meta_stacker_path=meta_ckpt,
                device="cpu",
            )
            self.assertIsNotNone(ens_meta.meta_stacker)
            self.assertEqual(ens_meta.meta_stacker.n_models, 3)

            with (
                mock.patch.object(
                    generate_script.beat_tracking,
                    "load_onset_models_auto",
                    return_value=onset_ens,
                ),
                mock.patch.object(
                    generator.beat_tracking,
                    "predict_itgpt_onsets_from_audio",
                    return_value=(fake_onsets, grid),
                    autospec=True,
                ),
                mock.patch.object(
                    generator.beat_tracking,
                    "predict_itgpt_pack_from_audio",
                    return_value=(fake_pack, grid),
                    autospec=True,
                ),
                mock.patch.object(
                    generator.beat_tracking,
                    "_load_or_extract_mert_for_audio",
                    return_value=fake_mert,
                    autospec=True,
                ),
            ):
                out_meta_sm = root / "ens_meta.sm"
                generate_script.main(
                    [
                        "--audio_path",
                        "dummy.ogg",
                        "--bpm",
                        "128",
                        "--onset_model_paths",
                        "s1_a.pt",
                        "s1_b.pt",
                        "--arrow_model_paths",
                        *(str(p) for p in paths),
                        "--arrow_weights",
                        "0.5",
                        "0.25",
                        "0.25",
                        "--arrow_meta_stacker_path",
                        str(meta_ckpt),
                        "--device",
                        "cpu",
                        "--output_file",
                        str(out_meta_sm),
                    ]
                )
                self.assertTrue(out_meta_sm.is_file())

                # Batched pack_mode matches single-difficulty generation for matching seeds.
                out_pack_par = generator.generate_output_data(
                    audio_path="dummy.ogg",
                    song_title="PackParity",
                    bpm=128,
                    onset_model=onset_model,
                    arrow_model=ens_meta,
                    all_difficulties=True,
                    selection_temperature=0.9,
                    selection_top_p=0.95,
                    selection_rate_control=True,
                    seed=17,
                )
                challenge_idx = [
                    p.name for p in generator.beat_tracking.DEFAULT_DIFFICULTY_PACK
                ].index("Challenge")
                challenge_preset = generator.beat_tracking.DEFAULT_DIFFICULTY_PACK[
                    challenge_idx
                ]
                out_single_par = generator.generate_output_data(
                    audio_path="dummy.ogg",
                    song_title="PackParity",
                    bpm=128,
                    onset_model=onset_model,
                    arrow_model=ens_meta,
                    all_difficulties=False,
                    meter=int(challenge_preset.meter),
                    target_density=challenge_preset.resolve_target_density(128.0),
                    selection_temperature=0.9,
                    selection_top_p=0.95,
                    selection_rate_control=True,
                    seed=17 + challenge_idx,
                )
                self.assertEqual(
                    out_pack_par.notes["Challenge"],
                    out_single_par.notes["Challenge"],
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


if __name__ == "__main__":
    unittest.main()
