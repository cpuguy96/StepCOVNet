import pathlib
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch

from scripts import generate as generate_script
from stepcovnet import config, constants, generator, metrics, models
from stepcovnet.selection import config as sel_config
from stepcovnet.selection import constants as sel_constants
from stepcovnet.selection import models as sel_models

TEST_DATA_DIR = pathlib.Path(__file__).resolve().parent / "testdata"


class _StubOnsetModel(torch.nn.Module):
    def __init__(self, fill_value: float = 0.8) -> None:
        super().__init__()
        self.fill_value = fill_value
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.full(
            (x.shape[0], x.shape[1], 1),
            self.fill_value,
            dtype=torch.float32,
            device=x.device,
        )
        # Alternate peaks so post-processing peak picker finds peaks cleanly.
        out[:, ::2, :] = 0.0
        return out


class GeneratorHelpersTest(unittest.TestCase):
    def test_int_to_base4_string(self):
        self.assertEqual(generator._int_to_base4_string(0, min_digits=4), "0000")
        self.assertEqual(generator._int_to_base4_string(1, min_digits=4), "0001")
        self.assertEqual(generator._int_to_base4_string(64, min_digits=4), "1000")
        with self.assertRaises(ValueError):
            generator._int_to_base4_string(-1)

    def test_create_txt_mapping_skips_padding(self):
        mapping = generator._create_txt_mapping(
            onsets=[0.5, 1.0, 1.5],
            arrows=[constants.ARROW_PADDING_CLASS, 1, 64],
        )
        self.assertEqual(mapping, [("1.0", "0001"), ("1.5", "1000")])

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

    def test_post_process_predictions(self):
        probs = np.zeros(100, dtype=np.float32)
        probs[10] = 0.9
        probs[50] = 0.8
        times = generator._post_process_predictions(probs, threshold=0.5)
        self.assertEqual(len(times), 2)
        self.assertAlmostEqual(float(times[0]), 10 * constants.HOP_COEFF, places=5)

    def test_estimate_bpm_from_audio_error_when_zero(self):
        with (
            mock.patch.object(
                generator.librosa,
                "load",
                return_value=(np.zeros(22050, dtype=np.float32), constants.TARGET_SR),
                autospec=True,
            ),
            mock.patch.dict(
                generator.librosa.__dict__,
                {
                    "beat": types.SimpleNamespace(
                        beat_track=mock.Mock(
                            return_value=(np.array([0.0]), np.array([]))
                        )
                    )
                },
            ),
            self.assertRaises(ValueError),
        ):
            generator._estimate_bpm_from_audio("dummy.wav")


class GeneratorEndToEndTest(unittest.TestCase):
    def test_generate_output_data_with_pytorch_models_and_snippets(self):
        onset_model = _StubOnsetModel(fill_value=0.9)
        arrow_model = models.build_arrow_model(
            models.ArrowInputOptions(
                snippet_half_frames=2,
                use_interval=True,
                interval_encoding=config.IntervalEncoding.MULTI,
                use_step_index=True,
                use_beat_phase=True,
            ),
            models.ArrowOutputOptions(use_aux_interval=False),
            config.TransformerArrowParams(
                num_layers=1, d_model=16, num_heads=2, ff_dim=32
            ),
        )
        fake_spec = np.random.randn(constants.N_MELS, 120).astype(np.float32)
        with mock.patch.object(
            generator.datasets,
            "audio_to_spectrogram",
            return_value=fake_spec,
            autospec=True,
        ):
            for use_pp in (False, True):
                with self.subTest(use_post_processing=use_pp):
                    output_data = generator.generate_output_data(
                        audio_path="dummy.ogg",
                        song_title="PyTorch Song",
                        bpm=128,
                        onset_model=onset_model,
                        arrow_model=arrow_model,
                        use_post_processing=use_pp,
                    )
                    self.assertEqual(output_data.title, "PyTorch Song")
                    self.assertEqual(output_data.bpm, 128)
                    self.assertIn("Challenge", output_data.notes)
                    for _t, arrow in output_data.notes["Challenge"]:
                        self.assertEqual(len(arrow), 4)
                        self.assertNotEqual(arrow, "0000")

    def test_generate_output_data_raises_when_no_onsets(self):
        onset_model = _StubOnsetModel(fill_value=0.0)
        arrow_model = models.build_arrow_model()
        fake_spec = np.random.randn(constants.N_MELS, 40).astype(np.float32)
        with (
            mock.patch.object(
                generator.datasets,
                "audio_to_spectrogram",
                return_value=fake_spec,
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

    def test_stage2_selection_checkpoint_generate_single_pack_and_sm_valid(self):
        onset_model = _StubOnsetModel(fill_value=0.9)
        fake_spec = np.random.randn(constants.N_MELS, 160).astype(np.float32)
        fake_mert = np.random.randn(400, 16).astype(np.float32)
        fake_mel = np.random.randn(400, 80, 3).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            # MERT ITGPT selection checkpoint with hold state + panel recency + density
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

            wrapper = generator.load_arrow_model_auto(mert_ckpt, device="cpu")
            self.assertIsInstance(wrapper, generator.SelectionArrowModelWrapper)

            with (
                mock.patch.object(
                    generator.datasets,
                    "audio_to_spectrogram",
                    return_value=fake_spec,
                    autospec=True,
                ),
                mock.patch.object(
                    generator.beat_tracking,
                    "_load_or_extract_mert_for_audio",
                    return_value=fake_mert,
                    autospec=True,
                ) as mock_mert,
            ):
                # Single-difficulty generation -> .sm + 0 hold-state violations
                out_single = generator.generate_output_data(
                    audio_path="dummy.ogg",
                    song_title="Stage2 Song",
                    bpm=120,
                    onset_model=onset_model,
                    arrow_model=wrapper,
                    use_post_processing=True,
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

                # Pack mode (all_difficulties=True) with (model, cfg) tuple loads MERT once
                mock_mert.reset_mock()
                out_pack = generator.generate_output_data(
                    audio_path="dummy.ogg",
                    song_title="Stage2 Pack",
                    bpm=128,
                    onset_model=onset_model,
                    arrow_model=(wrapper.model, wrapper.experiment),
                    use_post_processing=True,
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

            # Log-mel DDCL selection checkpoint path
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
                    generator.datasets,
                    "audio_to_spectrogram",
                    return_value=fake_spec,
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
                    use_post_processing=True,
                    selection_greedy=True,
                )
                codes_mel = np.array(
                    [int(arrow, 4) for _, arrow in out_mel.notes["Challenge"]],
                    dtype=np.int64,
                )
                mel_viol, _, _ = metrics.compute_chart_validity_violations(codes_mel)
                self.assertEqual(mel_viol, 0)

        # CLI parser accepts new selection flags without breaking existing callers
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
        self.assertTrue(parsed_defaults.selection_kind_preserving_top_p)
        self.assertAlmostEqual(parsed_defaults.selection_hold_bias, 0.0)

    def test_stage2_3family_motif_v2_ensemble_generate_and_cli(self):
        onset_model = _StubOnsetModel(fill_value=0.9)
        fake_spec = np.random.randn(constants.N_MELS, 160).astype(np.float32)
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
                    generator.datasets,
                    "audio_to_spectrogram",
                    return_value=fake_spec,
                    autospec=True,
                ),
                mock.patch.object(
                    generator.beat_tracking,
                    "_load_or_extract_mert_for_audio",
                    return_value=fake_mert,
                    autospec=True,
                ) as mock_mert,
            ):
                # Probs blend single-difficulty generation -> 1 MERT call + 0 viol
                out_single = generator.generate_output_data(
                    audio_path="dummy.ogg",
                    song_title="Ens3Fam",
                    bpm=128,
                    onset_model=onset_model,
                    arrow_model=ens,
                    use_post_processing=True,
                    selection_temperature=0.90,
                    selection_top_p=0.9,
                    selection_kind_preserving_top_p=True,
                    selection_hold_bias=0.5,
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

                # Logits blend 5-difficulty pack generation -> 1 MERT call + 0 viol
                mock_mert.reset_mock()
                out_pack = generator.generate_output_data(
                    audio_path="dummy.ogg",
                    song_title="Ens3FamPack",
                    bpm=128,
                    onset_model=onset_model,
                    arrow_model=ens_logits,
                    use_post_processing=True,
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

            # CLI dispatch test with --arrow_model_paths / --arrow_weights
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
                    generator.datasets,
                    "audio_to_spectrogram",
                    return_value=fake_spec,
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


if __name__ == "__main__":
    unittest.main()
